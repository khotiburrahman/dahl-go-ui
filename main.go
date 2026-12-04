package main

import (
	"bufio"
	"bytes"
	"context"
	"embed"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

//go:embed web/index.html
var webFS embed.FS

type Config struct {
	ListenAddr           string   `json:"listen_addr"`
	UpstreamURL          string   `json:"upstream_url"`
	APIKeys              []string `json:"api_keys"`
	Models               []string `json:"models"`
	DefaultModel         string   `json:"default_model"`
	Temperature          float64  `json:"temperature"`
	MaxTokens            int      `json:"max_tokens"`
	ConnectTimeoutSec    int      `json:"connect_timeout_sec"`
	StreamIdleTimeoutSec int      `json:"stream_idle_timeout_sec"`
	HistoryLimit         int      `json:"history_limit"`
}

var (
	cfg        Config
	cfgMu      sync.RWMutex
	cfgPath    string
	keyIndex   uint64
)

func getConfig() Config {
	cfgMu.RLock()
	defer cfgMu.RUnlock()
	c := cfg
	c.APIKeys = append([]string(nil), cfg.APIKeys...)
	c.Models = append([]string(nil), cfg.Models...)
	return c
}

func loadConfig(path string) {
	cfgMu.Lock()
	defer cfgMu.Unlock()

	cfg = Config{
		ListenAddr:           "0.0.0.0:9000",
		UpstreamURL:          "https://inference.dahl.global/v1/chat/completions",
		APIKeys:              []string{"YOUR_API_KEY"},
		Models:               []string{"MiniMaxAI/MiniMax-M2.7", "zai-org/GLM-5.3-Flash", "deepseek-ai/DeepSeek-V4-Flash-0731"},
		DefaultModel:         "deepseek-ai/DeepSeek-V4-Flash-0731",
		Temperature:          0.7,
		MaxTokens:            4096,
		ConnectTimeoutSec:    15,
		StreamIdleTimeoutSec: 30,
		HistoryLimit:         20,
	}

	data, err := os.ReadFile(path)
	if err != nil {
		log.Printf("Peringatan: gagal membaca %s (%v), menggunakan default.", path, err)
		return
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		log.Printf("Peringatan: gagal parsing JSON %s (%v).", path, err)
	}
}

func saveConfigToFile(newCfg Config) error {
	cfgMu.Lock()
	defer cfgMu.Unlock()

	if newCfg.ListenAddr == "" {
		newCfg.ListenAddr = cfg.ListenAddr
	}
	if newCfg.UpstreamURL == "" {
		newCfg.UpstreamURL = "https://inference.dahl.global/v1/chat/completions"
	}
	if newCfg.ConnectTimeoutSec <= 0 {
		newCfg.ConnectTimeoutSec = 15
	}
	if newCfg.StreamIdleTimeoutSec <= 0 {
		newCfg.StreamIdleTimeoutSec = 30
	}
	if newCfg.HistoryLimit <= 0 {
		newCfg.HistoryLimit = 20
	}
	if newCfg.MaxTokens <= 0 {
		newCfg.MaxTokens = 4096
	}

	cfg = newCfg

	if err := os.MkdirAll(filepath.Dir(cfgPath), 0755); err != nil {
		return err
	}
	out, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(cfgPath, out, 0600)
}

func nextKeyIndex(total int) int {
	if total <= 0 {
		return 0
	}
	return int(atomic.AddUint64(&keyIndex, 1)-1) % total
}

func buildHTTPClient(connectTimeoutSec int) *http.Client {
	timeout := time.Duration(connectTimeoutSec) * time.Second
	dialer := &net.Dialer{
		Timeout:   timeout,
		KeepAlive: 30 * time.Second,
	}
	return &http.Client{
		Transport: &http.Transport{
			DialContext:           dialer.DialContext,
			TLSHandshakeTimeout:   timeout,
			ResponseHeaderTimeout: timeout,
		},
	}
}

func doUpstreamWithFailover(ctx context.Context, payload map[string]interface{}) (*http.Response, error) {
	c := getConfig()
	var validKeys []string
	for _, k := range c.APIKeys {
		k = strings.TrimSpace(k)
		if k != "" {
			validKeys = append(validKeys, k)
		}
	}
	if len(validKeys) == 0 {
		return nil, fmt.Errorf("belum ada API key yang diisi di Pengaturan")
	}

	client := buildHTTPClient(c.ConnectTimeoutSec)
	startIdx := nextKeyIndex(len(validKeys))
	var lastErr error

	for attempt := 0; attempt < len(validKeys); attempt++ {
		apiKey := validKeys[(startIdx+attempt)%len(validKeys)]
		bodyBytes, _ := json.Marshal(payload)

		req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.UpstreamURL, bytes.NewReader(bodyBytes))
		if err != nil {
			return nil, err
		}
		req.Header.Set("Authorization", "Bearer "+apiKey)
		req.Header.Set("Content-Type", "application/json")

		resp, err := client.Do(req)
		if err != nil {
			lastErr = err
			continue
		}

		// Fallback jika parameter thinking / reasoning_effort ditolak upstream (HTTP 400/422)
		if resp.StatusCode == http.StatusBadRequest || resp.StatusCode == http.StatusUnprocessableEntity {
			errBody, _ := io.ReadAll(resp.Body)
			resp.Body.Close()
			lowerErr := strings.ToLower(string(errBody))
			_, hasThinking := payload["thinking"]
			_, hasReasoning := payload["reasoning_effort"]
			if (hasThinking || hasReasoning) && (strings.Contains(lowerErr, "thinking") || strings.Contains(lowerErr, "reasoning") || strings.Contains(lowerErr, "extra_forbidden") || strings.Contains(lowerErr, "unknown")) {
				delete(payload, "thinking")
				delete(payload, "reasoning_effort")
				attempt--
				continue
			}
			return nil, fmt.Errorf("upstream %d: %s", resp.StatusCode, string(errBody))
		}

		if resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden {
			errBody, _ := io.ReadAll(resp.Body)
			resp.Body.Close()
			lastErr = fmt.Errorf("key[%d] HTTP %d: %s", (startIdx+attempt)%len(validKeys), resp.StatusCode, string(errBody))
			continue
		}

		if resp.StatusCode >= 400 {
			errBody, _ := io.ReadAll(resp.Body)
			resp.Body.Close()
			return nil, fmt.Errorf("upstream error %d: %s", resp.StatusCode, string(errBody))
		}

		return resp, nil
	}

	return nil, fmt.Errorf("semua API key gagal: %v", lastErr)
}

func handleConfig(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	if r.Method == http.MethodGet {
		json.NewEncoder(w).Encode(getConfig())
		return
	}
	if r.Method == http.MethodPost {
		var incoming Config
		if err := json.NewDecoder(r.Body).Decode(&incoming); err != nil {
			w.WriteHeader(http.StatusBadRequest)
			json.NewEncoder(w).Encode(map[string]string{"error": "JSON tidak valid: " + err.Error()})
			return
		}
		if err := saveConfigToFile(incoming); err != nil {
			w.WriteHeader(http.StatusInternalServerError)
			json.NewEncoder(w).Encode(map[string]string{"error": "Gagal menyimpan file config: " + err.Error()})
			return
		}
		json.NewEncoder(w).Encode(map[string]interface{}{"ok": true, "config": getConfig()})
		return
	}
	http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
}

func handleChat(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var reqData map[string]interface{}
	if err := json.NewDecoder(r.Body).Decode(&reqData); err != nil {
		http.Error(w, "Invalid JSON", http.StatusBadRequest)
		return
	}

	c := getConfig()
	if _, ok := reqData["model"]; !ok || reqData["model"] == "" {
		reqData["model"] = c.DefaultModel
	}
	if _, ok := reqData["temperature"]; !ok {
		reqData["temperature"] = c.Temperature
	}
	if _, ok := reqData["max_tokens"]; !ok {
		reqData["max_tokens"] = c.MaxTokens
	}
	reqData["stream"] = true

	ctx, cancel := context.WithCancel(r.Context())
	defer cancel()

	resp, err := doUpstreamWithFailover(ctx, reqData)
	if err != nil {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadGateway)
		json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
		return
	}
	defer resp.Body.Close()

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Accel-Buffering", "no")

	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "Streaming tidak didukung", http.StatusInternalServerError)
		return
	}

	idleTimeout := time.Duration(c.StreamIdleTimeoutSec) * time.Second
	idleTimer := time.AfterFunc(idleTimeout, func() {
		cancel()
	})
	defer idleTimer.Stop()

	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 64*1024), 1024*1024)

	for scanner.Scan() {
		idleTimer.Reset(idleTimeout)
		line := scanner.Text()
		fmt.Fprintf(w, "%s\n", line)
		if line == "" {
			flusher.Flush()
		}
	}

	if err := scanner.Err(); err != nil && ctx.Err() != nil {
		fmt.Fprintf(w, "data: {\"error\": \"Stream idle timeout atau koneksi terputus\"}\n\n")
		flusher.Flush()
	}
}

func handleSummarize(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var body struct {
		Model    string                   `json:"model"`
		Messages []map[string]interface{} `json:"messages"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		http.Error(w, "Invalid JSON", http.StatusBadRequest)
		return
	}

	c := getConfig()
	model := body.Model
	if model == "" {
		model = c.DefaultModel
	}

	promptMsgs := append(body.Messages, map[string]interface{}{
		"role":    "user",
		"content": "Ringkas poin-poin inti dan fakta penting dari percakapan di atas secara padat dalam bahasa yang sama untuk memori konteks berikutnya.",
	})

	payload := map[string]interface{}{
		"model":       model,
		"messages":    promptMsgs,
		"temperature": 0.3,
		"max_tokens":  512,
		"stream":      false,
	}

	ctx, cancel := context.WithTimeout(r.Context(), 45*time.Second)
	defer cancel()

	resp, err := doUpstreamWithFailover(ctx, payload)
	if err != nil {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadGateway)
		json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
		return
	}
	defer resp.Body.Close()

	w.Header().Set("Content-Type", "application/json")
	io.Copy(w, resp.Body)
}

func main() {
	flag.StringVar(&cfgPath, "config", "/etc/dahl-ui/config.json", "Path ke file config.json")
	flag.Parse()

	loadConfig(cfgPath)

	mux := http.NewServeMux()
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/" {
			http.NotFound(w, r)
			return
		}
		data, err := webFS.ReadFile("web/index.html")
		if err != nil {
			http.Error(w, "UI tidak ditemukan", http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Write(data)
	})
	mux.HandleFunc("/api/config", handleConfig)
	mux.HandleFunc("/api/chat", handleChat)
	mux.HandleFunc("/api/summarize", handleSummarize)

	c := getConfig()
	log.Printf("Dahl Go UI berjalan di http://%s (upstream: %s)", c.ListenAddr, c.UpstreamURL)
	if err := http.ListenAndServe(c.ListenAddr, mux); err != nil {
		log.Fatal(err)
	}
}
