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
	"strings"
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
	cfg      Config
	keyIndex uint64
)

func loadConfig(path string) {
	cfg = Config{
		ListenAddr:           "0.0.0.0:8080",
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
		log.Printf("Peringatan: gagal membaca %s (%v), menggunakan konfigurasi default.", path, err)
		return
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		log.Fatalf("Gagal parsing JSON konfigurasi: %v", err)
	}
}

func nextKeyIndex() int {
	if len(cfg.APIKeys) == 0 {
		return 0
	}
	return int(atomic.AddUint64(&keyIndex, 1)-1) % len(cfg.APIKeys)
}

func buildHTTPClient() *http.Client {
	dialer := &net.Dialer{
		Timeout:   time.Duration(cfg.ConnectTimeoutSec) * time.Second,
		KeepAlive: 30 * time.Second,
	}
	return &http.Client{
		Transport: &http.Transport{
			DialContext:           dialer.DialContext,
			TLSHandshakeTimeout:   time.Duration(cfg.ConnectTimeoutSec) * time.Second,
			ResponseHeaderTimeout: time.Duration(cfg.ConnectTimeoutSec) * time.Second,
		},
	}
}

func doUpstreamWithFailover(ctx context.Context, payload map[string]interface{}) (*http.Response, error) {
	if len(cfg.APIKeys) == 0 {
		return nil, fmt.Errorf("tidak ada api_keys yang dikonfigurasi")
	}

	client := buildHTTPClient()
	startIdx := nextKeyIndex()
	var lastErr error

	for attempt := 0; attempt < len(cfg.APIKeys); attempt++ {
		apiKey := cfg.APIKeys[(startIdx+attempt)%len(cfg.APIKeys)]
		bodyBytes, _ := json.Marshal(payload)

		req, err := http.NewRequestWithContext(ctx, http.MethodPost, cfg.UpstreamURL, bytes.NewReader(bodyBytes))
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

		// Jika parameter thinking ditolak upstream (HTTP 400), hapus parameter tersebut dan coba ulang
		if resp.StatusCode == http.StatusBadRequest {
			errBody, _ := io.ReadAll(resp.Body)
			resp.Body.Close()
			if _, hasThinking := payload["thinking"]; hasThinking && strings.Contains(strings.ToLower(string(errBody)), "thinking") {
				delete(payload, "thinking")
				attempt--
				continue
			}
			return nil, fmt.Errorf("upstream 400: %s", string(errBody))
		}

		// Rotasi key jika terkena rate limit (429) atau auth error (401/403)
		if resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden {
			errBody, _ := io.ReadAll(resp.Body)
			resp.Body.Close()
			lastErr = fmt.Errorf("key[%d] gagal HTTP %d: %s", (startIdx+attempt)%len(cfg.APIKeys), resp.StatusCode, string(errBody))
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
	json.NewEncoder(w).Encode(map[string]interface{}{
		"models":        cfg.Models,
		"default_model": cfg.DefaultModel,
		"history_limit": cfg.HistoryLimit,
		"temperature":   cfg.Temperature,
		"max_tokens":    cfg.MaxTokens,
	})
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

	if _, ok := reqData["model"]; !ok || reqData["model"] == "" {
		reqData["model"] = cfg.DefaultModel
	}
	if _, ok := reqData["temperature"]; !ok {
		reqData["temperature"] = cfg.Temperature
	}
	if _, ok := reqData["max_tokens"]; !ok {
		reqData["max_tokens"] = cfg.MaxTokens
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

	// Timer untuk memutus koneksi jika stream macet (mencegah hang 240s)
	idleTimeout := time.Duration(cfg.StreamIdleTimeoutSec) * time.Second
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

	model := body.Model
	if model == "" {
		model = cfg.DefaultModel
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
	configPath := flag.String("config", "/etc/dahl-ui/config.json", "Path ke file config.json")
	flag.Parse()

	loadConfig(*configPath)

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

	log.Printf("Dahl Go UI berjalan di http://%s (upstream: %s)", cfg.ListenAddr, cfg.UpstreamURL)
	if err := http.ListenAndServe(cfg.ListenAddr, mux); err != nil {
		log.Fatal(err)
	}
}
