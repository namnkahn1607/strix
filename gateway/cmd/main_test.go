package main

import (
	"bytes"
	"context"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"strix/internal/engine"
	"strix/internal/pb"
	"strix/internal/proxy"

	"google.golang.org/grpc"
)

func TestParseConfigDefaultsAndFlags(t *testing.T) {
	cfg, err := parseConfig(nil, io.Discard)
	if err != nil {
		t.Fatalf("parseConfig(nil): %v", err)
	}
	if cfg.listenAddr != ":8080" ||
		cfg.upstreamURL != "http://127.0.0.1:8081" ||
		cfg.socketPath != "/tmp/strix.sock" ||
		cfg.checkTimeout != engine.DefaultCheckTimeout ||
		cfg.setTimeout != engine.DefaultSetTimeout ||
		cfg.setWorkers != engine.DefaultWriterWorkers ||
		cfg.setQueue != engine.DefaultWriterQueueSize ||
		cfg.maxCacheBytes != proxy.DefaultMaxCacheBytes ||
		cfg.maxReqBytes != proxy.DefaultMaxRequestBytes ||
		cfg.upstreamTimeout != proxy.DefaultUpstreamTimeout ||
		cfg.readinessTimeout != proxy.DefaultReadinessTimeout ||
		cfg.shutdownTimeout != 5*time.Second ||
		cfg.logLevel != slog.LevelInfo {
		t.Fatalf("unexpected defaults: %+v", cfg)
	}

	cfg, err = parseConfig([]string{
		"-listen=127.0.0.1:9090",
		"-upstream=http://127.0.0.1:9091",
		"-socket=/var/run/strix.sock",
		"-set-workers=8",
		"-set-queue=512",
		"-log-level=DEBUG",
	}, io.Discard)
	if err != nil {
		t.Fatalf("parseConfig(custom): %v", err)
	}
	if cfg.listenAddr != "127.0.0.1:9090" ||
		cfg.upstreamURL != "http://127.0.0.1:9091" ||
		cfg.socketPath != "/var/run/strix.sock" ||
		cfg.setWorkers != 8 ||
		cfg.setQueue != 512 ||
		cfg.logLevel != slog.LevelDebug {
		t.Fatalf("unexpected custom config: %+v", cfg)
	}

	if _, err := parseConfig([]string{"-log-level=verbose"}, io.Discard); err == nil {
		t.Fatal("expected error for invalid -log-level, got nil")
	}
}

type statefulCacheServer struct {
	pb.UnimplementedCacheServiceServer
	mu      sync.Mutex
	entries map[string][]byte
	nodeKey map[uint32]string
	setOnce sync.Once
	setDone chan struct{}
}

func (s *statefulCacheServer) Check(_ context.Context, req *pb.CheckRequest) (*pb.CheckResponse, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if payload, ok := s.entries[req.GetPrompt()]; ok {
		return &pb.CheckResponse{
			CheckState:    pb.CacheState_CACHE_STATE_HIT,
			NodeId:        1,
			CachedPayload: payload,
		}, nil
	}
	s.nodeKey[1] = req.GetPrompt()
	return &pb.CheckResponse{
		CheckState: pb.CacheState_CACHE_STATE_MISS,
		NodeId:     1,
	}, nil
}

func (s *statefulCacheServer) Set(_ context.Context, req *pb.SetRequest) (*pb.SetResponse, error) {
	s.mu.Lock()
	if prompt, ok := s.nodeKey[req.GetNodeId()]; ok {
		s.entries[prompt] = append([]byte(nil), req.GetUncachedPayload()...)
	}
	s.mu.Unlock()
	s.setOnce.Do(func() { close(s.setDone) })
	return &pb.SetResponse{Success: true}, nil
}

func TestGatewayEndToEndMissThenHitAndGracefulShutdown(t *testing.T) {
	sockPath := filepath.Join(t.TempDir(), "strix.sock")
	lis, err := net.Listen("unix", sockPath)
	if err != nil {
		t.Fatalf("listen unix: %v", err)
	}
	mockEngine := &statefulCacheServer{
		entries: make(map[string][]byte),
		nodeKey: make(map[uint32]string),
		setDone: make(chan struct{}),
	}
	gs := grpc.NewServer()
	pb.RegisterCacheServiceServer(gs, mockEngine)
	go func() { _ = gs.Serve(lis) }()
	t.Cleanup(func() {
		gs.Stop()
		_ = lis.Close()
	})

	const mockReply = `{"choices":[{"message":{"role":"assistant","content":"deadbeef|pad"}}]}`
	var upstreamCalls atomic.Int64
	mockLLM := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		upstreamCalls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, mockReply)
	}))
	t.Cleanup(mockLLM.Close)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	addrCh := make(chan string, 1)
	doneCh := make(chan error, 1)
	go func() {
		doneCh <- run(ctx, []string{
			"-listen=127.0.0.1:0",
			"-upstream=" + mockLLM.URL,
			"-socket=" + sockPath,
			"-log-level=error",
		}, io.Discard, func(addr string) {
			addrCh <- addr
		})
	}()

	var baseURL string
	select {
	case addr := <-addrCh:
		baseURL = "http://" + addr
	case err := <-doneCh:
		t.Fatalf("gateway exited early: %v", err)
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for gateway to listen")
	}

	httpClient := &http.Client{
		Timeout:   2 * time.Second,
		Transport: &http.Transport{},
	}
	t.Cleanup(httpClient.CloseIdleConnections)

	resp, err := httpClient.Get(baseURL + "/healthz")
	if err != nil {
		t.Fatalf("GET /healthz: %v", err)
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("/healthz status = %d, want 200", resp.StatusCode)
	}

	resp, err = httpClient.Get(baseURL + "/readyz")
	if err != nil {
		t.Fatalf("GET /readyz: %v", err)
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("/readyz status = %d, want 200", resp.StatusCode)
	}

	reqBody := []byte(`{"model":"mock","messages":[{"role":"user","content":"hello"}]}`)
	resp, err = httpClient.Post(baseURL+"/v1/chat/completions", "application/json", bytes.NewReader(reqBody))
	if err != nil {
		t.Fatalf("first POST: %v", err)
	}
	body1, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK || resp.Header.Get(proxy.HeaderStrixCache) != proxy.CacheStatusMiss {
		t.Fatalf("first POST status=%d cache=%q, want 200 miss", resp.StatusCode, resp.Header.Get(proxy.HeaderStrixCache))
	}
	if string(body1) != mockReply {
		t.Fatalf("first POST body = %q, want %q", body1, mockReply)
	}
	if upstreamCalls.Load() != 1 {
		t.Fatalf("upstreamCalls after miss = %d, want 1", upstreamCalls.Load())
	}

	select {
	case <-mockEngine.setDone:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for async Set RPC")
	}

	resp, err = httpClient.Post(baseURL+"/v1/chat/completions", "application/json", bytes.NewReader(reqBody))
	if err != nil {
		t.Fatalf("second POST: %v", err)
	}
	body2, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK || resp.Header.Get(proxy.HeaderStrixCache) != proxy.CacheStatusHit {
		t.Fatalf("second POST status=%d cache=%q, want 200 hit", resp.StatusCode, resp.Header.Get(proxy.HeaderStrixCache))
	}
	if string(body2) != mockReply {
		t.Fatalf("second POST body = %q, want %q", body2, mockReply)
	}
	if upstreamCalls.Load() != 1 {
		t.Fatalf("upstreamCalls after hit = %d, want 1", upstreamCalls.Load())
	}

	cancel()
	select {
	case err := <-doneCh:
		if err != nil {
			t.Fatalf("gateway shutdown returned error: %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for graceful shutdown")
	}
}
