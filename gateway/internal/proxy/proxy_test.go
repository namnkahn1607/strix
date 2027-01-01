package proxy

import (
	"bytes"
	"context"
	"errors"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"strix/internal/engine"
	"strix/internal/pb"
)

type fakeChecker struct {
	fn func(ctx context.Context, prompt string) (engine.CheckResult, error)
}

func (f fakeChecker) Check(ctx context.Context, prompt string) (engine.CheckResult, error) {
	return f.fn(ctx, prompt)
}

type recordedWrite struct {
	nodeID  uint32
	payload []byte
}

type fakeWriter struct {
	mu     sync.Mutex
	writes []recordedWrite
}

func (f *fakeWriter) Enqueue(nodeID uint32, payload []byte) bool {
	f.mu.Lock()
	f.writes = append(f.writes, recordedWrite{
		nodeID:  nodeID,
		payload: append([]byte(nil), payload...),
	})
	f.mu.Unlock()
	return true
}

func (f *fakeWriter) snapshot() []recordedWrite {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make([]recordedWrite, len(f.writes))
	copy(out, f.writes)
	return out
}

type fakeReady struct {
	ready bool
}

func (f fakeReady) Ready(context.Context) bool {
	return f.ready
}

func discardLogger() *slog.Logger {
	return slog.New(slog.NewTextHandler(io.Discard, nil))
}

const validChatReq = `{"model":"mock","messages":[{"role":"user","content":"hello world"}]}`

func postChat(t *testing.T, handler http.HandlerFunc, body string) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	handler(rec, req)
	return rec
}

func TestNewHandlerValidation(t *testing.T) {
	checker := fakeChecker{
		fn: func(context.Context, string) (engine.CheckResult, error) { return engine.CheckResult{}, nil },
	}
	writer := &fakeWriter{}

	tests := []struct {
		name    string
		checker CacheChecker
		writer  CacheWriter
		url     string
	}{
		{"nil checker", nil, writer, "http://127.0.0.1:8081"},
		{"nil writer", checker, nil, "http://127.0.0.1:8081"},
		{"empty url", checker, writer, ""},
		{"invalid url", checker, writer, "://bad"},
		{"unsupported scheme", checker, writer, "ftp://127.0.0.1:8081"},
		{"missing host", checker, writer, "http:///nohost"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := NewHandler(tc.checker, tc.writer, HandlerConfig{UpstreamURL: tc.url}); err == nil {
				t.Fatalf("expected error for %s, got nil", tc.name)
			}
		})
	}
}

func TestChatCompletionsHit(t *testing.T) {
	var upstreamCalls atomic.Int64
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		upstreamCalls.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(upstream.Close)

	cached := []byte(`{"choices":[{"message":{"role":"assistant","content":"abc|"}}]} `)
	checker := fakeChecker{fn: func(_ context.Context, prompt string) (engine.CheckResult, error) {
		if prompt != "hello world" {
			t.Errorf("got prompt %q, want %q", prompt, "hello world")
		}
		return engine.CheckResult{
			State:         pb.CacheState_CACHE_STATE_HIT,
			NodeID:        7,
			CachedPayload: cached,
		}, nil
	}}
	writer := &fakeWriter{}

	h, err := NewHandler(checker, writer, HandlerConfig{UpstreamURL: upstream.URL, Logger: discardLogger()})
	if err != nil {
		t.Fatalf("NewHandler: %v", err)
	}

	rec := postChat(t, h.HandleChatCompletions, validChatReq)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	if got := rec.Header().Get(HeaderStrixCache); got != CacheStatusHit {
		t.Fatalf("%s = %q, want %q", HeaderStrixCache, got, CacheStatusHit)
	}
	if !bytes.Equal(rec.Body.Bytes(), cached) {
		t.Fatalf("body = %q, want %q", rec.Body.Bytes(), cached)
	}
	if upstreamCalls.Load() != 0 {
		t.Fatalf("upstream called %d times, want 0", upstreamCalls.Load())
	}
	if len(writer.snapshot()) != 0 {
		t.Fatalf("writer called on HIT")
	}
	if s := h.Stats(); s.Hits != 1 {
		t.Fatalf("stats = %+v, want Hits=1", s)
	}
}

func TestChatCompletionsMissUnderLimit(t *testing.T) {
	payload := bytes.Repeat([]byte("a"), DefaultMaxCacheBytes-1)
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(payload)
	}))
	t.Cleanup(upstream.Close)

	checker := fakeChecker{fn: func(context.Context, string) (engine.CheckResult, error) {
		return engine.CheckResult{State: pb.CacheState_CACHE_STATE_MISS, NodeID: 42}, nil
	}}
	writer := &fakeWriter{}

	h, err := NewHandler(checker, writer, HandlerConfig{UpstreamURL: upstream.URL, Logger: discardLogger()})
	if err != nil {
		t.Fatalf("NewHandler: %v", err)
	}

	rec := postChat(t, h.HandleChatCompletions, validChatReq)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	if got := rec.Header().Get(HeaderStrixCache); got != CacheStatusMiss {
		t.Fatalf("%s = %q, want %q", HeaderStrixCache, got, CacheStatusMiss)
	}
	if !bytes.Equal(rec.Body.Bytes(), payload) {
		t.Fatalf("response body len=%d mismatch", rec.Body.Len())
	}
	writes := writer.snapshot()
	if len(writes) != 1 || writes[0].nodeID != 42 || !bytes.Equal(writes[0].payload, payload) {
		t.Fatalf("unexpected writes: count=%d", len(writes))
	}
	if s := h.Stats(); s.Misses != 1 || s.TooLargeToCache != 0 {
		t.Fatalf("stats = %+v, want Misses=1 TooLargeToCache=0", s)
	}
}

func TestChatCompletionsMissExactLimitNotCached(t *testing.T) {
	payload := bytes.Repeat([]byte("b"), DefaultMaxCacheBytes)
	tests := []struct {
		name    string
		chunked bool
	}{
		{"single write", false},
		{"chunked writes", true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusOK)
				if tc.chunked {
					half := len(payload) / 2
					_, _ = w.Write(payload[:half])
					if fl, ok := w.(http.Flusher); ok {
						fl.Flush()
					}
					_, _ = w.Write(payload[half:])
					return
				}
				_, _ = w.Write(payload)
			}))
			t.Cleanup(upstream.Close)

			checker := fakeChecker{fn: func(context.Context, string) (engine.CheckResult, error) {
				return engine.CheckResult{State: pb.CacheState_CACHE_STATE_MISS, NodeID: 11}, nil
			}}
			writer := &fakeWriter{}

			h, err := NewHandler(checker, writer, HandlerConfig{UpstreamURL: upstream.URL, Logger: discardLogger()})
			if err != nil {
				t.Fatalf("NewHandler: %v", err)
			}

			rec := postChat(t, h.HandleChatCompletions, validChatReq)
			if rec.Code != http.StatusOK {
				t.Fatalf("status = %d, want 200", rec.Code)
			}
			if got := rec.Header().Get(HeaderStrixCache); got != CacheStatusMiss {
				t.Fatalf("%s = %q, want %q", HeaderStrixCache, got, CacheStatusMiss)
			}
			if !bytes.Equal(rec.Body.Bytes(), payload) {
				t.Fatalf("response len=%d, want %d", rec.Body.Len(), len(payload))
			}
			if len(writer.snapshot()) != 0 {
				t.Fatal("expected payload of exact 16 KiB NOT to be cached")
			}
			if s := h.Stats(); s.TooLargeToCache != 1 {
				t.Fatalf("stats = %+v, want TooLargeToCache=1", s)
			}
		})
	}
}

func TestChatCompletionsMissOverLimitStreamedNotCached(t *testing.T) {
	payload := bytes.Repeat([]byte("c"), 64*1024)
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(payload)
	}))
	t.Cleanup(upstream.Close)

	checker := fakeChecker{fn: func(context.Context, string) (engine.CheckResult, error) {
		return engine.CheckResult{State: pb.CacheState_CACHE_STATE_MISS, NodeID: 12}, nil
	}}
	writer := &fakeWriter{}

	h, err := NewHandler(checker, writer, HandlerConfig{UpstreamURL: upstream.URL, Logger: discardLogger()})
	if err != nil {
		t.Fatalf("NewHandler: %v", err)
	}

	rec := postChat(t, h.HandleChatCompletions, validChatReq)
	if rec.Code != http.StatusOK || rec.Header().Get(HeaderStrixCache) != CacheStatusMiss {
		t.Fatalf("unexpected response status=%d cache=%q", rec.Code, rec.Header().Get(HeaderStrixCache))
	}
	if !bytes.Equal(rec.Body.Bytes(), payload) {
		t.Fatalf("response len=%d, want %d", rec.Body.Len(), len(payload))
	}
	if len(writer.snapshot()) != 0 {
		t.Fatal("expected >16 KiB payload NOT to be cached")
	}
	if s := h.Stats(); s.TooLargeToCache != 1 {
		t.Fatalf("stats = %+v, want TooLargeToCache=1", s)
	}
}

func TestChatCompletionsMissUpstreamErrorNotCached(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte("upstream fail"))
	}))
	t.Cleanup(upstream.Close)

	checker := fakeChecker{fn: func(context.Context, string) (engine.CheckResult, error) {
		return engine.CheckResult{State: pb.CacheState_CACHE_STATE_MISS, NodeID: 13}, nil
	}}
	writer := &fakeWriter{}

	h, err := NewHandler(checker, writer, HandlerConfig{UpstreamURL: upstream.URL, Logger: discardLogger()})
	if err != nil {
		t.Fatalf("NewHandler: %v", err)
	}

	rec := postChat(t, h.HandleChatCompletions, validChatReq)
	if rec.Code != http.StatusInternalServerError {
		t.Fatalf("status = %d, want 500", rec.Code)
	}
	if rec.Header().Get(HeaderStrixCache) != CacheStatusMiss {
		t.Fatalf("%s = %q, want %q", HeaderStrixCache, rec.Header().Get(HeaderStrixCache), CacheStatusMiss)
	}
	if rec.Body.String() != "upstream fail" {
		t.Fatalf("body = %q, want %q", rec.Body.String(), "upstream fail")
	}
	if len(writer.snapshot()) != 0 {
		t.Fatal("expected non-2xx upstream response NOT to be cached")
	}
}

func TestChatCompletionsSaturated(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok"))
	}))
	t.Cleanup(upstream.Close)

	checker := fakeChecker{fn: func(context.Context, string) (engine.CheckResult, error) {
		return engine.CheckResult{State: pb.CacheState_CACHE_STATE_SATURATED}, nil
	}}
	writer := &fakeWriter{}

	h, err := NewHandler(checker, writer, HandlerConfig{UpstreamURL: upstream.URL, Logger: discardLogger()})
	if err != nil {
		t.Fatalf("NewHandler: %v", err)
	}

	rec := postChat(t, h.HandleChatCompletions, validChatReq)
	if rec.Code != http.StatusOK || rec.Header().Get(HeaderStrixCache) != CacheStatusBypass {
		t.Fatalf("status=%d cache=%q, want 200 bypass", rec.Code, rec.Header().Get(HeaderStrixCache))
	}
	if len(writer.snapshot()) != 0 {
		t.Fatal("expected SATURATED NOT to enqueue write-back")
	}
	if s := h.Stats(); s.Saturated != 1 {
		t.Fatalf("stats = %+v, want Saturated=1", s)
	}
}

func TestChatCompletionsEngineErrorFailOpen(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok"))
	}))
	t.Cleanup(upstream.Close)

	checker := fakeChecker{fn: func(context.Context, string) (engine.CheckResult, error) {
		return engine.CheckResult{}, errors.New("rpc unavailable")
	}}
	writer := &fakeWriter{}

	h, err := NewHandler(checker, writer, HandlerConfig{UpstreamURL: upstream.URL, Logger: discardLogger()})
	if err != nil {
		t.Fatalf("NewHandler: %v", err)
	}

	rec := postChat(t, h.HandleChatCompletions, validChatReq)
	if rec.Code != http.StatusOK || rec.Header().Get(HeaderStrixCache) != CacheStatusBypass {
		t.Fatalf("status=%d cache=%q, want 200 bypass", rec.Code, rec.Header().Get(HeaderStrixCache))
	}
	if len(writer.snapshot()) != 0 {
		t.Fatal("expected engine error NOT to enqueue write-back")
	}
	if s := h.Stats(); s.Bypasses != 1 {
		t.Fatalf("stats = %+v, want Bypasses=1", s)
	}
}

func TestChatCompletionsUnspecifiedFailOpen(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok"))
	}))
	t.Cleanup(upstream.Close)

	checker := fakeChecker{fn: func(context.Context, string) (engine.CheckResult, error) {
		return engine.CheckResult{State: pb.CacheState_CACHE_STATE_UNSPECIFIED}, nil
	}}
	writer := &fakeWriter{}

	h, err := NewHandler(checker, writer, HandlerConfig{UpstreamURL: upstream.URL, Logger: discardLogger()})
	if err != nil {
		t.Fatalf("NewHandler: %v", err)
	}

	rec := postChat(t, h.HandleChatCompletions, validChatReq)
	if rec.Code != http.StatusOK || rec.Header().Get(HeaderStrixCache) != CacheStatusBypass {
		t.Fatalf("status=%d cache=%q, want 200 bypass", rec.Code, rec.Header().Get(HeaderStrixCache))
	}
	if len(writer.snapshot()) != 0 {
		t.Fatal("expected UNSPECIFIED NOT to enqueue write-back")
	}
	if s := h.Stats(); s.Bypasses != 1 {
		t.Fatalf("stats = %+v, want Bypasses=1", s)
	}
}

func TestChatCompletionsNonCacheableRequestsBypass(t *testing.T) {
	tests := []struct {
		name string
		body string
	}{
		{"multi-turn", `{"model":"mock","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"yo"}]}`},
		{"non-user role", `{"model":"mock","messages":[{"role":"system","content":"be brief"}]}`},
		{"empty content", `{"model":"mock","messages":[{"role":"user","content":""}]}`},
		{"malformed json", `{not-json`},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var gotBody string
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				b, _ := io.ReadAll(r.Body)
				gotBody = string(b)
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte("proxied"))
			}))
			t.Cleanup(upstream.Close)

			var checkCalled atomic.Bool
			checker := fakeChecker{fn: func(context.Context, string) (engine.CheckResult, error) {
				checkCalled.Store(true)
				return engine.CheckResult{}, nil
			}}
			writer := &fakeWriter{}

			h, err := NewHandler(checker, writer, HandlerConfig{UpstreamURL: upstream.URL, Logger: discardLogger()})
			if err != nil {
				t.Fatalf("NewHandler: %v", err)
			}

			rec := postChat(t, h.HandleChatCompletions, tc.body)
			if rec.Code != http.StatusOK || rec.Header().Get(HeaderStrixCache) != CacheStatusBypass {
				t.Fatalf("status=%d cache=%q, want 200 bypass", rec.Code, rec.Header().Get(HeaderStrixCache))
			}
			if checkCalled.Load() {
				t.Fatal("expected Engine Check NOT to be called")
			}
			if gotBody != tc.body {
				t.Fatalf("upstream received %q, want %q", gotBody, tc.body)
			}
			if len(writer.snapshot()) != 0 {
				t.Fatal("expected bypass NOT to enqueue write-back")
			}
		})
	}
}

func TestChatCompletionsRequestTooLarge(t *testing.T) {
	var checkCalled, upstreamCalled atomic.Bool
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		upstreamCalled.Store(true)
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(upstream.Close)

	checker := fakeChecker{fn: func(context.Context, string) (engine.CheckResult, error) {
		checkCalled.Store(true)
		return engine.CheckResult{}, nil
	}}
	writer := &fakeWriter{}

	h, err := NewHandler(checker, writer, HandlerConfig{
		UpstreamURL:     upstream.URL,
		MaxRequestBytes: 32,
		Logger:          discardLogger(),
	})
	if err != nil {
		t.Fatalf("NewHandler: %v", err)
	}

	rec := postChat(t, h.HandleChatCompletions, strings.Repeat("x", 64))
	if rec.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("status = %d, want 413", rec.Code)
	}
	if checkCalled.Load() || upstreamCalled.Load() {
		t.Fatal("expected neither engine nor upstream to be called for oversized request")
	}
}

func TestChatCompletionsUpstreamUnreachable(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	upstreamURL := upstream.URL
	upstream.Close()

	checker := fakeChecker{fn: func(context.Context, string) (engine.CheckResult, error) {
		return engine.CheckResult{State: pb.CacheState_CACHE_STATE_MISS, NodeID: 5}, nil
	}}
	writer := &fakeWriter{}

	h, err := NewHandler(checker, writer, HandlerConfig{UpstreamURL: upstreamURL, Logger: discardLogger()})
	if err != nil {
		t.Fatalf("NewHandler: %v", err)
	}

	rec := postChat(t, h.HandleChatCompletions, validChatReq)
	if rec.Code != http.StatusBadGateway {
		t.Fatalf("status = %d, want 502", rec.Code)
	}
	if s := h.Stats(); s.UpstreamErrors != 1 {
		t.Fatalf("stats = %+v, want UpstreamErrors=1", s)
	}
}

func TestChatCompletionsCompressedUpstreamNotCached(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Encoding", "gzip")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("compressed-bytes"))
	}))
	t.Cleanup(upstream.Close)

	checker := fakeChecker{fn: func(context.Context, string) (engine.CheckResult, error) {
		return engine.CheckResult{State: pb.CacheState_CACHE_STATE_MISS, NodeID: 8}, nil
	}}
	writer := &fakeWriter{}

	h, err := NewHandler(checker, writer, HandlerConfig{UpstreamURL: upstream.URL, Logger: discardLogger()})
	if err != nil {
		t.Fatalf("NewHandler: %v", err)
	}

	rec := postChat(t, h.HandleChatCompletions, validChatReq)
	if rec.Code != http.StatusOK || rec.Body.String() != "compressed-bytes" {
		t.Fatalf("status=%d body=%q", rec.Code, rec.Body.String())
	}
	if len(writer.snapshot()) != 0 {
		t.Fatal("expected Content-Encoding response NOT to be cached")
	}
}

func TestServerHealthReadinessAndMethod(t *testing.T) {
	checker := fakeChecker{
		fn: func(context.Context, string) (engine.CheckResult, error) { return engine.CheckResult{}, nil },
	}
	writer := &fakeWriter{}
	ch, err := NewHandler(checker, writer, HandlerConfig{
		UpstreamURL: "http://127.0.0.1:8081",
		Logger:      discardLogger(),
	})
	if err != nil {
		t.Fatalf("NewHandler: %v", err)
	}

	srv := NewHTTPHandler(ch, fakeReady{ready: true}, ServerConfig{Logger: discardLogger()})

	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("/healthz status = %d, want 200", rec.Code)
	}

	rec = httptest.NewRecorder()
	srv.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/readyz", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("/readyz (ready=true) status = %d, want 200", rec.Code)
	}

	notReadySrv := NewHTTPHandler(ch, fakeReady{ready: false}, ServerConfig{Logger: discardLogger()})
	rec = httptest.NewRecorder()
	notReadySrv.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/readyz", nil))
	if rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("/readyz (ready=false) status = %d, want 503", rec.Code)
	}

	nilReadySrv := NewHTTPHandler(ch, nil, ServerConfig{Logger: discardLogger()})
	rec = httptest.NewRecorder()
	nilReadySrv.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/readyz", nil))
	if rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("/readyz (nil) status = %d, want 503", rec.Code)
	}

	rec = httptest.NewRecorder()
	srv.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/chat/completions", nil))
	if rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("GET /v1/chat/completions status = %d, want 405", rec.Code)
	}
}

func TestServerPanicRecovery(t *testing.T) {
	panicHandler := recoverMiddleware(discardLogger(), http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		panic("boom")
	}))
	rec := httptest.NewRecorder()
	panicHandler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/chat/completions", nil))
	if rec.Code != http.StatusInternalServerError {
		t.Fatalf("status = %d, want 500", rec.Code)
	}
}
