package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"strix/internal/engine"
	"strix/internal/pb"
	"time"
)

const (
	DefaultMaxCacheBytes   = 16 * 1024 // strict upper bound
	DefaultMaxRequestBytes = 1 << 20   // 1 MiB
	DefaultUpstreamTimeout = 30 * time.Second
)

type CacheChecker interface {
	Check(ctx context.Context, prompt string) (engine.CheckResult, error)
}

type CacheWriter interface {
	Enqueue(nodeID uint32, payload []byte) bool
}

type HandlerConfig struct {
	MaxCacheBytes   int   // strict upper bound (< MaxCacheBytes); default 16 KiB
	MaxRequestBytes int64 // request body cap; default 1 MiB
	UpstreamURL     string
	UpstreamTimeout time.Duration // http.Transport ResponseHeaderTimeout; default 30s
}

type Handler struct {
	checker         CacheChecker
	writer          CacheWriter
	maxCacheBytes   int
	maxRequestBytes int64
	upstreamURL     *url.URL
	httpClient      *http.Client
}

func NewHandler(checker CacheChecker, writer CacheWriter, cfg HandlerConfig) (*Handler, error) {
	if checker == nil {
		return nil, errors.New("proxy: cache checker must not be nil")
	}
	if writer == nil {
		return nil, errors.New("proxy: cache writer must not be nil")
	}
	u, err := url.Parse(strings.TrimSpace(cfg.UpstreamURL))
	if err != nil {
		return nil, errors.New("proxy: invalid upstream URL: " + err.Error())
	}
	if u.Scheme != "http" && u.Scheme != "https" || u.Host == "" {
		return nil, errors.New("proxy: upstream URL must use http/https scheme with non-empty host")
	}

	maxCacheBytes := cfg.MaxCacheBytes
	if maxCacheBytes <= 0 {
		maxCacheBytes = DefaultMaxCacheBytes
	}
	maxRequestBytes := cfg.MaxRequestBytes
	if maxRequestBytes <= 0 {
		maxRequestBytes = DefaultMaxRequestBytes
	}
	upstreamTimeout := cfg.UpstreamTimeout
	if upstreamTimeout <= 0 {
		upstreamTimeout = DefaultUpstreamTimeout
	}

	return &Handler{
		checker:         checker,
		writer:          writer,
		upstreamURL:     u,
		maxCacheBytes:   maxCacheBytes,
		maxRequestBytes: maxRequestBytes,
		httpClient: &http.Client{
			Transport: &http.Transport{
				Proxy:                 http.ProxyFromEnvironment,
				DialContext:           (&net.Dialer{Timeout: 5 * time.Second, KeepAlive: 30 * time.Second}).DialContext,
				MaxIdleConns:          256,
				MaxIdleConnsPerHost:   256,
				IdleConnTimeout:       90 * time.Second,
				ResponseHeaderTimeout: upstreamTimeout,
			},
		},
	}, nil
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatRequest struct {
	Messages []chatMessage `json:"messages"`
}

func extractPrompt(body []byte) string {
	var req chatRequest
	if err := json.Unmarshal(body, &req); err != nil {
		return ""
	}
	if len(req.Messages) != 1 || req.Messages[0].Role != "user" || req.Messages[0].Content == "" {
		return ""
	}
	return req.Messages[0].Content
}

func (h *Handler) HandleChatCompletions(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, h.maxRequestBytes)
	reqBody, err := io.ReadAll(r.Body)
	if err != nil {
		if _, ok := errors.AsType[*http.MaxBytesError](err); ok {
			http.Error(w, "request body too large", http.StatusRequestEntityTooLarge)
			return
		}
		http.Error(w, "failed to read request body", http.StatusBadRequest)
		return
	}

	prompt := extractPrompt(reqBody)
	resp, err := h.checker.Check(r.Context(), prompt)
	if err != nil {
		h.forwardToUpstream(w, r, reqBody, 0)
		return
	}

	switch resp.State {
	case pb.CacheState_CACHE_STATE_HIT:
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(resp.CachedPayload)
	case pb.CacheState_CACHE_STATE_MISS:
		h.forwardToUpstream(w, r, reqBody, resp.NodeID)
	default:
		h.forwardToUpstream(w, r, reqBody, 0)
	}
}

type boundedBuffer struct {
	limit    int
	buf      []byte
	overflow bool
}

func (b *boundedBuffer) Write(p []byte) (int, error) {
	if b.overflow {
		return len(p), nil
	}
	if len(b.buf)+len(p) >= b.limit {
		b.overflow = true
		b.buf = nil
	} else {
		b.buf = append(b.buf, p...)
	}
	return len(p), nil
}

func (h *Handler) forwardToUpstream(w http.ResponseWriter, r *http.Request, reqBody []byte, nodeID uint32) {
	targetURL := *h.upstreamURL
	targetURL.Path = singleJoiningSlash(h.upstreamURL.Path, r.URL.Path)
	targetURL.RawQuery = r.URL.RawQuery

	outReq, err := http.NewRequestWithContext(r.Context(), r.Method, targetURL.String(), bytes.NewReader(reqBody))
	if err != nil {
		http.Error(w, "bad gateway", http.StatusBadGateway)
		return
	}
	outReq.ContentLength = int64(len(reqBody))

	resp, err := h.httpClient.Do(outReq)
	if err != nil {
		if r.Context().Err() != nil {
			return
		}
		var netErr net.Error
		if errors.Is(err, context.DeadlineExceeded) || (errors.As(err, &netErr) && netErr.Timeout()) {
			http.Error(w, "upstream gateway timeout", http.StatusGatewayTimeout)
			return
		}
		http.Error(w, "bad gateway", http.StatusBadGateway)
		return
	}
	defer func() { _ = resp.Body.Close() }()

	w.WriteHeader(resp.StatusCode)

	if resp.StatusCode >= http.StatusOK && resp.StatusCode < http.StatusMultipleChoices {
		capBuf := &boundedBuffer{limit: h.maxCacheBytes}
		if _, copyErr := io.Copy(w, io.TeeReader(resp.Body, capBuf)); copyErr != nil {
			return
		}
		if capBuf.overflow {
			return
		}
		if len(capBuf.buf) > 0 {
			h.writer.Enqueue(nodeID, capBuf.buf)
		}
		return
	}

	_, _ = io.Copy(w, resp.Body)
}

func singleJoiningSlash(a, b string) string {
	aslash := strings.HasPrefix(a, "/")
	bslash := strings.HasPrefix(b, "/")
	switch {
	case aslash && bslash:
		return a + b[1:]
	case !aslash && !bslash:
		return a + "/" + b
	default:
		return a + b
	}
}
