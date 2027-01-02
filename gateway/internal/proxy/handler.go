package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/textproto"
	"net/url"
	"strings"
	"sync/atomic"
	"time"

	"strix/internal/engine"
	"strix/internal/pb"
)

const (
	HeaderStrixCache  = "X-Strix-Cache"
	CacheStatusHit    = "hit"
	CacheStatusMiss   = "miss"
	CacheStatusBypass = "bypass"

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
	HTTPClient      *http.Client  // optional override; builds pooled Transport if nil
	Logger          *slog.Logger  // default slog.Default()
}

type HandlerStats struct {
	Hits            uint64
	Misses          uint64
	Saturated       uint64
	Bypasses        uint64
	UpstreamErrors  uint64
	TooLargeToCache uint64
}

type Handler struct {
	checker         CacheChecker
	writer          CacheWriter
	maxCacheBytes   int
	maxRequestBytes int64
	upstreamURL     *url.URL
	httpClient      *http.Client
	logger          *slog.Logger

	hits            atomic.Uint64
	misses          atomic.Uint64
	saturated       atomic.Uint64
	bypasses        atomic.Uint64
	upstreamErrors  atomic.Uint64
	tooLargeToCache atomic.Uint64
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
	logger := cfg.Logger
	if logger == nil {
		logger = slog.Default()
	}

	httpClient := cfg.HTTPClient
	if httpClient == nil {
		httpClient = &http.Client{
			Transport: &http.Transport{
				Proxy:                 http.ProxyFromEnvironment,
				DialContext:           (&net.Dialer{Timeout: 5 * time.Second, KeepAlive: 30 * time.Second}).DialContext,
				MaxIdleConns:          256,
				MaxIdleConnsPerHost:   256,
				IdleConnTimeout:       90 * time.Second,
				ResponseHeaderTimeout: upstreamTimeout,
				// Keep upstream JSON uncompressed on loopback/LAN and avoid caching
				// Content-Encoding mismatches.
				DisableCompression: true,
			},
		}
	}

	return &Handler{
		checker:         checker,
		writer:          writer,
		upstreamURL:     u,
		maxCacheBytes:   maxCacheBytes,
		maxRequestBytes: maxRequestBytes,
		httpClient:      httpClient,
		logger:          logger,
	}, nil
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatRequest struct {
	Messages []chatMessage `json:"messages"`
}

func extractPrompt(body []byte) (string, bool) {
	var req chatRequest
	if err := json.Unmarshal(body, &req); err != nil {
		return "", false
	}
	if len(req.Messages) != 1 || req.Messages[0].Role != "user" || req.Messages[0].Content == "" {
		return "", false
	}
	return req.Messages[0].Content, true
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

	prompt, cachable := extractPrompt(reqBody)
	if !cachable {
		h.bypasses.Add(1)
		h.forwardToUpstream(w, r, reqBody, CacheStatusBypass, false, 0)
		return
	}

	resp, err := h.checker.Check(r.Context(), prompt)
	if err != nil {
		h.bypasses.Add(1)
		h.logger.Warn("engine check failed, bypassing cache", slog.Any("err", err))
		h.forwardToUpstream(w, r, reqBody, CacheStatusBypass, false, 0)
		return
	}

	switch resp.State {
	case pb.CacheState_CACHE_STATE_HIT:
		h.hits.Add(1)
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set(HeaderStrixCache, CacheStatusHit)
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(resp.CachedPayload)
	case pb.CacheState_CACHE_STATE_MISS:
		h.misses.Add(1)
		h.forwardToUpstream(w, r, reqBody, CacheStatusMiss, true, resp.NodeID)
	case pb.CacheState_CACHE_STATE_SATURATED:
		h.saturated.Add(1)
		h.forwardToUpstream(w, r, reqBody, CacheStatusBypass, false, 0)
	default:
		h.bypasses.Add(1)
		h.logger.Warn("engine returned unexpected cache state, bypassing", slog.String("state", resp.State.String()))
		h.forwardToUpstream(w, r, reqBody, CacheStatusBypass, false, 0)
	}
}

// boundedBuffer captures written bytes up to limit-1 (strictly < limit).
// Once the limit is reached, it drops its slice immediately so large upstream
// response do not stay buffered in memory.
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

func (h *Handler) forwardToUpstream(
	w http.ResponseWriter,
	r *http.Request,
	reqBody []byte,
	cacheHeader string,
	shouldCache bool,
	nodeID uint32,
) {
	targetURL := *h.upstreamURL
	targetURL.Path = singleJoiningSlash(h.upstreamURL.Path, r.URL.Path)
	targetURL.RawQuery = r.URL.RawQuery

	outReq, err := http.NewRequestWithContext(r.Context(), r.Method, targetURL.String(), bytes.NewReader(reqBody))
	if err != nil {
		h.upstreamErrors.Add(1)
		h.logger.Error("failed building upstream request", slog.Any("err", err))
		http.Error(w, "bad gateway", http.StatusBadGateway)
		return
	}
	outReq.ContentLength = int64(len(reqBody))
	copyHeadersWithoutHopByHop(outReq.Header, r.Header, true)

	//nolint:gosec // G704: upstream scheme/host are fixed at startup; proxy intentionally forwards request path.
	resp, err := h.httpClient.Do(outReq)
	if err != nil {
		if r.Context().Err() != nil {
			return
		}
		h.upstreamErrors.Add(1)
		h.logger.Warn("upstream request failed", slog.Any("err", err))
		var netErr net.Error
		if errors.Is(err, context.DeadlineExceeded) || (errors.As(err, &netErr) && netErr.Timeout()) {
			http.Error(w, "upstream gateway timeout", http.StatusGatewayTimeout)
			return
		}
		http.Error(w, "bad gateway", http.StatusBadGateway)
		return
	}
	defer func() { _ = resp.Body.Close() }()

	copyHeadersWithoutHopByHop(w.Header(), resp.Header, false)
	w.Header().Set(HeaderStrixCache, cacheHeader)
	w.WriteHeader(resp.StatusCode)

	capture := shouldCache &&
		resp.StatusCode >= http.StatusOK &&
		resp.StatusCode < http.StatusMultipleChoices &&
		resp.Header.Get("Content-Encoding") == ""
	if capture {
		capBuf := &boundedBuffer{limit: h.maxCacheBytes}
		if _, copyErr := io.Copy(w, io.TeeReader(resp.Body, capBuf)); copyErr != nil {
			h.logger.Warn("failed streaming upstream response", slog.Any("err", copyErr))
			return
		}
		if capBuf.overflow {
			h.tooLargeToCache.Add(1)
			return
		}
		if len(capBuf.buf) > 0 {
			h.writer.Enqueue(nodeID, capBuf.buf)
		}
		return
	}

	if _, copyErr := io.Copy(w, resp.Body); copyErr != nil {
		h.logger.Warn("failed streaming upstream response", slog.Any("err", copyErr))
	}
}

func (h *Handler) Stats() HandlerStats {
	return HandlerStats{
		Hits:            h.hits.Load(),
		Misses:          h.misses.Load(),
		Saturated:       h.saturated.Load(),
		Bypasses:        h.bypasses.Load(),
		UpstreamErrors:  h.upstreamErrors.Load(),
		TooLargeToCache: h.tooLargeToCache.Load(),
	}
}

// RFC 9110 hop-by-hop headers.
var hopByHopHeaders = map[string]struct{}{
	"Connection":          {},
	"Keep-Alive":          {},
	"Proxy-Authenticate":  {},
	"Proxy-Authorization": {},
	"Te":                  {},
	"Trailer":             {},
	"Transfer-Encoding":   {},
	"Upgrade":             {},
}

func copyHeadersWithoutHopByHop(dst, src http.Header, isRequest bool) {
	connTokens := make(map[string]struct{})
	for _, v := range src.Values("Connection") {
		for token := range strings.SplitSeq(v, ",") {
			if t := strings.TrimSpace(token); t != "" {
				connTokens[textproto.CanonicalMIMEHeaderKey(t)] = struct{}{}
			}
		}
	}

	for k, vals := range src {
		ck := textproto.CanonicalMIMEHeaderKey(k)
		if _, skip := hopByHopHeaders[ck]; skip {
			continue
		}
		if _, skip := connTokens[ck]; skip {
			continue
		}
		if isRequest && (ck == "Host" || ck == "Content-Length" || ck == "Accept-Encoding") {
			continue
		}
		for _, v := range vals {
			dst.Add(k, v)
		}
	}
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
