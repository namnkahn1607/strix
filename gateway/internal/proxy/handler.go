package proxy

import (
	"context"
	"errors"
	"net"
	"net/http"
	"net/url"
	"strings"
	"strix/internal/engine"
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
