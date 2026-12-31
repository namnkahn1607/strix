package proxy

import (
	"context"
	"log/slog"
	"net/http"
	"time"
)

const DefaultReadinessTimeout = 200 * time.Millisecond

type ReadinessChecker interface {
	Ready(ctx context.Context) bool
}

type ServerConfig struct {
	ReadinessTimeout time.Duration
	Logger           *slog.Logger
}

func NewHTTPHandler(chatHandler *Handler, ready ReadinessChecker, cfg ServerConfig) http.Handler {
	readinessTimeout := cfg.ReadinessTimeout
	if readinessTimeout <= 0 {
		readinessTimeout = DefaultReadinessTimeout
	}
	logger := cfg.Logger
	if logger == nil {
		logger = slog.Default()
	}

	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", chatHandler.HandleChatCompletions)
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("{\"status\":\"ok\"}\n"))
	})
	mux.HandleFunc("GET /readyz", func(w http.ResponseWriter, r *http.Request) {
		ctx, cancel := context.WithTimeout(r.Context(), readinessTimeout)
		defer cancel()

		w.Header().Set("Content-Type", "application/json")
		if ready != nil && ready.Ready(ctx) {
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte("{\"status\":\"ready\"}\n"))
			return
		}
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write([]byte("{\"status\":\"not_ready\"}\n"))
	})

	return mux
}
