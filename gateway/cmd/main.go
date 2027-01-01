package main

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strix/internal/engine"
	"strix/internal/proxy"
	"syscall"
	"time"
)

type gatewayConfig struct {
	listenAddr       string
	socketPath       string
	upstreamURL      string
	checkTimeout     time.Duration
	setTimeout       time.Duration
	setWorkers       int
	setQueue         int
	maxCacheBytes    int
	maxReqBytes      int64
	upstreamTimeout  time.Duration
	readinessTimeout time.Duration
	shutdownTimeout  time.Duration
	logLevel         slog.Level
}

func run(ctx context.Context, cfg gatewayConfig) error {
	logger := slog.New(slog.NewJSONHandler(os.Stderr, &slog.HandlerOptions{Level: cfg.logLevel}))

	engineClient, err := engine.NewClient(engine.ClientConfig{
		SocketPath:   cfg.socketPath,
		CheckTimeout: cfg.checkTimeout,
		SetTimeout:   cfg.setTimeout,
	})
	if err != nil {
		return fmt.Errorf("init engine client: %w", err)
	}

	writer := engine.NewWriter(engineClient, engine.WriterConfig{
		Workers:    cfg.setWorkers,
		QueueSize:  cfg.setQueue,
		SetTimeout: cfg.setTimeout,
		Logger:     logger,
	})

	closeEngine := func() {
		drainCtx, cancelDrain := context.WithTimeout(context.Background(), cfg.shutdownTimeout)
		defer cancelDrain()
		if drainErr := writer.Close(drainCtx); drainErr != nil {
			logger.Warn("cache writer drain incomplete", slog.Any("err", drainErr))
		}
		if closeErr := engineClient.Close(); closeErr != nil {
			logger.Warn("engine client close error", slog.Any("err", closeErr))
		}
	}

	chatHandler, err := proxy.NewHandler(engineClient, writer, proxy.HandlerConfig{
		UpstreamURL:     cfg.upstreamURL,
		MaxCacheBytes:   cfg.maxCacheBytes,
		MaxRequestBytes: cfg.maxReqBytes,
		UpstreamTimeout: cfg.upstreamTimeout,
		Logger:          logger,
	})
	if err != nil {
		closeEngine()
		return fmt.Errorf("init proxy handler: %w", err)
	}

	httpHandler := proxy.NewHTTPHandler(chatHandler, engineClient, proxy.ServerConfig{
		ReadinessTimeout: cfg.readinessTimeout,
		Logger:           logger,
	})

	lis, err := net.Listen("tcp", cfg.listenAddr)
	if err != nil {
		closeEngine()
		return fmt.Errorf("listen %s: %w", cfg.listenAddr, err)
	}

	// Deliberately omit global WriteTimeout so slow upstream LLM responses are
	// not aborted mid-stream.
	httpSrv := &http.Server{
		Handler:           httpHandler,
		ReadHeaderTimeout: 5 * time.Second,
		IdleTimeout:       90 * time.Second,
	}

	serveErrCh := make(chan error, 1)
	go func() {
		if srvErr := httpSrv.Serve(lis); srvErr != nil && !errors.Is(srvErr, http.ErrServerClosed) {
			serveErrCh <- srvErr
			return
		}
		serveErrCh <- nil
	}()

	var serveErr error
	select {
	case <-ctx.Done():
		logger.Info("shutdown signal received")
	case serveErr = <-serveErrCh:
		if serveErr != nil {
			logger.Error("http server error", slog.Any("err", serveErr))
		}
	}

	// Ordered shutdown: HTTP server -> Set() worker pool drain -> gRPC conn close.
	httpCtx, cancelHTTP := context.WithTimeout(context.Background(), cfg.shutdownTimeout)
	defer cancelHTTP()
	if shutdownErr := httpSrv.Shutdown(httpCtx); shutdownErr != nil {
		logger.Warn("http server shutdown error", slog.Any("err", shutdownErr))
	}
	closeEngine()

	hStats := chatHandler.Stats()
	wStats := writer.Stats()
	logger.Info("strix gateway stopped",
		slog.Uint64("hits", hStats.Hits),
		slog.Uint64("misses", hStats.Misses),
		slog.Uint64("saturated", hStats.Saturated),
		slog.Uint64("bypasses", hStats.Bypasses),
		slog.Uint64("upstream_errors", hStats.UpstreamErrors),
		slog.Uint64("too_large_to_cache", hStats.TooLargeToCache),
		slog.Uint64("set_enqueued", wStats.Enqueued),
		slog.Uint64("set_succeeded", wStats.Succeeded),
		slog.Uint64("set_rejected", wStats.Rejected),
		slog.Uint64("set_failed", wStats.Failed),
		slog.Uint64("set_dropped", wStats.Dropped))

	return serveErr
}

func main() {
	sigCtx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	cfg := gatewayConfig{}

	if err := run(sigCtx, cfg); err != nil {
		fmt.Fprintf(os.Stderr, "strix-gateway: %v\n", err)
		os.Exit(1)
	}
}
