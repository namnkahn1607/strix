package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"strix/internal/engine"
	"strix/internal/proxy"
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

func parseLogLevel(raw string) (slog.Level, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "debug":
		return slog.LevelDebug, nil
	case "info":
		return slog.LevelInfo, nil
	case "warn":
		return slog.LevelWarn, nil
	case "error":
		return slog.LevelError, nil
	default:
		return 0, fmt.Errorf("invalid -log-level %q (expected debug/info/warn/error)", raw)
	}
}

func parseConfig(args []string, stderr io.Writer) (gatewayConfig, error) {
	fs := flag.NewFlagSet("strix-gateway", flag.ContinueOnError)
	fs.SetOutput(stderr)

	var (
		cfg      gatewayConfig
		levelStr string
	)
	fs.StringVar(&cfg.listenAddr, "listen", ":8080", "HTTP listen address")
	fs.StringVar(&cfg.upstreamURL, "upstream", "http://127.0.0.1:8081", "Upstream LLM base URL")
	fs.StringVar(&cfg.socketPath, "socket", "/tmp/strix.sock", "Engine Unix domain socket path")
	fs.DurationVar(&cfg.checkTimeout, "check-timeout", engine.DefaultCheckTimeout, "Engine Check RPC timeout")
	fs.DurationVar(&cfg.setTimeout, "set-timeout", engine.DefaultSetTimeout, "Engine Set RPC timeout")
	fs.IntVar(&cfg.setWorkers, "set-workers", engine.DefaultWriterWorkers, "Async Set worker pool size")
	fs.IntVar(&cfg.setQueue, "set-queue", engine.DefaultWriterQueueSize, "Async Set job queue capacity")
	fs.IntVar(&cfg.maxCacheBytes, "max-cache-bytes", proxy.DefaultMaxCacheBytes, "Strict upper bound for cached response bytes (< value)")
	fs.Int64Var(&cfg.maxReqBytes, "max-req-bytes", proxy.DefaultMaxRequestBytes, "Maximum incoming HTTP request body bytes")
	fs.DurationVar(&cfg.upstreamTimeout, "upstream-timeout", proxy.DefaultUpstreamTimeout, "Upstream response header timeout")
	fs.DurationVar(&cfg.readinessTimeout, "readiness-timeout", proxy.DefaultReadinessTimeout, "HTTP /readyz probe timeout")
	fs.DurationVar(&cfg.shutdownTimeout, "shutdown-timeout", 5*time.Second, "Graceful shutdown timeout per phase")
	fs.StringVar(&levelStr, "log-level", "info", "Log level (debug, info, warn, error)")

	if err := fs.Parse(args); err != nil {
		return gatewayConfig{}, err
	}

	level, err := parseLogLevel(levelStr)
	if err != nil {
		return gatewayConfig{}, err
	}
	cfg.logLevel = level
	return cfg, nil
}

func run(ctx context.Context, args []string, stderr io.Writer, onListen func(addr string)) error {
	cfg, err := parseConfig(args, stderr)
	if err != nil {
		return err
	}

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

	var lc net.ListenConfig
	lis, err := lc.Listen(ctx, "tcp", cfg.listenAddr)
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

	addr := lis.Addr().String()
	logger.Info("strix gateway listening",
		slog.String("addr", addr),
		slog.String("upstream", cfg.upstreamURL),
		slog.String("socket", cfg.socketPath),
		slog.Int("set_workers", cfg.setWorkers),
		slog.Int("set_queue", cfg.setQueue),
		slog.Int("max_cache_bytes", cfg.maxCacheBytes))
	if onListen != nil {
		onListen(addr)
	}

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

	if err := run(sigCtx, os.Args[1:], os.Stderr, nil); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			os.Exit(0)
		}
		fmt.Fprintf(os.Stderr, "strix-gateway: %v\n", err)
		os.Exit(1)
	}
}
