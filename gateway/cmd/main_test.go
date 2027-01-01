package main

import (
	"io"
	"log/slog"
	"testing"
	"time"

	"strix/internal/engine"
	"strix/internal/proxy"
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
