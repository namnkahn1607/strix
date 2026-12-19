package config

import (
	"errors"
	"strings"
	"testing"
	"time"
)

func TestParse(t *testing.T) {
	tests := []struct {
		name         string
		yaml         string
		wantCfg      Config
		wantWarnings int
		wantErr      bool
	}{
		{
			name: "minimal valid applies defaults",
			yaml: `
gateway:
  listen_addr: "127.0.0.1:8080"
`,
			wantCfg: Config{
				Gateway: GatewayConfig{ListenAddr: "127.0.0.1:8080"},
				Shutdown: ShutdownConfig{
					GatewayTimeout: DefaultGatewayTimeout,
					EngineTimeout:  DefaultEngineTimeout,
					DaemonCap:      DefaultDaemonCap,
				},
			},
		},
		{
			name: "full valid custom durations",
			yaml: `
gateway:
  listen_addr: "0.0.0.0:9090"
shutdown:
  gateway_timeout: "4s"
  engine_timeout: "2s"
  daemon_cap: "12s"
`,
			wantCfg: Config{
				Gateway: GatewayConfig{ListenAddr: "0.0.0.0:9090"},
				Shutdown: ShutdownConfig{
					GatewayTimeout: 4 * time.Second,
					EngineTimeout:  2 * time.Second,
					DaemonCap:      12 * time.Second,
				},
			},
		},
		{
			name: "ephemeral port accepted",
			yaml: `
gateway:
  listen_addr: ":0"
`,
			wantCfg: Config{
				Gateway: GatewayConfig{ListenAddr: ":0"},
				Shutdown: ShutdownConfig{
					GatewayTimeout: DefaultGatewayTimeout,
					EngineTimeout:  DefaultEngineTimeout,
					DaemonCap:      DefaultDaemonCap,
				},
			},
		},
		{
			name: "ipv6 address accepted",
			yaml: `
gateway:
  listen_addr: "[::1]:8080"
`,
			wantCfg: Config{
				Gateway: GatewayConfig{ListenAddr: "[::1]:8080"},
				Shutdown: ShutdownConfig{
					GatewayTimeout: DefaultGatewayTimeout,
					EngineTimeout:  DefaultEngineTimeout,
					DaemonCap:      DefaultDaemonCap,
				},
			},
		},
		{
			name: "warns when sum equals daemon_cap",
			yaml: `
gateway:
  listen_addr: "127.0.0.1:8080"
shutdown:
  gateway_timeout: "6s"
  engine_timeout: "4s"
  daemon_cap: "10s"
`,
			wantCfg: Config{
				Gateway: GatewayConfig{ListenAddr: "127.0.0.1:8080"},
				Shutdown: ShutdownConfig{
					GatewayTimeout: 6 * time.Second,
					EngineTimeout:  4 * time.Second,
					DaemonCap:      10 * time.Second,
				},
			},
			wantWarnings: 1,
		},
		{
			name: "warns when sum exceeds daemon_cap",
			yaml: `
gateway:
  listen_addr: "127.0.0.1:8080"
shutdown:
  gateway_timeout: "8s"
  engine_timeout: "5s"
  daemon_cap: "10s"
`,
			wantCfg: Config{
				Gateway: GatewayConfig{ListenAddr: "127.0.0.1:8080"},
				Shutdown: ShutdownConfig{
					GatewayTimeout: 8 * time.Second,
					EngineTimeout:  5 * time.Second,
					DaemonCap:      10 * time.Second,
				},
			},
			wantWarnings: 1,
		},
		{
			name:    "empty yaml rejected",
			yaml:    "",
			wantErr: true,
		},
		{
			name: "missing listen_addr rejected",
			yaml: `
shutdown:
  gateway_timeout: "5s"
`,
			wantErr: true,
		},
		{
			name: "invalid listen_addr missing port rejected",
			yaml: `
gateway:
  listen_addr: "127.0.0.1"
`,
			wantErr: true,
		},
		{
			name: "listen_addr port above 65535 rejected",
			yaml: `
gateway:
  listen_addr: "127.0.0.1:70000"
`,
			wantErr: true,
		},
		{
			name: "listen_addr negative port rejected",
			yaml: `
gateway:
  listen_addr: "127.0.0.1:-1"
`,
			wantErr: true,
		},
		{
			name: "listen_addr non-numeric port rejected",
			yaml: `
gateway:
  listen_addr: "127.0.0.1:http"
`,
			wantErr: true,
		},
		{
			name: "unknown top-level field rejected",
			yaml: `
gateway:
  listen_addr: "127.0.0.1:8080"
unknown_key: true
`,
			wantErr: true,
		},
		{
			name: "unknown nested field typo rejected",
			yaml: `
gateway:
  listen_addr: "127.0.0.1:8080"
shutdown:
  gatway_timeout: "5s"
`,
			wantErr: true,
		},
		{
			name: "unquoted string durations accepted",
			yaml: `
gateway:
  listen_addr: 127.0.0.1:8080
shutdown:
  gateway_timeout: 4s
  engine_timeout: 2s
  daemon_cap: 12s
`,
			wantCfg: Config{
				Gateway: GatewayConfig{ListenAddr: "127.0.0.1:8080"},
				Shutdown: ShutdownConfig{
					GatewayTimeout: 4 * time.Second,
					EngineTimeout:  2 * time.Second,
					DaemonCap:      12 * time.Second,
				},
			},
		},
		{
			name: "duplicate yaml key rejected",
			yaml: `
gateway:
  listen_addr: "127.0.0.1:8080"
  listen_addr: "127.0.0.1:9090"
`,
			wantErr: true,
		},
		{
			name: "bare integer duration rejected",
			yaml: `
gateway:
  listen_addr: "127.0.0.1:8080"
shutdown:
  gateway_timeout: 5
`,
			wantErr: true,
		},
		{
			name: "explicit zero gateway_timeout rejected",
			yaml: `
gateway:
  listen_addr: "127.0.0.1:8080"
shutdown:
  gateway_timeout: "0s"
`,
			wantErr: true,
		},
		{
			name: "negative engine_timeout rejected",
			yaml: `
gateway:
  listen_addr: "127.0.0.1:8080"
shutdown:
  engine_timeout: "-1s"
`,
			wantErr: true,
		},
		{
			name: "zero daemon_cap rejected",
			yaml: `
gateway:
  listen_addr: "127.0.0.1:8080"
shutdown:
  daemon_cap: "0s"
`,
			wantErr: true,
		},
		{
			name: "binaries section rejected as unknown field",
			yaml: `
gateway:
  listen_addr: "127.0.0.1:8080"
binaries:
  gateway: "/opt/strix/bin/strix-gateway"
`,
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			res, err := Parse(strings.NewReader(tc.yaml))
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got config %+v", res.Config)
				}
				if !errors.Is(err, ErrInvalidConfig) {
					t.Fatalf("expected ErrInvalidConfig, got %v", err)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if res.Config != tc.wantCfg {
				t.Fatalf("config mismatch:\ngot:  %+v\nwant: %+v", res.Config, tc.wantCfg)
			}
			if len(res.Warnings) != tc.wantWarnings {
				t.Fatalf("warnings mismatch: got %d (%v), want %d", len(res.Warnings), res.Warnings, tc.wantWarnings)
			}
		})
	}
}

func TestLoadDirectoryRejected(t *testing.T) {
	dir := t.TempDir()
	_, err := Load(dir)
	if !errors.Is(err, ErrInvalidConfig) {
		t.Fatalf("expected ErrInvalidConfig for directory, got %v", err)
	}
}
