package config

import (
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/goccy/go-yaml"
	"github.com/goccy/go-yaml/ast"
)

var (
	// ErrInvalidConfig indicates a config file failed parsing or validation.
	ErrInvalidConfig = errors.New("invalid config")
	// ErrPointerNotFound indicates the config pointer file does not exist.
	ErrPointerNotFound = errors.New("config pointer not found")
	// ErrInvalidPointer indicates the config pointer file or target path is invalid.
	ErrInvalidPointer = errors.New("invalid config pointer")
)

const (
	DefaultGatewayTimeout = 5 * time.Second
	DefaultEngineTimeout  = 3 * time.Second
	DefaultDaemonCap      = 10 * time.Second
)

// Config holds the validated daemon runtime configuration.
type Config struct {
	Gateway  GatewayConfig
	Shutdown ShutdownConfig
}

type GatewayConfig struct {
	ListenAddr string
}

type ShutdownConfig struct {
	GatewayTimeout time.Duration
	EngineTimeout  time.Duration
	DaemonCap      time.Duration
}

// LoadResult pairs a validated Config with non-fatal configuration warnings.
type LoadResult struct {
	Config   Config
	Warnings []string
}

type rawConfig struct {
	Gateway  rawGatewayConfig  `yaml:"gateway"`
	Shutdown rawShutdownConfig `yaml:"shutdown"`
}

type rawGatewayConfig struct {
	ListenAddr string `yaml:"listen_addr"`
}

// Pointer fields distinguish omitted keys (which receive defaults) from
// explicit zero or negative values (which fail validation).
type rawShutdownConfig struct {
	GatewayTimeout *yamlDuration `yaml:"gateway_timeout"`
	EngineTimeout  *yamlDuration `yaml:"engine_timeout"`
	DaemonCap      *yamlDuration `yaml:"daemon_cap"`
}

// yamlDuration enforces string durations (e.g. "5s" or 5s) so bare numbers
// are never silently decoded as nanoseconds.
type yamlDuration time.Duration

func (d *yamlDuration) UnmarshalYAML(node ast.Node) error {
	strNode, ok := node.(*ast.StringNode)
	if !ok {
		return fmt.Errorf("duration must be a string (e.g. \"5s\"), got %s", node.Type())
	}
	parsed, err := time.ParseDuration(strNode.Value)
	if err != nil {
		return fmt.Errorf("invalid duration %q: %w", strNode.Value, err)
	}
	*d = yamlDuration(parsed)
	return nil
}

// Load opens path, parses it as YAML, and validates its contents.
func Load(path string) (LoadResult, error) {
	info, err := os.Stat(path)
	if err != nil {
		return LoadResult{}, fmt.Errorf("stat config %q: %w", path, err)
	}
	if info.IsDir() {
		return LoadResult{}, fmt.Errorf("%w: %q is a directory", ErrInvalidConfig, path)
	}

	f, err := os.Open(path)
	if err != nil {
		return LoadResult{}, fmt.Errorf("open config %q: %w", path, err)
	}
	defer f.Close()

	res, err := Parse(f)
	if err != nil {
		return LoadResult{}, fmt.Errorf("config %q: %w", path, err)
	}
	return res, nil
}

// Parse decodes and validates YAML configuration read from r.
func Parse(r io.Reader) (LoadResult, error) {
	var raw rawConfig
	dec := yaml.NewDecoder(r, yaml.DisallowUnknownField())

	if err := dec.Decode(&raw); err != nil && !errors.Is(err, io.EOF) {
		return LoadResult{}, fmt.Errorf("%w: %w", ErrInvalidConfig, err)
	}

	return validate(raw)
}

func validate(raw rawConfig) (LoadResult, error) {
	cfg := Config{
		Gateway: GatewayConfig{
			ListenAddr: strings.TrimSpace(raw.Gateway.ListenAddr),
		},
		Shutdown: ShutdownConfig{
			GatewayTimeout: DefaultGatewayTimeout,
			EngineTimeout:  DefaultEngineTimeout,
			DaemonCap:      DefaultDaemonCap,
		},
	}

	if err := validateListenAddr(cfg.Gateway.ListenAddr); err != nil {
		return LoadResult{}, fmt.Errorf("%w: %w", ErrInvalidConfig, err)
	}

	if raw.Shutdown.GatewayTimeout != nil {
		cfg.Shutdown.GatewayTimeout = time.Duration(*raw.Shutdown.GatewayTimeout)
	}
	if raw.Shutdown.EngineTimeout != nil {
		cfg.Shutdown.EngineTimeout = time.Duration(*raw.Shutdown.EngineTimeout)
	}
	if raw.Shutdown.DaemonCap != nil {
		cfg.Shutdown.DaemonCap = time.Duration(*raw.Shutdown.DaemonCap)
	}

	if cfg.Shutdown.GatewayTimeout <= 0 {
		return LoadResult{}, fmt.Errorf("%w: shutdown.gateway_timeout must be > 0, got %s", ErrInvalidConfig, cfg.Shutdown.GatewayTimeout)
	}
	if cfg.Shutdown.EngineTimeout <= 0 {
		return LoadResult{}, fmt.Errorf("%w: shutdown.engine_timeout must be > 0, got %s", ErrInvalidConfig, cfg.Shutdown.EngineTimeout)
	}
	if cfg.Shutdown.DaemonCap <= 0 {
		return LoadResult{}, fmt.Errorf("%w: shutdown.daemon_cap must be > 0, got %s", ErrInvalidConfig, cfg.Shutdown.DaemonCap)
	}

	var warnings []string
	sum := cfg.Shutdown.GatewayTimeout + cfg.Shutdown.EngineTimeout
	if sum >= cfg.Shutdown.DaemonCap {
		warnings = append(warnings, fmt.Sprintf(
			"shutdown.gateway_timeout (%s) + shutdown.engine_timeout (%s) = %s >= shutdown.daemon_cap (%s)",
			cfg.Shutdown.GatewayTimeout, cfg.Shutdown.EngineTimeout, sum, cfg.Shutdown.DaemonCap,
		))
	}

	return LoadResult{Config: cfg, Warnings: warnings}, nil
}

func validateListenAddr(addr string) error {
	if addr == "" {
		return errors.New("gateway.listen_addr is required")
	}
	host, portStr, err := net.SplitHostPort(addr)
	if err != nil {
		return fmt.Errorf("gateway.listen_addr %q: %w", addr, err)
	}
	if strings.ContainsAny(host, " \t\n\r") {
		return fmt.Errorf("gateway.listen_addr %q: host contains whitespace", addr)
	}
	port, err := strconv.Atoi(portStr)
	if err != nil || port < 0 || port > 65535 {
		return fmt.Errorf("gateway.listen_addr %q: port must be an integer in [0, 65535]", addr)
	}
	return nil
}
