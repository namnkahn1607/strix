package config

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"syscall"
)

const pointerFileName = "config.path"

// DefaultPointerPath resolves $XDG_CONFIG_HOME/strix/config.path, falling back
// to $HOME/.config/strix/config.path when XDG_CONFIG_HOME is unset or empty.
func DefaultPointerPath() (string, error) {
	if xdg := os.Getenv("XDG_CONFIG_HOME"); xdg != "" {
		if !filepath.IsAbs(xdg) {
			return "", fmt.Errorf("%w: XDG_CONFIG_HOME must be absolute, got %q", ErrInvalidPointer, xdg)
		}
		return filepath.Join(xdg, "strix", pointerFileName), nil
	}

	home, err := os.UserHomeDir()
	if err != nil {
		return "", fmt.Errorf("resolve home directory: %w", err)
	}
	return filepath.Join(home, ".config", "strix", pointerFileName), nil
}

// ReadPointer reads and validates the absolute config file path stored at pointerPath.
func ReadPointer(pointerPath string) (string, error) {
	data, err := os.ReadFile(pointerPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return "", ErrPointerNotFound
		}
		return "", fmt.Errorf("read config pointer %q: %w", pointerPath, err)
	}

	target := strings.TrimSpace(string(data))
	if err := validateTargetPath(target); err != nil {
		return "", fmt.Errorf("%w: %w", ErrInvalidPointer, err)
	}
	return filepath.Clean(target), nil
}

// WritePointer atomically writes targetAbsPath to pointerPath using a
// same-directory temporary file, fsync, and rename.
func WritePointer(pointerPath, targetAbsPath string) error {
	if err := validateTargetPath(targetAbsPath); err != nil {
		return fmt.Errorf("%w: %w", ErrInvalidPointer, err)
	}
	cleaned := filepath.Clean(targetAbsPath)

	dir := filepath.Dir(pointerPath)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return fmt.Errorf("create config directory %q: %w", dir, err)
	}

	tmp, err := os.CreateTemp(dir, ".config.path.*.tmp")
	if err != nil {
		return fmt.Errorf("create temp pointer file: %w", err)
	}
	tmpName := tmp.Name()
	committed := false
	defer func() {
		if !committed {
			_ = os.Remove(tmpName)
		}
	}()

	if err := tmp.Chmod(0o600); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("chmod temp pointer file: %w", err)
	}
	if _, err := tmp.WriteString(cleaned + "\n"); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("write temp pointer file: %w", err)
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("fsync temp pointer file: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("close temp pointer file: %w", err)
	}
	if err := os.Rename(tmpName, pointerPath); err != nil {
		return fmt.Errorf("rename temp pointer file to %q: %w", pointerPath, err)
	}
	committed = true

	// Best-effort directory fsync so the rename itself survives power loss.
	if err := syncDir(dir); err != nil {
		return fmt.Errorf("fsync config directory %q: %w", dir, err)
	}
	return nil
}

func validateTargetPath(target string) error {
	if target == "" {
		return errors.New("target path is empty")
	}
	if strings.ContainsAny(target, "\n\r") {
		return errors.New("target path must not contain newlines")
	}
	if !filepath.IsAbs(target) {
		return fmt.Errorf("target path must be absolute, got %q", target)
	}
	return nil
}

func syncDir(dir string) error {
	d, err := os.Open(dir)
	if err != nil {
		return err
	}
	defer d.Close()

	err = d.Sync()
	if errors.Is(err, syscall.EINVAL) || errors.Is(err, syscall.EROFS) {
		return nil
	}
	return err
}

// Store manages the config pointer file and validates referenced YAML configs.
type Store struct {
	pointerPath string
}

// NewStore creates a Store backed by pointerPath.
func NewStore(pointerPath string) *Store { return &Store{pointerPath: pointerPath} }

// NewDefaultStore creates a Store backed by DefaultPointerPath.
func NewDefaultStore() (*Store, error) {
	p, err := DefaultPointerPath()
	if err != nil {
		return nil, err
	}
	return NewStore(p), nil
}

func (s *Store) PointerPath() string   { return s.pointerPath }
func (s *Store) Read() (string, error) { return ReadPointer(s.pointerPath) }

// Set validates targetAbsPath before updating the pointer so an invalid config
// never overwrites a previously valid pointer.
func (s *Store) Set(targetAbsPath string) (LoadResult, error) {
	if err := validateTargetPath(targetAbsPath); err != nil {
		return LoadResult{}, fmt.Errorf("%w: %w", ErrInvalidPointer, err)
	}
	cleaned := filepath.Clean(targetAbsPath)

	res, err := Load(cleaned)
	if err != nil {
		return LoadResult{}, err
	}
	if err := WritePointer(s.pointerPath, cleaned); err != nil {
		return LoadResult{}, err
	}
	return res, nil
}

// LoadCurrent reads the pointer and reloads + re-validates the config file from disk.
func (s *Store) LoadCurrent() (string, LoadResult, error) {
	path, err := ReadPointer(s.pointerPath)
	if err != nil {
		return "", LoadResult{}, err
	}
	res, err := Load(path)
	if err != nil {
		return path, LoadResult{}, err
	}
	return path, res, nil
}
