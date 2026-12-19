package config

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestDefaultPointerPath(t *testing.T) {
	t.Run("uses XDG_CONFIG_HOME when set", func(t *testing.T) {
		tmp := t.TempDir()
		t.Setenv("XDG_CONFIG_HOME", tmp)

		got, err := DefaultPointerPath()
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		want := filepath.Join(tmp, "strix", "config.path")
		if got != want {
			t.Fatalf("got %q, want %q", got, want)
		}
	})

	t.Run("falls back to HOME/.config", func(t *testing.T) {
		tmp := t.TempDir()
		t.Setenv("XDG_CONFIG_HOME", "")
		t.Setenv("HOME", tmp)

		got, err := DefaultPointerPath()
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		want := filepath.Join(tmp, ".config", "strix", "config.path")
		if got != want {
			t.Fatalf("got %q, want %q", got, want)
		}
	})

	t.Run("rejects relative XDG_CONFIG_HOME", func(t *testing.T) {
		t.Setenv("XDG_CONFIG_HOME", "relative/config")

		_, err := DefaultPointerPath()
		if !errors.Is(err, ErrInvalidPointer) {
			t.Fatalf("expected ErrInvalidPointer, got %v", err)
		}
	})
}

func TestReadPointer(t *testing.T) {
	dir := t.TempDir()

	t.Run("missing file returns ErrPointerNotFound", func(t *testing.T) {
		_, err := ReadPointer(filepath.Join(dir, "missing.path"))
		if !errors.Is(err, ErrPointerNotFound) {
			t.Fatalf("expected ErrPointerNotFound, got %v", err)
		}
	})

	invalid := []struct {
		name    string
		content string
	}{
		{"empty", "   \n"},
		{"relative path", "config/strix.yaml\n"},
		{"multiple lines", "/a/one.yaml\n/b/two.yaml\n"},
	}

	for _, tc := range invalid {
		t.Run(tc.name, func(t *testing.T) {
			p := filepath.Join(dir, tc.name+".path")
			if err := os.WriteFile(p, []byte(tc.content), 0o600); err != nil {
				t.Fatalf("write fixture: %v", err)
			}
			_, err := ReadPointer(p)
			if !errors.Is(err, ErrInvalidPointer) {
				t.Fatalf("expected ErrInvalidPointer, got %v", err)
			}
		})
	}
}

func TestWritePointerAtomicAndMode(t *testing.T) {
	xdg := t.TempDir()
	pointerPath := filepath.Join(xdg, "strix", "config.path")

	first := filepath.Join(t.TempDir(), "first.yaml")
	if err := WritePointer(pointerPath, first); err != nil {
		t.Fatalf("write first pointer: %v", err)
	}

	info, err := os.Stat(pointerPath)
	if err != nil {
		t.Fatalf("stat pointer: %v", err)
	}
	if mode := info.Mode().Perm(); mode != 0o600 {
		t.Fatalf("pointer mode got %o, want 0600", mode)
	}

	entries, err := os.ReadDir(filepath.Dir(pointerPath))
	if err != nil {
		t.Fatalf("readdir: %v", err)
	}
	if len(entries) != 1 || entries[0].Name() != "config.path" {
		t.Fatalf("expected only config.path in dir, got %v", entries)
	}

	second := filepath.Join(t.TempDir(), "second.yaml")
	if err := WritePointer(pointerPath, second); err != nil {
		t.Fatalf("overwrite pointer: %v", err)
	}
	got, err := ReadPointer(pointerPath)
	if err != nil {
		t.Fatalf("read pointer: %v", err)
	}
	if got != second {
		t.Fatalf("got %q, want %q", got, second)
	}

	if err := WritePointer(pointerPath, "relative.yaml"); !errors.Is(err, ErrInvalidPointer) {
		t.Fatalf("expected ErrInvalidPointer for relative path, got %v", err)
	}
	if err := WritePointer(pointerPath, "/a\n/b"); !errors.Is(err, ErrInvalidPointer) {
		t.Fatalf("expected ErrInvalidPointer for newline target, got %v", err)
	}
}

func TestStoreSetPreservesOldPointerAndLoadCurrentRereadsDisk(t *testing.T) {
	xdg := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", xdg)

	store, err := NewDefaultStore()
	if err != nil {
		t.Fatalf("NewDefaultStore: %v", err)
	}

	cfgDir := t.TempDir()
	validPath := filepath.Join(cfgDir, "valid.yaml")
	validYAML := `
gateway:
  listen_addr: "127.0.0.1:8080"
`
	if err := os.WriteFile(validPath, []byte(validYAML), 0o600); err != nil {
		t.Fatalf("write valid config: %v", err)
	}

	if _, err := store.Set(validPath); err != nil {
		t.Fatalf("store.Set(valid): %v", err)
	}

	invalidPath := filepath.Join(cfgDir, "invalid.yaml")
	if err := os.WriteFile(invalidPath, []byte("gateway:\n  listen_addr: \"not-a-port\"\n"), 0o600); err != nil {
		t.Fatalf("write invalid config: %v", err)
	}

	if _, err := store.Set(invalidPath); !errors.Is(err, ErrInvalidConfig) {
		t.Fatalf("expected ErrInvalidConfig, got %v", err)
	}

	gotPath, err := store.Read()
	if err != nil {
		t.Fatalf("store.Read: %v", err)
	}
	if gotPath != validPath {
		t.Fatalf("pointer overwritten on invalid config: got %q, want %q", gotPath, validPath)
	}

	// Edit the pointed-to config externally; LoadCurrent must re-read from disk.
	updatedYAML := `
gateway:
  listen_addr: "127.0.0.1:9091"
`
	if err := os.WriteFile(validPath, []byte(updatedYAML), 0o600); err != nil {
		t.Fatalf("update config: %v", err)
	}
	loadedPath, res, err := store.LoadCurrent()
	if err != nil {
		t.Fatalf("LoadCurrent after valid edit: %v", err)
	}
	if loadedPath != validPath {
		t.Fatalf("loadedPath got %q, want %q", loadedPath, validPath)
	}
	if res.Config.Gateway.ListenAddr != "127.0.0.1:9091" {
		t.Fatalf("listen_addr got %q, want 127.0.0.1:9091", res.Config.Gateway.ListenAddr)
	}

	// Corrupt the pointed-to config on disk; LoadCurrent must reject it.
	if err := os.WriteFile(validPath, []byte("gateway:\n  listen_addr: \"\"\n"), 0o600); err != nil {
		t.Fatalf("corrupt config: %v", err)
	}
	_, _, err = store.LoadCurrent()
	if !errors.Is(err, ErrInvalidConfig) {
		t.Fatalf("expected ErrInvalidConfig after disk corruption, got %v", err)
	}
}
