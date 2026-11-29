package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRunConfigNormalizeDefaults(t *testing.T) {
	t.Setenv("COLAB_SLACK_WEBHOOK_URL", "https://hooks.slack.com/services/T/B/X")
	t.Setenv("COLAB_WEBHOOK_URL", "")

	cfg := &RunConfig{
		Session: "train1",
		Cmd:     "python train.py",
	}
	cfg.Normalize()

	if cfg.Workdir != DefaultWorkdir {
		t.Fatalf("workdir=%q, want %q", cfg.Workdir, DefaultWorkdir)
	}
	if cfg.Remote != "gdrive:colab-work/train1" {
		t.Fatalf("remote=%q, want gdrive:colab-work/train1", cfg.Remote)
	}
	if cfg.HeartbeatInterval != 300 || cfg.SyncInterval != 300 || cfg.PollInterval != 30 {
		t.Fatalf("unexpected intervals: hb=%d sync=%d poll=%d", cfg.HeartbeatInterval, cfg.SyncInterval, cfg.PollInterval)
	}
	if cfg.SlackWebhook != "https://hooks.slack.com/services/T/B/X" {
		t.Fatalf("slack webhook env fallback failed: %q", cfg.SlackWebhook)
	}
	if !strings.HasSuffix(cfg.SSHKey, filepath.Join(".ssh", "colab_ed25519")) {
		t.Fatalf("unexpected default SSH key: %q", cfg.SSHKey)
	}
	if len(cfg.RunID) != 12 {
		t.Fatalf("run_id=%q len=%d, want 12", cfg.RunID, len(cfg.RunID))
	}
}

func TestSessionStoreRoundTripAndPID(t *testing.T) {
	tmp := t.TempDir()
	store, err := NewSessionStore("demo", tmp)
	if err != nil {
		t.Fatalf("NewSessionStore: %v", err)
	}

	cfg := &RunConfig{Session: "demo", Cmd: "echo hi"}
	cfg.Normalize()
	if err := store.SaveConfig(cfg); err != nil {
		t.Fatalf("SaveConfig: %v", err)
	}
	loaded, err := store.LoadConfig()
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if loaded.Session != "demo" || loaded.Cmd != "echo hi" || loaded.RunID != cfg.RunID {
		t.Fatalf("config mismatch: %+v", loaded)
	}

	if err := store.WritePID(os.Getpid()); err != nil {
		t.Fatalf("WritePID: %v", err)
	}
	pid, alive := store.IsWatchdogAlive()
	if !alive || pid != os.Getpid() {
		t.Fatalf("expected current pid alive, got pid=%d alive=%v", pid, alive)
	}
	store.ClearPID()
	if _, alive := store.IsWatchdogAlive(); alive {
		t.Fatalf("expected not alive after ClearPID")
	}
}

func TestEnsureDedicatedSSHKeyCreatesIsolatedKey(t *testing.T) {
	tmp := t.TempDir()
	keyPath := filepath.Join(tmp, "colab_ed25519")
	got, err := EnsureDedicatedSSHKey(keyPath)
	if err != nil {
		t.Fatalf("EnsureDedicatedSSHKey: %v", err)
	}
	if got != keyPath {
		t.Fatalf("got %q, want %q", got, keyPath)
	}
	pubBytes, err := os.ReadFile(keyPath + ".pub")
	if err != nil {
		t.Fatalf("read pub: %v", err)
	}
	if !strings.HasPrefix(string(pubBytes), "ssh-ed25519 ") {
		t.Fatalf("expected ed25519 key, got: %q", string(pubBytes))
	}
}
