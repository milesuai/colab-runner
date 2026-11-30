package main

import (
	"os"
	"strings"
	"testing"

	"github.com/milesuai/colab-runner/internal/config"
)

func TestFormatVersion(t *testing.T) {
	origVer, origCommit, origDate := version, commit, date
	t.Cleanup(func() {
		version, commit, date = origVer, origCommit, origDate
	})

	version, commit, date = "0.1.0", "", ""
	if got := formatVersion(); got != "colab-runner v0.1.0" {
		t.Fatalf("got %q, want %q", got, "colab-runner v0.1.0")
	}

	version, commit, date = "v0.2.3", "abcdef123456", "2026-11-30T00:00:00Z"
	if got := formatVersion(); got != "colab-runner v0.2.3 (abcdef1, 2026-11-30T00:00:00Z)" {
		t.Fatalf("got %q", got)
	}
}

func TestEnsureLiveControlWatchdogProtectsLegacyWatchdog(t *testing.T) {
	tmp := t.TempDir()
	store, err := config.NewSessionStore("legacy-live", tmp)
	if err != nil {
		t.Fatalf("NewSessionStore: %v", err)
	}
	// Simulate an active v0.1.0 watchdog (current test PID, ControlVersion == 0).
	if err := store.WritePID(os.Getpid()); err != nil {
		t.Fatalf("WritePID: %v", err)
	}
	if err := store.SaveState(&config.SessionState{
		Session: "legacy-live",
		RunID:   "oldrun",
		Status:  "running",
	}); err != nil {
		t.Fatalf("SaveState: %v", err)
	}

	_, _, err = ensureLiveControlWatchdog(store)
	if err == nil || !strings.Contains(err.Error(), "older colab-runner version") {
		t.Fatalf("expected legacy-version protection error, got: %v", err)
	}

	// Upgrading state ControlVersion to 1 allows live control.
	if err := store.SaveState(&config.SessionState{
		Session:        "legacy-live",
		RunID:          "newrun",
		Status:         "running",
		VMState:        "running",
		ControlVersion: config.ControlProtocolVersion,
	}); err != nil {
		t.Fatalf("SaveState v1: %v", err)
	}
	pid, st, err := ensureLiveControlWatchdog(store)
	if err != nil || pid != os.Getpid() || st.VMState != "running" {
		t.Fatalf("expected success for v1 watchdog, got pid=%d st=%+v err=%v", pid, st, err)
	}
}
