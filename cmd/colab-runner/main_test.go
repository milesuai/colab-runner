package main

import (
	"errors"
	"os"
	"strings"
	"testing"
	"time"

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

func TestSendControlAndWaitReturnsTypedTimeout(t *testing.T) {
	tmp := t.TempDir()
	store, err := config.NewSessionStore("timeout-test", tmp)
	if err != nil {
		t.Fatalf("NewSessionStore: %v", err)
	}
	if err := store.WritePID(os.Getpid()); err != nil {
		t.Fatalf("WritePID: %v", err)
	}
	if err := store.SaveState(&config.SessionState{
		Session:        "timeout-test",
		RunID:          "run1",
		Status:         "running",
		VMState:        "running",
		ControlVersion: config.ControlProtocolVersion,
	}); err != nil {
		t.Fatalf("SaveState: %v", err)
	}

	_, err = sendControlAndWait(store, &config.ControlCommand{
		ID:     "cmd-t1",
		Action: config.ActionReplace,
	}, 250*time.Millisecond)
	if !errors.Is(err, errControlWaitTimeout) {
		t.Fatalf("expected errControlWaitTimeout, got: %v", err)
	}
}

func TestFormatDiskLineAndTailLinesStr(t *testing.T) {
	normal := formatDiskLine(100.0, 235.7, 135.7)
	if strings.Contains(normal, "LOW DISK") || !strings.Contains(normal, "135.7 GiB free") {
		t.Fatalf("unexpected normal disk line: %q", normal)
	}
	low := formatDiskLine(225.0, 235.7, 10.7)
	if !strings.Contains(low, "[LOW DISK]") {
		t.Fatalf("expected [LOW DISK] warning for <15 GiB free, got: %q", low)
	}
	if got := tailLinesStr("a\nb\nc\nd\n", 2); got != "c\nd" {
		t.Fatalf("tailLinesStr = %q, want %q", got, "c\nd")
	}
}

func TestStripLaunchdAndDetachFlagsAndScrubEnv(t *testing.T) {
	in := []string{"-s", "demo", "-d", "--d", "-detach", "--detach=true", "-launchd", "--launchd", "-supervised", "--supervised=true", "--gpu", "G4", "--cmd", "echo hi"}
	got := stripLaunchdAndDetachFlags(in)
	want := []string{"-s", "demo", "--gpu", "G4", "--cmd", "echo hi"}
	if strings.Join(got, "|") != strings.Join(want, "|") {
		t.Fatalf("stripLaunchdAndDetachFlags = %v, want %v", got, want)
	}
	if !argsContainFlag([]string{"start", "--attach-if-running"}, "--attach-if-running") {
		t.Fatalf("expected argsContainFlag=true for exact flag")
	}
	if !argsContainFlag([]string{"start", "-attach-if-running=true"}, "--attach-if-running") {
		t.Fatalf("expected argsContainFlag=true for single-dash =value flag")
	}
	if argsContainFlag(got, "--attach-if-running") {
		t.Fatalf("expected argsContainFlag=false when absent")
	}
	for _, tc := range []struct {
		args []string
		want string
	}{
		{[]string{"-s", "alpha"}, "alpha"},
		{[]string{"--s", "beta"}, "beta"},
		{[]string{"-session", "gamma"}, "gamma"},
		{[]string{"--session=delta"}, "delta"},
		{[]string{"-session=eps"}, "eps"},
	} {
		if v := extractSessionFlagValue(tc.args); v != tc.want {
			t.Fatalf("extractSessionFlagValue(%v) = %q, want %q", tc.args, v, tc.want)
		}
	}

	baseEnv := []string{
		"PATH=/usr/bin:/bin",
		"HOME=/Users/tester",
		"T3_THREAD_ID=abc",
		"T3_ACP_MCP_NODE=/opt/node",
		"CLAUDECODE=1",
		"CLAUDE_CODE_SSE_PORT=1234",
		"CODEX_THREAD_ID=xyz",
		"ANTIGRAVITY_SESSION=foo",
		"COLAB_RUNNER_LAUNCHD=1",
		"COLAB_RUNNER_STATE_DIR=/tmp/state",
	}
	scrubbed := scrubDetachedEnv(baseEnv)
	joined := "\n" + strings.Join(scrubbed, "\n") + "\n"
	for _, mustKeep := range []string{"\nPATH=/usr/bin:/bin\n", "\nHOME=/Users/tester\n", "\nCOLAB_RUNNER_STATE_DIR=/tmp/state\n"} {
		if !strings.Contains(joined, mustKeep) {
			t.Fatalf("scrubDetachedEnv dropped %q", strings.TrimSpace(mustKeep))
		}
	}
	for _, mustDrop := range []string{"T3_THREAD_ID=", "T3_ACP_MCP_NODE=", "CLAUDECODE=", "CLAUDE_CODE_SSE_PORT=", "CODEX_THREAD_ID=", "ANTIGRAVITY_SESSION=", "COLAB_RUNNER_LAUNCHD="} {
		if strings.Contains(joined, "\n"+mustDrop) {
			t.Fatalf("scrubDetachedEnv failed to strip %q", mustDrop)
		}
	}
}

func TestParseBootstrapStallTimeoutValidation(t *testing.T) {
	if sec, dis, err := parseBootstrapStallTimeout("5m", true); err != nil || dis || sec != 300 {
		t.Fatalf("5m -> (%d, %v, %v), want (300, false, nil)", sec, dis, err)
	}
	if sec, dis, err := parseBootstrapStallTimeout("0", true); err != nil || !dis || sec != 0 {
		t.Fatalf("0 (explicit) -> (%d, %v, %v), want (0, true, nil)", sec, dis, err)
	}
	if sec, dis, err := parseBootstrapStallTimeout("60s", true); err != nil || dis || sec != 60 {
		t.Fatalf("60s -> (%d, %v, %v), want (60, false, nil)", sec, dis, err)
	}
	// L2: Sub-second (500ms) and dangerously tiny (<60s) values must error instead of silently disabling or killing everything!
	if _, _, err := parseBootstrapStallTimeout("500ms", true); err == nil {
		t.Fatalf("expected error for 500ms (must not silently truncate to 0)")
	}
	if _, _, err := parseBootstrapStallTimeout("10s", true); err == nil {
		t.Fatalf("expected error for 10s (< 60s minimum)")
	}
}
