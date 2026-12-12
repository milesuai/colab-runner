//go:build !windows

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/milesuai/colab-runner/internal/config"
	"github.com/milesuai/colab-runner/internal/watchdog"
)

type syncBuf struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (s *syncBuf) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.buf.Write(p)
}

func (s *syncBuf) String() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.buf.String()
}

// TestSupervisorHelperProcess acts as a deterministic mock child watchdog binary
// spawned by runSupervisorDaemon during unit tests.
func TestSupervisorHelperProcess(t *testing.T) {
	mode := os.Getenv("COLAB_TEST_SUPERVISOR_HELPER")
	if mode == "" {
		return
	}
	var childArgs []string
	for i, a := range os.Args {
		if a == "--" {
			childArgs = os.Args[i+1:]
			break
		}
	}
	outDir := os.Getenv("COLAB_TEST_OUT_DIR")
	stateRoot := os.Getenv("COLAB_RUNNER_STATE_DIR")
	session := os.Getenv(supervisorSessionEnv)
	if session == "" {
		session = extractSessionFlagValue(childArgs)
	}

	switch mode {
	case "capture-and-finish":
		payload, _ := json.Marshal(childArgs)
		_ = os.WriteFile(filepath.Join(outDir, "argv.json"), payload, 0o600)
		removeSupervisorUnit(stateRoot, session)
		os.Exit(exitCodeOK)

	case "terminal-fatal-max-restarts":
		countPath := filepath.Join(outDir, "runs.txt")
		f, _ := os.OpenFile(countPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
		if f != nil {
			_, _ = fmt.Fprintf(f, "%d\n", os.Getpid())
			_ = f.Close()
		}
		var buf bytes.Buffer
		err := finishWatchdogRun(session, &buf, 1, errors.New("VM lost and max restarts (0) exceeded"))
		var exitErr *exitCodeError
		if errors.As(err, &exitErr) {
			os.Exit(exitErr.code)
		}
		os.Exit(exitCodeTerminal)

	case "flag-exit-64":
		// Simulates EX_USAGE (exit 64) from a flag parse error without removing unit file itself;
		// daemon MUST treat exit 64 as terminal and remove the unit!
		countPath := filepath.Join(outDir, "runs.txt")
		f, _ := os.OpenFile(countPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
		if f != nil {
			_, _ = fmt.Fprintf(f, "%d\n", os.Getpid())
			_ = f.Close()
		}
		os.Exit(exitCodeUsage)

	case "offline-then-succeed":
		// Run 1 simulates Wi-Fi offline at macOS login/wake (ErrLocalNetworkOffline -> exit 75).
		// Daemon MUST keep unit and retry; Run 2 succeeds cleanly!
		countPath := filepath.Join(outDir, "runs.txt")
		prev, _ := os.ReadFile(countPath)
		runNum := len(strings.Fields(string(prev))) + 1
		f, _ := os.OpenFile(countPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
		if f != nil {
			_, _ = fmt.Fprintf(f, "run=%d\n", runNum)
			_ = f.Close()
		}
		if runNum == 1 {
			var buf bytes.Buffer
			err := finishWatchdogRun(session, &buf, 1, fmt.Errorf("cannot reach Colab API: %w", watchdog.ErrLocalNetworkOffline))
			var exitErr *exitCodeError
			if errors.As(err, &exitErr) {
				os.Exit(exitErr.code)
			}
			os.Exit(exitCodeTerminal)
		}
		removeSupervisorUnit(stateRoot, session)
		_ = os.WriteFile(filepath.Join(outDir, "recovered.ok"), []byte("ok"), 0o600)
		os.Exit(exitCodeOK)

	case "already-running-duplicate":
		// Simulates duplicate child hitting ErrWatchdogAlreadyRunning -> exit 76.
		// MUST NOT delete the live sibling's unit!
		var buf bytes.Buffer
		err := finishWatchdogRun(session, &buf, 1, fmt.Errorf("%w for session %q", config.ErrWatchdogAlreadyRunning, session))
		_ = os.WriteFile(filepath.Join(outDir, "ran.ok"), []byte("ok"), 0o600)
		var exitErr *exitCodeError
		if errors.As(err, &exitErr) {
			os.Exit(exitErr.code)
		}
		os.Exit(exitCodeTerminal)

	case "rapid-crash-loop":
		// Simulates repeated Go runtime panic (exit 2) -> MUST NOT be treated as terminal flag error;
		// respawned and bounded by fast-crash circuit breaker (stops at 3)!
		countPath := filepath.Join(outDir, "runs.txt")
		f, _ := os.OpenFile(countPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
		if f != nil {
			_, _ = fmt.Fprintf(f, "%d\n", os.Getpid())
			_ = f.Close()
		}
		os.Exit(2)

	case "sigkill-then-finish":
		countPath := filepath.Join(outDir, "runs.txt")
		prev, _ := os.ReadFile(countPath)
		runNum := len(strings.Fields(string(prev))) + 1
		f, _ := os.OpenFile(countPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
		if f != nil {
			_, _ = fmt.Fprintf(f, "run=%d pid=%d\n", runNum, os.Getpid())
			_ = f.Close()
		}
		if runNum == 1 {
			_ = os.WriteFile(filepath.Join(outDir, "first.pid"), []byte(strconv.Itoa(os.Getpid())), 0o600)
			time.Sleep(10 * time.Second)
			os.Exit(exitCodeOK)
		}
		removeSupervisorUnit(stateRoot, session)
		_ = os.WriteFile(filepath.Join(outDir, "respawned.ok"), []byte("ok"), 0o600)
		os.Exit(exitCodeOK)
	}
	os.Exit(exitCodeOK)
}

func TestSupervisorPreservesMultiLineCmdAndStopsOnTerminalExit(t *testing.T) {
	stateRoot := t.TempDir()
	outDir := t.TempDir()
	t.Setenv("COLAB_RUNNER_STATE_DIR", stateRoot)

	multiLineCmd := "# Diagnostic B: comment on line 1\nset -euo pipefail\necho \"line 2 && ok\"\npython3 -u train.py --lr 1e-4"
	unit := &SupervisorUnit{
		Session: "vd-multiline",
		Args: []string{
			"-test.run=TestSupervisorHelperProcess",
			"--",
			"start", "-s", "vd-multiline",
			"--cmd", multiLineCmd,
			"--attach-if-running",
		},
		WorkDir: outDir,
		LogPath: filepath.Join(stateRoot, "vd-multiline", "watchdog.log"),
		Env: map[string]string{
			"COLAB_RUNNER_STATE_DIR":       stateRoot,
			"COLAB_TEST_SUPERVISOR_HELPER": "capture-and-finish",
			"COLAB_TEST_OUT_DIR":           outDir,
		},
	}
	if _, err := saveSupervisorUnit(stateRoot, unit); err != nil {
		t.Fatalf("saveSupervisorUnit: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var supLog syncBuf
	done := make(chan error, 1)
	go func() {
		done <- runSupervisorDaemon(ctx, SupervisorOptions{
			StateRoot:         stateRoot,
			Executable:        os.Args[0],
			ThrottleInterval:  50 * time.Millisecond,
			ReconcileInterval: 50 * time.Millisecond,
			Out:               &supLog,
		})
	}()

	argvFile := filepath.Join(outDir, "argv.json")
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if _, err := os.Stat(argvFile); err == nil {
			break
		}
		time.Sleep(30 * time.Millisecond)
	}
	data, err := os.ReadFile(argvFile)
	if err != nil {
		cancel()
		<-done
		t.Fatalf("expected helper child to capture argv.json: %v\nsupervisor log:\n%s", err, supLog.String())
	}
	var gotArgs []string
	if err := json.Unmarshal(data, &gotArgs); err != nil {
		t.Fatalf("unmarshal argv: %v", err)
	}
	foundCmd := ""
	for i := 0; i+1 < len(gotArgs); i++ {
		if gotArgs[i] == "--cmd" {
			foundCmd = gotArgs[i+1]
		}
	}
	if foundCmd != multiLineCmd {
		t.Fatalf("multi-line --cmd corrupted!\ngot:  %q\nwant: %q", foundCmd, multiLineCmd)
	}

	time.Sleep(200 * time.Millisecond)
	if hasSupervisorUnit(stateRoot, "vd-multiline") {
		t.Fatalf("expected unit file removed after terminal exit")
	}
	cancel()
	if err := <-done; err != nil {
		t.Fatalf("runSupervisorDaemon: %v", err)
	}
}

func TestSupervisorDoesNotRespawnAfterMaxRestartsOrFlagError(t *testing.T) {
	for _, tc := range []struct {
		name   string
		helper string
	}{
		{"fatal-max-restarts", "terminal-fatal-max-restarts"},
		{"flag-exit-64", "flag-exit-64"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			stateRoot := t.TempDir()
			outDir := t.TempDir()
			t.Setenv("COLAB_RUNNER_STATE_DIR", stateRoot)

			unit := &SupervisorUnit{
				Session: "vd-" + tc.name,
				Args: []string{
					"-test.run=TestSupervisorHelperProcess",
					"--",
					"start", "-s", "vd-" + tc.name, "--max-restarts", "0", "--cmd", "echo hi",
				},
				WorkDir: outDir,
				LogPath: filepath.Join(stateRoot, "vd-"+tc.name, "watchdog.log"),
				Env: map[string]string{
					"COLAB_RUNNER_STATE_DIR":       stateRoot,
					"COLAB_TEST_SUPERVISOR_HELPER": tc.helper,
					"COLAB_TEST_OUT_DIR":           outDir,
				},
			}
			if _, err := saveSupervisorUnit(stateRoot, unit); err != nil {
				t.Fatalf("saveSupervisorUnit: %v", err)
			}

			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			var supLog syncBuf
			done := make(chan error, 1)
			go func() {
				done <- runSupervisorDaemon(ctx, SupervisorOptions{
					StateRoot:         stateRoot,
					Executable:        os.Args[0],
					ThrottleInterval:  50 * time.Millisecond,
					ReconcileInterval: 50 * time.Millisecond,
					Out:               &supLog,
				})
			}()

			runsPath := filepath.Join(outDir, "runs.txt")
			deadline := time.Now().Add(5 * time.Second)
			for time.Now().Before(deadline) {
				if _, err := os.Stat(runsPath); err == nil {
					break
				}
				time.Sleep(30 * time.Millisecond)
			}
			time.Sleep(300 * time.Millisecond)
			cancel()
			<-done

			raw, err := os.ReadFile(runsPath)
			if err != nil {
				t.Fatalf("read runs.txt: %v\nlog:\n%s", err, supLog.String())
			}
			if lines := strings.Fields(string(raw)); len(lines) != 1 {
				t.Fatalf("expected EXACTLY 1 run after %s, got %d runs: %v\nlog:\n%s", tc.name, len(lines), lines, supLog.String())
			}
			if hasSupervisorUnit(stateRoot, "vd-"+tc.name) {
				t.Fatalf("expected supervisor unit removed after %s", tc.name)
			}
		})
	}
}

func TestSupervisorKeepsUnitAndRetriesOnOfflineExit75(t *testing.T) {
	stateRoot := t.TempDir()
	outDir := t.TempDir()
	t.Setenv("COLAB_RUNNER_STATE_DIR", stateRoot)

	unit := &SupervisorUnit{
		Session: "vd-offline",
		Args: []string{
			"-test.run=TestSupervisorHelperProcess",
			"--",
			"attach", "-s", "vd-offline",
		},
		WorkDir: outDir,
		LogPath: filepath.Join(stateRoot, "vd-offline", "watchdog.log"),
		Env: map[string]string{
			"COLAB_RUNNER_STATE_DIR":       stateRoot,
			"COLAB_TEST_SUPERVISOR_HELPER": "offline-then-succeed",
			"COLAB_TEST_OUT_DIR":           outDir,
		},
	}
	if _, err := saveSupervisorUnit(stateRoot, unit); err != nil {
		t.Fatalf("saveSupervisorUnit: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var supLog syncBuf
	done := make(chan error, 1)
	go func() {
		done <- runSupervisorDaemon(ctx, SupervisorOptions{
			StateRoot:         stateRoot,
			Executable:        os.Args[0],
			ThrottleInterval:  50 * time.Millisecond,
			ReconcileInterval: 50 * time.Millisecond,
			Out:               &supLog,
		})
	}()

	recoveredFile := filepath.Join(outDir, "recovered.ok")
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if _, err := os.Stat(recoveredFile); err == nil {
			break
		}
		time.Sleep(30 * time.Millisecond)
	}
	cancel()
	<-done

	if _, err := os.Stat(recoveredFile); err != nil {
		t.Fatalf("expected retry after offline exit 75 to recover cleanly:\nlog:\n%s", supLog.String())
	}
	if !strings.Contains(supLog.String(), "transient/offline error (exit 75)") {
		t.Fatalf("expected transient/offline retry log:\n%s", supLog.String())
	}
}

func TestSupervisorPreservesUnitOnAlreadyRunningDuplicateExit76(t *testing.T) {
	stateRoot := t.TempDir()
	outDir := t.TempDir()
	t.Setenv("COLAB_RUNNER_STATE_DIR", stateRoot)

	unit := &SupervisorUnit{
		Session: "vd-dup",
		Args: []string{
			"-test.run=TestSupervisorHelperProcess",
			"--",
			"attach", "-s", "vd-dup",
		},
		WorkDir: outDir,
		LogPath: filepath.Join(stateRoot, "vd-dup", "watchdog.log"),
		Env: map[string]string{
			"COLAB_RUNNER_STATE_DIR":       stateRoot,
			"COLAB_TEST_SUPERVISOR_HELPER": "already-running-duplicate",
			"COLAB_TEST_OUT_DIR":           outDir,
		},
	}
	if _, err := saveSupervisorUnit(stateRoot, unit); err != nil {
		t.Fatalf("saveSupervisorUnit: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var supLog syncBuf
	done := make(chan error, 1)
	go func() {
		done <- runSupervisorDaemon(ctx, SupervisorOptions{
			StateRoot:         stateRoot,
			Executable:        os.Args[0],
			ThrottleInterval:  500 * time.Millisecond,
			ReconcileInterval: 50 * time.Millisecond,
			Out:               &supLog,
		})
	}()

	ranFile := filepath.Join(outDir, "ran.ok")
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if _, err := os.Stat(ranFile); err == nil {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	time.Sleep(100 * time.Millisecond)
	cancel()
	<-done

	if !hasSupervisorUnit(stateRoot, "vd-dup") {
		t.Fatalf("duplicate already-running child (exit 76) MUST NOT delete live sibling's unit!\nlog:\n%s", supLog.String())
	}
}

func TestSupervisorFastCrashCircuitBreakerStopsCrashLoop(t *testing.T) {
	stateRoot := t.TempDir()
	outDir := t.TempDir()
	t.Setenv("COLAB_RUNNER_STATE_DIR", stateRoot)

	unit := &SupervisorUnit{
		Session: "vd-crashloop",
		Args: []string{
			"-test.run=TestSupervisorHelperProcess",
			"--",
			"start", "-s", "vd-crashloop", "--cmd", "echo boom",
		},
		WorkDir: outDir,
		LogPath: filepath.Join(stateRoot, "vd-crashloop", "watchdog.log"),
		Env: map[string]string{
			"COLAB_RUNNER_STATE_DIR":       stateRoot,
			"COLAB_TEST_SUPERVISOR_HELPER": "rapid-crash-loop",
			"COLAB_TEST_OUT_DIR":           outDir,
		},
	}
	if _, err := saveSupervisorUnit(stateRoot, unit); err != nil {
		t.Fatalf("saveSupervisorUnit: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var supLog syncBuf
	done := make(chan error, 1)
	go func() {
		done <- runSupervisorDaemon(ctx, SupervisorOptions{
			StateRoot:         stateRoot,
			Executable:        os.Args[0],
			ThrottleInterval:  40 * time.Millisecond,
			ReconcileInterval: 40 * time.Millisecond,
			FastCrashWindow:   time.Minute,
			FastCrashMaxAge:   10 * time.Second,
			FastCrashMaxCount: 3,
			Out:               &supLog,
		})
	}()

	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if !hasSupervisorUnit(stateRoot, "vd-crashloop") {
			break
		}
		time.Sleep(30 * time.Millisecond)
	}
	time.Sleep(150 * time.Millisecond)
	cancel()
	<-done

	if hasSupervisorUnit(stateRoot, "vd-crashloop") {
		t.Fatalf("expected fast-crash circuit breaker to remove unit:\nlog:\n%s", supLog.String())
	}
	raw, _ := os.ReadFile(filepath.Join(outDir, "runs.txt"))
	if runs := len(strings.Fields(string(raw))); runs != 3 {
		t.Fatalf("expected exactly 3 runs before circuit breaker tripped, got %d\nlog:\n%s", runs, supLog.String())
	}
	if !strings.Contains(supLog.String(), "circuit breaker tripped") {
		t.Fatalf("expected circuit breaker log:\n%s", supLog.String())
	}
}

func TestSupervisorRespawnsAfterExternalSIGKILL(t *testing.T) {
	stateRoot := t.TempDir()
	outDir := t.TempDir()
	t.Setenv("COLAB_RUNNER_STATE_DIR", stateRoot)

	unit := &SupervisorUnit{
		Session: "vd-sigkill",
		Args: []string{
			"-test.run=TestSupervisorHelperProcess",
			"--",
			"start", "-s", "vd-sigkill", "--cmd", "echo ok", "--attach-if-running",
		},
		WorkDir: outDir,
		LogPath: filepath.Join(stateRoot, "vd-sigkill", "watchdog.log"),
		Env: map[string]string{
			"COLAB_RUNNER_STATE_DIR":       stateRoot,
			"COLAB_TEST_SUPERVISOR_HELPER": "sigkill-then-finish",
			"COLAB_TEST_OUT_DIR":           outDir,
		},
	}
	if _, err := saveSupervisorUnit(stateRoot, unit); err != nil {
		t.Fatalf("saveSupervisorUnit: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var supLog syncBuf
	done := make(chan error, 1)
	go func() {
		done <- runSupervisorDaemon(ctx, SupervisorOptions{
			StateRoot:         stateRoot,
			Executable:        os.Args[0],
			ThrottleInterval:  60 * time.Millisecond,
			ReconcileInterval: 50 * time.Millisecond,
			Out:               &supLog,
		})
	}()

	firstPIDFile := filepath.Join(outDir, "first.pid")
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if _, err := os.Stat(firstPIDFile); err == nil {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	pidBytes, err := os.ReadFile(firstPIDFile)
	if err != nil {
		cancel()
		<-done
		t.Fatalf("first child never started: %v\nlog:\n%s", err, supLog.String())
	}
	firstPID, _ := strconv.Atoi(strings.TrimSpace(string(pidBytes)))
	if err := syscall.Kill(firstPID, syscall.SIGKILL); err != nil {
		cancel()
		<-done
		t.Fatalf("SIGKILL first child %d: %v", firstPID, err)
	}

	respawnMarker := filepath.Join(outDir, "respawned.ok")
	deadline2 := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline2) {
		if _, err := os.Stat(respawnMarker); err == nil {
			break
		}
		time.Sleep(30 * time.Millisecond)
	}
	cancel()
	<-done

	if _, err := os.Stat(respawnMarker); err != nil {
		t.Fatalf("expected supervisor to respawn after SIGKILL:\nlog:\n%s", supLog.String())
	}
	wdLog, _ := os.ReadFile(filepath.Join(stateRoot, "vd-sigkill", "watchdog.log"))
	if !strings.Contains(string(wdLog), "exited unexpectedly") {
		t.Fatalf("expected unexpected-exit notice in session watchdog.log, got:\n%s", string(wdLog))
	}
}
