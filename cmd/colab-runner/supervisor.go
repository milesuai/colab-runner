package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/milesuai/colab-runner/internal/colab"
	"github.com/milesuai/colab-runner/internal/config"
)

const (
	supervisorManagedEnv = "COLAB_RUNNER_SUPERVISED"
	supervisorSessionEnv = "COLAB_RUNNER_SUPERVISED_SESSION"
	supervisorDaemonEnv  = "COLAB_RUNNER_SUPERVISOR_DAEMON"
	launchdManagedEnv    = "COLAB_RUNNER_LAUNCHD_MANAGED"

	// Structured child exit-code contract owned by the supervisor daemon:
	//   0, 1, 64 -> intentional terminal exit (completed, failed job / FATAL / max-restarts, usage/flag error) -> end supervision
	//   75       -> temporary retryable failure (network offline at login/wake, API unreachable, lock busy) -> keep unit & retry
	//   76       -> duplicate child (live sibling watchdog already holds lock) -> keep unit, do not respawn immediately
	//   signals / exit 2 (Go panic) / other crashes -> keep unit & respawn with fast-crash circuit breaker (5 rapid crashes in 10m)
	exitCodeOK             = 0
	exitCodeTerminal       = 1
	exitCodeUsage          = 64
	exitCodeTempFail       = 75
	exitCodeAlreadyRunning = 76

	defaultFastCrashWindow   = 10 * time.Minute
	defaultFastCrashMaxAge   = 60 * time.Second
	defaultFastCrashMaxCount = 5
)

// SupervisorUnit describes one session supervised by the single persistent
// `colab-runner _supervisor` LaunchAgent daemon. Storing full lossless Args in
// a 0600 JSON file completely avoids macOS launchd's ProgramArguments newline
// truncation and eliminates per-session plists (no repeated macOS "Background
// Items Added" notifications).
type SupervisorUnit struct {
	Session   string            `json:"session"`
	Args      []string          `json:"args"`
	WorkDir   string            `json:"work_dir,omitempty"`
	LogPath   string            `json:"log_path"`
	Env       map[string]string `json:"env,omitempty"`
	CreatedAt string            `json:"created_at"`
}

// SupervisorOptions configures the persistent supervisor reconcile loop.
type SupervisorOptions struct {
	StateRoot         string
	Executable        string
	ThrottleInterval  time.Duration
	ReconcileInterval time.Duration
	FastCrashWindow   time.Duration
	FastCrashMaxAge   time.Duration
	FastCrashMaxCount int
	Out               io.Writer
}

func sanitizeSupervisorName(session string) string {
	var b strings.Builder
	for _, r := range strings.TrimSpace(session) {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '-' || r == '_' || r == '.' {
			b.WriteRune(r)
		} else {
			b.WriteByte('-')
		}
	}
	out := strings.Trim(b.String(), ".-_")
	if out == "" {
		return "session"
	}
	return out
}

func resolveStateRoot(stateRoot string) string {
	if strings.TrimSpace(stateRoot) != "" {
		return config.ExpandPath(stateRoot)
	}
	return config.DefaultStateRoot()
}

func supervisorDir(stateRoot string) string {
	return filepath.Join(resolveStateRoot(stateRoot), "_supervisor")
}

func supervisorUnitsDir(stateRoot string) string {
	return filepath.Join(supervisorDir(stateRoot), "units")
}

func supervisorUnitPath(stateRoot, session string) string {
	return filepath.Join(supervisorUnitsDir(stateRoot), sanitizeSupervisorName(session)+".json")
}

func supervisorPIDPath(stateRoot string) string {
	return filepath.Join(supervisorDir(stateRoot), "supervisor.pid")
}

func supervisorLockPath(stateRoot string) string {
	return filepath.Join(supervisorDir(stateRoot), "supervisor.lock")
}

func supervisorLogPath(stateRoot string) string {
	return filepath.Join(supervisorDir(stateRoot), "supervisor.log")
}

// curatedSupervisorDaemonEnv extracts only safe, non-secret runtime environment
// variables for the LaunchAgent plist (~/Library/LaunchAgents/*.plist), stripping
// agent/IDE harness markers (T3_*, CLAUDE*, CODEX*, ANTIGRAVITY*, etc.) and
// omitting all webhooks/credentials/tokens.
func curatedSupervisorDaemonEnv(base []string) map[string]string {
	env := make(map[string]string)
	for _, kv := range base {
		k, v, ok := strings.Cut(kv, "=")
		if !ok || k == "" {
			continue
		}
		if k == "COLAB_RUNNER_LAUNCHD" || k == launchdManagedEnv || k == supervisorManagedEnv || k == supervisorSessionEnv || k == supervisorDaemonEnv {
			continue
		}
		keep := false
		switch k {
		case "HOME", "USER", "LOGNAME", "PATH", "TMPDIR", "SHELL", "LANG", "TERM",
			"SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE",
			"HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy",
			"COLAB_RUNNER_STATE_DIR", "COLAB_RUNNER_CONFIG_DIR", "RCLONE_CONFIG":
			keep = true
		default:
			if strings.HasPrefix(k, "LC_") {
				keep = true
			}
		}
		if keep {
			env[k] = v
		}
	}
	return env
}

// curatedSupervisorUnitEnv builds the curated env persisted inside the owner-only
// 0600 per-session unit file (_supervisor/units/<session>.json). It includes the
// safe daemon runtime vars PLUS colab-runner's session-level env overrides
// (account selection, idle timeout, and webhook URLs, matching config.json's 0600
// trust boundary) so env-derived settings are never lost under --launchd.
func curatedSupervisorUnitEnv(base []string) map[string]string {
	env := curatedSupervisorDaemonEnv(base)
	for _, kv := range base {
		k, v, ok := strings.Cut(kv, "=")
		if !ok || k == "" {
			continue
		}
		switch k {
		case "COLAB_RUNNER_ACCOUNT", "COLAB_RUNNER_ACCOUNTS", "COLAB_IDLE_TIMEOUT",
			"COLAB_SLACK_WEBHOOK_URL", "COLAB_WEBHOOK_URL":
			env[k] = v
		}
	}
	return env
}

func flattenEnvMap(env map[string]string, extra ...string) []string {
	merged := make(map[string]string, len(env)+len(extra))
	for k, v := range env {
		merged[k] = v
	}
	for _, kv := range extra {
		if k, v, ok := strings.Cut(kv, "="); ok && k != "" {
			merged[k] = v
		}
	}
	keys := make([]string, 0, len(merged))
	for k := range merged {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	out := make([]string, 0, len(keys))
	for _, k := range keys {
		out = append(out, k+"="+merged[k])
	}
	return out
}

func saveSupervisorUnit(stateRoot string, unit *SupervisorUnit) (string, error) {
	if unit == nil || strings.TrimSpace(unit.Session) == "" {
		return "", fmt.Errorf("supervisor unit requires non-empty session name")
	}
	if err := config.ValidateSessionName(unit.Session); err != nil {
		return "", err
	}
	dir := supervisorUnitsDir(stateRoot)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return "", fmt.Errorf("create supervisor units dir: %w", err)
	}
	if unit.CreatedAt == "" {
		unit.CreatedAt = time.Now().UTC().Format(time.RFC3339)
	}
	data, err := json.MarshalIndent(unit, "", "  ")
	if err != nil {
		return "", fmt.Errorf("marshal supervisor unit: %w", err)
	}
	path := supervisorUnitPath(stateRoot, unit.Session)
	tmp := fmt.Sprintf("%s.tmp.%d", path, os.Getpid())
	if err := os.WriteFile(tmp, data, 0o600); err != nil {
		return "", fmt.Errorf("write supervisor unit: %w", err)
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return "", fmt.Errorf("install supervisor unit: %w", err)
	}
	return path, nil
}

func loadSupervisorUnit(path string) (*SupervisorUnit, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var unit SupervisorUnit
	if err := json.Unmarshal(data, &unit); err != nil {
		return nil, err
	}
	if strings.TrimSpace(unit.Session) == "" || len(unit.Args) == 0 {
		return nil, fmt.Errorf("invalid supervisor unit %s", path)
	}
	return &unit, nil
}

func hasSupervisorUnit(stateRoot, session string) bool {
	_, err := os.Stat(supervisorUnitPath(stateRoot, session))
	return err == nil
}

func removeSupervisorUnit(stateRoot, session string) bool {
	path := supervisorUnitPath(stateRoot, session)
	err := os.Remove(path)
	return err == nil
}

func listSupervisorUnits(stateRoot string) ([]*SupervisorUnit, error) {
	dir := supervisorUnitsDir(stateRoot)
	entries, err := os.ReadDir(dir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	var units []*SupervisorUnit
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".json") || strings.Contains(e.Name(), ".tmp.") {
			continue
		}
		u, err := loadSupervisorUnit(filepath.Join(dir, e.Name()))
		if err != nil {
			continue
		}
		units = append(units, u)
	}
	sort.Slice(units, func(i, j int) bool { return units[i].Session < units[j].Session })
	return units, nil
}

// supervisorDaemonStatus checks whether the persistent supervisor daemon is currently
// running by testing the kernel advisory flock on supervisor.lock (immune to PID reuse).
// Returns (pid, runningVersion, alive).
func supervisorDaemonStatus(stateRoot string) (int, string, bool) {
	_, held := colab.IsLockHeld(supervisorLockPath(stateRoot))
	if !held {
		return 0, "", false
	}
	data, err := os.ReadFile(supervisorPIDPath(stateRoot))
	if err != nil {
		return 0, "", true
	}
	fields := strings.Fields(strings.TrimSpace(string(data)))
	pid := 0
	ver := ""
	if len(fields) >= 1 {
		pid, _ = strconv.Atoi(fields[0])
	}
	if len(fields) >= 2 {
		ver = fields[1]
	}
	return pid, ver, true
}

func isSupervisorDaemonAlive(stateRoot string) (int, bool) {
	pid, _, alive := supervisorDaemonStatus(stateRoot)
	return pid, alive
}

func isRunningSupervised() bool {
	return os.Getenv(supervisorManagedEnv) == "1" || os.Getenv(launchdManagedEnv) == "1"
}

func appendSessionLogLine(logPath, session, msg string) {
	if strings.TrimSpace(logPath) == "" {
		return
	}
	_ = os.MkdirAll(filepath.Dir(logPath), 0o755)
	f, err := os.OpenFile(logPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return
	}
	defer f.Close()
	_, _ = fmt.Fprintf(f, "[%s] [%s] %s\n", time.Now().Format("2006-01-02 15:04:05"), session, msg)
}

type managedChild struct {
	session      string
	pid          int
	running      bool
	startedAt    time.Time
	respawnAfter time.Time
	restarts     int
	fastCrashes  []time.Time
}

func exitCodeFromWaitErr(waitErr error) (code int, signaled bool) {
	if waitErr == nil {
		return exitCodeOK, false
	}
	var exitErr *exec.ExitError
	if errors.As(waitErr, &exitErr) {
		c := exitErr.ExitCode()
		if c < 0 {
			return c, true // killed by signal (e.g. SIGKILL, SIGSEGV)
		}
		return c, false
	}
	return -1, true
}

// runSupervisorDaemon runs the single persistent supervisor loop that spawns and
// re-attaches supervised session watchdogs. Lifecycle rules:
//   - Unit removed before exit (by child, `stop`, or `supervise --unload`) -> never respawn.
//   - Exit code 0, 1, or 2 (completed, terminal error / max-restarts, flag error) -> daemon removes unit & stops supervising.
//   - Exit code 75 (EX_TEMPFAIL: offline at login/wake, API unreachable, lock busy) -> keep unit & retry after ThrottleInterval.
//   - Exit code 76 (duplicate already-running sibling) -> keep unit, do not respawn while sibling lives.
//   - Signal death (SIGKILL/crash) or unexpected exit code -> keep unit & respawn after ThrottleInterval,
//     protected by a fast-crash circuit breaker (default 5 rapid crashes <60s within 10m -> remove unit).
func runSupervisorDaemon(ctx context.Context, opts SupervisorOptions) error {
	stateRoot := resolveStateRoot(opts.StateRoot)
	if err := os.MkdirAll(supervisorUnitsDir(stateRoot), 0o700); err != nil {
		return fmt.Errorf("init supervisor dirs: %w", err)
	}

	releaseLock, err := colab.AcquireSessionExecLock(ctx, supervisorLockPath(stateRoot), 500*time.Millisecond)
	if err != nil {
		if errors.Is(err, colab.ErrExecLockBusy) {
			// Avoid tight launchd respawn spins if another daemon already owns the lock.
			select {
			case <-time.After(5 * time.Second):
			case <-ctx.Done():
			}
			return nil
		}
		return fmt.Errorf("acquire supervisor lock: %w", err)
	}
	defer releaseLock()

	exe := strings.TrimSpace(opts.Executable)
	if exe == "" {
		var exeErr error
		exe, exeErr = os.Executable()
		if exeErr != nil {
			return fmt.Errorf("resolve supervisor executable: %w", exeErr)
		}
	}
	throttle := opts.ThrottleInterval
	if throttle <= 0 {
		throttle = 15 * time.Second
	}
	reconcileEvery := opts.ReconcileInterval
	if reconcileEvery <= 0 {
		reconcileEvery = 1 * time.Second
	}
	fastCrashWindow := opts.FastCrashWindow
	if fastCrashWindow <= 0 {
		fastCrashWindow = defaultFastCrashWindow
	}
	fastCrashMaxAge := opts.FastCrashMaxAge
	if fastCrashMaxAge <= 0 {
		fastCrashMaxAge = defaultFastCrashMaxAge
	}
	fastCrashMaxCount := opts.FastCrashMaxCount
	if fastCrashMaxCount <= 0 {
		fastCrashMaxCount = defaultFastCrashMaxCount
	}
	out := opts.Out
	if out == nil {
		out = io.Discard
	}

	pidContent := fmt.Sprintf("%d %s\n", os.Getpid(), version)
	pidPath := supervisorPIDPath(stateRoot)
	_ = os.WriteFile(pidPath, []byte(pidContent), 0o600)
	defer func() {
		if cur, err := os.ReadFile(pidPath); err == nil && strings.TrimSpace(string(cur)) == strings.TrimSpace(pidContent) {
			_ = os.Remove(pidPath)
		}
	}()

	var logMu sync.Mutex
	logf := func(format string, args ...any) {
		logMu.Lock()
		defer logMu.Unlock()
		_, _ = fmt.Fprintf(out, "[%s] [supervisor] %s\n", time.Now().Format("2006-01-02 15:04:05"), fmt.Sprintf(format, args...))
	}
	logf("started (pid=%d version=%s state_root=%s exe=%s)", os.Getpid(), version, stateRoot, exe)

	internalWake := make(chan struct{}, 8)
	triggerWake := func() {
		select {
		case internalWake <- struct{}{}:
		default:
		}
	}

	var mu sync.Mutex
	managed := make(map[string]*managedChild)

	reconcile := func() {
		units, err := listSupervisorUnits(stateRoot)
		if err != nil {
			logf("WARN: list units failed: %v", err)
			return
		}
		present := make(map[string]bool, len(units))
		now := time.Now()

		mu.Lock()
		defer mu.Unlock()

		for _, u := range units {
			present[u.Session] = true
			mc := managed[u.Session]
			if mc != nil && mc.running {
				continue
			}

			// Avoid spawning duplicates if a watchdog for this session is already alive
			// (verified via kernel watchdog.lock flock — immune to stale PID reuse after reboot).
			if store, sErr := config.NewSessionStore(u.Session, stateRoot); sErr == nil {
				if livePID, alive := store.IsWatchdogAlive(); alive {
					if mc == nil {
						mc = &managedChild{session: u.Session}
						managed[u.Session] = mc
					}
					mc.pid = livePID
					continue
				}
			}

			if mc != nil && now.Before(mc.respawnAfter) {
				continue
			}

			logPath := u.LogPath
			if strings.TrimSpace(logPath) == "" {
				logPath = filepath.Join(stateRoot, u.Session, "watchdog.log")
			}
			_ = os.MkdirAll(filepath.Dir(logPath), 0o755)
			logFile, openErr := os.OpenFile(logPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
			if openErr != nil {
				logf("WARN: open log %s for session %q failed: %v", logPath, u.Session, openErr)
				continue
			}

			cmd := exec.Command(exe, u.Args...)
			if strings.TrimSpace(u.WorkDir) != "" {
				if fi, statErr := os.Stat(u.WorkDir); statErr == nil && fi.IsDir() {
					cmd.Dir = u.WorkDir
				}
			}
			baseEnv := u.Env
			if len(baseEnv) == 0 {
				baseEnv = curatedSupervisorUnitEnv(os.Environ())
			}
			cmd.Env = flattenEnvMap(baseEnv, supervisorManagedEnv+"=1", supervisorSessionEnv+"="+u.Session)
			cmd.Stdout = logFile
			cmd.Stderr = logFile
			configureDetachedProcess(cmd)

			if startErr := cmd.Start(); startErr != nil {
				_ = logFile.Close()
				logf("WARN: failed to start session %q: %v", u.Session, startErr)
				appendSessionLogLine(logPath, u.Session, fmt.Sprintf("supervisor: failed to start watchdog: %v", startErr))
				if mc == nil {
					mc = &managedChild{session: u.Session}
					managed[u.Session] = mc
				}
				mc.respawnAfter = time.Now().Add(throttle)
				continue
			}
			_ = logFile.Close()

			childPID := cmd.Process.Pid
			startedAt := time.Now()
			if mc == nil {
				mc = &managedChild{session: u.Session}
				managed[u.Session] = mc
			}
			mc.pid = childPID
			mc.running = true
			mc.startedAt = startedAt
			mc.respawnAfter = time.Time{}
			logf("launched session %q watchdog (pid=%d, restarts=%d)", u.Session, childPID, mc.restarts)

			sessName := u.Session
			sessLog := logPath
			go func(c *exec.Cmd, pid int, session, lp string, startT time.Time) {
				waitErr := c.Wait()
				exitCode, signaled := exitCodeFromWaitErr(waitErr)
				lived := time.Since(startT)
				stillSupervised := hasSupervisorUnit(stateRoot, session)

				// 1. Unit already removed (child completed/failed cleanly, `stop`, or `supervise --unload`).
				if !stillSupervised {
					mu.Lock()
					if cur := managed[session]; cur != nil && cur.pid == pid {
						delete(managed, session)
					}
					mu.Unlock()
					logf("session %q supervision ended cleanly (pid=%d exited code=%d)", session, pid, exitCode)
					return
				}

				// 2. Daemon-enforced terminal exit codes (0 = OK, 1 = terminal failure / FATAL, 64 = EX_USAGE flag error).
				// Note: exit code 2 is intentionally NOT terminal because Go runtime panics exit with code 2,
				// so panics fall through to crash respawn + fast-crash circuit breaker.
				if !signaled && (exitCode == exitCodeOK || exitCode == exitCodeTerminal || exitCode == exitCodeUsage) {
					removeSupervisorUnit(stateRoot, session)
					mu.Lock()
					if cur := managed[session]; cur != nil && cur.pid == pid {
						delete(managed, session)
					}
					mu.Unlock()
					msg := fmt.Sprintf("supervisor: watchdog (pid %d) exited with terminal code %d; ending supervision.", pid, exitCode)
					logf("[%s] %s", session, msg)
					if exitCode != exitCodeOK {
						appendSessionLogLine(lp, session, msg)
					}
					return
				}

				// 3. Duplicate child detected live sibling watchdog (exit 76) -> keep unit, do not crash-count.
				if !signaled && exitCode == exitCodeAlreadyRunning {
					mu.Lock()
					if cur := managed[session]; cur != nil && cur.pid == pid {
						cur.running = false
						cur.respawnAfter = time.Now().Add(throttle)
					}
					mu.Unlock()
					logf("session %q duplicate child (pid=%d) yielded to existing live watchdog; unit preserved", session, pid)
					return
				}

				// 4. Explicit temporary retryable failure (exit 75: offline at login/wake, lock busy) -> keep unit & retry without tripping fast-crash breaker.
				if !signaled && exitCode == exitCodeTempFail {
					mu.Lock()
					if cur := managed[session]; cur != nil && cur.pid == pid {
						cur.running = false
						cur.restarts++
						cur.respawnAfter = time.Now().Add(throttle)
					}
					mu.Unlock()
					msg := fmt.Sprintf("supervisor: watchdog (pid %d) deferred due to transient/offline error (exit %d); retrying in %s...", pid, exitCode, throttle)
					logf("[%s] %s", session, msg)
					appendSessionLogLine(lp, session, msg)
					go func() {
						t := time.NewTimer(throttle)
						defer t.Stop()
						select {
						case <-t.C:
							triggerWake()
						case <-ctx.Done():
						}
					}()
					return
				}

				// 5. Unexpected crash / signal death (SIGKILL, SIGSEGV, panic) -> apply fast-crash circuit breaker, else respawn!
				nowT := time.Now()
				tripped := false
				crashCount := 0
				mu.Lock()
				if cur := managed[session]; cur != nil && cur.pid == pid {
					cur.running = false
					if lived < fastCrashMaxAge {
						cutoff := nowT.Add(-fastCrashWindow)
						kept := cur.fastCrashes[:0]
						for _, ts := range cur.fastCrashes {
							if ts.After(cutoff) {
								kept = append(kept, ts)
							}
						}
						kept = append(kept, nowT)
						cur.fastCrashes = kept
						crashCount = len(kept)
						if crashCount >= fastCrashMaxCount {
							tripped = true
							delete(managed, session)
						}
					} else {
						cur.fastCrashes = nil
					}
					if !tripped {
						cur.restarts++
						cur.respawnAfter = nowT.Add(throttle)
					}
				}
				mu.Unlock()

				reason := fmt.Sprintf("exit %d", exitCode)
				if waitErr != nil {
					reason = waitErr.Error()
				}
				if tripped {
					removeSupervisorUnit(stateRoot, session)
					msg := fmt.Sprintf("supervisor: circuit breaker tripped (%d rapid crashes in %s, last: %s); ending supervision to prevent crash loop.", crashCount, fastCrashWindow, reason)
					logf("[%s] %s", session, msg)
					appendSessionLogLine(lp, session, msg)
					return
				}

				msg := fmt.Sprintf("supervisor: watchdog (pid %d) exited unexpectedly (%s); re-attaching in %s...", pid, reason, throttle)
				logf("[%s] %s", session, msg)
				appendSessionLogLine(lp, session, msg)

				go func() {
					t := time.NewTimer(throttle)
					defer t.Stop()
					select {
					case <-t.C:
						triggerWake()
					case <-ctx.Done():
					}
				}()
			}(cmd, childPID, sessName, sessLog, startedAt)
		}

		// Clean up tracking records for sessions whose unit files were removed.
		for sess, mc := range managed {
			if !present[sess] && !mc.running {
				delete(managed, sess)
			}
		}
	}

	reconcile()

	ticker := time.NewTicker(reconcileEvery)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			logf("shutting down (live watchdogs continue independently)")
			return nil
		case <-internalWake:
			reconcile()
		case <-ticker.C:
			reconcile()
		}
	}
}
