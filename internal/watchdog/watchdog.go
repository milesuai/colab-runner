package watchdog

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"github.com/milesuai/colab-runner/internal/archive"
	"github.com/milesuai/colab-runner/internal/colab"
	"github.com/milesuai/colab-runner/internal/config"
	"github.com/milesuai/colab-runner/internal/notify"
)

// Watchdog supervises a single Colab session: provisioning, Drive restore,
// kernel heartbeat keep-alive, crash recovery, and notifications.
type Watchdog struct {
	Cfg              *config.RunConfig
	Store            *config.SessionStore
	Client           colab.Client
	Notifier         *notify.Notifier
	Out              io.Writer
	SleepFn          func(context.Context, time.Duration) bool // overridable for fast unit tests
	localArchivePath string                                    // set when seeding without Drive sync
}

func New(cfg *config.RunConfig, store *config.SessionStore, client colab.Client, notifier *notify.Notifier, out io.Writer) *Watchdog {
	if out == nil {
		out = os.Stdout
	}
	return &Watchdog{
		Cfg:      cfg,
		Store:    store,
		Client:   client,
		Notifier: notifier,
		Out:      out,
		SleepFn:  sleepCtx,
	}
}

func sleepCtx(ctx context.Context, d time.Duration) bool {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-t.C:
		return true
	}
}

func (w *Watchdog) logf(format string, args ...any) {
	ts := time.Now().Format("2006-01-02 15:04:05")
	_, _ = fmt.Fprintf(w.Out, "[%s] [%s] "+format+"\n", append([]any{ts, w.Cfg.Session}, args...)...)
}

func (w *Watchdog) notify(title, msg string, level notify.Level) {
	if w.Notifier == nil {
		return
	}
	errs := w.Notifier.Send(title, msg, level)
	for _, err := range errs {
		w.logf("notify error: %v", err)
	}
}

// SeedCodeArchive packs either a git archive (--git-repo/--git-ref) or a local directory (--local-dir)
// into a single .tar.gz and uploads it once to <remote>/.colab-runner/code.tar.gz (or keeps it for direct VM upload if --no-drive-sync).
func (w *Watchdog) SeedCodeArchive(ctx context.Context) error {
	if w.Cfg.GitRepo == "" && w.Cfg.LocalDir == "" {
		return nil
	}
	archivePath := filepath.Join(w.Store.Dir, "code.tar.gz")

	if w.Cfg.GitRepo != "" {
		w.logf("exporting git archive from %s at ref %q...", w.Cfg.GitRepo, w.Cfg.GitRef)
		res, err := archive.CreateGitArchive(w.Cfg.GitRepo, w.Cfg.GitRef, archivePath)
		if err != nil {
			return err
		}
		w.Cfg.GitCommit = res.CommitSHA
		_ = w.Store.SaveConfig(w.Cfg)
		w.logf("git archive ready: commit=%s size=%.2f MiB", res.CommitSHA[:minInt(12, len(res.CommitSHA))], float64(res.SizeBytes)/(1024*1024))
	} else {
		w.logf("packing local dir %s into single tar.gz...", w.Cfg.LocalDir)
		count, size, err := archive.PackLocalDir(w.Cfg.LocalDir, archivePath, w.Cfg.Excludes)
		if err != nil {
			return err
		}
		w.logf("packed %d files into %.2f MiB archive", count, float64(size)/(1024*1024))
	}

	if w.Cfg.NoDriveSync {
		w.localArchivePath = archivePath
		return nil
	}

	remoteCode := strings.TrimRight(w.Cfg.Remote, "/") + "/.colab-runner/code.tar.gz"
	w.logf("uploading code archive -> %s", remoteCode)
	up := w.Client.RcloneCopyFile(ctx, archivePath, remoteCode, w.Cfg.RcloneConfig)
	if !up.OK() {
		return fmt.Errorf("rclone code archive upload failed (exit %d): %s %s", up.ExitCode, strings.TrimSpace(up.Stdout), strings.TrimSpace(up.Stderr))
	}
	w.logf("code archive uploaded (1 file, bypasses Drive small-file QPS)")
	return nil
}

// parseGPUCandidates splits a comma-separated GPU preference list like "A100,L4,T4".
// Returns []string{""} when no GPU is requested (CPU/TPU mode).
func parseGPUCandidates(gpuFlag string) []string {
	if strings.TrimSpace(gpuFlag) == "" {
		return []string{""}
	}
	var out []string
	for _, part := range strings.Split(gpuFlag, ",") {
		p := strings.TrimSpace(part)
		if p != "" {
			out = append(out, p)
		}
	}
	if len(out) == 0 {
		return []string{""}
	}
	return out
}

func isPermanentProvisionError(combined string) bool {
	lower := strings.ToLower(combined)
	for _, marker := range []string{
		"unsupported gpu",
		"invalid gpu",
		"invalid value for",
		"no such option",
		"unrecognized arguments",
		"not logged in",
		"invalid_grant",
	} {
		if strings.Contains(lower, marker) {
			return true
		}
	}
	return false
}

func gpuMatchesRequested(requested, actualName string) bool {
	if requested == "" {
		return true
	}
	req := strings.ToUpper(strings.TrimSpace(requested))
	act := strings.ToUpper(actualName)
	switch req {
	case "G4":
		return strings.Contains(act, "RTX PRO 6000") || strings.Contains(act, "BLACKWELL") || strings.Contains(act, "G4")
	default:
		return strings.Contains(act, req)
	}
}

func (w *Watchdog) verifyAcquiredGPU(ctx context.Context, requestedGPU string) (string, bool) {
	if requestedGPU == "" && w.Cfg.MinVRAMGB <= 0 {
		return "", true
	}
	var info *colab.GPUInfo
	var lastDetail string
	// Retry nvidia-smi up to 3 times on transient initial kernel websocket errors
	// so we never throw away a healthy newly-allocated GPU.
	for try := 1; try <= 3; try++ {
		res := w.Client.ExecPython(ctx, w.Cfg.Session, colab.BuildGPUCheckPython(), 30)
		parsed, err := colab.ParseGPUInfo(res.Stdout)
		if res.OK() && err == nil {
			info = parsed
			break
		}
		lastDetail = fmt.Sprintf("failed to inspect GPU via nvidia-smi (try %d/3): %s", try, truncate(lastLine(res.Stderr), 160))
		if try < 3 {
			w.logf("transient GPU probe error; retrying in 3s: %s", lastDetail)
			if !w.SleepFn(ctx, 3*time.Second) {
				return "cancelled", false
			}
		}
	}
	if info == nil {
		return lastDetail, false
	}
	vramGB := info.VRAMMiB / 1024.0
	if !info.HasGPU {
		return fmt.Sprintf("requested GPU %q but VM has no NVIDIA GPU attached", requestedGPU), false
	}
	if requestedGPU != "" && !gpuMatchesRequested(requestedGPU, info.Name) {
		return fmt.Sprintf("requested GPU %q but Colab assigned %q (%.1f GiB)", requestedGPU, info.Name, vramGB), false
	}
	if w.Cfg.MinVRAMGB > 0 && vramGB+0.2 < w.Cfg.MinVRAMGB {
		return fmt.Sprintf("Colab assigned %q with %.1f GiB VRAM (< required --min-vram-gb %.1f)", info.Name, vramGB, w.Cfg.MinVRAMGB), false
	}
	w.logf("GPU verified: %s (%.1f GiB VRAM)", info.Name, vramGB)
	return info.Name, true
}

// acquireVM loops until a Colab VM is allocated and passes GPU/VRAM verification
// (supporting comma-separated GPU fallback order and backoff up to 2 minutes).
func (w *Watchdog) acquireVM(ctx context.Context) (string, error) {
	candidates := parseGPUCandidates(w.Cfg.GPU)
	maxAttempts := w.Cfg.AcquireRetries // 0 means wait indefinitely until ctx cancelled
	baseWait := w.Cfg.AcquireInterval
	if baseWait <= 0 {
		baseWait = 30
	}

	notifiedWaiting := false
	var lastErr string

	for attempt := 1; maxAttempts == 0 || attempt <= maxAttempts; attempt++ {
		for _, gpu := range candidates {
			w.logf("acquiring VM (attempt %d%s, gpu=%q min_vram=%.1fGiB tpu=%q high_mem=%v)...",
				attempt, formatMaxAttempts(maxAttempts), gpu, w.Cfg.MinVRAMGB, w.Cfg.TPU, w.Cfg.HighMem)
			res := w.Client.NewSession(ctx, w.Cfg.Session, gpu, w.Cfg.TPU, w.Cfg.HighMem)
			if res.OK() {
				detail, ok := w.verifyAcquiredGPU(ctx, gpu)
				if ok {
					w.logf("VM acquired (gpu=%q)", gpu)
					return gpu, nil
				}
				lastErr = detail
				w.logf("rejecting mismatched VM (%s); releasing and retrying...", detail)
				_ = w.Client.StopSession(ctx, w.Cfg.Session)
				continue
			}
			combined := strings.TrimSpace(res.Stdout + " " + res.Stderr)
			lastErr = fmt.Sprintf("colab new (gpu=%q) failed (exit %d): %s", gpu, res.ExitCode, truncate(combined, 240))
			w.logf("acquisition failed: %s", lastErr)
			if res.ExitCode == -1 {
				// Clean up any late-arriving assignment if colab new timed out locally.
				_ = w.Client.StopSession(ctx, w.Cfg.Session)
			}
			if isPermanentProvisionError(combined) {
				return "", fmt.Errorf("permanent provisioning error: %s", lastErr)
			}
		}

		if maxAttempts > 0 && attempt >= maxAttempts {
			break
		}

		if !notifiedWaiting {
			notifiedWaiting = true
			w.notify(
				"Waiting for Colab GPU Capacity",
				fmt.Sprintf("Could not acquire %q yet (%s). Retrying automatically...", w.Cfg.GPU, truncate(lastErr, 140)),
				notify.LevelWarning,
			)
		}

		waitSec := minInt(baseWait*attempt, 120)
		w.logf("no capacity available yet; waiting %ds before retry...", waitSec)
		if !w.SleepFn(ctx, time.Duration(waitSec)*time.Second) {
			return "", ctx.Err()
		}
	}

	return "", fmt.Errorf("exhausted %d VM acquisition attempts; last error: %s", maxAttempts, lastErr)
}

func formatMaxAttempts(max int) string {
	if max <= 0 {
		return "/∞"
	}
	return fmt.Sprintf("/%d", max)
}

// ProvisionAndLaunch creates a fresh VM (with GPU acquisition retry/fallback loop),
// uploads rclone.conf, restores the workdir, runs optional --setup, and starts tmux sessions `sync` and `job`.
func (w *Watchdog) ProvisionAndLaunch(ctx context.Context, forceNew bool) error {
	exists, _ := w.Client.SessionExists(ctx, w.Cfg.Session)
	if forceNew && exists {
		w.logf("cleaning up stale session %s before reprovision", w.Cfg.Session)
		_ = w.Client.StopSession(ctx, w.Cfg.Session)
		exists = false
	}

	if !exists {
		if _, err := w.acquireVM(ctx); err != nil {
			return err
		}
	} else {
		w.logf("reusing active VM session %s", w.Cfg.Session)
	}

	rcloneUploaded := false
	if !w.Cfg.NoDriveSync {
		if _, err := os.Stat(w.Cfg.RcloneConfig); err != nil {
			return fmt.Errorf("rclone config not found at %s (run `rclone config` or pass --no-drive-sync): %w", w.Cfg.RcloneConfig, err)
		}
		w.logf("uploading rclone config...")
		up := w.Client.Upload(ctx, w.Cfg.Session, w.Cfg.RcloneConfig, "/content/.colab_runner_rclone.conf")
		if !up.OK() {
			return fmt.Errorf("upload rclone.conf failed (exit %d): %s %s", up.ExitCode, strings.TrimSpace(up.Stdout), strings.TrimSpace(up.Stderr))
		}
		rcloneUploaded = true
	}

	if w.Cfg.NoDriveSync && w.localArchivePath != "" {
		w.logf("uploading code archive directly to VM...")
		upCode := w.Client.Upload(ctx, w.Cfg.Session, w.localArchivePath, "/content/.colab_runner_code.tar.gz")
		if !upCode.OK() {
			return fmt.Errorf("upload code archive failed (exit %d): %s %s", upCode.ExitCode, strings.TrimSpace(upCode.Stdout), strings.TrimSpace(upCode.Stderr))
		}
	}

	w.logf("bootstrapping VM, restoring workdir (%s), and launching tmux job...", w.Cfg.Remote)
	code := colab.BuildBootstrapPython(w.Cfg, rcloneUploaded)
	res := w.Client.ExecPython(ctx, w.Cfg.Session, code, 0)
	if !res.OK() || !strings.Contains(res.Stdout, "BOOTSTRAP_OK") {
		return fmt.Errorf("bootstrap failed (exit %d): %s %s", res.ExitCode, strings.TrimSpace(res.Stdout), strings.TrimSpace(res.Stderr))
	}
	for _, line := range strings.Split(strings.TrimSpace(res.Stdout), "\n") {
		if line != "" && line != "BOOTSTRAP_OK" {
			w.logf("remote: %s", line)
		}
	}
	return nil
}

// Run supervises the job until clean completion, unrecoverable failure, or context cancellation.
// Returns the job's exit code (0 on success) or a non-nil error.
func (w *Watchdog) Run(ctx context.Context) (int, error) {
	if err := w.Store.SaveConfig(w.Cfg); err != nil {
		return 1, fmt.Errorf("save config: %w", err)
	}
	if err := w.Store.WritePID(os.Getpid()); err != nil {
		return 1, fmt.Errorf("write pid: %w", err)
	}
	defer w.Store.ClearPID()

	st := &config.SessionState{
		Session: w.Cfg.Session,
		RunID:   w.Cfg.RunID,
		Status:  "starting",
	}
	_ = w.Store.SaveState(st)

	if err := w.SeedCodeArchive(ctx); err != nil {
		if errors.Is(err, context.Canceled) || ctx.Err() != nil {
			st.Status = "cancelled"
			_ = w.Store.SaveState(st)
			return 0, ctx.Err()
		}
		st.Status = "failed"
		st.LastError = err.Error()
		_ = w.Store.SaveState(st)
		w.notify("Seed Failed", err.Error(), notify.LevelError)
		return 1, err
	}

	if err := w.ProvisionAndLaunch(ctx, false); err != nil {
		if errors.Is(err, context.Canceled) || ctx.Err() != nil {
			st.Status = "cancelled"
			_ = w.Store.SaveState(st)
			return 0, ctx.Err()
		}
		st.Status = "failed"
		st.LastError = err.Error()
		_ = w.Store.SaveState(st)
		w.notify("Startup Failed", err.Error(), notify.LevelError)
		return 1, err
	}

	st.Status = "running"
	st.LastHeartbeatAt = time.Now().Format(time.RFC3339)
	_ = w.Store.SaveState(st)
	w.notify("Started", fmt.Sprintf("Session %q running (run_id=%s, sync=%s)", w.Cfg.Session, w.Cfg.RunID, remoteLabel(w.Cfg)), notify.LevelInfo)

	// Tick at min(poll_interval, heartbeat_interval) so every probe also refreshes Colab's Jupyter kernel liveness.
	tickSec := w.Cfg.PollInterval
	if w.Cfg.HeartbeatInterval < tickSec {
		tickSec = w.Cfg.HeartbeatInterval
	}
	if tickSec < 1 {
		tickSec = 1
	}

	consecutiveFailures := 0
	lastLogTail := ""
	probeCode := colab.BuildProbePython(w.Cfg.Workdir, 15)

	for {
		if !w.SleepFn(ctx, time.Duration(tickSec)*time.Second) {
			w.logf("watchdog interrupted locally (VM left intact unless stopped via `colab-runner stop`)")
			st.Status = "detached"
			_ = w.Store.SaveState(st)
			return 0, ctx.Err()
		}

		res := w.Client.ExecPython(ctx, w.Cfg.Session, probeCode, 45)
		probe, parseErr := colab.ParseProbeOutput(res.Stdout)

		if !res.OK() || parseErr != nil {
			consecutiveFailures++
			errDetail := lastLine(res.Stderr)
			if errDetail == "(no output yet)" && parseErr != nil {
				errDetail = parseErr.Error()
			}
			w.logf("health/heartbeat probe failed (%d/%d): %s", consecutiveFailures, w.Cfg.FailureThreshold, truncate(errDetail, 180))

			if consecutiveFailures < w.Cfg.FailureThreshold {
				continue
			}

			// Cross-check backend session list before declaring VM dead (avoids false recovery on brief Wi-Fi blips).
			exists, uncertain := w.Client.SessionExists(ctx, w.Cfg.Session)
			if exists && consecutiveFailures < w.Cfg.FailureThreshold*2 {
				w.logf("VM still listed on Colab backend (likely transient network/kernel stall); retrying before reprovision (%d/%d)", consecutiveFailures, w.Cfg.FailureThreshold*2)
				continue
			}
			if uncertain && consecutiveFailures < w.Cfg.FailureThreshold*2 {
				w.logf("cannot reach Colab API (likely local network offline); waiting before reprovision (%d/%d)", consecutiveFailures, w.Cfg.FailureThreshold*2)
				continue
			}

			// VM died, was preempted, or kernel permanently wedged -> auto-recover!
			if st.Restarts >= w.Cfg.MaxRestarts {
				msg := fmt.Sprintf("VM lost and max restarts (%d) exceeded. Last log:\n%s", w.Cfg.MaxRestarts, truncate(lastLogTail, 300))
				w.logf("FATAL: %s", msg)
				st.Status = "failed"
				st.LastError = msg
				_ = w.Store.SaveState(st)
				w.notify("Max Restarts Exceeded", msg, notify.LevelError)
				return 1, fmt.Errorf("%s", msg)
			}

			st.Restarts++
			st.Status = "recovering"
			st.LastError = truncate(errDetail, 300)
			_ = w.Store.SaveState(st)

			w.logf("VM disconnected/unhealthy — auto-resuming (attempt %d/%d)...", st.Restarts, w.Cfg.MaxRestarts)
			w.notify(
				"VM Disconnected — Auto-Resuming",
				fmt.Sprintf("Attempt %d/%d. Reprovisioning VM and restoring %s.\nLast output: %s", st.Restarts, w.Cfg.MaxRestarts, remoteLabel(w.Cfg), truncate(lastLine(lastLogTail), 140)),
				notify.LevelWarning,
			)

			// Backoff briefly before reprovisioning.
			backoff := time.Duration(minInt(st.Restarts*5, 30)) * time.Second
			if !w.SleepFn(ctx, backoff) {
				return 0, ctx.Err()
			}

			if err := w.ProvisionAndLaunch(ctx, true); err != nil {
				w.logf("recovery attempt %d failed: %v", st.Restarts, err)
				st.LastError = err.Error()
				_ = w.Store.SaveState(st)
				// Keep consecutiveFailures >= threshold so next loop retries recovery until MaxRestarts.
				continue
			}

			consecutiveFailures = 0
			st.Status = "running"
			st.LastError = ""
			st.LastHeartbeatAt = time.Now().Format(time.RFC3339)
			_ = w.Store.SaveState(st)
			w.logf("auto-resume succeeded on fresh VM (restart #%d)", st.Restarts)
			w.notify("Auto-Resumed", fmt.Sprintf("Recovered on fresh VM (restart #%d/%d); workdir restored.", st.Restarts, w.Cfg.MaxRestarts), notify.LevelInfo)
			continue
		}

		// Probe succeeded — kernel heartbeat is fresh!
		consecutiveFailures = 0
		st.LastHeartbeatAt = time.Now().Format(time.RFC3339)
		if probe.LastSync != "" {
			st.LastSyncAt = probe.LastSync
		}
		if probe.LogTail != "" {
			lastLogTail = probe.LogTail
		}

		// Self-heal VM-side sync loop if it ever exited while job is still running.
		if !w.Cfg.NoDriveSync && probe.JobAlive && !probe.SyncAlive {
			w.logf("sync tmux session died while job running; restarting sync loop...")
			_ = w.Client.ExecPython(ctx, w.Cfg.Session, colab.BuildRestartSyncLoopPython(w.Cfg.Workdir), 30)
		}

		// Check whether this specific run finished.
		if !probe.JobAlive {
			if probe.StatusRun == w.Cfg.RunID && probe.ExitCode != nil {
				rc := *probe.ExitCode
				st.LastExitCode = &rc
				w.logf("job finished with exit code %d (last_sync=%s)", rc, st.LastSyncAt)

				if rc == 0 {
					st.Status = "completed"
					_ = w.Store.SaveState(st)
					usageMsg := w.finishVM(ctx)
					w.notify("Completed", fmt.Sprintf("Job exited 0 (restarts=%d). %s", st.Restarts, usageMsg), notify.LevelSuccess)
					return 0, nil
				}

				// Non-zero job exit code.
				if w.Cfg.RetryNonZero && st.Restarts < w.Cfg.MaxRestarts {
					st.Restarts++
					st.Status = "recovering"
					_ = w.Store.SaveState(st)
					w.logf("job exited %d with --retry-nonzero enabled; relaunching (attempt %d/%d)...", rc, st.Restarts, w.Cfg.MaxRestarts)
					w.notify("Job Failed — Retrying", fmt.Sprintf("Exit %d; retrying (%d/%d). Tail: %s", rc, st.Restarts, w.Cfg.MaxRestarts, truncate(lastLine(lastLogTail), 140)), notify.LevelWarning)
					if err := w.ProvisionAndLaunch(ctx, false); err != nil {
						w.logf("retry relaunch failed: %v", err)
					}
					continue
				}

				st.Status = "failed"
				st.LastError = fmt.Sprintf("job exited with code %d", rc)
				_ = w.Store.SaveState(st)
				usageMsg := w.finishVM(ctx)
				w.notify("Job Failed", fmt.Sprintf("Job exited %d (workdir synced). %s\nTail: %s", rc, usageMsg, truncate(lastLine(lastLogTail), 160)), notify.LevelError)
				return rc, nil
			}

			// Job tmux session vanished WITHOUT writing status.json for this run (e.g., OOM-killed tmux or kernel reset)!
			w.logf("job tmux session missing without status.json — treating as unexpected crash")
			if st.Restarts >= w.Cfg.MaxRestarts {
				msg := fmt.Sprintf("job vanished without exit status and max restarts (%d) exceeded", w.Cfg.MaxRestarts)
				st.Status = "failed"
				st.LastError = msg
				_ = w.Store.SaveState(st)
				w.notify("Job Crashed", msg, notify.LevelError)
				return 1, fmt.Errorf("%s", msg)
			}
			st.Restarts++
			st.Status = "recovering"
			_ = w.Store.SaveState(st)
			w.notify("Job Crashed — Relaunching", fmt.Sprintf("tmux job vanished unexpectedly; relaunching (%d/%d)", st.Restarts, w.Cfg.MaxRestarts), notify.LevelWarning)
			if err := w.ProvisionAndLaunch(ctx, false); err != nil {
				w.logf("relaunch failed: %v", err)
			}
			continue
		}

		_ = w.Store.SaveState(st)
		w.logf("heartbeat ok | job=alive sync=%v last_sync=%s restarts=%d | tail: %s",
			probe.SyncAlive, dashEmpty(st.LastSyncAt), st.Restarts, truncate(lastLine(probe.LogTail), 100))
	}
}

func (w *Watchdog) finishVM(ctx context.Context) string {
	if w.Cfg.KeepOnExit {
		w.logf("--keep set: leaving VM %s running", w.Cfg.Session)
		return "VM kept running (--keep)."
	}
	w.logf("stopping VM %s to stop billing...", w.Cfg.Session)
	res := w.Client.StopSession(ctx, w.Cfg.Session)
	if !res.OK() {
		w.logf("WARN: colab stop failed: %s %s", strings.TrimSpace(res.Stdout), strings.TrimSpace(res.Stderr))
		return "WARN: failed to stop VM automatically — check `colab sessions`!"
	}
	u := w.Client.UsageRaw(ctx)
	summary := compactUsage(u.Stdout)
	w.logf("VM stopped | %s", summary)
	return "VM stopped. " + summary
}

// GracefulStop stops any running local watchdog, flushes a final Drive sync on the VM,
// terminates the Colab VM, verifies billing rate, and sends a Stopped notification.
func GracefulStop(ctx context.Context, session string, store *config.SessionStore, client colab.Client, notifier *notify.Notifier, doSync bool, out io.Writer) error {
	if out == nil {
		out = os.Stdout
	}
	// 1. Stop local watchdog process if alive.
	if pid, alive := store.IsWatchdogAlive(); alive && pid != os.Getpid() {
		_, _ = fmt.Fprintf(out, "Stopping local watchdog (pid %d)...\n", pid)
		_ = syscall.Kill(pid, syscall.SIGTERM)
		for range 10 {
			if _, still := store.IsWatchdogAlive(); !still {
				break
			}
			time.Sleep(500 * time.Millisecond)
		}
		store.ClearPID()
	}

	// 2. Gracefully stop remote tmux job + final locked sync if VM is active.
	exists, _ := client.SessionExists(ctx, session)
	if exists {
		if doSync {
			_, _ = fmt.Fprintf(out, "Gracefully stopping remote job and flushing final Drive sync on %q...\n", session)
		} else {
			_, _ = fmt.Fprintf(out, "Stopping remote job on %q (skipping Drive sync)...\n", session)
		}
		sh := client.ExecPython(ctx, session, colab.BuildGracefulShutdownPython(doSync), 0)
		if !sh.OK() {
			_, _ = fmt.Fprintf(out, "WARN: remote graceful shutdown/sync returned exit %d: %s %s\n", sh.ExitCode, strings.TrimSpace(sh.Stdout), strings.TrimSpace(sh.Stderr))
		} else {
			_, _ = fmt.Fprintf(out, "Remote shutdown & sync complete.\n")
		}

		// 3. Stop the Colab VM.
		_, _ = fmt.Fprintf(out, "Stopping Colab VM %q...\n", session)
		stopRes := client.StopSession(ctx, session)
		if !stopRes.OK() {
			return fmt.Errorf("colab stop failed: %s %s", strings.TrimSpace(stopRes.Stdout), strings.TrimSpace(stopRes.Stderr))
		}
	} else {
		_, _ = fmt.Fprintf(out, "Colab VM %q is not active.\n", session)
	}

	// 4. Verify usage & update state.
	usageRes := client.UsageRaw(ctx)
	usageSummary := compactUsage(usageRes.Stdout)
	_, _ = fmt.Fprintf(out, "Done. %s\n", usageSummary)

	st, _ := store.LoadState()
	if st == nil {
		st = &config.SessionState{Session: session}
	}
	st.Status = "stopped"
	_ = store.SaveState(st)

	if notifier != nil {
		notifier.Send("Stopped Manually", fmt.Sprintf("Session %q stopped (synced=%v). %s", session, doSync, usageSummary), notify.LevelInfo)
	}
	return nil
}

func compactUsage(raw string) string {
	var parts []string
	for _, line := range strings.Split(raw, "\n") {
		line = strings.TrimSpace(line)
		if line != "" {
			parts = append(parts, line)
		}
	}
	if len(parts) == 0 {
		return ""
	}
	return strings.Join(parts, " | ")
}

func remoteLabel(cfg *config.RunConfig) string {
	if cfg.NoDriveSync {
		return "disabled"
	}
	return cfg.Remote
}

func dashEmpty(s string) string {
	if s == "" {
		return "-"
	}
	return s
}

func lastLine(s string) string {
	lines := strings.Split(strings.TrimSpace(s), "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		if t := strings.TrimSpace(lines[i]); t != "" {
			return t
		}
	}
	return "(no output yet)"
}

func truncate(s string, max int) string {
	if len(s) <= max {
		return s
	}
	return s[:max-3] + "..."
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
