package watchdog

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/milesuai/colab-runner/internal/archive"
	"github.com/milesuai/colab-runner/internal/colab"
	"github.com/milesuai/colab-runner/internal/config"
	"github.com/milesuai/colab-runner/internal/notify"
)

const maxJobHistory = 50

// Watchdog supervises a single Colab session: provisioning, Drive restore,
// kernel heartbeat keep-alive, crash recovery, warm-idle holding, sequential
// job queueing, mid-flight job replacement, and notifications.
type Watchdog struct {
	Cfg                     *config.RunConfig
	Store                   *config.SessionStore
	Client                  colab.Client
	Notifier                *notify.Notifier
	Out                     io.Writer
	SleepFn                 func(context.Context, time.Duration) bool // overridable for fast unit tests
	NowFn                   func() time.Time                          // overridable for deterministic idle TTL tests
	ReplaceExistingOnAttach bool                                      // if attaching to an already-running VM without a watchdog, gracefully stop its tmux job first

	localArchivePath string // set when seeding without Drive sync
	hasNewCode       bool   // true when a fresh code archive was prepared for the current launch
	gpuName          string
	vramGB           float64
	jobSeq           int
	idleSince        time.Time
	idleExpiresAt    time.Time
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
	}
}

func (w *Watchdog) now() time.Time {
	if w.NowFn != nil {
		return w.NowFn()
	}
	return time.Now()
}

func (w *Watchdog) sleep(ctx context.Context, d time.Duration) bool {
	if w.SleepFn != nil {
		return w.SleepFn(ctx, d)
	}
	return sleepCtx(ctx, d)
}

func sleepCtx(ctx context.Context, d time.Duration) bool {
	if d <= 0 {
		select {
		case <-ctx.Done():
			return false
		default:
			return true
		}
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-t.C:
		return true
	}
}

// waitForTick waits up to d for the next heartbeat/poll tick, returning early if a
// SIGUSR1 wake signal arrives, a control command file is written, or (when idle)
// a runnable queued job appears.
func (w *Watchdog) waitForTick(ctx context.Context, d time.Duration, wakeCh <-chan os.Signal, isIdle bool) (woken bool, ok bool) {
	if w.SleepFn != nil {
		if !w.SleepFn(ctx, d) {
			return false, false
		}
		if w.hasPendingWork(isIdle) {
			return true, true
		}
		return false, true
	}

	deadline := time.NewTimer(d)
	defer deadline.Stop()

	checkInterval := time.Second
	if d < checkInterval && d > 0 {
		checkInterval = d
	}
	checkTicker := time.NewTicker(checkInterval)
	defer checkTicker.Stop()

	for {
		if w.hasPendingWork(isIdle) {
			return true, true
		}
		select {
		case <-ctx.Done():
			return false, false
		case <-wakeCh:
			return true, true
		case <-deadline.C:
			return false, true
		case <-checkTicker.C:
			if w.hasPendingWork(isIdle) {
				return true, true
			}
			if isIdle && !w.idleExpiresAt.IsZero() && !w.now().Before(w.idleExpiresAt) {
				return false, true
			}
		}
	}
}

func (w *Watchdog) hasPendingWork(isIdle bool) bool {
	if cmds, err := w.Store.ListCommands(); err == nil && len(cmds) > 0 {
		return true
	}
	if isIdle {
		if q, err := w.Store.LoadQueue(); err == nil && !q.Paused && len(q.Jobs) > 0 {
			return true
		}
	}
	return false
}

func (w *Watchdog) logf(format string, args ...any) {
	ts := w.now().Format("2006-01-02 15:04:05")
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
		w.hasNewCode = false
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

	w.hasNewCode = true
	if w.Cfg.NoDriveSync {
		w.localArchivePath = archivePath
		return nil
	}

	return w.uploadArchiveToDrive(ctx, archivePath)
}

func (w *Watchdog) uploadArchiveToDrive(ctx context.Context, archivePath string) error {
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

func isTransientConnectionError(combined string) bool {
	lower := strings.ToLower(combined)
	for _, marker := range []string{
		"connection was lost",
		"read timed out",
		"readtimeout",
		"connection reset",
		"broken pipe",
		"unexpected eof",
		"websocket",
	} {
		if strings.Contains(lower, marker) {
			return true
		}
	}
	return false
}

// GPUMatchesRequested reports whether an nvidia-smi GPU name matches a requested Colab GPU tier.
func GPUMatchesRequested(requested, actualName string) bool {
	return gpuMatchesRequested(requested, actualName)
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

// CheckGPURequirements verifies whether a live VM's GPU/VRAM satisfies requestedGPU (comma-separated) and minVRAMGB.
func CheckGPURequirements(gpuName string, vramGB float64, requestedGPU string, minVRAMGB float64) error {
	if minVRAMGB > 0 && vramGB+0.2 < minVRAMGB {
		return fmt.Errorf("live VM has %s (%.1f GiB VRAM), below required --min-vram-gb %.1f", dashEmpty(gpuName), vramGB, minVRAMGB)
	}
	if strings.TrimSpace(requestedGPU) != "" {
		candidates := parseGPUCandidates(requestedGPU)
		matched := false
		for _, c := range candidates {
			if gpuMatchesRequested(c, gpuName) {
				matched = true
				break
			}
		}
		if !matched {
			return fmt.Errorf("live VM has %s (%.1f GiB VRAM), which does not match requested --gpu %q", dashEmpty(gpuName), vramGB, requestedGPU)
		}
	}
	return nil
}

func (w *Watchdog) probeGPU(ctx context.Context) (*colab.GPUInfo, string) {
	var lastDetail string
	// Retry nvidia-smi up to 3 times on transient initial kernel websocket errors
	// so we never throw away a healthy newly-allocated GPU.
	for try := 1; try <= 3; try++ {
		res := w.Client.ExecPython(ctx, w.Cfg.Session, colab.BuildGPUCheckPython(), 30)
		parsed, err := colab.ParseGPUInfo(res.Stdout)
		if res.OK() && err == nil {
			return parsed, ""
		}
		lastDetail = fmt.Sprintf("failed to inspect GPU via nvidia-smi (try %d/3): %s", try, truncate(lastLine(res.Stderr), 160))
		if try < 3 {
			w.logf("transient GPU probe error; retrying in 3s: %s", lastDetail)
			if !w.sleep(ctx, 3*time.Second) {
				return nil, "cancelled"
			}
		}
	}
	return nil, lastDetail
}

func (w *Watchdog) verifyAcquiredGPU(ctx context.Context, requestedGPU string) (string, bool) {
	if requestedGPU == "" && w.Cfg.MinVRAMGB <= 0 {
		return "", true
	}
	info, lastDetail := w.probeGPU(ctx)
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
	w.gpuName = info.Name
	w.vramGB = vramGB
	w.logf("GPU verified: %s (%.1f GiB VRAM)", info.Name, vramGB)
	return info.Name, true
}

func (w *Watchdog) verifyLiveVMRequirements(ctx context.Context, requestedGPU string, minVRAMGB float64) error {
	if strings.TrimSpace(requestedGPU) == "" && minVRAMGB <= 0 {
		return nil
	}
	if w.gpuName == "" && w.vramGB == 0 {
		info, detail := w.probeGPU(ctx)
		if info == nil {
			return fmt.Errorf("failed to inspect live VM GPU: %s", detail)
		}
		if info.HasGPU {
			w.gpuName = info.Name
			w.vramGB = info.VRAMMiB / 1024.0
			w.logf("attached live VM GPU: %s (%.1f GiB VRAM)", w.gpuName, w.vramGB)
		} else {
			w.gpuName = "CPU"
			w.vramGB = 0
		}
	}
	return CheckGPURequirements(w.gpuName, w.vramGB, requestedGPU, minVRAMGB)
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
		if !w.sleep(ctx, time.Duration(waitSec)*time.Second) {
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

func (w *Watchdog) execBootstrapWithRetry(ctx context.Context, code string) (colab.CmdResult, error) {
	timeoutSec := w.Cfg.BootstrapTimeoutSec
	if timeoutSec <= 0 {
		timeoutSec = config.DefaultBootstrapTimeout
	}
	for try := 1; try <= 2; try++ {
		res := w.Client.ExecPython(ctx, w.Cfg.Session, code, timeoutSec)
		if res.OK() && strings.Contains(res.Stdout, "BOOTSTRAP_OK") {
			return res, nil
		}
		combined := strings.TrimSpace(res.Stdout + " " + res.Stderr)
		if try == 1 && isTransientConnectionError(combined) {
			w.logf("transient connection drop during bootstrap (%s); checking remote state before retrying...", truncate(lastLine(combined), 140))
			// Check whether bootstrap actually finished launching tmux job before the socket dropped.
			pRes := w.Client.ExecPython(ctx, w.Cfg.Session, colab.BuildProbePython(w.Cfg.Workdir, 5), 30)
			if probe, err := colab.ParseProbeOutput(pRes.Stdout); err == nil && probe.JobAlive && probe.Restored {
				w.logf("remote tmux job is already running after transient drop; continuing.")
				return colab.CmdResult{ExitCode: 0, Stdout: "BOOTSTRAP_OK\n"}, nil
			}
			if !w.sleep(ctx, 5*time.Second) {
				return res, ctx.Err()
			}
			continue
		}
		return res, fmt.Errorf("bootstrap failed (exit %d): %s %s", res.ExitCode, strings.TrimSpace(res.Stdout), strings.TrimSpace(res.Stderr))
	}
	return colab.CmdResult{ExitCode: 1}, fmt.Errorf("bootstrap failed after retries")
}

// ProvisionAndLaunch creates a fresh VM (or reuses an active VM safely),
// uploads rclone.conf, restores the workdir (or preserves it on warm reuse),
// runs smart --setup, and starts tmux sessions `sync` and `job`.
func (w *Watchdog) ProvisionAndLaunch(ctx context.Context, forceNew bool) error {
	exists, _ := w.Client.SessionExists(ctx, w.Cfg.Session)
	if forceNew && exists {
		w.logf("cleaning up stale session %s before reprovision", w.Cfg.Session)
		_ = w.Client.StopSession(ctx, w.Cfg.Session)
		exists = false
		w.gpuName = ""
		w.vramGB = 0
	}

	warmReuse := false
	if !exists {
		if _, err := w.acquireVM(ctx); err != nil {
			return err
		}
	} else {
		w.logf("reusing active VM session %s", w.Cfg.Session)
		if err := w.verifyLiveVMRequirements(ctx, w.Cfg.GPU, w.Cfg.MinVRAMGB); err != nil {
			if !w.Cfg.Reprovision {
				return fmt.Errorf("%w; refusing to tear down live VM without --reprovision", err)
			}
			w.logf("live VM does not meet requirements (%v) and --reprovision set; syncing and replacing VM...", err)
			_ = w.Client.ExecPython(ctx, w.Cfg.Session, colab.BuildGracefulShutdownPython(!w.Cfg.NoDriveSync), 300)
			_ = w.Client.StopSession(ctx, w.Cfg.Session)
			w.gpuName = ""
			w.vramGB = 0
			if _, acqErr := w.acquireVM(ctx); acqErr != nil {
				return acqErr
			}
		} else {
			warmReuse = true
			if w.ReplaceExistingOnAttach {
				w.logf("stopping any active remote tmux job on reused VM before launch...")
				sh := w.Client.ExecPython(ctx, w.Cfg.Session, colab.BuildStopJobOnlyPython(!w.Cfg.NoDriveSync), 300)
				if !sh.OK() {
					w.logf("WARN: stop-job before attach returned exit %d: %s %s", sh.ExitCode, strings.TrimSpace(sh.Stdout), strings.TrimSpace(sh.Stderr))
				}
				w.ReplaceExistingOnAttach = false
			}
		}
	}

	return w.bootstrapAndStartJob(ctx, warmReuse, true)
}

func (w *Watchdog) bootstrapAndStartJob(ctx context.Context, warmReuse bool, uploadRclone bool) error {
	rcloneUploaded := false
	if !w.Cfg.NoDriveSync {
		if _, err := os.Stat(w.Cfg.RcloneConfig); err != nil {
			return fmt.Errorf("rclone config not found at %s (run `rclone config` or pass --no-drive-sync): %w", w.Cfg.RcloneConfig, err)
		}
		if uploadRclone {
			w.logf("uploading rclone config...")
			up := w.Client.Upload(ctx, w.Cfg.Session, w.Cfg.RcloneConfig, "/content/.colab_runner_rclone.conf")
			if !up.OK() {
				return fmt.Errorf("upload rclone.conf failed (exit %d): %s %s", up.ExitCode, strings.TrimSpace(up.Stdout), strings.TrimSpace(up.Stderr))
			}
			rcloneUploaded = true
		}
	}

	if w.Cfg.NoDriveSync && w.localArchivePath != "" && w.hasNewCode {
		w.logf("uploading code archive directly to VM...")
		upCode := w.Client.Upload(ctx, w.Cfg.Session, w.localArchivePath, "/content/.colab_runner_code.tar.gz")
		if !upCode.OK() {
			return fmt.Errorf("upload code archive failed (exit %d): %s %s", upCode.ExitCode, strings.TrimSpace(upCode.Stdout), strings.TrimSpace(upCode.Stderr))
		}
	}

	if w.jobSeq <= 0 {
		w.jobSeq = 1
	}
	jobLogFile := config.FormatJobLogName(w.jobSeq)

	if warmReuse {
		w.logf("launching job %s on warm VM (new_code=%v, rerun_setup=%v, log=%s)...", w.Cfg.RunID, w.hasNewCode, w.Cfg.RerunSetup, jobLogFile)
	} else {
		w.logf("bootstrapping VM, restoring workdir (%s), and launching tmux job (log=%s)...", w.Cfg.Remote, jobLogFile)
	}

	code := colab.BuildBootstrapPythonWithOptions(w.Cfg, colab.BootstrapOptions{
		RcloneConfUploaded: rcloneUploaded,
		WarmReuse:          warmReuse,
		HasNewCode:         w.hasNewCode,
		RerunSetup:         w.Cfg.RerunSetup,
		JobLogFile:         jobLogFile,
	})
	res, err := w.execBootstrapWithRetry(ctx, code)
	if err != nil {
		return err
	}
	for _, line := range strings.Split(strings.TrimSpace(res.Stdout), "\n") {
		if line != "" && line != "BOOTSTRAP_OK" {
			w.logf("remote: %s", line)
		}
	}
	return nil
}

func (w *Watchdog) refreshQueueMeta(st *config.SessionState) {
	if q, err := w.Store.LoadQueue(); err == nil && q != nil {
		st.QueueLen = len(q.Jobs)
		st.QueuePaused = q.Paused
		st.QueuePauseReason = q.PauseReason
	}
}

func (w *Watchdog) refreshCURate(ctx context.Context, st *config.SessionState) {
	u := w.Client.UsageRaw(ctx)
	if rate := colab.ParseUsageRate(u.Stdout); rate != "" {
		st.CURate = rate
	}
}

func archiveJob(st *config.SessionState, status string, exitCode *int, finishedAt string) {
	if st.CurrentJob == nil {
		return
	}
	rec := *st.CurrentJob
	rec.Status = status
	rec.ExitCode = exitCode
	rec.FinishedAt = finishedAt
	st.LastJob = &rec
	st.JobHistory = append(st.JobHistory, rec)
	if len(st.JobHistory) > maxJobHistory {
		st.JobHistory = st.JobHistory[len(st.JobHistory)-maxJobHistory:]
	}
	st.CurrentJob = nil
}

func (w *Watchdog) startNewJobRecord(st *config.SessionState, jobID, jobName string) {
	logFile := config.FormatJobLogName(w.jobSeq)
	if jobID == "" {
		jobID = fmt.Sprintf("job-%03d", w.jobSeq)
	}
	st.JobSeq = w.jobSeq
	st.RunID = w.Cfg.RunID
	st.Status = "running"
	st.VMState = "running"
	st.IdleSince = ""
	st.IdleExpiresAt = ""
	st.LastError = ""
	st.CurrentJob = &config.JobRecord{
		ID:        jobID,
		Seq:       w.jobSeq,
		Name:      jobName,
		RunID:     w.Cfg.RunID,
		Cmd:       w.Cfg.Cmd,
		LogFile:   logFile,
		Status:    "running",
		StartedAt: w.now().UTC().Format(time.RFC3339),
	}
}

func (w *Watchdog) enterIdle(ctx context.Context, st *config.SessionState, reason string, capSec int) {
	ttl := w.Cfg.IdleTimeoutSec
	if capSec > 0 && ttl > capSec {
		ttl = capSec
	}
	if ttl <= 0 {
		ttl = config.DefaultCancelIdleSec
	}
	now := w.now()
	w.idleSince = now
	w.idleExpiresAt = now.Add(time.Duration(ttl) * time.Second)
	st.Status = "idle"
	st.VMState = "idle"
	st.IdleTimeoutSec = ttl
	st.IdleSince = now.UTC().Format(time.RFC3339)
	st.IdleExpiresAt = w.idleExpiresAt.UTC().Format(time.RFC3339)
	w.refreshQueueMeta(st)
	w.refreshCURate(ctx, st)
	_ = w.Store.SaveState(st)
	w.logf("entering warm idle hold for %s (expires %s, gpu=%s, rate=%s) — %s",
		config.FormatDurationSec(ttl), w.idleExpiresAt.Format("15:04:05"), dashEmpty(st.GPUName), dashEmpty(st.CURate), reason)
}

func (w *Watchdog) launchJobOnWarmVM(ctx context.Context, job *config.JobSpec, st *config.SessionState, stopExisting bool, noSyncBeforeStop bool) error {
	if job == nil || strings.TrimSpace(job.Cmd) == "" {
		return fmt.Errorf("job command is required")
	}

	// Validate GPU/VRAM BEFORE touching any running job so an incompatible request is non-destructive.
	if err := w.verifyLiveVMRequirements(ctx, job.GPU, job.MinVRAMGB); err != nil {
		return err
	}
	if w.gpuName != "" {
		st.GPUName = w.gpuName
		st.VRAMGB = w.vramGB
	}

	if stopExisting {
		w.logf("gracefully stopping current remote job (%s) before switching to %s...", st.RunID, jobLabel(job))
		doSync := !noSyncBeforeStop && !w.Cfg.NoDriveSync
		sh := w.Client.ExecPython(ctx, w.Cfg.Session, colab.BuildStopJobOnlyPython(doSync), 300)
		if !sh.OK() {
			return fmt.Errorf("failed to stop running remote job (exit %d): %s %s", sh.ExitCode, strings.TrimSpace(sh.Stdout), strings.TrimSpace(sh.Stderr))
		}
		archiveJob(st, "replaced", nil, w.now().UTC().Format(time.RFC3339))
	}

	// Update config for the new job so crash recovery & status stay accurate.
	newRunID := config.NewRunID()
	w.jobSeq++
	w.Cfg.RunID = newRunID
	w.Cfg.Cmd = job.Cmd
	w.Cfg.JobName = job.Name
	if job.NoSetup {
		w.Cfg.Setup = ""
	} else if job.Setup != "" {
		w.Cfg.Setup = job.Setup
	}
	w.Cfg.RerunSetup = job.RerunSetup
	if job.RetryNonZero != nil {
		w.Cfg.RetryNonZero = *job.RetryNonZero
	}
	if job.ContinueOnError != nil {
		w.Cfg.ContinueOnError = *job.ContinueOnError
	}
	if job.IdleTimeoutSec != nil {
		w.Cfg.IdleTimeoutSec = *job.IdleTimeoutSec
		w.Cfg.AllowLongIdle = job.AllowLongIdle
		st.IdleTimeoutSec = *job.IdleTimeoutSec
	}
	if job.LocalDir != "" {
		w.Cfg.LocalDir = job.LocalDir
		w.Cfg.GitRepo = ""
		w.Cfg.GitRef = ""
		w.Cfg.GitCommit = ""
	} else if job.GitRepo != "" {
		w.Cfg.GitRepo = job.GitRepo
		w.Cfg.GitRef = job.GitRef
		w.Cfg.GitCommit = job.GitCommit
		w.Cfg.LocalDir = ""
	}
	_ = w.Store.SaveConfig(w.Cfg)

	// Upload staged code archive if provided for this job.
	w.hasNewCode = false
	if job.ArchivePath != "" {
		w.hasNewCode = true
		latestArchive := filepath.Join(w.Store.Dir, "code.tar.gz")
		if err := copyFile(job.ArchivePath, latestArchive); err == nil {
			w.localArchivePath = latestArchive
		} else {
			w.localArchivePath = job.ArchivePath
		}
		if !w.Cfg.NoDriveSync {
			if err := w.uploadArchiveToDrive(ctx, w.localArchivePath); err != nil {
				return err
			}
		}
		if job.ArchivePath != latestArchive {
			_ = os.Remove(job.ArchivePath)
		}
	}

	if err := w.bootstrapAndStartJob(ctx, true, false); err != nil {
		return err
	}

	w.idleSince = time.Time{}
	w.idleExpiresAt = time.Time{}
	w.startNewJobRecord(st, job.ID, job.Name)
	w.refreshQueueMeta(st)
	st.LastHeartbeatAt = w.now().Format(time.RFC3339)
	_ = w.Store.SaveState(st)
	w.logf("started %s on warm VM (run_id=%s, log=%s)", jobLabel(job), newRunID, st.CurrentJob.LogFile)
	w.notify("Job Started (Reused VM)", fmt.Sprintf("Session %q running %s on warm VM (%s).", w.Cfg.Session, jobLabel(job), dashEmpty(st.GPUName)), notify.LevelInfo)
	return nil
}

func (w *Watchdog) tryPopAndLaunchQueued(ctx context.Context, st *config.SessionState) (bool, error) {
	nextJob, q, err := w.Store.PopNextJob()
	if err != nil {
		return false, err
	}
	if q != nil {
		st.QueueLen = len(q.Jobs)
		st.QueuePaused = q.Paused
		st.QueuePauseReason = q.PauseReason
	}
	if nextJob == nil {
		return false, nil
	}
	w.logf("dequeued next job %s (%d remaining in queue)", jobLabel(nextJob), st.QueueLen)
	if err := w.launchJobOnWarmVM(ctx, nextJob, st, false, false); err != nil {
		return false, err
	}
	return true, nil
}

func (w *Watchdog) processControlCommands(ctx context.Context, st *config.SessionState) (stopNow bool) {
	cmds, err := w.Store.ListCommands()
	if err != nil || len(cmds) == 0 {
		return false
	}

	for _, cmd := range cmds {
		w.Store.DeleteCommand(cmd.FileName)
		ack := &config.ControlAck{ID: cmd.ID}

		switch cmd.Action {
		case config.ActionHold:
			if cmd.IdleTimeoutSec == nil {
				ack.OK = false
				ack.Error = "missing idle_timeout_sec"
				_ = w.Store.WriteAck(ack)
				continue
			}
			ttl := *cmd.IdleTimeoutSec
			w.Cfg.IdleTimeoutSec = ttl
			w.Cfg.AllowLongIdle = cmd.AllowLongIdle
			st.IdleTimeoutSec = ttl
			_ = w.Store.SaveConfig(w.Cfg)

			if st.VMState == "idle" {
				if ttl == 0 {
					w.idleExpiresAt = w.now()
					st.IdleExpiresAt = w.idleExpiresAt.UTC().Format(time.RFC3339)
					_ = w.Store.SaveState(st)
					ack.OK = true
					ack.VMState = "stopping"
					ack.Message = "idle hold released; stopping VM"
					_ = w.Store.WriteAck(ack)
					return true
				}
				w.idleExpiresAt = w.now().Add(time.Duration(ttl) * time.Second)
				st.IdleExpiresAt = w.idleExpiresAt.UTC().Format(time.RFC3339)
				_ = w.Store.SaveState(st)
				w.logf("updated idle hold to %s (new expiry %s)", config.FormatDurationSec(ttl), w.idleExpiresAt.Format("15:04:05"))
				ack.Message = fmt.Sprintf("idle hold updated to %s (expires %s)", config.FormatDurationSec(ttl), w.idleExpiresAt.Format("15:04:05"))
			} else {
				_ = w.Store.SaveState(st)
				w.logf("updated post-job idle timeout to %s", config.FormatDurationSec(ttl))
				ack.Message = fmt.Sprintf("post-job idle timeout set to %s", config.FormatDurationSec(ttl))
			}
			ack.OK = true
			ack.VMState = st.VMState
			_ = w.Store.WriteAck(ack)

		case config.ActionResumeQueue:
			q, err := w.Store.SetQueuePaused(false, "")
			if err != nil {
				ack.OK = false
				ack.Error = err.Error()
				_ = w.Store.WriteAck(ack)
				continue
			}
			st.QueueLen = len(q.Jobs)
			st.QueuePaused = false
			st.QueuePauseReason = ""
			_ = w.Store.SaveState(st)
			if st.VMState == "idle" && len(q.Jobs) > 0 {
				launched, err := w.tryPopAndLaunchQueued(ctx, st)
				if err != nil {
					ack.OK = false
					ack.Error = err.Error()
					_ = w.Store.WriteAck(ack)
					continue
				}
				if launched && st.CurrentJob != nil {
					ack.JobID = st.CurrentJob.ID
					ack.RunID = st.RunID
					ack.Message = fmt.Sprintf("resumed queue and started %s on warm VM", st.CurrentJob.ID)
				}
			} else {
				ack.Message = fmt.Sprintf("queue resumed (%d job(s) pending)", len(q.Jobs))
			}
			ack.OK = true
			ack.VMState = st.VMState
			_ = w.Store.WriteAck(ack)

		case config.ActionWake:
			w.refreshQueueMeta(st)
			if st.VMState == "idle" && !st.QueuePaused && st.QueueLen > 0 {
				launched, err := w.tryPopAndLaunchQueued(ctx, st)
				if err != nil {
					w.logf("failed to start queued job: %v", err)
					ack.OK = false
					ack.Error = err.Error()
					_ = w.Store.WriteAck(ack)
					continue
				}
				if launched && st.CurrentJob != nil {
					ack.JobID = st.CurrentJob.ID
					ack.RunID = st.RunID
					ack.Message = fmt.Sprintf("started queued job %s on warm VM", st.CurrentJob.ID)
				}
			} else {
				_ = w.Store.SaveState(st)
				ack.Message = fmt.Sprintf("queue updated (%d job(s) pending)", st.QueueLen)
			}
			ack.OK = true
			ack.VMState = st.VMState
			_ = w.Store.WriteAck(ack)

		case config.ActionCancel:
			if cmd.IdleTimeoutSec != nil {
				w.Cfg.IdleTimeoutSec = *cmd.IdleTimeoutSec
				w.Cfg.AllowLongIdle = cmd.AllowLongIdle
				st.IdleTimeoutSec = *cmd.IdleTimeoutSec
				_ = w.Store.SaveConfig(w.Cfg)
			}
			if st.VMState == "running" {
				doSync := !cmd.NoSync && !w.Cfg.NoDriveSync
				w.logf("cancelling active job (%s) while keeping VM alive (sync=%v)...", st.RunID, doSync)
				sh := w.Client.ExecPython(ctx, w.Cfg.Session, colab.BuildStopJobOnlyPython(doSync), 300)
				if !sh.OK() {
					ack.OK = false
					ack.Error = fmt.Sprintf("remote cancel failed (exit %d): %s %s", sh.ExitCode, strings.TrimSpace(sh.Stdout), strings.TrimSpace(sh.Stderr))
					_ = w.Store.WriteAck(ack)
					continue
				}
				archiveJob(st, "cancelled", nil, w.now().UTC().Format(time.RFC3339))
				if cmd.ClearQueue {
					_, _ = w.Store.ClearQueue()
				}
				if cmd.AdvanceNext {
					_, _ = w.Store.SetQueuePaused(false, "")
					launched, err := w.tryPopAndLaunchQueued(ctx, st)
					if err != nil {
						w.enterIdle(ctx, st, "next queued job failed to launch after cancel", config.MaxFailureIdleCapSec)
						ack.OK = false
						ack.Error = err.Error()
						_ = w.Store.WriteAck(ack)
						continue
					}
					if launched && st.CurrentJob != nil {
						ack.OK = true
						ack.JobID = st.CurrentJob.ID
						ack.RunID = st.RunID
						ack.VMState = st.VMState
						ack.Message = fmt.Sprintf("cancelled current job and started next queued job %s", st.CurrentJob.ID)
						_ = w.Store.WriteAck(ack)
						continue
					}
				} else {
					if q, err := w.Store.LoadQueue(); err == nil && len(q.Jobs) > 0 {
						_, _ = w.Store.SetQueuePaused(true, "paused after manual cancel")
					}
				}
				if w.Cfg.IdleTimeoutSec <= 0 {
					w.Cfg.IdleTimeoutSec = config.DefaultCancelIdleSec
					_ = w.Store.SaveConfig(w.Cfg)
				}
				w.enterIdle(ctx, st, "active job cancelled; VM kept warm", 0)
				w.notify("Job Cancelled — Holding VM Idle", fmt.Sprintf("Stopped job on %q (synced=%v); holding VM warm until %s.", w.Cfg.Session, doSync, w.idleExpiresAt.Format("15:04:05")), notify.LevelInfo)
				ack.OK = true
				ack.VMState = st.VMState
				ack.Message = fmt.Sprintf("job cancelled; VM held idle for %s (expires %s)", config.FormatDurationSec(st.IdleTimeoutSec), w.idleExpiresAt.Format("15:04:05"))
				_ = w.Store.WriteAck(ack)
			} else {
				if cmd.ClearQueue {
					_, _ = w.Store.ClearQueue()
				}
				if cmd.IdleTimeoutSec != nil && *cmd.IdleTimeoutSec > 0 {
					w.enterIdle(ctx, st, "idle timeout updated on cancel", 0)
				}
				w.refreshQueueMeta(st)
				_ = w.Store.SaveState(st)
				ack.OK = true
				ack.VMState = st.VMState
				ack.Message = "VM is already idle (no active job to cancel)"
				_ = w.Store.WriteAck(ack)
			}

		case config.ActionSubmit:
			if st.VMState == "running" {
				ack.OK = false
				ack.Error = fmt.Sprintf("session %q is already running job %s; use 'replace' to swap or 'queue add' to run next", w.Cfg.Session, st.RunID)
				_ = w.Store.WriteAck(ack)
				continue
			}
			if err := w.launchJobOnWarmVM(ctx, cmd.Job, st, false, false); err != nil {
				ack.OK = false
				ack.Error = err.Error()
				_ = w.Store.WriteAck(ack)
				continue
			}
			ack.OK = true
			if st.CurrentJob != nil {
				ack.JobID = st.CurrentJob.ID
			}
			ack.RunID = st.RunID
			ack.VMState = st.VMState
			ack.Message = fmt.Sprintf("started %s on warm VM (log=%s)", jobLabel(cmd.Job), st.CurrentJob.LogFile)
			_ = w.Store.WriteAck(ack)

		case config.ActionReplace:
			if cmd.Job == nil {
				ack.OK = false
				ack.Error = "missing job specification"
				_ = w.Store.WriteAck(ack)
				continue
			}
			// Pre-validate GPU/VRAM before clearing queue or stopping running job.
			if err := w.verifyLiveVMRequirements(ctx, cmd.Job.GPU, cmd.Job.MinVRAMGB); err != nil {
				ack.OK = false
				ack.Error = err.Error()
				_ = w.Store.WriteAck(ack)
				continue
			}
			if cmd.ClearQueue {
				_, _ = w.Store.ClearQueue()
			}
			wasRunning := st.VMState == "running"
			if err := w.launchJobOnWarmVM(ctx, cmd.Job, st, wasRunning, cmd.NoSync); err != nil {
				// If we already stopped the running job and launch failed, keep VM warm (capped 15m) so user can fix & retry.
				if wasRunning && st.CurrentJob == nil {
					if w.Cfg.IdleTimeoutSec <= 0 {
						w.Cfg.IdleTimeoutSec = config.DefaultCancelIdleSec
					}
					w.enterIdle(ctx, st, "replace launch failed; holding VM for inspection", config.MaxFailureIdleCapSec)
				}
				ack.OK = false
				ack.Error = err.Error()
				_ = w.Store.WriteAck(ack)
				continue
			}
			ack.OK = true
			if st.CurrentJob != nil {
				ack.JobID = st.CurrentJob.ID
			}
			ack.RunID = st.RunID
			ack.VMState = st.VMState
			ack.Message = fmt.Sprintf("replaced job with %s on same VM (log=%s)", jobLabel(cmd.Job), st.CurrentJob.LogFile)
			_ = w.Store.WriteAck(ack)

		default:
			ack.OK = false
			ack.Error = fmt.Sprintf("unknown control action %q", cmd.Action)
			_ = w.Store.WriteAck(ack)
		}
	}
	return false
}

// Run supervises the session lifecycle: initial job, queued follow-up jobs,
// warm-idle heartbeat hold with safety TTL, mid-flight replace/cancel, and crash recovery.
// Returns the last job's exit code (0 on success) or a non-nil error.
func (w *Watchdog) Run(ctx context.Context) (int, error) {
	// Guard against competing watchdogs on the same session.
	if pid, alive := w.Store.IsWatchdogAlive(); alive && pid != os.Getpid() {
		return 1, fmt.Errorf("watchdog already running for session %q (pid %d)", w.Cfg.Session, pid)
	}

	// Preserve monotonic job sequence & history across separate sessions in the same state dir.
	prevState, _ := w.Store.LoadState()
	if prevState != nil && prevState.JobSeq > 0 {
		w.jobSeq = prevState.JobSeq + 1
	} else {
		w.jobSeq = 1
	}

	if err := w.Store.SaveConfig(w.Cfg); err != nil {
		return 1, fmt.Errorf("save config: %w", err)
	}
	if err := w.Store.WritePID(os.Getpid()); err != nil {
		return 1, fmt.Errorf("write pid: %w", err)
	}
	defer w.Store.ClearPID()

	w.Store.CleanupStaleAcks(24 * time.Hour)

	wakeCh, stopWake := subscribeWakeSignal()
	defer stopWake()

	st := &config.SessionState{
		Session:        w.Cfg.Session,
		RunID:          w.Cfg.RunID,
		Status:         "starting",
		VMState:        "starting",
		ControlVersion: config.ControlProtocolVersion,
		JobSeq:         w.jobSeq,
		IdleTimeoutSec: w.Cfg.IdleTimeoutSec,
	}
	if prevState != nil && len(prevState.JobHistory) > 0 {
		st.JobHistory = prevState.JobHistory
	}
	w.refreshQueueMeta(st)
	_ = w.Store.SaveState(st)

	if err := w.SeedCodeArchive(ctx); err != nil {
		if errors.Is(err, context.Canceled) || ctx.Err() != nil {
			st.Status = "cancelled"
			st.VMState = "stopped"
			_ = w.Store.SaveState(st)
			return 0, ctx.Err()
		}
		st.Status = "failed"
		st.VMState = "stopped"
		st.LastError = err.Error()
		_ = w.Store.SaveState(st)
		w.notify("Seed Failed", err.Error(), notify.LevelError)
		return 1, err
	}

	if err := w.ProvisionAndLaunch(ctx, false); err != nil {
		if errors.Is(err, context.Canceled) || ctx.Err() != nil {
			st.Status = "cancelled"
			st.VMState = "stopped"
			_ = w.Store.SaveState(st)
			return 0, ctx.Err()
		}
		st.Status = "failed"
		st.VMState = "stopped"
		st.LastError = err.Error()
		_ = w.Store.SaveState(st)
		w.notify("Startup Failed", err.Error(), notify.LevelError)
		return 1, err
	}

	st.GPUName = w.gpuName
	st.VRAMGB = w.vramGB
	w.startNewJobRecord(st, fmt.Sprintf("job-%03d", w.jobSeq), w.Cfg.JobName)
	st.LastHeartbeatAt = w.now().Format(time.RFC3339)
	w.refreshCURate(ctx, st)
	w.refreshQueueMeta(st)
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
	lastProbeTime := w.now()
	lastExitCode := 0

	for {
		// Handle any queued control commands immediately before waiting.
		if w.processControlCommands(ctx, st) {
			return w.stopFromIdle(ctx, st, lastExitCode, "idle hold released")
		}

		// If idle and an unpaused queued job exists, launch it immediately.
		if st.VMState == "idle" {
			launched, err := w.tryPopAndLaunchQueued(ctx, st)
			if err != nil {
				w.logf("failed to launch queued job: %v", err)
				_, _ = w.Store.SetQueuePaused(true, err.Error())
				w.refreshQueueMeta(st)
				st.LastError = err.Error()
				_ = w.Store.SaveState(st)
			} else if launched {
				consecutiveFailures = 0
				lastLogTail = ""
				lastProbeTime = w.now()
			}
		}

		// If idle and TTL expired, stop VM cleanly to 0.00/hr!
		if st.VMState == "idle" && !w.idleExpiresAt.IsZero() && !w.now().Before(w.idleExpiresAt) {
			return w.stopFromIdle(ctx, st, lastExitCode, "idle timeout expired")
		}

		waitDur := time.Duration(tickSec) * time.Second
		if w.SleepFn == nil {
			elapsed := w.now().Sub(lastProbeTime)
			if elapsed > 0 && elapsed < waitDur {
				waitDur -= elapsed
			}
		}
		if st.VMState == "idle" && !w.idleExpiresAt.IsZero() {
			rem := w.idleExpiresAt.Sub(w.now())
			if rem < waitDur && rem > 0 {
				waitDur = rem
			}
		}

		woken, ok := w.waitForTick(ctx, waitDur, wakeCh, st.VMState == "idle")
		if !ok {
			w.logf("watchdog interrupted locally (VM left intact unless stopped via `colab-runner stop`)")
			st.Status = "detached"
			_ = w.Store.SaveState(st)
			return 0, ctx.Err()
		}

		// Process any control commands that woke us up.
		if w.processControlCommands(ctx, st) {
			return w.stopFromIdle(ctx, st, lastExitCode, "idle hold released")
		}

		// If woken early (e.g., by `hold` or `queue add`), don't spam probes unless a tick elapsed
		// or we transitioned from idle to running and want to resume normal cadence.
		if woken && w.SleepFn == nil && w.now().Sub(lastProbeTime) < time.Duration(tickSec)*time.Second {
			continue
		}

		// Re-check idle expiry right before polling.
		if st.VMState == "idle" && !w.idleExpiresAt.IsZero() && !w.now().Before(w.idleExpiresAt) {
			return w.stopFromIdle(ctx, st, lastExitCode, "idle timeout expired")
		}

		// Probe remote VM (keeps Colab Jupyter kernel alive in BOTH `running` AND `idle` states!).
		lastProbeTime = w.now()
		probeCode := colab.BuildProbePython(w.Cfg.Workdir, 15)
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

			// Cross-check backend session list before declaring VM dead (protects scarce GPUs from transient blips).
			exists, uncertain := w.Client.SessionExists(ctx, w.Cfg.Session)
			aliveLimit := maxInt(w.Cfg.FailureThreshold*3, 6)
			if exists && consecutiveFailures < aliveLimit {
				w.logf("VM still listed on Colab backend (likely transient network/kernel stall); retrying before reprovision (%d/%d)", consecutiveFailures, aliveLimit)
				continue
			}
			if uncertain && consecutiveFailures < w.Cfg.FailureThreshold*2 {
				w.logf("cannot reach Colab API (likely local network offline); waiting before reprovision (%d/%d)", consecutiveFailures, w.Cfg.FailureThreshold*2)
				continue
			}

			// If VM died/was preempted while IDLE with no runnable work, do NOT reprovision a new VM just to sit idle!
			if st.VMState == "idle" {
				w.logf("idle VM disconnected/terminated by Colab; exiting cleanly without reprovisioning.")
				usageRes := w.Client.UsageRaw(ctx)
				summary := compactUsage(usageRes.Stdout)
				w.logf("final usage | %s", summary)
				st.Status = "stopped"
				st.VMState = "stopped"
				st.IdleSince = ""
				st.IdleExpiresAt = ""
				st.CURate = colab.ParseUsageRate(usageRes.Stdout)
				_ = w.Store.SaveState(st)
				w.notify("Idle VM Ended", fmt.Sprintf("Warm VM %q was released by Colab while idle. %s", w.Cfg.Session, summary), notify.LevelInfo)
				return lastExitCode, nil
			}

			// VM died, was preempted, or kernel permanently wedged while running a job -> auto-recover!
			if st.Restarts >= w.Cfg.MaxRestarts {
				msg := fmt.Sprintf("VM lost and max restarts (%d) exceeded. Last log:\n%s", w.Cfg.MaxRestarts, truncate(lastLogTail, 300))
				w.logf("FATAL: %s", msg)
				st.Status = "failed"
				st.VMState = "stopped"
				st.LastError = msg
				_ = w.Store.SaveState(st)
				w.notify("Max Restarts Exceeded", msg, notify.LevelError)
				return 1, fmt.Errorf("%s", msg)
			}

			st.Restarts++
			st.Status = "recovering"
			st.VMState = "recovering"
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
			if !w.sleep(ctx, backoff) {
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
			st.VMState = "running"
			st.GPUName = w.gpuName
			st.VRAMGB = w.vramGB
			st.LastError = ""
			st.LastHeartbeatAt = w.now().Format(time.RFC3339)
			w.refreshCURate(ctx, st)
			_ = w.Store.SaveState(st)
			w.logf("auto-resume succeeded on fresh VM (restart #%d)", st.Restarts)
			w.notify("Auto-Resumed", fmt.Sprintf("Recovered on fresh VM (restart #%d/%d); workdir restored.", st.Restarts, w.Cfg.MaxRestarts), notify.LevelInfo)
			continue
		}

		// Probe succeeded — kernel heartbeat is fresh!
		consecutiveFailures = 0
		st.LastHeartbeatAt = w.now().Format(time.RFC3339)
		if probe.LastSync != "" {
			st.LastSyncAt = probe.LastSync
		}
		if probe.LogTail != "" {
			lastLogTail = probe.LogTail
		}
		w.refreshQueueMeta(st)

		// In idle mode, heartbeat keeps the VM alive until new work arrives or idle TTL expires.
		if st.VMState == "idle" {
			_ = w.Store.SaveState(st)
			rem := time.Duration(0)
			if !w.idleExpiresAt.IsZero() {
				rem = w.idleExpiresAt.Sub(w.now()).Round(time.Second)
				if rem < 0 {
					rem = 0
				}
			}
			w.logf("idle heartbeat ok | vm=warm remaining=%s queue=%d (paused=%v) last_sync=%s",
				rem, st.QueueLen, st.QueuePaused, dashEmpty(st.LastSyncAt))
			continue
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
				lastExitCode = rc
				st.LastExitCode = &rc
				finishedAt := probe.FinishedAt
				if finishedAt == "" {
					finishedAt = w.now().UTC().Format(time.RFC3339)
				}
				w.logf("job finished with exit code %d (last_sync=%s)", rc, st.LastSyncAt)

				if rc == 0 {
					archiveJob(st, "completed", &rc, finishedAt)

					// Check if another job is waiting in the sequential queue!
					launched, qErr := w.tryPopAndLaunchQueued(ctx, st)
					if qErr != nil {
						w.logf("next queued job failed to launch: %v", qErr)
						_, _ = w.Store.SetQueuePaused(true, qErr.Error())
						st.LastError = qErr.Error()
						w.refreshQueueMeta(st)
						if w.Cfg.IdleTimeoutSec > 0 {
							w.enterIdle(ctx, st, "queued job launch failed; holding VM for inspection", config.MaxFailureIdleCapSec)
							w.notify("Queued Job Launch Failed", fmt.Sprintf("Previous job succeeded, but next queued job failed to launch (%v). Holding VM warm.", qErr), notify.LevelWarning)
							continue
						}
					} else if launched {
						consecutiveFailures = 0
						lastLogTail = ""
						continue
					}

					// No queued job to run: hold warm if --idle-timeout > 0, else legacy --keep or auto-stop!
					if w.Cfg.IdleTimeoutSec > 0 {
						w.enterIdle(ctx, st, "job exited 0; awaiting next job or idle timeout", 0)
						w.notify("Completed — Holding VM Idle", fmt.Sprintf("Job exited 0 (restarts=%d). Holding %s warm for %s (expires %s).", st.Restarts, dashEmpty(st.GPUName), config.FormatDurationSec(st.IdleTimeoutSec), w.idleExpiresAt.Format("15:04:05")), notify.LevelSuccess)
						continue
					}

					st.Status = "completed"
					if w.Cfg.KeepOnExit {
						st.VMState = "idle"
					} else {
						st.VMState = "stopped"
					}
					_ = w.Store.SaveState(st)
					usageMsg := w.finishVM(ctx, st)
					w.notify("Completed", fmt.Sprintf("Job exited 0 (restarts=%d). %s", st.Restarts, usageMsg), notify.LevelSuccess)
					return 0, nil
				}

				// Non-zero job exit code.
				if w.Cfg.RetryNonZero && st.Restarts < w.Cfg.MaxRestarts {
					st.Restarts++
					st.Status = "recovering"
					st.VMState = "recovering"
					_ = w.Store.SaveState(st)
					w.logf("job exited %d with --retry-nonzero enabled; relaunching (attempt %d/%d)...", rc, st.Restarts, w.Cfg.MaxRestarts)
					w.notify("Job Failed — Retrying", fmt.Sprintf("Exit %d; retrying (%d/%d). Tail: %s", rc, st.Restarts, w.Cfg.MaxRestarts, truncate(lastLine(lastLogTail), 140)), notify.LevelWarning)
					if err := w.ProvisionAndLaunch(ctx, false); err != nil {
						w.logf("retry relaunch failed: %v", err)
					} else {
						st.Status = "running"
						st.VMState = "running"
						_ = w.Store.SaveState(st)
					}
					continue
				}

				archiveJob(st, "failed", &rc, finishedAt)
				st.LastError = fmt.Sprintf("job exited with code %d", rc)

				// Check queue policy on non-zero exit: fail-stop by default unless --continue-on-error!
				q, _ := w.Store.LoadQueue()
				if q != nil && !q.Paused && len(q.Jobs) > 0 {
					if w.Cfg.ContinueOnError {
						w.logf("job exited %d with --continue-on-error; advancing to next queued job", rc)
						w.notify("Job Failed — Continuing Queue", fmt.Sprintf("Job exited %d; advancing to next queued job (--continue-on-error).", rc), notify.LevelWarning)
						launched, qErr := w.tryPopAndLaunchQueued(ctx, st)
						if qErr == nil && launched {
							consecutiveFailures = 0
							lastLogTail = ""
							continue
						}
						if qErr != nil {
							w.logf("failed to advance queue: %v", qErr)
							_, _ = w.Store.SetQueuePaused(true, qErr.Error())
						}
					} else {
						w.logf("job exited %d; fail-stopping and pausing %d queued job(s) to protect GPU CUs", rc, len(q.Jobs))
						_, _ = w.Store.SetQueuePaused(true, fmt.Sprintf("paused after job %s exited %d", w.Cfg.RunID, rc))
					}
				}
				w.refreshQueueMeta(st)

				if w.Cfg.IdleTimeoutSec > 0 {
					// Cap post-failure idle hold at min(idle_timeout, 15m) for billing safety.
					w.enterIdle(ctx, st, fmt.Sprintf("job exited %d; holding VM for inspection (capped 15m)", rc), config.MaxFailureIdleCapSec)
					w.notify("Job Failed — Holding VM Idle", fmt.Sprintf("Job exited %d (workdir synced, queue paused). Holding VM warm for %s (expires %s).\nTail: %s",
						rc, config.FormatDurationSec(st.IdleTimeoutSec), w.idleExpiresAt.Format("15:04:05"), truncate(lastLine(lastLogTail), 140)), notify.LevelError)
					continue
				}

				st.Status = "failed"
				if w.Cfg.KeepOnExit {
					st.VMState = "idle"
				} else {
					st.VMState = "stopped"
				}
				_ = w.Store.SaveState(st)
				usageMsg := w.finishVM(ctx, st)
				w.notify("Job Failed", fmt.Sprintf("Job exited %d (workdir synced). %s\nTail: %s", rc, usageMsg, truncate(lastLine(lastLogTail), 160)), notify.LevelError)
				return rc, nil
			}

			// Job tmux session vanished WITHOUT writing status.json for this run (e.g., OOM-killed tmux or kernel reset)!
			w.logf("job tmux session missing without status.json — treating as unexpected crash")
			if st.Restarts >= w.Cfg.MaxRestarts {
				msg := fmt.Sprintf("job vanished without exit status and max restarts (%d) exceeded", w.Cfg.MaxRestarts)
				st.Status = "failed"
				st.VMState = "stopped"
				st.LastError = msg
				_ = w.Store.SaveState(st)
				w.notify("Job Crashed", msg, notify.LevelError)
				return 1, fmt.Errorf("%s", msg)
			}
			st.Restarts++
			st.Status = "recovering"
			st.VMState = "recovering"
			_ = w.Store.SaveState(st)
			w.notify("Job Crashed — Relaunching", fmt.Sprintf("tmux job vanished unexpectedly; relaunching (%d/%d)", st.Restarts, w.Cfg.MaxRestarts), notify.LevelWarning)
			if err := w.ProvisionAndLaunch(ctx, false); err != nil {
				w.logf("relaunch failed: %v", err)
			} else {
				st.Status = "running"
				st.VMState = "running"
				_ = w.Store.SaveState(st)
			}
			continue
		}

		_ = w.Store.SaveState(st)
		w.logf("heartbeat ok | job=alive sync=%v last_sync=%s restarts=%d queue=%d | tail: %s",
			probe.SyncAlive, dashEmpty(st.LastSyncAt), st.Restarts, st.QueueLen, truncate(lastLine(probe.LogTail), 100))
	}
}

func (w *Watchdog) stopFromIdle(ctx context.Context, st *config.SessionState, exitCode int, reason string) (int, error) {
	w.logf("%s; running final Drive sync and stopping VM %s to verify 0.00/hr...", reason, w.Cfg.Session)
	st.VMState = "stopping"
	_ = w.Store.SaveState(st)

	doSync := !w.Cfg.NoDriveSync
	sh := w.Client.ExecPython(ctx, w.Cfg.Session, colab.BuildGracefulShutdownPython(doSync), 300)
	if !sh.OK() {
		w.logf("WARN: final idle shutdown sync returned exit %d: %s %s", sh.ExitCode, strings.TrimSpace(sh.Stdout), strings.TrimSpace(sh.Stderr))
	}

	res := w.Client.StopSession(ctx, w.Cfg.Session)
	usageMsg := ""
	if !res.OK() {
		w.logf("WARN: colab stop failed: %s %s", strings.TrimSpace(res.Stdout), strings.TrimSpace(res.Stderr))
		usageMsg = "WARN: failed to stop VM automatically — check `colab sessions`!"
	} else {
		u := w.Client.UsageRaw(ctx)
		summary := compactUsage(u.Stdout)
		st.CURate = colab.ParseUsageRate(u.Stdout)
		w.logf("VM stopped after idle | %s", summary)
		usageMsg = "VM stopped. " + summary
	}

	st.Status = "stopped"
	st.VMState = "stopped"
	st.IdleSince = ""
	st.IdleExpiresAt = ""
	_ = w.Store.SaveState(st)
	w.notify("Idle Hold Ended — VM Stopped", fmt.Sprintf("Session %q (%s). %s", w.Cfg.Session, reason, usageMsg), notify.LevelInfo)
	return exitCode, nil
}

func (w *Watchdog) finishVM(ctx context.Context, st *config.SessionState) string {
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
	if st != nil {
		st.CURate = colab.ParseUsageRate(u.Stdout)
		_ = w.Store.SaveState(st)
	}
	w.logf("VM stopped | %s", summary)
	return "VM stopped. " + summary
}

// GracefulStop stops any running local watchdog, clears any pending job queue,
// flushes a final Drive sync on the VM, terminates the Colab VM, verifies billing rate,
// and sends a Stopped notification. Always performs full teardown for billing safety.
func GracefulStop(ctx context.Context, session string, store *config.SessionStore, client colab.Client, notifier *notify.Notifier, doSync bool, out io.Writer) error {
	if out == nil {
		out = os.Stdout
	}
	// 1. Stop local watchdog process if alive.
	if pid, alive := store.IsWatchdogAlive(); alive && pid != os.Getpid() {
		_, _ = fmt.Fprintf(out, "Stopping local watchdog (pid %d)...\n", pid)
		_ = config.TerminateProcess(pid)
		for range 10 {
			if _, still := store.IsWatchdogAlive(); !still {
				break
			}
			time.Sleep(500 * time.Millisecond)
		}
		store.ClearPID()
	}

	// 2. Clear any pending queued jobs so nothing remains dangling.
	if cleared, err := store.ClearQueue(); err == nil && cleared > 0 {
		_, _ = fmt.Fprintf(out, "Cleared %d pending queued job(s).\n", cleared)
	}

	// 3. Gracefully stop remote tmux job + final locked sync if VM is active.
	exists, _ := client.SessionExists(ctx, session)
	if exists {
		if doSync {
			_, _ = fmt.Fprintf(out, "Gracefully stopping remote job and flushing final Drive sync on %q...\n", session)
		} else {
			_, _ = fmt.Fprintf(out, "Stopping remote job on %q (skipping Drive sync)...\n", session)
		}
		sh := client.ExecPython(ctx, session, colab.BuildGracefulShutdownPython(doSync), 300)
		if !sh.OK() {
			_, _ = fmt.Fprintf(out, "WARN: remote graceful shutdown/sync returned exit %d: %s %s\n", sh.ExitCode, strings.TrimSpace(sh.Stdout), strings.TrimSpace(sh.Stderr))
		} else {
			_, _ = fmt.Fprintf(out, "Remote shutdown & sync complete.\n")
		}

		// 4. Stop the Colab VM.
		_, _ = fmt.Fprintf(out, "Stopping Colab VM %q...\n", session)
		stopRes := client.StopSession(ctx, session)
		if !stopRes.OK() {
			return fmt.Errorf("colab stop failed: %s %s", strings.TrimSpace(stopRes.Stdout), strings.TrimSpace(stopRes.Stderr))
		}
	} else {
		_, _ = fmt.Fprintf(out, "Colab VM %q is not active.\n", session)
	}

	// 5. Verify usage & update state.
	usageRes := client.UsageRaw(ctx)
	usageSummary := compactUsage(usageRes.Stdout)
	_, _ = fmt.Fprintf(out, "Done. %s\n", usageSummary)

	st, _ := store.LoadState()
	if st == nil {
		st = &config.SessionState{Session: session}
	}
	if st.CurrentJob != nil {
		archiveJob(st, "cancelled", nil, time.Now().UTC().Format(time.RFC3339))
	}
	st.Status = "stopped"
	st.VMState = "stopped"
	st.IdleSince = ""
	st.IdleExpiresAt = ""
	st.QueueLen = 0
	st.QueuePaused = false
	st.QueuePauseReason = ""
	if rate := colab.ParseUsageRate(usageRes.Stdout); rate != "" {
		st.CURate = rate
	}
	_ = store.SaveState(st)

	if notifier != nil {
		notifier.Send("Stopped Manually", fmt.Sprintf("Session %q stopped (synced=%v). %s", session, doSync, usageSummary), notify.LevelInfo)
	}
	return nil
}

func jobLabel(job *config.JobSpec) string {
	if job == nil {
		return "job"
	}
	if job.Name != "" {
		return fmt.Sprintf("%s (%s)", job.Name, job.ID)
	}
	if job.ID != "" {
		return job.ID
	}
	return truncate(job.Cmd, 48)
}

func copyFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	tmp := dst + ".tmp"
	out, err := os.Create(tmp)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		_ = out.Close()
		_ = os.Remove(tmp)
		return err
	}
	if err := out.Close(); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return os.Rename(tmp, dst)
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

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
