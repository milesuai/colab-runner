package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"time"

	"github.com/milesuai/colab-runner/internal/archive"
	"github.com/milesuai/colab-runner/internal/colab"
	"github.com/milesuai/colab-runner/internal/config"
	"github.com/milesuai/colab-runner/internal/notify"
	"github.com/milesuai/colab-runner/internal/watchdog"
)

var (
	version = "0.6.0"
	commit  = ""
	date    = ""
)

func formatVersion() string {
	v := strings.TrimPrefix(strings.TrimSpace(version), "v")
	if v == "" {
		v = "dev"
	}
	out := "colab-runner v" + v
	if commit != "" && commit != "none" {
		short := commit
		if len(short) > 7 {
			short = short[:7]
		}
		if date != "" && date != "unknown" {
			out += fmt.Sprintf(" (%s, %s)", short, date)
		} else {
			out += fmt.Sprintf(" (%s)", short)
		}
	}
	return out
}

func main() {
	if len(os.Args) < 2 {
		printUsage()
		os.Exit(2)
	}
	sub := os.Args[1]
	args := os.Args[2:]

	var err error
	switch sub {
	case "start":
		err = cmdStart(args)
	case "attach":
		err = cmdAttach(args)
	case "supervise":
		err = cmdSupervise(args)
	case "_supervisor":
		err = cmdSupervisorDaemon(args)
	case "replace":
		err = cmdReplace(args)
	case "cancel", "stop-job":
		err = cmdCancel(args)
	case "queue":
		err = cmdQueue(args)
	case "hold":
		err = cmdHold(args)
	case "stop":
		err = cmdStop(args)
	case "status":
		err = cmdStatus(args)
	case "limits", "quotas":
		err = cmdLimits(args)
	case "account", "accounts":
		err = cmdAccount(args)
	case "logs":
		err = cmdLogs(args)
	case "ssh":
		err = cmdSSH(args)
	case "sync":
		err = cmdSync(args)
	case "pull":
		err = cmdPull(args)
	case "ls":
		err = cmdList(args)
	case "notify-test":
		err = cmdNotifyTest(args)
	case "version", "-v", "--version":
		fmt.Println(formatVersion())
		return
	case "help", "-h", "--help":
		printUsage()
		return
	default:
		fmt.Fprintf(os.Stderr, "unknown command: %s\n\n", sub)
		printUsage()
		os.Exit(2)
	}

	if err != nil {
		var exitErr *exitCodeError
		if errors.As(err, &exitErr) {
			os.Exit(exitErr.code)
		}
		if isRunningSupervised() && (sub == "start" || sub == "attach") {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			if errors.Is(err, config.ErrWatchdogAlreadyRunning) {
				if os.Getenv(supervisorManagedEnv) == "1" {
					os.Exit(exitCodeAlreadyRunning)
				}
				return
			}
			if isRetryableSupervisedError(err) {
				os.Exit(exitCodeTempFail)
			}
			sess := strings.TrimSpace(os.Getenv(supervisorSessionEnv))
			if sess == "" {
				sess = extractSessionFlagValue(args)
			}
			if sess != "" {
				endOwnSessionSupervision(sess)
			}
			if os.Getenv(supervisorManagedEnv) == "1" {
				os.Exit(exitCodeTerminal)
			}
			return
		}
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
}

func handleFlagParseError(args []string, err error) error {
	if errors.Is(err, flag.ErrHelp) {
		return nil
	}
	if isRunningSupervised() {
		sess := strings.TrimSpace(os.Getenv(supervisorSessionEnv))
		if sess == "" {
			sess = extractSessionFlagValue(args)
		}
		if sess != "" {
			endOwnSessionSupervision(sess)
		}
		if os.Getenv(supervisorManagedEnv) == "1" {
			return &exitCodeError{code: exitCodeUsage}
		}
		return nil
	}
	return &exitCodeError{code: 2}
}

func isRetryableSupervisedError(err error) bool {
	if err == nil {
		return false
	}
	return errors.Is(err, watchdog.ErrLocalNetworkOffline) || errors.Is(err, colab.ErrExecLockBusy)
}

func extractSessionFlagValue(args []string) string {
	for i := 0; i < len(args); i++ {
		a := args[i]
		trimmed := strings.TrimLeft(a, "-")
		if !strings.HasPrefix(a, "-") {
			continue
		}
		if (trimmed == "s" || trimmed == "session") && i+1 < len(args) {
			return strings.TrimSpace(args[i+1])
		}
		if strings.HasPrefix(trimmed, "session=") {
			return strings.TrimSpace(strings.TrimPrefix(trimmed, "session="))
		}
		if strings.HasPrefix(trimmed, "s=") {
			return strings.TrimSpace(strings.TrimPrefix(trimmed, "s="))
		}
	}
	return ""
}

type exitCodeError struct {
	code int
}

func (e *exitCodeError) Error() string {
	return fmt.Sprintf("exit status %d", e.code)
}

func printUsage() {
	fmt.Print(`colab-runner — General-purpose Google Colab CLI watchdog, Drive sync & warm server reuse

Usage:
  colab-runner <command> [flags]

Commands:
  start        Provision/attach Colab VM, restore workdir, run command in tmux with heartbeat, idle hold & auto-resume
  attach       Attach a fresh watchdog to an already-running Colab VM & tmux job without interrupting it (preserves queue)
  supervise    Run or promote a session's watchdog under a macOS launchd agent (survives shell/agent exits, auto-reattaches)
  replace      Hot-swap the running job on an acquired VM (non-blocking stop/sync, --no-sync, --force, per-job --exclude)
  cancel       Stop ONLY the active job (optional --no-sync / --force) and hold the VM warm in idle state (alias: stop-job)
  queue        Manage sequential follow-up jobs on a live VM: queue <add|ls|rm|clear|resume>
  hold         Update warm-idle hold (--idle-timeout / --release) or proactive rotation (--pre-acquire-after) live
  stop         Full teardown: stop job, clear queue, flush final Drive sync, terminate VM & any standby, verify 0.00/hr billing
  status       Show watchdog/VM state, VM age, standby status, account, GPU/VRAM, /content disk free, CU rate, idle TTL & queue (--cached)
  limits       Show per-account CU balance, burn rate, live assignments by GPU, caps, and acquirable GPUs (--json)
  account      Manage multiple Colab accounts/profiles: account <login|add|ls|set|rm>
  logs         Show remote per-job logs (--job <id>, --list-jobs, --cached), watchdog log (--watchdog), or last CLI error (--last-error)
  ssh          Open interactive SSH to the VM using dedicated ~/.ssh/colab_ed25519 (optional --attach)
  sync         Trigger an immediate non-blocking locked Drive sync on the running VM
  pull         Download output files from Google Drive back to your Mac (works even after VM stops)
  ls           List saved output files on Google Drive for a session
  notify-test  Send a test notification to macOS Notification Center / Slack / webhook
  version      Print version

Run 'colab-runner <command> -h' for command-specific flags.
`)
}

type stringSliceFlag []string

func (s *stringSliceFlag) String() string { return strings.Join(*s, ",") }
func (s *stringSliceFlag) Set(v string) error {
	*s = append(*s, v)
	return nil
}

func flagWasSet(fs *flag.FlagSet, names ...string) bool {
	found := false
	fs.Visit(func(f *flag.Flag) {
		for _, n := range names {
			if f.Name == n {
				found = true
			}
		}
	})
	return found
}

func stageCodeArchiveForJob(store *config.SessionStore, jobID, localDir, gitRepo, gitRef string, excludes []string) (archivePath, resolvedLocalDir, resolvedGitRepo, resolvedGitRef, gitCommit string, err error) {
	if localDir != "" && (gitRepo != "" || gitRef != "") {
		return "", "", "", "", "", fmt.Errorf("use either --local-dir OR --git-repo/--git-ref, not both")
	}
	if localDir == "" && gitRepo == "" && gitRef == "" {
		return "", "", "", "", "", nil
	}

	outPath, err := store.StageJobArchivePath(jobID)
	if err != nil {
		return "", "", "", "", "", err
	}

	if gitRepo != "" || gitRef != "" {
		repo := gitRepo
		if repo == "" {
			repo = "."
		}
		ref := gitRef
		if ref == "" {
			ref = "HEAD"
		}
		absRepo, err := filepath.Abs(config.ExpandPath(repo))
		if err != nil {
			return "", "", "", "", "", fmt.Errorf("resolve git repo: %w", err)
		}
		res, err := archive.CreateGitArchive(absRepo, ref, outPath)
		if err != nil {
			return "", "", "", "", "", err
		}
		return outPath, "", absRepo, ref, res.CommitSHA, nil
	}

	absDir, err := filepath.Abs(config.ExpandPath(localDir))
	if err != nil {
		return "", "", "", "", "", fmt.Errorf("resolve local dir: %w", err)
	}
	if _, _, err := archive.PackLocalDir(absDir, outPath, excludes); err != nil {
		return "", "", "", "", "", err
	}
	return outPath, absDir, "", "", "", nil
}

func ensureLiveControlWatchdog(store *config.SessionStore) (int, *config.SessionState, error) {
	pid, alive := store.IsWatchdogAlive()
	if !alive {
		return 0, nil, fmt.Errorf("no live watchdog running for session %q (start one with 'colab-runner start -s %s ...')", store.Session, store.Session)
	}
	st, err := store.LoadState()
	if err != nil {
		return 0, nil, fmt.Errorf("load session state: %w", err)
	}
	if st.ControlVersion < config.ControlProtocolVersion {
		return 0, nil, fmt.Errorf(
			"live watchdog (pid %d) for session %q was started with an older colab-runner version without live-control support; wait for its current job to finish or stop it cleanly first",
			pid, store.Session,
		)
	}
	return pid, st, nil
}

var (
	errControlWaitTimeout  = errors.New("timed out waiting for watchdog ack")
	errControlWaitDetached = errors.New("detached while waiting for watchdog ack")
)

func parseBootstrapStallTimeout(raw string, explicit bool) (sec int, disabled bool, err error) {
	dur, err := config.ParseDurationFlag(raw)
	if err != nil {
		return 0, false, fmt.Errorf("--bootstrap-stall-timeout: %w", err)
	}
	if dur == 0 {
		return 0, explicit, nil
	}
	if dur < 60*time.Second {
		return 0, false, fmt.Errorf("--bootstrap-stall-timeout must be 0 (disabled) or at least 60s (got %s)", dur)
	}
	return int((dur + time.Second - 1) / time.Second), false, nil
}

func formatAge(rfc3339 string) string {
	t, err := time.Parse(time.RFC3339, rfc3339)
	if err != nil {
		return rfc3339
	}
	d := time.Since(t).Round(time.Second)
	if d < 0 {
		d = 0
	}
	return d.String()
}

func formatDiskLine(usedGB, totalGB, freeGB float64) string {
	warn := ""
	if freeGB < 15.0 {
		warn = " [LOW DISK]"
	}
	return fmt.Sprintf("%.1f / %.1f GiB used (%.1f GiB free)%s", usedGB, totalGB, freeGB, warn)
}

func tailLinesStr(content string, n int) string {
	trimmed := strings.TrimRight(content, "\n")
	if trimmed == "" {
		return ""
	}
	all := strings.Split(trimmed, "\n")
	if n > 0 && len(all) > n {
		all = all[len(all)-n:]
	}
	return strings.Join(all, "\n")
}

func execProbeWithRetry(ctx context.Context, client *colab.ExecClient, session, code string, kernelTimeoutSec int, maxAttempts int) (*colab.ProbeResult, colab.CmdResult, error) {
	if maxAttempts < 1 {
		maxAttempts = 1
	}
	var lastRes colab.CmdResult
	var lastErr error
	for try := 1; try <= maxAttempts; try++ {
		res := client.ExecPython(ctx, session, code, kernelTimeoutSec)
		lastRes = res
		if errors.Is(res.Err, colab.ErrExecLockBusy) {
			return nil, res, colab.ErrExecLockBusy
		}
		probe, err := colab.ParseProbeOutput(res.Stdout)
		if res.OK() && err == nil {
			return probe, res, nil
		}
		lastErr = err
		if lastErr == nil && !res.OK() {
			lastErr = fmt.Errorf("colab exec exit %d", res.ExitCode)
		}
		if try < maxAttempts && colab.IsTransientExecError(res, err) {
			backoff := time.Duration(try) * time.Second
			select {
			case <-ctx.Done():
				return nil, res, ctx.Err()
			case <-time.After(backoff):
			}
			continue
		}
		return nil, res, lastErr
	}
	return nil, lastRes, lastErr
}

func sendControlAndWait(store *config.SessionStore, cmd *config.ControlCommand, timeout time.Duration) (*config.ControlAck, error) {
	pid, _, err := ensureLiveControlWatchdog(store)
	if err != nil {
		return nil, err
	}
	if cmd.ID == "" {
		cmd.ID = config.NewRunID()
	}
	if err := store.WriteCommand(cmd); err != nil {
		return nil, fmt.Errorf("write control command: %w", err)
	}
	_ = config.WakeProcess(pid)

	sigCtx, stopSig := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stopSig()

	var deadline time.Time
	if timeout > 0 {
		deadline = time.Now().Add(timeout)
	}
	printedWait := false
	waitNoticeAt := time.Now().Add(3 * time.Second)
	lastStateCheck := time.Time{}
	lastPhase := ""
	lastDetail := ""
	lastProgressPrint := time.Time{}

	for deadline.IsZero() || time.Now().Before(deadline) {
		ack, ok, err := store.ReadAck(cmd.ID)
		if err != nil {
			return nil, fmt.Errorf("read control ack: %w", err)
		}
		if ok {
			store.DeleteAck(cmd.ID)
			if !ack.OK {
				return ack, fmt.Errorf("%s", ack.Error)
			}
			return ack, nil
		}
		if _, alive := store.IsWatchdogAlive(); !alive {
			return nil, fmt.Errorf("watchdog (pid %d) exited before acknowledging %s", pid, cmd.Action)
		}

		now := time.Now()
		if now.Sub(lastStateCheck) >= time.Second {
			lastStateCheck = now
			if st, err := store.LoadState(); err == nil && st != nil && st.PendingTransition != nil && st.PendingTransition.CommandID == cmd.ID {
				tr := st.PendingTransition
				if tr.Phase != lastPhase || tr.Detail != lastDetail || now.Sub(lastProgressPrint) >= 15*time.Second {
					lastPhase = tr.Phase
					lastDetail = tr.Detail
					lastProgressPrint = now
					printedWait = true
					elapsed := ""
					if tr.StartedAt != "" {
						elapsed = fmt.Sprintf(" (%s)", formatAge(tr.StartedAt))
					}
					detail := ""
					if tr.Detail != "" {
						detail = ": " + truncateLocal(tr.Detail, 140)
					}
					fmt.Printf("  [%s] phase=%s%s%s\n", cmd.Action, tr.Phase, elapsed, detail)
				}
			}
		}

		if !printedWait && now.After(waitNoticeAt) {
			printedWait = true
			fmt.Printf("Waiting for watchdog (pid %d) to complete %s...\n", pid, cmd.Action)
		}

		select {
		case <-sigCtx.Done():
			fmt.Printf("\nDetached locally — watchdog (pid %d) continues %s in the background.\nCheck status: colab-runner status -s %s\n", pid, cmd.Action, store.Session)
			return nil, errControlWaitDetached
		case <-time.After(150 * time.Millisecond):
		}
	}
	return nil, fmt.Errorf("%w after %s (watchdog pid %d is still active and completing %s; check 'colab-runner status -s %s')",
		errControlWaitTimeout, timeout, pid, cmd.Action, store.Session)
}

func waitForJobCompletion(store *config.SessionStore, runID string) (int, error) {
	ctx, stopSig := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stopSig()

	ticker := time.NewTicker(2 * time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			fmt.Println("Detached locally (watchdog and remote job remain running).")
			return 0, nil
		case <-ticker.C:
			st, err := store.LoadState()
			if err != nil {
				continue
			}
			for i := len(st.JobHistory) - 1; i >= 0; i-- {
				rec := st.JobHistory[i]
				if rec.RunID == runID {
					rc := 0
					if rec.ExitCode != nil {
						rc = *rec.ExitCode
					}
					fmt.Printf("Job %s finished (status=%s, exit=%d).\n", rec.ID, rec.Status, rc)
					return rc, nil
				}
			}
			if _, alive := store.IsWatchdogAlive(); !alive {
				if st.LastExitCode != nil {
					return *st.LastExitCode, nil
				}
				return 0, nil
			}
		}
	}
}

func cmdStart(args []string) error {
	fs := flag.NewFlagSet("start", flag.ContinueOnError)
	session := fs.String("session", "", "Colab session name (required)")
	fs.StringVar(session, "s", "", "Colab session name (shorthand)")
	cmdStr := fs.String("cmd", "", "Shell command to execute inside the remote workdir (required)")
	jobName := fs.String("name", "", "Optional label for this job (shown in status and history)")
	remote := fs.String("remote", "", "rclone remote destination (default: gdrive:colab-work/<session>)")
	workdir := fs.String("workdir", config.DefaultWorkdir, "Remote working directory on VM NVMe")
	setup := fs.String("setup", "", "Optional idempotent setup command run on every fresh/recovered VM before --cmd")
	rerunSetup := fs.Bool("rerun-setup", false, "Force re-running --setup even when reusing a warm VM with unchanged manifests")
	localDir := fs.String("local-dir", "", "Pack a local directory into 1 tar.gz (respecting .gitignore) and unpack into remote workdir")
	gitRepo := fs.String("git-repo", "", "Export a local git repo via `git archive` at --git-ref (default HEAD) and upload as 1 tar.gz")
	gitRef := fs.String("git-ref", "", "Git commit/branch/tag for `git archive` (defaults to HEAD when --git-repo is set; defaults --git-repo to '.')")
	gpu := fs.String("gpu", "", "GPU accelerator, 'auto' (cost order: G4,A100:high-mem,H100), or comma-separated fallback list (e.g. G4,A100:high-mem,H100)")
	gpuOrder := fs.String("gpu-order", "explicit", "GPU ordering: 'explicit' (keep --gpu list order) or 'cost' (prefer G4 -> A100 -> H100 -> L4 -> T4)")
	tpu := fs.String("tpu", "", "TPU accelerator (v5e1, v6e1)")
	highMem := fs.Bool("high-mem", false, "Request high-RAM machine shape")
	minVRAM := fs.Float64("min-vram-gb", 0, "Reject & retry VM if assigned GPU has less than this many GiB VRAM (e.g. 75 to reject 40GB A100)")
	accountFlag := fs.String("account", "", "Pin session to a specific Colab account profile (default: auto across enabled accounts, or $COLAB_RUNNER_ACCOUNT)")
	accountsFlag := fs.String("accounts", "", "Comma-separated Colab account profiles to try, or 'auto' for all enabled accounts (or $COLAB_RUNNER_ACCOUNTS)")
	minBalanceCU := fs.Float64("min-balance-cu", 0, "Minimum CU balance floor per account (skip acquiring when account balance <= floor)")
	reprovision := fs.Bool("reprovision", false, "Allow tearing down and reprovisioning an existing live VM if it fails --gpu / --min-vram-gb")
	acquireRetries := fs.Int("acquire-retries", 20, "Max VM/GPU acquisition retry rounds when capacity is unavailable (0 = retry indefinitely)")
	acquireInterval := fs.Int("acquire-interval", 30, "Base wait seconds between GPU acquisition retries (elapsed-aware; fast failures back off up to 120s)")
	acquireParallel := fs.Bool("acquire-parallel", false, "Race eligible (account, GPU) candidates concurrently, keeping the highest-priority match and stopping extras")
	noAccountLock := fs.Bool("no-account-lock", false, "Disable cross-session per-account assign serialization lock")
	bootstrapTimeout := fs.Int("bootstrap-timeout", config.DefaultBootstrapTimeout, "Max overall seconds for remote detached bootstrap/setup before timing out")
	bootstrapStallTimeoutStr := fs.String("bootstrap-stall-timeout", "5m", "Max time with no bootstrap phase/log progress before killing & retrying on the same VM (e.g. 5m, 300s; 0 = disable)")
	heartbeatSec := fs.Int("heartbeat-interval", 300, "Kernel heartbeat interval in seconds (keeps Colab alive 12-24h)")
	syncSec := fs.Int("sync-interval", 300, "Periodic Drive sync interval in seconds")
	pollSec := fs.Int("poll-interval", 30, "Health probe polling interval in seconds")
	failThresh := fs.Int("failure-threshold", 3, "Consecutive probe failures before declaring VM lost")
	maxRestarts := fs.Int("max-restarts", 10, "Maximum automatic VM reprovisions/restarts")
	retryNonZero := fs.Bool("retry-nonzero", false, "Also retry if the user command exits non-zero")
	continueOnError := fs.Bool("continue-on-error", false, "Continue running subsequent queued jobs even if a job exits non-zero (default: fail-stop)")
	keep := fs.Bool("keep", false, "Keep VM running after command finishes without heartbeat (legacy; prefer --idle-timeout)")
	idleTimeoutStr := fs.String("idle-timeout", "", "Keep VM warm with heartbeats after job exits until TTL (e.g. 20m, 30m; default 0 = auto-stop, or COLAB_IDLE_TIMEOUT)")
	allowLongIdle := fs.Bool("allow-long-idle", false, "Allow --idle-timeout > 60m (guardrail against unintended GPU CU burn)")
	preAcquireAfterStr := fs.String("pre-acquire-after", "", "Start acquiring a standby VM once primary VM age reaches this duration (e.g. 22h, 23h; default 0 = disabled)")
	preAcquireCutoverStr := fs.String("pre-acquire-cutover", config.CutoverImmediate, "Standby cutover policy once pre-bootstrapped: 'immediate' (default, minimizes double CU burn) or 'on-job-end'")
	rotateGraceStr := fs.String("rotate-grace", "60s", "Graceful SIGTERM checkpoint wait on primary VM before SIGKILL during proactive cutover (e.g. 60s, 2m)")
	replaceFlag := fs.Bool("replace", false, "If a job is already running on this session, gracefully stop & replace it on the same VM")
	attachIfRunning := fs.Bool("attach-if-running", false, "If no local watchdog is running but remote tmux job is alive, attach seamlessly instead of failing")
	noSync := fs.Bool("no-sync", false, "With --replace: skip Drive sync after stopping the previous job")
	skipFinalSync := fs.Bool("skip-final-sync", false, "Alias for --no-sync (with --replace)")
	forceFlag := fs.Bool("force", false, "With --replace: skip graceful SIGTERM wait and SIGKILL previous job immediately")
	killNowFlag := fs.Bool("kill-now", false, "Alias for --force (with --replace)")
	graceTimeoutStr := fs.String("grace-timeout", "60s", "With --replace: max graceful SIGTERM wait before SIGKILL (e.g. 60s, 2m)")
	replaceTimeoutStr := fs.String("replace-timeout", "15m", "With --replace: max CLI wait for watchdog ack (0 = wait indefinitely)")
	enqueueFlag := fs.Bool("enqueue", false, "If a job is already running on this session, append this job to the sequential queue")
	noDrive := fs.Bool("no-drive-sync", false, "Disable rclone Drive sync (for local/ephemeral testing)")
	detach := fs.Bool("detach", false, "Run watchdog detached in the background (logs to ~/.local/state/colab-runner/<session>/watchdog.log)")
	fs.BoolVar(detach, "d", false, "Detach watchdog (shorthand)")
	launchdFlag := fs.Bool("launchd", false, "macOS: run watchdog under a launchd LaunchAgent (survives shell/agent exits & auto-reattaches; or set COLAB_RUNNER_LAUNCHD=1)")
	supervisedFlag := fs.Bool("supervised", false, "Alias for --launchd")
	sshKey := fs.String("ssh-key", config.DefaultSSHKey(), "Dedicated SSH key path for Colab (never touches other keys)")
	rcloneConf := fs.String("rclone-config", config.DefaultRcloneConfig(), "Path to local rclone.conf")
	noMacOSNotify := fs.Bool("no-macos-notify", false, "Disable macOS desktop notifications")
	noPreventSleep := fs.Bool("no-prevent-sleep", false, "Allow macOS idle sleep while watchdog runs (default: uses caffeinate -i on macOS)")
	slackWebhook := fs.String("slack-webhook", "", "Slack incoming webhook URL (or set COLAB_SLACK_WEBHOOK_URL)")
	webhook := fs.String("webhook", "", "Generic/Discord/ntfy webhook URL (or set COLAB_WEBHOOK_URL)")
	var extraExcludes stringSliceFlag
	fs.Var(&extraExcludes, "exclude", "Additional rclone exclude pattern (repeatable)")
	runID := fs.String("run-id", "", "Internal: reuse run ID across detached spawn")

	if err := fs.Parse(args); err != nil {
		return handleFlagParseError(args, err)
	}
	if *session == "" {
		return fmt.Errorf("--session / -s is required")
	}
	if *cmdStr == "" {
		return fmt.Errorf("--cmd is required")
	}
	if *localDir != "" && (*gitRepo != "" || *gitRef != "") {
		return fmt.Errorf("use either --local-dir OR --git-repo/--git-ref, not both")
	}
	if *replaceFlag && *enqueueFlag {
		return fmt.Errorf("use either --replace OR --enqueue, not both")
	}
	if *replaceFlag && *attachIfRunning {
		return fmt.Errorf("use either --replace OR --attach-if-running, not both")
	}
	acctSingle := strings.TrimSpace(*accountFlag)
	acctMulti := strings.TrimSpace(*accountsFlag)
	if acctSingle == "" && acctMulti == "" {
		acctSingle = strings.TrimSpace(os.Getenv("COLAB_RUNNER_ACCOUNT"))
		acctMulti = strings.TrimSpace(os.Getenv("COLAB_RUNNER_ACCOUNTS"))
	}
	if acctSingle != "" && acctMulti != "" {
		return fmt.Errorf("use either --account OR --accounts, not both")
	}
	if *gpuOrder != "" && !strings.EqualFold(*gpuOrder, "explicit") && !strings.EqualFold(*gpuOrder, "cost") {
		return fmt.Errorf("invalid --gpu-order %q (expected 'explicit' or 'cost')", *gpuOrder)
	}

	acctStore, err := loadAccountStore()
	if err != nil {
		return err
	}
	candidateAccounts, err := acctStore.ResolveCandidates(acctSingle, acctMulti)
	if err != nil {
		return err
	}

	idleRaw := *idleTimeoutStr
	idleExplicit := flagWasSet(fs, "idle-timeout")
	if !idleExplicit && idleRaw == "" {
		idleRaw = os.Getenv("COLAB_IDLE_TIMEOUT")
	}
	idleSec, err := config.ParseIdleTimeout(idleRaw, *allowLongIdle)
	if err != nil {
		return err
	}
	preAcquireAfterSec, err := config.ParsePreAcquireAfter(*preAcquireAfterStr)
	if err != nil {
		return err
	}
	preAcquireCutover, err := config.ParsePreAcquireCutover(*preAcquireCutoverStr)
	if err != nil {
		return err
	}
	rotateGraceSec, err := config.ParseRotateGrace(*rotateGraceStr)
	if err != nil {
		return err
	}
	if preAcquireAfterSec > 0 && preAcquireAfterSec < 1800 {
		fmt.Fprintf(os.Stderr, "WARN: --pre-acquire-after %s is very short (<30m); standby acquisition + bootstrap can take several minutes and may trigger frequent rotations.\n", config.FormatDurationSec(preAcquireAfterSec))
	}
	if preAcquireAfterSec > 0 && *noDrive {
		fmt.Fprintf(os.Stderr, "WARN: --pre-acquire-after %s is set with --no-drive-sync; local /content/work outputs cannot be transferred across VM rotation without Drive sync.\n", config.FormatDurationSec(preAcquireAfterSec))
	}
	bootstrapStallSec, bootstrapStallDisabled, err := parseBootstrapStallTimeout(*bootstrapStallTimeoutStr, flagWasSet(fs, "bootstrap-stall-timeout"))
	if err != nil {
		return err
	}

	store, err := config.NewSessionStore(*session, "")
	if err != nil {
		return err
	}

	excludes := append([]string(nil), config.DefaultExcludes...)
	excludes = append(excludes, extraExcludes...)

	// Single-watchdog coordination: if a live watchdog already owns this session,
	// route cleanly to it (seamless warm reuse when idle, or --replace / --enqueue)
	// rather than spawning a second competing watchdog!
	if pid, alive := store.IsWatchdogAlive(); alive {
		if isRunningSupervised() {
			return fmt.Errorf("%w for session %q (pid %d)", config.ErrWatchdogAlreadyRunning, *session, pid)
		}
		st, _ := store.LoadState()
		if st == nil || st.ControlVersion < config.ControlProtocolVersion {
			return fmt.Errorf(
				"session %q already has an active watchdog (pid %d) started by an older colab-runner version; wait for it to finish or run 'colab-runner stop -s %s'",
				*session, pid, *session,
			)
		}
		if st.GPUName != "" || st.VRAMGB > 0 {
			if err := watchdog.CheckGPURequirements(st.GPUName, st.VRAMGB, *gpu, *minVRAM); err != nil {
				return fmt.Errorf("%w; refusing to tear down active VM while watchdog (pid %d) is running (stop it first with 'colab-runner stop -s %s')", err, pid, *session)
			}
		}

		isIdle := st.VMState == "idle"
		if !isIdle && *attachIfRunning {
			fmt.Printf("Session %q already has an active watchdog (pid %d, state=%s, run_id=%s).\n", *session, pid, st.VMState, st.RunID)
			fmt.Printf("Check status: colab-runner status -s %s\n", *session)
			return nil
		}
		if !isIdle && !*replaceFlag && !*enqueueFlag {
			cur := st.RunID
			if st.CurrentJob != nil {
				cur = st.CurrentJob.ID
			}
			return fmt.Errorf(
				"session %q already has an active watchdog (pid %d, state=%s, job=%s). Use 'colab-runner replace -s %s ...' (or 'start --replace') to swap jobs on the same VM, 'colab-runner queue add -s %s ...' (or 'start --enqueue') to run next, or 'colab-runner stop -s %s' for full teardown",
				*session, pid, st.VMState, cur, *session, *session, *session,
			)
		}

		jobID := "j-" + config.NewRunID()[:8]
		archivePath, resolvedLocal, resolvedRepo, resolvedRef, gitCommit, err := stageCodeArchiveForJob(store, jobID, *localDir, *gitRepo, *gitRef, excludes)
		if err != nil {
			return err
		}
		job := &config.JobSpec{
			ID:          jobID,
			Name:        *jobName,
			Cmd:         *cmdStr,
			Setup:       *setup,
			RerunSetup:  *rerunSetup,
			LocalDir:    resolvedLocal,
			GitRepo:     resolvedRepo,
			GitRef:      resolvedRef,
			GitCommit:   gitCommit,
			ArchivePath: archivePath,
			Excludes:    append([]string(nil), extraExcludes...),
			MinVRAMGB:   *minVRAM,
			GPU:         *gpu,
			CreatedAt:   time.Now().UTC().Format(time.RFC3339),
		}
		if flagWasSet(fs, "no-drive-sync") {
			v := *noDrive
			job.NoDriveSync = &v
		}
		if flagWasSet(fs, "retry-nonzero") {
			v := *retryNonZero
			job.RetryNonZero = &v
		}
		if flagWasSet(fs, "continue-on-error") {
			v := *continueOnError
			job.ContinueOnError = &v
		}
		if idleExplicit || idleRaw != "" {
			v := idleSec
			job.IdleTimeoutSec = &v
			job.AllowLongIdle = *allowLongIdle
		}
		if flagWasSet(fs, "pre-acquire-after") {
			v := preAcquireAfterSec
			job.PreAcquireAfterSec = &v
		}
		if flagWasSet(fs, "pre-acquire-cutover") {
			job.PreAcquireCutover = preAcquireCutover
		}
		if flagWasSet(fs, "rotate-grace") {
			v := rotateGraceSec
			job.RotateGraceSec = &v
		}

		if *enqueueFlag {
			q, err := store.EnqueueJob(*job)
			if err != nil {
				if archivePath != "" {
					_ = os.Remove(archivePath)
				}
				return err
			}
			_, _ = sendControlAndWait(store, &config.ControlCommand{Action: config.ActionWake}, 15*time.Second)
			fmt.Printf("Enqueued job %s onto live session %q (position %d, watchdog pid %d)\n", job.ID, *session, len(q.Jobs), pid)
			if q.Paused {
				fmt.Printf("Note: queue is currently paused (%s). Run 'colab-runner queue resume -s %s' when ready.\n", q.PauseReason, *session)
			}
			return nil
		}

		graceDur, err := config.ParseDurationFlag(*graceTimeoutStr)
		if err != nil {
			if archivePath != "" {
				_ = os.Remove(archivePath)
			}
			return fmt.Errorf("--grace-timeout: %w", err)
		}
		waitDur, err := config.ParseDurationFlag(*replaceTimeoutStr)
		if err != nil {
			if archivePath != "" {
				_ = os.Remove(archivePath)
			}
			return fmt.Errorf("--replace-timeout: %w", err)
		}

		action := config.ActionSubmit
		if *replaceFlag {
			action = config.ActionReplace
		}
		ack, err := sendControlAndWait(store, &config.ControlCommand{
			Action:   action,
			Job:      job,
			NoSync:   *noSync || *skipFinalSync,
			Force:    *forceFlag || *killNowFlag,
			GraceSec: int(graceDur.Seconds()),
		}, waitDur)
		if err != nil {
			if errors.Is(err, errControlWaitDetached) {
				return nil
			}
			// Never delete staged archive if the watchdog is still processing our command!
			if archivePath != "" && !errors.Is(err, errControlWaitTimeout) {
				_ = os.Remove(archivePath)
			}
			return err
		}
		fmt.Printf("Reused live VM for session %q (watchdog pid %d): %s\n", *session, pid, ack.Message)
		fmt.Printf("Check status: colab-runner status -s %s\n", *session)
		if !*detach && !*launchdFlag && !*supervisedFlag && ack.RunID != "" {
			rc, err := waitForJobCompletion(store, ack.RunID)
			if err != nil {
				return err
			}
			if rc != 0 {
				return &exitCodeError{code: rc}
			}
		}
		return nil
	}

	if !*noDrive {
		// Validate Drive OAuth config before launching launchd/detached watchdog or burning any Colab VM.
		remExplicit := flagWasSet(fs, "remote")
		rcExplicit := flagWasSet(fs, "rclone-config")
		checkPair := func(confPath, remSpec string) error {
			if strings.TrimSpace(confPath) == "" {
				confPath = config.DefaultRcloneConfig()
			}
			confPath = config.ExpandPath(confPath)
			if strings.TrimSpace(remSpec) == "" {
				remSpec = config.DefaultRemotePrefix + "/" + *session
			}
			return colab.ValidateDriveConfig(confPath, remSpec)
		}
		if len(candidateAccounts) > 0 {
			seen := map[string]bool{}
			for _, acct := range candidateAccounts {
				cPath := *rcloneConf
				if !rcExplicit && strings.TrimSpace(acct.RcloneConfig) != "" {
					cPath = acct.RcloneConfig
				}
				rSpec := *remote
				if !remExplicit && strings.TrimSpace(acct.RemotePrefix) != "" {
					rSpec = strings.TrimRight(strings.TrimSpace(acct.RemotePrefix), "/") + "/" + *session
				}
				key := cPath + "\x00" + rSpec
				if seen[key] {
					continue
				}
				seen[key] = true
				if err := checkPair(cPath, rSpec); err != nil {
					return err
				}
			}
		} else {
			if err := checkPair(*rcloneConf, *remote); err != nil {
				return err
			}
		}
	}

	useLaunchd := (*launchdFlag || *supervisedFlag || (*detach && os.Getenv("COLAB_RUNNER_LAUNCHD") == "1")) && !isRunningSupervised()
	if useLaunchd {
		exe, err := os.Executable()
		if err != nil {
			return fmt.Errorf("resolve executable: %w", err)
		}
		reArgs := append([]string{exe, "start"}, stripLaunchdAndDetachFlags(args)...)
		if !*replaceFlag && !argsContainFlag(reArgs, "--attach-if-running") {
			reArgs = append(reArgs, "--attach-if-running")
		}
		// Pin a unique RunID in the supervisor unit so a crash/SIGKILL respawn recognizes its
		// own already-completed/idle run without re-executing --cmd, while a fresh `start --launchd`
		// with a new command gets a brand-new RunID and reuses an idle warm VM cleanly!
		if !argsContainFlag(reArgs, "--run-id") {
			unitRunID := strings.TrimSpace(*runID)
			if unitRunID == "" {
				unitRunID = config.NewRunID()
			}
			reArgs = append(reArgs, "--run-id", unitRunID)
		}
		label, unitPath, wdPID, err := startLaunchdAgent(*session, reArgs, store.LogPath)
		if err != nil {
			return err
		}
		if wdPID > 0 {
			fmt.Printf("Supervised watchdog started (pid %d) for session %q (daemon=%s)\n", wdPID, *session, label)
		} else {
			fmt.Printf("Supervised watchdog queued for session %q (daemon=%s)\n", *session, label)
		}
		fmt.Printf("Unit        : %s\n", unitPath)
		if idleSec > 0 {
			fmt.Printf("Warm idle hold: %s after completion\n", config.FormatDurationSec(idleSec))
			if idleSec > config.MaxSafeIdleTimeoutSec {
				fmt.Printf("WARN: long idle timeout (%s) enabled via --allow-long-idle; run 'colab-runner stop -s %s' when done.\n", config.FormatDurationSec(idleSec), *session)
			}
		}
		if preAcquireAfterSec > 0 {
			fmt.Printf("Pre-acquire : after %s (cutover=%s, rotate-grace=%s)\n", config.FormatDurationSec(preAcquireAfterSec), preAcquireCutover, config.FormatDurationSec(rotateGraceSec))
		}
		fmt.Printf("Watchdog log: %s\n", store.LogPath)
		fmt.Printf("Check status: colab-runner status -s %s\n", *session)
		return nil
	}

	if *detach && !isRunningSupervised() {
		// Re-exec ourselves without --detach, writing stdout/stderr to watchdog.log.
		reArgs := append([]string{"start"}, stripLaunchdAndDetachFlags(args)...)
		exe, err := os.Executable()
		if err != nil {
			return fmt.Errorf("resolve executable: %w", err)
		}
		logFile, err := os.OpenFile(store.LogPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
		if err != nil {
			return fmt.Errorf("open watchdog log: %w", err)
		}
		child := exec.Command(exe, reArgs...)
		child.Env = scrubDetachedEnv(os.Environ())
		child.Stdout = logFile
		child.Stderr = logFile
		configureDetachedProcess(child)
		if err := child.Start(); err != nil {
			_ = logFile.Close()
			return fmt.Errorf("start detached watchdog: %w", err)
		}
		_ = logFile.Close()
		fmt.Printf("Detached watchdog started (pid %d) for session %q\n", child.Process.Pid, *session)
		if runtime.GOOS == "darwin" && runningUnderAgentHarness() {
			fmt.Printf("Tip: running inside an agent harness; pass --launchd (or set COLAB_RUNNER_LAUNCHD=1) so macOS launchd supervises this watchdog independently of agent session restarts.\n")
		}
		if idleSec > 0 {
			fmt.Printf("Warm idle hold: %s after completion\n", config.FormatDurationSec(idleSec))
			if idleSec > config.MaxSafeIdleTimeoutSec {
				fmt.Printf("WARN: long idle timeout (%s) enabled via --allow-long-idle; run 'colab-runner stop -s %s' when done.\n", config.FormatDurationSec(idleSec), *session)
			}
		}
		if preAcquireAfterSec > 0 {
			fmt.Printf("Pre-acquire : after %s (cutover=%s, rotate-grace=%s)\n", config.FormatDurationSec(preAcquireAfterSec), preAcquireCutover, config.FormatDurationSec(rotateGraceSec))
		}
		fmt.Printf("Watchdog log: %s\n", store.LogPath)
		fmt.Printf("Check status: colab-runner status -s %s\n", *session)
		return nil
	}

	// Preserve any previously recorded race-acquired Colab session name so restarting `start`
	// after an interrupted race does not forget an existing "<session>-a100" / "<session>-g4" VM.
	prevCfg, _ := store.LoadConfig()
	prevSt, _ := store.LoadState()
	prevColabSession := ""
	if prevSt != nil && strings.TrimSpace(prevSt.ColabSession) != "" {
		prevColabSession = strings.TrimSpace(prevSt.ColabSession)
	} else if prevCfg != nil && strings.TrimSpace(prevCfg.ColabSession) != "" {
		prevColabSession = strings.TrimSpace(prevCfg.ColabSession)
	}

	var candidateAcctNames []string
	for _, a := range candidateAccounts {
		candidateAcctNames = append(candidateAcctNames, a.Name)
	}
	pinnedAccount := ""
	if acctSingle != "" {
		pinnedAccount = acctSingle
	} else if len(candidateAccounts) == 1 && !candidateAccounts[0].IsDefault() {
		pinnedAccount = candidateAccounts[0].Name
	}
	remoteExplicit := flagWasSet(fs, "remote")
	rcloneExplicit := flagWasSet(fs, "rclone-config")
	resolvedRemote := *remote
	resolvedRclone := *rcloneConf
	if len(candidateAccounts) == 1 {
		if !remoteExplicit && strings.TrimSpace(candidateAccounts[0].RemotePrefix) != "" {
			resolvedRemote = strings.TrimRight(strings.TrimSpace(candidateAccounts[0].RemotePrefix), "/") + "/" + *session
		}
		if !rcloneExplicit && strings.TrimSpace(candidateAccounts[0].RcloneConfig) != "" {
			resolvedRclone = config.ExpandPath(candidateAccounts[0].RcloneConfig)
		}
	}

	cfg := &config.RunConfig{
		Session:                       *session,
		ColabSession:                  prevColabSession,
		Account:                       pinnedAccount,
		Accounts:                      candidateAcctNames,
		Cmd:                           *cmdStr,
		JobName:                       *jobName,
		Remote:                        resolvedRemote,
		RemoteExplicit:                remoteExplicit,
		Workdir:                       *workdir,
		Setup:                         *setup,
		RerunSetup:                    *rerunSetup,
		LocalDir:                      *localDir,
		GitRepo:                       *gitRepo,
		GitRef:                        *gitRef,
		GPU:                           *gpu,
		GPUOrder:                      *gpuOrder,
		TPU:                           *tpu,
		HighMem:                       *highMem,
		MinVRAMGB:                     *minVRAM,
		MinBalanceCU:                  *minBalanceCU,
		Reprovision:                   *reprovision,
		AcquireRetries:                *acquireRetries,
		AcquireInterval:               *acquireInterval,
		AcquireParallel:               *acquireParallel,
		NoAccountLock:                 *noAccountLock,
		BootstrapTimeoutSec:           *bootstrapTimeout,
		BootstrapStallTimeoutSec:      bootstrapStallSec,
		BootstrapStallTimeoutDisabled: bootstrapStallDisabled,
		HeartbeatInterval:             *heartbeatSec,
		SyncInterval:                  *syncSec,
		PollInterval:                  *pollSec,
		FailureThreshold:              *failThresh,
		MaxRestarts:                   *maxRestarts,
		RetryNonZero:                  *retryNonZero,
		ContinueOnError:               *continueOnError,
		KeepOnExit:                    *keep,
		IdleTimeoutSec:                idleSec,
		AllowLongIdle:                 *allowLongIdle,
		PreAcquireAfterSec:            preAcquireAfterSec,
		PreAcquireCutover:             preAcquireCutover,
		RotateGraceSec:                rotateGraceSec,
		NoDriveSync:                   *noDrive,
		SSHKey:                        *sshKey,
		RcloneConfig:                  resolvedRclone,
		RcloneConfigExplicit:          rcloneExplicit,
		Excludes:                      excludes,
		MacOSNotify:                   !*noMacOSNotify,
		SlackWebhook:                  *slackWebhook,
		Webhook:                       *webhook,
		RunID:                         *runID,
	}
	cfg.Normalize()

	// Tee foreground output to both stdout and watchdog.log for easy `logs --watchdog`.
	logFile, err := os.OpenFile(store.LogPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	var out io.Writer = os.Stdout
	if err == nil {
		defer logFile.Close()
		// Avoid duplicate lines if stdout is already redirected to watchdog.log (detached child).
		fiOut, err1 := os.Stdout.Stat()
		fiLog, err2 := logFile.Stat()
		if err1 == nil && err2 == nil && os.SameFile(fiOut, fiLog) {
			out = os.Stdout
		} else {
			out = io.MultiWriter(os.Stdout, logFile)
		}
	}

	if idleSec > config.MaxSafeIdleTimeoutSec {
		_, _ = fmt.Fprintf(out, "[%s] [%s] WARN: long --idle-timeout %s enabled via --allow-long-idle; remember to stop when done\n",
			time.Now().Format("2006-01-02 15:04:05"), cfg.Session, config.FormatDurationSec(idleSec))
	}

	notifier := notify.New(cfg.Session, cfg.MacOSNotify, cfg.SlackWebhook, cfg.Webhook)
	client := colab.NewExecClient()
	client.LockSession = cfg.Session
	wd := watchdog.New(cfg, store, client, notifier, out)
	wd.AccountStore = acctStore
	wd.CandidateAccounts = candidateAccounts
	wd.ReplaceExistingOnAttach = *replaceFlag
	wd.ReplaceNoSyncOnAttach = *noSync || *skipFinalSync
	wd.ReplaceForceOnAttach = *forceFlag || *killNowFlag
	wd.AttachIfRunning = *attachIfRunning
	wd.OnBeforeExit = makeBeforeExitSupervisionHook(cfg.Session)

	// On macOS, spawn `caffeinate -i -w <our_pid>` so idle system sleep doesn't pause heartbeats overnight.
	// It exits automatically when colab-runner exits; the display can still sleep normally.
	if runtime.GOOS == "darwin" && !*noPreventSleep {
		if caffPath, err := exec.LookPath("caffeinate"); err == nil {
			caff := exec.Command(caffPath, "-i", "-w", fmt.Sprintf("%d", os.Getpid()))
			if err := caff.Start(); err == nil {
				_, _ = fmt.Fprintf(out, "[%s] [%s] macOS sleep prevention active (caffeinate -i -w %d, pid %d)\n",
					time.Now().Format("2006-01-02 15:04:05"), cfg.Session, os.Getpid(), caff.Process.Pid)
				defer func() {
					if caff.Process != nil {
						_ = caff.Process.Kill()
						_, _ = caff.Process.Wait()
					}
				}()
			}
		}
	}

	ctx, stopSig := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stopSig()

	rc, runErr := wd.Run(ctx)
	return finishWatchdogRun(cfg.Session, out, rc, runErr)
}

func cmdAttach(args []string) error {
	fs := flag.NewFlagSet("attach", flag.ContinueOnError)
	session := fs.String("session", "", "Colab session name (required)")
	fs.StringVar(session, "s", "", "Colab session name (shorthand)")
	detach := fs.Bool("detach", false, "Run attached watchdog detached in the background")
	fs.BoolVar(detach, "d", false, "Detach watchdog (shorthand)")
	launchdFlag := fs.Bool("launchd", false, "macOS: run attached watchdog under a launchd LaunchAgent (survives shell/agent exits & auto-reattaches)")
	supervisedFlag := fs.Bool("supervised", false, "Alias for --launchd")
	idleTimeoutStr := fs.String("idle-timeout", "", "Override post-job warm-idle hold duration (omitted: inherits saved session config)")
	allowLongIdle := fs.Bool("allow-long-idle", false, "Allow --idle-timeout > 60m")
	preAcquireAfterStr := fs.String("pre-acquire-after", "", "Override proactive standby pre-acquisition trigger age (e.g. 22h, 0 = disable; omitted: inherits saved config)")
	preAcquireCutoverStr := fs.String("pre-acquire-cutover", "", "Override standby cutover policy: 'immediate' or 'on-job-end' (omitted: inherits saved config)")
	rotateGraceStr := fs.String("rotate-grace", "", "Override graceful SIGTERM checkpoint wait during proactive cutover (e.g. 60s, 2m)")
	pollSec := fs.Int("poll-interval", 30, "Override health probe polling interval in seconds")
	heartbeatSec := fs.Int("heartbeat-interval", 300, "Override kernel heartbeat interval in seconds")
	failThresh := fs.Int("failure-threshold", 3, "Override consecutive probe failure threshold")
	maxRestarts := fs.Int("max-restarts", 10, "Override max automatic VM restarts")
	gpu := fs.String("gpu", "", "Optional GPU requirement check against live VM (never tears down)")
	minVRAM := fs.Float64("min-vram-gb", 0, "Optional minimum VRAM check against live VM (never tears down)")
	accountFlag := fs.String("account", "", "Override Colab account profile (omitted: inherits saved session account)")
	workdir := fs.String("workdir", config.DefaultWorkdir, "Remote working directory (used if no saved config.json exists)")
	remote := fs.String("remote", "", "rclone remote (used if no saved config.json exists)")
	noDrive := fs.Bool("no-drive-sync", false, "Override Drive sync disabled flag")
	noPreventSleep := fs.Bool("no-prevent-sleep", false, "Allow macOS idle sleep while watchdog runs")
	noMacOSNotify := fs.Bool("no-macos-notify", false, "Disable macOS desktop notifications")
	slackWebhook := fs.String("slack-webhook", "", "Override Slack incoming webhook URL")
	webhook := fs.String("webhook", "", "Override generic/Discord/ntfy webhook URL")

	if err := fs.Parse(args); err != nil {
		return handleFlagParseError(args, err)
	}
	if *session == "" {
		return fmt.Errorf("--session / -s is required")
	}

	store, err := config.NewSessionStore(*session, "")
	if err != nil {
		return err
	}
	if pid, alive := store.IsWatchdogAlive(); alive {
		return fmt.Errorf("%w for session %q (pid %d) (check 'colab-runner status -s %s')", config.ErrWatchdogAlreadyRunning, *session, pid, *session)
	}

	var idleSec int
	idleExplicit := flagWasSet(fs, "idle-timeout")
	if idleExplicit {
		sec, err := config.ParseIdleTimeout(*idleTimeoutStr, *allowLongIdle)
		if err != nil {
			return err
		}
		idleSec = sec
	}
	var preAcquireAfterSec int
	preAcquireAfterExplicit := flagWasSet(fs, "pre-acquire-after")
	if preAcquireAfterExplicit {
		sec, err := config.ParsePreAcquireAfter(*preAcquireAfterStr)
		if err != nil {
			return err
		}
		preAcquireAfterSec = sec
	}
	var preAcquireCutover string
	preAcquireCutoverExplicit := flagWasSet(fs, "pre-acquire-cutover")
	if preAcquireCutoverExplicit {
		c, err := config.ParsePreAcquireCutover(*preAcquireCutoverStr)
		if err != nil {
			return err
		}
		preAcquireCutover = c
	}
	var rotateGraceSec int
	rotateGraceExplicit := flagWasSet(fs, "rotate-grace")
	if rotateGraceExplicit {
		sec, err := config.ParseRotateGrace(*rotateGraceStr)
		if err != nil {
			return err
		}
		rotateGraceSec = sec
	}

	useLaunchd := (*launchdFlag || *supervisedFlag || (*detach && os.Getenv("COLAB_RUNNER_LAUNCHD") == "1")) && !isRunningSupervised()
	if useLaunchd {
		exe, err := os.Executable()
		if err != nil {
			return fmt.Errorf("resolve executable: %w", err)
		}
		reArgs := append([]string{exe, "attach"}, stripLaunchdAndDetachFlags(args)...)
		label, unitPath, wdPID, err := startLaunchdAgent(*session, reArgs, store.LogPath)
		if err != nil {
			return err
		}
		if wdPID > 0 {
			fmt.Printf("Supervised watchdog attaching (pid %d) to session %q (daemon=%s)\n", wdPID, *session, label)
		} else {
			fmt.Printf("Supervised watchdog queued to attach to session %q (daemon=%s)\n", *session, label)
		}
		fmt.Printf("Unit        : %s\n", unitPath)
		fmt.Printf("Watchdog log: %s\n", store.LogPath)
		fmt.Printf("Check status: colab-runner status -s %s\n", *session)
		return nil
	}

	if *detach && !isRunningSupervised() {
		reArgs := append([]string{"attach"}, stripLaunchdAndDetachFlags(args)...)
		exe, err := os.Executable()
		if err != nil {
			return fmt.Errorf("resolve executable: %w", err)
		}
		logFile, err := os.OpenFile(store.LogPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
		if err != nil {
			return fmt.Errorf("open watchdog log: %w", err)
		}
		child := exec.Command(exe, reArgs...)
		child.Env = scrubDetachedEnv(os.Environ())
		child.Stdout = logFile
		child.Stderr = logFile
		configureDetachedProcess(child)
		if err := child.Start(); err != nil {
			_ = logFile.Close()
			return fmt.Errorf("start detached attach watchdog: %w", err)
		}
		_ = logFile.Close()
		fmt.Printf("Detached watchdog attaching to session %q (pid %d)\n", *session, child.Process.Pid)
		if runtime.GOOS == "darwin" && runningUnderAgentHarness() {
			fmt.Printf("Tip: running inside an agent harness; pass --launchd (or set COLAB_RUNNER_LAUNCHD=1) so macOS launchd supervises this watchdog independently of agent session restarts.\n")
		}
		fmt.Printf("Watchdog log: %s\n", store.LogPath)
		fmt.Printf("Check status: colab-runner status -s %s\n", *session)
		return nil
	}

	cfg, err := store.LoadConfig()
	if err != nil || cfg == nil {
		cfg = &config.RunConfig{
			Session:     *session,
			Workdir:     *workdir,
			Remote:      *remote,
			MacOSNotify: true,
		}
	}
	cfg.Session = *session
	if flagWasSet(fs, "workdir") {
		cfg.Workdir = *workdir
	}
	if flagWasSet(fs, "remote") {
		cfg.Remote = *remote
	}
	if idleExplicit {
		cfg.IdleTimeoutSec = idleSec
		cfg.AllowLongIdle = *allowLongIdle
	}
	if preAcquireAfterExplicit {
		cfg.PreAcquireAfterSec = preAcquireAfterSec
	}
	if preAcquireCutoverExplicit {
		cfg.PreAcquireCutover = preAcquireCutover
	}
	if rotateGraceExplicit {
		cfg.RotateGraceSec = rotateGraceSec
	}
	if flagWasSet(fs, "poll-interval") {
		cfg.PollInterval = *pollSec
	}
	if flagWasSet(fs, "heartbeat-interval") {
		cfg.HeartbeatInterval = *heartbeatSec
	}
	if flagWasSet(fs, "failure-threshold") {
		cfg.FailureThreshold = *failThresh
	}
	if flagWasSet(fs, "max-restarts") {
		cfg.MaxRestarts = *maxRestarts
	}
	if flagWasSet(fs, "gpu") {
		cfg.GPU = *gpu
	}
	if flagWasSet(fs, "min-vram-gb") {
		cfg.MinVRAMGB = *minVRAM
	}
	if flagWasSet(fs, "no-drive-sync") {
		cfg.NoDriveSync = *noDrive
		v := *noDrive
		cfg.BaseNoDriveSync = &v
	}
	if flagWasSet(fs, "no-macos-notify") {
		cfg.MacOSNotify = !*noMacOSNotify
	}
	if flagWasSet(fs, "slack-webhook") {
		cfg.SlackWebhook = *slackWebhook
	}
	if flagWasSet(fs, "account") {
		cfg.Account = strings.TrimSpace(*accountFlag)
	}
	if flagWasSet(fs, "webhook") {
		cfg.Webhook = *webhook
	}
	cfg.Normalize()

	acctStore, acctProf, err := resolveSessionAccountProfile(store, cfg.Account)
	if err != nil {
		return err
	}
	if acctProf != nil && !acctProf.IsDefault() {
		cfg.Account = acctProf.Name
	}

	logFile, err := os.OpenFile(store.LogPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	var out io.Writer = os.Stdout
	if err == nil {
		defer logFile.Close()
		fiOut, err1 := os.Stdout.Stat()
		fiLog, err2 := logFile.Stat()
		if err1 == nil && err2 == nil && os.SameFile(fiOut, fiLog) {
			out = os.Stdout
		} else {
			out = io.MultiWriter(os.Stdout, logFile)
		}
	}

	notifier := notify.New(cfg.Session, cfg.MacOSNotify, cfg.SlackWebhook, cfg.Webhook)
	client := newAccountExecClient(cfg.Session, acctProf)
	wd := watchdog.New(cfg, store, client, notifier, out)
	wd.AccountStore = acctStore
	if flagWasSet(fs, "account") {
		if acctProf != nil {
			wd.CandidateAccounts = []*config.AccountProfile{acctProf}
		}
	} else if len(cfg.Accounts) > 1 && acctStore != nil {
		if cands, cErr := acctStore.ResolveCandidates("", strings.Join(cfg.Accounts, ",")); cErr == nil && len(cands) > 0 {
			wd.CandidateAccounts = cands
		} else if acctProf != nil {
			wd.CandidateAccounts = []*config.AccountProfile{acctProf}
		}
	} else if acctProf != nil {
		wd.CandidateAccounts = []*config.AccountProfile{acctProf}
	}
	wd.AttachOnly = true
	wd.OnBeforeExit = makeBeforeExitSupervisionHook(cfg.Session)

	if runtime.GOOS == "darwin" && !*noPreventSleep {
		if caffPath, err := exec.LookPath("caffeinate"); err == nil {
			caff := exec.Command(caffPath, "-i", "-w", fmt.Sprintf("%d", os.Getpid()))
			if err := caff.Start(); err == nil {
				_, _ = fmt.Fprintf(out, "[%s] [%s] macOS sleep prevention active (caffeinate -i -w %d, pid %d)\n",
					time.Now().Format("2006-01-02 15:04:05"), cfg.Session, os.Getpid(), caff.Process.Pid)
				defer func() {
					if caff.Process != nil {
						_ = caff.Process.Kill()
						_, _ = caff.Process.Wait()
					}
				}()
			}
		}
	}

	ctx, stopSig := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stopSig()

	rc, runErr := wd.Run(ctx)
	return finishWatchdogRun(cfg.Session, out, rc, runErr)
}

// makeBeforeExitSupervisionHook removes the supervision unit BEFORE Watchdog.Run releases
// watchdog.pid and watchdog.lock on intentional terminal exits, eliminating any exit-ordering
// window where a restarting supervisor daemon could spawn a duplicate child.
func makeBeforeExitSupervisionHook(session string) func(rc int, runErr error) {
	return func(rc int, runErr error) {
		if !isRunningSupervised() {
			return
		}
		if errors.Is(runErr, context.Canceled) ||
			errors.Is(runErr, config.ErrWatchdogAlreadyRunning) ||
			isRetryableSupervisedError(runErr) {
			return
		}
		endOwnSessionSupervision(session)
	}
}

// finishWatchdogRun handles watchdog exit cleanly for both foreground/detached runs and
// launchd-supervised runs:
//   - Retryable failures (network offline at login/wake, API unreachable, exec lock busy):
//     preserves the unit and exits 75 (EX_TEMPFAIL) so the supervisor retries cleanly.
//   - Duplicate sibling (ErrWatchdogAlreadyRunning): preserves the live sibling's unit and exits 76.
//   - Intentional terminal exits (completed, failed job, FATAL / max-restarts exceeded,
//     exhausted retries, permanent error): removes the unit and ends supervision cleanly.
func finishWatchdogRun(session string, out io.Writer, rc int, runErr error) error {
	if errors.Is(runErr, context.Canceled) {
		if os.Getenv(supervisorManagedEnv) == "1" && hasSupervisorUnit("", session) {
			return &exitCodeError{code: exitCodeTempFail}
		}
		return nil
	}
	if isRunningSupervised() {
		if errors.Is(runErr, config.ErrWatchdogAlreadyRunning) {
			if os.Getenv(supervisorManagedEnv) == "1" {
				return &exitCodeError{code: exitCodeAlreadyRunning}
			}
			return nil
		}
		if isRetryableSupervisedError(runErr) {
			_, _ = fmt.Fprintf(out, "[%s] [%s] supervisor: deferring due to transient/offline error (%v); keeping unit for retry\n",
				time.Now().Format("2006-01-02 15:04:05"), session, runErr)
			return &exitCodeError{code: exitCodeTempFail}
		}
		endOwnSessionSupervision(session)
		if runErr != nil {
			_, _ = fmt.Fprintf(out, "[%s] [%s] supervisor: ending supervision after terminal error: %v\n",
				time.Now().Format("2006-01-02 15:04:05"), session, runErr)
			if os.Getenv(supervisorManagedEnv) == "1" {
				return &exitCodeError{code: exitCodeTerminal}
			}
			return nil
		}
		if rc != 0 {
			_, _ = fmt.Fprintf(out, "[%s] [%s] supervisor: ending supervision after terminal job exit (code %d)\n",
				time.Now().Format("2006-01-02 15:04:05"), session, rc)
			if os.Getenv(supervisorManagedEnv) == "1" {
				return &exitCodeError{code: exitCodeTerminal}
			}
			return nil
		}
		return nil
	}
	if runErr != nil {
		return runErr
	}
	if rc != 0 {
		return &exitCodeError{code: rc}
	}
	return nil
}

func cmdSupervisorDaemon(args []string) error {
	fs := flag.NewFlagSet("_supervisor", flag.ExitOnError)
	stateDir := fs.String("state-dir", "", "Override state root directory")
	if err := fs.Parse(args); err != nil {
		return handleFlagParseError(args, err)
	}
	ctx, stopSig := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stopSig()
	return runSupervisorDaemon(ctx, SupervisorOptions{
		StateRoot: *stateDir,
		Out:       os.Stdout,
	})
}

// cmdSupervise promotes a session (running or dead watchdog) into the single persistent
// macOS launchd supervisor daemon without interrupting the remote Colab VM or tmux job.
func cmdSupervise(args []string) error {
	fs := flag.NewFlagSet("supervise", flag.ExitOnError)
	session := fs.String("session", "", "Colab session name (required unless --uninstall-daemon)")
	fs.StringVar(session, "s", "", "Colab session name (shorthand)")
	unload := fs.Bool("unload", false, "Stop supervising this session (leaves remote VM and live watchdog intact)")
	uninstallDaemon := fs.Bool("uninstall-daemon", false, "Unload and remove the persistent macOS launchd supervisor daemon plist")
	idleTimeoutStr := fs.String("idle-timeout", "", "Optional post-job warm-idle hold override")
	allowLongIdle := fs.Bool("allow-long-idle", false, "Allow --idle-timeout > 60m")
	preAcquireAfterStr := fs.String("pre-acquire-after", "", "Optional proactive standby pre-acquisition trigger age (e.g. 22h, 0 = disable)")
	preAcquireCutoverStr := fs.String("pre-acquire-cutover", "", "Optional standby cutover policy: 'immediate' or 'on-job-end'")
	rotateGraceStr := fs.String("rotate-grace", "", "Optional graceful SIGTERM wait during proactive cutover (e.g. 60s, 2m)")
	accountFlag := fs.String("account", "", "Optional Colab account profile override")
	if err := fs.Parse(args); err != nil {
		return handleFlagParseError(args, err)
	}
	if *uninstallDaemon {
		if err := uninstallSupervisorDaemon(); err != nil {
			return err
		}
		fmt.Println("Uninstalled macOS launchd supervisor daemon (live watchdogs and remote VMs left intact).")
		return nil
	}
	if *session == "" {
		return fmt.Errorf("--session / -s is required")
	}
	if *unload {
		if stopLaunchdAgent(*session) {
			fmt.Printf("Stopped launchd supervision for session %q (remote VM left intact).\n", *session)
		} else {
			fmt.Printf("Session %q is not currently supervised.\n", *session)
		}
		return nil
	}
	if runtime.GOOS != "darwin" {
		return fmt.Errorf("supervise (launchd) is only supported on macOS")
	}
	store, err := config.NewSessionStore(*session, "")
	if err != nil {
		return err
	}
	// If an unmanaged watchdog is already alive locally, politely stop ONLY the local watchdog
	// (SIGTERM leaves the remote VM and tmux job completely intact) so launchd can own it cleanly.
	if pid, alive := store.IsWatchdogAlive(); alive {
		fmt.Printf("Handing off session %q from local watchdog pid %d to launchd (remote VM stays untouched)...\n", *session, pid)
		_ = stopLaunchdAgent(*session)
		_ = config.TerminateProcess(pid)
		deadline := time.Now().Add(10 * time.Second)
		for time.Now().Before(deadline) {
			if _, still := store.IsWatchdogAlive(); !still {
				break
			}
			time.Sleep(150 * time.Millisecond)
		}
		if pid2, still := store.IsWatchdogAlive(); still {
			return fmt.Errorf("existing watchdog pid %d did not exit within 10s; wait or terminate it before supervising", pid2)
		}
	}

	attachArgs := []string{"-s", *session, "--launchd"}
	if flagWasSet(fs, "idle-timeout") {
		attachArgs = append(attachArgs, "--idle-timeout", *idleTimeoutStr)
	}
	if *allowLongIdle {
		attachArgs = append(attachArgs, "--allow-long-idle")
	}
	if flagWasSet(fs, "account") {
		attachArgs = append(attachArgs, "--account", *accountFlag)
	}
	if flagWasSet(fs, "pre-acquire-after") {
		attachArgs = append(attachArgs, "--pre-acquire-after", *preAcquireAfterStr)
	}
	if flagWasSet(fs, "pre-acquire-cutover") {
		attachArgs = append(attachArgs, "--pre-acquire-cutover", *preAcquireCutoverStr)
	}
	if flagWasSet(fs, "rotate-grace") {
		attachArgs = append(attachArgs, "--rotate-grace", *rotateGraceStr)
	}
	return cmdAttach(attachArgs)
}

func stripLaunchdAndDetachFlags(args []string) []string {
	out := make([]string, 0, len(args))
	for _, a := range args {
		if strings.HasPrefix(a, "-") {
			trimmed := strings.TrimLeft(a, "-")
			name, _, _ := strings.Cut(trimmed, "=")
			if name == "d" || name == "detach" || name == "launchd" || name == "supervised" {
				continue
			}
		}
		out = append(out, a)
	}
	return out
}

func argsContainFlag(args []string, flagName string) bool {
	want := strings.TrimLeft(flagName, "-")
	for _, a := range args {
		if !strings.HasPrefix(a, "-") {
			continue
		}
		name, _, _ := strings.Cut(strings.TrimLeft(a, "-"), "=")
		if name == want {
			return true
		}
	}
	return false
}

// scrubDetachedEnv strips agent/IDE harness tracking env vars from detached children
// so external session/scope reapers are less likely to match long-lived watchdogs.
func scrubDetachedEnv(base []string) []string {
	out := make([]string, 0, len(base))
	for _, kv := range base {
		k, _, ok := strings.Cut(kv, "=")
		if !ok {
			continue
		}
		if strings.HasPrefix(k, "T3_") ||
			strings.HasPrefix(k, "CLAUDE") ||
			strings.HasPrefix(k, "CODEX_") ||
			strings.HasPrefix(k, "ANTIGRAVITY_") ||
			k == "TERM_SESSION_ID" ||
			k == "COLAB_RUNNER_LAUNCHD" ||
			k == supervisorManagedEnv ||
			k == supervisorDaemonEnv ||
			k == launchdManagedEnv {
			continue
		}
		out = append(out, kv)
	}
	return out
}

func runningUnderAgentHarness() bool {
	for _, kv := range os.Environ() {
		k, _, ok := strings.Cut(kv, "=")
		if !ok {
			continue
		}
		if strings.HasPrefix(k, "T3_") ||
			strings.HasPrefix(k, "CLAUDECODE") ||
			strings.HasPrefix(k, "CODEX_") ||
			strings.HasPrefix(k, "ANTIGRAVITY_") {
			return true
		}
	}
	return false
}

func cmdReplace(args []string) error {
	fs := flag.NewFlagSet("replace", flag.ExitOnError)
	session := fs.String("session", "", "Colab session name (required)")
	fs.StringVar(session, "s", "", "Colab session name (shorthand)")
	cmdStr := fs.String("cmd", "", "New shell command to execute on the same VM (required)")
	jobName := fs.String("name", "", "Optional label for the new job")
	localDir := fs.String("local-dir", "", "Pack a local directory and upload fresh code onto the warm VM")
	gitRepo := fs.String("git-repo", "", "Export a local git repo via `git archive` and upload fresh code")
	gitRef := fs.String("git-ref", "", "Git ref for --git-repo (default HEAD)")
	setup := fs.String("setup", "", "Override setup command (omitted: inherits session setup & skips if unchanged on warm VM)")
	noSetup := fs.Bool("no-setup", false, "Do not run any setup command for this job")
	rerunSetup := fs.Bool("rerun-setup", false, "Force re-running setup even if unchanged on the warm VM")
	gpu := fs.String("gpu", "", "Optional GPU requirement check against the live VM (fails fast on mismatch)")
	minVRAM := fs.Float64("min-vram-gb", 0, "Optional minimum VRAM check against the live VM (fails fast on mismatch)")
	idleTimeoutStr := fs.String("idle-timeout", "", "Optional override for post-job idle timeout (e.g. 30m, 0)")
	allowLongIdle := fs.Bool("allow-long-idle", false, "Allow --idle-timeout > 60m")
	preAcquireAfterStr := fs.String("pre-acquire-after", "", "Optional override for proactive standby pre-acquisition trigger age (e.g. 22h, 0 = disable)")
	preAcquireCutoverStr := fs.String("pre-acquire-cutover", "", "Optional override for standby cutover policy: 'immediate' or 'on-job-end'")
	rotateGraceStr := fs.String("rotate-grace", "", "Optional override for graceful SIGTERM wait during proactive cutover (e.g. 60s, 2m)")
	retryNonZero := fs.Bool("retry-nonzero", false, "Override retry-nonzero for this job")
	continueOnError := fs.Bool("continue-on-error", false, "Override continue-on-error for this job")
	noSync := fs.Bool("no-sync", false, "Skip Drive sync after stopping the previous job before switching (fast hot-swap)")
	skipFinalSync := fs.Bool("skip-final-sync", false, "Alias for --no-sync")
	forceFlag := fs.Bool("force", false, "Skip graceful SIGTERM wait and immediately SIGKILL previous job process group")
	killNowFlag := fs.Bool("kill-now", false, "Alias for --force")
	graceTimeoutStr := fs.String("grace-timeout", "60s", "Max graceful SIGTERM wait for previous job checkpoint save before SIGKILL (e.g. 60s, 2m)")
	timeoutStr := fs.String("timeout", "15m", "Max time to wait for watchdog to complete replace (0 = wait until done)")
	noDriveSync := fs.Bool("no-drive-sync", false, "Disable periodic and final Drive sync for the NEW replacement job (useful for scratch runs)")
	clearQueue := fs.Bool("clear-queue", false, "Also clear any pending queued jobs")
	var extraExcludes stringSliceFlag
	fs.Var(&extraExcludes, "exclude", "Additional rclone & archive exclude pattern for this job (repeatable, e.g. '**/optimizer.pt')")

	if err := fs.Parse(args); err != nil {
		return handleFlagParseError(args, err)
	}
	if *session == "" {
		return fmt.Errorf("--session / -s is required")
	}
	if *cmdStr == "" {
		return fmt.Errorf("--cmd is required")
	}

	var idlePtr *int
	if flagWasSet(fs, "idle-timeout") {
		sec, err := config.ParseIdleTimeout(*idleTimeoutStr, *allowLongIdle)
		if err != nil {
			return err
		}
		idlePtr = &sec
	}
	var preAcquirePtr *int
	if flagWasSet(fs, "pre-acquire-after") {
		sec, err := config.ParsePreAcquireAfter(*preAcquireAfterStr)
		if err != nil {
			return err
		}
		preAcquirePtr = &sec
	}
	var preAcquireCutover string
	if flagWasSet(fs, "pre-acquire-cutover") {
		c, err := config.ParsePreAcquireCutover(*preAcquireCutoverStr)
		if err != nil {
			return err
		}
		preAcquireCutover = c
	}
	var rotateGracePtr *int
	if flagWasSet(fs, "rotate-grace") {
		sec, err := config.ParseRotateGrace(*rotateGraceStr)
		if err != nil {
			return err
		}
		rotateGracePtr = &sec
	}
	graceDur, err := config.ParseDurationFlag(*graceTimeoutStr)
	if err != nil {
		return fmt.Errorf("--grace-timeout: %w", err)
	}
	waitDur, err := config.ParseDurationFlag(*timeoutStr)
	if err != nil {
		return fmt.Errorf("--timeout: %w", err)
	}

	store, err := config.NewSessionStore(*session, "")
	if err != nil {
		return err
	}
	pid, st, err := ensureLiveControlWatchdog(store)
	if err != nil {
		return err
	}
	if st.GPUName != "" || st.VRAMGB > 0 {
		if err := watchdog.CheckGPURequirements(st.GPUName, st.VRAMGB, *gpu, *minVRAM); err != nil {
			return err
		}
	}

	baseExcludes := append([]string(nil), config.DefaultExcludes...)
	if cfg, err := store.LoadConfig(); err == nil {
		if len(cfg.BaseExcludes) > 0 {
			baseExcludes = append([]string(nil), cfg.BaseExcludes...)
		} else if len(cfg.Excludes) > 0 {
			baseExcludes = append([]string(nil), cfg.Excludes...)
		}
	}
	excludes := config.MergeUniqueExcludes(baseExcludes, extraExcludes)

	jobID := "j-" + config.NewRunID()[:8]
	archivePath, resolvedLocal, resolvedRepo, resolvedRef, gitCommit, err := stageCodeArchiveForJob(store, jobID, *localDir, *gitRepo, *gitRef, excludes)
	if err != nil {
		return err
	}

	job := &config.JobSpec{
		ID:                 jobID,
		Name:               *jobName,
		Cmd:                *cmdStr,
		Setup:              *setup,
		NoSetup:            *noSetup,
		RerunSetup:         *rerunSetup,
		LocalDir:           resolvedLocal,
		GitRepo:            resolvedRepo,
		GitRef:             resolvedRef,
		GitCommit:          gitCommit,
		ArchivePath:        archivePath,
		Excludes:           append([]string(nil), extraExcludes...),
		MinVRAMGB:          *minVRAM,
		GPU:                *gpu,
		IdleTimeoutSec:     idlePtr,
		AllowLongIdle:      *allowLongIdle,
		PreAcquireAfterSec: preAcquirePtr,
		PreAcquireCutover:  preAcquireCutover,
		RotateGraceSec:     rotateGracePtr,
		CreatedAt:          time.Now().UTC().Format(time.RFC3339),
	}
	if flagWasSet(fs, "no-drive-sync") {
		v := *noDriveSync
		job.NoDriveSync = &v
	}
	if flagWasSet(fs, "retry-nonzero") {
		v := *retryNonZero
		job.RetryNonZero = &v
	}
	if flagWasSet(fs, "continue-on-error") {
		v := *continueOnError
		job.ContinueOnError = &v
	}

	ack, err := sendControlAndWait(store, &config.ControlCommand{
		Action:     config.ActionReplace,
		Job:        job,
		NoSync:     *noSync || *skipFinalSync,
		Force:      *forceFlag || *killNowFlag,
		GraceSec:   int(graceDur.Seconds()),
		ClearQueue: *clearQueue,
	}, waitDur)
	if err != nil {
		if errors.Is(err, errControlWaitDetached) {
			return nil
		}
		// Keep staged archive if the watchdog is still running the replace after our CLI wait timed out.
		if archivePath != "" && !errors.Is(err, errControlWaitTimeout) {
			_ = os.Remove(archivePath)
		}
		return err
	}
	fmt.Printf("Replaced job on session %q (watchdog pid %d): %s\n", *session, pid, ack.Message)
	if q, err := store.LoadQueue(); err == nil && len(q.Jobs) > 0 {
		fmt.Printf("Pending queue: %d job(s) (paused=%v)\n", len(q.Jobs), q.Paused)
	}
	return nil
}

func cmdCancel(args []string) error {
	fs := flag.NewFlagSet("cancel", flag.ExitOnError)
	session := fs.String("session", "", "Colab session name (required)")
	fs.StringVar(session, "s", "", "Colab session name (shorthand)")
	noSync := fs.Bool("no-sync", false, "Skip Drive sync after stopping the active job")
	skipFinalSync := fs.Bool("skip-final-sync", false, "Alias for --no-sync")
	forceFlag := fs.Bool("force", false, "Skip graceful SIGTERM wait and immediately SIGKILL job process group")
	killNowFlag := fs.Bool("kill-now", false, "Alias for --force")
	graceTimeoutStr := fs.String("grace-timeout", "60s", "Max graceful SIGTERM wait before SIGKILL (e.g. 60s, 2m)")
	timeoutStr := fs.String("timeout", "15m", "Max time to wait for watchdog to complete cancel (0 = wait until done)")
	idleTimeoutStr := fs.String("idle-timeout", "", "Idle hold duration after cancelling (default: session idle-timeout or 15m)")
	allowLongIdle := fs.Bool("allow-long-idle", false, "Allow --idle-timeout > 60m")
	clearQueue := fs.Bool("clear-queue", false, "Also clear pending queued jobs")
	advanceNext := fs.Bool("next", false, "Immediately start the next queued job instead of pausing in idle")

	if err := fs.Parse(args); err != nil {
		return handleFlagParseError(args, err)
	}
	if *session == "" {
		return fmt.Errorf("--session / -s is required")
	}

	var idlePtr *int
	if flagWasSet(fs, "idle-timeout") {
		sec, err := config.ParseIdleTimeout(*idleTimeoutStr, *allowLongIdle)
		if err != nil {
			return err
		}
		idlePtr = &sec
	}
	graceDur, err := config.ParseDurationFlag(*graceTimeoutStr)
	if err != nil {
		return fmt.Errorf("--grace-timeout: %w", err)
	}
	waitDur, err := config.ParseDurationFlag(*timeoutStr)
	if err != nil {
		return fmt.Errorf("--timeout: %w", err)
	}

	store, err := config.NewSessionStore(*session, "")
	if err != nil {
		return err
	}

	ack, err := sendControlAndWait(store, &config.ControlCommand{
		Action:         config.ActionCancel,
		NoSync:         *noSync || *skipFinalSync,
		Force:          *forceFlag || *killNowFlag,
		GraceSec:       int(graceDur.Seconds()),
		ClearQueue:     *clearQueue,
		AdvanceNext:    *advanceNext,
		IdleTimeoutSec: idlePtr,
		AllowLongIdle:  *allowLongIdle,
	}, waitDur)
	if err != nil {
		if errors.Is(err, errControlWaitDetached) {
			return nil
		}
		return err
	}
	fmt.Printf("Session %q: %s\n", *session, ack.Message)
	fmt.Printf("VM remains alive. Run 'colab-runner replace -s %s --cmd ...' to start new work, or 'colab-runner stop -s %s' to terminate VM.\n", *session, *session)
	return nil
}

func cmdHold(args []string) error {
	fs := flag.NewFlagSet("hold", flag.ExitOnError)
	session := fs.String("session", "", "Colab session name (required)")
	fs.StringVar(session, "s", "", "Colab session name (shorthand)")
	idleTimeoutStr := fs.String("idle-timeout", "", "Warm-idle hold duration (e.g. 20m, 30m, 0)")
	allowLongIdle := fs.Bool("allow-long-idle", false, "Allow --idle-timeout > 60m")
	release := fs.Bool("release", false, "Release idle hold immediately (sets idle timeout to 0; stops VM now if idle)")
	preAcquireAfterStr := fs.String("pre-acquire-after", "", "Live-update proactive standby pre-acquisition trigger age (e.g. 22h, 0 = disable and stop any standby)")
	preAcquireCutoverStr := fs.String("pre-acquire-cutover", "", "Live-update standby cutover policy: 'immediate' or 'on-job-end'")
	rotateGraceStr := fs.String("rotate-grace", "", "Live-update graceful SIGTERM wait during proactive cutover (e.g. 60s, 2m)")

	if err := fs.Parse(args); err != nil {
		return handleFlagParseError(args, err)
	}
	if *session == "" {
		return fmt.Errorf("--session / -s is required")
	}

	idleSet := flagWasSet(fs, "idle-timeout")
	preAcqSet := flagWasSet(fs, "pre-acquire-after")
	cutoverSet := flagWasSet(fs, "pre-acquire-cutover")
	graceSet := flagWasSet(fs, "rotate-grace")
	if !*release && !idleSet && !preAcqSet && !cutoverSet && !graceSet {
		return fmt.Errorf("pass --idle-timeout <duration>, --release, or --pre-acquire-after / --pre-acquire-cutover / --rotate-grace")
	}

	var idlePtr *int
	if *release {
		z := 0
		idlePtr = &z
	} else if idleSet {
		ttlSec, err := config.ParseIdleTimeout(*idleTimeoutStr, *allowLongIdle)
		if err != nil {
			return err
		}
		idlePtr = &ttlSec
	}

	var preAcquirePtr *int
	if preAcqSet {
		sec, err := config.ParsePreAcquireAfter(*preAcquireAfterStr)
		if err != nil {
			return err
		}
		if sec > 0 && sec < 1800 {
			fmt.Fprintf(os.Stderr, "WARN: --pre-acquire-after %s is very short (<30m); standby acquisition + bootstrap can take several minutes and may trigger frequent rotations.\n", config.FormatDurationSec(sec))
		}
		preAcquirePtr = &sec
	}
	var preAcquireCutover string
	if cutoverSet {
		c, err := config.ParsePreAcquireCutover(*preAcquireCutoverStr)
		if err != nil {
			return err
		}
		preAcquireCutover = c
	}
	var rotateGracePtr *int
	if graceSet {
		sec, err := config.ParseRotateGrace(*rotateGraceStr)
		if err != nil {
			return err
		}
		rotateGracePtr = &sec
	}

	store, err := config.NewSessionStore(*session, "")
	if err != nil {
		return err
	}

	ack, err := sendControlAndWait(store, &config.ControlCommand{
		Action:             config.ActionHold,
		IdleTimeoutSec:     idlePtr,
		AllowLongIdle:      *allowLongIdle,
		PreAcquireAfterSec: preAcquirePtr,
		PreAcquireCutover:  preAcquireCutover,
		RotateGraceSec:     rotateGracePtr,
	}, 30*time.Second)
	if err != nil {
		return err
	}
	fmt.Printf("Session %q: %s\n", *session, ack.Message)
	return nil
}

func cmdQueue(args []string) error {
	if len(args) < 1 {
		printQueueUsage()
		os.Exit(2)
	}
	sub := args[0]
	rest := args[1:]
	switch sub {
	case "add":
		return cmdQueueAdd(rest)
	case "ls", "list":
		return cmdQueueList(rest)
	case "rm", "remove", "del":
		return cmdQueueRemove(rest)
	case "clear":
		return cmdQueueClear(rest)
	case "resume":
		return cmdQueueResume(rest)
	case "help", "-h", "--help":
		printQueueUsage()
		return nil
	default:
		fmt.Fprintf(os.Stderr, "unknown queue subcommand: %s\n\n", sub)
		printQueueUsage()
		os.Exit(2)
		return nil
	}
}

func printQueueUsage() {
	fmt.Print(`Manage sequential follow-up jobs on an acquired Colab VM.

Usage:
  colab-runner queue <add|ls|rm|clear|resume> [flags]

Subcommands:
  add      Append a follow-up job (freezes any --local-dir/--git-repo snapshot immediately)
  ls       List current job, queue pause state, and pending queued jobs
  rm       Remove a pending job by ID
  clear    Remove all pending jobs from the queue
  resume   Unpause a fail-stopped queue and run the next job
`)
}

func cmdQueueAdd(args []string) error {
	fs := flag.NewFlagSet("queue add", flag.ExitOnError)
	session := fs.String("session", "", "Colab session name (required)")
	fs.StringVar(session, "s", "", "Colab session name (shorthand)")
	cmdStr := fs.String("cmd", "", "Shell command to run next on the same VM (required)")
	jobName := fs.String("name", "", "Optional label for the queued job")
	localDir := fs.String("local-dir", "", "Pack a local directory snapshot now to unpack before this job runs")
	gitRepo := fs.String("git-repo", "", "Export a local git repo snapshot now to unpack before this job runs")
	gitRef := fs.String("git-ref", "", "Git ref for --git-repo (default HEAD)")
	setup := fs.String("setup", "", "Override setup command for this job")
	noSetup := fs.Bool("no-setup", false, "Do not run any setup command for this job")
	rerunSetup := fs.Bool("rerun-setup", false, "Force re-running setup even if unchanged on the warm VM")
	gpu := fs.String("gpu", "", "Optional GPU requirement check")
	minVRAM := fs.Float64("min-vram-gb", 0, "Optional minimum VRAM requirement check")
	idleTimeoutStr := fs.String("idle-timeout", "", "Optional override for idle timeout after this job finishes")
	allowLongIdle := fs.Bool("allow-long-idle", false, "Allow --idle-timeout > 60m")
	preAcquireAfterStr := fs.String("pre-acquire-after", "", "Optional override for proactive standby pre-acquisition trigger age (e.g. 22h, 0 = disable)")
	preAcquireCutoverStr := fs.String("pre-acquire-cutover", "", "Optional override for standby cutover policy: 'immediate' or 'on-job-end'")
	rotateGraceStr := fs.String("rotate-grace", "", "Optional override for graceful SIGTERM wait during proactive cutover (e.g. 60s, 2m)")
	retryNonZero := fs.Bool("retry-nonzero", false, "Retry this job if it exits non-zero")
	continueOnError := fs.Bool("continue-on-error", false, "Advance to next queued job even if this job exits non-zero")
	resumeFlag := fs.Bool("resume", false, "Unpause the queue if it was paused after an earlier failure")
	noDriveSync := fs.Bool("no-drive-sync", false, "Disable periodic and final Drive sync for this queued job (useful for scratch runs)")
	var extraExcludes stringSliceFlag
	fs.Var(&extraExcludes, "exclude", "Additional rclone & archive exclude pattern for this job (repeatable, e.g. '**/optimizer.pt')")

	if err := fs.Parse(args); err != nil {
		return handleFlagParseError(args, err)
	}
	if *session == "" {
		return fmt.Errorf("--session / -s is required")
	}
	if *cmdStr == "" {
		return fmt.Errorf("--cmd is required")
	}

	var idlePtr *int
	if flagWasSet(fs, "idle-timeout") {
		sec, err := config.ParseIdleTimeout(*idleTimeoutStr, *allowLongIdle)
		if err != nil {
			return err
		}
		idlePtr = &sec
	}
	var preAcquirePtr *int
	if flagWasSet(fs, "pre-acquire-after") {
		sec, err := config.ParsePreAcquireAfter(*preAcquireAfterStr)
		if err != nil {
			return err
		}
		preAcquirePtr = &sec
	}
	var preAcquireCutover string
	if flagWasSet(fs, "pre-acquire-cutover") {
		c, err := config.ParsePreAcquireCutover(*preAcquireCutoverStr)
		if err != nil {
			return err
		}
		preAcquireCutover = c
	}
	var rotateGracePtr *int
	if flagWasSet(fs, "rotate-grace") {
		sec, err := config.ParseRotateGrace(*rotateGraceStr)
		if err != nil {
			return err
		}
		rotateGracePtr = &sec
	}

	store, err := config.NewSessionStore(*session, "")
	if err != nil {
		return err
	}

	pid, alive := store.IsWatchdogAlive()
	st, _ := store.LoadState()
	if alive && (st == nil || st.ControlVersion < config.ControlProtocolVersion) {
		return fmt.Errorf(
			"live watchdog (pid %d) for session %q was started with an older colab-runner version without queue support; wait for its current job to finish first",
			pid, *session,
		)
	}
	if alive && st != nil && (st.GPUName != "" || st.VRAMGB > 0) {
		if err := watchdog.CheckGPURequirements(st.GPUName, st.VRAMGB, *gpu, *minVRAM); err != nil {
			return err
		}
	}

	baseExcludes := append([]string(nil), config.DefaultExcludes...)
	if cfg, err := store.LoadConfig(); err == nil {
		if len(cfg.BaseExcludes) > 0 {
			baseExcludes = append([]string(nil), cfg.BaseExcludes...)
		} else if len(cfg.Excludes) > 0 {
			baseExcludes = append([]string(nil), cfg.Excludes...)
		}
	}
	excludes := config.MergeUniqueExcludes(baseExcludes, extraExcludes)

	jobID := "q-" + config.NewRunID()[:8]
	archivePath, resolvedLocal, resolvedRepo, resolvedRef, gitCommit, err := stageCodeArchiveForJob(store, jobID, *localDir, *gitRepo, *gitRef, excludes)
	if err != nil {
		return err
	}

	job := config.JobSpec{
		ID:                 jobID,
		Name:               *jobName,
		Cmd:                *cmdStr,
		Setup:              *setup,
		NoSetup:            *noSetup,
		RerunSetup:         *rerunSetup,
		LocalDir:           resolvedLocal,
		GitRepo:            resolvedRepo,
		GitRef:             resolvedRef,
		GitCommit:          gitCommit,
		ArchivePath:        archivePath,
		Excludes:           append([]string(nil), extraExcludes...),
		MinVRAMGB:          *minVRAM,
		GPU:                *gpu,
		IdleTimeoutSec:     idlePtr,
		AllowLongIdle:      *allowLongIdle,
		PreAcquireAfterSec: preAcquirePtr,
		PreAcquireCutover:  preAcquireCutover,
		RotateGraceSec:     rotateGracePtr,
		CreatedAt:          time.Now().UTC().Format(time.RFC3339),
	}
	if flagWasSet(fs, "no-drive-sync") {
		v := *noDriveSync
		job.NoDriveSync = &v
	}
	if flagWasSet(fs, "retry-nonzero") {
		v := *retryNonZero
		job.RetryNonZero = &v
	}
	if flagWasSet(fs, "continue-on-error") {
		v := *continueOnError
		job.ContinueOnError = &v
	}

	q, err := store.EnqueueJob(job)
	if err != nil {
		if archivePath != "" {
			_ = os.Remove(archivePath)
		}
		return err
	}
	if *resumeFlag && q.Paused {
		q, _ = store.SetQueuePaused(false, "")
	}

	fmt.Printf("Queued job %s for session %q (position %d)\n", job.ID, *session, len(q.Jobs))
	if archivePath != "" {
		fmt.Printf("Code snapshot staged: %s\n", archivePath)
	}
	if alive {
		ack, err := sendControlAndWait(store, &config.ControlCommand{Action: config.ActionWake}, 30*time.Second)
		if err != nil {
			fmt.Fprintf(os.Stderr, "warning: job queued, but watchdog wake returned: %v\n", err)
		} else if ack != nil && ack.Message != "" {
			fmt.Printf("Watchdog (pid %d): %s\n", pid, ack.Message)
		}
		if q.Paused {
			fmt.Printf("Note: queue is paused (%s). Run 'colab-runner queue resume -s %s' to unpause.\n", q.PauseReason, *session)
		}
	} else {
		fmt.Printf("Note: no live watchdog is currently running for %q; queued jobs will run when you start this session.\n", *session)
	}
	return nil
}

func cmdQueueList(args []string) error {
	fs := flag.NewFlagSet("queue ls", flag.ExitOnError)
	session := fs.String("session", "", "Colab session name (required)")
	fs.StringVar(session, "s", "", "Colab session name (shorthand)")
	if err := fs.Parse(args); err != nil {
		return handleFlagParseError(args, err)
	}
	if *session == "" {
		return fmt.Errorf("--session / -s is required")
	}

	store, err := config.NewSessionStore(*session, "")
	if err != nil {
		return err
	}
	st, _ := store.LoadState()
	q, err := store.LoadQueue()
	if err != nil {
		return err
	}

	fmt.Printf("=== Queue [%s] ===\n", *session)
	if st != nil && st.CurrentJob != nil {
		fmt.Printf("Running : %s (run_id=%s, log=%s) %s\n", formatJobHeader(st.CurrentJob), st.CurrentJob.RunID, st.CurrentJob.LogFile, st.CurrentJob.Cmd)
	} else if st != nil && st.VMState == "idle" {
		fmt.Printf("VM State: idle (expires=%s)\n", st.IdleExpiresAt)
	}
	if q.Paused {
		fmt.Printf("Status  : PAUSED (%s)\n", q.PauseReason)
	} else {
		fmt.Printf("Status  : active\n")
	}
	if len(q.Jobs) == 0 {
		fmt.Println("Pending : (empty)")
		return nil
	}
	fmt.Printf("Pending : %d job(s)\n", len(q.Jobs))
	for i, j := range q.Jobs {
		label := j.ID
		if j.Name != "" {
			label = fmt.Sprintf("%s (%s)", j.ID, j.Name)
		}
		codeTag := "keep-code"
		if j.ArchivePath != "" {
			if j.GitCommit != "" {
				codeTag = "git:" + j.GitCommit[:minIntLocal(8, len(j.GitCommit))]
			} else {
				codeTag = "snapshot"
			}
		}
		fmt.Printf("  %d. %s [%s] %s\n", i+1, label, codeTag, j.Cmd)
	}
	return nil
}

func cmdQueueRemove(args []string) error {
	fs := flag.NewFlagSet("queue rm", flag.ExitOnError)
	session := fs.String("session", "", "Colab session name (required)")
	fs.StringVar(session, "s", "", "Colab session name (shorthand)")
	jobIDFlag := fs.String("id", "", "Queued job ID to remove")
	if err := fs.Parse(args); err != nil {
		return handleFlagParseError(args, err)
	}
	if *session == "" {
		return fmt.Errorf("--session / -s is required")
	}
	jobID := *jobIDFlag
	if jobID == "" && fs.NArg() > 0 {
		jobID = fs.Arg(0)
	}
	if jobID == "" {
		return fmt.Errorf("job ID is required (pass --id <id> or positional <id>)")
	}

	store, err := config.NewSessionStore(*session, "")
	if err != nil {
		return err
	}
	removed, q, err := store.RemoveQueuedJob(jobID)
	if err != nil {
		return err
	}
	if pid, alive := store.IsWatchdogAlive(); alive {
		_ = config.WakeProcess(pid)
	}
	fmt.Printf("Removed queued job %s (%d remaining).\n", removed.ID, len(q.Jobs))
	return nil
}

func cmdQueueClear(args []string) error {
	fs := flag.NewFlagSet("queue clear", flag.ExitOnError)
	session := fs.String("session", "", "Colab session name (required)")
	fs.StringVar(session, "s", "", "Colab session name (shorthand)")
	if err := fs.Parse(args); err != nil {
		return handleFlagParseError(args, err)
	}
	if *session == "" {
		return fmt.Errorf("--session / -s is required")
	}

	store, err := config.NewSessionStore(*session, "")
	if err != nil {
		return err
	}
	n, err := store.ClearQueue()
	if err != nil {
		return err
	}
	if pid, alive := store.IsWatchdogAlive(); alive {
		_ = config.WakeProcess(pid)
	}
	fmt.Printf("Cleared %d pending queued job(s) for session %q.\n", n, *session)
	return nil
}

func cmdQueueResume(args []string) error {
	fs := flag.NewFlagSet("queue resume", flag.ExitOnError)
	session := fs.String("session", "", "Colab session name (required)")
	fs.StringVar(session, "s", "", "Colab session name (shorthand)")
	if err := fs.Parse(args); err != nil {
		return handleFlagParseError(args, err)
	}
	if *session == "" {
		return fmt.Errorf("--session / -s is required")
	}

	store, err := config.NewSessionStore(*session, "")
	if err != nil {
		return err
	}
	if _, alive := store.IsWatchdogAlive(); alive {
		ack, err := sendControlAndWait(store, &config.ControlCommand{Action: config.ActionResumeQueue}, 60*time.Second)
		if err != nil {
			return err
		}
		fmt.Printf("Session %q: %s\n", *session, ack.Message)
		return nil
	}
	q, err := store.SetQueuePaused(false, "")
	if err != nil {
		return err
	}
	fmt.Printf("Queue unpaused for session %q (%d job(s) pending; no live watchdog currently running).\n", *session, len(q.Jobs))
	return nil
}

func cmdStop(args []string) error {
	fs := flag.NewFlagSet("stop", flag.ExitOnError)
	session := fs.String("session", "", "Colab session name (required)")
	fs.StringVar(session, "s", "", "Colab session name (shorthand)")
	noSync := fs.Bool("no-sync", false, "Skip final Drive sync before stopping VM")
	skipFinalSync := fs.Bool("skip-final-sync", false, "Alias for --no-sync")
	forceFlag := fs.Bool("force", false, "Skip graceful SIGTERM wait and immediately SIGKILL remote job before terminating VM")
	killNowFlag := fs.Bool("kill-now", false, "Alias for --force")
	graceTimeoutStr := fs.String("grace-timeout", "60s", "Max graceful SIGTERM wait for checkpoint save before SIGKILL")
	timeoutStr := fs.String("timeout", "30m", "Max wait for remote stop and final Drive sync before stopping VM")
	noMacOSNotify := fs.Bool("no-macos-notify", false, "Disable macOS desktop notifications")
	slackWebhook := fs.String("slack-webhook", "", "Slack incoming webhook URL")
	webhook := fs.String("webhook", "", "Generic webhook URL")
	if err := fs.Parse(args); err != nil {
		return handleFlagParseError(args, err)
	}
	if *session == "" {
		return fmt.Errorf("--session / -s is required")
	}

	graceDur, err := config.ParseDurationFlag(*graceTimeoutStr)
	if err != nil {
		return fmt.Errorf("--grace-timeout: %w", err)
	}
	waitDur, err := config.ParseDurationFlag(*timeoutStr)
	if err != nil {
		return fmt.Errorf("--timeout: %w", err)
	}

	store, err := config.NewSessionStore(*session, "")
	if err != nil {
		return err
	}
	cfg, _ := store.LoadConfig()
	doSync := !(*noSync || *skipFinalSync)
	slack := *slackWebhook
	wh := *webhook
	macos := !*noMacOSNotify
	if cfg != nil {
		if cfg.NoDriveSync {
			doSync = false
		}
		if slack == "" {
			slack = cfg.SlackWebhook
		}
		if wh == "" {
			wh = cfg.Webhook
		}
		if !cfg.MacOSNotify {
			macos = false
		}
	}
	if slack == "" {
		slack = os.Getenv("COLAB_SLACK_WEBHOOK_URL")
	}
	if wh == "" {
		wh = os.Getenv("COLAB_WEBHOOK_URL")
	}

	if stopLaunchdAgent(*session) {
		fmt.Printf("Unloaded launchd supervisor agent for session %q.\n", *session)
	}

	acctStore, acctProf, acctErr := resolveSessionAccountProfile(store, "")
	if acctErr != nil {
		return acctErr
	}
	notifier := notify.New(*session, macos, slack, wh)
	client := newAccountExecClient(*session, acctProf)

	// If the session wasn't found under the saved account/name, check all enabled accounts
	// for an exact or race-suffixed live VM (e.g. "<session>-a100") so `stop` never leaves orphans.
	st, _ := store.LoadState()
	curColabSess := resolveColabSession(cfg, st, *session)
	if exists, uncertain := client.SessionExists(context.Background(), curColabSess); !exists && !uncertain && acctStore != nil {
		if allAccts, err := acctStore.ResolveCandidates("", "auto"); err == nil && len(allAccts) > 0 {
			if foundAcct, foundSess, _ := watchdog.DiscoverExistingColabSession(context.Background(), client, allAccts, *session, curColabSess); foundSess != "" {
				if foundAcct != nil {
					client = newAccountExecClient(*session, foundAcct)
				}
				if cfg == nil {
					cfg = &config.RunConfig{Session: *session}
				}
				if foundAcct != nil && (!foundAcct.IsDefault() || cfg.Account != "") {
					cfg.Account = foundAcct.Name
				}
				if foundSess != *session {
					cfg.ColabSession = foundSess
				}
				_ = store.SaveConfig(cfg)
				if st != nil {
					if foundAcct != nil && (!foundAcct.IsDefault() || st.Account != "") {
						st.Account = foundAcct.Name
					}
					if foundSess != *session {
						st.ColabSession = foundSess
					}
					_ = store.SaveState(st)
				}
				acctLabel := config.DefaultAccountName
				if foundAcct != nil {
					acctLabel = foundAcct.Name
				}
				fmt.Printf("Discovered live Colab VM %q on account %q for teardown.\n", foundSess, acctLabel)
			}
		}
	}

	return watchdog.GracefulStopWithOptions(context.Background(), *session, store, client, notifier, watchdog.StopOptions{
		DoSync:       doSync,
		Force:        *forceFlag || *killNowFlag,
		GraceSec:     int(graceDur.Seconds()),
		Timeout:      waitDur,
		AccountStore: acctStore,
	}, os.Stdout)
}

func resolveColabSession(cfg *config.RunConfig, st *config.SessionState, fallback string) string {
	if st != nil && strings.TrimSpace(st.ColabSession) != "" {
		return strings.TrimSpace(st.ColabSession)
	}
	if cfg != nil {
		if eff := cfg.EffectiveColabSession(); eff != "" {
			return eff
		}
	}
	return fallback
}

func cmdStatus(args []string) error {
	fs := flag.NewFlagSet("status", flag.ExitOnError)
	session := fs.String("session", "", "Colab session name (required)")
	fs.StringVar(session, "s", "", "Colab session name (shorthand)")
	cachedOnly := fs.Bool("cached", false, "Show local watchdog state and last cached remote probe without calling `colab`")
	fs.BoolVar(cachedOnly, "local", false, "Alias for --cached")
	if err := fs.Parse(args); err != nil {
		return handleFlagParseError(args, err)
	}
	if *session == "" {
		return fmt.Errorf("--session / -s is required")
	}

	store, err := config.NewSessionStore(*session, "")
	if err != nil {
		return err
	}
	cfg, _ := store.LoadConfig()
	st, _ := store.LoadState()
	q, _ := store.LoadQueue()
	pid, alive := store.IsWatchdogAlive()

	acctStore, acctProf, acctErr := resolveSessionAccountProfile(store, "")
	colabSess := resolveColabSession(cfg, st, *session)
	fmt.Printf("=== Local Watchdog [%s] ===\n", *session)
	fmt.Printf("Watchdog PID : %d (alive=%v)\n", pid, alive)
	if label, supervised := isLaunchdAgentInstalled(*session); supervised {
		fmt.Printf("Supervised   : launchd (%s)\n", label)
	}
	if acctProf != nil {
		showAcct := !acctProf.IsDefault()
		if !showAcct && acctStore != nil {
			if list, err := acctStore.List(); err == nil && len(list) > 1 {
				showAcct = true
			}
		}
		if showAcct {
			if acctProf.Email != "" {
				fmt.Printf("Account      : %s (%s)\n", acctProf.Name, acctProf.Email)
			} else {
				fmt.Printf("Account      : %s\n", acctProf.Name)
			}
		}
	}
	if colabSess != *session {
		fmt.Printf("Colab Session: %s\n", colabSess)
	}
	if st != nil {
		vmState := st.VMState
		if vmState == "" {
			vmState = st.Status
		}
		fmt.Printf("VM State     : %s | status=%s (restarts=%d, run_id=%s)\n", vmState, st.Status, st.Restarts, st.RunID)
		if st.Status == "bootstrap_failed" {
			detail := ""
			if st.BootstrapDetail != "" {
				detail = " | " + truncateLocal(st.BootstrapDetail, 120)
			}
			fmt.Printf("Bootstrap    : FAILED (holding live VM warm with heartbeats; fix credentials or run 'colab-runner replace -s %s ...')%s\n", *session, detail)
		} else if (st.Status == "bootstrapping" || st.VMState == "bootstrapping") && st.BootstrapPhase != "" {
			detail := ""
			if st.BootstrapDetail != "" {
				detail = " | " + truncateLocal(st.BootstrapDetail, 100)
			}
			fmt.Printf("Bootstrap    : phase=%s%s\n", st.BootstrapPhase, detail)
		}
		if st.PendingTransition != nil {
			tr := st.PendingTransition
			target := ""
			if tr.TargetJob != nil {
				target = " -> " + tr.TargetJob.ID
				if tr.TargetJob.Name != "" {
					target = fmt.Sprintf(" -> %s (%s)", tr.TargetJob.Name, tr.TargetJob.ID)
				}
			}
			elapsed := ""
			if tr.StartedAt != "" {
				elapsed = ", elapsed=" + formatAge(tr.StartedAt)
			}
			detail := ""
			if tr.Detail != "" {
				detail = " | " + truncateLocal(tr.Detail, 90)
			}
			fmt.Printf("Transition   : %s%s (phase=%s%s)%s\n", tr.Action, target, tr.Phase, elapsed, detail)
		}
		if st.GPUName != "" || st.VRAMGB > 0 {
			fmt.Printf("GPU / VRAM   : %s (%.1f GiB)\n", st.GPUName, st.VRAMGB)
		}
		if st.VMAcquiredAt != "" {
			rotSuffix := ""
			if st.Rotations > 0 {
				rotSuffix = fmt.Sprintf(", rotations=%d", st.Rotations)
			}
			fmt.Printf("VM Age       : %s (acquired=%s%s)\n", formatAge(st.VMAcquiredAt), st.VMAcquiredAt, rotSuffix)
		}
		if cfg != nil && cfg.PreAcquireAfterSec > 0 {
			nextInfo := ""
			if st.VMAcquiredAt != "" && st.Standby == nil {
				if acq, pErr := time.Parse(time.RFC3339, st.VMAcquiredAt); pErr == nil {
					rem := time.Until(acq.Add(time.Duration(cfg.PreAcquireAfterSec) * time.Second)).Round(time.Second)
					if rem > 0 {
						nextInfo = fmt.Sprintf(", triggers in %s", rem)
					} else {
						nextInfo = ", trigger reached"
					}
				}
			}
			fmt.Printf("Pre-Acquire  : after %s (cutover=%s, rotate-grace=%s%s)\n",
				config.FormatDurationSec(cfg.PreAcquireAfterSec), cfg.EffectivePreAcquireCutover(), config.FormatDurationSec(cfg.EffectiveRotateGraceSec()), nextInfo)
		}
		if st.Standby != nil {
			sb := st.Standby
			var parts []string
			parts = append(parts, sb.State)
			if sb.ColabSession != "" {
				if sb.State == "acquiring" {
					parts = append(parts, "target="+sb.ColabSession)
				} else {
					parts = append(parts, "session="+sb.ColabSession)
				}
			}
			if sb.Account != "" {
				parts = append(parts, "account="+sb.Account)
			}
			if sb.GPUName != "" || sb.VRAMGB > 0 {
				parts = append(parts, fmt.Sprintf("gpu=%s (%.1f GiB)", sb.GPUName, sb.VRAMGB))
			}
			if sb.AcquiredAt != "" {
				parts = append(parts, "age="+formatAge(sb.AcquiredAt))
			}
			if sb.State == "bootstrapping" && sb.BootstrapPhase != "" {
				parts = append(parts, "phase="+sb.BootstrapPhase)
			}
			if sb.State == "acquiring" && sb.Attempt > 0 {
				parts = append(parts, fmt.Sprintf("attempt=%d", sb.Attempt))
			}
			if sb.LastHeartbeatAt != "" && sb.State != "acquiring" {
				parts = append(parts, "hb="+formatAge(sb.LastHeartbeatAt)+" ago")
			}
			overlapNote := ""
			if sb.State == "ready" && cfg != nil && cfg.EffectivePreAcquireCutover() == config.CutoverOnJobEnd {
				overlapNote = " [double-CU overlap active until job ends]"
			}
			errNote := ""
			if sb.LastError != "" {
				errNote = " | " + truncateLocal(sb.LastError, 100)
			}
			fmt.Printf("Standby VM   : %s%s%s\n", strings.Join(parts, " | "), overlapNote, errNote)
		}
		if st.DiskTotalGB > 0 {
			fmt.Printf("Disk (/content): %s\n", formatDiskLine(st.DiskUsedGB, st.DiskTotalGB, st.DiskFreeGB))
		}
		if st.CURate != "" {
			fmt.Printf("CU Rate      : %s\n", st.CURate)
		}
		if st.CurrentJob != nil {
			fmt.Printf("Current Job  : %s (log=%s) %s\n", formatJobHeader(st.CurrentJob), st.CurrentJob.LogFile, truncateLocal(st.CurrentJob.Cmd, 90))
		} else if st.LastJob != nil {
			rcStr := "-"
			if st.LastJob.ExitCode != nil {
				rcStr = fmt.Sprintf("%d", *st.LastJob.ExitCode)
			}
			fmt.Printf("Last Job     : %s (status=%s, exit=%s, log=%s)\n", formatJobHeader(st.LastJob), st.LastJob.Status, rcStr, st.LastJob.LogFile)
		}
		if st.IdleTimeoutSec > 0 || st.IdleExpiresAt != "" {
			if st.VMState == "idle" && st.IdleExpiresAt != "" {
				remStr := ""
				if exp, err := time.Parse(time.RFC3339, st.IdleExpiresAt); err == nil {
					rem := time.Until(exp).Round(time.Second)
					if rem < 0 {
						rem = 0
					}
					remStr = fmt.Sprintf(", remaining=%s", rem)
				}
				fmt.Printf("Idle Hold    : %s (expires=%s%s)\n", config.FormatDurationSec(st.IdleTimeoutSec), st.IdleExpiresAt, remStr)
			} else {
				fmt.Printf("Idle Hold    : %s after job exits\n", config.FormatDurationSec(st.IdleTimeoutSec))
			}
		} else if st.VMState == "idle" && cfg != nil && cfg.KeepOnExit {
			if cfg.AllowLongIdle {
				fmt.Printf("Idle Hold    : indefinite (--keep --allow-long-idle)\n")
			} else {
				fmt.Printf("Idle Hold    : --keep\n")
			}
		}
		qLen := st.QueueLen
		qPaused := st.QueuePaused
		qReason := st.QueuePauseReason
		if q != nil {
			qLen = len(q.Jobs)
			qPaused = q.Paused
			qReason = q.PauseReason
		}
		if qLen > 0 || qPaused {
			extra := ""
			if qPaused {
				extra = fmt.Sprintf(" [PAUSED: %s]", qReason)
			} else if q != nil && len(q.Jobs) > 0 {
				extra = fmt.Sprintf(" (next: %s)", truncateLocal(q.Jobs[0].Cmd, 60))
			}
			fmt.Printf("Queue        : %d pending%s\n", qLen, extra)
		}
		fmt.Printf("Heartbeat    : %s\n", st.LastHeartbeatAt)
		fmt.Printf("Last Sync    : %s\n", st.LastSyncAt)
		if st.LastError != "" {
			fmt.Printf("Last Error   : %s\n", st.LastError)
		}
	}
	if fi, statErr := os.Stat(store.LastErrorLogPath); statErr == nil && fi.Size() > 0 {
		if st == nil || st.LastError != "" || st.Status == "failed" || st.Status == "starting" || st.Status == "bootstrapping" || st.Status == "network_offline" {
			age := time.Since(fi.ModTime()).Round(time.Second)
			if age < 0 {
				age = 0
			}
			fmt.Printf("Error Log    : %s (%s ago; view: colab-runner logs -s %s --last-error)\n", store.LastErrorLogPath, age, *session)
		}
	}
	if cfg != nil {
		fmt.Printf("Remote Sync  : %s (disabled=%v)\n", cfg.Remote, cfg.NoDriveSync)
	}

	printCachedRemote := func(reason string) {
		cp, tail, err := store.LoadCachedProbe()
		if err != nil || cp == nil {
			if reason != "" {
				fmt.Printf("\n=== Remote Runtime ===\n(live probe unavailable: %s)\n", reason)
			}
			return
		}
		header := fmt.Sprintf("cached %s ago", formatAge(cp.CapturedAt))
		if reason != "" {
			header += "; live probe unavailable: " + reason
		}
		fmt.Printf("\n=== Remote Runtime (%s) ===\n", header)
		logSuffix := ""
		if cp.LogFile != "" {
			logSuffix = " | log=" + cp.LogFile
		}
		diskSuffix := ""
		if cp.DiskTotalGB > 0 {
			diskSuffix = fmt.Sprintf(" | disk=%.1f/%.1f GiB free", cp.DiskFreeGB, cp.DiskTotalGB)
		}
		fmt.Printf("tmux job=%v | tmux sync=%v | restored=%v | last_sync=%s%s%s\n", cp.JobAlive, cp.SyncAlive, cp.Restored, cp.LastSync, diskSuffix, logSuffix)
		if t := tailLinesStr(tail, 10); t != "" {
			fmt.Println("\n--- Recent Job Output (cached) ---")
			fmt.Println(t)
		}
	}

	if *cachedOnly {
		printCachedRemote("")
		return nil
	}

	if acctErr != nil {
		return acctErr
	}
	client := newAccountExecClient(*session, acctProf)
	client.LockWait = 10 * time.Second
	ctx := context.Background()

	fmt.Println("\n=== Colab Backend & Usage ===")
	sRes := client.StatusRaw(ctx, colabSess)
	fmt.Println(strings.TrimSpace(sRes.Stdout + "\n" + sRes.Stderr))
	uRes := client.UsageRaw(ctx)
	fmt.Println(strings.TrimSpace(uRes.Stdout))

	exists, _ := client.SessionExists(ctx, colabSess)
	if !exists && colabSess != *session {
		if alt, _ := client.SessionExists(ctx, *session); alt {
			colabSess = *session
			exists = true
		}
	}
	if exists {
		workdir := config.DefaultWorkdir
		if cfg != nil && cfg.Workdir != "" {
			workdir = cfg.Workdir
		}
		probe, _, probeErr := execProbeWithRetry(ctx, client, colabSess, colab.BuildProbePython(workdir, 10), 30, 3)
		if probeErr == nil && probe != nil {
			fmt.Println("\n=== Remote Runtime ===")
			logSuffix := ""
			if probe.LogFile != "" {
				logSuffix = " | log=" + probe.LogFile
			}
			diskSuffix := ""
			if probe.DiskTotalGB > 0 {
				diskSuffix = fmt.Sprintf(" | disk=%.1f/%.1f GiB free", probe.DiskFreeGB, probe.DiskTotalGB)
			}
			fmt.Printf("tmux job=%v | tmux sync=%v | restored=%v | last_sync=%s%s%s\n", probe.JobAlive, probe.SyncAlive, probe.Restored, probe.LastSync, diskSuffix, logSuffix)
			if probe.LogTail != "" {
				fmt.Println("\n--- Recent Job Output ---")
				fmt.Println(probe.LogTail)
			}
		} else {
			printCachedRemote(probeErr.Error())
		}
	}
	return nil
}

func cmdLogs(args []string) error {
	fs := flag.NewFlagSet("logs", flag.ExitOnError)
	session := fs.String("session", "", "Colab session name (required)")
	fs.StringVar(session, "s", "", "Colab session name (shorthand)")
	lines := fs.Int("lines", 50, "Number of lines to display")
	fs.IntVar(lines, "n", 50, "Number of lines (shorthand)")
	wdLog := fs.Bool("watchdog", false, "Show local watchdog log instead of remote job log")
	lastErrLog := fs.Bool("last-error", false, "Show full untruncated output of the last failed colab/rclone command (last_error.log)")
	fs.BoolVar(lastErrLog, "error", false, "Alias for --last-error")
	cachedFlag := fs.Bool("cached", false, "Show watchdog's last cached remote job log tail without touching the Jupyter kernel")
	jobLog := fs.String("job", "", "Read a specific per-job log (e.g. job-001.log or 001)")
	listJobs := fs.Bool("list-jobs", false, "List job history and available per-job log files")
	follow := fs.Bool("follow", false, "Poll and stream new lines")
	fs.BoolVar(follow, "f", false, "Follow logs (shorthand)")
	if err := fs.Parse(args); err != nil {
		return handleFlagParseError(args, err)
	}
	if *session == "" {
		return fmt.Errorf("--session / -s is required")
	}

	store, err := config.NewSessionStore(*session, "")
	if err != nil {
		return err
	}

	if *listJobs {
		st, _ := store.LoadState()
		if st != nil {
			fmt.Printf("=== Local Job History [%s] ===\n", *session)
			if st.CurrentJob != nil {
				fmt.Printf("  [ACTIVE] %s  log=%-14s  run=%s  %s\n", formatJobHeader(st.CurrentJob), st.CurrentJob.LogFile, st.CurrentJob.RunID, truncateLocal(st.CurrentJob.Cmd, 70))
			}
			for _, rec := range st.JobHistory {
				rcStr := "-"
				if rec.ExitCode != nil {
					rcStr = fmt.Sprintf("%d", *rec.ExitCode)
				}
				fmt.Printf("  [%-9s exit=%-3s] %s  log=%-14s  %s\n", rec.Status, rcStr, formatJobHeader(&rec), rec.LogFile, truncateLocal(rec.Cmd, 65))
			}
		}
		if *cachedFlag {
			return nil
		}
		cfg, _ := store.LoadConfig()
		workdir := config.DefaultWorkdir
		if cfg != nil && cfg.Workdir != "" {
			workdir = cfg.Workdir
		}
		colabSess := resolveColabSession(cfg, st, *session)
		_, acctProf, acctErr := resolveSessionAccountProfile(store, "")
		if acctErr != nil {
			return acctErr
		}
		client := newAccountExecClient(*session, acctProf)
		client.LockWait = 15 * time.Second
		ctx := context.Background()
		if exists, _ := client.SessionExists(ctx, colabSess); exists {
			var list *colab.RemoteLogList
			for try := 1; try <= 3; try++ {
				res := client.ExecPython(ctx, colabSess, colab.BuildListLogsPython(workdir), 30)
				parsed, parseErr := colab.ParseRemoteLogList(res.Stdout)
				if res.OK() && parseErr == nil {
					list = parsed
					break
				}
				if try < 3 && colab.IsTransientExecError(res, parseErr) {
					time.Sleep(time.Duration(try) * time.Second)
					continue
				}
				break
			}
			if list != nil {
				fmt.Printf("\n=== Remote Log Files (current=%s) ===\n", list.Current)
				for _, entry := range list.Logs {
					mark := " "
					if entry.Name == list.Current {
						mark = "*"
					}
					fmt.Printf(" %s %-24s (%d bytes)\n", mark, entry.Name, entry.Size)
				}
			}
		}
		return nil
	}

	if *lastErrLog {
		data, err := os.ReadFile(store.LastErrorLogPath)
		if err != nil {
			if os.IsNotExist(err) {
				return fmt.Errorf("no last_error.log recorded for session %q yet (expected path: %s)", *session, store.LastErrorLogPath)
			}
			return err
		}
		text := string(data)
		if flagWasSet(fs, "lines", "n") {
			fmt.Println(tailLinesStr(text, *lines))
			return nil
		}
		fmt.Print(text)
		if !strings.HasSuffix(text, "\n") {
			fmt.Println()
		}
		return nil
	}

	if *wdLog {
		if *follow {
			cmd := exec.Command("tail", "-n", fmt.Sprintf("%d", *lines), "-f", store.LogPath)
			cmd.Stdout = os.Stdout
			cmd.Stderr = os.Stderr
			return cmd.Run()
		}
		data, err := os.ReadFile(store.LogPath)
		if err != nil {
			return err
		}
		fmt.Println(tailLinesStr(string(data), *lines))
		return nil
	}

	if *cachedFlag {
		cp, tail, err := store.LoadCachedProbe()
		if err != nil {
			return fmt.Errorf("no cached remote log available for session %q yet: %w", *session, err)
		}
		if *jobLog != "" && cp.LogFile != "" && *jobLog != cp.LogFile && ("job-"+*jobLog+".log") != cp.LogFile && (*jobLog+".log") != cp.LogFile {
			return fmt.Errorf("--cached only stores the active job log (%s); omit --cached to fetch %q remotely", cp.LogFile, *jobLog)
		}
		fmt.Fprintf(os.Stderr, "[cached %s as of %s ago]\n", cp.LogFile, formatAge(cp.CapturedAt))
		fmt.Println(tailLinesStr(tail, *lines))
		return nil
	}

	cfg, _ := store.LoadConfig()
	st, _ := store.LoadState()
	workdir := config.DefaultWorkdir
	if cfg != nil && cfg.Workdir != "" {
		workdir = cfg.Workdir
	}
	colabSess := resolveColabSession(cfg, st, *session)
	_, acctProf, acctErr := resolveSessionAccountProfile(store, "")
	if acctErr != nil {
		return acctErr
	}
	client := newAccountExecClient(*session, acctProf)
	client.LockWait = 15 * time.Second
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	lastPrinted := ""
	consecutiveErrors := 0
	for {
		probe, pRes, err := execProbeWithRetry(ctx, client, colabSess, colab.BuildProbePythonForLog(workdir, *lines, *jobLog), 30, 3)
		if err != nil {
			if !*follow {
				// Seamless fallback to watchdog's last cached log tail when kernel is busy or dropped.
				if *jobLog == "" {
					if cp, tail, cErr := store.LoadCachedProbe(); cErr == nil && cp != nil && tail != "" {
						fmt.Fprintf(os.Stderr, "warning: live remote log fetch failed (%v); showing cached tail (%s, %s ago; pass --cached to skip live probe)\n",
							err, cp.LogFile, formatAge(cp.CapturedAt))
						fmt.Println(tailLinesStr(tail, *lines))
						return nil
					}
				}
				return fmt.Errorf("fetch remote logs: %w (%s)", err, watchdog.SummarizeCLIError(pRes.Stdout+"\n"+pRes.Stderr, 300))
			}
			consecutiveErrors++
			if consecutiveErrors >= 6 {
				return fmt.Errorf("fetch remote logs failed %d times consecutively: %w (%s)", consecutiveErrors, err, watchdog.SummarizeCLIError(pRes.Stdout+"\n"+pRes.Stderr, 300))
			}
			fmt.Fprintf(os.Stderr, "warning: transient log fetch error (%d/6): %v — retrying in 5s...\n", consecutiveErrors, err)
			select {
			case <-ctx.Done():
				return nil
			case <-time.After(5 * time.Second):
				continue
			}
		}
		consecutiveErrors = 0
		if probe.LogTail != lastPrinted {
			if lastPrinted == "" {
				fmt.Println(probe.LogTail)
			} else if strings.HasPrefix(probe.LogTail, lastPrinted) {
				fmt.Print(strings.TrimPrefix(probe.LogTail, lastPrinted))
				if !strings.HasSuffix(probe.LogTail, "\n") {
					fmt.Println()
				}
			} else {
				fmt.Println(probe.LogTail)
			}
			lastPrinted = probe.LogTail
		}
		if !*follow {
			return nil
		}
		select {
		case <-ctx.Done():
			return nil
		case <-time.After(5 * time.Second):
		}
	}
}

func cmdSSH(args []string) error {
	fs := flag.NewFlagSet("ssh", flag.ExitOnError)
	session := fs.String("session", "", "Colab session name (required)")
	fs.StringVar(session, "s", "", "Colab session name (shorthand)")
	attach := fs.Bool("attach", false, "Attach directly to tmux session 'job'")
	sshKey := fs.String("ssh-key", "", "Dedicated SSH key path (default: ~/.ssh/colab_ed25519)")
	if err := fs.Parse(args); err != nil {
		return handleFlagParseError(args, err)
	}
	if *session == "" {
		return fmt.Errorf("--session / -s is required")
	}

	keyPath := *sshKey
	colabSess := *session
	var acctProf *config.AccountProfile
	if store, err := config.NewSessionStore(*session, ""); err == nil {
		cfg, _ := store.LoadConfig()
		st, _ := store.LoadState()
		colabSess = resolveColabSession(cfg, st, *session)
		if keyPath == "" && cfg != nil && cfg.SSHKey != "" {
			keyPath = cfg.SSHKey
		}
		_, prof, acctErr := resolveSessionAccountProfile(store, "")
		if acctErr != nil {
			return acctErr
		}
		acctProf = prof
	}
	if keyPath == "" {
		keyPath = config.DefaultSSHKey()
	}
	keyPath, err := config.EnsureDedicatedSSHKey(keyPath)
	if err != nil {
		return err
	}

	remoteCmd := ""
	if *attach {
		remoteCmd = "tmux attach -t job"
	}
	client := newAccountExecClient(*session, acctProf)
	return client.SSHInteractive(colabSess, keyPath, remoteCmd)
}

func cmdSync(args []string) error {
	fs := flag.NewFlagSet("sync", flag.ExitOnError)
	session := fs.String("session", "", "Colab session name (required)")
	fs.StringVar(session, "s", "", "Colab session name (shorthand)")
	timeoutStr := fs.String("timeout", "30m", "Max wait for remote Drive sync (0 = wait until done)")
	if err := fs.Parse(args); err != nil {
		return handleFlagParseError(args, err)
	}
	if *session == "" {
		return fmt.Errorf("--session / -s is required")
	}
	waitDur, err := config.ParseDurationFlag(*timeoutStr)
	if err != nil {
		return fmt.Errorf("--timeout: %w", err)
	}
	workdir := config.DefaultWorkdir
	colabSess := *session
	var acctProf *config.AccountProfile
	if store, err := config.NewSessionStore(*session, ""); err == nil {
		cfg, _ := store.LoadConfig()
		st, _ := store.LoadState()
		colabSess = resolveColabSession(cfg, st, *session)
		if cfg != nil && cfg.Workdir != "" {
			workdir = cfg.Workdir
		}
		_, prof, acctErr := resolveSessionAccountProfile(store, "")
		if acctErr != nil {
			return acctErr
		}
		acctProf = prof
	}
	client := newAccountExecClient(*session, acctProf)
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	lastLine := ""
	var lastPrint time.Time
	status, err := watchdog.RunDetachedStopOp(ctx, client, colabSess, colab.StopOpOptions{
		Kind:    "sync",
		Workdir: workdir,
		DoSync:  true,
	}, waitDur, nil, func(s *colab.StopOpStatus) {
		now := time.Now()
		detail := s.Detail
		if s.Phase == "syncing" && s.LogTail != "" {
			detail = s.LogTail
		}
		if detail != "" && (detail != lastLine || now.Sub(lastPrint) >= 15*time.Second) && s.Phase != "done" {
			lastLine = detail
			lastPrint = now
			fmt.Printf("  [sync] phase=%s: %s\n", s.Phase, truncateLocal(detail, 140))
		}
	})
	if err != nil {
		if errors.Is(err, context.Canceled) {
			fmt.Println("Detached locally (remote Drive sync continues in the background on the VM).")
			return nil
		}
		return fmt.Errorf("sync failed: %w", err)
	}
	if status != nil && status.LastSync != "" {
		fmt.Printf("SYNC_OK (last_sync=%s)\n", status.LastSync)
	} else {
		fmt.Println("SYNC_OK")
	}
	return nil
}

func resolveRemoteForSession(session, remoteFlag, rcloneConfFlag string) (string, string) {
	remote := remoteFlag
	rcloneConf := rcloneConfFlag
	if store, err := config.NewSessionStore(session, ""); err == nil {
		if cfg, err := store.LoadConfig(); err == nil && cfg != nil {
			if remote == "" {
				remote = cfg.Remote
			}
			if rcloneConf == "" {
				rcloneConf = cfg.RcloneConfig
			}
		}
		if _, prof, err := resolveSessionAccountProfile(store, ""); err == nil && prof != nil {
			if remote == "" && strings.TrimSpace(prof.RemotePrefix) != "" {
				remote = strings.TrimRight(strings.TrimSpace(prof.RemotePrefix), "/") + "/" + session
			}
			if rcloneConf == "" && strings.TrimSpace(prof.RcloneConfig) != "" {
				rcloneConf = prof.RcloneConfig
			}
		}
	}
	if remote == "" {
		remote = fmt.Sprintf("%s/%s", config.DefaultRemotePrefix, session)
	}
	if rcloneConf == "" {
		rcloneConf = config.DefaultRcloneConfig()
	}
	return strings.TrimRight(remote, "/"), config.ExpandPath(rcloneConf)
}

func cmdPull(args []string) error {
	fs := flag.NewFlagSet("pull", flag.ExitOnError)
	session := fs.String("session", "", "Colab session name (required)")
	fs.StringVar(session, "s", "", "Colab session name (shorthand)")
	remoteFlag := fs.String("remote", "", "Override rclone remote (default: saved session remote or gdrive:colab-work/<session>)")
	subpath := fs.String("path", "", "Optional subpath inside the remote workdir to pull (e.g. checkpoints/best.pt)")
	includeMeta := fs.Bool("include-meta", false, "Also download .colab-runner/ metadata and logs")
	rcloneConf := fs.String("rclone-config", "", "Path to rclone.conf (default: saved session config or ~/.config/rclone/rclone.conf)")
	if err := fs.Parse(args); err != nil {
		return handleFlagParseError(args, err)
	}
	if *session == "" {
		return fmt.Errorf("--session / -s is required")
	}
	dest := "./" + *session + "-out"
	if fs.NArg() > 0 {
		dest = fs.Arg(0)
	}
	dest = config.ExpandPath(dest)
	if err := os.MkdirAll(dest, 0o755); err != nil {
		return fmt.Errorf("create dest dir: %w", err)
	}

	remote, rcPath := resolveRemoteForSession(*session, *remoteFlag, *rcloneConf)
	src := remote
	if *subpath != "" {
		src = remote + "/" + strings.TrimLeft(*subpath, "/")
	}
	fmt.Printf("Pulling %s -> %s ...\n", src, dest)
	client := colab.NewExecClient()
	if err := client.RclonePull(context.Background(), src, dest, rcPath, *includeMeta); err != nil {
		return fmt.Errorf("rclone pull failed: %w", err)
	}
	fmt.Printf("Done. Files saved to %s\n", dest)
	return nil
}

func cmdList(args []string) error {
	fs := flag.NewFlagSet("ls", flag.ExitOnError)
	session := fs.String("session", "", "Colab session name (required)")
	fs.StringVar(session, "s", "", "Colab session name (shorthand)")
	remoteFlag := fs.String("remote", "", "Override rclone remote")
	subpath := fs.String("path", "", "Optional subpath inside the remote workdir")
	rcloneConf := fs.String("rclone-config", "", "Path to rclone.conf")
	if err := fs.Parse(args); err != nil {
		return handleFlagParseError(args, err)
	}
	if *session == "" {
		return fmt.Errorf("--session / -s is required")
	}
	remote, rcPath := resolveRemoteForSession(*session, *remoteFlag, *rcloneConf)
	src := remote
	if *subpath != "" {
		src = remote + "/" + strings.TrimLeft(*subpath, "/")
	}
	client := colab.NewExecClient()
	res := client.RcloneList(context.Background(), src, rcPath)
	if res.Stdout != "" {
		fmt.Print(res.Stdout)
	}
	if !res.OK() {
		return fmt.Errorf("rclone ls failed (exit %d): %s", res.ExitCode, strings.TrimSpace(res.Stderr))
	}
	return nil
}

func cmdNotifyTest(args []string) error {
	fs := flag.NewFlagSet("notify-test", flag.ExitOnError)
	session := fs.String("session", "test", "Session label")
	fs.StringVar(session, "s", "test", "Session label (shorthand)")
	noMacOS := fs.Bool("no-macos-notify", false, "Disable macOS desktop notification")
	slack := fs.String("slack-webhook", os.Getenv("COLAB_SLACK_WEBHOOK_URL"), "Slack webhook URL")
	webhook := fs.String("webhook", os.Getenv("COLAB_WEBHOOK_URL"), "Generic/Discord/ntfy webhook URL")
	if err := fs.Parse(args); err != nil {
		return handleFlagParseError(args, err)
	}
	n := notify.New(*session, !*noMacOS, *slack, *webhook)
	errs := n.Send("Test Notification", "colab-runner notifications are configured and working.", notify.LevelInfo)
	if len(errs) > 0 {
		for _, e := range errs {
			fmt.Fprintf(os.Stderr, "notify error: %v\n", e)
		}
		return fmt.Errorf("%d notification channel(s) failed", len(errs))
	}
	fmt.Println("Test notification sent successfully.")
	return nil
}

func formatJobHeader(rec *config.JobRecord) string {
	if rec == nil {
		return "-"
	}
	if rec.Name != "" {
		return fmt.Sprintf("#%d %s (%s)", rec.Seq, rec.Name, rec.ID)
	}
	return fmt.Sprintf("#%d %s", rec.Seq, rec.ID)
}

func truncateLocal(s string, max int) string {
	if len(s) <= max {
		return s
	}
	return s[:max-3] + "..."
}

func minIntLocal(a, b int) int {
	if a < b {
		return a
	}
	return b
}
