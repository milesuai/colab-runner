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
	"runtime"
	"strings"
	"syscall"
	"time"

	"github.com/milesuai/colab-runner/internal/colab"
	"github.com/milesuai/colab-runner/internal/config"
	"github.com/milesuai/colab-runner/internal/notify"
	"github.com/milesuai/colab-runner/internal/watchdog"
)

var (
	version = "0.1.0"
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
	case "stop":
		err = cmdStop(args)
	case "status":
		err = cmdStatus(args)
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
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
}

type exitCodeError struct {
	code int
}

func (e *exitCodeError) Error() string {
	return fmt.Sprintf("exit status %d", e.code)
}

func printUsage() {
	fmt.Print(`colab-runner — General-purpose Google Colab CLI watchdog & Drive workdir sync

Usage:
  colab-runner <command> [flags]

Commands:
  start        Provision/attach Colab VM, restore workdir, run command in tmux with heartbeat & auto-resume
  stop         Gracefully stop job, flush final Drive sync, terminate VM, and verify 0.00/hr billing
  status       Show local watchdog state, Colab VM status, CU balance/rate, and remote job health
  logs         Show remote job logs (or local watchdog logs with --watchdog)
  ssh          Open interactive SSH to the VM using dedicated ~/.ssh/colab_ed25519 (optional --attach)
  sync         Trigger an immediate locked Drive sync on the running VM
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

func cmdStart(args []string) error {
	fs := flag.NewFlagSet("start", flag.ExitOnError)
	session := fs.String("session", "", "Colab session name (required)")
	fs.StringVar(session, "s", "", "Colab session name (shorthand)")
	cmdStr := fs.String("cmd", "", "Shell command to execute inside the remote workdir (required)")
	remote := fs.String("remote", "", "rclone remote destination (default: gdrive:colab-work/<session>)")
	workdir := fs.String("workdir", config.DefaultWorkdir, "Remote working directory on VM NVMe")
	setup := fs.String("setup", "", "Optional idempotent setup command run on every fresh/recovered VM before --cmd")
	localDir := fs.String("local-dir", "", "Pack a local directory into 1 tar.gz (respecting .gitignore) and unpack into remote workdir")
	gitRepo := fs.String("git-repo", "", "Export a local git repo via `git archive` at --git-ref (default HEAD) and upload as 1 tar.gz")
	gitRef := fs.String("git-ref", "", "Git commit/branch/tag for `git archive` (defaults to HEAD when --git-repo is set; defaults --git-repo to '.')")
	gpu := fs.String("gpu", "", "GPU accelerator or comma-separated fallback list (e.g. T4 or A100,L4,T4)")
	tpu := fs.String("tpu", "", "TPU accelerator (v5e1, v6e1)")
	highMem := fs.Bool("high-mem", false, "Request high-RAM machine shape")
	minVRAM := fs.Float64("min-vram-gb", 0, "Reject & retry VM if assigned GPU has less than this many GiB VRAM (e.g. 70 to require 80GB A100)")
	acquireRetries := fs.Int("acquire-retries", 20, "Max VM/GPU acquisition retry rounds when capacity is unavailable (0 = retry indefinitely)")
	acquireInterval := fs.Int("acquire-interval", 30, "Base wait seconds between GPU acquisition retries (backs off up to 120s)")
	heartbeatSec := fs.Int("heartbeat-interval", 300, "Kernel heartbeat interval in seconds (keeps Colab alive 12-24h)")
	syncSec := fs.Int("sync-interval", 300, "Periodic Drive sync interval in seconds")
	pollSec := fs.Int("poll-interval", 30, "Health probe polling interval in seconds")
	failThresh := fs.Int("failure-threshold", 3, "Consecutive probe failures before declaring VM lost")
	maxRestarts := fs.Int("max-restarts", 10, "Maximum automatic VM reprovisions/restarts")
	retryNonZero := fs.Bool("retry-nonzero", false, "Also retry if the user command exits non-zero")
	keep := fs.Bool("keep", false, "Keep VM running after command finishes (default: auto-stop to save CUs)")
	noDrive := fs.Bool("no-drive-sync", false, "Disable rclone Drive sync (for local/ephemeral testing)")
	detach := fs.Bool("detach", false, "Run watchdog detached in the background (logs to ~/.local/state/colab-runner/<session>/watchdog.log)")
	fs.BoolVar(detach, "d", false, "Detach watchdog (shorthand)")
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
		return err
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

	store, err := config.NewSessionStore(*session, "")
	if err != nil {
		return err
	}

	if *detach {
		// Re-exec ourselves without --detach, writing stdout/stderr to watchdog.log.
		reArgs := []string{"start"}
		for i := 0; i < len(args); i++ {
			a := args[i]
			if a == "--detach" || a == "-d" || strings.HasPrefix(a, "--detach=") || strings.HasPrefix(a, "-d=") {
				continue
			}
			reArgs = append(reArgs, a)
		}
		exe, err := os.Executable()
		if err != nil {
			return fmt.Errorf("resolve executable: %w", err)
		}
		logFile, err := os.OpenFile(store.LogPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
		if err != nil {
			return fmt.Errorf("open watchdog log: %w", err)
		}
		child := exec.Command(exe, reArgs...)
		child.Stdout = logFile
		child.Stderr = logFile
		configureDetachedProcess(child)
		if err := child.Start(); err != nil {
			_ = logFile.Close()
			return fmt.Errorf("start detached watchdog: %w", err)
		}
		_ = logFile.Close()
		fmt.Printf("Detached watchdog started (pid %d) for session %q\n", child.Process.Pid, *session)
		fmt.Printf("Watchdog log: %s\n", store.LogPath)
		fmt.Printf("Check status: colab-runner status -s %s\n", *session)
		return nil
	}

	excludes := append([]string(nil), config.DefaultExcludes...)
	excludes = append(excludes, extraExcludes...)

	cfg := &config.RunConfig{
		Session:           *session,
		Cmd:               *cmdStr,
		Remote:            *remote,
		Workdir:           *workdir,
		Setup:             *setup,
		LocalDir:          *localDir,
		GitRepo:           *gitRepo,
		GitRef:            *gitRef,
		GPU:               *gpu,
		TPU:               *tpu,
		HighMem:           *highMem,
		MinVRAMGB:         *minVRAM,
		AcquireRetries:    *acquireRetries,
		AcquireInterval:   *acquireInterval,
		HeartbeatInterval: *heartbeatSec,
		SyncInterval:      *syncSec,
		PollInterval:      *pollSec,
		FailureThreshold:  *failThresh,
		MaxRestarts:       *maxRestarts,
		RetryNonZero:      *retryNonZero,
		KeepOnExit:        *keep,
		NoDriveSync:       *noDrive,
		SSHKey:            *sshKey,
		RcloneConfig:      *rcloneConf,
		Excludes:          excludes,
		MacOSNotify:       !*noMacOSNotify,
		SlackWebhook:      *slackWebhook,
		Webhook:           *webhook,
		RunID:             *runID,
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

	notifier := notify.New(cfg.Session, cfg.MacOSNotify, cfg.SlackWebhook, cfg.Webhook)
	client := colab.NewExecClient()
	wd := watchdog.New(cfg, store, client, notifier, out)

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
	if runErr != nil && !errors.Is(runErr, context.Canceled) {
		return runErr
	}
	if rc != 0 {
		return &exitCodeError{code: rc}
	}
	return nil
}

func cmdStop(args []string) error {
	fs := flag.NewFlagSet("stop", flag.ExitOnError)
	session := fs.String("session", "", "Colab session name (required)")
	fs.StringVar(session, "s", "", "Colab session name (shorthand)")
	noSync := fs.Bool("no-sync", false, "Skip final Drive sync before stopping VM")
	noMacOSNotify := fs.Bool("no-macos-notify", false, "Disable macOS desktop notifications")
	slackWebhook := fs.String("slack-webhook", "", "Slack incoming webhook URL")
	webhook := fs.String("webhook", "", "Generic webhook URL")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *session == "" {
		return fmt.Errorf("--session / -s is required")
	}

	store, err := config.NewSessionStore(*session, "")
	if err != nil {
		return err
	}
	cfg, _ := store.LoadConfig()
	doSync := !*noSync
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

	notifier := notify.New(*session, macos, slack, wh)
	client := colab.NewExecClient()
	return watchdog.GracefulStop(context.Background(), *session, store, client, notifier, doSync, os.Stdout)
}

func cmdStatus(args []string) error {
	fs := flag.NewFlagSet("status", flag.ExitOnError)
	session := fs.String("session", "", "Colab session name (required)")
	fs.StringVar(session, "s", "", "Colab session name (shorthand)")
	if err := fs.Parse(args); err != nil {
		return err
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
	pid, alive := store.IsWatchdogAlive()

	fmt.Printf("=== Local Watchdog [%s] ===\n", *session)
	fmt.Printf("Watchdog PID : %d (alive=%v)\n", pid, alive)
	if st != nil {
		fmt.Printf("Status       : %s (restarts=%d, run_id=%s)\n", st.Status, st.Restarts, st.RunID)
		fmt.Printf("Heartbeat    : %s\n", st.LastHeartbeatAt)
		fmt.Printf("Last Sync    : %s\n", st.LastSyncAt)
		if st.LastError != "" {
			fmt.Printf("Last Error   : %s\n", st.LastError)
		}
	}
	if cfg != nil {
		fmt.Printf("Remote Sync  : %s (disabled=%v)\n", cfg.Remote, cfg.NoDriveSync)
	}

	client := colab.NewExecClient()
	ctx := context.Background()

	fmt.Println("\n=== Colab Backend & Usage ===")
	sRes := client.StatusRaw(ctx, *session)
	fmt.Println(strings.TrimSpace(sRes.Stdout + "\n" + sRes.Stderr))
	uRes := client.UsageRaw(ctx)
	fmt.Println(strings.TrimSpace(uRes.Stdout))

	exists, _ := client.SessionExists(ctx, *session)
	if exists {
		workdir := config.DefaultWorkdir
		if cfg != nil && cfg.Workdir != "" {
			workdir = cfg.Workdir
		}
		pRes := client.ExecPython(ctx, *session, colab.BuildProbePython(workdir, 10), 30)
		if probe, err := colab.ParseProbeOutput(pRes.Stdout); err == nil {
			fmt.Println("\n=== Remote Runtime ===")
			fmt.Printf("tmux job=%v | tmux sync=%v | restored=%v | last_sync=%s\n", probe.JobAlive, probe.SyncAlive, probe.Restored, probe.LastSync)
			if probe.LogTail != "" {
				fmt.Println("\n--- Recent Job Output ---")
				fmt.Println(probe.LogTail)
			}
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
	follow := fs.Bool("follow", false, "Poll and stream new lines")
	fs.BoolVar(follow, "f", false, "Follow logs (shorthand)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *session == "" {
		return fmt.Errorf("--session / -s is required")
	}

	store, err := config.NewSessionStore(*session, "")
	if err != nil {
		return err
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
		all := strings.Split(strings.TrimRight(string(data), "\n"), "\n")
		if len(all) > *lines {
			all = all[len(all)-*lines:]
		}
		fmt.Println(strings.Join(all, "\n"))
		return nil
	}

	cfg, _ := store.LoadConfig()
	workdir := config.DefaultWorkdir
	if cfg != nil && cfg.Workdir != "" {
		workdir = cfg.Workdir
	}
	client := colab.NewExecClient()
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	lastPrinted := ""
	for {
		pRes := client.ExecPython(ctx, *session, colab.BuildProbePython(workdir, *lines), 30)
		probe, err := colab.ParseProbeOutput(pRes.Stdout)
		if err != nil {
			return fmt.Errorf("fetch remote logs: %w (%s)", err, strings.TrimSpace(pRes.Stderr))
		}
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
		return err
	}
	if *session == "" {
		return fmt.Errorf("--session / -s is required")
	}

	keyPath := *sshKey
	if keyPath == "" {
		if store, err := config.NewSessionStore(*session, ""); err == nil {
			if cfg, err := store.LoadConfig(); err == nil && cfg.SSHKey != "" {
				keyPath = cfg.SSHKey
			}
		}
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
	client := colab.NewExecClient()
	return client.SSHInteractive(*session, keyPath, remoteCmd)
}

func cmdSync(args []string) error {
	fs := flag.NewFlagSet("sync", flag.ExitOnError)
	session := fs.String("session", "", "Colab session name (required)")
	fs.StringVar(session, "s", "", "Colab session name (shorthand)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *session == "" {
		return fmt.Errorf("--session / -s is required")
	}
	client := colab.NewExecClient()
	res := client.ExecPython(context.Background(), *session, colab.BuildManualSyncPython(), 0)
	if res.Stdout != "" {
		fmt.Print(res.Stdout)
	}
	if !res.OK() {
		return fmt.Errorf("sync failed (exit %d): %s", res.ExitCode, strings.TrimSpace(res.Stderr))
	}
	return nil
}

func resolveRemoteForSession(session, remoteFlag, rcloneConfFlag string) (string, string) {
	remote := remoteFlag
	rcloneConf := rcloneConfFlag
	if store, err := config.NewSessionStore(session, ""); err == nil {
		if cfg, err := store.LoadConfig(); err == nil {
			if remote == "" {
				remote = cfg.Remote
			}
			if rcloneConf == "" {
				rcloneConf = cfg.RcloneConfig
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
		return err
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
		return err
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
		return err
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
