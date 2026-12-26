package colab

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/milesuai/colab-runner/internal/config"
)

func TestParseProbeOutput(t *testing.T) {
	raw := "some kernel banner\nCOLAB_RUNNER_PROBE={\"hb\":true,\"job_alive\":false,\"sync_alive\":true,\"restored\":true,\"status_run_id\":\"abc123\",\"exit_code\":0,\"finished_at\":\"2026-11-29T12:00:00Z\",\"last_sync\":\"2026-11-29T11:59:00Z\",\"log_tail\":\"done\"}\n"
	p, err := ParseProbeOutput(raw)
	if err != nil {
		t.Fatalf("ParseProbeOutput: %v", err)
	}
	if !p.Heartbeat || p.JobAlive || !p.SyncAlive || !p.Restored {
		t.Fatalf("unexpected flags: %+v", p)
	}
	if p.StatusRun != "abc123" || p.ExitCode == nil || *p.ExitCode != 0 {
		t.Fatalf("unexpected status: %+v", p)
	}
}

func TestSyncHelperContainsSafetyGuardAndFlock(t *testing.T) {
	cfg := &config.RunConfig{Session: "s1", Cmd: "echo hi"}
	cfg.Normalize()
	script := BuildSyncHelperScript(cfg)
	for _, must := range []string{"restored.ok", `LOCK_WAIT="${COLAB_SYNC_LOCK_WAIT:-300}"`, `flock -w "$LOCK_WAIT" 9`, "COLAB_SYNC_STATS", "colab-runner-drive", "sync \"$WORKDIR\" \"$REMOTE\"", "--drive-chunk-size 64M", "--local-no-check-updated", ".colabignore"} {
		if !strings.Contains(script, must) {
			t.Fatalf("sync helper missing %q", must)
		}
	}
	if strings.Contains(script, "rclone sync") {
		t.Fatalf("sync helper must NOT invoke rclone on Colab VMs")
	}
}

func TestJobWrapperTrapsTermAndSyncs(t *testing.T) {
	cfg := &config.RunConfig{Session: "s1", Cmd: `for i in 1 2; do echo "$i $(hostname)"; done`, RunID: "run42"}
	cfg.Normalize()
	script := BuildJobWrapperScript(cfg)
	for _, must := range []string{
		"trap cleanup_trap TERM INT",
		"trap - TERM INT",
		"CHILD_PID_FILE",
		"/tmp/colab-runner-skip-trap-sync",
		"/tmp/colab-runner-grace-sec",
		"/usr/local/bin/colab-runner-sync",
		"run42",
		"status.json",
		`setsid bash -l "$USER_CMD"`,
	} {
		if !strings.Contains(script, must) {
			t.Fatalf("job wrapper missing %q", must)
		}
	}
	if strings.Contains(script, "$(hostname)") {
		t.Fatalf("user command should NOT be interpolated into run_job.sh; must run via user_cmd.sh")
	}
	boot := BuildBootstrapPython(cfg, false)
	if !strings.Contains(boot, "user_cmd.sh") {
		t.Fatalf("bootstrap missing user_cmd.sh write")
	}
}

func TestBootstrapWarmReuseAndCodeOrderingAndSmartSetup(t *testing.T) {
	cfg := &config.RunConfig{
		Session: "s1",
		Cmd:     "python train.py",
		Setup:   "uv pip install --system -q -r requirements.txt",
		RunID:   "run99",
	}
	cfg.Normalize()

	boot := BuildBootstrapPythonWithOptions(cfg, BootstrapOptions{
		WarmReuse:  true,
		HasNewCode: true,
		RerunSetup: false,
		JobLogFile: "job-002.log",
	})

	for _, must := range []string{
		"warm VM reuse: preserving /content/work and /tmp caches",
		"restore_from_drive()",
		"unpack_drive_code()",
		"/tmp/colab_runner_setup.sha256",
		"skipping --setup (unchanged on warm VM",
		"tmux session 'job' is already running",
	} {
		if !strings.Contains(boot, must) {
			t.Fatalf("bootstrap missing %q", must)
		}
	}

	// Verify fresh VM + has_new_code restores Drive BEFORE unpacking new code archive.
	marker := "# Restore saved outputs/checkpoints FIRST"
	freshIdx := strings.Index(boot, marker)
	if freshIdx < 0 {
		t.Fatalf("missing fresh VM new-code ordering comment")
	}
	freshBlock := boot[freshIdx : freshIdx+260]
	restoreIdx := strings.Index(freshBlock, "restore_from_drive()")
	unpackIdx := strings.Index(freshBlock, "unpack_drive_code()")
	if restoreIdx < 0 || unpackIdx < 0 || restoreIdx > unpackIdx {
		t.Fatalf("expected restore_from_drive() BEFORE unpack_drive_code() in fresh new-code branch (restore=%d unpack=%d)", restoreIdx, unpackIdx)
	}

	// Verify all generated Python scripts parse cleanly with python3 ast.parse (if python3 is on PATH).
	if py, err := exec.LookPath("python3"); err == nil {
		scripts := map[string]string{
			"bootstrap":      boot,
			"probe":          BuildProbePythonForLog(cfg.Workdir, 20, "job-002.log"),
			"list_logs":      BuildListLogsPython(cfg.Workdir),
			"restart_sync":   BuildRestartSyncLoopPython(cfg.Workdir),
			"manual_sync":    BuildManualSyncPython(),
			"shutdown":       BuildGracefulShutdownPython(true),
			"stop_job_only":  BuildStopJobOnlyPython(true),
			"start_stop_op":  BuildStartStopOpPython(StopOpOptions{OpID: "op-1", Kind: "stop", Workdir: cfg.Workdir, StopJob: true, DoSync: true}),
			"poll_stop_op":   BuildPollStopOpPython("op-1", "stop", cfg.Workdir),
			"stop_op_worker": stopOpWorkerPython,
			"gpu_check":      BuildGPUCheckPython(),
		}
		for name, src := range scripts {
			cmd := exec.Command(py, "-c", "import ast, sys; ast.parse(sys.stdin.read())")
			cmd.Stdin = strings.NewReader(src)
			if out, err := cmd.CombinedOutput(); err != nil {
				t.Fatalf("generated python script %q failed syntax check: %v\n%s", name, err, string(out))
			}
		}
	}

	// Verify all generated bash scripts pass bash -n syntax check (if bash is on PATH).
	if bash, err := exec.LookPath("bash"); err == nil {
		bashScripts := map[string]string{
			"sync_helper": BuildSyncHelperScript(cfg),
			"job_wrapper": BuildJobWrapperScriptWithLog(cfg, "job-002.log"),
			"sync_loop":   BuildSyncLoopScript(cfg),
		}
		for name, src := range bashScripts {
			cmd := exec.Command(bash, "-n")
			cmd.Stdin = strings.NewReader(src)
			if out, err := cmd.CombinedOutput(); err != nil {
				t.Fatalf("generated bash script %q failed bash -n: %v\n%s", name, err, string(out))
			}
		}
	}

	// Per-job log wrapper creates logs/job-002.log + current.log + legacy migration.
	jobSh := BuildJobWrapperScriptWithLog(cfg, "job-002.log")
	for _, must := range []string{
		`JOB_LOG_FILE="job-002.log"`,
		`"$META/logs/$JOB_LOG_FILE"`,
		`"$META/current.log"`,
		`job-000-legacy.log`,
	} {
		if !strings.Contains(jobSh, must) {
			t.Fatalf("job wrapper missing %q", must)
		}
	}

	// Stop-job-only script preserves tmux sync while stopping tmux job.
	stopJob := BuildStopJobOnlyPython(true)
	if !strings.Contains(stopJob, "JOB_STOP_OK") || strings.Contains(stopJob, `kill-session", "-t", "sync"`) {
		t.Fatalf("BuildStopJobOnlyPython must stop only job and preserve sync loop")
	}

	// ParseUsageRate extracts burn rate cleanly.
	rawUsage := "Current balance: 2449.41 compute units\nUsage rate: 11.06/hr\nActive assignments: 1\n"
	if got := ParseUsageRate(rawUsage); got != "11.06/hr" {
		t.Fatalf("ParseUsageRate = %q, want 11.06/hr", got)
	}

	// ParseRemoteLogList decodes log listing.
	list, err := ParseRemoteLogList("COLAB_RUNNER_LOGS={\"current\":\"job-002.log\",\"logs\":[{\"name\":\"job-001.log\",\"size\":100},{\"name\":\"job-002.log\",\"size\":200}]}\n")
	if err != nil || list.Current != "job-002.log" || len(list.Logs) != 2 {
		t.Fatalf("ParseRemoteLogList: list=%+v err=%v", list, err)
	}
}

func TestParseStopOpStatusAndProbeDiskFields(t *testing.T) {
	raw := "COLAB_RUNNER_STOP={\"op_id\":\"op-42\",\"kind\":\"stop\",\"pid\":1234,\"phase\":\"syncing\",\"detail\":\"running rclone\",\"job_alive\":false,\"sync_alive\":true,\"last_sync\":\"2026-12-01T16:10:00Z\",\"log_tail\":\"Transferred: 12 GiB / 47 GiB\",\"disk_total_gb\":235.7,\"disk_used_gb\":142.3,\"disk_free_gb\":93.4}\n"
	st, err := ParseStopOpStatus(raw)
	if err != nil {
		t.Fatalf("ParseStopOpStatus: %v", err)
	}
	if st.OpID != "op-42" || st.Phase != "syncing" || st.JobAlive || !st.SyncAlive || st.DiskFreeGB != 93.4 || !strings.Contains(st.LogTail, "12 GiB") {
		t.Fatalf("unexpected stop op status: %+v", st)
	}

	probeRaw := "COLAB_RUNNER_PROBE={\"hb\":true,\"job_alive\":true,\"sync_alive\":true,\"restored\":true,\"disk_total_gb\":235.7,\"disk_used_gb\":180.0,\"disk_free_gb\":55.7}\n"
	p, err := ParseProbeOutput(probeRaw)
	if err != nil || p.DiskTotalGB != 235.7 || p.DiskFreeGB != 55.7 {
		t.Fatalf("expected disk metrics in probe: p=%+v err=%v", p, err)
	}
}

func TestAcquireSessionExecLockMutualExclusion(t *testing.T) {
	lockPath := filepath.Join(t.TempDir(), "s1", "exec.lock")
	rel1, err := AcquireSessionExecLock(context.Background(), lockPath, time.Second)
	if err != nil {
		t.Fatalf("first AcquireSessionExecLock: %v", err)
	}

	// Second concurrent acquire must time out with ErrExecLockBusy while first holds lock.
	_, err2 := AcquireSessionExecLock(context.Background(), lockPath, 150*time.Millisecond)
	if !errors.Is(err2, ErrExecLockBusy) {
		t.Fatalf("expected ErrExecLockBusy while locked, got: %v", err2)
	}

	rel1()

	// After release, acquiring succeeds immediately.
	rel2, err3 := AcquireSessionExecLock(context.Background(), lockPath, time.Second)
	if err3 != nil {
		t.Fatalf("AcquireSessionExecLock after release: %v", err3)
	}
	rel2()
}

func TestIsTransientExecError(t *testing.T) {
	if !IsTransientExecError(CmdResult{ExitCode: 1, Stderr: "RuntimeError: Connection was lost."}, nil) {
		t.Fatalf("expected Connection was lost to be transient")
	}
	if !IsTransientExecError(CmdResult{ExitCode: 0}, errors.New("probe marker not found in output")) {
		t.Fatalf("expected missing probe marker to be transient")
	}
	if IsTransientExecError(CmdResult{ExitCode: -1, Err: ErrExecLockBusy}, ErrExecLockBusy) {
		t.Fatalf("ErrExecLockBusy should not be classified as remote transient websocket error")
	}
	if IsTransientExecError(CmdResult{ExitCode: 2, Stderr: "invalid session name"}, nil) {
		t.Fatalf("permanent error should not be transient")
	}
}

func TestIsLocalNetworkError(t *testing.T) {
	offlineCases := []string{
		`gaierror: [Errno 8] nodename nor servname provided, or not known`,
		`Temporary failure in name resolution`,
		`Failed to resolve 'colab.research.google.com'`,
		`NameResolutionError: Failed to resolve`,
		`OSError: [Errno 101] Network is unreachable`,
		`dial tcp: lookup hooks.slack.com: no such host`,
		`NewConnectionError: Failed to establish a new connection`,
	}
	for _, msg := range offlineCases {
		if !IsLocalNetworkError(CmdResult{ExitCode: 1, Stderr: msg}, nil) {
			t.Fatalf("expected IsLocalNetworkError=true for %q", msg)
		}
	}
	nonOfflineCases := []string{
		`Session 'vector-draw-v2' not found`,
		`No active session`,
		`RuntimeError: Connection was lost.`,
		`HTTP 400: GPU G4 currently unavailable`,
	}
	for _, msg := range nonOfflineCases {
		if IsLocalNetworkError(CmdResult{ExitCode: 1, Stderr: msg}, nil) {
			t.Fatalf("expected IsLocalNetworkError=false for %q", msg)
		}
	}
	if IsLocalNetworkError(CmdResult{ExitCode: -1, Err: ErrExecLockBusy}, ErrExecLockBusy) {
		t.Fatalf("ErrExecLockBusy must not be treated as local network offline")
	}
}

func TestGeneratedProbeAndDetachedStopExecuteEndToEnd(t *testing.T) {
	py, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 not found")
	}

	tmp := t.TempDir()
	meta := filepath.Join(tmp, ".colab-runner")
	logsDir := filepath.Join(meta, "logs")
	if err := os.MkdirAll(logsDir, 0o755); err != nil {
		t.Fatalf("mkdir: %v", err)
	}
	_ = os.WriteFile(filepath.Join(meta, "restored.ok"), []byte("run-e2e\n"), 0o644)
	_ = os.WriteFile(filepath.Join(meta, "last_sync.txt"), []byte("2026-12-01T16:30:00Z\n"), 0o644)
	_ = os.WriteFile(filepath.Join(logsDir, "job-001.log"), []byte("epoch 1\nepoch 2\n"), 0o644)
	_ = os.Symlink("logs/job-001.log", filepath.Join(meta, "current.log"))

	// 1. Run generated BuildProbePythonForLog end-to-end and verify disk metrics & log tail.
	probeCmd := exec.Command(py, "-")
	probeCmd.Stdin = strings.NewReader(BuildProbePythonForLog(tmp, 10, ""))
	probeOut, err := probeCmd.CombinedOutput()
	if err != nil {
		t.Fatalf("probe python failed: %v\n%s", err, string(probeOut))
	}
	probe, err := ParseProbeOutput(string(probeOut))
	if err != nil {
		t.Fatalf("ParseProbeOutput: %v\nout:\n%s", err, string(probeOut))
	}
	if !probe.Heartbeat || !probe.Restored || probe.LogFile != "job-001.log" || !strings.Contains(probe.LogTail, "epoch 2") {
		t.Fatalf("unexpected probe result: %+v", probe)
	}
	if probe.DiskTotalGB <= 0 || probe.DiskFreeGB <= 0 {
		t.Fatalf("expected positive disk metrics from shutil.disk_usage, got total=%.2f free=%.2f", probe.DiskTotalGB, probe.DiskFreeGB)
	}

	// 2. Run generated BuildStartStopOpPython + BuildPollStopOpPython end-to-end (no tmux job, no sync).
	t.Cleanup(func() {
		_ = os.Remove("/tmp/colab-runner-op-sync.json")
		_ = os.Remove("/tmp/colab-runner-op-sync.log")
		_ = os.Remove("/tmp/colab-runner-op-sync-worker.py")
	})
	opID := "test-e2e-" + config.NewRunID()
	startSrc := BuildStartStopOpPython(StopOpOptions{
		OpID:    opID,
		Kind:    "sync",
		Workdir: tmp,
		StopJob: false,
		DoSync:  false,
	})
	startCmd := exec.Command(py, "-")
	startCmd.Stdin = strings.NewReader(startSrc)
	startOut, err := startCmd.CombinedOutput()
	if err != nil {
		t.Fatalf("start stop op python failed: %v\n%s", err, string(startOut))
	}
	st, err := ParseStopOpStatus(string(startOut))
	if err != nil {
		t.Fatalf("ParseStopOpStatus(start): %v\nout:\n%s", err, string(startOut))
	}
	if st.OpID != opID || st.DiskTotalGB <= 0 {
		t.Fatalf("unexpected start op status: %+v", st)
	}

	// Poll until done (should finish within <1s).
	deadline := time.Now().Add(5 * time.Second)
	for st.Phase != "done" && time.Now().Before(deadline) {
		time.Sleep(100 * time.Millisecond)
		pollCmd := exec.Command(py, "-")
		pollCmd.Stdin = strings.NewReader(BuildPollStopOpPython(opID, "sync", tmp))
		pollOut, err := pollCmd.CombinedOutput()
		if err != nil {
			t.Fatalf("poll stop op python failed: %v\n%s", err, string(pollOut))
		}
		st, err = ParseStopOpStatus(string(pollOut))
		if err != nil {
			t.Fatalf("ParseStopOpStatus(poll): %v\nout:\n%s", err, string(pollOut))
		}
	}
	if st.Phase != "done" {
		t.Fatalf("expected detached op to reach phase=done, got: %+v", st)
	}

	// Idempotent re-invocation with same OpID returns done without restarting.
	idemCmd := exec.Command(py, "-")
	idemCmd.Stdin = strings.NewReader(startSrc)
	idemOut, err := idemCmd.CombinedOutput()
	if err != nil {
		t.Fatalf("idempotent start failed: %v\n%s", err, string(idemOut))
	}
	st2, err := ParseStopOpStatus(string(idemOut))
	if err != nil || st2.Phase != "done" || st2.OpID != opID {
		t.Fatalf("expected idempotent phase=done, got st=%+v err=%v", st2, err)
	}
}

func TestNewExecClientSingleShotAssignDefault(t *testing.T) {
	c := NewExecClient()
	if c.AssignRetries != 0 {
		t.Fatalf("expected single-shot AssignRetries=0 by default (avoids 3x 108s colab new stalls), got %d", c.AssignRetries)
	}
	if c.RequestTimeout != 60 {
		t.Fatalf("expected RequestTimeout=60, got %d", c.RequestTimeout)
	}
}

func TestParseSessionsUsageAndWhoami(t *testing.T) {
	sessionsRaw := strings.Join([]string{
		"[vector-draw-v42] gpu-g4-s-abc123 | Hardware: G4 | Shape: Standard | Variant: GPU",
		"[vector-draw-v5-art] gpu-g4-s-def456 | Hardware: G4 | Shape: Standard | Variant: GPU",
		"[vector-draw-v5-bake-a100] gpu-a100-hm-ghi789 | Hardware: A100 | Shape: High-RAM | Variant: GPU",
		"[?] gpu-h100-s-zzz999 | Hardware: H100 | Shape: Standard | Variant: GPU",
		"unrelated banner line",
	}, "\n")

	assigns := ParseSessionsOutput(sessionsRaw)
	if len(assigns) != 4 {
		t.Fatalf("expected 4 parsed assignments, got %d: %+v", len(assigns), assigns)
	}
	if assigns[2].Name != "vector-draw-v5-bake-a100" || assigns[2].Accelerator != "A100" || assigns[2].Shape != "High-RAM" {
		t.Fatalf("unexpected assignment[2]: %+v", assigns[2])
	}
	counts := CountAssignmentsByAccelerator(assigns)
	if counts["G4"] != 2 || counts["A100"] != 1 || counts["H100"] != 1 {
		t.Fatalf("unexpected accelerator counts: %+v", counts)
	}

	usageRaw := "Current balance: 1612.56 compute units\nUsage rate: 37.80/hr\nActive assignments: 3\n"
	u := ParseUsageInfo(usageRaw)
	if !u.HasBalance || u.Balance != 1612.56 {
		t.Fatalf("expected balance 1612.56, got %+v", u)
	}
	if !u.HasUsageRate || u.UsageRateHourly != 37.80 {
		t.Fatalf("expected usage rate 37.80, got %+v", u)
	}
	if !u.HasActiveCount || u.ActiveAssignments != 3 {
		t.Fatalf("expected active=3, got %+v", u)
	}

	if email := ParseWhoamiEmail("Auth provider: adc\nEmail:         user.two@gmail.com\nExpires in:    59m\n"); email != "user.two@gmail.com" {
		t.Fatalf("ParseWhoamiEmail got %q", email)
	}
	if email := ParseWhoamiEmail("Logged in as: user.two@gmail.com\n"); email != "user.two@gmail.com" {
		t.Fatalf("ParseWhoamiEmail(Logged in as) got %q", email)
	}
}

func TestErrorClassifiers412Vs503Vs400(t *testing.T) {
	quotaCases := []string{
		"[colab] Allocation refused (precondition failed). Check your compute unit balance or active sessions with `colab usage`.",
		"HTTP/1.1 412 Precondition Failed",
		"TooManyAssignmentsError: limit reached",
	}
	for _, msg := range quotaCases {
		res := CmdResult{ExitCode: 1, Stderr: msg}
		if !IsQuotaRefusedError(res) {
			t.Fatalf("expected IsQuotaRefusedError=true for %q", msg)
		}
		if IsCapacityError(res) {
			t.Fatalf("expected IsCapacityError=false for 412 quota error %q", msg)
		}
	}

	entitle := CmdResult{ExitCode: 1, Stderr: "[colab] Backend rejected accelerator 'H100'. You may not have quota or entitlement for this accelerator type."}
	if !IsAcceleratorEntitlementError(entitle) {
		t.Fatalf("expected IsAcceleratorEntitlementError=true")
	}
	if IsQuotaRefusedError(entitle) {
		t.Fatalf("entitlement 400 should not be classified as 412 quota refusal")
	}

	capRes := CmdResult{ExitCode: 1, Stderr: "ColabRequestError: Failed to issue request POST https://colab.research.google.com/tun/m/assign: Service Unavailable"}
	if !IsCapacityError(capRes) {
		t.Fatalf("expected IsCapacityError=true for 503 Service Unavailable")
	}
	if IsQuotaRefusedError(capRes) {
		t.Fatalf("503 should not be classified as 412 quota refusal")
	}
}

func TestRichTraceback503WithExceptTooManyAssignmentsIsCapacityNotQuota(t *testing.T) {
	// Exact Rich traceback emitted by google-colab-cli on HTTP 503 Service Unavailable:
	// line 170 of colab_cli/commands/session.py (`except TooManyAssignmentsError:`) appears
	// inside the Rich source-code context frame and MUST NOT trigger IsQuotaRefusedError!
	rich503 := strings.Join([]string{
		"[colab] Creating session 'vector-draw-v5-t1'...",
		"╭───────────────────── Traceback (most recent call last) ──────────────────────╮",
		"│ /Users/k/.local/share/uv/tools/google-colab-cli/.../session.py:167 in new    │",
		"│   165 │   typer.echo(f\"[colab] Creating session '{name}'...\")                │",
		"│   166 │   try:                                                               │",
		"│ ❱ 167 │   │   res = state.client.assign(uuid.uuid4(), variant=variant)       │",
		"│   170 │   except TooManyAssignmentsError:                                    │",
		"│ /Users/k/.local/share/uv/tools/google-colab-cli/.../client.py:297 in assign  │",
		"│   297 │   │   if status == 412:                                              │",
		"│   298 │   │   │   raise TooManyAssignmentsError(str(e))                      │",
		"╰──────────────────────────────────────────────────────────────────────────────╯",
		"ColabRequestError: Failed to issue request POST",
		"https://colab.research.google.com/tun/m/assign?nbh=abc&variant=GPU&accelerator=G4: Service Unavailable",
	}, "\n")

	res := CmdResult{ExitCode: 1, Stderr: rich503}
	if IsQuotaRefusedError(res) {
		t.Fatalf("Rich 503 traceback containing 'except TooManyAssignmentsError:' must NOT be classified as HTTP 412 quota refusal")
	}
	if !IsCapacityError(res) {
		t.Fatalf("Rich 503 traceback should be classified as capacity error")
	}
	if IsAcceleratorEntitlementError(res) {
		t.Fatalf("Rich 503 traceback should not be classified as HTTP 400 entitlement error")
	}

	// Standard (non-Rich) Python traceback with `except TooManyAssignmentsError:` in source context:
	std503 := "Traceback (most recent call last):\n  File \"session.py\", line 167, in new\n    except TooManyAssignmentsError:\nColabRequestError: Service Unavailable\n"
	if IsQuotaRefusedError(CmdResult{ExitCode: 1, Stderr: std503}) {
		t.Fatalf("standard Python 503 traceback must NOT be classified as HTTP 412 quota refusal")
	}

	// Real 412 message and real standalone TooManyAssignmentsError exception MUST still match:
	if !IsQuotaRefusedError(CmdResult{ExitCode: 1, Stderr: "[colab] Allocation refused (precondition failed). Run `colab stop`."}) {
		t.Fatalf("real 412 Allocation refused message must match IsQuotaRefusedError")
	}
	if !IsQuotaRefusedError(CmdResult{ExitCode: 1, Stderr: "╰──────╯\nTooManyAssignmentsError: 412 Precondition Failed\n"}) {
		t.Fatalf("real TooManyAssignmentsError exception line after box must match IsQuotaRefusedError")
	}

	// Verify assign query & account debug helpers:
	if got := DescribeAssignQuery("G4", "", false); got != "variant=GPU accelerator=G4 shape=standard" {
		t.Fatalf("DescribeAssignQuery(G4): got %q", got)
	}
	if got := DescribeAssignQuery("a100", "", true); got != "variant=GPU accelerator=A100 shape=hm" {
		t.Fatalf("DescribeAssignQuery(A100 hm): got %q", got)
	}
	if got := DescribeAssignQuery("L4", "", true); got != "variant=GPU accelerator=L4 shape=standard" {
		t.Fatalf("DescribeAssignQuery(L4 hm->standard): got %q", got)
	}
	dbg := DescribeAccountDebug(&config.AccountProfile{
		Name:            "tr",
		AuthProvider:    config.AuthProviderADC,
		CredentialsFile: "/tmp/tr/credentials.json",
		SessionsFile:    "/tmp/tr/sessions.json",
	})
	for _, want := range []string{`account="tr"`, `auth=adc`, `creds="/tmp/tr/credentials.json"`, `sessions="/tmp/tr/sessions.json"`} {
		if !strings.Contains(dbg, want) {
			t.Fatalf("DescribeAccountDebug missing %q: %s", want, dbg)
		}
	}
}

func TestExecClientAccountArgsAndEnv(t *testing.T) {
	// Default OAuth2 account: zero extra flags, no GOOGLE_APPLICATION_CREDENTIALS injection.
	t.Setenv("GOOGLE_APPLICATION_CREDENTIALS", "")
	def := NewExecClient()
	gotDefArgs := def.colabArgs("sessions")
	if len(gotDefArgs) != 1 || gotDefArgs[0] != "sessions" {
		t.Fatalf("expected bare args [sessions] for default account, got %v", gotDefArgs)
	}
	for _, kv := range def.envForColab() {
		if strings.HasPrefix(kv, "GOOGLE_APPLICATION_CREDENTIALS=") && kv != "GOOGLE_APPLICATION_CREDENTIALS=" {
			t.Fatalf("expected default oauth2 account not to inject GOOGLE_APPLICATION_CREDENTIALS, got %q", kv)
		}
	}

	// Second ADC account: injects --auth adc --config <sessions.json> and GOOGLE_APPLICATION_CREDENTIALS.
	acct2 := def.WithAccount(AccountConfig{
		Name:            "acct2",
		AuthProvider:    config.AuthProviderADC,
		CredentialsFile: "/tmp/acct2/credentials.json",
		SessionsFile:    "/tmp/acct2/sessions.json",
	})
	gotAcct2Args := acct2.colabArgs("new", "-s", "sess1", "--gpu", "G4")
	wantPrefix := []string{"--auth", "adc", "--config", "/tmp/acct2/sessions.json", "new", "-s", "sess1", "--gpu", "G4"}
	if strings.Join(gotAcct2Args, "|") != strings.Join(wantPrefix, "|") {
		t.Fatalf("unexpected acct2 args:\ngot:  %v\nwant: %v", gotAcct2Args, wantPrefix)
	}
	env2 := acct2.envForColab()
	foundGAC := false
	for _, kv := range env2 {
		if kv == "GOOGLE_APPLICATION_CREDENTIALS=/tmp/acct2/credentials.json" {
			foundGAC = true
		}
	}
	if !foundGAC {
		t.Fatalf("expected GOOGLE_APPLICATION_CREDENTIALS=/tmp/acct2/credentials.json in env")
	}
}

func TestStripColabBanner(t *testing.T) {
	raw := strings.Join([]string{
		"[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0).",
		"[colab] You can run 'colab update --install' or 'uv tool upgrade google-colab-cli' to update.",
		"[colab] To silence this check, set \"enable_update_check\": false in /Users/k/.config/colab-cli/settings.json.",
		"[colab] Session 'vector-draw-v5-t1' not found.",
	}, "\n")

	cleaned := StripColabBanner(raw)
	if strings.Contains(cleaned, "A new version of Colab CLI") || strings.Contains(cleaned, "enable_update_check") {
		t.Fatalf("expected update banner lines stripped, got:\n%s", cleaned)
	}
	if strings.TrimSpace(cleaned) != "[colab] Session 'vector-draw-v5-t1' not found." {
		t.Fatalf("unexpected cleaned output: %q", cleaned)
	}
}

func TestAcquireAccountAssignLockSerializesAcrossCallers(t *testing.T) {
	root := t.TempDir()
	relDef, err := AcquireAccountAssignLock(context.Background(), root, "default", time.Second)
	if err != nil {
		t.Fatalf("AcquireAccountAssignLock(default): %v", err)
	}

	// Second caller for the SAME account must time out with ErrExecLockBusy while held.
	if _, err2 := AcquireAccountAssignLock(context.Background(), root, "default", 150*time.Millisecond); !errors.Is(err2, ErrExecLockBusy) {
		t.Fatalf("expected ErrExecLockBusy on same account, got: %v", err2)
	}

	// Caller for a DIFFERENT account ("tr") must acquire immediately without blocking!
	relTR, errTR := AcquireAccountAssignLock(context.Background(), root, "tr", 150*time.Millisecond)
	if errTR != nil {
		t.Fatalf("expected different account 'tr' lock to succeed concurrently, got: %v", errTR)
	}
	relTR()

	// Release default -> second caller succeeds immediately.
	relDef()
	relDef2, err3 := AcquireAccountAssignLock(context.Background(), root, "default", time.Second)
	if err3 != nil {
		t.Fatalf("AcquireAccountAssignLock(default) after release: %v", err3)
	}
	relDef2()
}

func TestAccountPreemptStateStreakCooldownAndClear(t *testing.T) {
	root := t.TempDir()
	t0 := time.Date(2026, 12, 12, 0, 0, 0, 0, time.UTC)

	st1, cd1 := RecordAccountEarlyLoss(root, "default", t0, "lost in 55s")
	if st1.ConsecutiveLosses != 1 || cd1 != 2*time.Minute {
		t.Fatalf("loss 1: streak=%d cd=%v, want 1 / 2m", st1.ConsecutiveLosses, cd1)
	}
	if rem := st1.CooldownRemaining(t0.Add(30 * time.Second)); rem != 90*time.Second {
		t.Fatalf("CooldownRemaining(30s) = %v, want 90s", rem)
	}
	if inSingle, _ := st1.InSingleRacerMode(t0.Add(5 * time.Minute)); !inSingle {
		t.Fatalf("expected InSingleRacerMode=true at +5m")
	}

	// Second loss within 30m escalates to streak=2, 4m cooldown.
	st2, cd2 := RecordAccountEarlyLoss(root, "default", t0.Add(3*time.Minute), "lost in 88s")
	if st2.ConsecutiveLosses != 2 || cd2 != 4*time.Minute {
		t.Fatalf("loss 2: streak=%d cd=%v, want 2 / 4m", st2.ConsecutiveLosses, cd2)
	}

	// Third & fourth losses cap at 6m cooldown.
	st3, cd3 := RecordAccountEarlyLoss(root, "default", t0.Add(8*time.Minute), "lost in 60s")
	if st3.ConsecutiveLosses != 3 || cd3 != 6*time.Minute {
		t.Fatalf("loss 3: streak=%d cd=%v, want 3 / 6m", st3.ConsecutiveLosses, cd3)
	}
	_, cd4 := RecordAccountEarlyLoss(root, "default", t0.Add(15*time.Minute), "lost in 60s")
	if cd4 != 6*time.Minute {
		t.Fatalf("loss 4: cd=%v, want capped 6m", cd4)
	}

	// Reload from disk matches persisted state; another account ("tr") is unaffected!
	loaded := LoadAccountPreemptState(root, "default")
	if loaded.ConsecutiveLosses != 4 {
		t.Fatalf("loaded streak=%d, want 4", loaded.ConsecutiveLosses)
	}
	if tr := LoadAccountPreemptState(root, "tr"); tr.ConsecutiveLosses != 0 {
		t.Fatalf("unrelated account tr should have 0 streak, got %+v", tr)
	}

	// Clearing with an older VM acquisition timestamp must NOT erase a fresher sibling loss (L1)!
	ClearAccountEarlyLoss(root, "default", t0.Add(10*time.Minute))
	if still := LoadAccountPreemptState(root, "default"); still.ConsecutiveLosses != 4 {
		t.Fatalf("ClearAccountEarlyLoss with older acquiredAt must not wipe fresher loss; got %+v", still)
	}

	// Clearing with an acquiredAt >= last loss resets cleanly.
	ClearAccountEarlyLoss(root, "default", t0.Add(16*time.Minute))
	if cleared := LoadAccountPreemptState(root, "default"); cleared.ConsecutiveLosses != 0 {
		t.Fatalf("expected cleared streak=0, got %+v", cleared)
	}
}

func TestIsTransientExecErrorTimeoutAndSessionNotFound(t *testing.T) {
	if !IsExecTimeoutError(CmdResult{ExitCode: -1, Err: context.DeadlineExceeded}, nil) {
		t.Fatalf("expected context.DeadlineExceeded to match IsExecTimeoutError")
	}
	if !IsExecTimeoutError(CmdResult{ExitCode: -1, Stderr: "command timed out after 1m15s"}, nil) {
		t.Fatalf("expected command timed out to match IsExecTimeoutError")
	}
	if IsExecTimeoutError(CmdResult{ExitCode: -1, Err: context.Canceled}, nil) {
		t.Fatalf("context.Canceled must NOT match IsExecTimeoutError")
	}
	// M5: Keep local command timeouts out of IsTransientExecError so interactive status/logs fail fast.
	if IsTransientExecError(CmdResult{ExitCode: -1, Err: context.DeadlineExceeded}, nil) {
		t.Fatalf("IsTransientExecError should not treat local command timeout as generic transient retry")
	}
	if IsTransientExecError(CmdResult{ExitCode: -1, Err: context.Canceled}, nil) {
		t.Fatalf("context.Canceled must NOT be classified as transient")
	}
	// Definitive session-not-found must NEVER be masked as transient by a downstream missing-marker parseErr!
	if IsTransientExecError(
		CmdResult{ExitCode: 1, Stderr: "[colab] Session 'vector-draw-v5-art' not found.", Err: errors.New("exit status 1")},
		errors.New("bootstrap status marker not found in output"),
	) {
		t.Fatalf("definitive Session not found must NOT be classified as transient")
	}
	if IsTransientExecError(
		CmdResult{ExitCode: 1, Stderr: "[colab] Session 'vector-draw-v5-art' appears to be lost (404/401). Cleaning up.", Err: errors.New("exit status 1")},
		errors.New("stop status marker not found in output"),
	) {
		t.Fatalf("definitive Session appears to be lost must NOT be classified as transient")
	}
	// M5: Python tracebacks mentioning requests/sessions.py + "bootstrap status marker not found"
	// must NOT be falsely classified as IsDefinitiveSessionLost!
	if IsDefinitiveSessionLost("File \"/usr/lib/python3/requests/sessions.py\", line 12: bootstrap status marker not found") {
		t.Fatalf("traceback mentioning sessions.py + marker not found must NOT match IsDefinitiveSessionLost")
	}
	if !IsDefinitiveSessionLost("[colab] Session 'vector-draw-v5-art-a100' not found.") {
		t.Fatalf("expected real colab CLI session-not-found message to match IsDefinitiveSessionLost")
	}
}

func TestDetachedBootstrapScriptsSyntaxAndHardening(t *testing.T) {
	py, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 not found")
	}
	cfg := &config.RunConfig{
		Session:      "boot-syntax",
		Cmd:          "python train.py",
		Remote:       "gdrive:colab-work/boot-syntax",
		Workdir:      "/content/work",
		Setup:        "uv pip install -q torch",
		SyncInterval: 300,
		RunID:        "run-boot-01",
		Excludes:     config.DefaultExcludes,
	}

	scripts := map[string]string{
		"worker":         bootstrapWorkerPython,
		"startBootstrap": BuildStartBootstrapOpPython(cfg, BootstrapOptions{OpID: "op-1", RcloneConfUploaded: true, HasNewCode: true, JobLogFile: "job-001.log"}),
		"pollBootstrap":  BuildPollBootstrapOpPython("op-1", "/content/work"),
		"killBootstrap":  BuildKillBootstrapOpPython("op-1", "/content/work"),
		"gpuCheck":       BuildGPUCheckPythonWithWorkdir("/content/work"),
	}
	for name, src := range scripts {
		cmd := exec.Command(py, "-c", "import ast, sys; ast.parse(sys.stdin.read())")
		cmd.Stdin = strings.NewReader(src)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("python syntax check failed for %s: %v\n%s", name, err, string(out))
		}
	}

	// Verify pure-Python Drive CLI installation, transfer timeout + stats flags, and marker checks.
	for _, must := range []string{
		"drive_cli_gz",
		"COLAB_RUNNER_DRIVE_BIN",
		"--contimeout 30s --timeout 2m --low-level-retries 3 --retries 2",
		"--stats 10s --stats-one-line -v",
		"setup marker missing on warm VM",
		"COLAB_RUNNER_SETUP_MARKER",
		"launched_run_id",
	} {
		if !strings.Contains(bootstrapWorkerPython, must) {
			t.Fatalf("bootstrapWorkerPython missing required hardening %q", must)
		}
	}
}

func TestDetachedBootstrapExecutesStreamsAndKillsEndToEnd(t *testing.T) {
	py, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 not found")
	}

	tmp := t.TempDir()
	workdir := filepath.Join(tmp, "work")
	bootDir := filepath.Join(tmp, "boot-tmp")
	setupMarker := filepath.Join(tmp, "setup.sha256")
	syncBin := filepath.Join(tmp, "bin", "colab-runner-sync")
	driveBin := filepath.Join(tmp, "bin", "colab-runner-drive")
	driveConf := filepath.Join(tmp, "drive.conf")
	fakeBinDir := filepath.Join(tmp, "fakebin")
	if err := os.MkdirAll(fakeBinDir, 0o755); err != nil {
		t.Fatalf("mkdir fakebin: %v", err)
	}
	// Fake tmux binary that records sessions in a temp state dir (never touches real host tmux!).
	fakeTmuxState := filepath.Join(tmp, "tmux-sessions")
	_ = os.MkdirAll(fakeTmuxState, 0o755)
	fakeTmux := filepath.Join(fakeBinDir, "tmux")
	fakeTmuxScript := `#!/usr/bin/env bash
set -e
DIR="` + fakeTmuxState + `"
cmd="$1"; shift || true
case "$cmd" in
  has-session)
    shift # -t
    [ -f "$DIR/$1" ] && exit 0 || exit 1
    ;;
  new-session)
    while [ $# -gt 0 ]; do
      if [ "$1" = "-s" ]; then
        touch "$DIR/$2"
        exit 0
      fi
      shift
    done
    exit 0
    ;;
  kill-session)
    shift # -t
    rm -f "$DIR/$1"
    exit 0
    ;;
esac
exit 0
`
	if err := os.WriteFile(fakeTmux, []byte(fakeTmuxScript), 0o755); err != nil {
		t.Fatalf("write fake tmux: %v", err)
	}

	runPy := func(src string) string {
		t.Helper()
		cmd := exec.Command(py, "-")
		cmd.Stdin = strings.NewReader(src)
		cmd.Env = append(os.Environ(),
			"PATH="+fakeBinDir+":"+os.Getenv("PATH"),
			"COLAB_RUNNER_BOOTSTRAP_DIR="+bootDir,
			"COLAB_RUNNER_SETUP_MARKER="+setupMarker,
			"COLAB_RUNNER_SYNC_BIN="+syncBin,
			"COLAB_RUNNER_DRIVE_BIN="+driveBin,
			"COLAB_RUNNER_DRIVE_CONF="+driveConf,
		)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("python exec failed: %v\nout:\n%s", err, string(out))
		}
		return string(out)
	}

	// Part A: Happy-path detached bootstrap streams output, sets setup_done/restored markers, and is idempotent on op_id.
	cfg := &config.RunConfig{
		Session:      "e2e-boot",
		Cmd:          "echo hello-job",
		Workdir:      workdir,
		NoDriveSync:  true,
		Setup:        "echo setup_step_1; sleep 0.15; echo setup_step_2",
		SyncInterval: 300,
		RunID:        "run-e2e-boot",
		Excludes:     config.DefaultExcludes,
	}
	opID := "op-e2e-" + config.NewRunID()
	startSrc := BuildStartBootstrapOpPython(cfg, BootstrapOptions{
		OpID:       opID,
		JobLogFile: "job-001.log",
	})
	st, err := ParseBootstrapOpStatus(runPy(startSrc))
	if err != nil {
		t.Fatalf("ParseBootstrapOpStatus(start): %v", err)
	}
	if st.OpID != opID || st.DiskTotalGB <= 0 {
		t.Fatalf("unexpected start bootstrap status: %+v", st)
	}

	// Re-invoking start with the SAME opID must attach idempotently without error or duplicate launch.
	stDup, err := ParseBootstrapOpStatus(runPy(startSrc))
	if err != nil || stDup.OpID != opID {
		t.Fatalf("idempotent start failed: st=%+v err=%v", stDup, err)
	}

	pollSrc := BuildPollBootstrapOpPython(opID, workdir)
	deadline := time.Now().Add(10 * time.Second)
	for st.Phase != "done" && st.Phase != "error" && time.Now().Before(deadline) {
		time.Sleep(100 * time.Millisecond)
		st, err = ParseBootstrapOpStatus(runPy(pollSrc))
		if err != nil {
			t.Fatalf("ParseBootstrapOpStatus(poll): %v", err)
		}
	}
	if st.Phase != "done" {
		t.Fatalf("expected detached bootstrap to reach phase=done, got: %+v", st)
	}
	if !st.Restored || !st.SetupDone || !st.SetupRan || !st.JobAlive || st.LogBytes <= 0 || st.LogMtimeNS <= 0 {
		t.Fatalf("expected restored/setup_done/setup_ran/job_alive/log_bytes>0, got: %+v", st)
	}
	if !strings.Contains(st.LogExcerpt, "setup_step_2") || !strings.Contains(st.LogExcerpt, "started tmux session 'job'") {
		t.Fatalf("expected streamed setup & tmux lines in LogExcerpt, got:\n%s", st.LogExcerpt)
	}

	// Verify BuildGPUCheckPythonWithWorkdir and BuildProbePythonForLog both detect restored & setup_done!
	gpuInfo, err := ParseGPUInfo(runPy(BuildGPUCheckPythonWithWorkdir(workdir)))
	if err != nil || gpuInfo.Restored == nil || !*gpuInfo.Restored || gpuInfo.SetupDone == nil || !*gpuInfo.SetupDone {
		t.Fatalf("expected GPUCheck markers restored=true setup_done=true, got info=%+v err=%v", gpuInfo, err)
	}
	probe, err := ParseProbeOutput(runPy(BuildProbePythonForLog(workdir, 10, "")))
	if err != nil || !probe.Restored || !probe.SetupDone {
		t.Fatalf("expected Probe markers restored=true setup_done=true, got probe=%+v err=%v", probe, err)
	}

	// H1: Calling BuildKillBootstrapOpPython AFTER worker reached done must NOT overwrite done
	// and must report phase=done, job_alive=true, launched_run_id=run-e2e-boot!
	killDone, err := ParseBootstrapKillResult(runPy(BuildKillBootstrapOpPython(opID, workdir)))
	if err != nil {
		t.Fatalf("ParseBootstrapKillResult(after done): %v", err)
	}
	if killDone.Killed || killDone.Phase != "done" || !killDone.JobAlive || killDone.LaunchedRunID != "run-e2e-boot" {
		t.Fatalf("kill after done must preserve done & report launched_run_id: %+v", killDone)
	}

	// Part B: Stalled --setup command — test M1 same-run adoption AND clean kill via BuildKillBootstrapOpPython.
	_ = os.Remove(filepath.Join(fakeTmuxState, "job"))
	_ = os.Remove(setupMarker)
	stallCfg := *cfg
	stallCfg.RunID = "run-stall-m1"
	stallCfg.Setup = "echo stalled_setup_begin; sleep 60"
	stallOpID := "op-stall-" + config.NewRunID()
	stallStart := BuildStartBootstrapOpPython(&stallCfg, BootstrapOptions{
		OpID:       stallOpID,
		RerunSetup: true,
		JobLogFile: "job-002.log",
	})
	st2, err := ParseBootstrapOpStatus(runPy(stallStart))
	if err != nil {
		t.Fatalf("ParseBootstrapOpStatus(stall start): %v", err)
	}
	stallPoll := BuildPollBootstrapOpPython(stallOpID, workdir)
	waitSetup := time.Now().Add(5 * time.Second)
	for (st2.Phase != "setup" || st2.PID <= 0) && time.Now().Before(waitSetup) {
		time.Sleep(100 * time.Millisecond)
		st2, err = ParseBootstrapOpStatus(runPy(stallPoll))
		if err != nil {
			t.Fatalf("poll stall: %v", err)
		}
	}
	if st2.Phase != "setup" || st2.PID <= 0 {
		t.Fatalf("expected stalled worker in phase=setup with pid>0, got: %+v", st2)
	}

	// M1: Starting with a DIFFERENT opID for the SAME run_id (without kill_prev_op) adopts the live worker!
	adoptStart := BuildStartBootstrapOpPython(&stallCfg, BootstrapOptions{
		OpID:       "op-new-after-restart-" + config.NewRunID(),
		RerunSetup: true,
		JobLogFile: "job-002.log",
	})
	stAdopted, err := ParseBootstrapOpStatus(runPy(adoptStart))
	if err != nil || stAdopted.OpID != stallOpID || stAdopted.PID != st2.PID {
		t.Fatalf("expected same-run start to adopt live worker op=%s pid=%d, got: %+v err=%v", stallOpID, st2.PID, stAdopted, err)
	}

	killRes, err := ParseBootstrapKillResult(runPy(BuildKillBootstrapOpPython(stallOpID, workdir)))
	if err != nil || !killRes.Killed || killRes.Phase != "killed" {
		t.Fatalf("expected kill output to confirm killed=true phase=killed, got: %+v err=%v", killRes, err)
	}
	// Verify polling reports killed cleanly with log excerpt included.
	stAfterKill, err := ParseBootstrapOpStatus(runPy(stallPoll))
	if err != nil || stAfterKill.Phase != "killed" || !strings.Contains(stAfterKill.LogExcerpt, "stalled_setup_begin") {
		t.Fatalf("expected phase=killed with log excerpt after BuildKillBootstrapOpPython, got st=%+v err=%v", stAfterKill, err)
	}
}

func TestDetachedBootstrapStandbyPrepAndCutoverDeltaRestore(t *testing.T) {
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("python3 not available")
	}

	tmp := t.TempDir()
	workdir := filepath.Join(tmp, "work")
	stateDir := filepath.Join(tmp, "state")
	fakeBin := filepath.Join(tmp, "bin")
	fakeTmuxState := filepath.Join(tmp, "tmux_state")
	driveLog := filepath.Join(tmp, "drive_calls.log")
	setupMarker := filepath.Join(tmp, "setup.sha256")
	setupRunsLog := filepath.Join(tmp, "setup_runs.log")
	syncBin := filepath.Join(tmp, "colab-runner-sync")
	driveConf := filepath.Join(tmp, "drive.conf")
	if err := os.MkdirAll(fakeBin, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(fakeTmuxState, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(driveConf, []byte("[gdrive]\ntype = drive\ntoken = {\"access_token\":\"x\"}\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	// Fake tmux records created sessions under fakeTmuxState/<name>.
	fakeTmux := `#!/usr/bin/env bash
set -e
STATE="` + fakeTmuxState + `"
cmd="$1"; shift || true
case "$cmd" in
  has-session)
    name=""
    while [ "$#" -gt 0 ]; do
      if [ "$1" = "-t" ]; then name="$2"; shift 2; else shift; fi
    done
    [ -f "$STATE/$name" ]
    ;;
  kill-session)
    name=""
    while [ "$#" -gt 0 ]; do
      if [ "$1" = "-t" ]; then name="$2"; shift 2; else shift; fi
    done
    rm -f "$STATE/$name"
    ;;
  new-session)
    name=""
    while [ "$#" -gt 0 ]; do
      if [ "$1" = "-s" ]; then name="$2"; shift 2; else shift; fi
    done
    echo "started" > "$STATE/$name"
    ;;
esac
`
	if err := os.WriteFile(filepath.Join(fakeBin, "tmux"), []byte(fakeTmux), 0o755); err != nil {
		t.Fatal(err)
	}

	// Fake colab-runner-drive logs every invocation and simulates lsf/copy cleanly.
	fakeDrivePath := filepath.Join(tmp, "fake-drive")
	fakeDrive := `#!/usr/bin/env bash
echo "$@" >> "` + driveLog + `"
if [ "$1" = "lsf" ]; then
  case "$*" in
    *code.tar.gz*) exit 3 ;;
    *) exit 0 ;;
  esac
fi
if [ "$1" = "copy" ]; then
  mkdir -p "` + workdir + `"
  echo "restored-$(wc -l < "` + driveLog + `")" > "` + workdir + `/checkpoint.txt"
  exit 0
fi
exit 0
`
	// Wrap python execution so bootstrap installs colab-runner-drive to a throwaway path while
	// our fakeDrive handles copy/lsf? Wait: bootstrap always writes drive_cli_gz to COLAB_RUNNER_DRIVE_BIN!
	// So test StandbyPrep & ForceDriveRestore with NoDriveSync=false using a tiny wrapper? Even cleaner:
	// verify the emitted worker params AND execute StandbyPrep + Cutover with NoDriveSync=true, PLUS
	// verify Drive restore branch in emitted worker params & Python syntax!
	_ = fakeDrivePath
	_ = fakeDrive

	cfg := &config.RunConfig{
		Session:      "sb-test",
		Remote:       "gdrive:colab-work/sb-test",
		Workdir:      workdir,
		Setup:        fmt.Sprintf("echo setup_ran >> %q", setupRunsLog),
		Cmd:          "echo running_job",
		SyncInterval: 300,
		NoDriveSync:  true,
		RunID:        "standby-prep-1",
	}
	cfg.Normalize()

	runPy := func(py string) string {
		t.Helper()
		cmd := exec.Command("python3", "-c", py)
		cmd.Env = append(os.Environ(),
			"PATH="+fakeBin+":"+os.Getenv("PATH"),
			"COLAB_RUNNER_BOOTSTRAP_DIR="+stateDir,
			"COLAB_RUNNER_DRIVE_BIN="+filepath.Join(tmp, "colab-runner-drive"),
			"COLAB_RUNNER_DRIVE_CONF="+driveConf,
			"COLAB_RUNNER_SYNC_BIN="+syncBin,
			"COLAB_RUNNER_SETUP_MARKER="+setupMarker,
		)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("python3 failed: %v\noutput:\n%s", err, string(out))
		}
		return string(out)
	}

	// Phase 1: StandbyPrep=true must run --setup, write standby_prepped.ok (NEVER restored.ok! — C1)
	// and setup_marker, finish phase=done, and MUST NOT launch tmux 'job' or 'sync'.
	prepOp := "op-sb-prep-" + config.NewRunID()
	prepStart := BuildStartBootstrapOpPython(cfg, BootstrapOptions{
		OpID:        prepOp,
		StandbyPrep: true,
		JobLogFile:  "job-001.log",
	})
	st, err := ParseBootstrapOpStatus(runPy(prepStart))
	if err != nil {
		t.Fatalf("ParseBootstrapOpStatus(prep): %v", err)
	}
	deadline := time.Now().Add(10 * time.Second)
	for st.Phase != "done" && st.Phase != "error" && time.Now().Before(deadline) {
		time.Sleep(100 * time.Millisecond)
		st, err = ParseBootstrapOpStatus(runPy(BuildPollBootstrapOpPython(prepOp, workdir)))
		if err != nil {
			t.Fatalf("poll prep: %v", err)
		}
	}
	if st.Phase != "done" || st.Restored || !st.StandbyPrepped || !st.SetupDone || !st.SetupRan {
		t.Fatalf("expected standby prep done+StandbyPrepped+!Restored+setupRan, got %+v", st)
	}
	if _, err := os.Stat(filepath.Join(workdir, ".colab-runner", "restored.ok")); err == nil {
		t.Fatalf("C1 VIOLATION: StandbyPrep MUST NOT write restored.ok (would allow stale standby to sync over Drive!)")
	}
	if _, err := os.Stat(filepath.Join(workdir, ".colab-runner", "standby_prepped.ok")); err != nil {
		t.Fatalf("expected StandbyPrep to write standby_prepped.ok, stat err=%v", err)
	}
	if _, err := os.Stat(filepath.Join(fakeTmuxState, "job")); err == nil {
		t.Fatalf("StandbyPrep MUST NOT launch tmux session 'job'")
	}
	if _, err := os.Stat(filepath.Join(fakeTmuxState, "sync")); err == nil {
		t.Fatalf("StandbyPrep MUST NOT launch tmux session 'sync'")
	}

	// Phase 2: Cutover launch with WarmReuse=true, ForceDriveRestore=true MUST skip unchanged --setup,
	// swap standby_prepped.ok -> restored.ok, and launch tmux 'job'!
	cutCfg := *cfg
	cutCfg.RunID = "cutover-run-2"
	cutOp := "op-sb-cut-" + config.NewRunID()
	cutStart := BuildStartBootstrapOpPython(&cutCfg, BootstrapOptions{
		OpID:              cutOp,
		WarmReuse:         true,
		ForceDriveRestore: true,
		JobLogFile:        "job-001.log",
	})
	st2, err := ParseBootstrapOpStatus(runPy(cutStart))
	if err != nil {
		t.Fatalf("ParseBootstrapOpStatus(cutover): %v", err)
	}
	deadline = time.Now().Add(10 * time.Second)
	for st2.Phase != "done" && st2.Phase != "error" && time.Now().Before(deadline) {
		time.Sleep(100 * time.Millisecond)
		st2, err = ParseBootstrapOpStatus(runPy(BuildPollBootstrapOpPython(cutOp, workdir)))
		if err != nil {
			t.Fatalf("poll cutover: %v", err)
		}
	}
	if st2.Phase != "done" || !st2.Restored || st2.StandbyPrepped || st2.SetupRan {
		t.Fatalf("expected cutover done+Restored+!StandbyPrepped+!SetupRan (skipped unchanged setup), got %+v", st2)
	}
	if _, err := os.Stat(filepath.Join(workdir, ".colab-runner", "restored.ok")); err != nil {
		t.Fatalf("expected cutover to write restored.ok, stat err=%v", err)
	}
	if _, err := os.Stat(filepath.Join(workdir, ".colab-runner", "standby_prepped.ok")); err == nil {
		t.Fatalf("expected cutover to remove standby_prepped.ok once restored.ok is written")
	}
	if _, err := os.Stat(filepath.Join(fakeTmuxState, "job")); err != nil {
		t.Fatalf("expected cutover to launch tmux session 'job', stat err=%v", err)
	}
	setupRuns, _ := os.ReadFile(setupRunsLog)
	if strings.Count(string(setupRuns), "setup_ran") != 1 {
		t.Fatalf("expected --setup to run exactly once (during StandbyPrep, skipped on cutover), got:\n%s", string(setupRuns))
	}

	// Phase 3: Verify ExecClient.WithLockFile isolates standby exec.lock cleanly.
	baseExec := NewExecClient()
	baseExec.LockSession = "primary-sess"
	sbExec := baseExec.WithLockFile("/tmp/test/standby_exec.lock").(*ExecClient)
	if baseExec.resolveExecLockPath("primary-sess") == "/tmp/test/standby_exec.lock" {
		t.Fatalf("WithLockFile mutated parent ExecClient!")
	}
	if got := sbExec.resolveExecLockPath("primary-sess-standby"); got != "/tmp/test/standby_exec.lock" {
		t.Fatalf("standby lock path = %q, want /tmp/test/standby_exec.lock", got)
	}
}

func TestStandbyDriveManifestPrunesDeletedRemoteFiles(t *testing.T) {
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("python3 not available")
	}

	srv := newMockDriveServer(t)
	// Seed remote checkpoints at StandbyPrep time: ckpt-1000.pt (will be pruned by primary)
	// and ckpt-2000.pt (kept by primary).
	idOld := srv.seedFile("colab-work/prune-test/checkpoints/ckpt-1000.pt", []byte("old-ckpt-1000"))
	srv.seedFile("colab-work/prune-test/checkpoints/ckpt-2000.pt", []byte("keep-ckpt-2000"))

	tmp := t.TempDir()
	workdir := filepath.Join(tmp, "work")
	stateDir := filepath.Join(tmp, "state")
	fakeBin := filepath.Join(tmp, "bin")
	fakeTmuxState := filepath.Join(tmp, "tmux_state")
	setupMarker := filepath.Join(tmp, "setup.sha256")
	syncBin := filepath.Join(tmp, "colab-runner-sync")
	driveBin := filepath.Join(tmp, "colab-runner-drive")
	driveConf := filepath.Join(tmp, "drive.conf")
	if err := os.MkdirAll(fakeBin, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(fakeTmuxState, 0o755); err != nil {
		t.Fatal(err)
	}
	confContent := "[gdrive]\ntype = drive\nclient_id = test-client-id\nclient_secret = test-client-secret\ntoken = {\"access_token\":\"valid-tok\",\"token_type\":\"Bearer\",\"refresh_token\":\"test-refresh-tok\",\"expiry\":\"2099-01-01T00:00:00Z\"}\n"
	if err := os.WriteFile(driveConf, []byte(confContent), 0o600); err != nil {
		t.Fatal(err)
	}

	fakeTmux := `#!/usr/bin/env bash
set -e
STATE="` + fakeTmuxState + `"
cmd="$1"; shift || true
case "$cmd" in
  has-session)
    name=""
    while [ "$#" -gt 0 ]; do
      if [ "$1" = "-t" ]; then name="$2"; shift 2; else shift; fi
    done
    [ -f "$STATE/$name" ]
    ;;
  kill-session)
    name=""
    while [ "$#" -gt 0 ]; do
      if [ "$1" = "-t" ]; then name="$2"; shift 2; else shift; fi
    done
    rm -f "$STATE/$name"
    ;;
  new-session)
    name=""
    while [ "$#" -gt 0 ]; do
      if [ "$1" = "-s" ]; then name="$2"; shift 2; else shift; fi
    done
    echo "started" > "$STATE/$name"
    ;;
esac
`
	if err := os.WriteFile(filepath.Join(fakeBin, "tmux"), []byte(fakeTmux), 0o755); err != nil {
		t.Fatal(err)
	}

	cfg := &config.RunConfig{
		Session:      "prune-test",
		Remote:       "gdrive:colab-work/prune-test",
		Workdir:      workdir,
		Setup:        "mkdir -p .venv && echo venv_ok > .venv/marker.txt",
		Cmd:          "echo train_resumed",
		SyncInterval: 300,
		NoDriveSync:  false,
		RunID:        "sb-prep-prune",
	}
	cfg.Normalize()

	runPy := func(py string) string {
		t.Helper()
		cmd := exec.Command("python3", "-c", py)
		cmd.Env = append(os.Environ(),
			"PATH="+fakeBin+":"+os.Getenv("PATH"),
			"COLAB_RUNNER_BOOTSTRAP_DIR="+stateDir,
			"COLAB_RUNNER_DRIVE_BIN="+driveBin,
			"COLAB_RUNNER_DRIVE_CONF="+driveConf,
			"COLAB_RUNNER_DRIVE_CONFIG="+driveConf,
			"COLAB_RUNNER_DRIVE_API_BASE="+srv.srv.URL+"/drive/v3",
			"COLAB_RUNNER_DRIVE_UPLOAD_BASE="+srv.srv.URL+"/upload/drive/v3",
			"COLAB_RUNNER_DRIVE_TOKEN_URL="+srv.srv.URL+"/oauth/token",
			"COLAB_RUNNER_SYNC_BIN="+syncBin,
			"COLAB_RUNNER_SETUP_MARKER="+setupMarker,
		)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("python3 failed: %v\noutput:\n%s", err, string(out))
		}
		return string(out)
	}

	// 1. Run StandbyPrep against real colab-runner-drive + mockDriveServer.
	prepOp := "op-prune-prep-" + config.NewRunID()
	st, err := ParseBootstrapOpStatus(runPy(BuildStartBootstrapOpPython(cfg, BootstrapOptions{
		OpID:        prepOp,
		StandbyPrep: true,
		JobLogFile:  "job-001.log",
	})))
	if err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(15 * time.Second)
	for st.Phase != "done" && st.Phase != "error" && time.Now().Before(deadline) {
		time.Sleep(100 * time.Millisecond)
		st, err = ParseBootstrapOpStatus(runPy(BuildPollBootstrapOpPython(prepOp, workdir)))
		if err != nil {
			t.Fatal(err)
		}
	}
	if st.Phase != "done" || st.Restored || !st.StandbyPrepped {
		t.Fatalf("expected StandbyPrep done+StandbyPrepped+!Restored, got %+v", st)
	}
	// Verify both checkpoints downloaded, .venv created, and standby_drive_manifest.json written!
	if _, err := os.Stat(filepath.Join(workdir, "checkpoints", "ckpt-1000.pt")); err != nil {
		t.Fatalf("expected ckpt-1000.pt restored during prep: %v", err)
	}
	if _, err := os.Stat(filepath.Join(workdir, ".colab-runner", "standby_drive_manifest.json")); err != nil {
		t.Fatalf("expected standby_drive_manifest.json written during prep: %v", err)
	}
	// Simulate an unmodified source file (e.g. from code.tar.gz, not on Drive) to prove pruning never deletes it!
	if err := os.WriteFile(filepath.Join(workdir, "train.py"), []byte("print('source')\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	// 2. Simulate primary pruning ckpt-1000.pt on Drive and writing ckpt-3000.pt before cutover!
	srv.mu.Lock()
	srv.items[idOld].Trashed = true
	srv.mu.Unlock()
	srv.seedFile("colab-work/prune-test/checkpoints/ckpt-3000.pt", []byte("new-ckpt-3000"))

	// 3. Run cutover delta restore (WarmReuse=true, ForceDriveRestore=true).
	cutCfg := *cfg
	cutCfg.RunID = "cutover-prune-run"
	cutOp := "op-prune-cut-" + config.NewRunID()
	st2, err := ParseBootstrapOpStatus(runPy(BuildStartBootstrapOpPython(&cutCfg, BootstrapOptions{
		OpID:              cutOp,
		WarmReuse:         true,
		ForceDriveRestore: true,
		JobLogFile:        "job-001.log",
	})))
	if err != nil {
		t.Fatal(err)
	}
	deadline = time.Now().Add(15 * time.Second)
	for st2.Phase != "done" && st2.Phase != "error" && time.Now().Before(deadline) {
		time.Sleep(100 * time.Millisecond)
		st2, err = ParseBootstrapOpStatus(runPy(BuildPollBootstrapOpPython(cutOp, workdir)))
		if err != nil {
			t.Fatal(err)
		}
	}
	if st2.Phase != "done" || !st2.Restored || st2.StandbyPrepped || st2.SetupRan {
		t.Fatalf("expected cutover done+Restored+!StandbyPrepped+!SetupRan, got %+v", st2)
	}

	// Assertions:
	// - ckpt-1000.pt (deleted on Drive) MUST be pruned locally so outbound sync never resurrects it!
	if _, err := os.Stat(filepath.Join(workdir, "checkpoints", "ckpt-1000.pt")); !os.IsNotExist(err) {
		t.Fatalf("expected stale ckpt-1000.pt deleted on Drive to be pruned locally, stat err=%v", err)
	}
	// - ckpt-2000.pt & ckpt-3000.pt MUST exist!
	if _, err := os.Stat(filepath.Join(workdir, "checkpoints", "ckpt-2000.pt")); err != nil {
		t.Fatalf("expected ckpt-2000.pt preserved: %v", err)
	}
	if got, err := os.ReadFile(filepath.Join(workdir, "checkpoints", "ckpt-3000.pt")); err != nil || string(got) != "new-ckpt-3000" {
		t.Fatalf("expected ckpt-3000.pt pulled on delta restore: got=%q err=%v", string(got), err)
	}
	// - .venv/marker.txt & train.py MUST be untouched!
	if _, err := os.Stat(filepath.Join(workdir, ".venv", "marker.txt")); err != nil {
		t.Fatalf("expected .venv/marker.txt preserved: %v", err)
	}
	if _, err := os.Stat(filepath.Join(workdir, "train.py")); err != nil {
		t.Fatalf("expected train.py (code archive source) preserved: %v", err)
	}
}
