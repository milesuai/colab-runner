package colab

import (
	"os/exec"
	"strings"
	"testing"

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
	for _, must := range []string{"restored.ok", "flock -w 300", "rclone sync", "--drive-chunk-size 128M", "--local-no-check-updated", ".colabignore"} {
		if !strings.Contains(script, must) {
			t.Fatalf("sync helper missing %q", must)
		}
	}
}

func TestJobWrapperTrapsTermAndSyncs(t *testing.T) {
	cfg := &config.RunConfig{Session: "s1", Cmd: `for i in 1 2; do echo "$i $(hostname)"; done`, RunID: "run42"}
	cfg.Normalize()
	script := BuildJobWrapperScript(cfg)
	for _, must := range []string{"trap cleanup_trap TERM INT", "/usr/local/bin/colab-runner-sync", "run42", "status.json", `setsid bash -l "$USER_CMD"`} {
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
			"bootstrap":     boot,
			"probe":         BuildProbePythonForLog(cfg.Workdir, 20, "job-002.log"),
			"list_logs":     BuildListLogsPython(cfg.Workdir),
			"restart_sync":  BuildRestartSyncLoopPython(cfg.Workdir),
			"manual_sync":   BuildManualSyncPython(),
			"shutdown":      BuildGracefulShutdownPython(true),
			"stop_job_only": BuildStopJobOnlyPython(true),
			"gpu_check":     BuildGPUCheckPython(),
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
