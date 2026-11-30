package colab

import (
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
