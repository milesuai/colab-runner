package watchdog

import (
	"bytes"
	"context"
	"encoding/json"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/milesuai/colab-runner/internal/colab"
	"github.com/milesuai/colab-runner/internal/config"
	"github.com/milesuai/colab-runner/internal/notify"
)

type fakeClient struct {
	mu               sync.Mutex
	newCalls         int
	newGPUs          []string
	newResults       []colab.CmdResult
	stopCalls        int
	stopJobOnlyCalls int
	bootstrapScripts []string
	uploadCalls      int
	existsQueue      []struct{ exists, uncertain bool }
	execHandlers     []func(code string) colab.CmdResult
	execIdx          int
}

func (f *fakeClient) NewSession(_ context.Context, _, gpu, _ string, _ bool) colab.CmdResult {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.newCalls++
	f.newGPUs = append(f.newGPUs, gpu)
	if len(f.newResults) > 0 {
		res := f.newResults[0]
		f.newResults = f.newResults[1:]
		return res
	}
	return colab.CmdResult{ExitCode: 0, Stdout: "Session READY."}
}

func (f *fakeClient) StopSession(_ context.Context, _ string) colab.CmdResult {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.stopCalls++
	return colab.CmdResult{ExitCode: 0, Stdout: "Session terminated."}
}

func (f *fakeClient) StatusRaw(_ context.Context, _ string) colab.CmdResult {
	return colab.CmdResult{ExitCode: 0}
}

func (f *fakeClient) UsageRaw(_ context.Context) colab.CmdResult {
	return colab.CmdResult{ExitCode: 0, Stdout: "Current balance: 2500.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n"}
}

func (f *fakeClient) SessionExists(_ context.Context, _ string) (bool, bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if len(f.existsQueue) == 0 {
		return false, false
	}
	v := f.existsQueue[0]
	f.existsQueue = f.existsQueue[1:]
	return v.exists, v.uncertain
}

func (f *fakeClient) Upload(_ context.Context, _, _, _ string) colab.CmdResult {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.uploadCalls++
	return colab.CmdResult{ExitCode: 0}
}

func (f *fakeClient) ExecPython(_ context.Context, _, code string, _ int) colab.CmdResult {
	f.mu.Lock()
	defer f.mu.Unlock()
	if strings.Contains(code, "BOOTSTRAP_OK") {
		f.bootstrapScripts = append(f.bootstrapScripts, code)
		return colab.CmdResult{ExitCode: 0, Stdout: "[bootstrap] started tmux session 'job'.\nBOOTSTRAP_OK\n"}
	}
	if strings.Contains(code, "JOB_STOP_OK") {
		f.stopJobOnlyCalls++
		return colab.CmdResult{ExitCode: 0, Stdout: "JOB_STOP_OK\n"}
	}
	if strings.Contains(code, "SHUTDOWN_OK") {
		return colab.CmdResult{ExitCode: 0, Stdout: "SHUTDOWN_OK\n"}
	}
	if strings.Contains(code, "COLAB_RUNNER_GPU=") && f.execIdx < len(f.execHandlers) {
		h := f.execHandlers[f.execIdx]
		f.execIdx++
		return h(code)
	}
	if strings.Contains(code, "COLAB_RUNNER_GPU=") {
		return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA L4","vram_mib":23034}` + "\n"}
	}
	if f.execIdx < len(f.execHandlers) {
		h := f.execHandlers[f.execIdx]
		f.execIdx++
		return h(code)
	}
	return colab.CmdResult{ExitCode: 1, Stderr: "unexpected exec"}
}

func (f *fakeClient) SSHInteractive(_, _, _ string) error { return nil }

func (f *fakeClient) RcloneSeedLocal(_ context.Context, _, _, _ string, _ []string) colab.CmdResult {
	return colab.CmdResult{ExitCode: 0}
}

func (f *fakeClient) RcloneCopyFile(_ context.Context, _, _, _ string) colab.CmdResult {
	return colab.CmdResult{ExitCode: 0}
}

func (f *fakeClient) RclonePull(_ context.Context, _, _, _ string, _ bool) error {
	return nil
}

func (f *fakeClient) RcloneList(_ context.Context, _, _ string) colab.CmdResult {
	return colab.CmdResult{ExitCode: 0}
}

func probeOK(p colab.ProbeResult) colab.CmdResult {
	b, _ := json.Marshal(p)
	return colab.CmdResult{ExitCode: 0, Stdout: "COLAB_RUNNER_PROBE=" + string(b) + "\n"}
}

func intPtr(v int) *int { return &v }

func makeTestWatchdog(t *testing.T, client *fakeClient, mutate func(*config.RunConfig)) (*Watchdog, *[]string, *bytes.Buffer) {
	t.Helper()
	tmp := t.TempDir()
	store, err := config.NewSessionStore("testjob", tmp)
	if err != nil {
		t.Fatalf("NewSessionStore: %v", err)
	}
	cfg := &config.RunConfig{
		Session:           "testjob",
		Cmd:               "python work.py",
		RunID:             "run-001",
		NoDriveSync:       true,
		PollInterval:      1,
		HeartbeatInterval: 1,
		FailureThreshold:  2,
		MaxRestarts:       3,
		MacOSNotify:       true,
		SSHKey:            filepath.Join(tmp, "colab_ed25519"),
	}
	if mutate != nil {
		mutate(cfg)
	}
	cfg.Normalize()

	var alerts []string
	n := notify.New(cfg.Session, true, "", "")
	n.OsascriptFn = func(script string) error {
		alerts = append(alerts, script)
		return nil
	}
	var logBuf bytes.Buffer
	wd := New(cfg, store, client, n, &logBuf)
	wd.SleepFn = func(_ context.Context, _ time.Duration) bool { return true }
	return wd, &alerts, &logBuf
}

func TestWatchdogDisconnectAutoResumeAndComplete(t *testing.T) {
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{false, false}, // initial ProvisionAndLaunch
			{false, false}, // SessionExists check after 2 probe failures -> VM really died!
			{false, false}, // ProvisionAndLaunch during recovery
		},
		execHandlers: []func(string) colab.CmdResult{
			// 1st probe: alive
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: true, SyncAlive: true, Restored: true, LogTail: "step 1"})
			},
			// 2nd & 3rd probes: VM died!
			func(string) colab.CmdResult { return colab.CmdResult{ExitCode: 1, Stderr: "connection refused"} },
			func(string) colab.CmdResult { return colab.CmdResult{ExitCode: 1, Stderr: "session not found"} },
			// After auto-resume -> 4th probe: finished cleanly with exit_code 0
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(0), LogTail: "all done"})
			},
		},
	}

	wd, alerts, _ := makeTestWatchdog(t, client, nil)
	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected clean completion after auto-resume, got rc=%d err=%v", rc, err)
	}
	if client.newCalls != 2 {
		t.Fatalf("expected 2 colab new calls (initial + recovery), got %d", client.newCalls)
	}
	if client.stopCalls != 1 {
		t.Fatalf("expected 1 auto-stop call on completion, got %d", client.stopCalls)
	}

	st, _ := wd.Store.LoadState()
	if st.Status != "completed" || st.Restarts != 1 {
		t.Fatalf("unexpected final state: %+v", st)
	}

	joined := strings.Join(*alerts, "\n")
	for _, expect := range []string{"Started", "VM Disconnected — Auto-Resuming", "Auto-Resumed", "Completed"} {
		if !strings.Contains(joined, expect) {
			t.Fatalf("expected notification %q in alerts:\n%s", expect, joined)
		}
	}
}

func TestWatchdogToleratesTransientBlipWhenSessionAlive(t *testing.T) {
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{false, false}, // initial boot
			{true, false},  // VM is STILL alive on backend during blip!
		},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult { return colab.CmdResult{ExitCode: 1, Stderr: "temporary timeout"} },
			func(string) colab.CmdResult { return colab.CmdResult{ExitCode: 1, Stderr: "temporary timeout"} },
			// Recovers on 3rd probe without reprovisioning!
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}

	wd, _, _ := makeTestWatchdog(t, client, nil)
	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected rc=0 err=nil, got rc=%d err=%v", rc, err)
	}
	if client.newCalls != 1 {
		t.Fatalf("should NOT reprovision on transient blip while VM alive; newCalls=%d", client.newCalls)
	}
}

func TestWatchdogStopsOnNonZeroExitByDefault(t *testing.T) {
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(42), LogTail: "ValueError"})
			},
		},
	}
	wd, alerts, _ := makeTestWatchdog(t, client, nil)
	rc, err := wd.Run(context.Background())
	if err != nil || rc != 42 {
		t.Fatalf("expected rc=42 err=nil, got rc=%d err=%v", rc, err)
	}
	if client.stopCalls != 1 {
		t.Fatalf("expected VM stopped on failure to protect CUs, stopCalls=%d", client.stopCalls)
	}
	if !strings.Contains(strings.Join(*alerts, "\n"), "Job Failed") {
		t.Fatalf("expected Job Failed notification, got %v", *alerts)
	}
}

func TestWatchdogMaxRestartsExceeded(t *testing.T) {
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{false, false}, // initial boot
			{false, false}, // VM dead check -> max restarts 0 -> fail immediately
		},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult { return colab.CmdResult{ExitCode: 1, Stderr: "dead"} },
			func(string) colab.CmdResult { return colab.CmdResult{ExitCode: 1, Stderr: "dead"} },
		},
	}
	wd, alerts, _ := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.MaxRestarts = 0
	})
	rc, err := wd.Run(context.Background())
	if err == nil || rc == 0 {
		t.Fatalf("expected error on max restarts exceeded, got rc=%d err=%v", rc, err)
	}
	if !strings.Contains(strings.Join(*alerts, "\n"), "Max Restarts Exceeded") {
		t.Fatalf("expected Max Restarts Exceeded alert, got %v", *alerts)
	}
}

func TestGracefulStopFlushesAndTerminates(t *testing.T) {
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{true, false}},
	}
	tmp := t.TempDir()
	store, _ := config.NewSessionStore("stopme", tmp)
	var alerts []string
	n := notify.New("stopme", true, "", "")
	n.OsascriptFn = func(s string) error { alerts = append(alerts, s); return nil }

	var out bytes.Buffer
	if err := GracefulStop(context.Background(), "stopme", store, client, n, true, &out); err != nil {
		t.Fatalf("GracefulStop: %v", err)
	}
	if client.stopCalls != 1 {
		t.Fatalf("expected 1 stop call, got %d", client.stopCalls)
	}
	st, _ := store.LoadState()
	if st.Status != "stopped" {
		t.Fatalf("expected stopped state, got %q", st.Status)
	}
	if !strings.Contains(strings.Join(alerts, "\n"), "Stopped Manually") {
		t.Fatalf("expected Stopped Manually alert, got %v", alerts)
	}
}

func TestGPUAcquisitionRetryAndFallbackOrder(t *testing.T) {
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		newResults: []colab.CmdResult{
			{ExitCode: 1, Stderr: "HTTP 400: GPU A100 currently unavailable"},
			{ExitCode: 1, Stderr: "HTTP 400: GPU L4 currently unavailable"},
			{ExitCode: 1, Stderr: "HTTP 400: GPU A100 currently unavailable"},
			{ExitCode: 0, Stdout: "Session READY."}, // L4 succeeds on round 2!
		},
	}
	wd, alerts, _ := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.GPU = "A100,L4"
		c.AcquireRetries = 3
		c.AcquireInterval = 1
	})
	if err := wd.ProvisionAndLaunch(context.Background(), false); err != nil {
		t.Fatalf("ProvisionAndLaunch: %v", err)
	}
	wantGPUs := []string{"A100", "L4", "A100", "L4"}
	if strings.Join(client.newGPUs, ",") != strings.Join(wantGPUs, ",") {
		t.Fatalf("gpu probe order=%v, want %v", client.newGPUs, wantGPUs)
	}
	if !strings.Contains(strings.Join(*alerts, "\n"), "Waiting for Colab GPU Capacity") {
		t.Fatalf("expected capacity wait notification, got %v", *alerts)
	}
}

func TestGPUAcquisitionFailsFastOnPermanentError(t *testing.T) {
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		newResults: []colab.CmdResult{
			{ExitCode: 2, Stderr: "Invalid value for --gpu: RTX9999"},
		},
	}
	wd, _, _ := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.GPU = "RTX9999"
		c.AcquireRetries = 5
		c.AcquireInterval = 1
	})
	err := wd.ProvisionAndLaunch(context.Background(), false)
	if err == nil || !strings.Contains(err.Error(), "permanent provisioning error") {
		t.Fatalf("expected permanent error fail-fast, got: %v", err)
	}
	if client.newCalls != 1 {
		t.Fatalf("should not retry permanent errors; newCalls=%d", client.newCalls)
	}
}

func TestGPUAcquisitionRejectsSmallVRAMAndRetries(t *testing.T) {
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		execHandlers: []func(string) colab.CmdResult{
			// Attempt 1: Colab gave us a 40GB A100 when we need >=70GB!
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA A100-SXM4-40GB","vram_mib":40960}` + "\n"}
			},
			// Attempt 2: Colab gave us an 80GB A100 -> accept!
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA A100-SXM4-80GB","vram_mib":81920}` + "\n"}
			},
		},
	}
	wd, _, _ := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.GPU = "A100"
		c.MinVRAMGB = 70
		c.AcquireRetries = 3
		c.AcquireInterval = 1
	})
	if err := wd.ProvisionAndLaunch(context.Background(), false); err != nil {
		t.Fatalf("ProvisionAndLaunch: %v", err)
	}
	if client.newCalls != 2 || client.stopCalls != 1 {
		t.Fatalf("expected 2 newCalls and 1 stopCall (rejecting 40GB A100), got new=%d stop=%d", client.newCalls, client.stopCalls)
	}
}

func TestWatchdogWarmIdleHeartbeatsThenAutoStopsOnTTL(t *testing.T) {
	now := time.Date(2026, 11, 30, 12, 0, 0, 0, time.UTC)
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		execHandlers: []func(string) colab.CmdResult{
			// Job 1 completes cleanly -> enters 30m idle hold
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(0), LogTail: "done"})
			},
			// Heartbeat while idle (10m elapsed)
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, SyncAlive: true, Restored: true})
			},
		},
	}

	wd, alerts, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.IdleTimeoutSec = 1800 // 30m
	})
	wd.NowFn = func() time.Time { return now }
	ticks := 0
	wd.SleepFn = func(_ context.Context, _ time.Duration) bool {
		ticks++
		if ticks == 2 {
			now = now.Add(10 * time.Minute) // still within 30m -> heartbeat fires
		} else if ticks >= 3 {
			now = now.Add(25 * time.Minute) // past 30m -> idle TTL expires
		}
		return true
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected clean idle auto-stop, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if client.newCalls != 1 || client.stopCalls != 1 {
		t.Fatalf("expected 1 VM acquire and 1 auto-stop on TTL expiry, got new=%d stop=%d", client.newCalls, client.stopCalls)
	}
	st, _ := wd.Store.LoadState()
	if st.Status != "stopped" || st.VMState != "stopped" || st.CURate != "0.00/hr" {
		t.Fatalf("unexpected final state after idle stop: %+v", st)
	}
	if !strings.Contains(logBuf.String(), "idle heartbeat ok") {
		t.Fatalf("expected idle heartbeat log entry, got:\n%s", logBuf.String())
	}
	joined := strings.Join(*alerts, "\n")
	for _, expect := range []string{"Completed — Holding VM Idle", "Idle Hold Ended — VM Stopped"} {
		if !strings.Contains(joined, expect) {
			t.Fatalf("expected alert %q in:\n%s", expect, joined)
		}
	}
}

func TestWatchdogSequentialQueueReusesSameVM(t *testing.T) {
	var wd *Watchdog
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		execHandlers: []func(string) colab.CmdResult{
			// Job 1 completes cleanly -> pops Job 2 from queue on SAME VM
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(0), LogTail: "job1 done"})
			},
			// Job 2 completes cleanly -> no more queued jobs -> auto-stop VM
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: wd.Cfg.RunID, ExitCode: intPtr(0), LogTail: "job2 done"})
			},
		},
	}

	var logBuf *bytes.Buffer
	wd, _, logBuf = makeTestWatchdog(t, client, nil)
	if _, err := wd.Store.EnqueueJob(config.JobSpec{ID: "q-stage2", Name: "train-teacher", Cmd: "python train.py"}); err != nil {
		t.Fatalf("EnqueueJob: %v", err)
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected rc=0 err=nil, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if client.newCalls != 1 {
		t.Fatalf("expected queue to reuse same VM (newCalls=1), got %d", client.newCalls)
	}
	if client.stopCalls != 1 {
		t.Fatalf("expected single stop after queue drained, got %d", client.stopCalls)
	}
	if len(client.bootstrapScripts) != 2 {
		t.Fatalf("expected 2 bootstrap launches (job1 + warm job2), got %d", len(client.bootstrapScripts))
	}
	if !strings.Contains(client.bootstrapScripts[1], `\"warm_reuse\":true`) {
		t.Fatalf("expected job2 bootstrap to set warm_reuse=true")
	}
	st, _ := wd.Store.LoadState()
	if len(st.JobHistory) != 2 || st.JobHistory[0].LogFile != "job-001.log" || st.JobHistory[1].LogFile != "job-002.log" {
		t.Fatalf("expected 2 separated per-job logs in history, got: %+v", st.JobHistory)
	}
}

func TestWatchdogFailStopQueuePausesAndCapsIdleAt15m(t *testing.T) {
	now := time.Date(2026, 11, 30, 12, 0, 0, 0, time.UTC)
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		execHandlers: []func(string) colab.CmdResult{
			// Job 1 fails with exit code 2
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(2), LogTail: "OOM"})
			},
		},
	}

	wd, _, _ := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.IdleTimeoutSec = 3600 // 60m configured -> MUST cap to 15m (900s) on failure
	})
	_, _ = wd.Store.EnqueueJob(config.JobSpec{ID: "q-next", Cmd: "python downstream.py"})
	wd.NowFn = func() time.Time { return now }
	ticks := 0
	wd.SleepFn = func(_ context.Context, _ time.Duration) bool {
		ticks++
		if ticks == 2 {
			// Verify idle TTL was capped to 15m (900s) and queue was paused before expiring
			st, _ := wd.Store.LoadState()
			if st.VMState != "idle" || st.IdleTimeoutSec != 900 || !st.QueuePaused {
				t.Errorf("expected idle capped at 900s with paused queue, got vm=%s ttl=%d paused=%v", st.VMState, st.IdleTimeoutSec, st.QueuePaused)
			}
			now = now.Add(16 * time.Minute)
		}
		return true
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 2 {
		t.Fatalf("expected rc=2 err=nil, got rc=%d err=%v", rc, err)
	}
	if len(client.bootstrapScripts) != 1 {
		t.Fatalf("downstream queued job must NOT run after fail-stop; bootstraps=%d", len(client.bootstrapScripts))
	}
	q, _ := wd.Store.LoadQueue()
	if !q.Paused || len(q.Jobs) != 1 {
		t.Fatalf("expected queue paused with 1 remaining job, got %+v", q)
	}
}

func TestWatchdogContinueOnErrorAdvancesQueue(t *testing.T) {
	var wd *Watchdog
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(1)})
			},
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: wd.Cfg.RunID, ExitCode: intPtr(0)})
			},
		},
	}

	wd, _, _ = makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.ContinueOnError = true
	})
	_, _ = wd.Store.EnqueueJob(config.JobSpec{ID: "q-2", Cmd: "python bench2.py"})

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected job2 to run and succeed under --continue-on-error, got rc=%d err=%v", rc, err)
	}
	if len(client.bootstrapScripts) != 2 {
		t.Fatalf("expected 2 bootstraps, got %d", len(client.bootstrapScripts))
	}
}

func TestWatchdogMidFlightReplaceKeepsSameVM(t *testing.T) {
	var wd *Watchdog
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		execHandlers: []func(string) colab.CmdResult{
			// Poll 1: job 1 running -> inject mid-flight replace command
			func(string) colab.CmdResult {
				_ = wd.Store.WriteCommand(&config.ControlCommand{
					ID:     "cmd-rep-1",
					Action: config.ActionReplace,
					Job:    &config.JobSpec{ID: "j-6p", Name: "bench-6p", Cmd: "python bench.py --cap 6"},
				})
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: true, SyncAlive: true, Restored: true})
			},
			// Poll 2: replaced job completes cleanly
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: wd.Cfg.RunID, ExitCode: intPtr(0)})
			},
		},
	}

	wd, _, _ = makeTestWatchdog(t, client, nil)
	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected clean completion after replace, got rc=%d err=%v", rc, err)
	}
	if client.newCalls != 1 {
		t.Fatalf("replace must reuse existing VM (newCalls=1), got %d", client.newCalls)
	}
	if client.stopJobOnlyCalls != 1 {
		t.Fatalf("expected 1 BuildStopJobOnlyPython call, got %d", client.stopJobOnlyCalls)
	}
	ack, ok, err := wd.Store.ReadAck("cmd-rep-1")
	if err != nil || !ok || !ack.OK {
		t.Fatalf("expected OK ack for replace, got ack=%+v ok=%v err=%v", ack, ok, err)
	}
	st, _ := wd.Store.LoadState()
	if len(st.JobHistory) != 2 || st.JobHistory[0].Status != "replaced" || st.JobHistory[1].Status != "completed" {
		t.Fatalf("unexpected job history after replace: %+v", st.JobHistory)
	}
}

func TestWatchdogCancelEntersIdleAndHoldReleaseStops(t *testing.T) {
	var wd *Watchdog
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		execHandlers: []func(string) colab.CmdResult{
			// Poll 1: running -> inject cancel (keeps VM warm)
			func(string) colab.CmdResult {
				_ = wd.Store.WriteCommand(&config.ControlCommand{
					ID:     "cmd-cancel",
					Action: config.ActionCancel,
				})
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: true, SyncAlive: true, Restored: true})
			},
			// Poll 2: now idle -> inject hold --release (idle_timeout=0) to tear down cleanly
			func(string) colab.CmdResult {
				zero := 0
				_ = wd.Store.WriteCommand(&config.ControlCommand{
					ID:             "cmd-release",
					Action:         config.ActionHold,
					IdleTimeoutSec: &zero,
				})
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, SyncAlive: true, Restored: true})
			},
		},
	}

	wd, _, _ = makeTestWatchdog(t, client, nil)
	_, _ = wd.Store.EnqueueJob(config.JobSpec{ID: "q-wait", Cmd: "echo waiting"})
	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected clean exit after cancel+release, got rc=%d err=%v", rc, err)
	}
	if client.stopJobOnlyCalls != 1 || client.stopCalls != 1 {
		t.Fatalf("expected 1 job-only stop and 1 VM stop, got jobOnly=%d vmStop=%d", client.stopJobOnlyCalls, client.stopCalls)
	}
	ackCancel, ok, _ := wd.Store.ReadAck("cmd-cancel")
	if !ok || !ackCancel.OK || ackCancel.VMState != "idle" {
		t.Fatalf("expected cancel ack entering idle, got %+v ok=%v", ackCancel, ok)
	}
	ackRel, ok, _ := wd.Store.ReadAck("cmd-release")
	if !ok || !ackRel.OK || ackRel.VMState != "stopping" {
		t.Fatalf("expected release ack stopping, got %+v ok=%v", ackRel, ok)
	}
	q, _ := wd.Store.LoadQueue()
	if !q.Paused {
		t.Fatalf("expected pending queue paused after manual cancel")
	}
}

func TestAttachLiveVMFailsFastOnVRAMShortfallWithoutTeardown(t *testing.T) {
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{true, false}},
		execHandlers: []func(string) colab.CmdResult{
			// Existing live VM is 40GB A100
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA A100-SXM4-40GB","vram_mib":40960}` + "\n"}
			},
		},
	}
	wd, _, _ := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.GPU = "G4,A100"
		c.MinVRAMGB = 70
		c.Reprovision = false
	})

	err := wd.ProvisionAndLaunch(context.Background(), false)
	if err == nil || !strings.Contains(err.Error(), "refusing to tear down live VM without --reprovision") {
		t.Fatalf("expected fail-fast error protecting live VM, got: %v", err)
	}
	if client.stopCalls != 0 || client.newCalls != 0 {
		t.Fatalf("must NOT stop or reprovision live VM without --reprovision; stop=%d new=%d", client.stopCalls, client.newCalls)
	}
}

func TestIdleVMPreemptedDoesNotReprovision(t *testing.T) {
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{false, false}, // initial acquire
			{false, false}, // SessionExists check while idle -> VM gone!
		},
		execHandlers: []func(string) colab.CmdResult{
			// Job finishes -> enters idle
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
			// Two probe failures while idle
			func(string) colab.CmdResult { return colab.CmdResult{ExitCode: 1, Stderr: "not found"} },
			func(string) colab.CmdResult { return colab.CmdResult{ExitCode: 1, Stderr: "not found"} },
		},
	}

	wd, _, _ := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.IdleTimeoutSec = 1800
	})
	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected clean exit when idle VM preempted, got rc=%d err=%v", rc, err)
	}
	if client.newCalls != 1 {
		t.Fatalf("must NOT reprovision a new VM just to sit idle; newCalls=%d", client.newCalls)
	}
}

func TestGracefulStopClearsPendingQueue(t *testing.T) {
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{true, false}},
	}
	tmp := t.TempDir()
	store, _ := config.NewSessionStore("stopq", tmp)
	_, _ = store.EnqueueJob(config.JobSpec{ID: "q-1", Cmd: "echo 1"})
	_, _ = store.EnqueueJob(config.JobSpec{ID: "q-2", Cmd: "echo 2"})

	var out bytes.Buffer
	if err := GracefulStop(context.Background(), "stopq", store, client, nil, true, &out); err != nil {
		t.Fatalf("GracefulStop: %v", err)
	}
	q, _ := store.LoadQueue()
	if len(q.Jobs) != 0 {
		t.Fatalf("expected GracefulStop to clear pending queue, got %d remaining", len(q.Jobs))
	}
	if !strings.Contains(out.String(), "Cleared 2 pending queued job(s)") {
		t.Fatalf("expected queue clear notice in output:\n%s", out.String())
	}
}

func TestWatchdogReplaceRejectsInsufficientVRAMWithoutStoppingCurrentJob(t *testing.T) {
	var wd *Watchdog
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		execHandlers: []func(string) colab.CmdResult{
			// Initial acquire GPU check -> 40GB A100
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA A100-SXM4-40GB","vram_mib":40960}` + "\n"}
			},
			// Poll 1: running -> inject incompatible replace demanding 70GB VRAM
			func(string) colab.CmdResult {
				_ = wd.Store.WriteCommand(&config.ControlCommand{
					ID:     "cmd-bad-vram",
					Action: config.ActionReplace,
					Job:    &config.JobSpec{ID: "j-big", Cmd: "python big.py", MinVRAMGB: 70},
				})
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: true, SyncAlive: true, Restored: true})
			},
			// Poll 2: original job STILL runs and finishes cleanly
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}

	wd, _, _ = makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.GPU = "A100"
		c.MinVRAMGB = 36
	})
	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected original job to finish unaffected, got rc=%d err=%v", rc, err)
	}
	if client.stopJobOnlyCalls != 0 {
		t.Fatalf("incompatible replace must NOT stop running job; stopJobOnlyCalls=%d", client.stopJobOnlyCalls)
	}
	ack, ok, _ := wd.Store.ReadAck("cmd-bad-vram")
	if !ok || ack.OK || !strings.Contains(ack.Error, "below required --min-vram-gb 70.0") {
		t.Fatalf("expected VRAM rejection ack, got %+v ok=%v", ack, ok)
	}
}
