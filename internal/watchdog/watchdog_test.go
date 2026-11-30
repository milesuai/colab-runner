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
	mu           sync.Mutex
	newCalls     int
	newGPUs      []string
	newResults   []colab.CmdResult
	stopCalls    int
	uploadCalls  int
	existsQueue  []struct{ exists, uncertain bool }
	execHandlers []func(code string) colab.CmdResult
	execIdx      int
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
		return colab.CmdResult{ExitCode: 0, Stdout: "[bootstrap] started tmux session 'job'.\nBOOTSTRAP_OK\n"}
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
