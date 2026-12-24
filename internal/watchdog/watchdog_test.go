package watchdog

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"os"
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
	mu                  sync.Mutex
	newCalls            int
	newGPUs             []string
	newHighMems         []bool
	newResults          []colab.CmdResult
	newSessionFn        func(ctx context.Context, session, gpu, tpu string, highMem bool) colab.CmdResult
	gpuCheckFn          func(session string) colab.CmdResult
	stopCalls           int
	stoppedSessions     []string
	stopJobOnlyCalls    int
	startStopScripts    []string
	pollStopCalls       int
	stopOpHandlers      []func(code string) colab.CmdResult
	stopOpIdx           int
	bootstrapScripts    []string
	bootstrapSessions   []string
	bootstrapOpHandlers []func(code string) colab.CmdResult
	bootstrapOpIdx      int
	pollBootstrapCalls  int
	killBootstrapCalls  int
	killBootstrapFn     func(code string) colab.CmdResult
	restartKernelCalls  int
	restartKernelFn     func(session string) colab.CmdResult
	probeSessions       []string
	uploadCalls         int
	uploadFn            func(session, localPath, remotePath string) colab.CmdResult
	existsQueue         []struct{ exists, uncertain bool }
	existsFn            func(session string) (bool, bool)
	execHandlers        []func(code string) colab.CmdResult
	execIdx             int
	sessionsFn          func(ctx context.Context) colab.CmdResult
	usageFn             func(ctx context.Context) colab.CmdResult
	sessionsOutput      string
	usageOutput         string
	rcloneSeedRemotes   []string
	rcloneCopyDests     []string
	rcloneCopyConfs     []string
	accountClients      map[string]*fakeClient
}

func (f *fakeClient) ForAccount(acct colab.AccountConfig) colab.Client {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.accountClients != nil {
		if c, ok := f.accountClients[acct.Name]; ok && c != nil {
			return c
		}
	}
	return f
}

func (f *fakeClient) NewSession(ctx context.Context, session, gpu, tpu string, highMem bool) colab.CmdResult {
	f.mu.Lock()
	f.newCalls++
	f.newGPUs = append(f.newGPUs, gpu)
	f.newHighMems = append(f.newHighMems, highMem)
	fn := f.newSessionFn
	if fn != nil {
		f.mu.Unlock()
		return fn(ctx, session, gpu, tpu, highMem)
	}
	defer f.mu.Unlock()
	if len(f.newResults) > 0 {
		res := f.newResults[0]
		f.newResults = f.newResults[1:]
		return res
	}
	return colab.CmdResult{ExitCode: 0, Stdout: "Session READY."}
}

func (f *fakeClient) StopSession(_ context.Context, session string) colab.CmdResult {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.stopCalls++
	f.stoppedSessions = append(f.stoppedSessions, session)
	return colab.CmdResult{ExitCode: 0, Stdout: "Session terminated."}
}

func (f *fakeClient) StatusRaw(_ context.Context, _ string) colab.CmdResult {
	return colab.CmdResult{ExitCode: 0}
}

func (f *fakeClient) SessionsRaw(ctx context.Context) colab.CmdResult {
	f.mu.Lock()
	fn := f.sessionsFn
	out := f.sessionsOutput
	f.mu.Unlock()
	if fn != nil {
		return fn(ctx)
	}
	return colab.CmdResult{ExitCode: 0, Stdout: out}
}

func (f *fakeClient) UsageRaw(ctx context.Context) colab.CmdResult {
	f.mu.Lock()
	fn := f.usageFn
	out := f.usageOutput
	f.mu.Unlock()
	if fn != nil {
		return fn(ctx)
	}
	if out != "" {
		return colab.CmdResult{ExitCode: 0, Stdout: out}
	}
	return colab.CmdResult{ExitCode: 0, Stdout: "Current balance: 2500.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n"}
}

func (f *fakeClient) SessionExists(_ context.Context, session string) (bool, bool) {
	f.mu.Lock()
	if len(f.existsQueue) > 0 {
		v := f.existsQueue[0]
		f.existsQueue = f.existsQueue[1:]
		f.mu.Unlock()
		return v.exists, v.uncertain
	}
	fn := f.existsFn
	f.mu.Unlock()
	if fn != nil {
		return fn(session)
	}
	return false, false
}

func (f *fakeClient) Upload(_ context.Context, session, localPath, remotePath string) colab.CmdResult {
	f.mu.Lock()
	f.uploadCalls++
	fn := f.uploadFn
	f.mu.Unlock()
	if fn != nil {
		return fn(session, localPath, remotePath)
	}
	return colab.CmdResult{ExitCode: 0}
}

func (f *fakeClient) ExecPython(_ context.Context, session, code string, _ int) colab.CmdResult {
	f.mu.Lock()
	defer f.mu.Unlock()
	if strings.Contains(code, "BOOTSTRAP_OK") {
		f.bootstrapScripts = append(f.bootstrapScripts, code)
		f.bootstrapSessions = append(f.bootstrapSessions, session)
		return colab.CmdResult{ExitCode: 0, Stdout: "[bootstrap] started tmux session 'job'.\nBOOTSTRAP_OK\n"}
	}
	if strings.Contains(code, "COLAB_RUNNER_BOOTSTRAP_KILL=") {
		f.killBootstrapCalls++
		if f.killBootstrapFn != nil {
			return f.killBootstrapFn(code)
		}
		return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_BOOTSTRAP_KILL={"killed":true,"pid":4242,"pgid":4242,"phase":"killed"}` + "\n"}
	}
	if strings.Contains(code, "COLAB_RUNNER_BOOTSTRAP=") {
		isStart := strings.Contains(code, "worker_b64")
		if isStart {
			f.bootstrapScripts = append(f.bootstrapScripts, code)
			f.bootstrapSessions = append(f.bootstrapSessions, session)
		} else {
			f.pollBootstrapCalls++
		}
		if f.bootstrapOpIdx < len(f.bootstrapOpHandlers) {
			h := f.bootstrapOpHandlers[f.bootstrapOpIdx]
			f.bootstrapOpIdx++
			return h(code)
		}
		return bootstrapOpOK(colab.BootstrapOpStatus{
			Phase:     "done",
			JobAlive:  true,
			SyncAlive: true,
			Restored:  true,
			SetupDone: true,
			LogTail:   "[bootstrap] started tmux session 'job'.",
		})
	}
	if strings.Contains(code, "JOB_STOP_OK") {
		f.stopJobOnlyCalls++
		return colab.CmdResult{ExitCode: 0, Stdout: "JOB_STOP_OK\n"}
	}
	if strings.Contains(code, "SHUTDOWN_OK") {
		return colab.CmdResult{ExitCode: 0, Stdout: "SHUTDOWN_OK\n"}
	}
	if strings.Contains(code, "COLAB_RUNNER_STOP=") {
		isStart := strings.Contains(code, "worker_b64")
		if isStart {
			f.startStopScripts = append(f.startStopScripts, code)
			if strings.Contains(code, `\"stop_job\":true`) && strings.Contains(code, `\"stop_sync_loop\":false`) {
				f.stopJobOnlyCalls++
			}
		} else {
			f.pollStopCalls++
		}
		if f.stopOpIdx < len(f.stopOpHandlers) {
			h := f.stopOpHandlers[f.stopOpIdx]
			f.stopOpIdx++
			return h(code)
		}
		return stopOpOK(colab.StopOpStatus{Phase: "done", JobAlive: false, SyncAlive: true})
	}
	if strings.Contains(code, "COLAB_RUNNER_GPU=") && f.gpuCheckFn != nil {
		return f.gpuCheckFn(session)
	}
	if strings.Contains(code, "COLAB_RUNNER_GPU=") && f.execIdx < len(f.execHandlers) {
		h := f.execHandlers[f.execIdx]
		f.execIdx++
		return h(code)
	}
	if strings.Contains(code, "COLAB_RUNNER_GPU=") {
		return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA L4","vram_mib":23034}` + "\n"}
	}
	f.probeSessions = append(f.probeSessions, session)
	if f.execIdx < len(f.execHandlers) {
		h := f.execHandlers[f.execIdx]
		f.execIdx++
		return h(code)
	}
	return colab.CmdResult{ExitCode: 1, Stderr: "unexpected exec"}
}

func (f *fakeClient) RestartKernel(_ context.Context, session string) colab.CmdResult {
	f.mu.Lock()
	f.restartKernelCalls++
	fn := f.restartKernelFn
	f.mu.Unlock()
	if fn != nil {
		return fn(session)
	}
	return colab.CmdResult{ExitCode: 0, Stdout: "Kernel restarted."}
}

func (f *fakeClient) SSHInteractive(_, _, _ string) error { return nil }

func (f *fakeClient) RcloneSeedLocal(_ context.Context, _, _, remote string, _ []string) colab.CmdResult {
	f.mu.Lock()
	f.rcloneSeedRemotes = append(f.rcloneSeedRemotes, remote)
	f.mu.Unlock()
	return colab.CmdResult{ExitCode: 0}
}

func (f *fakeClient) RcloneCopyFile(_ context.Context, _, dst, rcloneConf string) colab.CmdResult {
	f.mu.Lock()
	f.rcloneCopyDests = append(f.rcloneCopyDests, dst)
	f.rcloneCopyConfs = append(f.rcloneCopyConfs, rcloneConf)
	f.mu.Unlock()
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

func stopOpOK(s colab.StopOpStatus) colab.CmdResult {
	b, _ := json.Marshal(s)
	return colab.CmdResult{ExitCode: 0, Stdout: "COLAB_RUNNER_STOP=" + string(b) + "\n"}
}

func bootstrapOpOK(s colab.BootstrapOpStatus) colab.CmdResult {
	b, _ := json.Marshal(s)
	return colab.CmdResult{ExitCode: 0, Stdout: "COLAB_RUNNER_BOOTSTRAP=" + string(b) + "\n"}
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

func TestWatchdogFailStopQueuePausesAndHonorsConfiguredIdleTimeout(t *testing.T) {
	now := time.Date(2026, 11, 30, 12, 0, 0, 0, time.UTC)
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		execHandlers: []func(string) colab.CmdResult{
			// Job 1 fails with exit code 2
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(2), LogTail: "OOM"})
			},
			// Heartbeat while idle after 20m (must STILL be alive — NOT prematurely stopped at 15m!)
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, SyncAlive: true, Restored: true})
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.IdleTimeoutSec = 3600 // 60m configured -> MUST honor full 60m (3600s) on failure
	})
	_, _ = wd.Store.EnqueueJob(config.JobSpec{ID: "q-next", Cmd: "python downstream.py"})
	wd.NowFn = func() time.Time { return now }
	ticks := 0
	wd.SleepFn = func(_ context.Context, _ time.Duration) bool {
		ticks++
		switch ticks {
		case 2:
			// Verify full 60m (3600s) idle TTL was honored and queue was paused.
			st, _ := wd.Store.LoadState()
			if st.VMState != "idle" || st.IdleTimeoutSec != 3600 || !st.QueuePaused {
				t.Errorf("expected idle honored at 3600s with paused queue, got vm=%s ttl=%d paused=%v", st.VMState, st.IdleTimeoutSec, st.QueuePaused)
			}
			// Advance 20m: must NOT stop the VM!
			now = now.Add(20 * time.Minute)
		case 3:
			if client.stopCalls != 0 {
				t.Errorf("VM must still be held warm at 20m (<60m configured); stopCalls=%d", client.stopCalls)
			}
			// Now advance past the full 60m TTL.
			now = now.Add(45 * time.Minute)
		}
		return true
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 2 {
		t.Fatalf("expected rc=2 err=nil, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if len(client.bootstrapScripts) != 1 {
		t.Fatalf("downstream queued job must NOT run after fail-stop; bootstraps=%d", len(client.bootstrapScripts))
	}
	if strings.Contains(logBuf.String(), "capped 15m") {
		t.Fatalf("must not silently cap post-failure idle at 15m:\n%s", logBuf.String())
	}
	q, _ := wd.Store.LoadQueue()
	if !q.Paused || len(q.Jobs) != 1 {
		t.Fatalf("expected queue paused with 1 remaining job, got %+v", q)
	}
}

func TestWatchdogFailStopHonorsLongIdle10hAndAllowsHotReplace(t *testing.T) {
	now := time.Date(2026, 12, 10, 5, 30, 0, 0, time.UTC)
	var wd *Watchdog
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		execHandlers: []func(string) colab.CmdResult{
			// Job 1 hits transient CUDA OOM (exit 1)
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(1), LogTail: "torch.OutOfMemoryError"})
			},
			// Still alive in warm idle 4 hours later -> user hot-replaces on the same GPU VM!
			func(string) colab.CmdResult {
				_ = wd.Store.WriteCommand(&config.ControlCommand{
					ID:     "cmd-fix-oom",
					Action: config.ActionReplace,
					Job:    &config.JobSpec{ID: "j-fix", Cmd: "python train.py --batch-size 4"},
				})
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, SyncAlive: true, Restored: true})
			},
			// Fixed replacement job completes cleanly!
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: wd.Cfg.RunID, ExitCode: intPtr(0)})
			},
		},
	}

	var logBuf *bytes.Buffer
	wd, _, logBuf = makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.IdleTimeoutSec = 10 * 3600 // 10h via --allow-long-idle
		c.AllowLongIdle = true
	})
	_, _ = wd.Store.EnqueueJob(config.JobSpec{ID: "q-stage2", Cmd: "python stage2.py"})
	wd.NowFn = func() time.Time { return now }
	ticks := 0
	wd.SleepFn = func(_ context.Context, _ time.Duration) bool {
		ticks++
		switch ticks {
		case 2:
			st, _ := wd.Store.LoadState()
			if st.VMState != "idle" || st.IdleTimeoutSec != 36000 || !st.QueuePaused {
				t.Errorf("expected 10h (36000s) idle hold with paused queue after OOM, got vm=%s ttl=%d paused=%v", st.VMState, st.IdleTimeoutSec, st.QueuePaused)
			}
			// Simulate 4 hours passing overnight (far beyond old 15m cap, well within 10h).
			now = now.Add(4 * time.Hour)
		case 5:
			// After replacement job finishes cleanly, expire the 10h idle hold.
			now = now.Add(11 * time.Hour)
		}
		return true
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected clean hot-replace recovery during 10h post-failure idle hold, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if client.newCalls != 1 {
		t.Fatalf("expected zero reprovisions (same warm VM reused after 4h); newCalls=%d", client.newCalls)
	}
	if len(client.bootstrapScripts) != 2 {
		t.Fatalf("expected 2 bootstraps (initial OOM job + hot-replaced fix); got %d", len(client.bootstrapScripts))
	}
	ack, ok, _ := wd.Store.ReadAck("cmd-fix-oom")
	if !ok || !ack.OK || ack.JobID != "j-fix" {
		t.Fatalf("expected OK replace ack after 4h post-failure idle hold, got ack=%+v ok=%v", ack, ok)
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

func TestWatchdogReplaceSlowSyncNeverFalseCrashesOrRelaunchesOldJob(t *testing.T) {
	var wd *Watchdog
	sawPendingOnDisk := false

	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		stopOpHandlers: []func(string) colab.CmdResult{
			// StartStopOp: returns immediately in stopping_job phase (non-blocking!).
			func(code string) colab.CmdResult {
				st, _ := wd.Store.LoadState()
				if st.PendingTransition != nil && st.PendingTransition.Action == config.ActionReplace && st.VMState == "replacing" {
					sawPendingOnDisk = true
				}
				return stopOpOK(colab.StopOpStatus{Phase: "stopping_job", Detail: "sending SIGTERM", JobAlive: true, SyncAlive: true})
			},
			// Poll 1: old tmux job is ALREADY dead without status.json while rclone uploads 47 GB!
			func(string) colab.CmdResult {
				return stopOpOK(colab.StopOpStatus{Phase: "syncing", Detail: "running rclone", JobAlive: false, SyncAlive: true, LogTail: "Transferred: 12 GiB / 47 GiB"})
			},
			// Poll 2: transient websocket blip during sync — must NOT trip crash recovery!
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 1, Stderr: "RuntimeError: Connection was lost."}
			},
			// Poll 3: sync still running smoothly
			func(string) colab.CmdResult {
				return stopOpOK(colab.StopOpStatus{Phase: "syncing", JobAlive: false, SyncAlive: true, LogTail: "Transferred: 45 GiB / 47 GiB"})
			},
			// Poll 4: sync completes!
			func(string) colab.CmdResult {
				return stopOpOK(colab.StopOpStatus{Phase: "done", JobAlive: false, SyncAlive: true, LastSync: "2026-12-01T16:22:12Z"})
			},
		},
		execHandlers: []func(string) colab.CmdResult{
			// Poll 1: old job running -> inject mid-flight replace
			func(string) colab.CmdResult {
				_ = wd.Store.WriteCommand(&config.ControlCommand{
					ID:     "cmd-slow-rep",
					Action: config.ActionReplace,
					Job:    &config.JobSpec{ID: "j-337b130e", Name: "student-v3", Cmd: "python train_v3.py"},
				})
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: true, SyncAlive: true, Restored: true})
			},
			// Poll 2: new replacement job completes cleanly
			func(string) colab.CmdResult {
				if wd.Cfg.Cmd != "python train_v3.py" {
					t.Errorf("expected replacement job cmd, got old cmd %q", wd.Cfg.Cmd)
				}
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: wd.Cfg.RunID, ExitCode: intPtr(0)})
			},
		},
	}

	var alerts *[]string
	var logBuf *bytes.Buffer
	wd, alerts, logBuf = makeTestWatchdog(t, client, nil)
	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected clean completion after slow replace sync, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if !sawPendingOnDisk {
		t.Fatalf("expected PendingTransition to be persisted to state.json BEFORE remote stop")
	}
	if client.newCalls != 1 {
		t.Fatalf("must reuse same VM (newCalls=1), got %d", client.newCalls)
	}
	if client.pollStopCalls != 4 {
		t.Fatalf("expected 4 non-blocking stop/sync polls, got %d", client.pollStopCalls)
	}
	if len(client.bootstrapScripts) != 2 {
		t.Fatalf("expected exactly 2 bootstraps (old job + new replacement job, NEVER relaunching old), got %d", len(client.bootstrapScripts))
	}
	if strings.Contains(strings.Join(*alerts, "\n"), "Job Crashed") {
		t.Fatalf("must NEVER send false 'Job Crashed' alert during replace; alerts=%v", *alerts)
	}
	if strings.Contains(logBuf.String(), "unexpected crash") {
		t.Fatalf("must NEVER log 'unexpected crash' during replace; log:\n%s", logBuf.String())
	}
	st, _ := wd.Store.LoadState()
	if st.Restarts != 0 || st.PendingTransition != nil {
		t.Fatalf("expected restarts=0 and PendingTransition cleared, got %+v", st)
	}
	if len(st.JobHistory) != 2 || st.JobHistory[0].Status != "replaced" || st.JobHistory[1].ID != "j-337b130e" || st.JobHistory[1].Status != "completed" {
		t.Fatalf("unexpected job history: %+v", st.JobHistory)
	}
	ack, ok, _ := wd.Store.ReadAck("cmd-slow-rep")
	if !ok || !ack.OK || ack.JobID != "j-337b130e" {
		t.Fatalf("expected OK ack for j-337b130e, got ack=%+v ok=%v", ack, ok)
	}
}

func TestWatchdogReplaceSyncErrorNeverRelaunchesOldJob(t *testing.T) {
	var wd *Watchdog
	now := time.Date(2026, 12, 1, 9, 0, 0, 0, time.UTC)

	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		stopOpHandlers: []func(string) colab.CmdResult{
			// StartStopOp starts syncing
			func(string) colab.CmdResult {
				return stopOpOK(colab.StopOpStatus{Phase: "syncing", JobAlive: false, SyncAlive: true})
			},
			// Poll returns sync error AFTER old job was already stopped!
			func(string) colab.CmdResult {
				return stopOpOK(colab.StopOpStatus{Phase: "error", Error: "colab-runner-sync failed (rc=1): quota exceeded", ExitCode: 1, JobAlive: false, SyncAlive: true})
			},
		},
		execHandlers: []func(string) colab.CmdResult{
			// Poll 1: running -> inject replace
			func(string) colab.CmdResult {
				_ = wd.Store.WriteCommand(&config.ControlCommand{
					ID:     "cmd-sync-err",
					Action: config.ActionReplace,
					Job:    &config.JobSpec{ID: "j-next", Cmd: "python next.py"},
				})
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: true, SyncAlive: true, Restored: true})
			},
			// Poll 2 (now idle): verify VM stays warm in idle and never relaunches old job
			func(string) colab.CmdResult {
				now = now.Add(20 * time.Minute) // expire default 15m idle hold cleanly
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, SyncAlive: true, Restored: true})
			},
		},
	}

	var alerts *[]string
	var logBuf *bytes.Buffer
	wd, alerts, logBuf = makeTestWatchdog(t, client, nil)
	wd.NowFn = func() time.Time { return now }
	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected clean idle exit after sync failure, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if len(client.bootstrapScripts) != 1 {
		t.Fatalf("must NEVER relaunch old job after replace sync error; bootstraps=%d", len(client.bootstrapScripts))
	}
	if strings.Contains(strings.Join(*alerts, "\n"), "Job Crashed") {
		t.Fatalf("must NEVER send false 'Job Crashed' alert; alerts=%v", *alerts)
	}
	ack, ok, _ := wd.Store.ReadAck("cmd-sync-err")
	if !ok || ack.OK || !strings.Contains(ack.Error, "quota exceeded") || ack.VMState != "idle" {
		t.Fatalf("expected error ack holding VM idle, got ack=%+v ok=%v", ack, ok)
	}
}

func TestWatchdogReplaceSupersededByForceNoSync(t *testing.T) {
	var wd *Watchdog
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		stopOpHandlers: []func(string) colab.CmdResult{
			// Replace #1 enters slow syncing
			func(string) colab.CmdResult {
				return stopOpOK(colab.StopOpStatus{Phase: "syncing", JobAlive: false, SyncAlive: true})
			},
			// Poll for Replace #1 injects superseding Replace #2 with --no-sync --force
			func(string) colab.CmdResult {
				_ = wd.Store.WriteCommand(&config.ControlCommand{
					ID:     "cmd-rep-fast",
					Action: config.ActionReplace,
					NoSync: true,
					Force:  true,
					Job:    &config.JobSpec{ID: "j-fast", Cmd: "python fast_v2.py"},
				})
				return stopOpOK(colab.StopOpStatus{Phase: "syncing", JobAlive: false, SyncAlive: true})
			},
			// Replace #2 starts with kill_prev_op=true, do_sync=false, force=true -> done immediately!
			func(code string) colab.CmdResult {
				if !strings.Contains(code, `\"kill_prev_op\":true`) || !strings.Contains(code, `\"do_sync\":false`) || !strings.Contains(code, `\"force\":true`) {
					t.Errorf("expected kill_prev_op=true, do_sync=false, force=true in superseding start op, got: %s", code)
				}
				return stopOpOK(colab.StopOpStatus{Phase: "done", JobAlive: false, SyncAlive: true})
			},
		},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				_ = wd.Store.WriteCommand(&config.ControlCommand{
					ID:     "cmd-rep-slow",
					Action: config.ActionReplace,
					Job:    &config.JobSpec{ID: "j-slow", Cmd: "python slow.py"},
				})
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: true, SyncAlive: true, Restored: true})
			},
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: wd.Cfg.RunID, ExitCode: intPtr(0)})
			},
		},
	}

	wd, _, _ = makeTestWatchdog(t, client, nil)
	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected clean completion after superseding replace, got rc=%d err=%v", rc, err)
	}
	ackSlow, ok1, _ := wd.Store.ReadAck("cmd-rep-slow")
	if !ok1 || ackSlow.OK || !strings.Contains(ackSlow.Error, "superseded") {
		t.Fatalf("expected slow replace to be acked as superseded, got ack=%+v ok=%v", ackSlow, ok1)
	}
	ackFast, ok2, _ := wd.Store.ReadAck("cmd-rep-fast")
	if !ok2 || !ackFast.OK || ackFast.JobID != "j-fast" {
		t.Fatalf("expected fast replace ack OK, got ack=%+v ok=%v", ackFast, ok2)
	}
}

func TestWatchdogReplaceVMLostMidTransitionReprovisionsOntoNewJob(t *testing.T) {
	var wd *Watchdog
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{false, false}, // initial boot
			{false, false}, // SessionExists during stop poll failures -> VM gone!
			{false, false}, // ProvisionAndLaunch for replacement job
		},
		stopOpHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return stopOpOK(colab.StopOpStatus{Phase: "syncing", JobAlive: false, SyncAlive: true})
			},
			func(string) colab.CmdResult { return colab.CmdResult{ExitCode: 1, Stderr: "session not found"} },
			func(string) colab.CmdResult { return colab.CmdResult{ExitCode: 1, Stderr: "session not found"} },
		},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				_ = wd.Store.WriteCommand(&config.ControlCommand{
					ID:     "cmd-rep-lost",
					Action: config.ActionReplace,
					Job:    &config.JobSpec{ID: "j-target", Cmd: "python target_new.py"},
				})
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: true, SyncAlive: true, Restored: true})
			},
			func(string) colab.CmdResult {
				if wd.Cfg.Cmd != "python target_new.py" {
					t.Errorf("reprovisioned onto wrong cmd %q, want target_new.py", wd.Cfg.Cmd)
				}
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: wd.Cfg.RunID, ExitCode: intPtr(0)})
			},
		},
	}

	wd, _, _ = makeTestWatchdog(t, client, nil)
	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected clean reprovision onto target job, got rc=%d err=%v", rc, err)
	}
	if client.newCalls != 2 {
		t.Fatalf("expected 2 VM acquires (initial + recovery onto new job), got %d", client.newCalls)
	}
	ack, ok, _ := wd.Store.ReadAck("cmd-rep-lost")
	if !ok || !ack.OK || ack.JobID != "j-target" {
		t.Fatalf("expected OK ack for j-target after mid-replace reprovision, got ack=%+v ok=%v", ack, ok)
	}
}

func TestWatchdogPerJobExcludesAndNoDriveSyncScopedToJob(t *testing.T) {
	var wd *Watchdog
	tmpDir := t.TempDir()
	fakeRclone := filepath.Join(tmpDir, "rclone.conf")
	_ = os.WriteFile(fakeRclone, []byte("[gdrive]\ntype = drive\n"), 0o600)

	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: wd.Cfg.RunID, ExitCode: intPtr(0)})
			},
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: wd.Cfg.RunID, ExitCode: intPtr(0)})
			},
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: wd.Cfg.RunID, ExitCode: intPtr(0)})
			},
		},
	}

	wd, _, _ = makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.NoDriveSync = false
		c.RcloneConfig = fakeRclone
	})
	trueVal := true
	_, _ = wd.Store.EnqueueJob(config.JobSpec{ID: "q-ex", Cmd: "python job2.py", Excludes: []string{"**/optimizer.pt"}})
	_, _ = wd.Store.EnqueueJob(config.JobSpec{ID: "q-scratch", Cmd: "python job3.py", NoDriveSync: &trueVal})
	_, _ = wd.Store.EnqueueJob(config.JobSpec{ID: "q-normal", Cmd: "python job4.py"})

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected clean 4-job run, got rc=%d err=%v", rc, err)
	}
	if len(client.bootstrapScripts) != 4 {
		t.Fatalf("expected 4 bootstrap launches, got %d", len(client.bootstrapScripts))
	}

	decodeExcludes := func(boot string) string {
		marker := `\"excludes\":\"`
		idx := strings.Index(boot, marker)
		if idx < 0 {
			t.Fatalf("excludes field missing in bootstrap")
		}
		rest := boot[idx+len(marker):]
		end := strings.Index(rest, `\"`)
		b, err := base64.StdEncoding.DecodeString(rest[:end])
		if err != nil {
			t.Fatalf("decode excludes b64: %v", err)
		}
		return string(b)
	}

	if !strings.Contains(decodeExcludes(client.bootstrapScripts[1]), "**/optimizer.pt") {
		t.Fatalf("expected job2 bootstrap excludes to contain **/optimizer.pt")
	}
	if strings.Contains(decodeExcludes(client.bootstrapScripts[2]), "**/optimizer.pt") {
		t.Fatalf("job2's per-job exclude must NOT bleed into job3")
	}
	if !strings.Contains(client.bootstrapScripts[2], `\"no_drive_sync\":true`) {
		t.Fatalf("expected job3 bootstrap to enable per-job no_drive_sync=true")
	}
	if !strings.Contains(client.bootstrapScripts[3], `\"no_drive_sync\":false`) {
		t.Fatalf("expected job4 bootstrap to restore session baseline no_drive_sync=false")
	}
}

func TestWatchdogSavesCachedProbeAndLowDiskWarning(t *testing.T) {
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{
					Heartbeat:   true,
					JobAlive:    true,
					SyncAlive:   true,
					Restored:    true,
					LastSync:    "2026-12-01T16:00:00Z",
					LogFile:     "job-001.log",
					LogTail:     "step 1\nstep 2",
					DiskTotalGB: 235.7,
					DiskUsedGB:  228.5,
					DiskFreeGB:  7.2,
				})
			},
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{
					Heartbeat:   true,
					JobAlive:    false,
					Restored:    true,
					StatusRun:   "run-001",
					ExitCode:    intPtr(0),
					LogFile:     "job-001.log",
					LogTail:     "step 1\nstep 2\ndone",
					DiskTotalGB: 235.7,
					DiskUsedGB:  228.5,
					DiskFreeGB:  7.2,
				})
			},
		},
	}

	wd, alerts, logBuf := makeTestWatchdog(t, client, nil)
	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected rc=0 err=nil, got rc=%d err=%v", rc, err)
	}
	st, _ := wd.Store.LoadState()
	if st.DiskTotalGB != 235.7 || st.DiskFreeGB != 7.2 {
		t.Fatalf("expected disk metrics in state.json, got %+v", st)
	}
	cp, tail, err := wd.Store.LoadCachedProbe()
	if err != nil || cp.DiskFreeGB != 7.2 || !strings.Contains(tail, "done") {
		t.Fatalf("unexpected cached probe: cp=%+v tail=%q err=%v", cp, tail, err)
	}
	if !strings.Contains(logBuf.String(), "disk_free=7.2GiB") {
		t.Fatalf("expected disk_free in heartbeat log, got:\n%s", logBuf.String())
	}
	lowCount := strings.Count(strings.Join(*alerts, "\n"), "Low Remote Disk Space")
	if lowCount != 1 {
		t.Fatalf("expected exactly 1 throttled low-disk alert, got %d in %v", lowCount, *alerts)
	}
}

func TestWatchdogLocalNetworkOutagePausesWithoutReprovision(t *testing.T) {
	var wd *Watchdog
	sawOfflineState := false

	handlers := []func(string) colab.CmdResult{
		// Initial probe ok
		func(string) colab.CmdResult {
			return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: true, SyncAlive: true, Restored: true, LogTail: "step 84/150"})
		},
		// Wi-Fi drops: 1st error is socket drop, followed by 10 DNS offline failures!
		func(string) colab.CmdResult {
			return colab.CmdResult{ExitCode: 1, Stderr: "RuntimeError: Connection was lost."}
		},
	}
	for i := 0; i < 10; i++ {
		handlers = append(handlers, func(string) colab.CmdResult {
			st, _ := wd.Store.LoadState()
			if st != nil && st.Status == "network_offline" && st.VMState == "running" {
				sawOfflineState = true
			}
			return colab.CmdResult{ExitCode: 1, Stderr: `socket.gaierror: [Errno 8] nodename nor servname provided, or not known`}
		})
	}
	// Wi-Fi reconnects: live VM responds immediately and finishes!
	handlers = append(handlers,
		func(string) colab.CmdResult {
			st, _ := wd.Store.LoadState()
			if st != nil && st.Status == "network_offline" {
				sawOfflineState = true
			}
			return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: true, SyncAlive: true, Restored: true, LogTail: "step 120/150"})
		},
		func(string) colab.CmdResult {
			return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(0), LogTail: "done"})
		},
	)

	client := &fakeClient{
		existsQueue:  []struct{ exists, uncertain bool }{{false, false}},
		execHandlers: handlers,
	}

	var alerts *[]string
	var logBuf *bytes.Buffer
	wd, alerts, logBuf = makeTestWatchdog(t, client, nil)
	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected clean completion after local network outage, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if !sawOfflineState {
		t.Fatalf("expected state.json status=network_offline while preserving vm_state=running during outage")
	}
	if client.newCalls != 1 {
		t.Fatalf("must NEVER call colab new during local DNS outage; newCalls=%d", client.newCalls)
	}
	if strings.Contains(strings.Join(*alerts, "\n"), "Auto-Resuming") {
		t.Fatalf("must NEVER trigger VM Disconnected Auto-Resuming alert on local offline; alerts=%v", *alerts)
	}
	st, _ := wd.Store.LoadState()
	if st.Restarts != 0 || st.Status != "completed" {
		t.Fatalf("expected restarts=0 and completed status, got %+v", st)
	}
	if !strings.Contains(logBuf.String(), "network connectivity restored") {
		t.Fatalf("expected reconnect log line, got:\n%s", logBuf.String())
	}
}

func TestWatchdogUncertainSessionExistsPausesWithoutReprovision(t *testing.T) {
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{false, false}, // initial boot
			{false, true},  // API unreachable round 1
			{false, true},  // API unreachable round 2
			{false, true},  // API unreachable round 3
		},
		execHandlers: []func(string) colab.CmdResult{
			// 6 consecutive ambiguous probe timeouts while Colab API is unreachable (uncertain=true)
			func(string) colab.CmdResult { return colab.CmdResult{ExitCode: 1, Stderr: "read timed out"} },
			func(string) colab.CmdResult { return colab.CmdResult{ExitCode: 1, Stderr: "read timed out"} },
			func(string) colab.CmdResult { return colab.CmdResult{ExitCode: 1, Stderr: "read timed out"} },
			func(string) colab.CmdResult { return colab.CmdResult{ExitCode: 1, Stderr: "read timed out"} },
			func(string) colab.CmdResult { return colab.CmdResult{ExitCode: 1, Stderr: "read timed out"} },
			func(string) colab.CmdResult { return colab.CmdResult{ExitCode: 1, Stderr: "read timed out"} },
			// Connectivity returns -> existing VM finishes!
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, nil)
	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected clean completion once Colab API became reachable, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if client.newCalls != 1 {
		t.Fatalf("must NEVER reprovision while SessionExists is uncertain; newCalls=%d", client.newCalls)
	}
	st, _ := wd.Store.LoadState()
	if st.Restarts != 0 {
		t.Fatalf("expected restarts=0 when SessionExists was uncertain, got %d", st.Restarts)
	}
}

func TestAcquireVMRechecksExistingLiveVMAndReattachesInsteadOfColabNew(t *testing.T) {
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{false, false}, // ProvisionAndLaunch initial check
			{true, false},  // acquireVM attempt 2 re-check -> existing G4 VM is STILL ALIVE!
		},
		newResults: []colab.CmdResult{
			// Attempt 1 fails with local DNS error (must NOT try H100 or call colab stop!)
			{ExitCode: 1, Stderr: "socket.gaierror: [Errno 8] nodename nor servname provided, or not known"},
		},
		execHandlers: []func(string) colab.CmdResult{
			// Probe inside tryReattachExistingVM: tmux job is ALIVE!
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: true, SyncAlive: true, Restored: true, LogTail: "step 120/150"})
			},
			// GPU verification on existing G4 VM
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA RTX PRO 6000 Blackwell Server Edition","vram_mib":97887}` + "\n"}
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.GPU = "G4,H100"
		c.MinVRAMGB = 75
		c.AcquireRetries = 3
		c.AcquireInterval = 1
	})
	if err := wd.ProvisionAndLaunch(context.Background(), false); err != nil {
		t.Fatalf("ProvisionAndLaunch should reattach cleanly, got: %v\nlog:\n%s", err, logBuf.String())
	}
	if !wd.reattachedToRunningJob {
		t.Fatalf("expected reattachedToRunningJob=true")
	}
	if client.newCalls != 1 {
		t.Fatalf("expected only 1 colab new attempt before reattach (must NOT try H100 or attempt 2); newCalls=%d gpus=%v", client.newCalls, client.newGPUs)
	}
	if client.stopCalls != 0 {
		t.Fatalf("must NOT stop existing VM; stopCalls=%d", client.stopCalls)
	}
	if len(client.bootstrapScripts) != 0 {
		t.Fatalf("must NOT run bootstrapAndStartJob when reattaching to live tmux job; bootstraps=%d", len(client.bootstrapScripts))
	}
}

func TestWatchdogAttachOnlyPreservesRunningJobAndAdvancesQueue(t *testing.T) {
	var wd *Watchdog
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{true, false}, // attachToLiveVM SessionExists
		},
		execHandlers: []func(string) colab.CmdResult{
			// 1. Initial attach probe: job-018 is actively running!
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{
					Heartbeat:   true,
					JobAlive:    true,
					SyncAlive:   true,
					Restored:    true,
					LogFile:     "job-018.log",
					LogTail:     "step 120/150",
					DiskTotalGB: 235.7,
					DiskFreeGB:  167.9,
				})
			},
			// 2. GPU inspection during attach -> 96GB G4
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA RTX PRO 6000 Blackwell Server Edition","vram_mib":97887}` + "\n"}
			},
			// 3. Main loop poll 1: job-018 finishes cleanly -> dequeues q-next!
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{
					Heartbeat: true,
					JobAlive:  false,
					Restored:  true,
					StatusRun: "15dd3b0c66a2",
					ExitCode:  intPtr(0),
					LogFile:   "job-018.log",
					LogTail:   "step 150/150 done",
				})
			},
			// 4. Main loop poll 2: q-next finishes cleanly -> auto-stop VM!
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{
					Heartbeat: true,
					JobAlive:  false,
					Restored:  true,
					StatusRun: wd.Cfg.RunID,
					ExitCode:  intPtr(0),
					LogFile:   "job-019.log",
					LogTail:   "distill done",
				})
			},
		},
	}

	var logBuf *bytes.Buffer
	wd, _, logBuf = makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.GPU = "G4,H100"
		c.MinVRAMGB = 75
		c.RunID = "15dd3b0c66a2"
		c.Cmd = "python3 -u scripts/train_grpo.py"
	})
	wd.AttachOnly = true

	// Seed prior state.json and queue.json just like vector-draw-v2 after detaching an older watchdog.
	if err := wd.Store.SaveState(&config.SessionState{
		Session: "testjob",
		RunID:   "15dd3b0c66a2",
		Status:  "detached",
		VMState: "recovering",
		JobSeq:  18,
		CurrentJob: &config.JobRecord{
			ID:      "j-eea2a7ae",
			Seq:     18,
			Name:    "student-gemma4-grpo",
			RunID:   "15dd3b0c66a2",
			Cmd:     "python3 -u scripts/train_grpo.py",
			LogFile: "job-018.log",
			Status:  "running",
		},
	}); err != nil {
		t.Fatalf("SaveState: %v", err)
	}
	if _, err := wd.Store.EnqueueJob(config.JobSpec{ID: "q-next", Name: "distill", Cmd: "python3 -u scripts/distill.py"}); err != nil {
		t.Fatalf("EnqueueJob: %v", err)
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected clean attach + queue completion, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if client.newCalls != 0 {
		t.Fatalf("attach must NEVER call colab new; newCalls=%d", client.newCalls)
	}
	if len(client.bootstrapScripts) != 1 {
		t.Fatalf("expected exactly 1 bootstrap (only for q-next, NOT interrupting job-018); got %d", len(client.bootstrapScripts))
	}
	st, _ := wd.Store.LoadState()
	if len(st.JobHistory) != 2 || st.JobHistory[0].ID != "j-eea2a7ae" || st.JobHistory[0].Seq != 18 || st.JobHistory[0].Status != "completed" ||
		st.JobHistory[1].ID != "q-next" || st.JobHistory[1].Seq != 19 || st.JobHistory[1].LogFile != "job-019.log" || st.JobHistory[1].Status != "completed" {
		t.Fatalf("unexpected job history after attach+queue: %+v", st.JobHistory)
	}
}

func TestWatchdogAttachIfRunningDoesNotInterruptLiveJob(t *testing.T) {
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{true, false}},
		execHandlers: []func(string) colab.CmdResult{
			// Probe during attach check: remote tmux job is already running!
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: true, SyncAlive: true, Restored: true, LogFile: "job-005.log"})
			},
			// GPU probe
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA L4","vram_mib":23034}` + "\n"}
			},
			// Main loop poll: existing run finishes cleanly!
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "existing-run", ExitCode: intPtr(0)})
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, nil)
	wd.AttachIfRunning = true
	_ = wd.Store.SaveState(&config.SessionState{
		Session: "testjob",
		RunID:   "existing-run",
		Status:  "detached",
		VMState: "running",
		JobSeq:  5,
		CurrentJob: &config.JobRecord{
			ID:      "job-005",
			Seq:     5,
			RunID:   "existing-run",
			Cmd:     "python existing.py",
			LogFile: "job-005.log",
			Status:  "running",
		},
	})

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected clean attach-if-running completion, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if client.newCalls != 0 || len(client.bootstrapScripts) != 0 {
		t.Fatalf("attach-if-running must NOT provision or bootstrap over live tmux job; new=%d boot=%d", client.newCalls, len(client.bootstrapScripts))
	}
}

func TestWatchdogIdleDoesNotStopWhileNetworkOffline(t *testing.T) {
	now := time.Date(2026, 12, 1, 12, 0, 0, 0, time.UTC)
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		execHandlers: []func(string) colab.CmdResult{
			// Job completes -> enters 30m idle hold
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
			// Offline while idle TTL expires!
			func(string) colab.CmdResult {
				now = now.Add(40 * time.Minute)
				return colab.CmdResult{ExitCode: 1, Stderr: "nodename nor servname provided, or not known"}
			},
			// Still offline -> must NOT call stopFromIdle while offline!
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 1, Stderr: "nodename nor servname provided, or not known"}
			},
			// Connectivity returns -> probe succeeds -> next loop sees idle expired & calls stopFromIdle cleanly!
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, SyncAlive: true, Restored: true})
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.IdleTimeoutSec = 1800
	})
	wd.NowFn = func() time.Time { return now }

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected clean idle stop after network restored, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if client.stopCalls != 1 {
		t.Fatalf("expected 1 stop call once network returned, got %d", client.stopCalls)
	}
	if !strings.Contains(logBuf.String(), "network connectivity restored") {
		t.Fatalf("expected reconnect before idle stop, got:\n%s", logBuf.String())
	}
}

func TestSummarizeCLIErrorRichTraceback(t *testing.T) {
	richTB := "[colab] Creating session 'vector-draw-v4' (gpu=g4)...\n" +
		"\x1b[31m╭───────────────────── Traceback (most recent call last) ──────────────────────╮\x1b[0m\n" +
		"│ /Users/k/.local/share/uv/tools/google-colab-cli/lib/python3.12/site-packages │\n" +
		"│ /google_colab_cli/cli.py:182 in new                                          │\n" +
		"│                                                                              │\n" +
		"│   179 │   console.print(f\"[colab] Creating session '{name}'...\")             │\n" +
		"│ ❱ 182 │   runtime = client.assign(variant=variant, accelerator=gpu)          │\n" +
		"│                                                                              │\n" +
		"│ /Users/k/.local/share/uv/tools/google-colab-cli/lib/python3.12/site-packages │\n" +
		"│ /google_colab_cli/api.py:94 in assign                                        │\n" +
		"│                                                                              │\n" +
		"│ ❱  94 │   resp.raise_for_status()                                            │\n" +
		"╰──────────────────────────────────────────────────────────────────────────────╯\n" +
		"\x1b[1;31mhttpx.HTTPStatusError\x1b[0m: Server error '503 Service Unavailable' for url 'https://colab.research.google.com/tun/m/assign'\n" +
		"Detail: No G4 accelerators currently available in region us-central1\n"

	got := SummarizeCLIError(richTB, 400)
	if strings.Contains(got, "Traceback (most recent call last)") || strings.Contains(got, "╭") {
		t.Fatalf("Rich banner/box leaked into summary: %q", got)
	}
	if !strings.Contains(got, "httpx.HTTPStatusError: Server error '503 Service Unavailable'") {
		t.Fatalf("expected HTTPStatusError in summary, got: %q", got)
	}
	if !strings.Contains(got, "No G4 accelerators currently available") {
		t.Fatalf("expected trailing detail line in summary, got: %q", got)
	}

	// Chained Rich traceback (two box footers) must extract the final exception after the last footer.
	chained := "╭─── Traceback (most recent call last) ───╮\n│ inner.py:10 │\n╰─────────────────────────────────────────╯\n" +
		"TimeoutError: read timed out\n\n" +
		"The above exception was the direct cause of the following exception:\n\n" +
		"╭─── Traceback (most recent call last) ───╮\n│ outer.py:55 │\n╰─────────────────────────────────────────╯\n" +
		"ColabAssignError: HTTP 429 Too Many Requests: quota reached\n"
	gotChained := SummarizeCLIError(chained, 400)
	if !strings.Contains(gotChained, "ColabAssignError: HTTP 429 Too Many Requests: quota reached") {
		t.Fatalf("expected final chained exception, got: %q", gotChained)
	}
	if strings.Contains(gotChained, "outer.py") {
		t.Fatalf("box frame leaked into chained summary: %q", gotChained)
	}

	// Typer/Rich Error panel box with no trailing lines after `╰...╯`.
	panel := "╭─ Error ──────────────────────────────────────────────╮\n" +
		"│ Invalid value for '--gpu': 'G5' is not supported.    │\n" +
		"╰──────────────────────────────────────────────────────╯\n"
	gotPanel := SummarizeCLIError(panel, 300)
	if gotPanel != "Invalid value for '--gpu': 'G5' is not supported." {
		t.Fatalf("unexpected Rich panel summary: %q", gotPanel)
	}
}

func TestSummarizeCLIErrorStandardTracebackAndLocalTimeout(t *testing.T) {
	stdTB := "Traceback (most recent call last):\n" +
		"  File \"/opt/colab/client.py\", line 44, in create_session\n" +
		"    return self._post(\"/assign\")\n" +
		"  File \"/opt/colab/http.py\", line 121, in _post\n" +
		"    raise RuntimeError(\"HTTP 500 Internal Server Error\")\n" +
		"           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n" +
		"RuntimeError: HTTP 500 Internal Server Error\n" +
		"backend_code=RESOURCE_EXHAUSTED\n"

	got := SummarizeCLIError(stdTB, 300)
	if strings.Contains(got, `File "/opt/colab`) || strings.Contains(got, "^^^^") {
		t.Fatalf("stack frame leaked into standard TB summary: %q", got)
	}
	if !strings.Contains(got, "RuntimeError: HTTP 500 Internal Server Error") || !strings.Contains(got, "backend_code=RESOURCE_EXHAUSTED") {
		t.Fatalf("missing exception lines in standard TB summary: %q", got)
	}

	// Local command timeout where stdout only printed the boilerplate Creating session banner.
	timeoutRes := colab.CmdResult{
		ExitCode: -1,
		Stdout:   "[colab] Creating session 'vector-draw-v4'...\n",
		Err:      fmt.Errorf("command timed out after 2m0s: %w", context.DeadlineExceeded),
	}
	gotTimeout := summarizeCmdError(timeoutRes, nil, 300)
	if !strings.Contains(gotTimeout, "command timed out after 2m0s") {
		t.Fatalf("expected explicit local timeout in summary, got: %q", gotTimeout)
	}
	if strings.Contains(gotTimeout, "Creating session") {
		t.Fatalf("expected boilerplate banner replaced by timeout error, got: %q", gotTimeout)
	}

	// Plain multi-line output drops boilerplate banner and preserves trailing diagnostic lines.
	plain := "[colab] Creating session 'demo'...\nline 1 noise\nline 2 noise\nline 3 noise\nline 4 noise\nERROR: G4 quota exceeded for account\nretry_after=60s\n"
	gotPlain := SummarizeCLIError(plain, 300)
	if !strings.Contains(gotPlain, "ERROR: G4 quota exceeded for account") || !strings.Contains(gotPlain, "retry_after=60s") {
		t.Fatalf("expected tail lines in plain output summary, got: %q", gotPlain)
	}

	// Very long single-line exception preserves both leading exception name and trailing cause.
	longLine := "ColabHTTPException: " + strings.Repeat("middle-context-", 40) + "FINAL_ROOT_CAUSE=HTTP_503_G4_UNAVAILABLE"
	gotLong := SummarizeCLIError(longLine, 160)
	if len([]rune(gotLong)) > 160 {
		t.Fatalf("expected <=160 runes, got %d: %q", len([]rune(gotLong)), gotLong)
	}
	if !strings.HasPrefix(gotLong, "ColabHTTPException:") || !strings.HasSuffix(gotLong, "FINAL_ROOT_CAUSE=HTTP_503_G4_UNAVAILABLE") {
		t.Fatalf("expected head+tail preserved in long summary, got: %q", gotLong)
	}
}

func TestAcquireVMLogsBottomExceptionAndWritesLastErrorLog(t *testing.T) {
	richFailure := "╭───────────────────── Traceback (most recent call last) ──────────────────────╮\n" +
		"│ /Users/k/.local/share/uv/tools/google-colab-cli/lib/python3.12/site-packages │\n" +
		"│ /google_colab_cli/cli.py:210 in new                                          │\n" +
		"│   208 │   # long rich stack frame padding so byte 240 cuts inside the frame  │\n" +
		"│ ❱ 210 │   assign_runtime(gpu='g4', high_mem=True)                            │\n" +
		"╰──────────────────────────────────────────────────────────────────────────────╯\n" +
		"google.colab_cli.errors.ColabAPIError: HTTP 503 Service Unavailable: backend G4 pool exhausted\n"

	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		newResults: []colab.CmdResult{
			{
				ExitCode: 1,
				Stdout:   "[colab] Creating session 'testjob'...\n",
				Stderr:   richFailure,
				Err:      errors.New("exit status 1"),
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.GPU = "G4"
		c.AcquireRetries = 1
	})

	rc, err := wd.Run(context.Background())
	if rc != 1 || err == nil {
		t.Fatalf("expected startup failure after 1 failed attempt, got rc=%d err=%v", rc, err)
	}

	// 1. Watchdog log must show the REAL bottom exception, NOT truncated inside the Rich banner!
	logStr := logBuf.String()
	if !strings.Contains(logStr, "ColabAPIError: HTTP 503 Service Unavailable: backend G4 pool exhausted") {
		t.Fatalf("expected bottom exception in watchdog.log, got:\n%s", logStr)
	}
	if strings.Contains(logStr, "╭───") {
		t.Fatalf("Rich box border should not appear in watchdog.log summary:\n%s", logStr)
	}
	if !strings.Contains(logStr, wd.Store.LastErrorLogPath) {
		t.Fatalf("expected last_error.log path reference in watchdog.log, got:\n%s", logStr)
	}

	// 2. state.json LastError must also contain the bottom exception.
	st, stErr := wd.Store.LoadState()
	if stErr != nil || st == nil {
		t.Fatalf("LoadState: %v", stErr)
	}
	if !strings.Contains(st.LastError, "ColabAPIError: HTTP 503 Service Unavailable: backend G4 pool exhausted") {
		t.Fatalf("expected bottom exception in state.json LastError, got: %q", st.LastError)
	}

	// 3. last_error.log must contain the ENTIRE untruncated Rich traceback (top AND bottom).
	fullBytes, readErr := os.ReadFile(wd.Store.LastErrorLogPath)
	if readErr != nil {
		t.Fatalf("read last_error.log: %v", readErr)
	}
	full := string(fullBytes)
	if !strings.Contains(full, "╭───────────────────── Traceback (most recent call last)") ||
		!strings.Contains(full, "assign_runtime(gpu='g4', high_mem=True)") ||
		!strings.Contains(full, "ColabAPIError: HTTP 503 Service Unavailable: backend G4 pool exhausted") {
		t.Fatalf("expected full untruncated traceback in last_error.log, got:\n%s", full)
	}
}

func TestComputeAcquireWaitSecElapsedAware(t *testing.T) {
	// Fast instant failure (<25s, e.g. 412/429): preserves linear backoff up to 120s.
	if got := computeAcquireWaitSec(30, 1, 1*time.Second); got != 29 {
		t.Fatalf("fast attempt 1 = %d, want 29", got)
	}
	if got := computeAcquireWaitSec(30, 2, 1*time.Second); got != 59 {
		t.Fatalf("fast attempt 2 = %d, want 59", got)
	}
	if got := computeAcquireWaitSec(30, 5, 1*time.Second); got != 119 {
		t.Fatalf("fast attempt 5 = %d, want 119", got)
	}

	// Slow server-paced round (33s, e.g. single-shot 503 parallel race): short 15s breather, NOT 120s!
	if got := computeAcquireWaitSec(30, 10, 33*time.Second); got != 15 {
		t.Fatalf("slow 33s round attempt 10 = %d, want 15", got)
	}

	// Very slow sequential round (93s): short 10s breather, NOT 120s!
	if got := computeAcquireWaitSec(30, 10, 93*time.Second); got != 10 {
		t.Fatalf("very slow 93s round attempt 10 = %d, want 10", got)
	}

	// Explicit long --acquire-interval 180 measured from round start.
	if got := computeAcquireWaitSec(180, 1, 33*time.Second); got != 147 {
		t.Fatalf("explicit 180s interval after 33s = %d, want 147", got)
	}

	// Explicit short --acquire-interval 5 stays bounded at 5s.
	if got := computeAcquireWaitSec(5, 3, 31*time.Second); got != 5 {
		t.Fatalf("short 5s interval after 31s = %d, want 5", got)
	}
}

func TestParseGPUCandidateSpecsAndHighMemModifier(t *testing.T) {
	specs := parseGPUCandidateSpecs("G4, H100, A100:high-mem, T4:hm", false)
	if len(specs) != 4 {
		t.Fatalf("len=%d, want 4", len(specs))
	}
	if specs[0].Name != "G4" || specs[0].HighMem || specs[0].OrigIdx != 0 {
		t.Fatalf("spec[0]=%+v", specs[0])
	}
	if specs[1].Name != "H100" || specs[1].HighMem || specs[1].OrigIdx != 1 {
		t.Fatalf("spec[1]=%+v", specs[1])
	}
	if specs[2].Name != "A100" || !specs[2].HighMem || specs[2].OrigIdx != 2 {
		t.Fatalf("spec[2]=%+v", specs[2])
	}
	if specs[3].Name != "T4" || !specs[3].HighMem || specs[3].OrigIdx != 3 {
		t.Fatalf("spec[3]=%+v", specs[3])
	}
	if err := CheckGPURequirements("NVIDIA A100-SXM4-80GB", 80.0, "G4,H100,A100:high-mem", 75); err != nil {
		t.Fatalf("expected A100:high-mem to match 80GB A100: %v", err)
	}
}

func TestAcquireVMAdaptiveMismatchCooldown(t *testing.T) {
	// Round 1: G4=503, A100=OK -> 40GB (mismatch #1 -> cooldown 2 rounds, skip rounds 2 & 3, next eligible round 4)
	// Round 2: G4=503 (A100 skipped!)
	// Round 3: G4=503 (A100 skipped!)
	// Round 4: G4=503, A100=OK -> 40GB (mismatch #2 -> cooldown 4 rounds, next eligible round 9)
	// Round 5: G4=OK -> 95.6 GiB G4 (WINNER!)
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		newResults: []colab.CmdResult{
			{ExitCode: 1, Stderr: "503 Service Unavailable"}, // R1 G4
			{ExitCode: 0, Stdout: "Session READY."},          // R1 A100 (40GB mismatch #1)
			{ExitCode: 1, Stderr: "503 Service Unavailable"}, // R2 G4
			{ExitCode: 1, Stderr: "503 Service Unavailable"}, // R3 G4
			{ExitCode: 1, Stderr: "503 Service Unavailable"}, // R4 G4
			{ExitCode: 0, Stdout: "Session READY."},          // R4 A100 (40GB mismatch #2)
			{ExitCode: 0, Stdout: "Session READY."},          // R5 G4 (WINNER!)
		},
		execHandlers: []func(string) colab.CmdResult{
			// R1 A100 GPU check: 40GB
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA A100-SXM4-40GB","vram_mib":40960}` + "\n"}
			},
			// R4 A100 GPU check: 40GB again
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA A100-SXM4-40GB","vram_mib":40960}` + "\n"}
			},
			// R5 G4 GPU check: 95.6 GiB
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA RTX PRO 6000 Blackwell Server Edition","vram_mib":97887}` + "\n"}
			},
			// Job completes cleanly
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.GPU = "G4,A100"
		c.MinVRAMGB = 75
		c.AcquireRetries = 10
	})

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected clean G4 acquisition with A100 cooldown, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}

	wantGPUs := []string{"G4", "A100", "G4", "G4", "G4", "A100", "G4"}
	if strings.Join(client.newGPUs, ",") != strings.Join(wantGPUs, ",") {
		t.Fatalf("newGPUs = %v, want %v\nlog:\n%s", client.newGPUs, wantGPUs, logBuf.String())
	}
	if client.stopCalls != 3 { // 2 rejected A100-40GB + 1 final auto-stop
		t.Fatalf("expected 3 stop calls (2 rejected A100 + 1 auto-stop), got %d", client.stopCalls)
	}
	logStr := logBuf.String()
	if !strings.Contains(logStr, `cooling down gpu="A100" for 2 round(s)`) ||
		!strings.Contains(logStr, `cooling down gpu="A100" for 4 round(s)`) {
		t.Fatalf("expected adaptive cooldown logs for A100, got:\n%s", logStr)
	}
	if !strings.Contains(logStr, "A100:high-mem") {
		t.Fatalf("expected one-time A100:high-mem hint after Standard 40GB mismatch, got:\n%s", logStr)
	}
}

func TestAcquireVMParallelRacesConcurrentlyPicksHighestPriorityAndStopsExtras(t *testing.T) {
	// Synchronization barrier proves G4, H100, and A100 actually run concurrently!
	allStarted := make(chan struct{})
	var startedCount int
	var startMu sync.Mutex

	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		newSessionFn: func(_ context.Context, session, gpu, _ string, _ bool) colab.CmdResult {
			startMu.Lock()
			startedCount++
			if startedCount == 3 {
				close(allStarted)
			}
			startMu.Unlock()
			select {
			case <-allStarted:
			case <-time.After(3 * time.Second):
				return colab.CmdResult{ExitCode: 1, Stderr: "racers did not execute concurrently!"}
			}
			// All 3 succeed, simulating simultaneous availability; A100 is 40GB, H100 & G4 both pass VRAM!
			return colab.CmdResult{ExitCode: 0, Stdout: "Session READY."}
		},
		gpuCheckFn: func(session string) colab.CmdResult {
			switch session {
			case "testjob":
				return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA RTX PRO 6000 Blackwell","vram_mib":97887}` + "\n"}
			case "testjob-h100":
				return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA H100 80GB HBM3","vram_mib":81559}` + "\n"}
			case "testjob-a100":
				return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA A100-SXM4-40GB","vram_mib":40960}` + "\n"}
			default:
				return colab.CmdResult{ExitCode: 1, Stderr: "unknown session " + session}
			}
		},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.GPU = "G4,H100,A100"
		c.MinVRAMGB = 75
		c.AcquireParallel = true
	})

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected parallel race winner G4, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}

	// Verify both extra/mismatched racers (testjob-a100 and testjob-h100) were stopped, plus final auto-stop on testjob.
	stopped := make(map[string]int)
	for _, s := range client.stoppedSessions {
		stopped[s]++
	}
	if stopped["testjob-a100"] != 1 || stopped["testjob-h100"] != 1 || stopped["testjob"] != 1 {
		t.Fatalf("expected testjob-a100, testjob-h100, and testjob each stopped once; got %v\nlog:\n%s", stopped, logBuf.String())
	}
	if len(client.bootstrapSessions) != 1 || client.bootstrapSessions[0] != "testjob" {
		t.Fatalf("expected bootstrap on primary session 'testjob', got %v", client.bootstrapSessions)
	}
	if wd.Cfg.ColabSession != "" {
		t.Fatalf("expected empty ColabSession when primary candidate won, got %q", wd.Cfg.ColabSession)
	}
}

func TestAcquireVMParallelFallbackWinnerRoutesColabSessionCleanly(t *testing.T) {
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		newSessionFn: func(_ context.Context, session, gpu, _ string, highMem bool) colab.CmdResult {
			if gpu == "H100" {
				return colab.CmdResult{ExitCode: 0, Stdout: "Session READY."}
			}
			if gpu == "A100" && !highMem {
				return colab.CmdResult{ExitCode: 1, Stderr: "expected highMem=true for A100:high-mem"}
			}
			return colab.CmdResult{ExitCode: 1, Stderr: "503 Service Unavailable"}
		},
		gpuCheckFn: func(session string) colab.CmdResult {
			if session != "testjob-h100" {
				return colab.CmdResult{ExitCode: 1, Stderr: "unexpected gpu check on " + session}
			}
			return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA H100 80GB HBM3","vram_mib":81559}` + "\n"}
		},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.GPU = "G4,H100,A100:high-mem"
		c.MinVRAMGB = 75
		c.AcquireParallel = true
	})

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected fallback H100 parallel win, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if wd.Cfg.ColabSession != "testjob-h100" {
		t.Fatalf("expected cfg.ColabSession=testjob-h100, got %q", wd.Cfg.ColabSession)
	}
	st, _ := wd.Store.LoadState()
	if st == nil || st.ColabSession != "testjob-h100" {
		t.Fatalf("expected state.ColabSession=testjob-h100, got %+v", st)
	}
	if len(client.bootstrapSessions) != 1 || client.bootstrapSessions[0] != "testjob-h100" {
		t.Fatalf("expected bootstrap on testjob-h100, got %v", client.bootstrapSessions)
	}
	if len(client.probeSessions) == 0 || client.probeSessions[0] != "testjob-h100" {
		t.Fatalf("expected probes on testjob-h100, got %v", client.probeSessions)
	}
	if len(client.stoppedSessions) != 1 || client.stoppedSessions[0] != "testjob-h100" {
		t.Fatalf("expected auto-stop on testjob-h100, got %v", client.stoppedSessions)
	}
}

func TestAcquireVMParallelCancelReleasesAnyAcquiredVM(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		newSessionFn: func(_ context.Context, session, gpu, _ string, _ bool) colab.CmdResult {
			if gpu == "G4" {
				// Simulate Ctrl-C arriving right as G4 finishes assigning!
				cancel()
				return colab.CmdResult{ExitCode: 0, Stdout: "Session READY."}
			}
			return colab.CmdResult{ExitCode: 1, Stderr: "503 Service Unavailable"}
		},
	}

	wd, _, _ := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.GPU = "G4,H100"
		c.AcquireParallel = true
	})

	_, err := wd.Run(ctx)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
	foundStop := false
	for _, s := range client.stoppedSessions {
		if s == "testjob" {
			foundStop = true
		}
	}
	if !foundStop {
		t.Fatalf("expected acquired VM 'testjob' to be released on mid-race cancel; stopped=%v", client.stoppedSessions)
	}
}

func makeTestAccountStore(t *testing.T, extraProfiles ...config.AccountProfile) (*config.AccountStore, []*config.AccountProfile) {
	t.Helper()
	acctStore, err := config.NewAccountStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewAccountStore: %v", err)
	}
	for _, p := range extraProfiles {
		if p.EffectiveAuthProvider() == config.AuthProviderADC {
			if p.CredentialsFile == "" {
				p.CredentialsFile = acctStore.DefaultCredentialsPath(p.Name)
			}
			if p.SessionsFile == "" {
				p.SessionsFile = acctStore.DefaultSessionsPath(p.Name)
			}
			_ = os.MkdirAll(filepath.Dir(p.CredentialsFile), 0o700)
			_ = os.WriteFile(p.CredentialsFile, []byte(`{"type":"authorized_user"}`), 0o600)
		}
		if err := acctStore.Upsert(p); err != nil {
			t.Fatalf("Upsert %s: %v", p.Name, err)
		}
	}
	cands, err := acctStore.ResolveCandidates("", "auto")
	if err != nil {
		t.Fatalf("ResolveCandidates: %v", err)
	}
	return acctStore, cands
}

func TestAcquireVMSkipsAtQuotaAccountAndUsesSecondAccount(t *testing.T) {
	// Account "default" already has 2/2 G4 running; "acct2" has 0/2 G4.
	// Expect: zero `colab new` calls on default, immediate G4 acquisition on acct2,
	// and all bootstrap/probe/auto-stop calls routed to acct2's client + state.Account="acct2".
	defClient := &fakeClient{
		sessionsOutput: "[v42] gpu-g4-s-1 | Hardware: G4 | Shape: Standard | Variant: GPU\n" +
			"[v5-art] gpu-g4-s-2 | Hardware: G4 | Shape: Standard | Variant: GPU\n",
		usageOutput: "Current balance: 1500.00 compute units\nUsage rate: 24.70/hr\nActive assignments: 2\n",
	}
	acct2Client := &fakeClient{
		sessionsOutput: "",
		usageOutput:    "Current balance: 2000.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n",
		newSessionFn: func(_ context.Context, session, gpu, _ string, _ bool) colab.CmdResult {
			return colab.CmdResult{ExitCode: 0, Stdout: "Session READY."}
		},
		gpuCheckFn: func(session string) colab.CmdResult {
			return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA RTX PRO 6000 Blackwell Server Edition","vram_mib":97887}` + "\n"}
		},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}
	rootClient := &fakeClient{
		accountClients: map[string]*fakeClient{
			"default": defClient,
			"acct2":   acct2Client,
		},
	}

	acctStore, cands := makeTestAccountStore(t, config.AccountProfile{
		Name:         "acct2",
		Email:        "acct2@example.com",
		AuthProvider: config.AuthProviderADC,
	})

	wd, _, logBuf := makeTestWatchdog(t, rootClient, func(c *config.RunConfig) {
		c.GPU = "G4"
		c.MinVRAMGB = 75
		c.Accounts = []string{"default", "acct2"}
	})
	wd.AccountStore = acctStore
	wd.CandidateAccounts = cands

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected clean G4 run on acct2, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if defClient.newCalls != 0 {
		t.Fatalf("expected 0 colab new calls on at-quota default account, got %d", defClient.newCalls)
	}
	if acct2Client.newCalls != 1 {
		t.Fatalf("expected 1 colab new call on acct2, got %d", acct2Client.newCalls)
	}
	if wd.Cfg.Account != "acct2" {
		t.Fatalf("expected persisted cfg.Account=acct2, got %q", wd.Cfg.Account)
	}
	st, _ := wd.Store.LoadState()
	if st == nil || st.Account != "acct2" {
		t.Fatalf("expected state.Account=acct2, got %+v", st)
	}
	if len(acct2Client.bootstrapSessions) != 1 || len(acct2Client.stoppedSessions) != 1 {
		t.Fatalf("expected bootstrap & stop routed to acct2Client, got boot=%v stop=%v", acct2Client.bootstrapSessions, acct2Client.stoppedSessions)
	}
	if !strings.Contains(logBuf.String(), `G4 quota reached on account "default" (2/2 active, default cap)`) {
		t.Fatalf("expected clear quota skip log for default/G4, got:\n%s", logBuf.String())
	}
}

func TestAcquireVMLearnsCapFromHTTP412AndReportsQuotaReason(t *testing.T) {
	// Default account has 1 active A100 (no default cap for A100).
	// Round 1: `colab new --gpu A100` returns HTTP 412 Allocation refused -> learns A100=1 in accounts.json.
	// Round 2: A100 is still active (1/1) -> skipped WITHOUT calling colab new, logs real quota reason.
	// Round 3: Active A100 finishes (0/1) -> colab new succeeds immediately!
	var mu sync.Mutex
	sessionsCalls := 0
	a100Active := true

	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}, {false, false}, {false, false}, {false, false}},
		sessionsFn: func(_ context.Context) colab.CmdResult {
			mu.Lock()
			defer mu.Unlock()
			sessionsCalls++
			// Calls 1 (startup orphan-discovery scan), 2 (round 1 inspect), 3 (round 1 412 re-check),
			// 4 (round 2 inspect): A100 still active.
			// Call 5+ (round 3 inspect): A100 ended!
			if sessionsCalls >= 5 {
				a100Active = false
			}
			if a100Active {
				return colab.CmdResult{
					ExitCode: 0,
					Stdout:   "[other-a100] gpu-a100-hm-1 | Hardware: A100 | Shape: High-RAM | Variant: GPU\n",
				}
			}
			return colab.CmdResult{ExitCode: 0, Stdout: ""}
		},
		newSessionFn: func(_ context.Context, session, gpu, _ string, _ bool) colab.CmdResult {
			mu.Lock()
			stillActive := a100Active
			mu.Unlock()
			if stillActive {
				return colab.CmdResult{
					ExitCode: 1,
					Stderr:   "[colab] Allocation refused (precondition failed). Check your compute unit balance or active sessions with `colab usage`.",
				}
			}
			return colab.CmdResult{ExitCode: 0, Stdout: "Session READY."}
		},
		gpuCheckFn: func(session string) colab.CmdResult {
			return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA A100-SXM4-80GB","vram_mib":81920}` + "\n"}
		},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}

	acctStore, cands := makeTestAccountStore(t)
	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.GPU = "A100:high-mem"
		c.MinVRAMGB = 75
		c.AcquireRetries = 5
	})
	wd.AccountStore = acctStore
	wd.CandidateAccounts = cands

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected acquisition once A100 slot freed, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	// Exactly 2 colab new calls: round 1 (412 -> learned cap=1) and round 3 (0/1 -> success); round 2 was skipped!
	if client.newCalls != 2 {
		t.Fatalf("expected 2 colab new calls (round 2 skipped by learned cap), got %d\nlog:\n%s", client.newCalls, logBuf.String())
	}
	defProf, err := acctStore.Get("default")
	if err != nil {
		t.Fatalf("Get default: %v", err)
	}
	if capVal, src := defProf.EffectiveCap("A100"); capVal != 1 || src != "learned" {
		t.Fatalf("expected persisted learned cap A100=1(learned), got %d(%s)", capVal, src)
	}
	logs := logBuf.String()
	if !strings.Contains(logs, "learned cap=1 from HTTP 412") {
		t.Fatalf("expected learned cap log, got:\n%s", logs)
	}
	if !strings.Contains(logs, `A100 quota reached on account "default" (1/1 active, learned cap)`) {
		t.Fatalf("expected round 2 learned-cap skip log, got:\n%s", logs)
	}
	if strings.Contains(logs, "no capacity available yet") {
		t.Fatalf("412 quota refusal must NOT be misreported as 'no capacity available yet':\n%s", logs)
	}
}

func TestAcquireVMRespectsBudgetFloorAndCostAwareOrdering(t *testing.T) {
	// default has balance 80 CU <= floor 100 CU -> skipped!
	// acct2 has balance 1500 CU -> races G4, A100:high-mem, H100 under --gpu auto --acquire-parallel.
	// Both H100 and G4 return READY -> cost-aware ordering picks G4 over H100 and stops the H100 VM on acct2!
	defClient := &fakeClient{
		usageOutput: "Current balance: 80.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n",
	}
	acct2Client := &fakeClient{
		usageOutput: "Current balance: 1500.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n",
		newSessionFn: func(_ context.Context, session, gpu, _ string, highMem bool) colab.CmdResult {
			switch gpu {
			case "G4":
				time.Sleep(15 * time.Millisecond)
				return colab.CmdResult{ExitCode: 0, Stdout: "Session READY."}
			case "H100":
				return colab.CmdResult{ExitCode: 0, Stdout: "Session READY."}
			default:
				if gpu == "A100" && !highMem {
					return colab.CmdResult{ExitCode: 1, Stderr: "expected high-mem for auto A100"}
				}
				return colab.CmdResult{ExitCode: 1, Stderr: "503 Service Unavailable"}
			}
		},
		gpuCheckFn: func(session string) colab.CmdResult {
			if strings.Contains(session, "h100") {
				return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA H100 80GB HBM3","vram_mib":81559}` + "\n"}
			}
			return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA RTX PRO 6000 Blackwell Server Edition","vram_mib":97887}` + "\n"}
		},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}
	rootClient := &fakeClient{
		accountClients: map[string]*fakeClient{
			"default": defClient,
			"acct2":   acct2Client,
		},
	}

	acctStore, cands := makeTestAccountStore(t, config.AccountProfile{
		Name:         "acct2",
		AuthProvider: config.AuthProviderADC,
	})

	wd, _, logBuf := makeTestWatchdog(t, rootClient, func(c *config.RunConfig) {
		c.GPU = "auto"
		c.MinVRAMGB = 75
		c.MinBalanceCU = 100
		c.AcquireParallel = true
		c.Accounts = []string{"default", "acct2"}
	})
	wd.AccountStore = acctStore
	wd.CandidateAccounts = cands
	wd.RaceStagger = 0
	wd.RaceDrainTimeout = 2 * time.Second

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected cost-aware G4 win on acct2, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if defClient.newCalls != 0 {
		t.Fatalf("expected 0 colab new calls on below-floor default account, got %d", defClient.newCalls)
	}
	if wd.Cfg.Account != "acct2" {
		t.Fatalf("expected acct2, got %q", wd.Cfg.Account)
	}
	// Verify H100 extra winner was stopped cleanly on acct2Client!
	stoppedH100 := false
	for _, s := range acct2Client.stoppedSessions {
		if s == "testjob-h100" {
			stoppedH100 = true
		}
	}
	if !stoppedH100 {
		t.Fatalf("expected losing H100 VM (testjob-h100) to be released in favor of cost-preferred G4; stopped=%v", acct2Client.stoppedSessions)
	}
	if !strings.Contains(logBuf.String(), "budget floor") {
		t.Fatalf("expected budget floor skip log, got:\n%s", logBuf.String())
	}
}

func TestAcquireVMAllBlockedByQuotaLogsRealReason(t *testing.T) {
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		sessionsOutput: "[v1] gpu-g4-s-1 | Hardware: G4 | Shape: Standard | Variant: GPU\n" +
			"[v2] gpu-g4-s-2 | Hardware: G4 | Shape: Standard | Variant: GPU\n",
		usageOutput: "Current balance: 1200.00 compute units\nUsage rate: 24.70/hr\nActive assignments: 2\n",
	}
	acctStore, cands := makeTestAccountStore(t)
	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.GPU = "G4"
		c.AcquireRetries = 1
	})
	wd.AccountStore = acctStore
	wd.CandidateAccounts = cands

	_, err := wd.Run(context.Background())
	if err == nil {
		t.Fatalf("expected acquire error when all pairs at quota")
	}
	if client.newCalls != 0 {
		t.Fatalf("expected 0 colab new calls when already at 2/2 G4 quota, got %d", client.newCalls)
	}
	want := `G4 quota reached on account "default" (2/2 active, default cap)`
	if !strings.Contains(err.Error(), want) {
		t.Fatalf("expected error to contain %q, got: %v", want, err)
	}
	lastErrBytes, readErr := os.ReadFile(wd.Store.LastErrorLogPath)
	if readErr != nil || !strings.Contains(string(lastErrBytes), want) {
		t.Fatalf("expected last_error.log to contain %q, got err=%v content=%q", want, readErr, string(lastErrBytes))
	}
	st, _ := wd.Store.LoadState()
	if st == nil || !strings.Contains(st.LastError, want) {
		t.Fatalf("expected state.LastError to contain %q, got %+v", want, st)
	}
	_ = logBuf
}

func TestInspectAccountsFleetReport(t *testing.T) {
	defClient := &fakeClient{
		sessionsOutput: "[v42] gpu-g4-s-1 | Hardware: G4 | Shape: Standard | Variant: GPU\n" +
			"[v5-art] gpu-g4-s-2 | Hardware: G4 | Shape: Standard | Variant: GPU\n" +
			"[v5-bake] gpu-a100-hm-1 | Hardware: A100 | Shape: High-RAM | Variant: GPU\n",
		usageOutput: "Current balance: 1600.00 compute units\nUsage rate: 37.80/hr\nActive assignments: 3\n",
	}
	acct2Client := &fakeClient{
		sessionsOutput: "",
		usageOutput:    "Current balance: 900.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n",
	}
	rootClient := &fakeClient{
		accountClients: map[string]*fakeClient{
			"default": defClient,
			"acct2":   acct2Client,
		},
	}
	_, cands := makeTestAccountStore(t, config.AccountProfile{
		Name:         "acct2",
		Email:        "second@example.com",
		AuthProvider: config.AuthProviderADC,
	})

	rep := InspectAccounts(context.Background(), rootClient, cands, 0)
	if len(rep.Accounts) != 2 {
		t.Fatalf("expected 2 accounts in report, got %d", len(rep.Accounts))
	}
	if rep.TotalBalanceCU != 2500.00 || rep.TotalUsageRateHr != 37.80 || rep.TotalActiveVMs != 3 {
		t.Fatalf("unexpected fleet totals: %+v", rep)
	}
	// default is at 2/2 G4 quota; acct2 has 0/2 G4 -> BestNextGPU should be G4 on acct2!
	if rep.BestNextGPU != "G4" || rep.BestNextAccount != "acct2" {
		t.Fatalf("expected BestNextGPU=G4 on acct2, got %s on %s", rep.BestNextGPU, rep.BestNextAccount)
	}
	// Verify default marks G4 unavailable and A100/H100/L4/T4 available.
	var defG4 GPUQuotaStatus
	for _, g := range rep.Accounts[0].GPUs {
		if g.GPU == "G4" {
			defG4 = g
		}
	}
	if defG4.Available || defG4.Active != 2 || defG4.Cap != 2 {
		t.Fatalf("expected default G4 unavailable (2/2), got %+v", defG4)
	}
}

func TestAcquireVMUsesWinningAccountRemotePrefixAndRcloneConfig(t *testing.T) {
	// default is at 2/2 G4 quota; acct2 has its own Drive remote prefix & rclone.conf.
	// Expect code archive seeding to defer until acct2 wins, then upload to gdrive2:colab-work/testjob.
	localDir := t.TempDir()
	_ = os.WriteFile(filepath.Join(localDir, "train.py"), []byte("print('hi')\n"), 0o644)
	rclone2 := filepath.Join(t.TempDir(), "rclone2.conf")
	_ = os.WriteFile(rclone2, []byte("[gdrive2]\ntype = drive\n"), 0o600)

	defClient := &fakeClient{
		sessionsOutput: "[v1] gpu-g4-s-1 | Hardware: G4 | Shape: Standard | Variant: GPU\n" +
			"[v2] gpu-g4-s-2 | Hardware: G4 | Shape: Standard | Variant: GPU\n",
		usageOutput: "Current balance: 1500.00 compute units\nUsage rate: 24.70/hr\nActive assignments: 2\n",
	}
	acct2Client := &fakeClient{
		usageOutput: "Current balance: 1200.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n",
		newSessionFn: func(_ context.Context, _, _, _ string, _ bool) colab.CmdResult {
			return colab.CmdResult{ExitCode: 0, Stdout: "Session READY."}
		},
		gpuCheckFn: func(_ string) colab.CmdResult {
			return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA RTX PRO 6000 Blackwell Server Edition","vram_mib":97887}` + "\n"}
		},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}
	rootClient := &fakeClient{
		accountClients: map[string]*fakeClient{
			"default": defClient,
			"acct2":   acct2Client,
		},
	}

	acctStore, cands := makeTestAccountStore(t, config.AccountProfile{
		Name:         "acct2",
		AuthProvider: config.AuthProviderADC,
		RemotePrefix: "gdrive2:colab-work",
		RcloneConfig: rclone2,
	})

	wd, _, logBuf := makeTestWatchdog(t, rootClient, func(c *config.RunConfig) {
		c.GPU = "G4"
		c.NoDriveSync = false
		c.LocalDir = localDir
		c.Accounts = []string{"default", "acct2"}
	})
	wd.AccountStore = acctStore
	wd.CandidateAccounts = cands

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected clean run with acct2 remote, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if wd.Cfg.Remote != "gdrive2:colab-work/testjob" {
		t.Fatalf("expected cfg.Remote=gdrive2:colab-work/testjob, got %q", wd.Cfg.Remote)
	}
	if wd.Cfg.RcloneConfig != rclone2 {
		t.Fatalf("expected cfg.RcloneConfig=%q, got %q", rclone2, wd.Cfg.RcloneConfig)
	}
	if len(defClient.rcloneCopyDests) != 0 {
		t.Fatalf("expected zero uploads to default remote, got %v", defClient.rcloneCopyDests)
	}
	if len(acct2Client.rcloneCopyDests) != 1 || acct2Client.rcloneCopyDests[0] != "gdrive2:colab-work/testjob/.colab-runner/code.tar.gz" {
		t.Fatalf("expected upload to acct2 Drive remote, got %v", acct2Client.rcloneCopyDests)
	}
	if len(acct2Client.rcloneCopyConfs) != 1 || acct2Client.rcloneCopyConfs[0] != rclone2 {
		t.Fatalf("expected upload using rclone2.conf, got %v", acct2Client.rcloneCopyConfs)
	}
}

func TestAcquireVMRich503TracebackNotMisclassifiedAs412OnSecondAccount(t *testing.T) {
	// Reproduces v0.4.0 bug where Rich's 503 traceback included line 170 `except TooManyAssignmentsError:`,
	// causing colab-runner to falsely classify a 503 capacity error on account "tr" as an HTTP 412 quota hold!
	rich503 := strings.Join([]string{
		"╭───────────────────── Traceback (most recent call last) ──────────────────────╮",
		"│ /Users/k/.local/share/uv/tools/google-colab-cli/.../session.py:167 in new    │",
		"│ ❱ 167 │   │   res = state.client.assign(uuid.uuid4(), variant=variant)       │",
		"│   170 │   except TooManyAssignmentsError:                                    │",
		"╰──────────────────────────────────────────────────────────────────────────────╯",
		"ColabRequestError: Failed to issue request POST https://colab.research.google.com/tun/m/assign?variant=GPU&accelerator=G4: Service Unavailable",
	}, "\n")

	attempts := 0
	trClient := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}, {false, false}},
		usageOutput: "Current balance: 2500.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n",
		newSessionFn: func(_ context.Context, _, _, _ string, _ bool) colab.CmdResult {
			attempts++
			if attempts == 1 {
				return colab.CmdResult{ExitCode: 1, Stdout: "[colab] Creating session 'testjob'...", Stderr: rich503}
			}
			return colab.CmdResult{ExitCode: 0, Stdout: "Session READY."}
		},
		gpuCheckFn: func(_ string) colab.CmdResult {
			return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA RTX PRO 6000 Blackwell Server Edition","vram_mib":97887}` + "\n"}
		},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}
	rootClient := &fakeClient{accountClients: map[string]*fakeClient{"tr": trClient}}
	acctStore, _ := makeTestAccountStore(t, config.AccountProfile{
		Name:         "tr",
		Email:        "tr@example.com",
		AuthProvider: config.AuthProviderADC,
	})
	trProf, _ := acctStore.Get("tr")

	wd, _, logBuf := makeTestWatchdog(t, rootClient, func(c *config.RunConfig) {
		c.Account = "tr"
		c.Accounts = []string{"tr"}
		c.GPU = "G4"
		c.MinVRAMGB = 75
		c.AcquireRetries = 3
	})
	wd.AccountStore = acctStore
	wd.CandidateAccounts = []*config.AccountProfile{trProf}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected 503 retry to succeed on attempt 2, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if attempts != 2 {
		t.Fatalf("expected 2 attempts (round 1 503, round 2 READY), got %d", attempts)
	}
	logs := logBuf.String()
	if strings.Contains(logs, "HTTP 412") || strings.Contains(logs, "quota reached") {
		t.Fatalf("Rich 503 traceback must NOT be logged as HTTP 412 / quota reached:\n%s", logs)
	}
	for _, want := range []string{`account="tr"`, `auth=adc`, `variant=GPU accelerator=G4 shape=standard`, `Service Unavailable`} {
		if !strings.Contains(logs, want) {
			t.Fatalf("expected diagnostic log to contain %q:\n%s", want, logs)
		}
	}
	lastErrBytes, _ := os.ReadFile(wd.Store.LastErrorLogPath)
	if !strings.Contains(string(lastErrBytes), "Service Unavailable") {
		t.Fatalf("expected raw 503 stderr preserved in last_error.log, got:\n%s", string(lastErrBytes))
	}
}

func TestAcquireVM412AtZeroActiveHighMemFallsBackToStandardShape(t *testing.T) {
	// Account "tr" has 0 active VMs, refuses A100:high-mem with a REAL HTTP 412,
	// and grants standard A100 (80 GiB) immediately via automatic shape fallback!
	var seenShapes []bool
	trClient := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}, {false, false}},
		usageOutput: "Current balance: 2500.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n",
		newSessionFn: func(_ context.Context, _, gpu string, _ string, highMem bool) colab.CmdResult {
			seenShapes = append(seenShapes, highMem)
			if highMem {
				return colab.CmdResult{
					ExitCode: 1,
					Stderr:   "[colab] Allocation refused (precondition failed). This can mean too many active sessions, or a temporary usage or capacity limit.",
				}
			}
			return colab.CmdResult{ExitCode: 0, Stdout: "Session READY."}
		},
		gpuCheckFn: func(_ string) colab.CmdResult {
			return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA A100-SXM4-80GB","vram_mib":81920}` + "\n"}
		},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}
	rootClient := &fakeClient{accountClients: map[string]*fakeClient{"tr": trClient}}
	acctStore, _ := makeTestAccountStore(t, config.AccountProfile{
		Name:         "tr",
		AuthProvider: config.AuthProviderADC,
	})
	trProf, _ := acctStore.Get("tr")

	wd, _, logBuf := makeTestWatchdog(t, rootClient, func(c *config.RunConfig) {
		c.Account = "tr"
		c.Accounts = []string{"tr"}
		c.GPU = "A100:high-mem"
		c.MinVRAMGB = 75
		c.AcquireRetries = 3
	})
	wd.AccountStore = acctStore
	wd.CandidateAccounts = []*config.AccountProfile{trProf}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected standard-shape fallback after High-RAM 412, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if len(seenShapes) != 2 || !seenShapes[0] || seenShapes[1] {
		t.Fatalf("expected [highMem=true, highMem=false], got %v", seenShapes)
	}
	if !strings.Contains(logBuf.String(), "falling back to standard shape") {
		t.Fatalf("expected standard-shape fallback log:\n%s", logBuf.String())
	}
}

func TestAcquireVM412AtZeroActiveNonHighMemDoesNotFreeze10m(t *testing.T) {
	// Single non-high-mem GPU (G4) gets real HTTP 412 at 0 active / 0 total active on attempt 1,
	// and succeeds on attempt 2 without getting trapped in a 10m hold!
	attempts := 0
	trClient := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}, {false, false}},
		usageOutput: "Current balance: 2500.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n",
		newSessionFn: func(_ context.Context, _, _, _ string, _ bool) colab.CmdResult {
			attempts++
			if attempts == 1 {
				return colab.CmdResult{
					ExitCode: 1,
					Stderr:   "[colab] Allocation refused (precondition failed). Temporary usage or capacity limit.",
				}
			}
			return colab.CmdResult{ExitCode: 0, Stdout: "Session READY."}
		},
		gpuCheckFn: func(_ string) colab.CmdResult {
			return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA RTX PRO 6000 Blackwell Server Edition","vram_mib":97887}` + "\n"}
		},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}
	rootClient := &fakeClient{accountClients: map[string]*fakeClient{"tr": trClient}}
	acctStore, _ := makeTestAccountStore(t, config.AccountProfile{
		Name:         "tr",
		AuthProvider: config.AuthProviderADC,
	})
	trProf, _ := acctStore.Get("tr")

	wd, _, logBuf := makeTestWatchdog(t, rootClient, func(c *config.RunConfig) {
		c.Account = "tr"
		c.Accounts = []string{"tr"}
		c.GPU = "G4"
		c.AcquireRetries = 3
	})
	wd.AccountStore = acctStore
	wd.CandidateAccounts = []*config.AccountProfile{trProf}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected attempt 2 retry without 10m freeze, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if attempts != 2 {
		t.Fatalf("expected 2 attempts (no 10m hold freeze), got %d", attempts)
	}
	if strings.Contains(logBuf.String(), "HTTP 412 hold") {
		t.Fatalf("0-active single-candidate 412 should not enter 10m hold:\n%s", logBuf.String())
	}
}

func TestSummarizeCLIErrorStripsColabUpdateBanner(t *testing.T) {
	// Exact production probe failure where colab CLI's unsolicited update banner consumed
	// all 180 chars of SummarizeCLIError and hid the actual `Session not found` error.
	raw := strings.Join([]string{
		"[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0).",
		"[colab] You can run 'colab update --install' or 'uv tool upgrade google-colab-cli' to update.",
		"[colab] To silence this check, set \"enable_update_check\": false in /Users/k/.config/colab-cli/settings.json.",
		"[colab] Session 'vector-draw-v5-t1' not found.",
	}, "\n")

	got := SummarizeCLIError(raw, 180)
	if strings.Contains(got, "A new version of Colab CLI") || strings.Contains(got, "enable_update_check") {
		t.Fatalf("update banner leaked into SummarizeCLIError: %q", got)
	}
	if !strings.Contains(got, "Session 'vector-draw-v5-t1' not found.") {
		t.Fatalf("expected real error preserved in SummarizeCLIError, got: %q", got)
	}
}

func TestMatchesRaceSessionNameAndAdoptsOrphanedRaceVM(t *testing.T) {
	for _, match := range []string{
		"vector-draw-v5-t2",
		"vector-draw-v5-t2-a100",
		"vector-draw-v5-t2-g4",
		"vector-draw-v5-t2-h100",
		"vector-draw-v5-t2-a100-2",
		"vector-draw-v5-t2-v5e1",
	} {
		if !MatchesRaceSessionName(match, "vector-draw-v5-t2") {
			t.Fatalf("expected MatchesRaceSessionName(%q, vector-draw-v5-t2) = true", match)
		}
	}
	for _, nonMatch := range []string{
		"vector-draw-v5-t1",
		"vector-draw-v5-t2-extra",
		"vector-draw-v5-t2-a100-foo",
		"other-a100",
	} {
		if MatchesRaceSessionName(nonMatch, "vector-draw-v5-t2") {
			t.Fatalf("expected MatchesRaceSessionName(%q, vector-draw-v5-t2) = false", nonMatch)
		}
	}

	// Integration: an orphaned race-acquired VM "testjob-a100" is live on account "tr",
	// while config.json has Account="" and ColabSession="". Both attach and start must
	// discover and adopt "testjob-a100" on "tr" without calling colab new!
	defClient := &fakeClient{
		existsQueue:    []struct{ exists, uncertain bool }{{false, false}},
		sessionsOutput: "",
	}
	trClient := &fakeClient{
		existsQueue:    []struct{ exists, uncertain bool }{{false, false}},
		sessionsOutput: "[testjob-a100] gpu-a100-hm-abc123 | Hardware: A100 | Shape: High-RAM | Variant: GPU\n",
		gpuCheckFn: func(session string) colab.CmdResult {
			if session != "testjob-a100" {
				return colab.CmdResult{ExitCode: 1, Stderr: "wrong session " + session}
			}
			return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA A100-SXM4-80GB","vram_mib":81920}` + "\n"}
		},
		execHandlers: []func(string) colab.CmdResult{
			// 1. Attach initial probe: tmux job is alive!
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: true, SyncAlive: true, Restored: true, LogFile: "job-001.log"})
			},
			// 2. Main loop probe: job finishes cleanly!
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, SyncAlive: true, Restored: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}
	rootClient := &fakeClient{
		accountClients: map[string]*fakeClient{
			"default": defClient,
			"tr":      trClient,
		},
	}

	acctStore, _ := makeTestAccountStore(t, config.AccountProfile{
		Name:         "tr",
		Email:        "tr@example.com",
		AuthProvider: config.AuthProviderADC,
	})
	defProf, _ := acctStore.Get("default")

	wd, _, logBuf := makeTestWatchdog(t, rootClient, func(c *config.RunConfig) {
		c.Account = ""      // intentionally unset (simulating overwritten config.json)
		c.ColabSession = "" // intentionally unset (simulating orphaned race name)
		c.GPU = "G4,A100"
		c.MinVRAMGB = 75
	})
	wd.AccountStore = acctStore
	wd.CandidateAccounts = []*config.AccountProfile{defProf} // even when only default was passed!
	wd.AttachOnly = true

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected attach to adopt orphaned testjob-a100 on tr, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if defClient.newCalls != 0 || trClient.newCalls != 0 {
		t.Fatalf("expected 0 colab new calls when adopting orphan; def=%d tr=%d", defClient.newCalls, trClient.newCalls)
	}
	if wd.Cfg.Account != "tr" || wd.Cfg.ColabSession != "testjob-a100" {
		t.Fatalf("expected adopted cfg Account=tr ColabSession=testjob-a100, got Account=%q ColabSession=%q", wd.Cfg.Account, wd.Cfg.ColabSession)
	}
	if len(trClient.probeSessions) == 0 || trClient.probeSessions[0] != "testjob-a100" {
		t.Fatalf("expected probes routed to trClient/testjob-a100, got %v", trClient.probeSessions)
	}
	if !strings.Contains(logBuf.String(), `adopted existing live Colab VM "testjob-a100" on account "tr"`) {
		t.Fatalf("expected adoption log message, got:\n%s", logBuf.String())
	}
}

func TestAcquireVMSerializesSameAccountAcrossWatchdogs(t *testing.T) {
	// Two watchdogs share the same state lock root and target account "default" (G4 cap=2).
	// Account starts with 1 active G4. Watchdog 1 acquires the 2nd G4 (taking 150ms).
	// Watchdog 2 MUST wait on the per-account assign lock (max concurrent NewSession == 1),
	// then refresh InspectAccounts after lock release, see 2/2 G4 active, and skip without
	// firing a colliding POST /tun/m/assign!
	lockRoot := t.TempDir()
	acctStore, cands := makeTestAccountStore(t)

	var mu sync.Mutex
	inFlight := 0
	maxInFlight := 0
	activeG4s := 1
	wd1EnteredNew := make(chan struct{})
	var wd1Once sync.Once

	makeClient := func() *fakeClient {
		return &fakeClient{
			sessionsFn: func(_ context.Context) colab.CmdResult {
				mu.Lock()
				n := activeG4s
				mu.Unlock()
				var lines []string
				for i := 1; i <= n; i++ {
					lines = append(lines, fmt.Sprintf("[live-g4-%d] gpu-g4-s-%d | Hardware: G4 | Shape: Standard | Variant: GPU", i, i))
				}
				return colab.CmdResult{ExitCode: 0, Stdout: strings.Join(lines, "\n")}
			},
			usageOutput: "Current balance: 1500.00 compute units\nUsage rate: 12.35/hr\nActive assignments: 1\n",
			newSessionFn: func(_ context.Context, session, gpu, _ string, _ bool) colab.CmdResult {
				mu.Lock()
				inFlight++
				if inFlight > maxInFlight {
					maxInFlight = inFlight
				}
				mu.Unlock()
				wd1Once.Do(func() { close(wd1EnteredNew) })
				time.Sleep(150 * time.Millisecond)
				mu.Lock()
				inFlight--
				activeG4s++
				mu.Unlock()
				return colab.CmdResult{ExitCode: 0, Stdout: "Session READY."}
			},
			gpuCheckFn: func(_ string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA RTX PRO 6000 Blackwell Server Edition","vram_mib":97887}` + "\n"}
			},
			execHandlers: []func(string) colab.CmdResult{
				func(string) colab.CmdResult {
					return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(0)})
				},
			},
		}
	}

	c1 := makeClient()
	wd1, _, log1 := makeTestWatchdog(t, c1, func(c *config.RunConfig) {
		c.Session = "sess-one"
		c.GPU = "G4"
		c.MinVRAMGB = 75
		c.AcquireRetries = 2
	})
	wd1.AccountStore = acctStore
	wd1.CandidateAccounts = cands
	wd1.AccountLockRoot = lockRoot

	c2 := makeClient()
	wd2, _, log2 := makeTestWatchdog(t, c2, func(c *config.RunConfig) {
		c.Session = "sess-two"
		c.GPU = "G4"
		c.MinVRAMGB = 75
		c.AcquireRetries = 2
	})
	wd2.AccountStore = acctStore
	wd2.CandidateAccounts = cands
	wd2.AccountLockRoot = lockRoot

	var wg sync.WaitGroup
	var err1, err2 error
	wg.Add(1)
	go func() {
		defer wg.Done()
		_, err1 = wd1.Run(context.Background())
	}()

	// Wait until wd1 holds the account assign lock and is inside NewSession, then start wd2!
	<-wd1EnteredNew
	wg.Add(1)
	go func() {
		defer wg.Done()
		_, err2 = wd2.Run(context.Background())
	}()
	wg.Wait()

	if err1 != nil {
		t.Fatalf("wd1 expected clean completion, got: %v\nlog1:\n%s", err1, log1.String())
	}
	if err2 == nil {
		t.Fatalf("wd2 expected quota-blocked error once wd1 took the 2nd G4 slot\nlog2:\n%s", log2.String())
	}
	mu.Lock()
	gotMax := maxInFlight
	mu.Unlock()
	if gotMax != 1 {
		t.Fatalf("expected max concurrent NewSession on same account == 1, got %d", gotMax)
	}
	if c1.newCalls != 1 || c2.newCalls != 0 {
		t.Fatalf("expected c1.newCalls=1 and c2.newCalls=0 (skipped after lock refresh!), got c1=%d c2=%d\nlog2:\n%s", c1.newCalls, c2.newCalls, log2.String())
	}
	if !strings.Contains(log2.String(), `waiting for per-account assign lock on "default"`) ||
		!strings.Contains(log2.String(), `skipping default/G4 after lock refresh`) {
		t.Fatalf("expected lock wait + post-lock quota skip logs in wd2:\n%s", log2.String())
	}
}

func TestEarlyVMLossPreemptionDetectionAndCooldown(t *testing.T) {
	now := time.Date(2026, 12, 11, 23, 18, 0, 0, time.UTC)
	var sleeps []time.Duration

	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{false, false}, // initial ProvisionAndLaunch
			{false, false}, // SessionExists after 2 probe failures -> VM vanished!
			{false, false}, // recovery ProvisionAndLaunch
		},
		gpuCheckFn: func(_ string) colab.CmdResult {
			return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA RTX PRO 6000 Blackwell Server Edition","vram_mib":97887}` + "\n"}
		},
		execHandlers: []func(string) colab.CmdResult{
			// 90s after acquisition: VM disappears (404 / Session not found)!
			func(string) colab.CmdResult {
				now = now.Add(90 * time.Second)
				return colab.CmdResult{ExitCode: 1, Stderr: "[colab] Session 'testjob' not found."}
			},
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 1, Stderr: "[colab] Session 'testjob' not found."}
			},
			// After recovery: completes cleanly!
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}

	wd, alerts, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.GPU = "G4"
		c.FailureThreshold = 2
	})
	wd.NowFn = func() time.Time { return now }
	wd.SleepFn = func(_ context.Context, d time.Duration) bool {
		sleeps = append(sleeps, d)
		return true
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected recovery after early preemption, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	logs := logBuf.String()
	if !strings.Contains(logs, "WARN: early VM loss/preemption detected (lived 1m30s") {
		t.Fatalf("expected early preemption warning in logs, got:\n%s", logs)
	}
	joinedAlerts := strings.Join(*alerts, "\n")
	if !strings.Contains(joinedAlerts, "Early Preemption") {
		t.Fatalf("expected Early Preemption notification, got:\n%s", joinedAlerts)
	}
	foundCooldown := false
	for _, d := range sleeps {
		if d == 2*time.Minute {
			foundCooldown = true
		}
	}
	if !foundCooldown {
		t.Fatalf("expected 2m early-preemption capacity cooldown sleep, got sleeps=%v", sleeps)
	}
}

func TestEarlyVMLossDuringBootstrapRetriesAsCapacitySignalAndEnforcesSingleRacer(t *testing.T) {
	// Fresh VM #1 vanishes during bootstrap before the job starts -> treated as a Colab capacity
	// signal (2m backoff + single-racer mode on account "default", probing only G4 instead of
	// racing G4+A100 in parallel on attempt 2), then VM #2 bootstraps & completes cleanly!
	now := time.Date(2026, 12, 12, 0, 10, 0, 0, time.UTC)
	var sleeps []time.Duration
	lockRoot := t.TempDir()

	bootAttempts := 0
	var round2GPUs []string
	var mu sync.Mutex

	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{false, false}, // initial ProvisionAndLaunch
			{false, false}, // vmVanishedBeforeJobStart SessionExists -> VM gone!
		},
		newSessionFn: func(_ context.Context, session, gpu, _ string, _ bool) colab.CmdResult {
			mu.Lock()
			if bootAttempts >= 1 {
				round2GPUs = append(round2GPUs, gpu)
			}
			mu.Unlock()
			if gpu == "G4" {
				return colab.CmdResult{ExitCode: 0, Stdout: "Session READY."}
			}
			return colab.CmdResult{ExitCode: 1, Stderr: "503 Service Unavailable"}
		},
		gpuCheckFn: func(_ string) colab.CmdResult {
			return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA RTX PRO 6000 Blackwell Server Edition","vram_mib":97887}` + "\n"}
		},
		execHandlers: []func(string) colab.CmdResult{
			// Probe after VM #2 bootstraps: job completes cleanly!
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}

	// Override fakeClient bootstrap behavior via a tiny wrapper so bootstrap #1 fails with VM vanished!
	wrap := &bootstrapFailOnceClient{
		fakeClient: client,
		failBoot: func() colab.CmdResult {
			mu.Lock()
			defer mu.Unlock()
			bootAttempts++
			if bootAttempts == 1 {
				now = now.Add(45 * time.Second)
				return colab.CmdResult{ExitCode: 1, Stderr: "[colab] Session 'testjob' not found."}
			}
			return bootstrapOpOK(colab.BootstrapOpStatus{Phase: "done", JobAlive: true, SyncAlive: true, Restored: true, SetupDone: true, LogTail: "[bootstrap] started tmux session 'job'."})
		},
	}

	wd, alerts, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.GPU = "G4,A100:high-mem"
		c.MinVRAMGB = 75
		c.AcquireParallel = true
		c.AcquireRetries = 5
		c.MaxRestarts = 0 // even with max-restarts=0, pre-start VM loss is a capacity signal, NOT a job restart!
	})
	wd.Client = wrap
	wd.AccountLockRoot = lockRoot
	wd.NowFn = func() time.Time { return now }
	wd.SleepFn = func(_ context.Context, d time.Duration) bool {
		sleeps = append(sleeps, d)
		now = now.Add(d)
		return true
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected pre-start VM loss to retry as capacity signal and succeed, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	logs := logBuf.String()
	if !strings.Contains(logs, "VM lost during bootstrap before job started") {
		t.Fatalf("expected pre-start VM loss warning in log:\n%s", logs)
	}
	if !strings.Contains(logs, `account "default" in single-racer mode`) {
		t.Fatalf("expected single-racer enforcement log after pre-start loss:\n%s", logs)
	}
	if len(round2GPUs) != 1 || round2GPUs[0] != "G4" {
		t.Fatalf("expected round 2 under single-racer mode to probe ONLY G4 (not parallel G4+A100!), got %v\nlog:\n%s", round2GPUs, logs)
	}
	found2m := false
	for _, d := range sleeps {
		if d == 2*time.Minute {
			found2m = true
		}
	}
	if !found2m {
		t.Fatalf("expected 2m capacity-signal backoff sleep, got %v", sleeps)
	}
	if !strings.Contains(strings.Join(*alerts, "\n"), "Early Pre-Start VM Loss") {
		t.Fatalf("expected Early Pre-Start VM Loss notification, got %v", *alerts)
	}
}

type bootstrapFailOnceClient struct {
	*fakeClient
	failBoot func() colab.CmdResult
}

func (b *bootstrapFailOnceClient) ExecPython(ctx context.Context, session, code string, timeoutSec int) colab.CmdResult {
	if strings.Contains(code, "BOOTSTRAP_OK") || (strings.Contains(code, "COLAB_RUNNER_BOOTSTRAP=") && strings.Contains(code, "worker_b64")) {
		return b.failBoot()
	}
	return b.fakeClient.ExecPython(ctx, session, code, timeoutSec)
}

func (b *bootstrapFailOnceClient) ForAccount(acct colab.AccountConfig) colab.Client {
	return b
}

func TestMaxRestartsZeroStillRecordsAccountPreemptStreakForSiblingSessions(t *testing.T) {
	lockRoot := t.TempDir()
	now := time.Date(2026, 12, 12, 0, 20, 0, 0, time.UTC)

	c1 := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}, {false, false}},
		gpuCheckFn: func(_ string) colab.CmdResult {
			return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA A100-SXM4-80GB","vram_mib":81920}` + "\n"}
		},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				now = now.Add(55 * time.Second)
				return colab.CmdResult{ExitCode: 1, Stderr: "[colab] Session 'testjob' not found."}
			},
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 1, Stderr: "[colab] Session 'testjob' not found."}
			},
		},
	}

	wd1, _, _ := makeTestWatchdog(t, c1, func(c *config.RunConfig) {
		c.GPU = "A100:high-mem"
		c.FailureThreshold = 2
		c.MaxRestarts = 0
	})
	wd1.AccountLockRoot = lockRoot
	wd1.NowFn = func() time.Time { return now }

	rc, err := wd1.Run(context.Background())
	if rc != 1 || err == nil || !strings.Contains(err.Error(), "max restarts (0) exceeded") {
		t.Fatalf("expected FATAL max restarts (0) exceeded, got rc=%d err=%v", rc, err)
	}

	// Verify sibling sessions on account "default" immediately see streak=1, cooldown=2m, and single-racer mode!
	ps := colab.LoadAccountPreemptState(lockRoot, "default")
	if ps.ConsecutiveLosses != 1 {
		t.Fatalf("expected persisted ConsecutiveLosses=1 after early loss even with MaxRestarts=0, got %+v", ps)
	}
	if rem := ps.CooldownRemaining(now); rem <= 0 {
		t.Fatalf("expected positive CooldownRemaining for sibling sessions, got %v", rem)
	}
	if inSingle, _ := ps.InSingleRacerMode(now); !inSingle {
		t.Fatalf("expected InSingleRacerMode=true for sibling sessions")
	}
}

func TestSingleRacerModeRotatesFallbackGPUsWhenFirstGPU503s(t *testing.T) {
	// H1 regression: during an active preemption streak with --gpu G4,A100:high-mem --acquire-parallel,
	// Round 1 probes ONLY G4 (503) and Round 2 rotates to ONLY A100:high-mem (succeeds!) —
	// never starving fallback GPUs AND never launching >1 concurrent racer on the streaked account!
	lockRoot := t.TempDir()
	now := time.Date(2026, 12, 12, 0, 30, 0, 0, time.UTC)
	// Seed an active single-racer streak whose cooldown has already elapsed.
	_, _ = colab.RecordAccountEarlyLoss(lockRoot, "default", now.Add(-5*time.Minute), "prior early loss")

	var probedGPUs []string
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}, {false, false}},
		newSessionFn: func(_ context.Context, _, gpu, _ string, _ bool) colab.CmdResult {
			probedGPUs = append(probedGPUs, gpu)
			if gpu == "A100" {
				return colab.CmdResult{ExitCode: 0, Stdout: "Session READY."}
			}
			return colab.CmdResult{ExitCode: 1, Stderr: "503 Service Unavailable"}
		},
		gpuCheckFn: func(_ string) colab.CmdResult {
			return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA A100-SXM4-80GB","vram_mib":81920}` + "\n"}
		},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.GPU = "G4,A100:high-mem"
		c.MinVRAMGB = 75
		c.AcquireParallel = true
		c.AcquireRetries = 4
	})
	wd.AccountLockRoot = lockRoot
	wd.NowFn = func() time.Time { return now }

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected single-racer rotation to acquire A100 on round 2, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if strings.Join(probedGPUs, ",") != "G4,A100" {
		t.Fatalf("expected single-racer probes [G4, A100], got %v\nlog:\n%s", probedGPUs, logBuf.String())
	}
}

func TestVMVanishedBeforeJobStartNeverTriggersWhenSessionExists(t *testing.T) {
	// H2 regression: if SessionExists definitively reports exists=true, a user --setup failure
	// whose stderr contains "session" and "not found" MUST NOT be classified as VM vanished!
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{true, false}},
	}
	wd, _, _ := makeTestWatchdog(t, client, nil)
	bootErr := errors.New("bootstrap failed (exit 1): ModuleNotFoundError: onnxruntime session not found")
	vanished, unc := wd.vmVanishedBeforeJobStart(context.Background(), bootErr)
	if vanished || unc {
		t.Fatalf("expected vanished=false, unc=false when SessionExists=true; got vanished=%v unc=%v", vanished, unc)
	}
}

func TestAttachIfRunningAfterCrashDuringIdleOrCompletionDoesNotRerunJob(t *testing.T) {
	// H5 regression: if a supervised watchdog is SIGKILLed right after job-001 wrote status.json
	// (or while holding the VM in warm idle), respawned `start --attach-if-running` MUST process
	// the finished status / resume idle instead of re-executing --cmd!
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{true, false}},
		execHandlers: []func(string) colab.CmdResult{
			// 1. Attach probe: job-001 already finished with StatusRun matching prevState.RunID!
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{
					Heartbeat: true,
					JobAlive:  false,
					SyncAlive: true,
					Restored:  true,
					StatusRun: "finished-run-id",
					ExitCode:  intPtr(0),
					LogFile:   "job-001.log",
				})
			},
			// 2. GPU inspection during attach
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA A100-SXM4-80GB","vram_mib":81920}` + "\n"}
			},
			// 3. Main loop immediate poll processes exit_code=0 and stops VM cleanly!
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{
					Heartbeat: true,
					JobAlive:  false,
					SyncAlive: true,
					Restored:  true,
					StatusRun: "finished-run-id",
					ExitCode:  intPtr(0),
					LogFile:   "job-001.log",
				})
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.RunID = "finished-run-id" // pinned RunID from supervisor unit matches the completed remote run!
		c.IdleTimeoutSec = 0
	})
	wd.AttachIfRunning = true
	_ = wd.Store.SaveState(&config.SessionState{
		Session: "testjob",
		RunID:   "finished-run-id",
		Status:  "running",
		VMState: "running",
		JobSeq:  1,
		CurrentJob: &config.JobRecord{
			ID:      "job-001",
			Seq:     1,
			RunID:   "finished-run-id",
			Cmd:     "python train.py",
			LogFile: "job-001.log",
			Status:  "running",
		},
	})

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected attach-if-running to finalize completed run without re-running, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if len(client.bootstrapScripts) != 0 {
		t.Fatalf("MUST NOT re-bootstrap / re-run already-completed job! bootstraps=%d\nlog:\n%s", len(client.bootstrapScripts), logBuf.String())
	}
}

func TestAttachIfRunningFreshNewRunOnIdleVMExecutesNewCmd(t *testing.T) {
	// High #1 regression: live warm VM whose previous job already finished (no running watchdog,
	// VM idle). A fresh `start --launchd --cmd NEW` receives a brand-new pinned RunID != prevState.RunID,
	// so it MUST reuse the warm VM and launch NEW instead of silently adopting the old finished run!
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{true, false}, // attachToLiveVM check
			{true, false}, // ProvisionAndLaunch warm-reuse check
		},
		execHandlers: []func(string) colab.CmdResult{
			// 1. Attach probe: old job already exited (StatusRun="old-finished-run"), no tmux job running.
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{
					Heartbeat: true,
					JobAlive:  false,
					SyncAlive: true,
					Restored:  true,
					StatusRun: "old-finished-run",
					ExitCode:  intPtr(0),
					LogFile:   "job-001.log",
				})
			},
			// 2. Main loop poll after bootstrapping NEW job: NEW run finishes cleanly!
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{
					Heartbeat: true,
					JobAlive:  false,
					SyncAlive: true,
					Restored:  true,
					StatusRun: "brand-new-run-id",
					ExitCode:  intPtr(0),
					LogFile:   "job-002.log",
				})
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.RunID = "brand-new-run-id"
		c.Cmd = "python new_job.py"
		c.IdleTimeoutSec = 0
	})
	wd.AttachIfRunning = true
	_ = wd.Store.SaveState(&config.SessionState{
		Session: "testjob",
		RunID:   "old-finished-run",
		Status:  "idle",
		VMState: "idle",
		JobSeq:  1,
		LastJob: &config.JobRecord{
			ID:      "job-001",
			Seq:     1,
			RunID:   "old-finished-run",
			Cmd:     "python old_job.py",
			LogFile: "job-001.log",
			Status:  "completed",
		},
	})

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected fresh start on idle VM to run new_job.py, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if client.newCalls != 0 {
		t.Fatalf("expected warm VM reuse with 0 colab new calls, got %d", client.newCalls)
	}
	if len(client.bootstrapScripts) != 1 {
		t.Fatalf("expected new_job.py to be bootstrapped on warm VM (1 bootstrap), got %d\nlog:\n%s", len(client.bootstrapScripts), logBuf.String())
	}
}

func TestDetachedBootstrapStreamsProgressAndHeartbeats(t *testing.T) {
	now := time.Date(2026, 12, 12, 1, 0, 0, 0, time.UTC)
	var observedStates []config.SessionState
	var wdRef *Watchdog

	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		bootstrapOpHandlers: []func(string) colab.CmdResult{
			// Start returns immediately in starting phase
			func(string) colab.CmdResult {
				return bootstrapOpOK(colab.BootstrapOpStatus{
					RunID: "run-001", PID: 101, Phase: "starting", Detail: "preparing workdir",
					LogBytes: 32, DiskTotalGB: 235.7, DiskUsedGB: 60.0, DiskFreeGB: 175.7,
				})
			},
			// Poll 1: rclone_install
			func(string) colab.CmdResult {
				if st, err := wdRef.Store.LoadState(); err == nil && st != nil {
					observedStates = append(observedStates, *st)
				}
				return bootstrapOpOK(colab.BootstrapOpStatus{
					RunID: "run-001", PID: 101, Phase: "rclone_install", Detail: "installing static rclone",
					LogBytes: 128, LogTail: "[bootstrap] installing static rclone...",
					DiskTotalGB: 235.7, DiskUsedGB: 60.1, DiskFreeGB: 175.6,
				})
			},
			// Poll 2: drive_restore streaming rclone stats
			func(string) colab.CmdResult {
				return bootstrapOpOK(colab.BootstrapOpStatus{
					RunID: "run-001", PID: 101, Phase: "drive_restore",
					LogBytes: 4096, LogTail: "Transferred: 4.2 GiB / 10.0 GiB, 42%, 120 MiB/s",
					DiskTotalGB: 235.7, DiskUsedGB: 64.3, DiskFreeGB: 171.4,
				})
			},
			// Poll 3: setup
			func(string) colab.CmdResult {
				return bootstrapOpOK(colab.BootstrapOpStatus{
					RunID: "run-001", PID: 101, Phase: "setup", Detail: "running --setup command",
					LogBytes: 8192, LogTail: "[bootstrap] running --setup command...",
					DiskTotalGB: 235.7, DiskUsedGB: 68.0, DiskFreeGB: 167.7,
				})
			},
			// Poll 4: done
			func(string) colab.CmdResult {
				if st, err := wdRef.Store.LoadState(); err == nil && st != nil {
					observedStates = append(observedStates, *st)
				}
				return bootstrapOpOK(colab.BootstrapOpStatus{
					RunID: "run-001", PID: 101, Phase: "done", JobAlive: true, SyncAlive: true,
					Restored: true, SetupDone: true, SetupRan: true,
					LogBytes: 9000, LogTail: "[bootstrap] started tmux session 'job'.",
					LogExcerpt:  "[bootstrap] running --setup command...\n[bootstrap] started tmux session 'job'.",
					DiskTotalGB: 235.7, DiskUsedGB: 68.0, DiskFreeGB: 167.7,
				})
			},
		},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, SetupDone: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.Setup = "uv pip install -q torch"
	})
	wdRef = wd
	wd.NowFn = func() time.Time { return now }
	wd.SleepFn = func(_ context.Context, d time.Duration) bool {
		now = now.Add(d)
		return true
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected clean multi-phase detached bootstrap, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if client.newCalls != 1 || client.pollBootstrapCalls != 4 {
		t.Fatalf("expected 1 VM and 4 bootstrap polls, got new=%d polls=%d", client.newCalls, client.pollBootstrapCalls)
	}
	if len(observedStates) < 2 {
		t.Fatalf("expected observed mid-bootstrap states, got %d", len(observedStates))
	}
	if observedStates[0].Status != "bootstrapping" || observedStates[0].BootstrapPhase != "starting" || observedStates[0].LastHeartbeatAt == "" {
		t.Fatalf("expected bootstrapping state with live heartbeat, got: %+v", observedStates[0])
	}
	if observedStates[1].BootstrapPhase != "setup" || observedStates[1].DiskFreeGB != 167.7 {
		t.Fatalf("expected setup phase & disk metrics in state.json during bootstrap, got: %+v", observedStates[1])
	}
	finalState, _ := wd.Store.LoadState()
	if finalState.BootstrapPhase != "" || finalState.BootstrapDetail != "" {
		t.Fatalf("expected BootstrapPhase/Detail cleared after completion, got: %+v", finalState)
	}
	logs := logBuf.String()
	for _, must := range []string{
		"[bootstrap] phase=rclone_install",
		"[bootstrap] phase=drive_restore",
		"Transferred: 4.2 GiB / 10.0 GiB",
		"[bootstrap] phase=setup",
		"[bootstrap] phase=done",
	} {
		if !strings.Contains(logs, must) {
			t.Fatalf("expected %q in watchdog log:\n%s", must, logs)
		}
	}
}

func TestDetachedBootstrapRecoversFromLauncherHangAndKernelRestart(t *testing.T) {
	now := time.Date(2026, 12, 12, 1, 0, 0, 0, time.UTC)
	var seenOpIDs []string
	extractOpID := func(code string) string {
		marker := `\"op_id\":\"`
		idx := strings.Index(code, marker)
		if idx < 0 {
			return ""
		}
		rest := code[idx+len(marker):]
		end := strings.Index(rest, `\"`)
		if end < 0 {
			return ""
		}
		return rest[:end]
	}

	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{false, false}, // initial findActiveColabSession
			{true, false},  // SessionExists check after try 2 launcher timeout -> VM IS alive!
		},
		bootstrapOpHandlers: []func(string) colab.CmdResult{
			// Try 1: exact signature of google-colab-cli 0.8.0 execution.py:225 prelude hang!
			func(code string) colab.CmdResult {
				seenOpIDs = append(seenOpIDs, extractOpID(code))
				now = now.Add(75 * time.Second)
				return colab.CmdResult{
					ExitCode: -1,
					Stderr:   "RuntimeError: Connection was lost.",
					Err:      fmt.Errorf("command timed out after 1m15s: %w", context.DeadlineExceeded),
				}
			},
			// Try 2: kernel still wedged -> triggers SessionExists + RestartKernel!
			func(code string) colab.CmdResult {
				seenOpIDs = append(seenOpIDs, extractOpID(code))
				now = now.Add(75 * time.Second)
				return colab.CmdResult{
					ExitCode: -1,
					Err:      fmt.Errorf("command timed out after 1m15s: %w", context.DeadlineExceeded),
				}
			},
			// Try 3 (after kernel restart): succeeds immediately with the SAME idempotent op_id!
			func(code string) colab.CmdResult {
				seenOpIDs = append(seenOpIDs, extractOpID(code))
				return bootstrapOpOK(colab.BootstrapOpStatus{
					OpID: extractOpID(code), PID: 202, Phase: "done", JobAlive: true, SyncAlive: true,
					Restored: true, SetupDone: true, LogTail: "[bootstrap] started tmux session 'job'.",
				})
			},
		},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, SetupDone: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, nil)
	wd.NowFn = func() time.Time { return now }
	wd.SleepFn = func(_ context.Context, d time.Duration) bool {
		now = now.Add(d)
		return true
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected launcher hang + kernel restart recovery to succeed on same VM, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if client.newCalls != 1 {
		t.Fatalf("expected 1 VM (no reprovision), got newCalls=%d", client.newCalls)
	}
	if client.restartKernelCalls != 1 {
		t.Fatalf("expected 1 RestartKernel call on wedged live VM, got %d\nlog:\n%s", client.restartKernelCalls, logBuf.String())
	}
	if len(seenOpIDs) != 3 || seenOpIDs[0] == "" || seenOpIDs[0] != seenOpIDs[1] || seenOpIDs[1] != seenOpIDs[2] {
		t.Fatalf("expected all 3 launcher retries to share identical idempotent op_id, got %v", seenOpIDs)
	}
}

func TestDetachedBootstrapDetectsStallKillsAndRetriesOnSameVM(t *testing.T) {
	now := time.Date(2026, 12, 12, 1, 0, 0, 0, time.UTC)
	stallPolls := 0

	var handlers []func(string) colab.CmdResult
	// Attempt 1 start: enters rclone_install
	handlers = append(handlers, func(string) colab.CmdResult {
		return bootstrapOpOK(colab.BootstrapOpStatus{
			RunID: "run-001", PID: 303, Phase: "rclone_install",
			Detail: "installing static rclone", LogBytes: 64, LogMtimeNS: 1000,
			LogTail: "[bootstrap] installing static rclone...",
		})
	})
	// Next 30 polls (30 * 10s = 300s == 5m default stall timeout): completely frozen phase & log_bytes!
	for i := 0; i < 30; i++ {
		handlers = append(handlers, func(string) colab.CmdResult {
			stallPolls++
			return bootstrapOpOK(colab.BootstrapOpStatus{
				RunID: "run-001", PID: 303, Phase: "rclone_install",
				Detail: "installing static rclone", LogBytes: 64, LogMtimeNS: 1000,
				LogTail: "[bootstrap] installing static rclone...",
			})
		})
	}
	// Attempt 2 start (on the SAME VM, with kill_prev_op=true!): succeeds cleanly!
	handlers = append(handlers, func(code string) colab.CmdResult {
		if !strings.Contains(code, `\"kill_prev_op\":true`) {
			t.Errorf("expected retry attempt 2 to set kill_prev_op=true")
		}
		return bootstrapOpOK(colab.BootstrapOpStatus{
			RunID: "run-001", PID: 404, Phase: "done", JobAlive: true, SyncAlive: true,
			Restored: true, SetupDone: true, LogBytes: 512,
			LogTail: "[bootstrap] started tmux session 'job'.",
		})
	})

	client := &fakeClient{
		existsQueue:         []struct{ exists, uncertain bool }{{false, false}},
		bootstrapOpHandlers: handlers,
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, SetupDone: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.BootstrapTimeoutSec = 2400
		c.BootstrapStallTimeoutSec = 300 // 5m stall detector
	})
	wd.NowFn = func() time.Time { return now }
	wd.SleepFn = func(_ context.Context, d time.Duration) bool {
		now = now.Add(d)
		return true
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected stall kill + same-VM retry to succeed well before 2400s, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if client.newCalls != 1 {
		t.Fatalf("expected 1 VM (retry on SAME VM without reprovisioning!), got newCalls=%d", client.newCalls)
	}
	if client.killBootstrapCalls != 1 {
		t.Fatalf("expected 1 BuildKillBootstrapOpPython call on stall, got %d", client.killBootstrapCalls)
	}
	if len(client.bootstrapScripts) != 2 {
		t.Fatalf("expected 2 bootstrap start calls (stalled attempt 1 + clean attempt 2), got %d", len(client.bootstrapScripts))
	}
	if elapsed := now.Sub(time.Date(2026, 12, 12, 1, 0, 0, 0, time.UTC)); elapsed >= 10*time.Minute {
		t.Fatalf("expected stall recovery in ~5m (not waiting out 2400s!), elapsed=%s", elapsed)
	}
	logs := logBuf.String()
	if !strings.Contains(logs, `WARN: bootstrap stalled in phase="rclone_install"`) || !strings.Contains(logs, "retrying bootstrap cleanly on same VM") {
		t.Fatalf("expected stall warning and same-VM retry log:\n%s", logs)
	}
}

func TestWarmVMAdoptionMissingSetupMarkerForcesRerunSetup(t *testing.T) {
	// Reproduces vector-draw-v5-art: adopting an existing live VM where prior bootstrap stalled
	// before creating /content/work or /tmp/colab_runner_setup.sha256.
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{true, false}},
		gpuCheckFn: func(_ string) colab.CmdResult {
			return colab.CmdResult{
				ExitCode: 0,
				Stdout:   `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA A100-SXM4-80GB","vram_mib":81920,"restored":false,"setup_done":false}` + "\n",
			}
		},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, SetupDone: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.GPU = "A100:high-mem"
		c.MinVRAMGB = 75
		c.Setup = "uv pip install -q vllm"
		c.RerunSetup = false
	})

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected warm adoption with missing markers to run full bootstrap & setup, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if client.newCalls != 0 {
		t.Fatalf("expected adoption of existing VM with 0 colab new calls, got %d", client.newCalls)
	}
	if len(client.bootstrapScripts) != 1 {
		t.Fatalf("expected 1 bootstrap script, got %d", len(client.bootstrapScripts))
	}
	boot := client.bootstrapScripts[0]
	if !strings.Contains(boot, `\"warm_reuse\":false`) {
		t.Fatalf("expected warm_reuse=false when restored.ok is missing on adopted VM")
	}
	if !strings.Contains(boot, `\"rerun_setup\":true`) {
		t.Fatalf("expected rerun_setup=true when /tmp/colab_runner_setup.sha256 is missing on adopted VM")
	}
	logs := logBuf.String()
	if strings.Contains(logs, "rerun_setup=false") {
		t.Fatalf("must NEVER log misleading rerun_setup=false when setup marker is missing on adopted VM:\n%s", logs)
	}
	if !strings.Contains(logs, "adopted VM is missing restore marker") || !strings.Contains(logs, "adopted VM is missing setup marker") {
		t.Fatalf("expected explicit missing-marker logs:\n%s", logs)
	}
}

func TestDetachedBootstrapLocalOfflineDoesNotFalseTriggerStall(t *testing.T) {
	now := time.Date(2026, 12, 12, 1, 0, 0, 0, time.UTC)

	var handlers []func(string) colab.CmdResult
	handlers = append(handlers, func(string) colab.CmdResult {
		return bootstrapOpOK(colab.BootstrapOpStatus{
			RunID: "run-001", PID: 505, Phase: "setup", LogBytes: 128,
			LogTail: "[bootstrap] running --setup command...",
		})
	})
	// Simulate 40 polls (400s > 300s stall timeout!) of local Mac DNS/Wi-Fi offline!
	for i := 0; i < 40; i++ {
		handlers = append(handlers, func(string) colab.CmdResult {
			return colab.CmdResult{
				ExitCode: 1,
				Stderr:   "gaierror: [Errno 8] nodename nor servname provided, or not known",
			}
		})
	}
	// Wi-Fi returns: remote detached bootstrap finished cleanly while Mac was offline!
	handlers = append(handlers, func(string) colab.CmdResult {
		return bootstrapOpOK(colab.BootstrapOpStatus{
			RunID: "run-001", PID: 505, Phase: "done", JobAlive: true, SyncAlive: true,
			Restored: true, SetupDone: true, LogBytes: 1024,
			LogTail: "[bootstrap] started tmux session 'job'.",
		})
	})

	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		// While Mac Wi-Fi/DNS is offline, `colab list` (SessionExists) also cannot reach Colab API -> uncertain=true!
		existsFn:            func(string) (bool, bool) { return false, true },
		bootstrapOpHandlers: handlers,
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, SetupDone: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.BootstrapTimeoutSec = 1200
		c.BootstrapStallTimeoutSec = 300
	})
	wd.NowFn = func() time.Time { return now }
	wd.SleepFn = func(_ context.Context, d time.Duration) bool {
		now = now.Add(d)
		return true
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected local offline during bootstrap to wait without false stall kill, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if client.killBootstrapCalls != 0 || len(client.bootstrapScripts) != 1 || client.newCalls != 1 {
		t.Fatalf("must NEVER kill/re-bootstrap/reprovision due to local Wi-Fi outage: kills=%d boots=%d news=%d",
			client.killBootstrapCalls, len(client.bootstrapScripts), client.newCalls)
	}
}

func TestDetachedBootstrapKillRaceWithJobLaunchTreatsAsSuccess(t *testing.T) {
	// H1 regression: overall timeout fires right as the remote worker finished launching tmux 'job'.
	// BuildKillBootstrapOpPython reports phase=done & job_alive=true & launched_run_id=run-001 ->
	// watchdog must treat it as SUCCESS instead of returning failure while A100 trains unsupervised!
	now := time.Date(2026, 12, 12, 1, 0, 0, 0, time.UTC)
	var handlers []func(string) colab.CmdResult
	handlers = append(handlers, func(string) colab.CmdResult {
		return bootstrapOpOK(colab.BootstrapOpStatus{
			RunID: "run-001", PID: 601, Phase: "launch_tmux", LogBytes: 512,
		})
	})
	// Advance past 60s overall timeout on poll 6!
	for i := 0; i < 6; i++ {
		handlers = append(handlers, func(string) colab.CmdResult {
			return bootstrapOpOK(colab.BootstrapOpStatus{
				RunID: "run-001", PID: 601, Phase: "launch_tmux", LogBytes: 512 + int64(i*16),
			})
		})
	}

	client := &fakeClient{
		existsQueue:         []struct{ exists, uncertain bool }{{false, false}},
		bootstrapOpHandlers: handlers,
		killBootstrapFn: func(string) colab.CmdResult {
			return colab.CmdResult{
				ExitCode: 0,
				Stdout:   `COLAB_RUNNER_BOOTSTRAP_KILL={"killed":false,"pid":601,"phase":"done","job_alive":true,"restored":true,"setup_done":true,"launched_run_id":"run-001"}` + "\n",
			}
		},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, SetupDone: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.BootstrapTimeoutSec = 60
		c.BootstrapStallTimeoutSec = 300
	})
	wd.NowFn = func() time.Time { return now }
	wd.SleepFn = func(_ context.Context, d time.Duration) bool {
		now = now.Add(d)
		return true
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected H1 launch/kill race to be treated as success, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if client.killBootstrapCalls != 1 {
		t.Fatalf("expected 1 kill check call, got %d", client.killBootstrapCalls)
	}
	if !strings.Contains(logBuf.String(), "finished launching job (run_id=run-001) right as kill/timeout fired") {
		t.Fatalf("expected H1 recovery log:\n%s", logBuf.String())
	}
}

func TestDetachedBootstrapQuietSetupActivityNotKilledAndHungZeroRateRcloneCaught(t *testing.T) {
	// H2 Part 1: Quiet `uv pip install -q` produces 0 new log bytes for 7 minutes (420s > 300s stall),
	// BUT process-group CPU ticks / IO bytes advance each poll -> MUST NOT be killed!
	now := time.Date(2026, 12, 12, 1, 0, 0, 0, time.UTC)
	var quietHandlers []func(string) colab.CmdResult
	quietHandlers = append(quietHandlers, func(string) colab.CmdResult {
		return bootstrapOpOK(colab.BootstrapOpStatus{
			RunID: "run-001", PID: 701, Phase: "setup", LogBytes: 100, ProcCPUTicks: 10, ProcIOBytes: 10000,
			LogTail: "[bootstrap] running --setup command...",
		})
	})
	for i := 1; i <= 42; i++ {
		tick := int64(10 + i*25)
		ioB := int64(10000 + i*100000)
		quietHandlers = append(quietHandlers, func(string) colab.CmdResult {
			return bootstrapOpOK(colab.BootstrapOpStatus{
				RunID: "run-001", PID: 701, Phase: "setup", LogBytes: 100, ProcCPUTicks: tick, ProcIOBytes: ioB,
				LogTail: "[bootstrap] running --setup command...",
			})
		})
	}
	quietHandlers = append(quietHandlers, func(string) colab.CmdResult {
		return bootstrapOpOK(colab.BootstrapOpStatus{
			RunID: "run-001", PID: 701, Phase: "done", JobAlive: true, Restored: true, SetupDone: true, SetupRan: true,
		})
	})

	c1 := &fakeClient{
		existsQueue:         []struct{ exists, uncertain bool }{{false, false}},
		bootstrapOpHandlers: quietHandlers,
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, SetupDone: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}
	wd1, _, log1 := makeTestWatchdog(t, c1, func(c *config.RunConfig) {
		c.BootstrapTimeoutSec = 1200
		c.BootstrapStallTimeoutSec = 300
	})
	wd1.NowFn = func() time.Time { return now }
	wd1.SleepFn = func(_ context.Context, d time.Duration) bool {
		now = now.Add(d)
		return true
	}
	if rc, err := wd1.Run(context.Background()); err != nil || rc != 0 {
		t.Fatalf("quiet active setup must NOT be killed: rc=%d err=%v\nlog:\n%s", rc, err, log1.String())
	}
	if c1.killBootstrapCalls != 0 || len(c1.bootstrapScripts) != 1 {
		t.Fatalf("expected 0 kills and 1 bootstrap for active quiet setup, got kills=%d boots=%d", c1.killBootstrapCalls, len(c1.bootstrapScripts))
	}

	// H2 Part 2: Hung rclone in drive_restore emits `Transferred: 0 B / 10 GiB, 0%, 0 B/s, ETA -` every 10s
	// (so log_bytes & log_mtime_ns KEEP growing!), yet 0 bytes transfer -> MUST trigger stall kill at 5m!
	now2 := time.Date(2026, 12, 12, 2, 0, 0, 0, time.UTC)
	var rcloneHandlers []func(string) colab.CmdResult
	rcloneHandlers = append(rcloneHandlers, func(string) colab.CmdResult {
		return bootstrapOpOK(colab.BootstrapOpStatus{
			RunID: "run-001", PID: 702, Phase: "drive_restore", LogBytes: 100, LogMtimeNS: 1000,
			LogTail: "Transferred: 0 B / 10 GiB, 0%, 0 B/s, ETA -",
		})
	})
	for i := 1; i <= 30; i++ {
		lb := int64(100 + i*60)
		mt := int64(1000 + i*1000)
		rcloneHandlers = append(rcloneHandlers, func(string) colab.CmdResult {
			return bootstrapOpOK(colab.BootstrapOpStatus{
				RunID: "run-001", PID: 702, Phase: "drive_restore", LogBytes: lb, LogMtimeNS: mt,
				LogTail: "Transferred: 0 B / 10 GiB, 0%, 0 B/s, ETA -",
			})
		})
	}
	// Retry attempt 2 succeeds cleanly!
	rcloneHandlers = append(rcloneHandlers, func(string) colab.CmdResult {
		return bootstrapOpOK(colab.BootstrapOpStatus{
			RunID: "run-001", PID: 703, Phase: "done", JobAlive: true, Restored: true, SetupDone: true,
		})
	})

	c2 := &fakeClient{
		existsQueue:         []struct{ exists, uncertain bool }{{false, false}},
		bootstrapOpHandlers: rcloneHandlers,
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, SetupDone: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}
	wd2, _, log2 := makeTestWatchdog(t, c2, func(c *config.RunConfig) {
		c.BootstrapTimeoutSec = 2400
		c.BootstrapStallTimeoutSec = 300
	})
	wd2.NowFn = func() time.Time { return now2 }
	wd2.SleepFn = func(_ context.Context, d time.Duration) bool {
		now2 = now2.Add(d)
		return true
	}
	if rc, err := wd2.Run(context.Background()); err != nil || rc != 0 {
		t.Fatalf("hung 0 B/s rclone should stall-kill & recover on same VM: rc=%d err=%v\nlog:\n%s", rc, err, log2.String())
	}
	if c2.killBootstrapCalls != 1 || len(c2.bootstrapScripts) != 2 || c2.newCalls != 1 {
		t.Fatalf("expected 1 kill, 2 bootstrap starts, 1 VM for hung 0 B/s rclone; got kills=%d boots=%d news=%d",
			c2.killBootstrapCalls, len(c2.bootstrapScripts), c2.newCalls)
	}
}

func TestDetachedBootstrapStallClockPausedDuringFailingPolls(t *testing.T) {
	// M2 regression: 6 consecutive failing polls consume 6 minutes (> 5m stall timeout) while
	// the Jupyter kernel is temporarily wedged. Poll 7 succeeds -> stall clock MUST exclude
	// the failed-poll downtime and NOT kill the healthy remote worker!
	now := time.Date(2026, 12, 12, 1, 0, 0, 0, time.UTC)
	var handlers []func(string) colab.CmdResult
	handlers = append(handlers, func(string) colab.CmdResult {
		return bootstrapOpOK(colab.BootstrapOpStatus{
			RunID: "run-001", PID: 801, Phase: "setup", LogBytes: 128,
		})
	})
	for i := 0; i < 6; i++ {
		handlers = append(handlers, func(string) colab.CmdResult {
			now = now.Add(60 * time.Second) // each wedged kernel poll took 60s (6 * 60s = 6m > 5m!)
			return colab.CmdResult{ExitCode: 1, Stderr: "RuntimeError: Connection was lost."}
		})
	}
	// Poll 7 succeeds with same snapshot (no progress yet, only 10s of real healthy poll elapsed),
	// then Poll 8 completes!
	handlers = append(handlers, func(string) colab.CmdResult {
		return bootstrapOpOK(colab.BootstrapOpStatus{
			RunID: "run-001", PID: 801, Phase: "setup", LogBytes: 128,
		})
	})
	handlers = append(handlers, func(string) colab.CmdResult {
		return bootstrapOpOK(colab.BootstrapOpStatus{
			RunID: "run-001", PID: 801, Phase: "done", JobAlive: true, Restored: true, SetupDone: true,
		})
	})

	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{false, false}, // initial findActiveColabSession
			{true, false},  // SessionExists on poll failure 3
			{true, false},  // SessionExists on poll failure 4 (triggers RestartKernel)
			{true, false},  // SessionExists on poll failure 5
			{true, false},  // SessionExists on poll failure 6
		},
		bootstrapOpHandlers: handlers,
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, SetupDone: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.BootstrapTimeoutSec = 1800
		c.BootstrapStallTimeoutSec = 300
	})
	wd.NowFn = func() time.Time { return now }
	wd.SleepFn = func(_ context.Context, d time.Duration) bool {
		now = now.Add(d)
		return true
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected healthy worker to survive temporary poll failures without stall kill, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if client.killBootstrapCalls != 0 {
		t.Fatalf("must NOT kill worker due to failed-poll downtime (M2); kills=%d", client.killBootstrapCalls)
	}
	if client.restartKernelCalls != 1 {
		t.Fatalf("expected 1 RestartKernel on poll failure 4, got %d", client.restartKernelCalls)
	}
}

func TestDetachedBootstrapLocalOfflineDoesNotStopLiveVM(t *testing.T) {
	// M3 regression: freshly acquired VM hits local DNS offline during bootstrap start AND
	// SessionExists is uncertain AND stderr mentions requests/sessions.py + marker not found ->
	// ProvisionAndLaunch MUST return ErrLocalNetworkOffline and NEVER call StopSession on live VM!
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{false, false}, // initial findActiveColabSession -> acquire fresh VM
			{false, true},  // SessionExists uncertain (should not even be needed if returning early!)
		},
		bootstrapOpHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 1, Stderr: "requests/sessions.py: gaierror: [Errno 8] nodename nor servname provided"}
			},
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 1, Stderr: "requests/sessions.py: gaierror: [Errno 8] nodename nor servname provided"}
			},
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 1, Stderr: "requests/sessions.py: gaierror: [Errno 8] nodename nor servname provided"}
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, nil)
	rc, err := wd.Run(context.Background())
	if rc != 1 || !errors.Is(err, ErrLocalNetworkOffline) {
		t.Fatalf("expected ErrLocalNetworkOffline, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if client.stopCalls != 0 {
		t.Fatalf("M3 violation: must NEVER call StopSession on live VM during local network outage; stopCalls=%d", client.stopCalls)
	}
	if client.newCalls != 1 {
		t.Fatalf("expected only 1 VM acquisition (no duplicate allocation), got %d", client.newCalls)
	}
}

func TestDetachedBootstrapAdoptsExistingSameRunWorkerAndIgnoresExecLockBusy(t *testing.T) {
	// M1 + L5 regression: start returns an already-running op for the same run_id ("op-adopted"),
	// then polls hit local ErrExecLockBusy 10 times (must NOT abort or restart kernel!), then finish!
	now := time.Date(2026, 12, 12, 1, 0, 0, 0, time.UTC)
	var sawAdoptedPoll bool
	var handlers []func(string) colab.CmdResult
	handlers = append(handlers, func(string) colab.CmdResult {
		return bootstrapOpOK(colab.BootstrapOpStatus{
			OpID: "op-adopted-999", RunID: "run-001", PID: 909, Phase: "setup", LogBytes: 256,
		})
	})
	for i := 0; i < 10; i++ {
		handlers = append(handlers, func(code string) colab.CmdResult {
			if strings.Contains(code, `"op-adopted-999"`) {
				sawAdoptedPoll = true
			}
			return colab.CmdResult{ExitCode: -1, Err: colab.ErrExecLockBusy, Stderr: colab.ErrExecLockBusy.Error()}
		})
	}
	handlers = append(handlers, func(code string) colab.CmdResult {
		if !strings.Contains(code, `"op-adopted-999"`) {
			t.Errorf("expected poll script to poll adopted op_id op-adopted-999")
		}
		return bootstrapOpOK(colab.BootstrapOpStatus{
			OpID: "op-adopted-999", RunID: "run-001", PID: 909, Phase: "done", JobAlive: true, Restored: true, SetupDone: true,
		})
	})

	client := &fakeClient{
		existsQueue:         []struct{ exists, uncertain bool }{{false, false}},
		bootstrapOpHandlers: handlers,
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, SetupDone: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, nil)
	wd.NowFn = func() time.Time { return now }
	wd.SleepFn = func(_ context.Context, d time.Duration) bool {
		now = now.Add(d)
		return true
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected adopted op + ErrExecLockBusy tolerance to succeed, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if !sawAdoptedPoll {
		t.Fatalf("expected poll script to target adopted op_id op-adopted-999")
	}
	if client.restartKernelCalls != 0 || client.killBootstrapCalls != 0 {
		t.Fatalf("ErrExecLockBusy must NOT trigger kernel restart or stall kill; restarts=%d kills=%d",
			client.restartKernelCalls, client.killBootstrapCalls)
	}
}

func TestAdoptedVMLostDuringBootstrapTriggersPreemptionBackoffAndReacquires(t *testing.T) {
	// Exact reproduction of vector-draw-v5-t1 (v0.4.4, 01:58:26 -> 01:59:29):
	// Watchdog adopts an existing unbootstrapped G4 (`exists=true`, `acquiredFresh=false`),
	// detached bootstrap reaches phase=unpack_code, then Colab reclaims the G4 mid-bootstrap.
	// ProvisionAndLaunch MUST treat this as a pre-start capacity signal (RecordAccountEarlyLoss
	// + 2m backoff + single-racer mode + re-acquire) instead of returning a terminal error
	// that deletes the launchd supervisor unit!
	lockRoot := t.TempDir()
	now := time.Date(2026, 12, 12, 1, 58, 26, 0, time.UTC)
	var sleeps []time.Duration
	var round2GPUs []string
	var mu sync.Mutex

	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{true, false},  // 1. attachToLiveVM -> finds existing G4
			{true, false},  // 2. ProvisionAndLaunch -> finds existing G4 (exists=true, acquiredFresh=false!)
			{false, false}, // 3. bootstrap poll failure #3 SessionExists -> VM gone (wraps errVMVanished, skipping redundant check!)
		},
		newSessionFn: func(_ context.Context, _ string, gpu, _ string, _ bool) colab.CmdResult {
			mu.Lock()
			round2GPUs = append(round2GPUs, gpu)
			mu.Unlock()
			return colab.CmdResult{ExitCode: 0, Stdout: "Session READY."}
		},
		gpuCheckFn: func(_ string) colab.CmdResult {
			return colab.CmdResult{
				ExitCode: 0,
				Stdout:   `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA RTX PRO 6000 Blackwell Server Edition","vram_mib":97887,"restored":false,"setup_done":false}` + "\n",
			}
		},
		bootstrapOpHandlers: []func(string) colab.CmdResult{
			// Adopted G4 bootstrap start -> phase=rclone_install
			func(string) colab.CmdResult {
				return bootstrapOpOK(colab.BootstrapOpStatus{
					RunID: "run-001", PID: 1001, Phase: "rclone_install", LogBytes: 40,
				})
			},
			// Poll 1 -> phase=unpack_code
			func(string) colab.CmdResult {
				return bootstrapOpOK(colab.BootstrapOpStatus{
					RunID: "run-001", PID: 1001, Phase: "unpack_code", LogBytes: 449,
				})
			},
			// Polls 2, 3, 4 -> Colab reclaimed adopted G4 mid-bootstrap!
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 1, Stderr: "[colab] Session 'testjob' not found."}
			},
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 1, Stderr: "[colab] Session 'testjob' not found."}
			},
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 1, Stderr: "[colab] Session 'testjob' not found."}
			},
			// Re-acquired fresh G4 bootstrap -> succeeds!
			func(string) colab.CmdResult {
				return bootstrapOpOK(colab.BootstrapOpStatus{
					RunID: "run-001", PID: 2002, Phase: "done", JobAlive: true, SyncAlive: true,
					Restored: true, SetupDone: true, LogTail: "[bootstrap] started tmux session 'job'.",
				})
			},
		},
		execHandlers: []func(string) colab.CmdResult{
			// 1. attachToLiveVM probe: adopted G4 has no running tmux job yet.
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: false, SetupDone: false})
			},
			// 2. Main loop probe after re-acquired VM bootstraps: job finishes cleanly!
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, SetupDone: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}

	wd, alerts, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.GPU = "G4,A100:high-mem"
		c.MinVRAMGB = 75
		c.AcquireParallel = true
		c.AcquireRetries = 0 // infinite retries, matching supervised production runs
		c.MaxRestarts = 0    // pre-start loss is a capacity signal, NOT a job restart!
	})
	wd.AttachIfRunning = true
	wd.AccountLockRoot = lockRoot
	wd.NowFn = func() time.Time { return now }
	wd.SleepFn = func(_ context.Context, d time.Duration) bool {
		sleeps = append(sleeps, d)
		now = now.Add(d)
		return true
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("adopted VM lost during bootstrap MUST back off and re-acquire (not terminate supervision!), got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	logs := logBuf.String()
	if !strings.Contains(logs, "VM lost during bootstrap before job started (unbootstrapped adopted VM on account=") {
		t.Fatalf("expected unbootstrapped adopted-VM pre-start loss warning in log:\n%s", logs)
	}
	if !strings.Contains(logs, `account "default" in single-racer mode`) {
		t.Fatalf("expected single-racer mode after adopted pre-start loss:\n%s", logs)
	}
	if len(round2GPUs) != 1 || round2GPUs[0] != "G4" {
		t.Fatalf("expected re-acquire under single-racer mode to probe ONLY G4, got %v", round2GPUs)
	}
	found2m := false
	for _, d := range sleeps {
		if d == 2*time.Minute {
			found2m = true
		}
	}
	if !found2m {
		t.Fatalf("expected 2m preemption backoff sleep, got %v", sleeps)
	}
	if !strings.Contains(strings.Join(*alerts, "\n"), "Early Pre-Start VM Loss") {
		t.Fatalf("expected Early Pre-Start VM Loss notification, got %v", *alerts)
	}
}

func TestAdoptedVMVanishedDuringGPUVerificationRecoversInsteadOfFailing(t *testing.T) {
	// If an adopted VM disappears between findActiveColabSession and verifyLiveVMRequirements
	// (probeGPU returns Session not found), ProvisionAndLaunch must treat it as pre-start VM
	// loss and re-acquire instead of failing with "refusing to tear down live VM without --reprovision"!
	lockRoot := t.TempDir()
	now := time.Date(2026, 12, 12, 2, 0, 0, 0, time.UTC)
	gpuCalls := 0

	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{true, false},  // 1. ProvisionAndLaunch finds existing session
			{false, false}, // 2. vmVanishedBeforeJobStart confirms session is gone!
		},
		gpuCheckFn: func(_ string) colab.CmdResult {
			gpuCalls++
			if gpuCalls == 1 {
				return colab.CmdResult{ExitCode: 1, Stderr: "[colab] Session 'testjob' not found."}
			}
			return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA A100-SXM4-80GB","vram_mib":81920}` + "\n"}
		},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, SetupDone: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.GPU = "A100:high-mem"
		c.MinVRAMGB = 75
		c.Reprovision = false // must NOT falsely trip "refusing to tear down live VM without --reprovision"!
	})
	wd.AccountLockRoot = lockRoot
	wd.NowFn = func() time.Time { return now }
	wd.SleepFn = func(_ context.Context, d time.Duration) bool {
		now = now.Add(d)
		return true
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected vanished adopted VM during GPU check to back off & re-acquire, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if client.newCalls != 1 {
		t.Fatalf("expected 1 fresh VM acquisition after vanished adopted VM, got %d", client.newCalls)
	}
	if !strings.Contains(logBuf.String(), "VM lost during GPU verification before job started") {
		t.Fatalf("expected GPU-verification pre-start loss warning:\n%s", logBuf.String())
	}
}

func TestAdoptedVMWithBrokenSetupStillFailsFastWhenVMIsAlive(t *testing.T) {
	// Negative control: when an adopted VM is STILL ALIVE on Colab and bootstrap fails because
	// the user's --setup command exited non-zero, ProvisionAndLaunch must fail fast instead of
	// misclassifying it as a vanished VM capacity signal!
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{true, false}, // 1. ProvisionAndLaunch adopts live VM
			{true, false}, // 2. vmVanishedBeforeJobStart confirms VM is STILL ALIVE!
		},
		bootstrapOpHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return bootstrapOpOK(colab.BootstrapOpStatus{
					RunID: "run-001", PID: 901, Phase: "error", ExitCode: 1,
					Error: "cmd failed (rc=1): uv pip install broken-pkg",
				})
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.Setup = "uv pip install broken-pkg"
		c.AcquireRetries = 0
	})
	rc, err := wd.Run(context.Background())
	if rc != 1 || err == nil || !strings.Contains(err.Error(), "uv pip install broken-pkg") {
		t.Fatalf("expected fast failure on live VM setup error, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if client.newCalls != 0 {
		t.Fatalf("must NOT reprovision when VM is alive and --setup failed; newCalls=%d", client.newCalls)
	}
}

func TestAdoptedVMUncertainSessionExistsReturnsRetryableOffline(t *testing.T) {
	// High #1 regression: if an adopted VM fails bootstrap (or GPU check) AND SessionExists is
	// uncertain (e.g. Colab API 5xx), ProvisionAndLaunch must return ErrLocalNetworkOffline
	// (retryable EX_TEMPFAIL under supervision) instead of a terminal error that deletes launchd!
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{true, false}, // 1. ProvisionAndLaunch finds existing session
			{false, true}, // 2. vmVanishedBeforeJobStart -> SessionExists uncertain (API 5xx)
		},
		bootstrapOpHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 1, Stderr: "upstream HTTP 502 Bad Gateway"}
			},
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 1, Stderr: "upstream HTTP 502 Bad Gateway"}
			},
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 1, Stderr: "upstream HTTP 502 Bad Gateway"}
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.AcquireRetries = 0
	})
	rc, err := wd.Run(context.Background())
	if rc != 1 || !errors.Is(err, ErrLocalNetworkOffline) {
		t.Fatalf("expected retryable ErrLocalNetworkOffline on uncertain SessionExists, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if client.stopCalls != 0 || client.newCalls != 0 {
		t.Fatalf("must NOT StopSession or reprovision while SessionExists is uncertain; stops=%d news=%d", client.stopCalls, client.newCalls)
	}
}

func TestWarmRestoredVMVanishedDuringBootstrapReacquiresWithoutEarlyLossStreak(t *testing.T) {
	// Medium #3 regression: an older warm VM (restored=true, !acquiredFresh, vmAcquiredAt zero)
	// that gets reclaimed during a relaunch bootstrap must re-acquire a fresh VM cleanly (keeping
	// supervision alive!) WITHOUT recording an early-preemption streak or single-racer cooldown
	// that would penalize sibling sessions on the same account.
	lockRoot := t.TempDir()
	now := time.Date(2026, 12, 12, 2, 10, 0, 0, time.UTC)
	var sleeps []time.Duration

	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{true, false},  // 1. ProvisionAndLaunch reuses warm restored VM
			{false, false}, // 2. bootstrap poll #3 confirms warm VM vanished
		},
		gpuCheckFn: func(_ string) colab.CmdResult {
			return colab.CmdResult{
				ExitCode: 0,
				Stdout:   `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA A100-SXM4-80GB","vram_mib":81920,"restored":true,"setup_done":true}` + "\n",
			}
		},
		bootstrapOpHandlers: []func(string) colab.CmdResult{
			// Start bootstrap on warm VM -> succeeds
			func(string) colab.CmdResult {
				return bootstrapOpOK(colab.BootstrapOpStatus{
					RunID: "run-001", PID: 301, Phase: "unpack_code", LogBytes: 120,
				})
			},
			// 3 polls fail -> VM reclaimed!
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 1, Stderr: "[colab] Session 'testjob' not found."}
			},
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 1, Stderr: "[colab] Session 'testjob' not found."}
			},
			func(string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 1, Stderr: "[colab] Session 'testjob' not found."}
			},
			// Re-acquired fresh VM bootstraps cleanly!
			func(string) colab.CmdResult {
				return bootstrapOpOK(colab.BootstrapOpStatus{
					RunID: "run-001", PID: 302, Phase: "done", JobAlive: true, SyncAlive: true,
					Restored: true, SetupDone: true,
				})
			},
		},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, SetupDone: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}

	wd, alerts, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.GPU = "A100:high-mem"
		c.MinVRAMGB = 75
		c.AcquireRetries = 0
	})
	wd.AccountLockRoot = lockRoot
	wd.NowFn = func() time.Time { return now }
	wd.SleepFn = func(_ context.Context, d time.Duration) bool {
		sleeps = append(sleeps, d)
		now = now.Add(d)
		return true
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected warm restored VM vanish to re-acquire cleanly, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if client.newCalls != 1 {
		t.Fatalf("expected 1 fresh VM acquisition, got %d", client.newCalls)
	}
	if !strings.Contains(logBuf.String(), "existing/warm VM lost during bootstrap before job started") {
		t.Fatalf("expected warm-VM recovery log, got:\n%s", logBuf.String())
	}
	// Must NOT have bumped the account's early-preemption streak or slept 2m!
	for _, d := range sleeps {
		if d >= time.Minute {
			t.Fatalf("warm restored VM loss must NOT trigger 2m early-preemption backoff; sleeps=%v", sleeps)
		}
	}
	if ps := colab.LoadAccountPreemptState(lockRoot, "default"); ps.ConsecutiveLosses != 0 {
		t.Fatalf("warm restored VM loss must NOT increment early-loss streak; got %+v", ps)
	}
	if strings.Contains(strings.Join(*alerts, "\n"), "Early Pre-Start VM Loss") {
		t.Fatalf("warm restored VM loss must NOT fire Early Pre-Start VM Loss alert; alerts=%v", *alerts)
	}
}

func TestDeadRuntimeProxyNewConnectionErrorClassifiedAsVanishedAndReacquires(t *testing.T) {
	// Medium #4 regression: when a reclaimed VM's dead runtime proxy causes Upload (or bootstrap
	// poll) to fail with NewConnectionError / Failed to resolve while the Colab API itself IS
	// reachable and SessionExists returns (false, false), watchdog must classify it as errVMVanished
	// and re-acquire instead of misclassifying it as ErrLocalNetworkOffline!
	lockRoot := t.TempDir()
	now := time.Date(2026, 12, 12, 2, 15, 0, 0, time.UTC)
	uploadTry := 0

	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{false, false}, // 1. initial acquire fresh VM
			{false, false}, // 2. classifyUploadError cross-check -> Colab API says VM is GONE!
		},
		uploadFn: func(_, _, _ string) colab.CmdResult {
			uploadTry++
			if uploadTry == 1 {
				return colab.CmdResult{
					ExitCode: 1,
					Stderr:   "requests.exceptions.ConnectionError: HTTPSConnectionPool(host='dead-vm.googleusercontent.com'): Failed to establish a new connection: [Errno 8] nodename nor servname provided",
				}
			}
			return colab.CmdResult{ExitCode: 0}
		},
		execHandlers: []func(string) colab.CmdResult{
			func(string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: true, SetupDone: true, StatusRun: "run-001", ExitCode: intPtr(0)})
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.NoDriveSync = false
		c.RcloneConfig = filepath.Join(t.TempDir(), "rclone.conf")
		if err := os.WriteFile(c.RcloneConfig, []byte("[gdrive]\ntype = drive\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		c.AcquireRetries = 0
	})
	wd.AccountLockRoot = lockRoot
	wd.NowFn = func() time.Time { return now }
	wd.SleepFn = func(_ context.Context, d time.Duration) bool {
		now = now.Add(d)
		return true
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected dead-proxy NewConnectionError + SessionExists=false to classify as vanished & re-acquire, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if client.newCalls != 2 {
		t.Fatalf("expected 2 VM acquisitions (initial + re-acquire after vanished upload), got %d", client.newCalls)
	}
	if !strings.Contains(logBuf.String(), "VM lost during bootstrap before job started") {
		t.Fatalf("expected pre-start loss recovery log, got:\n%s", logBuf.String())
	}
}

func TestGPUVerificationExecLockBusyReturnsRetryableLockBusy(t *testing.T) {
	// Low #7 regression: local exec.lock contention during GPU verification must return
	// colab.ErrExecLockBusy (retryable EX_TEMPFAIL under supervision) and NEVER abort with
	// "refusing to tear down live VM without --reprovision".
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{true, false}, // ProvisionAndLaunch adopts live VM
		},
		gpuCheckFn: func(_ string) colab.CmdResult {
			return colab.CmdResult{ExitCode: -1, Err: colab.ErrExecLockBusy}
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.GPU = "A100:high-mem"
		c.MinVRAMGB = 75
		c.Reprovision = false
	})
	wd.SleepFn = func(_ context.Context, _ time.Duration) bool { return true }

	rc, err := wd.Run(context.Background())
	if rc != 1 || !errors.Is(err, colab.ErrExecLockBusy) {
		t.Fatalf("expected retryable colab.ErrExecLockBusy, got rc=%d err=%v\nlog:\n%s", rc, err, logBuf.String())
	}
	if client.stopCalls != 0 || client.newCalls != 0 {
		t.Fatalf("must NOT stop or reprovision live VM on exec.lock contention; stops=%d news=%d", client.stopCalls, client.newCalls)
	}
}

func TestTryReattachExistingVMVanishedDuringGPUCheckFallsThroughToAcquire(t *testing.T) {
	// High #2 regression: if tryReattachExistingVM finds an existing session whose VM vanishes
	// right before verifyLiveVMRequirements, it must return (false, false, nil) so acquireVM
	// proceeds cleanly instead of failing fatally.
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{true, false},  // 1. tryReattachExistingVM -> findActiveColabSession finds session
			{false, false}, // 2. probeGPUWithClientStatus -> SessionExists confirms vanished
		},
		gpuCheckFn: func(_ string) colab.CmdResult {
			return colab.CmdResult{ExitCode: 1, Stderr: "[colab] Session 'testjob' not found."}
		},
	}

	wd, _, _ := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.GPU = "G4"
		c.MinVRAMGB = 75
	})
	wd.SleepFn = func(_ context.Context, _ time.Duration) bool { return true }

	reatt, warmOK, err := wd.tryReattachExistingVM(context.Background())
	if err != nil || reatt || warmOK {
		t.Fatalf("expected vanished VM in tryReattachExistingVM to return (false, false, nil), got (%v, %v, %v)", reatt, warmOK, err)
	}
}

func TestAttachToLiveVMVanishedDuringProbeOrGPUCheckFallsBackAndReportsCleanAttachOnlyError(t *testing.T) {
	// 1) AttachIfRunning: dead-proxy NewConnectionError during attach probe when SessionExists=false
	// falls back cleanly to provision/acquire (returns false, false, nil) instead of ErrLocalNetworkOffline.
	t.Run("probe_dead_proxy_falls_back", func(t *testing.T) {
		client := &fakeClient{
			existsQueue: []struct{ exists, uncertain bool }{
				{true, false},  // findActiveColabSession
				{false, false}, // SessionExists cross-check confirms VM gone
			},
			execHandlers: []func(string) colab.CmdResult{
				func(string) colab.CmdResult {
					return colab.CmdResult{ExitCode: 1, Stderr: "NewConnectionError: Failed to establish a new connection"}
				},
				func(string) colab.CmdResult {
					return colab.CmdResult{ExitCode: 1, Stderr: "NewConnectionError: Failed to establish a new connection"}
				},
				func(string) colab.CmdResult {
					return colab.CmdResult{ExitCode: 1, Stderr: "NewConnectionError: Failed to establish a new connection"}
				},
			},
		}
		wd, _, _ := makeTestWatchdog(t, client, nil)
		wd.AttachIfRunning = true
		wd.SleepFn = func(_ context.Context, _ time.Duration) bool { return true }
		attached, skip, err := wd.attachToLiveVM(context.Background(), nil, &config.SessionState{})
		if err != nil || attached || skip {
			t.Fatalf("expected fallback (false, false, nil), got (%v, %v, %v)", attached, skip, err)
		}
	})

	// 2) AttachIfRunning: VM vanishes during attach GPU check -> falls back to provision/acquire.
	t.Run("gpu_check_vanished_falls_back", func(t *testing.T) {
		client := &fakeClient{
			existsQueue: []struct{ exists, uncertain bool }{
				{true, false},  // findActiveColabSession
				{false, false}, // probeGPUWithClientStatus SessionExists confirms VM gone
			},
			execHandlers: []func(string) colab.CmdResult{
				func(string) colab.CmdResult {
					return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: true})
				},
			},
			gpuCheckFn: func(_ string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 1, Stderr: "[colab] Session 'testjob' not found."}
			},
		}
		wd, _, _ := makeTestWatchdog(t, client, func(c *config.RunConfig) {
			c.GPU = "G4"
			c.MinVRAMGB = 75
		})
		wd.AttachIfRunning = true
		wd.SleepFn = func(_ context.Context, _ time.Duration) bool { return true }
		attached, skip, err := wd.attachToLiveVM(context.Background(), nil, &config.SessionState{})
		if err != nil || attached || skip {
			t.Fatalf("expected fallback (false, false, nil), got (%v, %v, %v)", attached, skip, err)
		}
	})

	// 3) AttachOnly: VM vanishes during attach GPU check -> reports clean vanished error (NOT "refusing to tear down").
	t.Run("attach_only_gpu_check_vanished_wording", func(t *testing.T) {
		client := &fakeClient{
			existsQueue: []struct{ exists, uncertain bool }{
				{true, false},  // findActiveColabSession
				{false, false}, // probeGPUWithClientStatus SessionExists confirms VM gone
			},
			execHandlers: []func(string) colab.CmdResult{
				func(string) colab.CmdResult {
					return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: true})
				},
			},
			gpuCheckFn: func(_ string) colab.CmdResult {
				return colab.CmdResult{ExitCode: 1, Stderr: "[colab] Session 'testjob' not found."}
			},
		}
		wd, _, _ := makeTestWatchdog(t, client, func(c *config.RunConfig) {
			c.GPU = "G4"
			c.MinVRAMGB = 75
		})
		wd.AttachOnly = true
		wd.SleepFn = func(_ context.Context, _ time.Duration) bool { return true }
		_, _, err := wd.attachToLiveVM(context.Background(), nil, &config.SessionState{})
		if err == nil || !strings.Contains(err.Error(), "is no longer active during attach") || strings.Contains(err.Error(), "refusing to tear down") {
			t.Fatalf("expected clean vanished-session attach error, got: %v", err)
		}
	})
}

func TestBootstrapReuploadsDriveConfigWhenAdoptedVMMissingIt(t *testing.T) {
	var uploadedRemotePaths []string
	var bootScripts []string
	client := &fakeClient{
		uploadFn: func(_, _, remotePath string) colab.CmdResult {
			uploadedRemotePaths = append(uploadedRemotePaths, remotePath)
			return colab.CmdResult{ExitCode: 0}
		},
		bootstrapOpHandlers: []func(code string) colab.CmdResult{
			// First bootstrap attempt (warm reuse without re-uploading config) fails with "drive config missing"
			func(code string) colab.CmdResult {
				bootScripts = append(bootScripts, code)
				return bootstrapOpOK(colab.BootstrapOpStatus{
					Phase: "error",
					Error: "drive config missing at /root/.config/colab-runner/drive.conf",
				})
			},
			// Second bootstrap attempt after watchdog uploads /content/.colab_runner_drive.conf succeeds!
			func(code string) colab.CmdResult {
				bootScripts = append(bootScripts, code)
				return bootstrapOpOK(colab.BootstrapOpStatus{
					Phase:     "done",
					JobAlive:  true,
					SyncAlive: true,
					Restored:  true,
				})
			},
		},
	}

	confFile := filepath.Join(t.TempDir(), "rclone.conf")
	if err := os.WriteFile(confFile, []byte("[gdrive]\ntype = drive\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	wd, _, _ := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.NoDriveSync = false
		c.RcloneConfig = confFile
		c.Remote = "gdrive:colab-work/test"
	})
	wd.SleepFn = func(_ context.Context, _ time.Duration) bool { return true }
	// Simulate an adopted VM where watchdog initially assumed credentials were already on the VM.
	wd.rcloneUploaded = true

	if err := wd.bootstrapAndStartJob(context.Background(), true, false); err != nil {
		t.Fatalf("expected bootstrapAndStartJob to auto-upload missing Drive config and succeed, got: %v", err)
	}
	if len(uploadedRemotePaths) != 1 || uploadedRemotePaths[0] != "/content/.colab_runner_drive.conf" {
		t.Fatalf("expected exactly 1 upload to /content/.colab_runner_drive.conf, got %v", uploadedRemotePaths)
	}
	if len(bootScripts) != 2 {
		t.Fatalf("expected 2 bootstrap invocations (initial + retry), got %d", len(bootScripts))
	}
	if !strings.Contains(bootScripts[0], `\"rclone_conf_up\":false`) {
		t.Fatalf("expected first bootstrap script to have rclone_conf_up:false")
	}
	if !strings.Contains(bootScripts[1], `\"rclone_conf_up\":true`) {
		t.Fatalf("expected retry bootstrap script to have rclone_conf_up:true")
	}
	if !wd.rcloneUploaded {
		t.Fatalf("expected wd.rcloneUploaded=true after successful upload + retry")
	}
}

func TestProvisionFailsFastBeforeAcquiringVMWhenDriveConfigMissingClientID(t *testing.T) {
	client := &fakeClient{}
	badConf := filepath.Join(t.TempDir(), "rclone.conf")
	if err := os.WriteFile(badConf, []byte("[gdrive]\ntype = drive\ntoken = {\"access_token\":\"a\",\"refresh_token\":\"r\"}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	wd, _, _ := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.NoDriveSync = false
		c.RcloneConfig = badConf
		c.Remote = "gdrive:colab-work/test"
	})

	err := wd.ProvisionAndLaunch(context.Background(), false)
	if err == nil || !strings.Contains(err.Error(), "missing client_id") {
		t.Fatalf("expected ProvisionAndLaunch to fail fast on missing client_id, got: %v", err)
	}
	if client.newCalls != 0 {
		t.Fatalf("ProvisionAndLaunch must NOT acquire any Colab VM when Drive config is invalid; newCalls=%d", client.newCalls)
	}
}

func TestBootstrapFailureHoldsLiveVMWarmWithHeartbeatsAndAutoRecoversOnConfUpdate(t *testing.T) {
	confPath := filepath.Join(t.TempDir(), "rclone.conf")
	writeConf := func(tok string) {
		t.Helper()
		content := fmt.Sprintf("[gdrive]\ntype = drive\nclient_id = cid-1\nclient_secret = csec-1\ntoken = {\"access_token\":\"old\",\"refresh_token\":%q}\n", tok)
		if err := os.WriteFile(confPath, []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	writeConf("revoked-refresh-token")

	var (
		mu             sync.Mutex
		uploadContents []string
		probeCount     int
		authHealthy    = false
		bootCount      int
		now            = time.Date(2026, 12, 24, 14, 47, 50, 0, time.UTC)
	)
	var wd *Watchdog

	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{false, false}, // initial findActiveColabSession -> acquire fresh VM
		},
		gpuCheckFn: func(_ string) colab.CmdResult {
			return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA RTX PRO 6000 Blackwell Server Edition","vram_mib":97887}` + "\n"}
		},
		uploadFn: func(_, localPath, remotePath string) colab.CmdResult {
			if remotePath == "/content/.colab_runner_drive.conf" {
				b, _ := os.ReadFile(localPath)
				mu.Lock()
				uploadContents = append(uploadContents, string(b))
				mu.Unlock()
			}
			return colab.CmdResult{ExitCode: 0}
		},
		bootstrapOpHandlers: []func(string) colab.CmdResult{
			// Attempt 1: exact Drive invalid_grant error from the 2026-12-24 incident!
			func(_ string) colab.CmdResult {
				mu.Lock()
				bootCount++
				mu.Unlock()
				return bootstrapOpOK(colab.BootstrapOpStatus{
					Phase: "error",
					Error: `drive remote check failed (rc=1): error: OAuth refresh failed (HTTP 400): {"error":"invalid_grant","error_description":"Token has been expired or revoked."}`,
				})
			},
			// Attempt 2: after user runs `rclone config reconnect gdrive:`, auto-retry succeeds on SAME VM!
			func(_ string) colab.CmdResult {
				mu.Lock()
				bootCount++
				mu.Unlock()
				return bootstrapOpOK(colab.BootstrapOpStatus{
					Phase:     "done",
					JobAlive:  true,
					SyncAlive: true,
					Restored:  true,
				})
			},
		},
		execHandlers: []func(string) colab.CmdResult{
			// Probe 1 during bootstrap_failed warm hold: VM alive, no tmux job yet.
			func(_ string) colab.CmdResult {
				mu.Lock()
				probeCount++
				mu.Unlock()
				st, _ := wd.Store.LoadState()
				if st == nil || st.Status != "bootstrap_failed" || st.VMState != "idle" {
					t.Errorf("expected status=bootstrap_failed vm_state=idle during warm hold, got %+v", st)
				}
				// Verify queued job was NOT popped while in bootstrap_failed hold!
				q, _ := wd.Store.LoadQueue()
				if q == nil || len(q.Jobs) != 1 {
					t.Errorf("expected queued job untouched during bootstrap_failed hold, got %+v", q)
				}
				// Simulate user running `rclone config reconnect gdrive:` right after probe 1!
				writeConf("fresh-reconnected-token")
				mu.Lock()
				authHealthy = true
				mu.Unlock()
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: false})
			},
			// Probe 2 after automatic recovery: job is now running and completes exit 0!
			func(_ string) colab.CmdResult {
				mu.Lock()
				probeCount++
				mu.Unlock()
				st, _ := wd.Store.LoadState()
				if st == nil || st.Status != "running" || st.VMState != "running" {
					t.Errorf("expected status=running vm_state=running after auto-recovery, got %+v", st)
				}
				return probeOK(colab.ProbeResult{
					Heartbeat:  true,
					JobAlive:   false,
					Restored:   true,
					StatusRun:  wd.Cfg.RunID,
					ExitCode:   intPtr(0),
					FinishedAt: now.UTC().Format(time.RFC3339),
				})
			},
			// Probe 3 for the queued follow-up job that popped after initial job succeeded!
			func(_ string) colab.CmdResult {
				mu.Lock()
				probeCount++
				mu.Unlock()
				return probeOK(colab.ProbeResult{
					Heartbeat:  true,
					JobAlive:   false,
					Restored:   true,
					StatusRun:  wd.Cfg.RunID,
					ExitCode:   intPtr(0),
					FinishedAt: now.UTC().Format(time.RFC3339),
				})
			},
		},
	}

	wd, alerts, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.NoDriveSync = false
		c.RcloneConfig = confPath
		c.Remote = "gdrive:colab-work/vector-draw-v6-g4a"
		c.GPU = "G4"
		c.MinVRAMGB = 75
		c.IdleTimeoutSec = 36000 // 10h
		c.AllowLongIdle = true
		c.PollInterval = 60
		c.HeartbeatInterval = 60
	})
	wd.DriveConfPollInterval = 30 * time.Second
	wd.DriveAuthCheckFn = func(_ context.Context, _, _ string) error {
		mu.Lock()
		ok := authHealthy
		mu.Unlock()
		if !ok {
			return &colab.DriveAuthError{Remote: "gdrive", Code: "invalid_grant", Detail: "Token has been expired or revoked.", Permanent: true}
		}
		return nil
	}
	wd.NowFn = func() time.Time {
		mu.Lock()
		defer mu.Unlock()
		return now
	}
	// Enqueue a follow-up job to prove it is NOT popped during bootstrap_failed, then runs after recovery!
	if _, err := wd.Store.EnqueueJob(config.JobSpec{ID: "q-next", Cmd: "echo queued-ok"}); err != nil {
		t.Fatal(err)
	}
	sleepCalls := 0
	wd.SleepFn = func(_ context.Context, d time.Duration) bool {
		mu.Lock()
		sleepCalls++
		now = now.Add(d)
		// Once both initial job and queued job finished and entered normal idle, advance past 10h TTL to end test cleanly!
		if sleepCalls >= 8 {
			now = now.Add(11 * time.Hour)
		}
		mu.Unlock()
		return true
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected Run to auto-recover on same live VM and complete rc=0, got rc=%d err=%v\nlogs:\n%s", rc, err, logBuf.String())
	}
	if client.newCalls != 1 {
		t.Fatalf("CRITICAL: expected exactly 1 VM acquisition (zero reprovisions!), got newCalls=%d", client.newCalls)
	}
	mu.Lock()
	gotUploads := append([]string(nil), uploadContents...)
	gotProbes := probeCount
	mu.Unlock()
	if len(gotUploads) < 2 {
		t.Fatalf("expected >=2 Drive config uploads (initial revoked + refreshed auto-retry), got %d", len(gotUploads))
	}
	if !strings.Contains(gotUploads[0], "revoked-refresh-token") || !strings.Contains(gotUploads[1], "fresh-reconnected-token") {
		t.Fatalf("expected second upload to push refreshed token; uploads=%v", gotUploads)
	}
	if gotProbes < 2 {
		t.Fatalf("expected live heartbeats during bootstrap_failed warm hold + running phase, got %d probes", gotProbes)
	}
	allAlerts := strings.Join(*alerts, "\n")
	if !strings.Contains(allAlerts, "Drive OAuth Expired") {
		t.Fatalf("expected immediate Drive OAuth Expired hold notification, got:\n%s", allAlerts)
	}
	if !strings.Contains(allAlerts, "Recovered on Same Live VM") {
		t.Fatalf("expected auto-recovery notification, got:\n%s", allAlerts)
	}
}

func TestBootstrapFailureHoldsVMWarmAndAcceptsReplaceWithRefreshedDriveConf(t *testing.T) {
	confPath := filepath.Join(t.TempDir(), "rclone.conf")
	writeConf := func(tok string) {
		t.Helper()
		content := fmt.Sprintf("[gdrive]\ntype = drive\nclient_id = cid-1\nclient_secret = csec-1\ntoken = {\"access_token\":\"old\",\"refresh_token\":%q}\n", tok)
		if err := os.WriteFile(confPath, []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	writeConf("revoked-tok")

	var (
		mu             sync.Mutex
		uploadContents []string
		cmdID          string
		sentReplace    bool
		now            = time.Date(2026, 12, 24, 15, 0, 0, 0, time.UTC)
	)
	var wd *Watchdog

	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{false, false}, // initial findActiveColabSession -> acquire fresh VM
			{true, false},  // vmVanishedBeforeJobStart confirms VM is STILL LIVE!
		},
		gpuCheckFn: func(_ string) colab.CmdResult {
			return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA RTX PRO 6000 Blackwell Server Edition","vram_mib":97887}` + "\n"}
		},
		uploadFn: func(_, localPath, remotePath string) colab.CmdResult {
			if remotePath == "/content/.colab_runner_drive.conf" {
				b, _ := os.ReadFile(localPath)
				mu.Lock()
				uploadContents = append(uploadContents, string(b))
				mu.Unlock()
			}
			return colab.CmdResult{ExitCode: 0}
		},
		bootstrapOpHandlers: []func(string) colab.CmdResult{
			// Initial bootstrap fails with a non-auth setup error (auto-watcher does NOT fire; user uses --replace!)
			func(_ string) colab.CmdResult {
				return bootstrapOpOK(colab.BootstrapOpStatus{
					Phase: "error",
					Error: "cmd failed (rc=1): pip install broken-pkg",
				})
			},
			// Replacement job succeeds on the SAME live VM!
			func(_ string) colab.CmdResult {
				return bootstrapOpOK(colab.BootstrapOpStatus{
					Phase:     "done",
					JobAlive:  true,
					SyncAlive: true,
					Restored:  true,
				})
			},
		},
		execHandlers: []func(string) colab.CmdResult{
			// Probe 1 during bootstrap_failed warm hold: update rclone.conf AND send ActionReplace!
			func(_ string) colab.CmdResult {
				mu.Lock()
				if !sentReplace {
					sentReplace = true
					mu.Unlock()
					writeConf("new-token-before-replace")
					id := "cmd-replace-bootstrap-hold"
					err := wd.Store.WriteCommand(&config.ControlCommand{
						ID:     id,
						Action: config.ActionReplace,
						Job: &config.JobSpec{
							ID:  "j-fix-1",
							Cmd: "python fixed_train.py",
						},
					})
					if err != nil {
						t.Errorf("WriteCommand replace: %v", err)
					}
					mu.Lock()
					cmdID = id
					mu.Unlock()
				} else {
					mu.Unlock()
				}
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: false})
			},
			// Probe 2 after replacement job launched: exits 0!
			func(_ string) colab.CmdResult {
				return probeOK(colab.ProbeResult{
					Heartbeat:  true,
					JobAlive:   false,
					Restored:   true,
					StatusRun:  wd.Cfg.RunID,
					ExitCode:   intPtr(0),
					FinishedAt: now.UTC().Format(time.RFC3339),
				})
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.NoDriveSync = false
		c.RcloneConfig = confPath
		c.Remote = "gdrive:colab-work/test"
		c.IdleTimeoutSec = 1800
	})
	wd.DriveAuthCheckFn = func(_ context.Context, _, _ string) error { return nil }
	wd.NowFn = func() time.Time {
		mu.Lock()
		defer mu.Unlock()
		return now
	}
	ticks := 0
	wd.SleepFn = func(_ context.Context, d time.Duration) bool {
		mu.Lock()
		ticks++
		now = now.Add(d)
		if ticks >= 5 {
			now = now.Add(2 * time.Hour)
		}
		mu.Unlock()
		return true
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected replace on bootstrap_failed warm VM to succeed, got rc=%d err=%v\nlogs:\n%s", rc, err, logBuf.String())
	}
	if client.newCalls != 1 {
		t.Fatalf("expected 1 VM acquisition (same VM reused), got %d", client.newCalls)
	}
	mu.Lock()
	gotUploads := append([]string(nil), uploadContents...)
	gotCmdID := cmdID
	mu.Unlock()
	if len(gotUploads) != 2 || !strings.Contains(gotUploads[1], "new-token-before-replace") {
		t.Fatalf("expected replace to detect updated rclone.conf and re-upload it, got %d uploads: %v", len(gotUploads), gotUploads)
	}
	ack, found, err := wd.Store.ReadAck(gotCmdID)
	if err != nil || !found || ack == nil || !ack.OK {
		t.Fatalf("expected OK replace ack, got ack=%+v found=%v err=%v", ack, found, err)
	}
}

func TestBootstrapFailureIdleTimeoutExpiresStopsVMCleanlyWithoutSync(t *testing.T) {
	var (
		mu       sync.Mutex
		now      = time.Date(2026, 12, 24, 16, 0, 0, 0, time.UTC)
		stopSync []bool
	)
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{false, false}, // initial findActiveColabSession -> acquire fresh VM
			{true, false},  // vmVanishedBeforeJobStart confirms VM is STILL LIVE!
		},
		bootstrapOpHandlers: []func(string) colab.CmdResult{
			func(_ string) colab.CmdResult {
				return bootstrapOpOK(colab.BootstrapOpStatus{
					Phase: "error",
					Error: "setup script exited 1",
				})
			},
		},
		execHandlers: []func(string) colab.CmdResult{
			func(_ string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: false})
			},
		},
		stopOpHandlers: []func(code string) colab.CmdResult{
			func(code string) colab.CmdResult {
				mu.Lock()
				stopSync = append(stopSync, strings.Contains(code, `\"do_sync\":true`))
				mu.Unlock()
				return stopOpOK(colab.StopOpStatus{Phase: "done", JobAlive: false, SyncAlive: false})
			},
		},
	}

	confPath := filepath.Join(t.TempDir(), "rclone.conf")
	_ = os.WriteFile(confPath, []byte("[gdrive]\ntype = drive\n"), 0o600)

	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.NoDriveSync = false
		c.RcloneConfig = confPath
		c.IdleTimeoutSec = 600 // 10m
	})
	wd.NowFn = func() time.Time {
		mu.Lock()
		defer mu.Unlock()
		return now
	}
	ticks := 0
	wd.SleepFn = func(_ context.Context, d time.Duration) bool {
		mu.Lock()
		ticks++
		if ticks >= 2 {
			now = now.Add(15 * time.Minute)
		} else {
			now = now.Add(d)
		}
		mu.Unlock()
		return true
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 1 {
		t.Fatalf("expected rc=1, err=nil after bootstrap_failed idle hold expires and stops VM, got rc=%d err=%v\nlogs:\n%s", rc, err, logBuf.String())
	}
	if client.stopCalls != 1 {
		t.Fatalf("expected StopSession called once when idle hold expired, got %d", client.stopCalls)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(stopSync) > 0 && stopSync[0] {
		t.Fatalf("expected stopFromIdle to skip outbound Drive sync on un-restored bootstrap_failed VM")
	}
}

func TestBootstrapFailureWithoutIdleTimeoutOrKeepStillFailsImmediately(t *testing.T) {
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{false, false}, // initial findActiveColabSession -> acquire fresh VM
			{true, false},  // vmVanishedBeforeJobStart confirms VM is STILL LIVE!
		},
		bootstrapOpHandlers: []func(string) colab.CmdResult{
			func(_ string) colab.CmdResult {
				return bootstrapOpOK(colab.BootstrapOpStatus{
					Phase: "error",
					Error: "setup script exited 1",
				})
			},
		},
	}
	wd, _, _ := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.IdleTimeoutSec = 0
		c.KeepOnExit = false
	})

	rc, err := wd.Run(context.Background())
	if err == nil || rc != 1 {
		t.Fatalf("expected immediate error when IdleTimeoutSec==0 && !KeepOnExit, got rc=%d err=%v", rc, err)
	}
	if client.stopCalls != 1 {
		t.Fatalf("expected StopSession called once to stop billing on live VM when IdleTimeoutSec==0 && !KeepOnExit, got %d", client.stopCalls)
	}
}

func TestBootstrapFailureWithKeepHoldsIndefinitelyWithHeartbeats(t *testing.T) {
	// Subtest 1: bare --keep (without --allow-long-idle) caps bootstrap_failed heartbeat hold at DefaultCancelIdleSec (15m)
	t.Run("keep_alone_caps_hold_at_default_15m", func(t *testing.T) {
		var (
			mu  sync.Mutex
			now = time.Date(2026, 12, 24, 17, 0, 0, 0, time.UTC)
		)
		client := &fakeClient{
			existsQueue: []struct{ exists, uncertain bool }{
				{false, false},
				{true, false},
			},
			bootstrapOpHandlers: []func(string) colab.CmdResult{
				func(_ string) colab.CmdResult {
					return bootstrapOpOK(colab.BootstrapOpStatus{Phase: "error", Error: "setup script exited 1"})
				},
			},
			execHandlers: []func(string) colab.CmdResult{
				func(_ string) colab.CmdResult {
					mu.Lock()
					now = now.Add(20 * time.Minute) // exceeds 15m cap!
					mu.Unlock()
					return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: false})
				},
			},
		}
		wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
			c.IdleTimeoutSec = 0
			c.KeepOnExit = true
			c.AllowLongIdle = false
		})
		wd.NowFn = func() time.Time {
			mu.Lock()
			defer mu.Unlock()
			return now
		}

		rc, err := wd.Run(context.Background())
		if err != nil || rc != 1 {
			t.Fatalf("expected bare --keep cap to expire cleanly (rc=1, err=nil), got rc=%d err=%v\nlogs:\n%s", rc, err, logBuf.String())
		}
		if client.stopCalls != 1 {
			t.Fatalf("expected StopSession called after 15m cap under bare --keep, got %d", client.stopCalls)
		}
	})

	// Subtest 2: --keep --allow-long-idle holds indefinitely with heartbeats until explicit `hold --release`
	t.Run("keep_with_allow_long_idle_holds_until_release", func(t *testing.T) {
		var (
			mu         sync.Mutex
			now        = time.Date(2026, 12, 24, 17, 0, 0, 0, time.UTC)
			probeCalls int
		)
		var wd *Watchdog
		client := &fakeClient{
			existsQueue: []struct{ exists, uncertain bool }{
				{false, false},
				{true, false},
			},
			bootstrapOpHandlers: []func(string) colab.CmdResult{
				func(_ string) colab.CmdResult {
					return bootstrapOpOK(colab.BootstrapOpStatus{Phase: "error", Error: "setup script exited 1"})
				},
			},
			execHandlers: []func(string) colab.CmdResult{
				func(_ string) colab.CmdResult {
					mu.Lock()
					probeCalls++
					now = now.Add(24 * time.Hour)
					mu.Unlock()
					return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: false})
				},
				func(_ string) colab.CmdResult {
					mu.Lock()
					probeCalls++
					mu.Unlock()
					zero := 0
					_ = wd.Store.WriteCommand(&config.ControlCommand{
						ID:             "cmd-release-keep-hold",
						Action:         config.ActionHold,
						IdleTimeoutSec: &zero,
					})
					return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: false})
				},
			},
		}
		wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
			c.IdleTimeoutSec = 0
			c.KeepOnExit = true
			c.AllowLongIdle = true
		})
		wd.NowFn = func() time.Time {
			mu.Lock()
			defer mu.Unlock()
			return now
		}

		rc, err := wd.Run(context.Background())
		if err != nil || rc != 1 {
			t.Fatalf("expected clean release exit (rc=1, err=nil) after --keep --allow-long-idle hold released, got rc=%d err=%v\nlogs:\n%s", rc, err, logBuf.String())
		}
		mu.Lock()
		gotProbes := probeCalls
		mu.Unlock()
		if gotProbes != 2 {
			t.Fatalf("expected 2 heartbeats across 24h without auto-expiry under --keep --allow-long-idle, got %d", gotProbes)
		}
		if client.stopCalls != 1 {
			t.Fatalf("expected StopSession called on explicit hold --release, got %d", client.stopCalls)
		}
	})
}

func TestAcquireVMProactiveDriveAuthCheckAlertsEarlyAndReportsRecovery(t *testing.T) {
	confPath := filepath.Join(t.TempDir(), "rclone.conf")
	writeConf := func(tok string) {
		t.Helper()
		content := fmt.Sprintf("[gdrive]\ntype = drive\nclient_id = cid\nclient_secret = csec\ntoken = {\"refresh_token\":%q}\n", tok)
		if err := os.WriteFile(confPath, []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	writeConf("tok-v1")

	var (
		mu         sync.Mutex
		now        = time.Date(2026, 12, 24, 0, 0, 0, 0, time.UTC)
		attemptNum int
		checkCalls int
		authState  = "ok" // ok -> transient -> expired -> ok
	)

	client := &fakeClient{
		newSessionFn: func(_ context.Context, _, _, _ string, _ bool) colab.CmdResult {
			mu.Lock()
			attemptNum++
			n := attemptNum
			mu.Unlock()
			if n < 5 {
				return colab.CmdResult{ExitCode: 1, Stderr: "Cannot assign GPU: no capacity"}
			}
			return colab.CmdResult{ExitCode: 0, Stdout: "Session READY."}
		},
		gpuCheckFn: func(_ string) colab.CmdResult {
			return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA RTX PRO 6000","vram_mib":97887}` + "\n"}
		},
	}

	wd, alerts, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.NoDriveSync = false
		c.RcloneConfig = confPath
		c.Remote = "gdrive:colab-work/wait-test"
		c.GPU = "G4"
		c.AcquireRetries = 6
		c.AcquireInterval = 1
	})
	wd.DriveAuthCheckInterval = 30 * time.Minute
	wd.NowFn = func() time.Time {
		mu.Lock()
		defer mu.Unlock()
		return now
	}
	wd.DriveAuthCheckFn = func(_ context.Context, _, _ string) error {
		mu.Lock()
		checkCalls++
		st := authState
		mu.Unlock()
		switch st {
		case "ok":
			return nil
		case "transient":
			return &colab.DriveAuthError{Remote: "gdrive", Status: 503, Detail: "backend error", Permanent: false}
		case "expired":
			return &colab.DriveAuthError{Remote: "gdrive", Code: "invalid_grant", Detail: "Token has been expired or revoked.", Permanent: true}
		}
		return nil
	}
	wd.SleepFn = func(_ context.Context, _ time.Duration) bool {
		mu.Lock()
		n := attemptNum
		switch n {
		case 1:
			// Advance 35m -> trigger transient 503 check (must NOT alert!)
			now = now.Add(35 * time.Minute)
			authState = "transient"
		case 2:
			// Advance 35m -> trigger permanent invalid_grant (MUST alert once!)
			now = now.Add(35 * time.Minute)
			authState = "expired"
		case 3:
			// Advance 35m -> still expired within 2h cooldown (must NOT double-alert!)
			now = now.Add(35 * time.Minute)
		case 4:
			// Advance only 1m (before next 30m interval!) AND update rclone.conf -> must re-check early & alert Restored!
			now = now.Add(1 * time.Minute)
			authState = "ok"
			mu.Unlock()
			writeConf("tok-v2-reconnected")
			return true
		}
		mu.Unlock()
		return true
	}

	_, _, _, err := wd.acquireVM(context.Background())
	if err != nil {
		t.Fatalf("expected acquireVM to succeed after waiting, got: %v\nlogs:\n%s", err, logBuf.String())
	}

	mu.Lock()
	gotChecks := checkCalls
	mu.Unlock()
	if gotChecks != 5 {
		t.Fatalf("expected 5 proactive Drive OAuth checks (attempt 1 + 3 interval checks + 1 early file-change recovery check), got %d\nlogs:\n%s", gotChecks, logBuf.String())
	}

	expiredAlerts := 0
	restoredAlerts := 0
	for _, a := range *alerts {
		if strings.Contains(a, "Drive OAuth Token Expired (During GPU Wait)") {
			expiredAlerts++
		}
		if strings.Contains(a, "Drive OAuth Restored") {
			restoredAlerts++
		}
	}
	if expiredAlerts != 1 {
		t.Fatalf("expected exactly 1 early Drive OAuth Expired alert (no spam on transient 503 or within 2h cooldown), got %d; alerts=%v", expiredAlerts, *alerts)
	}
	if restoredAlerts != 1 {
		t.Fatalf("expected exactly 1 Drive OAuth Restored alert upon rclone.conf update, got %d; alerts=%v", restoredAlerts, *alerts)
	}
}

func TestBootstrapFailureNetworkBlipPreservesHoldAndBlocksQueueAndControlCommands(t *testing.T) {
	var (
		mu       sync.Mutex
		now      = time.Date(2026, 12, 24, 18, 0, 0, 0, time.UTC)
		probeNum int
	)
	var wd *Watchdog
	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{
			{false, false},
			{true, false},
		},
		bootstrapOpHandlers: []func(string) colab.CmdResult{
			func(_ string) colab.CmdResult {
				return bootstrapOpOK(colab.BootstrapOpStatus{
					Phase: "error",
					Error: `OAuth refresh failed (HTTP 400): {"error":"invalid_grant"}`,
				})
			},
		},
		execHandlers: []func(string) colab.CmdResult{
			// Probe 1: local Wi-Fi offline blip!
			func(_ string) colab.CmdResult {
				mu.Lock()
				probeNum++
				mu.Unlock()
				return colab.CmdResult{ExitCode: 1, Stderr: "NewConnectionError: Failed to resolve 'colab.research.google.com'"}
			},
			// Probe 2: network restored -> status MUST return to "bootstrap_failed" (NOT "idle"),
			// queued job MUST stay untouched, AND wake/resume-queue/cancel MUST preserve hold!
			func(_ string) colab.CmdResult {
				mu.Lock()
				probeNum++
				mu.Unlock()
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: false})
			},
			// Probe 3: after wake/resume-queue/cancel commands processed, verify hold state intact & release!
			func(_ string) colab.CmdResult {
				mu.Lock()
				probeNum++
				mu.Unlock()
				st, _ := wd.Store.LoadState()
				if st == nil || st.Status != "bootstrap_failed" || st.VMState != "idle" {
					t.Errorf("expected status=bootstrap_failed preserved after network blip + control cmds, got %+v", st)
				}
				if !strings.Contains(st.LastError, "invalid_grant") {
					t.Errorf("expected bootstrap error preserved after network restore, got %q", st.LastError)
				}
				q, _ := wd.Store.LoadQueue()
				if q == nil || len(q.Jobs) != 1 {
					t.Errorf("CRITICAL: queued job must NOT be popped during bootstrap_failed hold (even after network blip, wake, or resume-queue), got %+v", q)
				}
				zero := 0
				_ = wd.Store.WriteCommand(&config.ControlCommand{ID: "cmd-rel", Action: config.ActionHold, IdleTimeoutSec: &zero})
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: false})
			},
		},
	}

	wd, _, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.IdleTimeoutSec = 1800
	})
	wd.NowFn = func() time.Time {
		mu.Lock()
		defer mu.Unlock()
		return now
	}
	if _, err := wd.Store.EnqueueJob(config.JobSpec{ID: "q-hold-1", Cmd: "echo queued"}); err != nil {
		t.Fatal(err)
	}
	wd.SleepFn = func(_ context.Context, d time.Duration) bool {
		mu.Lock()
		p := probeNum
		now = now.Add(d)
		mu.Unlock()
		if p == 2 {
			// Exercise ActionWake, ActionResumeQueue, and ActionCancel(ttl) during bootstrap_failed hold!
			_ = wd.Store.WriteCommand(&config.ControlCommand{ID: "cmd-wake", Action: config.ActionWake})
			_ = wd.Store.WriteCommand(&config.ControlCommand{ID: "cmd-resume", Action: config.ActionResumeQueue})
			ttl := 2400
			_ = wd.Store.WriteCommand(&config.ControlCommand{ID: "cmd-cancel-ttl", Action: config.ActionCancel, IdleTimeoutSec: &ttl})
		}
		return true
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 1 {
		t.Fatalf("expected clean release after hold tests, got rc=%d err=%v\nlogs:\n%s", rc, err, logBuf.String())
	}
	for _, cid := range []string{"cmd-wake", "cmd-resume", "cmd-cancel-ttl"} {
		ack, found, err := wd.Store.ReadAck(cid)
		if err != nil || !found || ack == nil || !ack.OK {
			t.Fatalf("expected OK ack for %s, got ack=%+v found=%v err=%v", cid, ack, found, err)
		}
	}
}

func TestBootstrapFailureSupervisedRespawnPreservesExpiryAndAutoRecoversReconnectedConf(t *testing.T) {
	confPath := filepath.Join(t.TempDir(), "rclone.conf")
	// User already ran `rclone config reconnect` while the supervised watchdog was down!
	_ = os.WriteFile(confPath, []byte("[gdrive]\ntype = drive\nclient_id = cid\nclient_secret = csec\ntoken = {\"refresh_token\":\"fresh-while-down\"}\n"), 0o600)

	var (
		mu             sync.Mutex
		now            = time.Date(2026, 12, 24, 19, 0, 0, 0, time.UTC)
		savedExpiry    = now.Add(4 * time.Hour).UTC().Format(time.RFC3339)
		uploadContents []string
	)
	var wd *Watchdog

	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{true, false}},
		gpuCheckFn: func(_ string) colab.CmdResult {
			return colab.CmdResult{ExitCode: 0, Stdout: `COLAB_RUNNER_GPU={"has_gpu":true,"name":"NVIDIA RTX PRO 6000","vram_mib":97887}` + "\n"}
		},
		uploadFn: func(_, localPath, remotePath string) colab.CmdResult {
			if remotePath == "/content/.colab_runner_drive.conf" {
				b, _ := os.ReadFile(localPath)
				mu.Lock()
				uploadContents = append(uploadContents, string(b))
				mu.Unlock()
			}
			return colab.CmdResult{ExitCode: 0}
		},
		bootstrapOpHandlers: []func(string) colab.CmdResult{
			// Auto-recovery on very first tick after respawn succeeds on the SAME live VM!
			func(_ string) colab.CmdResult {
				return bootstrapOpOK(colab.BootstrapOpStatus{
					Phase:     "done",
					JobAlive:  true,
					SyncAlive: true,
					Restored:  true,
				})
			},
		},
		execHandlers: []func(string) colab.CmdResult{
			// Attach probe: live VM, no tmux job, not restored yet.
			func(_ string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: false})
			},
			// First running probe after auto-recovery: job exited 0!
			func(_ string) colab.CmdResult {
				return probeOK(colab.ProbeResult{
					Heartbeat:  true,
					JobAlive:   false,
					Restored:   true,
					StatusRun:  wd.Cfg.RunID,
					ExitCode:   intPtr(0),
					FinishedAt: now.UTC().Format(time.RFC3339),
				})
			},
		},
	}

	wd, alerts, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.NoDriveSync = false
		c.RcloneConfig = confPath
		c.Remote = "gdrive:colab-work/respawn-test"
		c.RunID = "run-respawn-1"
		c.IdleTimeoutSec = 36000
		c.AllowLongIdle = true
	})
	wd.AttachIfRunning = true
	wd.DriveAuthCheckFn = func(_ context.Context, _, _ string) error { return nil }
	wd.NowFn = func() time.Time {
		mu.Lock()
		defer mu.Unlock()
		return now
	}
	ticks := 0
	wd.SleepFn = func(_ context.Context, d time.Duration) bool {
		mu.Lock()
		ticks++
		now = now.Add(d)
		if ticks >= 3 {
			now = now.Add(11 * time.Hour)
		}
		mu.Unlock()
		return true
	}

	// Pre-populate state.json as left by the previous watchdog before crash/respawn.
	if err := wd.Store.SaveState(&config.SessionState{
		Session:        "testjob",
		RunID:          "run-respawn-1",
		Status:         "bootstrap_failed",
		VMState:        "idle",
		IdleTimeoutSec: 36000,
		IdleExpiresAt:  savedExpiry,
		LastError:      `OAuth refresh failed (HTTP 400): {"error":"invalid_grant"}`,
		JobSeq:         49,
	}); err != nil {
		t.Fatal(err)
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected supervised respawn to auto-recover reconnected creds on same VM, got rc=%d err=%v\nlogs:\n%s", rc, err, logBuf.String())
	}
	if client.newCalls != 0 {
		t.Fatalf("expected 0 new VM allocations on respawn recovery, got %d", client.newCalls)
	}
	mu.Lock()
	gotUploads := append([]string(nil), uploadContents...)
	mu.Unlock()
	if len(gotUploads) != 1 || !strings.Contains(gotUploads[0], "fresh-while-down") {
		t.Fatalf("expected fresh credentials uploaded immediately on respawn recovery, got %v", gotUploads)
	}
	allAlerts := strings.Join(*alerts, "\n")
	if strings.Contains(allAlerts, "Drive OAuth Expired") {
		t.Fatalf("supervisor respawn must NOT re-send duplicate Drive OAuth Expired alert, got:\n%s", allAlerts)
	}
	if !strings.Contains(allAlerts, "Recovered on Same Live VM") {
		t.Fatalf("expected Recovered on Same Live VM alert after respawn auto-recovery, got:\n%s", allAlerts)
	}
}

func TestBootstrapFailureAutoRetryTransientErrorKeepsWatcherAlive(t *testing.T) {
	confPath := filepath.Join(t.TempDir(), "rclone.conf")
	writeConf := func(tok string) {
		t.Helper()
		_ = os.WriteFile(confPath, []byte(fmt.Sprintf("[gdrive]\ntype = drive\nclient_id = cid\nclient_secret = csec\ntoken = {\"refresh_token\":%q}\n", tok)), 0o600)
	}
	writeConf("revoked-v1")

	var (
		mu          sync.Mutex
		now         = time.Date(2026, 12, 24, 20, 0, 0, 0, time.UTC)
		authHealthy = false
		uploadTry   int
	)
	var wd *Watchdog

	client := &fakeClient{
		existsQueue: []struct{ exists, uncertain bool }{{false, false}},
		uploadFn: func(_, _, remotePath string) colab.CmdResult {
			if remotePath == "/content/.colab_runner_drive.conf" {
				mu.Lock()
				uploadTry++
				try := uploadTry
				mu.Unlock()
				if try == 2 {
					// First auto-retry hits transient ErrExecLockBusy!
					return colab.CmdResult{ExitCode: 1, Err: colab.ErrExecLockBusy, Stderr: "exec lock busy"}
				}
			}
			return colab.CmdResult{ExitCode: 0}
		},
		bootstrapOpHandlers: []func(string) colab.CmdResult{
			func(_ string) colab.CmdResult {
				return bootstrapOpOK(colab.BootstrapOpStatus{
					Phase: "error",
					Error: `OAuth refresh failed (HTTP 400): {"error":"invalid_grant"}`,
				})
			},
			func(_ string) colab.CmdResult {
				return bootstrapOpOK(colab.BootstrapOpStatus{
					Phase:     "done",
					JobAlive:  true,
					SyncAlive: true,
					Restored:  true,
				})
			},
		},
		execHandlers: []func(string) colab.CmdResult{
			// Probe 1: user reconnects rclone.conf -> next tick hits ErrExecLockBusy, MUST keep watcher alive!
			func(_ string) colab.CmdResult {
				writeConf("fresh-v2")
				mu.Lock()
				authHealthy = true
				mu.Unlock()
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: false})
			},
			// Probe 2 during hold after transient ErrExecLockBusy -> next tick retries upload & succeeds!
			func(_ string) colab.CmdResult {
				return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: false})
			},
			// Probe 3 after recovery: job completed exit 0!
			func(_ string) colab.CmdResult {
				return probeOK(colab.ProbeResult{
					Heartbeat:  true,
					JobAlive:   false,
					Restored:   true,
					StatusRun:  wd.Cfg.RunID,
					ExitCode:   intPtr(0),
					FinishedAt: now.UTC().Format(time.RFC3339),
				})
			},
		},
	}

	wd, alerts, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
		c.NoDriveSync = false
		c.RcloneConfig = confPath
		c.Remote = "gdrive:colab-work/transient-retry"
		c.IdleTimeoutSec = 3600
	})
	wd.DriveConfPollInterval = 1 * time.Second
	wd.DriveAuthCheckFn = func(_ context.Context, _, _ string) error {
		mu.Lock()
		ok := authHealthy
		mu.Unlock()
		if !ok {
			return &colab.DriveAuthError{Remote: "gdrive", Code: "invalid_grant", Permanent: true}
		}
		return nil
	}
	wd.NowFn = func() time.Time {
		mu.Lock()
		defer mu.Unlock()
		return now
	}
	ticks := 0
	wd.SleepFn = func(_ context.Context, d time.Duration) bool {
		mu.Lock()
		ticks++
		now = now.Add(max(d, 2*time.Second))
		if ticks >= 8 {
			now = now.Add(2 * time.Hour)
		}
		mu.Unlock()
		return true
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected watcher to survive transient ErrExecLockBusy and auto-recover, got rc=%d err=%v\nlogs:\n%s", rc, err, logBuf.String())
	}
	allAlerts := strings.Join(*alerts, "\n")
	if strings.Contains(allAlerts, "Auto-Retry Bootstrap Failed") {
		t.Fatalf("transient ErrExecLockBusy must NOT fire misleading Auto-Retry Bootstrap Failed alert:\n%s", allAlerts)
	}
	if !strings.Contains(allAlerts, "Recovered on Same Live VM") {
		t.Fatalf("expected successful auto-recovery after transient error:\n%s", allAlerts)
	}
}

func TestBootstrapFailureVMReclaimedDuringHoldAndDuringAutoRetry(t *testing.T) {
	t.Run("reclaimed_during_hold_notifies_error_not_idle_info", func(t *testing.T) {
		client := &fakeClient{
			existsQueue: []struct{ exists, uncertain bool }{
				{false, false}, // initial acquire
				{true, false},  // vmVanishedBeforeJobStart confirms VM live -> enters hold
				{false, false}, // SessionExists after probe failures confirms VM reclaimed!
			},
			bootstrapOpHandlers: []func(string) colab.CmdResult{
				func(_ string) colab.CmdResult {
					return bootstrapOpOK(colab.BootstrapOpStatus{Phase: "error", Error: "setup failed"})
				},
			},
			execHandlers: []func(string) colab.CmdResult{
				func(_ string) colab.CmdResult { return colab.CmdResult{ExitCode: 1, Stderr: "Session not found"} },
				func(_ string) colab.CmdResult { return colab.CmdResult{ExitCode: 1, Stderr: "Session not found"} },
			},
		}
		wd, alerts, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
			c.IdleTimeoutSec = 1800
		})
		rc, err := wd.Run(context.Background())
		if err != nil || rc != 1 {
			t.Fatalf("expected rc=1, err=nil when held VM reclaimed, got rc=%d err=%v\nlogs:\n%s", rc, err, logBuf.String())
		}
		st, _ := wd.Store.LoadState()
		if st == nil || st.Status != "failed" || st.VMState != "stopped" {
			t.Fatalf("expected status=failed vm_state=stopped after held VM lost, got %+v", st)
		}
		allAlerts := strings.Join(*alerts, "\n")
		if !strings.Contains(allAlerts, "Held VM Lost During Bootstrap Failure") || strings.Contains(allAlerts, "Idle VM Ended") {
			t.Fatalf("expected error-level Held VM Lost During Bootstrap Failure alert (not Idle VM Ended), got:\n%s", allAlerts)
		}
	})

	t.Run("reclaimed_during_auto_retry_exits_cleanly_with_error_alert", func(t *testing.T) {
		confPath := filepath.Join(t.TempDir(), "rclone.conf")
		writeConf := func(tok string) {
			t.Helper()
			_ = os.WriteFile(confPath, []byte(fmt.Sprintf("[gdrive]\ntype = drive\nclient_id = cid\nclient_secret = csec\ntoken = {\"refresh_token\":%q}\n", tok)), 0o600)
		}
		writeConf("revoked-v1")

		var (
			mu          sync.Mutex
			now         = time.Date(2026, 12, 24, 21, 0, 0, 0, time.UTC)
			authHealthy = false
			uploadTry   int
		)
		client := &fakeClient{
			existsQueue: []struct{ exists, uncertain bool }{
				{false, false}, // initial acquire
				{false, false}, // SessionExists during auto-retry upload failure -> VM vanished!
			},
			uploadFn: func(_, _, remotePath string) colab.CmdResult {
				if remotePath == "/content/.colab_runner_drive.conf" {
					mu.Lock()
					uploadTry++
					try := uploadTry
					mu.Unlock()
					if try == 2 {
						return colab.CmdResult{ExitCode: 1, Stderr: "[colab] Session 'testjob' not found."}
					}
				}
				return colab.CmdResult{ExitCode: 0}
			},
			bootstrapOpHandlers: []func(string) colab.CmdResult{
				func(_ string) colab.CmdResult {
					return bootstrapOpOK(colab.BootstrapOpStatus{
						Phase: "error",
						Error: `OAuth refresh failed (HTTP 400): {"error":"invalid_grant"}`,
					})
				},
			},
			execHandlers: []func(string) colab.CmdResult{
				func(_ string) colab.CmdResult {
					writeConf("fresh-v2")
					mu.Lock()
					authHealthy = true
					mu.Unlock()
					return probeOK(colab.ProbeResult{Heartbeat: true, JobAlive: false, Restored: false})
				},
			},
		}
		wd, alerts, logBuf := makeTestWatchdog(t, client, func(c *config.RunConfig) {
			c.NoDriveSync = false
			c.RcloneConfig = confPath
			c.Remote = "gdrive:colab-work/vanish-retry"
			c.IdleTimeoutSec = 1800
		})
		wd.DriveConfPollInterval = 1 * time.Second
		wd.DriveAuthCheckFn = func(_ context.Context, _, _ string) error {
			mu.Lock()
			ok := authHealthy
			mu.Unlock()
			if !ok {
				return &colab.DriveAuthError{Remote: "gdrive", Code: "invalid_grant", Permanent: true}
			}
			return nil
		}
		wd.NowFn = func() time.Time {
			mu.Lock()
			defer mu.Unlock()
			return now
		}
		wd.SleepFn = func(_ context.Context, d time.Duration) bool {
			mu.Lock()
			now = now.Add(max(d, 2*time.Second))
			mu.Unlock()
			return true
		}

		rc, err := wd.Run(context.Background())
		if err != nil || rc != 1 {
			t.Fatalf("expected immediate clean exit (rc=1, err=nil) when VM vanishes during auto-retry, got rc=%d err=%v\nlogs:\n%s", rc, err, logBuf.String())
		}
		allAlerts := strings.Join(*alerts, "\n")
		if !strings.Contains(allAlerts, "Held VM Lost During Bootstrap Failure") {
			t.Fatalf("expected Held VM Lost During Bootstrap Failure alert, got:\n%s", allAlerts)
		}
	})
}
