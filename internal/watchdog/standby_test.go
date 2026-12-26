package watchdog

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/milesuai/colab-runner/internal/colab"
	"github.com/milesuai/colab-runner/internal/config"
)

// standbyFakeClient is a concurrency-safe, per-(account, session) Colab fake client
// supporting dual VMs (primary + standby), StandbyPrep/ForceDriveRestore inspection,
// detached stop ops, dual heartbeats, HTTP 412 quota errors, and cross-account teardown.
type standbyFakeClient struct {
	mu      sync.Mutex
	account string
	root    *standbyFakeClient // nil on root; child account views share root's state

	liveSessions map[string]bool   // key: acct + ":" + session
	sessionGPU   map[string]string // key: acct + ":" + session -> gpu name
	sessionVRAM  map[string]float64
	jobAlive     map[string]bool // key: acct + ":" + session
	exitCodes    map[string]*int // key: acct + ":" + session
	exitRunID    map[string]string

	newSessionHook func(acct, session, gpu string, highMem bool) (handled bool, res colab.CmdResult)

	newCalls         []string // "acct:session:gpu"
	stopCalls        []string // "acct:session"
	uploadCalls      []string // "acct:session:remotePath"
	probeCalls       []string // "acct:session"
	standbyPrepCalls []string // "acct:session"
	deltaCutCalls    []string // "acct:session"
	stopOpCalls      []string // "acct:session:stopSyncLoop:doSync:grace"
}

func newStandbyFakeClient() *standbyFakeClient {
	return &standbyFakeClient{
		account:      config.DefaultAccountName,
		liveSessions: make(map[string]bool),
		sessionGPU:   make(map[string]string),
		sessionVRAM:  make(map[string]float64),
		jobAlive:     make(map[string]bool),
		exitCodes:    make(map[string]*int),
		exitRunID:    make(map[string]string),
	}
}

func (f *standbyFakeClient) r() *standbyFakeClient {
	if f.root != nil {
		return f.root
	}
	return f
}

func (f *standbyFakeClient) acct() string {
	if f.account == "" {
		return config.DefaultAccountName
	}
	return f.account
}

func (f *standbyFakeClient) key(session string) string {
	return f.acct() + ":" + session
}

func (f *standbyFakeClient) ForAccount(acct colab.AccountConfig) colab.Client {
	name := config.DefaultAccountName
	if acct.SessionsFile != "" {
		name = filepath.Base(filepath.Dir(acct.SessionsFile))
	} else if acct.CredentialsFile != "" {
		name = filepath.Base(filepath.Dir(acct.CredentialsFile))
	}
	return &standbyFakeClient{account: name, root: f.r()}
}

func (f *standbyFakeClient) NewSession(ctx context.Context, session, gpu, tpu string, highMem bool) colab.CmdResult {
	root := f.r()
	acct := f.acct()
	root.mu.Lock()
	root.newCalls = append(root.newCalls, fmt.Sprintf("%s:%s:%s", acct, session, gpu))
	hook := root.newSessionHook
	root.mu.Unlock()

	if hook != nil {
		if handled, res := hook(acct, session, gpu, highMem); handled {
			if res.OK() {
				root.mu.Lock()
				k := acct + ":" + session
				root.liveSessions[k] = true
				if gpu == "" {
					gpu = "NVIDIA RTX PRO 6000"
				}
				root.sessionGPU[k] = gpu
				root.sessionVRAM[k] = 96 * 1024
				root.mu.Unlock()
			}
			return res
		}
	}

	root.mu.Lock()
	defer root.mu.Unlock()
	k := acct + ":" + session
	root.liveSessions[k] = true
	if gpu == "" {
		gpu = "NVIDIA RTX PRO 6000"
	}
	root.sessionGPU[k] = gpu
	root.sessionVRAM[k] = 96 * 1024
	return colab.CmdResult{ExitCode: 0}
}

func (f *standbyFakeClient) StopSession(ctx context.Context, session string) colab.CmdResult {
	root := f.r()
	k := f.key(session)
	root.mu.Lock()
	defer root.mu.Unlock()
	root.stopCalls = append(root.stopCalls, k)
	delete(root.liveSessions, k)
	delete(root.jobAlive, k)
	return colab.CmdResult{ExitCode: 0}
}

func (f *standbyFakeClient) StatusRaw(ctx context.Context, session string) colab.CmdResult {
	root := f.r()
	k := f.key(session)
	root.mu.Lock()
	defer root.mu.Unlock()
	if root.liveSessions[k] {
		return colab.CmdResult{ExitCode: 0, Stdout: fmt.Sprintf("[%s] active", session)}
	}
	return colab.CmdResult{ExitCode: 1, Stderr: fmt.Sprintf("Session '%s' not found", session)}
}

func (f *standbyFakeClient) SessionsRaw(ctx context.Context) colab.CmdResult {
	root := f.r()
	acct := f.acct()
	root.mu.Lock()
	defer root.mu.Unlock()
	var lines []string
	prefix := acct + ":"
	for k, alive := range root.liveSessions {
		if !alive || !strings.HasPrefix(k, prefix) {
			continue
		}
		sess := strings.TrimPrefix(k, prefix)
		gpu := root.sessionGPU[k]
		if gpu == "" {
			gpu = "G4"
		}
		lines = append(lines, fmt.Sprintf("%s  %s  active", sess, gpu))
	}
	return colab.CmdResult{ExitCode: 0, Stdout: strings.Join(lines, "\n")}
}

func (f *standbyFakeClient) UsageRaw(ctx context.Context) colab.CmdResult {
	return colab.CmdResult{ExitCode: 0, Stdout: "Balance: 500.00 CU\nRate: 12.35 CU/hr\nActive: 1"}
}

func (f *standbyFakeClient) SessionExists(ctx context.Context, session string) (bool, bool) {
	root := f.r()
	k := f.key(session)
	root.mu.Lock()
	defer root.mu.Unlock()
	return root.liveSessions[k], false
}

func (f *standbyFakeClient) Upload(ctx context.Context, session, localPath, remotePath string) colab.CmdResult {
	root := f.r()
	k := f.key(session)
	root.mu.Lock()
	defer root.mu.Unlock()
	if !root.liveSessions[k] {
		return colab.CmdResult{ExitCode: 1, Stderr: fmt.Sprintf("Session '%s' not found", session)}
	}
	root.uploadCalls = append(root.uploadCalls, k+":"+remotePath)
	return colab.CmdResult{ExitCode: 0}
}

func (f *standbyFakeClient) ExecPython(ctx context.Context, session, code string, kernelTimeoutSec int) colab.CmdResult {
	root := f.r()
	k := f.key(session)
	root.mu.Lock()
	alive := root.liveSessions[k]
	gpu := root.sessionGPU[k]
	vram := root.sessionVRAM[k]
	jAlive := root.jobAlive[k]
	exitRC := root.exitCodes[k]
	exitRun := root.exitRunID[k]
	root.mu.Unlock()

	if !alive {
		return colab.CmdResult{ExitCode: 1, Stderr: fmt.Sprintf("Session '%s' not found", session)}
	}

	// 1. GPU probe
	if strings.Contains(code, "COLAB_RUNNER_GPU=") {
		if gpu == "" {
			gpu = "NVIDIA RTX PRO 6000"
		}
		if vram == 0 {
			vram = 96 * 1024
		}
		b, _ := json.Marshal(colab.GPUInfo{HasGPU: true, Name: gpu, VRAMMiB: vram})
		return colab.CmdResult{ExitCode: 0, Stdout: "COLAB_RUNNER_GPU=" + string(b) + "\n"}
	}

	// 2. Detached bootstrap start / poll
	if strings.Contains(code, "COLAB_RUNNER_BOOTSTRAP=") {
		if strings.Contains(code, `"worker_params"`) {
			isStandbyPrep := strings.Contains(code, `\"standby_prep\":true`)
			isForceDelta := strings.Contains(code, `\"force_drive_restore\":true`)
			root.mu.Lock()
			if isStandbyPrep {
				root.standbyPrepCalls = append(root.standbyPrepCalls, k)
			} else {
				root.jobAlive[k] = true
				root.exitCodes[k] = nil
				if isForceDelta {
					root.deltaCutCalls = append(root.deltaCutCalls, k)
				}
			}
			root.mu.Unlock()
			b, _ := json.Marshal(colab.BootstrapOpStatus{
				Phase:          "done",
				Restored:       !isStandbyPrep,
				StandbyPrepped: isStandbyPrep,
				SetupDone:      true,
				SetupRan:       isStandbyPrep,
				JobAlive:       !isStandbyPrep,
				SyncAlive:      !isStandbyPrep,
			})
			return colab.CmdResult{ExitCode: 0, Stdout: "COLAB_RUNNER_BOOTSTRAP=" + string(b) + "\n"}
		}
		b, _ := json.Marshal(colab.BootstrapOpStatus{
			Phase:     "done",
			Restored:  true,
			SetupDone: true,
			JobAlive:  jAlive,
			SyncAlive: jAlive,
		})
		return colab.CmdResult{ExitCode: 0, Stdout: "COLAB_RUNNER_BOOTSTRAP=" + string(b) + "\n"}
	}

	// 3. Detached stop/sync op start / poll
	if strings.Contains(code, "COLAB_RUNNER_STOP=") {
		stopSync := strings.Contains(code, `\"stop_sync_loop\":true`)
		doSync := strings.Contains(code, `\"do_sync\":true`)
		grace := "default"
		if idx := strings.Index(code, `\"grace_sec\":`); idx >= 0 {
			rest := code[idx+len(`\"grace_sec\":`):]
			if end := strings.IndexAny(rest, ",}"); end > 0 {
				grace = rest[:end]
			}
		}
		root.mu.Lock()
		root.jobAlive[k] = false
		if strings.Contains(code, `"worker_params"`) {
			root.stopOpCalls = append(root.stopOpCalls, fmt.Sprintf("%s:stopSync=%v:doSync=%v:grace=%s", k, stopSync, doSync, grace))
		}
		root.mu.Unlock()
		b, _ := json.Marshal(colab.StopOpStatus{
			Phase:    "done",
			Detail:   "stopped and synced",
			JobAlive: false,
			LastSync: "2026-12-25T20:00:00Z",
		})
		return colab.CmdResult{ExitCode: 0, Stdout: "COLAB_RUNNER_STOP=" + string(b) + "\n"}
	}

	// 4. Health / heartbeat probe
	if strings.Contains(code, "COLAB_RUNNER_PROBE=") {
		root.mu.Lock()
		root.probeCalls = append(root.probeCalls, k)
		root.mu.Unlock()
		pr := colab.ProbeResult{
			Heartbeat: true,
			JobAlive:  jAlive,
			SyncAlive: jAlive,
			Restored:  true,
			SetupDone: true,
			StatusRun: exitRun,
			ExitCode:  exitRC,
			LastSync:  "2026-12-25T20:00:00Z",
		}
		b, _ := json.Marshal(pr)
		return colab.CmdResult{ExitCode: 0, Stdout: "COLAB_RUNNER_PROBE=" + string(b) + "\n"}
	}

	return colab.CmdResult{ExitCode: 0}
}

func (f *standbyFakeClient) SSHInteractive(session, sshKey, remoteCmd string) error { return nil }
func (f *standbyFakeClient) RcloneSeedLocal(ctx context.Context, localDir, remote, rcloneConfig string, excludes []string) colab.CmdResult {
	return colab.CmdResult{ExitCode: 0}
}
func (f *standbyFakeClient) RcloneCopyFile(ctx context.Context, localFile, remoteFile, rcloneConfig string) colab.CmdResult {
	return colab.CmdResult{ExitCode: 0}
}
func (f *standbyFakeClient) RclonePull(ctx context.Context, remote, destDir, rcloneConfig string, includeMeta bool) error {
	return nil
}
func (f *standbyFakeClient) RcloneList(ctx context.Context, remote, rcloneConfig string) colab.CmdResult {
	return colab.CmdResult{ExitCode: 0}
}

func writeFakeDriveConf(t *testing.T, dir string) string {
	t.Helper()
	p := filepath.Join(dir, "rclone.conf")
	content := "[gdrive]\ntype = drive\nclient_id = test-client\nclient_secret = test-secret\ntoken = {\"access_token\":\"tok\",\"refresh_token\":\"ref\",\"expiry\":\"2099-01-01T00:00:00Z\"}\n"
	if err := os.WriteFile(p, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestStandbySessionNamingAcrossCycles(t *testing.T) {
	cases := []struct {
		logical string
		primary string
		want    string
	}{
		{"train", "train", "train-standby"},
		{"train", "train-a100", "train-standby"},
		{"train", "train-standby", "train"},
		{"train", "train-standby-a100", "train"},
		{"train", "train-standby-g4-2", "train"},
	}
	for _, tc := range cases {
		if got := standbyBaseSessionName(tc.logical, tc.primary); got != tc.want {
			t.Fatalf("standbyBaseSessionName(%q, %q) = %q, want %q", tc.logical, tc.primary, got, tc.want)
		}
	}
}

func TestStandbyDisabledByDefaultEvenAfter48Hours(t *testing.T) {
	tmp := t.TempDir()
	store, err := config.NewSessionStore("no-hardcode", tmp)
	if err != nil {
		t.Fatal(err)
	}
	confPath := writeFakeDriveConf(t, tmp)
	cfg := &config.RunConfig{
		Session:      "no-hardcode",
		Cmd:          "python3 train.py",
		GPU:          "G4",
		RcloneConfig: confPath,
		PollInterval: 30,
	}
	cfg.Normalize()
	if cfg.PreAcquireAfterSec != 0 {
		t.Fatalf("PreAcquireAfterSec default = %d, want 0", cfg.PreAcquireAfterSec)
	}

	fc := newStandbyFakeClient()
	var clockMu sync.Mutex
	curTime := time.Date(2026, 12, 24, 18, 0, 0, 0, time.UTC)
	ticks := 0

	var logBuf bytes.Buffer
	wd := New(cfg, store, fc, nil, &logBuf)
	wd.NowFn = func() time.Time {
		clockMu.Lock()
		defer clockMu.Unlock()
		return curTime
	}
	wd.SleepFn = func(ctx context.Context, d time.Duration) bool {
		clockMu.Lock()
		// Jump 12 hours per tick -> 48h+ total runtime with PreAcquireAfterSec=0!
		curTime = curTime.Add(12 * time.Hour)
		ticks++
		cur := ticks
		clockMu.Unlock()
		if cur >= 5 {
			rc := 0
			fc.mu.Lock()
			fc.jobAlive["default:no-hardcode"] = false
			fc.exitCodes["default:no-hardcode"] = &rc
			fc.exitRunID["default:no-hardcode"] = cfg.RunID
			fc.mu.Unlock()
		}
		return ctx.Err() == nil
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("Run() = (%d, %v), want (0, nil)\nlog:\n%s", rc, err, logBuf.String())
	}
	fc.mu.Lock()
	newCalls := append([]string(nil), fc.newCalls...)
	fc.mu.Unlock()
	if len(newCalls) != 1 {
		t.Fatalf("expected exactly 1 NewSession call (no standby ever acquired when disabled, even after 48h+), got %v", newCalls)
	}
}

func TestVMAcquiredAtPersistsAcrossRespawnAndReplace(t *testing.T) {
	tmp := t.TempDir()
	store, err := config.NewSessionStore("age-persist", tmp)
	if err != nil {
		t.Fatal(err)
	}
	confPath := writeFakeDriveConf(t, tmp)
	cfg := &config.RunConfig{
		Session:        "age-persist",
		Cmd:            "python3 stage1.py",
		GPU:            "G4",
		RcloneConfig:   confPath,
		IdleTimeoutSec: 1800,
		PollInterval:   30,
	}
	cfg.Normalize()

	fc := newStandbyFakeClient()
	var clockMu sync.Mutex
	t0 := time.Date(2026, 12, 24, 18, 41, 35, 0, time.UTC)
	curTime := t0

	// Run 1: start VM, replace job on same VM, then detach (simulate launchd SIGTERM/restart).
	ctx1, cancel1 := context.WithCancel(context.Background())
	var log1 bytes.Buffer
	wd1 := New(cfg, store, fc, nil, &log1)
	wd1.NowFn = func() time.Time {
		clockMu.Lock()
		defer clockMu.Unlock()
		return curTime
	}
	step := 0
	wd1.SleepFn = func(ctx context.Context, d time.Duration) bool {
		clockMu.Lock()
		curTime = curTime.Add(2 * time.Hour)
		step++
		s := step
		clockMu.Unlock()
		if s == 1 {
			// Enqueue a replace command on the same VM!
			_ = store.WriteCommand(&config.ControlCommand{
				ID:     "cmd-rep-1",
				Action: config.ActionReplace,
				Job: &config.JobSpec{
					ID:  "j-rep2",
					Cmd: "python3 stage2.py",
				},
			})
		} else if s >= 4 {
			cancel1()
			return false
		}
		return ctx.Err() == nil
	}

	_, err = wd1.Run(ctx1)
	if err != context.Canceled {
		t.Fatalf("first Run expected context.Canceled on detach, got %v\nlog:\n%s", err, log1.String())
	}

	st1, err := store.LoadState()
	if err != nil {
		t.Fatal(err)
	}
	wantAcq := t0.Format(time.RFC3339)
	if st1.VMAcquiredAt != wantAcq {
		t.Fatalf("after replace, state.VMAcquiredAt = %q, want original %q", st1.VMAcquiredAt, wantAcq)
	}
	if st1.CurrentJob == nil || st1.CurrentJob.Cmd != "python3 stage2.py" {
		t.Fatalf("expected replaced job stage2.py active, got %+v", st1.CurrentJob)
	}

	// Run 2: attach fresh watchdog (simulating launchd respawn 6 hours later!).
	clockMu.Lock()
	curTime = t0.Add(10 * time.Hour)
	clockMu.Unlock()

	cfg2, _ := store.LoadConfig()
	ctx2, cancel2 := context.WithCancel(context.Background())
	var log2 bytes.Buffer
	wd2 := New(cfg2, store, fc, nil, &log2)
	wd2.AttachOnly = true
	wd2.NowFn = func() time.Time {
		clockMu.Lock()
		defer clockMu.Unlock()
		return curTime
	}
	attTicks := 0
	wd2.SleepFn = func(ctx context.Context, d time.Duration) bool {
		attTicks++
		if attTicks >= 2 {
			cancel2()
			return false
		}
		return ctx.Err() == nil
	}
	_, _ = wd2.Run(ctx2)

	st2, err := store.LoadState()
	if err != nil {
		t.Fatal(err)
	}
	if st2.VMAcquiredAt != wantAcq {
		t.Fatalf("after attach/respawn, state.VMAcquiredAt = %q, want preserved %q\nlog2:\n%s", st2.VMAcquiredAt, wantAcq, log2.String())
	}
}

func TestStandbyImmediateCutoverFullLifecycle(t *testing.T) {
	tmp := t.TempDir()
	store, err := config.NewSessionStore("rot-imm", tmp)
	if err != nil {
		t.Fatal(err)
	}
	confPath := writeFakeDriveConf(t, tmp)
	cfg := &config.RunConfig{
		Session:            "rot-imm",
		Cmd:                "python3 train.py --resume",
		GPU:                "G4",
		RcloneConfig:       confPath,
		PreAcquireAfterSec: 22 * 3600,
		PreAcquireCutover:  config.CutoverImmediate,
		RotateGraceSec:     45,
		PollInterval:       30,
	}
	cfg.Normalize()

	// Also queue a follow-up job to confirm queue is preserved across proactive rotation!
	if _, err := store.EnqueueJob(config.JobSpec{ID: "q-next", Cmd: "python3 eval.py"}); err != nil {
		t.Fatal(err)
	}

	fc := newStandbyFakeClient()
	var clockMu sync.Mutex
	t0 := time.Date(2026, 12, 24, 18, 0, 0, 0, time.UTC)
	curTime := t0
	var logBuf bytes.Buffer

	wd := New(cfg, store, fc, nil, &logBuf)
	wd.StandbyPollInterval = 5 * time.Millisecond
	wd.StopPollInterval = 5 * time.Millisecond
	wd.BootstrapPollInterval = 5 * time.Millisecond
	wd.NowFn = func() time.Time {
		clockMu.Lock()
		defer clockMu.Unlock()
		return curTime
	}

	ticks := 0
	var runIDBeforeRotate string
	wd.SleepFn = func(ctx context.Context, d time.Duration) bool {
		// Give background standby goroutine a brief moment when acquiring.
		time.Sleep(15 * time.Millisecond)
		clockMu.Lock()
		ticks++
		tk := ticks
		if tk == 1 {
			runIDBeforeRotate = cfg.RunID
			// Jump to 22h -> triggers standby pre-acquisition!
			curTime = t0.Add(22 * time.Hour)
		} else {
			curTime = curTime.Add(30 * time.Second)
		}
		clockMu.Unlock()

		// Once rotation completes (primary becomes "rot-imm-standby"), let resumed job exit 0,
		// and then let queued job exit 0 so Run() terminates cleanly.
		st, _ := store.LoadState()
		if st != nil && st.Rotations >= 1 && st.VMState == "running" && st.CurrentJob != nil {
			fc.mu.Lock()
			if fc.jobAlive["default:rot-imm-standby"] {
				rc := 0
				fc.jobAlive["default:rot-imm-standby"] = false
				fc.exitCodes["default:rot-imm-standby"] = &rc
				fc.exitRunID["default:rot-imm-standby"] = st.RunID
			}
			fc.mu.Unlock()
		}
		if tk > 40 {
			return false
		}
		return ctx.Err() == nil
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("Run() = (%d, %v), want (0, nil)\nlog:\n%s", rc, err, logBuf.String())
	}

	st, err := store.LoadState()
	if err != nil {
		t.Fatal(err)
	}
	if st.Rotations != 1 {
		t.Fatalf("Rotations = %d, want 1\nlog:\n%s", st.Rotations, logBuf.String())
	}
	if st.ColabSession != "rot-imm-standby" {
		t.Fatalf("promoted ColabSession = %q, want rot-imm-standby", st.ColabSession)
	}
	if st.Standby != nil {
		t.Fatalf("expected Standby cleared after promotion, got %+v", st.Standby)
	}
	if st.VMAcquiredAt == "" || st.VMAcquiredAt == t0.Format(time.RFC3339) {
		t.Fatalf("expected VMAcquiredAt reset to standby's acquisition time (after t0=%s), got %q", t0.Format(time.RFC3339), st.VMAcquiredAt)
	}
	if runIDBeforeRotate == "" || st.RunID == runIDBeforeRotate {
		t.Fatalf("expected fresh RunID on resumed job after rotation (before=%q, final=%q)", runIDBeforeRotate, st.RunID)
	}

	fc.mu.Lock()
	defer fc.mu.Unlock()
	if len(fc.standbyPrepCalls) != 1 || fc.standbyPrepCalls[0] != "default:rot-imm-standby" {
		t.Fatalf("expected 1 StandbyPrep call on default:rot-imm-standby, got %v", fc.standbyPrepCalls)
	}
	if len(fc.deltaCutCalls) < 1 || fc.deltaCutCalls[0] != "default:rot-imm-standby" {
		t.Fatalf("expected ForceDriveRestore delta cutover call on default:rot-imm-standby, got %v", fc.deltaCutCalls)
	}
	foundRotateStopOp := false
	for _, c := range fc.stopOpCalls {
		if c == "default:rot-imm:stopSync=true:doSync=true:grace=45" {
			foundRotateStopOp = true
		}
	}
	if !foundRotateStopOp {
		t.Fatalf("expected primary rotate stop op with stopSync=true, doSync=true, grace=45; got %v", fc.stopOpCalls)
	}
	stoppedOldPrimary := false
	for _, s := range fc.stopCalls {
		if s == "default:rot-imm" {
			stoppedOldPrimary = true
		}
	}
	if !stoppedOldPrimary {
		t.Fatalf("expected old primary default:rot-imm to be explicitly stopped on cutover; stopCalls=%v", fc.stopCalls)
	}
	// Verify queued follow-up job also ran to completion on the promoted standby!
	foundQueuedEval := false
	for _, j := range st.JobHistory {
		if j.Cmd == "python3 eval.py" && j.Status == "completed" {
			foundQueuedEval = true
		}
	}
	if !foundQueuedEval {
		t.Fatalf("expected queued follow-up job 'python3 eval.py' to complete on promoted standby; history=%+v", st.JobHistory)
	}
}

func TestStandbyOnJobEndDualHeartbeatsAndCutover(t *testing.T) {
	tmp := t.TempDir()
	store, err := config.NewSessionStore("rot-end", tmp)
	if err != nil {
		t.Fatal(err)
	}
	confPath := writeFakeDriveConf(t, tmp)
	cfg := &config.RunConfig{
		Session:            "rot-end",
		Cmd:                "python3 stage1.py",
		GPU:                "G4",
		RcloneConfig:       confPath,
		PreAcquireAfterSec: 600,
		PreAcquireCutover:  config.CutoverOnJobEnd,
		PollInterval:       30,
	}
	cfg.Normalize()

	// Queue stage 2 so on-job-end rotates onto standby and runs stage 2 there!
	if _, err := store.EnqueueJob(config.JobSpec{ID: "q-s2", Cmd: "python3 stage2.py"}); err != nil {
		t.Fatal(err)
	}

	fc := newStandbyFakeClient()
	var clockMu sync.Mutex
	t0 := time.Date(2026, 12, 24, 18, 0, 0, 0, time.UTC)
	curTime := t0
	var logBuf bytes.Buffer

	wd := New(cfg, store, fc, nil, &logBuf)
	wd.StandbyPollInterval = 5 * time.Millisecond
	wd.BootstrapPollInterval = 5 * time.Millisecond
	wd.NowFn = func() time.Time {
		clockMu.Lock()
		defer clockMu.Unlock()
		return curTime
	}

	ticks := 0
	sawDualHB := false
	wd.SleepFn = func(ctx context.Context, d time.Duration) bool {
		time.Sleep(15 * time.Millisecond)
		clockMu.Lock()
		ticks++
		tk := ticks
		if tk == 1 {
			curTime = t0.Add(15 * time.Minute)
		} else {
			curTime = curTime.Add(30 * time.Second)
		}
		clockMu.Unlock()

		// Count standby probes while primary is still running!
		fc.mu.Lock()
		sbProbes := 0
		for _, p := range fc.probeCalls {
			if p == "default:rot-end-standby" {
				sbProbes++
			}
		}
		primAlive := fc.jobAlive["default:rot-end"]
		if sbProbes >= 2 && primAlive {
			sawDualHB = true
			// Now finish stage 1 on primary -> should trigger on-job-end cutover!
			rc := 0
			fc.jobAlive["default:rot-end"] = false
			fc.exitCodes["default:rot-end"] = &rc
			fc.exitRunID["default:rot-end"] = cfg.RunID
		}
		if fc.jobAlive["default:rot-end-standby"] {
			st, _ := store.LoadState()
			if st != nil && st.CurrentJob != nil && st.CurrentJob.Cmd == "python3 stage2.py" {
				rc := 0
				fc.jobAlive["default:rot-end-standby"] = false
				fc.exitCodes["default:rot-end-standby"] = &rc
				fc.exitRunID["default:rot-end-standby"] = st.RunID
			}
		}
		fc.mu.Unlock()
		if tk > 40 {
			return false
		}
		return ctx.Err() == nil
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("Run() = (%d, %v), want (0, nil)\nlog:\n%s", rc, err, logBuf.String())
	}
	if !sawDualHB {
		t.Fatalf("expected standby to receive dual heartbeats while primary stayed running in on-job-end mode\nlog:\n%s", logBuf.String())
	}
	st, _ := store.LoadState()
	if st.Rotations != 1 || st.ColabSession != "rot-end-standby" {
		t.Fatalf("expected on-job-end rotation to rot-end-standby, got rotations=%d colab_session=%q", st.Rotations, st.ColabSession)
	}
	fc.mu.Lock()
	defer fc.mu.Unlock()
	if len(fc.deltaCutCalls) < 1 || fc.deltaCutCalls[0] != "default:rot-end-standby" {
		t.Fatalf("expected stage 2 on promoted standby to pull Drive delta (ForceDriveRestore), got %v", fc.deltaCutCalls)
	}
}

func TestStandbyHTTP412DoesNotDisturbPrimary(t *testing.T) {
	tmp := t.TempDir()
	store, err := config.NewSessionStore("cap-412", tmp)
	if err != nil {
		t.Fatal(err)
	}
	confPath := writeFakeDriveConf(t, tmp)
	cfg := &config.RunConfig{
		Session:            "cap-412",
		Cmd:                "python3 train.py",
		GPU:                "G4",
		RcloneConfig:       confPath,
		PreAcquireAfterSec: 600,
		PollInterval:       30,
	}
	cfg.Normalize()

	fc := newStandbyFakeClient()
	fc.newSessionHook = func(acct, session, gpu string, highMem bool) (bool, colab.CmdResult) {
		if strings.Contains(session, "-standby") {
			return true, colab.CmdResult{ExitCode: 1, Stderr: "HTTP 412 Precondition Failed: too many assignments"}
		}
		return false, colab.CmdResult{}
	}

	var clockMu sync.Mutex
	t0 := time.Date(2026, 12, 24, 18, 0, 0, 0, time.UTC)
	curTime := t0
	var logBuf bytes.Buffer
	wd := New(cfg, store, fc, nil, &logBuf)
	wd.StandbyPollInterval = 10 * time.Millisecond
	wd.NowFn = func() time.Time {
		clockMu.Lock()
		defer clockMu.Unlock()
		return curTime
	}
	ticks := 0
	wd.SleepFn = func(ctx context.Context, d time.Duration) bool {
		time.Sleep(15 * time.Millisecond)
		clockMu.Lock()
		ticks++
		tk := ticks
		if tk == 1 {
			curTime = t0.Add(15 * time.Minute)
		} else {
			curTime = curTime.Add(30 * time.Second)
		}
		clockMu.Unlock()
		if tk >= 6 {
			rc := 0
			fc.mu.Lock()
			fc.jobAlive["default:cap-412"] = false
			fc.exitCodes["default:cap-412"] = &rc
			fc.exitRunID["default:cap-412"] = cfg.RunID
			fc.mu.Unlock()
		}
		return ctx.Err() == nil
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("primary must finish cleanly despite standby HTTP 412; got (%d, %v)\nlog:\n%s", rc, err, logBuf.String())
	}
	if !strings.Contains(logBuf.String(), "HTTP 412") {
		t.Fatalf("expected HTTP 412 quota handling in log, got:\n%s", logBuf.String())
	}
	// Primary must never have been restarted or disturbed.
	st, _ := store.LoadState()
	if st.Restarts != 0 {
		t.Fatalf("expected 0 restarts on primary, got %d", st.Restarts)
	}
}

func TestStandbyPrimaryDropPromotesReadyStandbyImmediately(t *testing.T) {
	tmp := t.TempDir()
	store, err := config.NewSessionStore("drop-failover", tmp)
	if err != nil {
		t.Fatal(err)
	}
	confPath := writeFakeDriveConf(t, tmp)
	cfg := &config.RunConfig{
		Session:            "drop-failover",
		Cmd:                "python3 train.py",
		GPU:                "G4",
		RcloneConfig:       confPath,
		PreAcquireAfterSec: 600,
		PreAcquireCutover:  config.CutoverOnJobEnd,
		FailureThreshold:   2,
		MaxRestarts:        0, // even with MaxRestarts=0, ready standby failover succeeds without reprovision!
		PollInterval:       30,
	}
	cfg.Normalize()

	fc := newStandbyFakeClient()
	var clockMu sync.Mutex
	t0 := time.Date(2026, 12, 24, 18, 0, 0, 0, time.UTC)
	curTime := t0
	var logBuf bytes.Buffer

	wd := New(cfg, store, fc, nil, &logBuf)
	wd.StandbyPollInterval = 5 * time.Millisecond
	wd.BootstrapPollInterval = 5 * time.Millisecond
	wd.NowFn = func() time.Time {
		clockMu.Lock()
		defer clockMu.Unlock()
		return curTime
	}

	ticks := 0
	droppedPrimary := false
	wd.SleepFn = func(ctx context.Context, d time.Duration) bool {
		time.Sleep(15 * time.Millisecond)
		clockMu.Lock()
		ticks++
		tk := ticks
		if tk == 1 {
			curTime = t0.Add(15 * time.Minute)
		} else {
			curTime = curTime.Add(30 * time.Second)
		}
		clockMu.Unlock()

		st, _ := store.LoadState()
		if !droppedPrimary && st != nil && st.Standby != nil && st.Standby.State == "ready" {
			droppedPrimary = true
			fc.mu.Lock()
			delete(fc.liveSessions, "default:drop-failover")
			delete(fc.jobAlive, "default:drop-failover")
			fc.mu.Unlock()
		} else if st != nil && st.Rotations >= 1 && st.VMState == "running" {
			fc.mu.Lock()
			if fc.jobAlive["default:drop-failover-standby"] {
				rc := 0
				fc.jobAlive["default:drop-failover-standby"] = false
				fc.exitCodes["default:drop-failover-standby"] = &rc
				fc.exitRunID["default:drop-failover-standby"] = st.RunID
			}
			fc.mu.Unlock()
		}
		if tk > 40 {
			return false
		}
		return ctx.Err() == nil
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("expected instant failover onto ready standby; got (%d, %v)\nlog:\n%s", rc, err, logBuf.String())
	}
	st, _ := store.LoadState()
	if st.Rotations != 1 || st.ColabSession != "drop-failover-standby" {
		t.Fatalf("expected promoted standby drop-failover-standby, got rotations=%d colab=%q", st.Rotations, st.ColabSession)
	}
	fc.mu.Lock()
	newCount := len(fc.newCalls)
	fc.mu.Unlock()
	if newCount != 2 {
		t.Fatalf("expected exactly 2 NewSession calls (initial primary + standby, ZERO reprovision after drop), got %d", newCount)
	}
}

func TestStandbyCleanupOnHoldDisableAndGracefulStop(t *testing.T) {
	// Part A: Live `hold --pre-acquire-after 0` disables rotation and stops ready standby immediately.
	tmp := t.TempDir()
	store, err := config.NewSessionStore("hold-off", tmp)
	if err != nil {
		t.Fatal(err)
	}
	confPath := writeFakeDriveConf(t, tmp)
	cfg := &config.RunConfig{
		Session:            "hold-off",
		Cmd:                "python3 train.py",
		GPU:                "G4",
		RcloneConfig:       confPath,
		PreAcquireAfterSec: 600,
		PreAcquireCutover:  config.CutoverOnJobEnd,
		PollInterval:       30,
	}
	cfg.Normalize()

	fc := newStandbyFakeClient()
	var clockMu sync.Mutex
	t0 := time.Date(2026, 12, 24, 18, 0, 0, 0, time.UTC)
	curTime := t0
	var logBuf bytes.Buffer
	wd := New(cfg, store, fc, nil, &logBuf)
	wd.StandbyPollInterval = 5 * time.Millisecond
	wd.BootstrapPollInterval = 5 * time.Millisecond
	wd.NowFn = func() time.Time {
		clockMu.Lock()
		defer clockMu.Unlock()
		return curTime
	}

	ticks := 0
	sentDisable := false
	wd.SleepFn = func(ctx context.Context, d time.Duration) bool {
		time.Sleep(15 * time.Millisecond)
		clockMu.Lock()
		ticks++
		tk := ticks
		if tk == 1 {
			curTime = t0.Add(15 * time.Minute)
		} else {
			curTime = curTime.Add(30 * time.Second)
		}
		clockMu.Unlock()

		st, _ := store.LoadState()
		if !sentDisable && st != nil && st.Standby != nil && st.Standby.State == "ready" {
			sentDisable = true
			z := 0
			_ = store.WriteCommand(&config.ControlCommand{
				ID:                 "cmd-disable-preacq",
				Action:             config.ActionHold,
				PreAcquireAfterSec: &z,
			})
		} else if sentDisable && tk >= 8 {
			rc := 0
			fc.mu.Lock()
			fc.jobAlive["default:hold-off"] = false
			fc.exitCodes["default:hold-off"] = &rc
			fc.exitRunID["default:hold-off"] = cfg.RunID
			fc.mu.Unlock()
		}
		if tk > 30 {
			return false
		}
		return ctx.Err() == nil
	}

	rc, err := wd.Run(context.Background())
	if err != nil || rc != 0 {
		t.Fatalf("Run() = (%d, %v), want (0, nil)\nlog:\n%s", rc, err, logBuf.String())
	}
	if !sentDisable {
		t.Fatalf("standby never reached ready before disable check\nlog:\n%s", logBuf.String())
	}
	ack, found, err := store.ReadAck("cmd-disable-preacq")
	if err != nil || !found || ack == nil || !ack.OK {
		t.Fatalf("expected OK ack for hold --pre-acquire-after 0, got found=%v ack=%+v err=%v", found, ack, err)
	}
	fc.mu.Lock()
	stoppedStandby := false
	for _, s := range fc.stopCalls {
		if s == "default:hold-off-standby" {
			stoppedStandby = true
		}
	}
	fc.mu.Unlock()
	if !stoppedStandby {
		t.Fatalf("expected standby VM stopped when disabled via hold; stopCalls=%v", fc.stopCalls)
	}

	// Part B: GracefulStopWithOptions stops BOTH primary and cross-account standby VM!
	tmpB := t.TempDir()
	storeB, err := config.NewSessionStore("stop-both", tmpB)
	if err != nil {
		t.Fatal(err)
	}
	acctStore, err := config.NewAccountStore(filepath.Join(tmpB, "cfg"))
	if err != nil {
		t.Fatal(err)
	}
	if err := acctStore.Upsert(config.AccountProfile{
		Name:            "acct2",
		AuthProvider:    config.AuthProviderADC,
		CredentialsFile: filepath.Join(tmpB, "cfg", "accounts", "acct2", "credentials.json"),
		SessionsFile:    filepath.Join(tmpB, "cfg", "accounts", "acct2", "sessions.json"),
	}); err != nil {
		t.Fatal(err)
	}

	fcB := newStandbyFakeClient()
	fcB.liveSessions["default:stop-both"] = true
	fcB.liveSessions["acct2:stop-both-standby"] = true
	_ = storeB.SaveConfig(&config.RunConfig{Session: "stop-both", Workdir: config.DefaultWorkdir, NoDriveSync: true})
	_ = storeB.SaveState(&config.SessionState{
		Session:      "stop-both",
		Account:      "default",
		ColabSession: "stop-both",
		Status:       "running",
		VMState:      "running",
		Standby: &config.StandbyState{
			ColabSession: "stop-both-standby",
			Account:      "acct2",
			State:        "ready",
		},
	})

	var stopOut bytes.Buffer
	if err := GracefulStopWithOptions(context.Background(), "stop-both", storeB, fcB, nil, StopOptions{
		DoSync:       false,
		AccountStore: acctStore,
	}, &stopOut); err != nil {
		t.Fatalf("GracefulStopWithOptions failed: %v\nout:\n%s", err, stopOut.String())
	}
	if fcB.liveSessions["default:stop-both"] || fcB.liveSessions["acct2:stop-both-standby"] {
		t.Fatalf("expected BOTH primary and cross-account standby stopped, live=%v\nout:\n%s", fcB.liveSessions, stopOut.String())
	}
	stAfter, _ := storeB.LoadState()
	if stAfter.Standby != nil {
		t.Fatalf("expected Standby cleared in state.json after GracefulStop, got %+v", stAfter.Standby)
	}
}

// TestOpusRegressionFixes covers the critical/high/medium/low findings from Opus 5.5 review:
//   - C1: Promoted standby entering idle (on-job-end -> idle -> stopFromIdle / GracefulStop)
//     MUST NOT run outbound Drive sync before delta restore (NeedsDeltaRestore persisted in state.json).
//   - H1: Primary with wedged kernel (SessionExists=true, probe fails >= aliveLimit) MUST still be
//     stopped via StopSession before promoting ready standby.
//   - H2: Failed attach preserves prevState.Standby in state.json without erasing it.
//   - H3: GracefulStopWithOptions stops standby even when stopping primary fails.
//   - M4: Cross-account promotion permanently sets RemoteExplicit & RcloneConfigExplicit in config.json.
//   - M5: attach --pre-acquire-after 0 stops an orphaned re-adopted standby VM immediately.
//   - M6: DiscoverExistingColabSession does NOT claim a separate logical session named "<session>-standby".
func TestOpusRegressionFixes(t *testing.T) {
	// --- C1: on-job-end -> idle -> stopFromIdle & GracefulStop must NEVER outbound-sync un-synced promoted standby ---
	t.Run("C1_NoOutboundSyncOnPromotedIdleStandby", func(t *testing.T) {
		tmp := t.TempDir()
		store, err := config.NewSessionStore("c1-guard", tmp)
		if err != nil {
			t.Fatal(err)
		}
		confPath := writeFakeDriveConf(t, tmp)
		cfg := &config.RunConfig{
			Session:            "c1-guard",
			Cmd:                "python3 train.py",
			GPU:                "G4",
			RcloneConfig:       confPath,
			IdleTimeoutSec:     60, // enter idle after job exit, then expire -> stopFromIdle!
			PreAcquireAfterSec: 600,
			PreAcquireCutover:  config.CutoverOnJobEnd,
			PollInterval:       30,
		}
		cfg.Normalize()

		fc := newStandbyFakeClient()
		var clockMu sync.Mutex
		t0 := time.Date(2026, 12, 24, 18, 0, 0, 0, time.UTC)
		curTime := t0
		var logBuf bytes.Buffer
		wd := New(cfg, store, fc, nil, &logBuf)
		wd.StandbyPollInterval = 5 * time.Millisecond
		wd.BootstrapPollInterval = 5 * time.Millisecond
		wd.NowFn = func() time.Time {
			clockMu.Lock()
			defer clockMu.Unlock()
			return curTime
		}
		ticks := 0
		finishedJob := false
		wd.SleepFn = func(ctx context.Context, d time.Duration) bool {
			time.Sleep(15 * time.Millisecond)
			clockMu.Lock()
			ticks++
			tk := ticks
			if tk == 1 {
				curTime = t0.Add(15 * time.Minute)
			} else {
				curTime = curTime.Add(45 * time.Second)
			}
			clockMu.Unlock()

			st, _ := store.LoadState()
			if !finishedJob && st != nil && st.Standby != nil && st.Standby.State == "ready" {
				finishedJob = true
				rc := 0
				fc.mu.Lock()
				fc.jobAlive["default:c1-guard"] = false
				fc.exitCodes["default:c1-guard"] = &rc
				fc.exitRunID["default:c1-guard"] = cfg.RunID
				fc.mu.Unlock()
			}
			if tk > 30 {
				return false
			}
			return ctx.Err() == nil
		}

		rc, err := wd.Run(context.Background())
		if err != nil || rc != 0 {
			t.Fatalf("Run() = (%d, %v), want (0, nil)\nlog:\n%s", rc, err, logBuf.String())
		}
		fc.mu.Lock()
		stopOps := append([]string(nil), fc.stopOpCalls...)
		fc.mu.Unlock()
		// Every stop op executed on the promoted standby MUST have doSync=false!
		foundStandbyStop := false
		for _, op := range stopOps {
			if strings.HasPrefix(op, "default:c1-guard-standby:") {
				foundStandbyStop = true
				if strings.Contains(op, "doSync=true") {
					t.Fatalf("C1 VIOLATION: stopFromIdle ran outbound Drive sync on un-synced promoted standby! stopOps=%v", stopOps)
				}
			}
		}
		if !foundStandbyStop {
			t.Fatalf("expected stopFromIdle to stop promoted standby with doSync=false; stopOps=%v\nlog:\n%s", stopOps, logBuf.String())
		}

		// Also verify GracefulStopWithOptions respects persisted NeedsDeltaRestore=true!
		tmpG := t.TempDir()
		storeG, _ := config.NewSessionStore("c1-stop", tmpG)
		fcG := newStandbyFakeClient()
		fcG.liveSessions["default:c1-stop-standby"] = true
		_ = storeG.SaveConfig(&config.RunConfig{Session: "c1-stop", ColabSession: "c1-stop-standby", Workdir: config.DefaultWorkdir})
		_ = storeG.SaveState(&config.SessionState{
			Session:           "c1-stop",
			ColabSession:      "c1-stop-standby",
			VMState:           "idle",
			NeedsDeltaRestore: true,
		})
		var outG bytes.Buffer
		if err := GracefulStopWithOptions(context.Background(), "c1-stop", storeG, fcG, nil, StopOptions{DoSync: true}, &outG); err != nil {
			t.Fatalf("GracefulStopWithOptions: %v", err)
		}
		for _, op := range fcG.stopOpCalls {
			if strings.Contains(op, "doSync=true") {
				t.Fatalf("C1 VIOLATION: GracefulStop ran doSync=true despite NeedsDeltaRestore=true: %v", fcG.stopOpCalls)
			}
		}
	})

	// --- H1: Wedged primary (still listed on Colab) MUST be explicitly stopped on failover ---
	t.Run("H1_WedgedPrimaryStoppedOnFailover", func(t *testing.T) {
		tmp := t.TempDir()
		store, _ := config.NewSessionStore("h1-wedge", tmp)
		confPath := writeFakeDriveConf(t, tmp)
		cfg := &config.RunConfig{
			Session:          "h1-wedge",
			Cmd:              "python3 train.py",
			GPU:              "G4",
			RcloneConfig:     confPath,
			FailureThreshold: 1,
		}
		cfg.Normalize()
		fc := newStandbyFakeClient()
		fc.liveSessions["default:h1-wedge"] = true // STILL LISTED (wedged kernel!)
		fc.liveSessions["default:h1-wedge-standby"] = true
		wd := New(cfg, store, fc, nil, &bytes.Buffer{})
		wd.standby = &standbyRuntime{
			Account:      &config.AccountProfile{Name: config.DefaultAccountName},
			ColabSession: "h1-wedge-standby",
			GPUName:      "G4",
			VRAMGB:       96,
			State:        standbyStateReady,
			AcquiredAt:   time.Now().UTC(),
			Prepped:      true,
			SetupDone:    true,
		}
		st := &config.SessionState{Session: "h1-wedge", Status: "running", VMState: "running"}
		handled, _ := wd.failoverToStandbyOnPrimaryLoss(context.Background(), st)
		if !handled {
			t.Fatalf("expected failoverToStandbyOnPrimaryLoss to handle failover")
		}
		if fc.liveSessions["default:h1-wedge"] {
			t.Fatalf("H1 VIOLATION: wedged old primary VM was NOT stopped during failover! stopCalls=%v", fc.stopCalls)
		}
	})

	// --- H2: Failed attach preserves prevState.Standby in state.json ---
	t.Run("H2_FailedAttachPreservesStandbyState", func(t *testing.T) {
		tmp := t.TempDir()
		store, _ := config.NewSessionStore("h2-att", tmp)
		_ = store.SaveState(&config.SessionState{
			Session:      "h2-att",
			Status:       "running",
			VMState:      "running",
			ColabSession: "h2-att",
			Standby: &config.StandbyState{
				ColabSession: "h2-att-standby",
				Account:      "default",
				State:        "ready",
			},
		})
		cfg := &config.RunConfig{Session: "h2-att", Cmd: "echo hi", NoDriveSync: true}
		cfg.Normalize()
		fc := newStandbyFakeClient() // neither primary nor standby live -> attach fails
		wd := New(cfg, store, fc, nil, &bytes.Buffer{})
		wd.AttachOnly = true
		if _, err := wd.Run(context.Background()); err == nil {
			t.Fatalf("expected attach to fail when no VM is live")
		}
		stAfter, _ := store.LoadState()
		if stAfter == nil || stAfter.Standby == nil || stAfter.Standby.ColabSession != "h2-att-standby" {
			t.Fatalf("H2 VIOLATION: failed attach erased prevState.Standby: %+v", stAfter)
		}
	})

	// --- H3: GracefulStopWithOptions still stops standby even if stopping primary fails ---
	t.Run("H3_GracefulStopStopsStandbyEvenIfPrimaryStopFails", func(t *testing.T) {
		tmp := t.TempDir()
		store, _ := config.NewSessionStore("h3-stop", tmp)
		fc := &failPrimaryStopClient{standbyFakeClient: newStandbyFakeClient(), failSession: "h3-stop"}
		fc.liveSessions["default:h3-stop"] = true
		fc.liveSessions["default:h3-stop-standby"] = true
		_ = store.SaveConfig(&config.RunConfig{Session: "h3-stop", Workdir: config.DefaultWorkdir, NoDriveSync: true})
		_ = store.SaveState(&config.SessionState{
			Session:      "h3-stop",
			ColabSession: "h3-stop",
			Standby:      &config.StandbyState{ColabSession: "h3-stop-standby", Account: "default", State: "ready"},
		})
		var out bytes.Buffer
		err := GracefulStopWithOptions(context.Background(), "h3-stop", store, fc, nil, StopOptions{DoSync: false}, &out)
		if err == nil {
			t.Fatalf("expected error from failed primary stop")
		}
		if fc.liveSessions["default:h3-stop-standby"] {
			t.Fatalf("H3 VIOLATION: standby VM was NOT stopped when primary stop failed! out:\n%s", out.String())
		}
		stAfter, _ := store.LoadState()
		if stAfter.Standby != nil {
			t.Fatalf("expected Standby cleared in state.json once stopped, got %+v", stAfter.Standby)
		}
	})

	// --- M4: Cross-account promotion permanently sets RemoteExplicit & RcloneConfigExplicit ---
	t.Run("M4_CrossAccountPromotionPinsRemoteExplicitly", func(t *testing.T) {
		tmp := t.TempDir()
		store, _ := config.NewSessionStore("m4-xacct", tmp)
		cfg := &config.RunConfig{
			Session:      "m4-xacct",
			Account:      "acct1",
			Remote:       "gdrive1:colab-work/m4-xacct",
			RcloneConfig: "/tmp/acct1.conf",
			Cmd:          "echo ok",
		}
		cfg.Normalize()
		wd := New(cfg, store, newStandbyFakeClient(), nil, &bytes.Buffer{})
		wd.standby = &standbyRuntime{
			Account: &config.AccountProfile{
				Name:         "acct2",
				RemotePrefix: "gdrive2:colab-work",
				RcloneConfig: "/tmp/acct2.conf",
			},
			ColabSession: "m4-xacct-standby",
			State:        standbyStateReady,
			AcquiredAt:   time.Now().UTC(),
		}
		st := &config.SessionState{Session: "m4-xacct"}
		wd.promoteStandbyToPrimary(st)
		if !wd.Cfg.RemoteExplicit || !wd.Cfg.RcloneConfigExplicit {
			t.Fatalf("M4 VIOLATION: expected RemoteExplicit & RcloneConfigExplicit pinned true after cross-account promotion")
		}
		// Calling setActiveAccount later must NOT overwrite Remote or RcloneConfig!
		wd.setActiveAccount(&config.AccountProfile{Name: "acct2", RemotePrefix: "gdrive2:colab-work", RcloneConfig: "/tmp/acct2.conf"})
		if wd.Cfg.Remote != "gdrive1:colab-work/m4-xacct" || wd.Cfg.RcloneConfig != "/tmp/acct1.conf" {
			t.Fatalf("M4 VIOLATION: Remote/RcloneConfig drifted after setActiveAccount: remote=%q conf=%q", wd.Cfg.Remote, wd.Cfg.RcloneConfig)
		}
	})

	// --- M5: attach with PreAcquireAfterSec==0 stops orphaned standby instead of re-adopting ---
	t.Run("M5_AttachWithPreAcquireDisabledStopsStandby", func(t *testing.T) {
		tmp := t.TempDir()
		store, _ := config.NewSessionStore("m5-att0", tmp)
		cfg := &config.RunConfig{Session: "m5-att0", Cmd: "echo ok", PreAcquireAfterSec: 0, NoDriveSync: true}
		cfg.Normalize()
		fc := newStandbyFakeClient()
		fc.liveSessions["default:m5-att0"] = true
		fc.liveSessions["default:m5-att0-standby"] = true
		wd := New(cfg, store, fc, nil, &bytes.Buffer{})
		prevSt := &config.SessionState{
			Session: "m5-att0",
			Standby: &config.StandbyState{ColabSession: "m5-att0-standby", Account: "default", State: "ready"},
		}
		st := &config.SessionState{Session: "m5-att0", Standby: prevSt.Standby}
		wd.restoreStandbyOnAttach(context.Background(), prevSt, st)
		if wd.standby != nil || st.Standby != nil {
			t.Fatalf("M5 VIOLATION: standby re-adopted despite PreAcquireAfterSec==0")
		}
		if fc.liveSessions["default:m5-att0-standby"] {
			t.Fatalf("M5 VIOLATION: orphaned standby VM was not stopped on attach with PreAcquireAfterSec==0")
		}
	})

	// --- M6: DiscoverExistingColabSession must NOT claim an unrelated logical session named "<session>-standby" ---
	t.Run("M6_DiscoveryDoesNotClaimUnrelatedStandbyNamedSession", func(t *testing.T) {
		fc := newStandbyFakeClient()
		fc.liveSessions["default:foo-standby"] = true
		_, foundSess, _ := DiscoverExistingColabSession(context.Background(), fc, nil, "foo", "")
		if foundSess != "" {
			t.Fatalf("M6 VIOLATION: DiscoverExistingColabSession claimed unrelated session %q for base 'foo'", foundSess)
		}
	})
}

type failPrimaryStopClient struct {
	*standbyFakeClient
	failSession string
}

func (f *failPrimaryStopClient) StopSession(ctx context.Context, session string) colab.CmdResult {
	if session == f.failSession {
		return colab.CmdResult{ExitCode: 1, Stderr: "simulated Colab stop error"}
	}
	return f.standbyFakeClient.StopSession(ctx, session)
}

type failStopOpSyncClient struct {
	*standbyFakeClient
}

func (f *failStopOpSyncClient) ExecPython(ctx context.Context, session, code string, kernelTimeoutSec int) colab.CmdResult {
	if strings.Contains(code, "COLAB_RUNNER_STOP=") {
		f.r().mu.Lock()
		f.r().jobAlive[f.key(session)] = false
		f.r().mu.Unlock()
		b, _ := json.Marshal(colab.StopOpStatus{
			Phase:    "error",
			Error:    "colab-runner-sync failed: Drive storage quota exceeded",
			ExitCode: 1,
			JobAlive: false,
		})
		return colab.CmdResult{ExitCode: 0, Stdout: "COLAB_RUNNER_STOP=" + string(b) + "\n"}
	}
	return f.standbyFakeClient.ExecPython(ctx, session, code, kernelTimeoutSec)
}

// TestPass2OpusFixes covers the Pass 2 Opus 5.5 review findings:
//   - High: failed final Drive sync during ActionRotate MUST abort rotation, release standby,
//     and preserve/resume on the live primary VM (NEVER destroy unsynced primary checkpoints!).
//   - Low-Medium & Nit: `hold --release` during failover updates IdleTimeoutSec=0 WITHOUT
//     discarding the live standby; empty `hold` returns an error ack.
//   - Low: GracefulStopWithOptions scans candidate accounts when stPrev.Standby was mid-acquiring
//     with Account="" across multiple accounts.
func TestPass2OpusFixes(t *testing.T) {
	t.Run("High_FailedRotateDriveSyncPreservesPrimaryVM", func(t *testing.T) {
		tmp := t.TempDir()
		store, _ := config.NewSessionStore("sync-fail-rot", tmp)
		confPath := writeFakeDriveConf(t, tmp)
		cfg := &config.RunConfig{
			Session:            "sync-fail-rot",
			Cmd:                "python3 train.py",
			GPU:                "G4",
			RcloneConfig:       confPath,
			PreAcquireAfterSec: 600,
			PreAcquireCutover:  config.CutoverImmediate,
		}
		cfg.Normalize()

		fc := &failStopOpSyncClient{standbyFakeClient: newStandbyFakeClient()}
		fc.liveSessions["default:sync-fail-rot"] = true
		fc.liveSessions["default:sync-fail-rot-standby"] = true
		fc.jobAlive["default:sync-fail-rot"] = true

		var logBuf bytes.Buffer
		wd := New(cfg, store, fc, nil, &logBuf)
		wd.standby = &standbyRuntime{
			Account:      &config.AccountProfile{Name: config.DefaultAccountName},
			ColabSession: "sync-fail-rot-standby",
			GPUName:      "G4",
			VRAMGB:       96,
			State:        standbyStateCuttingOver,
			AcquiredAt:   time.Now().UTC(),
			Prepped:      true,
			SetupDone:    true,
		}
		origRunID := cfg.RunID
		st := &config.SessionState{
			Session:      "sync-fail-rot",
			ColabSession: "sync-fail-rot",
			RunID:        origRunID,
			Status:       "rotating",
			VMState:      "rotating",
			CurrentJob:   &config.JobRecord{ID: "job-001", Seq: 1, RunID: origRunID, Cmd: cfg.Cmd, Status: "running"},
			PendingTransition: &config.PendingTransition{
				Action:        config.ActionRotate,
				OpID:          "op-rot-syncfail",
				Phase:         "syncing",
				StopStarted:   true,
				PreviousRunID: origRunID,
				NoSync:        false,
				GraceSec:      60,
			},
		}

		fails := 0
		lastRC := 0
		exitNow, _, exitErr := wd.stepPendingTransition(context.Background(), st, &fails, &lastRC)
		if exitNow || exitErr != nil {
			t.Fatalf("unexpected exit on aborted rotation: exitNow=%v err=%v", exitNow, exitErr)
		}
		// Primary MUST remain alive (never stopped/destroyed!) and standby MUST be stopped!
		if !fc.liveSessions["default:sync-fail-rot"] {
			t.Fatalf("HIGH VIOLATION: primary VM was destroyed after rotate final Drive sync failed! stopCalls=%v", fc.stopCalls)
		}
		if fc.liveSessions["default:sync-fail-rot-standby"] {
			t.Fatalf("expected standby VM released after rotation aborted on sync failure! stopCalls=%v", fc.stopCalls)
		}
		if st.Rotations != 0 || st.ColabSession != "sync-fail-rot" {
			t.Fatalf("expected session stayed on primary with 0 rotations, got rotations=%d colab=%q", st.Rotations, st.ColabSession)
		}
		if st.PendingTransition != nil || st.Standby != nil {
			t.Fatalf("expected PendingTransition and Standby cleared, got tr=%+v sb=%+v", st.PendingTransition, st.Standby)
		}
		if !fc.jobAlive["default:sync-fail-rot"] || st.VMState != "running" {
			t.Fatalf("expected job relaunched on preserved primary VM, jobAlive=%v vmState=%q\nlog:\n%s", fc.jobAlive["default:sync-fail-rot"], st.VMState, logBuf.String())
		}
		if wd.standbyNextRetryAt.IsZero() {
			t.Fatalf("expected backoff set on standbyNextRetryAt after aborted rotation")
		}
	})

	t.Run("LowMed_HoldReleaseDuringFailoverKeepsStandby", func(t *testing.T) {
		tmp := t.TempDir()
		store, _ := config.NewSessionStore("hold-failover", tmp)
		cfg := &config.RunConfig{Session: "hold-failover", Cmd: "echo ok", IdleTimeoutSec: 1800, NoDriveSync: true}
		cfg.Normalize()
		fc := newStandbyFakeClient()
		fc.liveSessions["default:hold-failover-standby"] = true

		wd := New(cfg, store, fc, nil, &bytes.Buffer{})
		wd.StandbyPollInterval = 5 * time.Millisecond
		wd.standby = &standbyRuntime{
			Account:          &config.AccountProfile{Name: config.DefaultAccountName},
			ColabSession:     "hold-failover-standby",
			State:            standbyStateBootstrapping,
			BootstrapOpID:    "op-sb-1",
			BootstrapStarted: true,
		}
		z := 0
		_ = store.WriteCommand(&config.ControlCommand{ID: "cmd-rel", Action: config.ActionHold, IdleTimeoutSec: &z})
		_ = store.WriteCommand(&config.ControlCommand{ID: "cmd-empty", Action: config.ActionHold})

		st := &config.SessionState{Session: "hold-failover", VMState: "recovering", IdleTimeoutSec: 1800}
		if ready := wd.waitStandbyBootstrapDone(context.Background(), st); !ready {
			t.Fatalf("expected waitStandbyBootstrapDone to keep standby and complete ready=true despite hold --release")
		}
		if wd.Cfg.IdleTimeoutSec != 0 {
			t.Fatalf("expected IdleTimeoutSec updated to 0, got %d", wd.Cfg.IdleTimeoutSec)
		}
		if !fc.liveSessions["default:hold-failover-standby"] {
			t.Fatalf("standby VM must NOT be discarded by hold --release during failover!")
		}
		ackRel, foundRel, _ := store.ReadAck("cmd-rel")
		if !foundRel || !ackRel.OK {
			t.Fatalf("expected OK ack for hold --release, got found=%v ack=%+v", foundRel, ackRel)
		}
		ackEmpty, foundEmpty, _ := store.ReadAck("cmd-empty")
		if !foundEmpty || ackEmpty.OK || ackEmpty.Error == "" {
			t.Fatalf("expected error ack for empty hold command, got found=%v ack=%+v", foundEmpty, ackEmpty)
		}
	})

	t.Run("Low_MultiAccountStopCleansMidAcquireStandby", func(t *testing.T) {
		tmp := t.TempDir()
		store, _ := config.NewSessionStore("stop-acq", tmp)
		acctStore, _ := config.NewAccountStore(filepath.Join(tmp, "cfg"))
		_ = acctStore.Upsert(config.AccountProfile{
			Name:            "acct2",
			AuthProvider:    config.AuthProviderADC,
			CredentialsFile: filepath.Join(tmp, "cfg", "accounts", "acct2", "credentials.json"),
			SessionsFile:    filepath.Join(tmp, "cfg", "accounts", "acct2", "sessions.json"),
		})

		fc := newStandbyFakeClient()
		fc.liveSessions["default:stop-acq"] = true
		fc.liveSessions["acct2:stop-acq-standby"] = true // late win on acct2 while state had Account=""!
		_ = store.SaveConfig(&config.RunConfig{
			Session:     "stop-acq",
			Accounts:    []string{"default", "acct2"},
			Workdir:     config.DefaultWorkdir,
			NoDriveSync: true,
		})
		_ = store.SaveState(&config.SessionState{
			Session:      "stop-acq",
			ColabSession: "stop-acq",
			Standby: &config.StandbyState{
				ColabSession: "stop-acq-standby",
				Account:      "", // acquiring state before winning account was known!
				State:        "acquiring",
			},
		})
		var out bytes.Buffer
		if err := GracefulStopWithOptions(context.Background(), "stop-acq", store, fc, nil, StopOptions{
			DoSync:       false,
			AccountStore: acctStore,
		}, &out); err != nil {
			t.Fatalf("GracefulStopWithOptions: %v", err)
		}
		if fc.liveSessions["acct2:stop-acq-standby"] {
			t.Fatalf("expected multi-account mid-acquire standby on acct2 stopped! out:\n%s", out.String())
		}
	})
}

// TestPass3OpusFixes covers the Pass 3 Opus 5.5 review findings:
//   - Medium 1: GracefulStopWithOptions must NOT skip scanning the standby session name when
//     post-rotation standby name toggles back to the logical session name (`sbSess == session`),
//     while still skipping an unrelated separate local session directory when `sbSess != session`.
//   - Medium 2: Repeated failed rotate Drive syncs back off exponentially (10m -> 30m -> 60m)
//     and trip a circuit breaker at 3 consecutive failures (without conflating with entitlement
//     permanent blocks), automatically resetting as soon as Drive sync (`LastSync`) advances.
//   - Nit 3: Aborted rotation with CancelAfterRotate honors AdvanceNext (launches next queued job),
//     pauses remaining queue when !AdvanceNext, and persists default IdleTimeoutSec via SaveConfig.
func TestPass3OpusFixes(t *testing.T) {
	t.Run("Medium1_SwappedPostRotationMultiAccountStop", func(t *testing.T) {
		// Case A: Mid-acquire standby whose toggled name equals the logical session name ("stop-swap"),
		// while primary is on "stop-swap-standby" after an earlier rotation.
		t.Run("MidAcquireToggledNameEqualsSession", func(t *testing.T) {
			tmp := t.TempDir()
			store, _ := config.NewSessionStore("stop-swap", tmp)
			acctStore, _ := config.NewAccountStore(filepath.Join(tmp, "cfg"))
			_ = acctStore.Upsert(config.AccountProfile{
				Name:            "acct2",
				AuthProvider:    config.AuthProviderADC,
				CredentialsFile: filepath.Join(tmp, "cfg", "accounts", "acct2", "credentials.json"),
				SessionsFile:    filepath.Join(tmp, "cfg", "accounts", "acct2", "sessions.json"),
			})

			fc := newStandbyFakeClient()
			fc.liveSessions["default:stop-swap-standby"] = true
			fc.liveSessions["acct2:stop-swap"] = true // late win on acct2 with toggled standby name == session!
			_ = store.SaveConfig(&config.RunConfig{
				Session:     "stop-swap",
				Accounts:    []string{"default", "acct2"},
				Workdir:     config.DefaultWorkdir,
				NoDriveSync: true,
			})
			_ = store.SaveState(&config.SessionState{
				Session:      "stop-swap",
				ColabSession: "stop-swap-standby",
				Rotations:    1,
				Standby: &config.StandbyState{
					ColabSession: "stop-swap",
					Account:      "", // acquiring state before winning account was known
					State:        "acquiring",
				},
			})
			var out bytes.Buffer
			if err := GracefulStopWithOptions(context.Background(), "stop-swap", store, fc, nil, StopOptions{
				DoSync:       false,
				AccountStore: acctStore,
			}, &out); err != nil {
				t.Fatalf("GracefulStopWithOptions: %v", err)
			}
			if fc.liveSessions["acct2:stop-swap"] {
				t.Fatalf("PASS3 MEDIUM 1 VIOLATION: post-rotation swapped standby acct2:stop-swap leaked! out:\n%s", out.String())
			}
			if fc.liveSessions["default:stop-swap-standby"] {
				t.Fatalf("expected primary default:stop-swap-standby stopped! out:\n%s", out.String())
			}
		})

		// Case B: Unrecorded standby (state.Standby == nil after crash) while primary is "stop-swap-standby".
		t.Run("FallbackUnrecordedStandbyToggledName", func(t *testing.T) {
			tmp := t.TempDir()
			store, _ := config.NewSessionStore("stop-swap", tmp)
			acctStore, _ := config.NewAccountStore(filepath.Join(tmp, "cfg"))
			_ = acctStore.Upsert(config.AccountProfile{
				Name:            "acct2",
				AuthProvider:    config.AuthProviderADC,
				CredentialsFile: filepath.Join(tmp, "cfg", "accounts", "acct2", "credentials.json"),
				SessionsFile:    filepath.Join(tmp, "cfg", "accounts", "acct2", "sessions.json"),
			})

			fc := newStandbyFakeClient()
			fc.liveSessions["default:stop-swap-standby"] = true
			fc.liveSessions["acct2:stop-swap"] = true
			_ = store.SaveConfig(&config.RunConfig{
				Session:     "stop-swap",
				Accounts:    []string{"default", "acct2"},
				Workdir:     config.DefaultWorkdir,
				NoDriveSync: true,
			})
			_ = store.SaveState(&config.SessionState{
				Session:      "stop-swap",
				ColabSession: "stop-swap-standby",
				Rotations:    1,
				Standby:      nil, // unrecorded
			})
			var out bytes.Buffer
			if err := GracefulStopWithOptions(context.Background(), "stop-swap", store, fc, nil, StopOptions{
				DoSync:       false,
				AccountStore: acctStore,
			}, &out); err != nil {
				t.Fatalf("GracefulStopWithOptions: %v", err)
			}
			if fc.liveSessions["acct2:stop-swap"] {
				t.Fatalf("PASS3 MEDIUM 1 VIOLATION: unrecorded post-rotation standby acct2:stop-swap leaked! out:\n%s", out.String())
			}
		})

		// Case C: Negative guard — a genuinely separate local session literally named "<session>-standby"
		// MUST still be protected when stopping "<session>".
		t.Run("UnrelatedSeparateStandbyNamedSessionProtected", func(t *testing.T) {
			tmp := t.TempDir()
			store, _ := config.NewSessionStore("foo", tmp)
			// Create a separate local session directory literally named "foo-standby".
			_, _ = config.NewSessionStore("foo-standby", tmp)

			fc := newStandbyFakeClient()
			fc.liveSessions["default:foo"] = true
			fc.liveSessions["default:foo-standby"] = true
			_ = store.SaveConfig(&config.RunConfig{
				Session:     "foo",
				Workdir:     config.DefaultWorkdir,
				NoDriveSync: true,
			})
			_ = store.SaveState(&config.SessionState{
				Session:      "foo",
				ColabSession: "foo",
				Standby:      nil,
			})
			var out bytes.Buffer
			if err := GracefulStopWithOptions(context.Background(), "foo", store, fc, nil, StopOptions{DoSync: false}, &out); err != nil {
				t.Fatalf("GracefulStopWithOptions: %v", err)
			}
			if !fc.liveSessions["default:foo-standby"] {
				t.Fatalf("unrelated separate local session 'foo-standby' should NOT have been stopped! out:\n%s", out.String())
			}
		})
	})

	t.Run("Medium2_RepeatedRotateSyncFailuresBackoffBreakerAndRecovery", func(t *testing.T) {
		tmp := t.TempDir()
		store, _ := config.NewSessionStore("rot-breaker", tmp)
		confPath := writeFakeDriveConf(t, tmp)
		cfg := &config.RunConfig{
			Session:            "rot-breaker",
			Cmd:                "python3 train.py",
			GPU:                "G4",
			RcloneConfig:       confPath,
			PreAcquireAfterSec: 600,
			PreAcquireCutover:  config.CutoverImmediate,
		}
		cfg.Normalize()

		fc := &failStopOpSyncClient{standbyFakeClient: newStandbyFakeClient()}
		fc.liveSessions["default:rot-breaker"] = true

		now := time.Date(2026, 4, 1, 10, 20, 0, 0, time.UTC)
		var logBuf bytes.Buffer
		wd := New(cfg, store, fc, nil, &logBuf)
		wd.NowFn = func() time.Time { return now }
		wd.vmAcquiredAt = now.Add(-20 * time.Minute) // past PreAcquireAfterSec (10m)

		st := &config.SessionState{
			Session:      "rot-breaker",
			ColabSession: "rot-breaker",
			RunID:        cfg.RunID,
			Status:       "running",
			VMState:      "running",
			LastSyncAt:   "2026-04-01T10:00:00Z",
			CurrentJob:   &config.JobRecord{ID: "job-001", Seq: 1, RunID: cfg.RunID, Cmd: cfg.Cmd, Status: "running"},
		}

		triggerRotateSyncFailure := func(idx int) {
			fc.liveSessions["default:rot-breaker-standby"] = true
			fc.jobAlive["default:rot-breaker"] = true
			wd.standby = &standbyRuntime{
				Account:      &config.AccountProfile{Name: config.DefaultAccountName},
				ColabSession: "rot-breaker-standby",
				GPUName:      "G4",
				VRAMGB:       96,
				State:        standbyStateCuttingOver,
				AcquiredAt:   now,
				Prepped:      true,
				SetupDone:    true,
			}
			st.Status = "rotating"
			st.VMState = "rotating"
			st.PendingTransition = &config.PendingTransition{
				Action:        config.ActionRotate,
				OpID:          fmt.Sprintf("op-fail-%d", idx),
				Phase:         "syncing",
				StopStarted:   true,
				PreviousRunID: cfg.RunID,
				NoSync:        false,
				GraceSec:      60,
			}
			fails := 0
			lastRC := 0
			exitNow, _, err := wd.stepPendingTransition(context.Background(), st, &fails, &lastRC)
			if exitNow || err != nil {
				t.Fatalf("failure #%d: unexpected exitNow=%v err=%v", idx, exitNow, err)
			}
		}

		// Failure #1 -> 10m backoff.
		triggerRotateSyncFailure(1)
		if wd.standbyRotateSyncFails != 1 {
			t.Fatalf("expected standbyRotateSyncFails=1, got %d", wd.standbyRotateSyncFails)
		}
		if got := wd.standbyNextRetryAt.Sub(now); got != 10*time.Minute {
			t.Fatalf("expected 10m backoff on failure #1, got %v", got)
		}
		now = now.Add(5 * time.Minute)
		if wd.shouldStartStandby(st) {
			t.Fatalf("should NOT start standby during 10m backoff after failure #1")
		}
		now = now.Add(6 * time.Minute) // +11m total
		if !wd.shouldStartStandby(st) {
			t.Fatalf("expected shouldStartStandby=true after 10m backoff elapsed")
		}

		// Failure #2 -> 30m backoff.
		triggerRotateSyncFailure(2)
		if wd.standbyRotateSyncFails != 2 {
			t.Fatalf("expected standbyRotateSyncFails=2, got %d", wd.standbyRotateSyncFails)
		}
		if got := wd.standbyNextRetryAt.Sub(now); got != 30*time.Minute {
			t.Fatalf("expected 30m backoff on failure #2, got %v", got)
		}
		now = now.Add(20 * time.Minute)
		if wd.shouldStartStandby(st) {
			t.Fatalf("should NOT start standby during 30m backoff after failure #2")
		}
		now = now.Add(11 * time.Minute) // +31m total
		if !wd.shouldStartStandby(st) {
			t.Fatalf("expected shouldStartStandby=true after 30m backoff elapsed")
		}

		// Failure #3 -> circuit breaker trips!
		triggerRotateSyncFailure(3)
		if wd.standbyRotateSyncFails != 3 {
			t.Fatalf("expected standbyRotateSyncFails=3, got %d", wd.standbyRotateSyncFails)
		}
		if wd.standbyPermanentBlocked {
			t.Fatalf("sync-fail breaker must stay independent of entitlement standbyPermanentBlocked")
		}
		now = now.Add(10 * time.Hour)
		if wd.shouldStartStandby(st) {
			t.Fatalf("PASS3 MEDIUM 2 VIOLATION: circuit breaker should pause automatic rotations after 3 consecutive sync failures even 10h later")
		}

		// Stale LastSync timestamp must NOT reset breaker.
		wd.noteDriveSyncObserved(st, "2026-04-01T10:00:00Z")
		if wd.standbyRotateSyncFails != 3 || wd.shouldStartStandby(st) {
			t.Fatalf("stale LastSync timestamp should NOT reset breaker")
		}

		// Fresh LastSync timestamp automatically recovers and re-enables rotation!
		wd.noteDriveSyncObserved(st, "2026-04-01T12:00:00Z")
		if wd.standbyRotateSyncFails != 0 || !wd.standbyNextRetryAt.IsZero() {
			t.Fatalf("expected fresh LastSync to reset sync-fail breaker/backoff, got fails=%d next=%v", wd.standbyRotateSyncFails, wd.standbyNextRetryAt)
		}
		if !wd.shouldStartStandby(st) {
			t.Fatalf("expected shouldStartStandby=true after Drive sync recovered")
		}

		// Entitlement permanent block MUST NOT be cleared by a fresh Drive sync.
		wd.standbyPermanentBlocked = true
		wd.standbyRotateSyncFails = 1
		wd.standbyRotateSyncFailAt = "2026-04-01T12:00:00Z"
		wd.noteDriveSyncObserved(st, "2026-04-01T12:05:00Z")
		if wd.standbyRotateSyncFails != 0 {
			t.Fatalf("expected sync-fail count cleared on fresh sync")
		}
		if !wd.standbyPermanentBlocked || wd.shouldStartStandby(st) {
			t.Fatalf("entitlement standbyPermanentBlocked must NOT be cleared by Drive sync recovery")
		}
	})

	t.Run("Nit3_CancelAfterRotateAbortedSyncHonorsAdvanceNextAndSavesIdleConfig", func(t *testing.T) {
		// Subcase A: AdvanceNext == true pops and launches the queued job on preserved primary VM.
		t.Run("AdvanceNextLaunchesQueuedJob", func(t *testing.T) {
			tmp := t.TempDir()
			store, _ := config.NewSessionStore("rot-cancel-next", tmp)
			confPath := writeFakeDriveConf(t, tmp)
			cfg := &config.RunConfig{
				Session:            "rot-cancel-next",
				Cmd:                "python3 job1.py",
				GPU:                "G4",
				RcloneConfig:       confPath,
				PreAcquireAfterSec: 600,
			}
			cfg.Normalize()
			_ = store.SaveConfig(cfg)
			_, _ = store.EnqueueJob(config.JobSpec{ID: "j-next", Name: "stage2", Cmd: "python3 job2.py"})

			fc := &failStopOpSyncClient{standbyFakeClient: newStandbyFakeClient()}
			fc.liveSessions["default:rot-cancel-next"] = true
			fc.liveSessions["default:rot-cancel-next-standby"] = true
			fc.jobAlive["default:rot-cancel-next"] = true

			wd := New(cfg, store, fc, nil, &bytes.Buffer{})
			wd.standby = &standbyRuntime{
				Account:      &config.AccountProfile{Name: config.DefaultAccountName},
				ColabSession: "rot-cancel-next-standby",
				State:        standbyStateCuttingOver,
				Prepped:      true,
			}
			st := &config.SessionState{
				Session:      "rot-cancel-next",
				ColabSession: "rot-cancel-next",
				RunID:        cfg.RunID,
				Status:       "rotating",
				VMState:      "rotating",
				CurrentJob:   &config.JobRecord{ID: "job-001", Seq: 1, RunID: cfg.RunID, Cmd: cfg.Cmd, Status: "running"},
				PendingTransition: &config.PendingTransition{
					Action:            config.ActionRotate,
					CommandID:         "cmd-cancel-next",
					OpID:              "op-cn",
					Phase:             "syncing",
					StopStarted:       true,
					CancelAfterRotate: true,
					AdvanceNext:       true,
				},
			}
			fails := 0
			lastRC := 0
			if exitNow, _, err := wd.stepPendingTransition(context.Background(), st, &fails, &lastRC); exitNow || err != nil {
				t.Fatalf("unexpected exitNow=%v err=%v", exitNow, err)
			}
			if !fc.liveSessions["default:rot-cancel-next"] || fc.liveSessions["default:rot-cancel-next-standby"] {
				t.Fatalf("expected primary preserved and standby released")
			}
			if wd.Cfg.Cmd != "python3 job2.py" || st.VMState != "running" {
				t.Fatalf("expected queued job2 launched on preserved primary, got cmd=%q vmState=%q", wd.Cfg.Cmd, st.VMState)
			}
			ack, ok, _ := store.ReadAck("cmd-cancel-next")
			if !ok || !ack.OK || ack.JobID == "" {
				t.Fatalf("expected OK ack with JobID for cancel --next, got ok=%v ack=%+v", ok, ack)
			}
		})

		// Subcase B: AdvanceNext == false pauses queue and persists default IdleTimeoutSec via SaveConfig.
		t.Run("NoAdvanceNextPausesQueueAndPersistsIdleTimeout", func(t *testing.T) {
			tmp := t.TempDir()
			store, _ := config.NewSessionStore("rot-cancel-pause", tmp)
			confPath := writeFakeDriveConf(t, tmp)
			cfg := &config.RunConfig{
				Session:            "rot-cancel-pause",
				Cmd:                "python3 job1.py",
				GPU:                "G4",
				RcloneConfig:       confPath,
				IdleTimeoutSec:     0,
				PreAcquireAfterSec: 600,
			}
			cfg.Normalize()
			_ = store.SaveConfig(cfg)
			_, _ = store.EnqueueJob(config.JobSpec{ID: "j-wait", Name: "stage2", Cmd: "python3 job2.py"})

			fc := &failStopOpSyncClient{standbyFakeClient: newStandbyFakeClient()}
			fc.liveSessions["default:rot-cancel-pause"] = true
			fc.liveSessions["default:rot-cancel-pause-standby"] = true
			fc.jobAlive["default:rot-cancel-pause"] = true

			wd := New(cfg, store, fc, nil, &bytes.Buffer{})
			wd.standby = &standbyRuntime{
				Account:      &config.AccountProfile{Name: config.DefaultAccountName},
				ColabSession: "rot-cancel-pause-standby",
				State:        standbyStateCuttingOver,
				Prepped:      true,
			}
			st := &config.SessionState{
				Session:      "rot-cancel-pause",
				ColabSession: "rot-cancel-pause",
				RunID:        cfg.RunID,
				Status:       "rotating",
				VMState:      "rotating",
				CurrentJob:   &config.JobRecord{ID: "job-001", Seq: 1, RunID: cfg.RunID, Cmd: cfg.Cmd, Status: "running"},
				PendingTransition: &config.PendingTransition{
					Action:            config.ActionRotate,
					CommandID:         "cmd-cancel-pause",
					OpID:              "op-cp",
					Phase:             "syncing",
					StopStarted:       true,
					CancelAfterRotate: true,
					AdvanceNext:       false,
				},
			}
			fails := 0
			lastRC := 0
			if exitNow, _, err := wd.stepPendingTransition(context.Background(), st, &fails, &lastRC); exitNow || err != nil {
				t.Fatalf("unexpected exitNow=%v err=%v", exitNow, err)
			}
			if st.VMState != "idle" {
				t.Fatalf("expected idle VMState after cancel without --next, got %q", st.VMState)
			}
			q, _ := store.LoadQueue()
			if !q.Paused {
				t.Fatalf("expected remaining queue paused after manual cancel during aborted rotation")
			}
			persistedCfg, err := store.LoadConfig()
			if err != nil {
				t.Fatalf("LoadConfig: %v", err)
			}
			if persistedCfg.IdleTimeoutSec != config.DefaultCancelIdleSec {
				t.Fatalf("expected IdleTimeoutSec=%d persisted to config.json, got %d", config.DefaultCancelIdleSec, persistedCfg.IdleTimeoutSec)
			}
		})
	})
}
