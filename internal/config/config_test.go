package config

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestRunConfigNormalizeDefaults(t *testing.T) {
	t.Setenv("COLAB_SLACK_WEBHOOK_URL", "https://hooks.slack.com/services/T/B/X")
	t.Setenv("COLAB_WEBHOOK_URL", "")

	cfg := &RunConfig{
		Session: "train1",
		Cmd:     "python train.py",
	}
	cfg.Normalize()

	if cfg.Workdir != DefaultWorkdir {
		t.Fatalf("workdir=%q, want %q", cfg.Workdir, DefaultWorkdir)
	}
	if cfg.Remote != "gdrive:colab-work/train1" {
		t.Fatalf("remote=%q, want gdrive:colab-work/train1", cfg.Remote)
	}
	if cfg.HeartbeatInterval != 300 || cfg.SyncInterval != 300 || cfg.PollInterval != 30 {
		t.Fatalf("unexpected intervals: hb=%d sync=%d poll=%d", cfg.HeartbeatInterval, cfg.SyncInterval, cfg.PollInterval)
	}
	if cfg.SlackWebhook != "https://hooks.slack.com/services/T/B/X" {
		t.Fatalf("slack webhook env fallback failed: %q", cfg.SlackWebhook)
	}
	if !strings.HasSuffix(cfg.SSHKey, filepath.Join(".ssh", "colab_ed25519")) {
		t.Fatalf("unexpected default SSH key: %q", cfg.SSHKey)
	}
	if len(cfg.RunID) != 12 {
		t.Fatalf("run_id=%q len=%d, want 12", cfg.RunID, len(cfg.RunID))
	}
}

func TestSessionStoreRoundTripAndPID(t *testing.T) {
	tmp := t.TempDir()
	store, err := NewSessionStore("demo", tmp)
	if err != nil {
		t.Fatalf("NewSessionStore: %v", err)
	}

	cfg := &RunConfig{Session: "demo", Cmd: "echo hi"}
	cfg.Normalize()
	if err := store.SaveConfig(cfg); err != nil {
		t.Fatalf("SaveConfig: %v", err)
	}
	loaded, err := store.LoadConfig()
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if loaded.Session != "demo" || loaded.Cmd != "echo hi" || loaded.RunID != cfg.RunID {
		t.Fatalf("config mismatch: %+v", loaded)
	}

	if err := store.WritePID(os.Getpid()); err != nil {
		t.Fatalf("WritePID: %v", err)
	}
	pid, alive := store.IsWatchdogAlive()
	if !alive || pid != os.Getpid() {
		t.Fatalf("expected current pid alive, got pid=%d alive=%v", pid, alive)
	}
	store.ClearPID()
	if _, alive := store.IsWatchdogAlive(); alive {
		t.Fatalf("expected not alive after ClearPID")
	}
}

func TestEnsureDedicatedSSHKeyCreatesIsolatedKey(t *testing.T) {
	tmp := t.TempDir()
	keyPath := filepath.Join(tmp, "colab_ed25519")
	got, err := EnsureDedicatedSSHKey(keyPath)
	if err != nil {
		t.Fatalf("EnsureDedicatedSSHKey: %v", err)
	}
	if got != keyPath {
		t.Fatalf("got %q, want %q", got, keyPath)
	}
	pubBytes, err := os.ReadFile(keyPath + ".pub")
	if err != nil {
		t.Fatalf("read pub: %v", err)
	}
	if !strings.HasPrefix(string(pubBytes), "ssh-ed25519 ") {
		t.Fatalf("expected ed25519 key, got: %q", string(pubBytes))
	}
}

func TestParseIdleTimeoutAndGuardrail(t *testing.T) {
	if sec, err := ParseIdleTimeout("", false); err != nil || sec != 0 {
		t.Fatalf("empty -> (%d, %v), want (0, nil)", sec, err)
	}
	if sec, err := ParseIdleTimeout("0", false); err != nil || sec != 0 {
		t.Fatalf("0 -> (%d, %v), want (0, nil)", sec, err)
	}
	if sec, err := ParseIdleTimeout("30m", false); err != nil || sec != 1800 {
		t.Fatalf("30m -> (%d, %v), want (1800, nil)", sec, err)
	}
	if sec, err := ParseIdleTimeout("1h", false); err != nil || sec != 3600 {
		t.Fatalf("1h -> (%d, %v), want (3600, nil)", sec, err)
	}
	if sec, err := ParseIdleTimeout("900", false); err != nil || sec != 900 {
		t.Fatalf("900 -> (%d, %v), want (900, nil)", sec, err)
	}
	if _, err := ParseIdleTimeout("90m", false); err == nil || !strings.Contains(err.Error(), "--allow-long-idle") {
		t.Fatalf("expected 60m guardrail error, got: %v", err)
	}
	if sec, err := ParseIdleTimeout("90m", true); err != nil || sec != 5400 {
		t.Fatalf("90m with allowLong -> (%d, %v), want (5400, nil)", sec, err)
	}
}

func TestQueueAndControlRoundTrip(t *testing.T) {
	tmp := t.TempDir()
	store, err := NewSessionStore("reuse", tmp)
	if err != nil {
		t.Fatalf("NewSessionStore: %v", err)
	}

	// Non-mutating reads on empty store.
	q, err := store.LoadQueue()
	if err != nil || len(q.Jobs) != 0 {
		t.Fatalf("empty LoadQueue: %+v, %v", q, err)
	}
	if cmds, err := store.ListCommands(); err != nil || len(cmds) != 0 {
		t.Fatalf("empty ListCommands: %+v, %v", cmds, err)
	}

	// Stage archive + enqueue two jobs.
	archPath, err := store.StageJobArchivePath("q-1")
	if err != nil {
		t.Fatalf("StageJobArchivePath: %v", err)
	}
	if err := os.WriteFile(archPath, []byte("tarball"), 0o644); err != nil {
		t.Fatalf("write staged archive: %v", err)
	}
	if _, err := store.EnqueueJob(JobSpec{ID: "q-1", Cmd: "echo 1", ArchivePath: archPath}); err != nil {
		t.Fatalf("EnqueueJob 1: %v", err)
	}
	if _, err := store.EnqueueJob(JobSpec{ID: "q-2", Cmd: "echo 2"}); err != nil {
		t.Fatalf("EnqueueJob 2: %v", err)
	}

	// Pause blocks PopNextJob.
	if _, err := store.SetQueuePaused(true, "job failed"); err != nil {
		t.Fatalf("SetQueuePaused: %v", err)
	}
	if popped, qState, err := store.PopNextJob(); err != nil || popped != nil || !qState.Paused {
		t.Fatalf("expected nil pop while paused, got popped=%v state=%+v err=%v", popped, qState, err)
	}

	// Unpause and pop FIFO.
	if _, err := store.SetQueuePaused(false, ""); err != nil {
		t.Fatalf("unpause: %v", err)
	}
	popped, qState, err := store.PopNextJob()
	if err != nil || popped == nil || popped.ID != "q-1" || len(qState.Jobs) != 1 {
		t.Fatalf("unexpected pop: popped=%+v state=%+v err=%v", popped, qState, err)
	}

	// Remove remaining job.
	removed, qState, err := store.RemoveQueuedJob("q-2")
	if err != nil || removed.ID != "q-2" || len(qState.Jobs) != 0 {
		t.Fatalf("RemoveQueuedJob: removed=%+v state=%+v err=%v", removed, qState, err)
	}

	// Clear cleans up staged archives.
	arch2, _ := store.StageJobArchivePath("q-3")
	_ = os.WriteFile(arch2, []byte("tarball2"), 0o644)
	_, _ = store.EnqueueJob(JobSpec{ID: "q-3", Cmd: "echo 3", ArchivePath: arch2})
	cleared, err := store.ClearQueue()
	if err != nil || cleared != 1 {
		t.Fatalf("ClearQueue: cleared=%d err=%v", cleared, err)
	}
	if _, err := os.Stat(arch2); !os.IsNotExist(err) {
		t.Fatalf("expected staged archive %s removed on ClearQueue", arch2)
	}

	// Control commands & acks roundtrip in FIFO order.
	c1 := &ControlCommand{ID: "c1", Action: ActionHold}
	c2 := &ControlCommand{ID: "c2", Action: ActionCancel}
	if err := store.WriteCommand(c1); err != nil {
		t.Fatalf("WriteCommand c1: %v", err)
	}
	if err := store.WriteCommand(c2); err != nil {
		t.Fatalf("WriteCommand c2: %v", err)
	}
	cmds, err := store.ListCommands()
	if err != nil || len(cmds) != 2 || cmds[0].ID != "c1" || cmds[1].ID != "c2" {
		t.Fatalf("unexpected commands order: %+v err=%v", cmds, err)
	}
	store.DeleteCommand(cmds[0].FileName)
	if err := store.WriteAck(&ControlAck{ID: "c1", OK: true, Message: "ok"}); err != nil {
		t.Fatalf("WriteAck: %v", err)
	}
	ack, ok, err := store.ReadAck("c1")
	if err != nil || !ok || !ack.OK || ack.Message != "ok" {
		t.Fatalf("ReadAck: ack=%+v ok=%v err=%v", ack, ok, err)
	}
	store.DeleteAck("c1")
}

func TestLegacyStateJSONBackwardCompatibility(t *testing.T) {
	tmp := t.TempDir()
	store, err := NewSessionStore("legacy", tmp)
	if err != nil {
		t.Fatalf("NewSessionStore: %v", err)
	}
	// Exact shape of a pre-reuse v0.1.0 state.json (like vector-draw-v2).
	legacyJSON := `{
  "session": "legacy",
  "run_id": "90ffe79a70c8",
  "status": "running",
  "restarts": 0,
  "last_heartbeat_at": "2026-11-30T16:02:08-07:00",
  "last_sync_at": "2026-11-30T23:01:50Z",
  "updated_at": "2026-11-30T16:02:08-07:00"
}`
	if err := os.WriteFile(store.StatePath, []byte(legacyJSON), 0o600); err != nil {
		t.Fatalf("write legacy state: %v", err)
	}
	st, err := store.LoadState()
	if err != nil {
		t.Fatalf("LoadState legacy: %v", err)
	}
	if st.RunID != "90ffe79a70c8" || st.Status != "running" || st.ControlVersion != 0 || st.VMState != "" {
		t.Fatalf("unexpected legacy load: %+v", st)
	}
}

func TestMergeUniqueExcludesAndParseDurationFlag(t *testing.T) {
	merged := MergeUniqueExcludes([]string{"*.pyc", ".venv/**"}, []string{"**/optimizer.pt", "*.pyc", "  ", "**/scheduler.pt"})
	want := []string{"*.pyc", ".venv/**", "**/optimizer.pt", "**/scheduler.pt"}
	if strings.Join(merged, ",") != strings.Join(want, ",") {
		t.Fatalf("MergeUniqueExcludes = %v, want %v", merged, want)
	}

	if d, err := ParseDurationFlag("15m"); err != nil || d.Seconds() != 900 {
		t.Fatalf("15m -> (%v, %v)", d, err)
	}
	if d, err := ParseDurationFlag("120"); err != nil || d.Seconds() != 120 {
		t.Fatalf("120 -> (%v, %v)", d, err)
	}
	if d, err := ParseDurationFlag("0"); err != nil || d != 0 {
		t.Fatalf("0 -> (%v, %v)", d, err)
	}
	if _, err := ParseDurationFlag("-5s"); err == nil {
		t.Fatalf("expected error on negative duration")
	}
}

func TestCachedProbeAndPendingTransitionRoundTrip(t *testing.T) {
	tmp := t.TempDir()
	store, err := NewSessionStore("cachetest", tmp)
	if err != nil {
		t.Fatalf("NewSessionStore: %v", err)
	}

	wantProbe := &CachedProbe{
		CapturedAt:  "2026-12-01T16:00:00Z",
		JobAlive:    true,
		SyncAlive:   true,
		Restored:    true,
		LastSync:    "2026-12-01T15:59:00Z",
		LogFile:     "job-017.log",
		DiskTotalGB: 235.7,
		DiskUsedGB:  142.3,
		DiskFreeGB:  93.4,
	}
	if err := store.SaveCachedProbe(wantProbe, "line 1\nline 2\n"); err != nil {
		t.Fatalf("SaveCachedProbe: %v", err)
	}
	gotProbe, gotTail, err := store.LoadCachedProbe()
	if err != nil {
		t.Fatalf("LoadCachedProbe: %v", err)
	}
	if gotProbe.LogFile != "job-017.log" || gotProbe.DiskFreeGB != 93.4 || gotTail != "line 1\nline 2\n" {
		t.Fatalf("cached probe mismatch: probe=%+v tail=%q", gotProbe, gotTail)
	}

	st := &SessionState{
		Session:     "cachetest",
		Status:      "replacing",
		VMState:     "replacing",
		DiskTotalGB: 235.7,
		DiskFreeGB:  93.4,
		PendingTransition: &PendingTransition{
			Action:        ActionReplace,
			CommandID:     "cmd-1",
			OpID:          "op-1",
			Phase:         "syncing",
			PreviousRunID: "old-run",
			TargetJob:     &JobSpec{ID: "j-new", Cmd: "python v2.py", Excludes: []string{"**/optimizer.pt"}},
			NoSync:        false,
			Force:         true,
			StartedAt:     "2026-12-01T16:05:00Z",
		},
	}
	if err := store.SaveState(st); err != nil {
		t.Fatalf("SaveState: %v", err)
	}
	loaded, err := store.LoadState()
	if err != nil {
		t.Fatalf("LoadState: %v", err)
	}
	if loaded.PendingTransition == nil || loaded.PendingTransition.OpID != "op-1" || !loaded.PendingTransition.Force || loaded.DiskFreeGB != 93.4 {
		t.Fatalf("unexpected state round-trip: %+v", loaded)
	}
}

func TestSaveLastErrorLogRoundTrip(t *testing.T) {
	tmp := t.TempDir()
	store, err := NewSessionStore("errtest", tmp)
	if err != nil {
		t.Fatalf("NewSessionStore: %v", err)
	}

	rawErr := "╭─── Traceback (most recent call last) ───╮\n│ /usr/lib/python/foo.py:42 │\n╰─────────────────────────────────────────╯\nColabAPIError: HTTP 503 Service Unavailable"
	if err := store.SaveLastErrorLog(`colab new (gpu="g4")`, 1, "[colab] Creating session 'errtest'...", rawErr, errors.New("exit status 1")); err != nil {
		t.Fatalf("SaveLastErrorLog: %v", err)
	}

	data, err := os.ReadFile(store.LastErrorLogPath)
	if err != nil {
		t.Fatalf("read last_error.log: %v", err)
	}
	got := string(data)
	for _, want := range []string{
		`operation: colab new (gpu="g4")`,
		"exit_code: 1",
		"error: exit status 1",
		"--- stdout ---",
		"[colab] Creating session 'errtest'...",
		"--- stderr ---",
		"╭─── Traceback (most recent call last) ───╮",
		"ColabAPIError: HTTP 503 Service Unavailable",
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("last_error.log missing %q:\n%s", want, got)
		}
	}

	// Overwrite cleanly with a second failure and verify no leftover .tmp file remains.
	if err := store.SaveLastErrorLog("bootstrap", -1, "", "", errors.New("command timed out after 2m0s")); err != nil {
		t.Fatalf("SaveLastErrorLog overwrite: %v", err)
	}
	data2, err := os.ReadFile(store.LastErrorLogPath)
	if err != nil {
		t.Fatalf("read overwritten last_error.log: %v", err)
	}
	if !strings.Contains(string(data2), "operation: bootstrap") || strings.Contains(string(data2), "HTTP 503") {
		t.Fatalf("expected overwritten last_error.log, got:\n%s", string(data2))
	}
	if _, err := os.Stat(store.LastErrorLogPath + ".tmp"); !os.IsNotExist(err) {
		t.Fatalf("expected atomic rename without leftover .tmp file")
	}
}

func TestAccountStoreRoundTripCapsAndResolve(t *testing.T) {
	tmp := t.TempDir()
	store, err := NewAccountStore(tmp)
	if err != nil {
		t.Fatalf("NewAccountStore: %v", err)
	}

	// Implicit "default" account always exists with default caps G4=2, H100=1.
	list, err := store.List()
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	if len(list) != 1 || list[0].Name != DefaultAccountName {
		t.Fatalf("expected implicit default account, got %+v", list)
	}
	if capVal, src := list[0].EffectiveCap("g4"); capVal != 2 || src != "default" {
		t.Fatalf("expected default G4 cap=2(default), got %d(%s)", capVal, src)
	}
	if capVal, src := list[0].EffectiveCap("H100"); capVal != 1 || src != "default" {
		t.Fatalf("expected default H100 cap=1(default), got %d(%s)", capVal, src)
	}
	if capVal, src := list[0].EffectiveCap("A100"); capVal != 0 || src != "" {
		t.Fatalf("expected uncapped A100 by default, got %d(%s)", capVal, src)
	}

	// Add second ADC account with credentials file on disk.
	creds2 := store.DefaultCredentialsPath("acct2")
	if err := os.MkdirAll(filepath.Dir(creds2), 0o700); err != nil {
		t.Fatalf("mkdir acct2: %v", err)
	}
	if err := os.WriteFile(creds2, []byte(`{"type":"authorized_user"}`), 0o600); err != nil {
		t.Fatalf("write creds2: %v", err)
	}
	if err := store.Upsert(AccountProfile{
		Name:            "acct2",
		Email:           "second@example.com",
		AuthProvider:    AuthProviderADC,
		CredentialsFile: creds2,
		SessionsFile:    store.DefaultSessionsPath("acct2"),
		RemotePrefix:    "gdrive2:colab-work",
		MinBalanceCU:    150,
		Priority:        1,
		GPUCaps:         map[string]int{"G4": 3, "H100": 0}, // override G4=3, disable default H100 cap
	}); err != nil {
		t.Fatalf("Upsert acct2: %v", err)
	}

	// Add third ADC account WITHOUT credentials file -> skipped by auto, errors on explicit.
	if err := store.Upsert(AccountProfile{
		Name:            "acct3",
		AuthProvider:    AuthProviderADC,
		CredentialsFile: store.DefaultCredentialsPath("acct3"),
	}); err != nil {
		t.Fatalf("Upsert acct3: %v", err)
	}

	got2, err := store.Get("acct2")
	if err != nil {
		t.Fatalf("Get acct2: %v", err)
	}
	if capVal, src := got2.EffectiveCap("G4"); capVal != 3 || src != "override" {
		t.Fatalf("expected acct2 G4 override=3, got %d(%s)", capVal, src)
	}
	if capVal, src := got2.EffectiveCap("H100"); capVal != 0 || src != "override" {
		t.Fatalf("expected acct2 H100 override=0 (uncapped), got %d(%s)", capVal, src)
	}

	// Dynamic HTTP 412 cap learning persists cleanly and does not overwrite explicit override.
	changed, err := store.RecordLearnedCap("default", "A100", 1)
	if err != nil || !changed {
		t.Fatalf("RecordLearnedCap default A100=1: changed=%v err=%v", changed, err)
	}
	def, err := store.Get("default")
	if err != nil {
		t.Fatalf("Get default: %v", err)
	}
	if capVal, src := def.EffectiveCap("A100"); capVal != 1 || src != "learned" {
		t.Fatalf("expected learned A100=1(learned), got %d(%s)", capVal, src)
	}
	if err := store.ClearLearnedCaps("default"); err != nil {
		t.Fatalf("ClearLearnedCaps: %v", err)
	}
	def2, _ := store.Get("default")
	if capVal, _ := def2.EffectiveCap("A100"); capVal != 0 {
		t.Fatalf("expected cleared learned cap, got %d", capVal)
	}

	// ResolveCandidates: auto includes default + acct2 (ready), skips acct3 (missing creds).
	autoList, err := store.ResolveCandidates("", "auto")
	if err != nil {
		t.Fatalf("ResolveCandidates auto: %v", err)
	}
	if len(autoList) != 2 || autoList[0].Name != "default" || autoList[1].Name != "acct2" {
		t.Fatalf("expected [default, acct2] for auto, got %+v", autoList)
	}

	// Explicit acct3 without credentials must fail cleanly.
	if _, err := store.ResolveCandidates("acct3", ""); err == nil {
		t.Fatalf("expected error resolving acct3 without credentials")
	}

	// Cannot remove default; removing acct3 succeeds.
	if err := store.Remove("default"); err == nil {
		t.Fatalf("expected error removing default account")
	}
	if err := store.Remove("acct3"); err != nil {
		t.Fatalf("Remove acct3: %v", err)
	}
}

func TestLearnedCapTTLExpiry(t *testing.T) {
	base := time.Date(2026, 12, 12, 6, 0, 0, 0, time.UTC)
	prof := AccountProfile{
		Name:         "default",
		AuthProvider: AuthProviderOAuth2,
		LearnedCaps:  map[string]int{"G4": 1, "A100": 1},
		LearnedAt:    map[string]string{"G4": base.Format(time.RFC3339), "A100": base.Format(time.RFC3339)},
	}

	// Within TTL (30m later): learned caps apply.
	if capVal, src := prof.EffectiveCapAt("G4", base.Add(30*time.Minute)); capVal != 1 || src != "learned" {
		t.Fatalf("within TTL G4 = %d(%s), want 1(learned)", capVal, src)
	}
	if capVal, src := prof.EffectiveCapAt("A100", base.Add(30*time.Minute)); capVal != 1 || src != "learned" {
		t.Fatalf("within TTL A100 = %d(%s), want 1(learned)", capVal, src)
	}

	// Past TTL (2h01m later): learned caps expire back to defaults (G4=2 default, A100=0 uncapped).
	expired := base.Add(DefaultLearnedCapTTL + time.Minute)
	if capVal, src := prof.EffectiveCapAt("G4", expired); capVal != 2 || src != "default" {
		t.Fatalf("past TTL G4 = %d(%s), want 2(default)", capVal, src)
	}
	if capVal, src := prof.EffectiveCapAt("A100", expired); capVal != 0 || src != "" {
		t.Fatalf("past TTL A100 = %d(%s), want 0('')", capVal, src)
	}

	// Explicit override never expires.
	prof.GPUCaps = map[string]int{"G4": 3}
	if capVal, src := prof.EffectiveCapAt("G4", expired); capVal != 3 || src != "override" {
		t.Fatalf("explicit override G4 = %d(%s), want 3(override)", capVal, src)
	}
}

func TestValidateSessionNameAndWatchdogFlockLiveness(t *testing.T) {
	for _, bad := range []string{"", "..", "a/b", `a\b`, "_supervisor", "_account_locks"} {
		if err := ValidateSessionName(bad); err == nil {
			t.Fatalf("expected ValidateSessionName(%q) to fail", bad)
		}
	}
	if err := ValidateSessionName("vector-draw-v5-t2"); err != nil {
		t.Fatalf("expected valid session name, got: %v", err)
	}

	// Verify watchdog.lock flock liveness is immune to stale PID reuse after crash/reboot!
	tmp := t.TempDir()
	store, err := NewSessionStore("flock-live", tmp)
	if err != nil {
		t.Fatalf("NewSessionStore: %v", err)
	}
	release, err := store.AcquireWatchdogLock(os.Getpid())
	if err != nil {
		t.Fatalf("AcquireWatchdogLock: %v", err)
	}
	_ = store.WritePID(os.Getpid())
	if pid, alive := store.IsWatchdogAlive(); !alive || pid != os.Getpid() {
		t.Fatalf("expected alive while flock held, got pid=%d alive=%v", pid, alive)
	}
	// Second concurrent lock acquire must fail with ErrWatchdogAlreadyRunning!
	if _, err2 := store.AcquireWatchdogLock(os.Getpid()); !errors.Is(err2, ErrWatchdogAlreadyRunning) {
		t.Fatalf("expected ErrWatchdogAlreadyRunning while held, got: %v", err2)
	}
	// Release flock while LEAVING watchdog.pid containing a live PID (simulating PID reuse after reboot!).
	release()
	if pid, alive := store.IsWatchdogAlive(); alive {
		t.Fatalf("expected IsWatchdogAlive=false once watchdog.lock is released even if watchdog.pid matches a live PID; got pid=%d", pid)
	}
}

func TestBootstrapStallTimeoutNormalization(t *testing.T) {
	cfg := &RunConfig{Session: "s1", Cmd: "echo ok"}
	cfg.Normalize()
	if cfg.BootstrapStallTimeoutSec != DefaultBootstrapStallTimeout {
		t.Fatalf("default BootstrapStallTimeoutSec = %d, want %d", cfg.BootstrapStallTimeoutSec, DefaultBootstrapStallTimeout)
	}

	custom := &RunConfig{Session: "s2", Cmd: "echo ok", BootstrapStallTimeoutSec: 180}
	custom.Normalize()
	if custom.BootstrapStallTimeoutSec != 180 {
		t.Fatalf("custom BootstrapStallTimeoutSec = %d, want 180", custom.BootstrapStallTimeoutSec)
	}

	disabled := &RunConfig{Session: "s3", Cmd: "echo ok", BootstrapStallTimeoutDisabled: true}
	disabled.Normalize()
	if disabled.BootstrapStallTimeoutSec != 0 || !disabled.BootstrapStallTimeoutDisabled {
		t.Fatalf("disabled stall timeout = (%d, %v), want (0, true)", disabled.BootstrapStallTimeoutSec, disabled.BootstrapStallTimeoutDisabled)
	}
}

func TestPreAcquireParsersAndDefaults(t *testing.T) {
	// Zero hardcoded VM lifetime: disabled by default!
	cfg := &RunConfig{Session: "s-pre", Cmd: "echo ok"}
	cfg.Normalize()
	if cfg.PreAcquireAfterSec != 0 {
		t.Fatalf("default PreAcquireAfterSec = %d, want 0 (disabled by default)", cfg.PreAcquireAfterSec)
	}
	if cfg.EffectivePreAcquireCutover() != CutoverImmediate {
		t.Fatalf("default cutover = %q, want %q", cfg.EffectivePreAcquireCutover(), CutoverImmediate)
	}
	if cfg.EffectiveRotateGraceSec() != DefaultGraceTimeoutSec {
		t.Fatalf("default rotate grace = %d, want %d", cfg.EffectiveRotateGraceSec(), DefaultGraceTimeoutSec)
	}

	// ParsePreAcquireAfter valid inputs
	for _, tc := range []struct {
		in   string
		want int
	}{
		{"", 0},
		{"0", 0},
		{"0s", 0},
		{"0h", 0},
		{"22h", 22 * 3600},
		{"23h30m", 23*3600 + 30*60},
		{"90m", 5400},
		{"3600", 3600},
	} {
		got, err := ParsePreAcquireAfter(tc.in)
		if err != nil {
			t.Fatalf("ParsePreAcquireAfter(%q) unexpected error: %v", tc.in, err)
		}
		if got != tc.want {
			t.Fatalf("ParsePreAcquireAfter(%q) = %d, want %d", tc.in, got, tc.want)
		}
	}
	for _, bad := range []string{"-5m", "-1", "500ms", "bogus"} {
		if _, err := ParsePreAcquireAfter(bad); err == nil {
			t.Fatalf("ParsePreAcquireAfter(%q) expected error, got nil", bad)
		}
	}

	// ParsePreAcquireCutover
	for _, tc := range []struct {
		in   string
		want string
	}{
		{"", CutoverImmediate},
		{"immediate", CutoverImmediate},
		{"IMMEDIATE", CutoverImmediate},
		{"on-job-end", CutoverOnJobEnd},
		{"ON-JOB-END", CutoverOnJobEnd},
	} {
		got, err := ParsePreAcquireCutover(tc.in)
		if err != nil {
			t.Fatalf("ParsePreAcquireCutover(%q) unexpected error: %v", tc.in, err)
		}
		if got != tc.want {
			t.Fatalf("ParsePreAcquireCutover(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
	if _, err := ParsePreAcquireCutover("never"); err == nil {
		t.Fatalf("ParsePreAcquireCutover(never) expected error")
	}

	// ParseRotateGrace
	if got, err := ParseRotateGrace(""); err != nil || got != DefaultGraceTimeoutSec {
		t.Fatalf("ParseRotateGrace('') = (%d, %v), want (%d, nil)", got, err, DefaultGraceTimeoutSec)
	}
	if got, err := ParseRotateGrace("90s"); err != nil || got != 90 {
		t.Fatalf("ParseRotateGrace('90s') = (%d, %v), want (90, nil)", got, err)
	}
	if got, err := ParseRotateGrace("2m"); err != nil || got != 120 {
		t.Fatalf("ParseRotateGrace('2m') = (%d, %v), want (120, nil)", got, err)
	}
	for _, bad := range []string{"0", "0s", "-10s", "500ms", "abc"} {
		if _, err := ParseRotateGrace(bad); err == nil {
			t.Fatalf("ParseRotateGrace(%q) expected error, got nil", bad)
		}
	}
}
