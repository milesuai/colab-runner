package watchdog

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/milesuai/colab-runner/internal/archive"
	"github.com/milesuai/colab-runner/internal/colab"
	"github.com/milesuai/colab-runner/internal/config"
	"github.com/milesuai/colab-runner/internal/notify"
)

const (
	maxJobHistory        = 50
	unknownDriveConfHash = "unknown" // sentinel on attached/respawned VMs so first replace/retry always pushes fresh local credentials
)

// ErrLocalNetworkOffline indicates the local machine cannot reach the Colab API / DNS
// (e.g. Wi-Fi still reconnecting at macOS login/wake). Supervisors treat this as retryable.
var ErrLocalNetworkOffline = errors.New("local network or Colab API unreachable")

var errLocalNetworkOffline = ErrLocalNetworkOffline

// errVMVanished indicates a remote Colab VM session was explicitly confirmed gone via SessionExists.
var errVMVanished = errors.New("Colab VM session is no longer active")

// bootstrapFailedVMAliveError indicates that a live, GPU-verified Colab VM is still running,
// but remote bootstrap or deferred Drive seeding failed. When --idle-timeout > 0 or --keep
// is configured, Run() holds the VM warm with heartbeats instead of abandoning it.
type bootstrapFailedVMAliveError struct {
	err       error
	warmReuse bool
	needsSeed bool
}

func (e *bootstrapFailedVMAliveError) Error() string {
	if e == nil || e.err == nil {
		return "bootstrap failed on live VM"
	}
	return e.err.Error()
}

func (e *bootstrapFailedVMAliveError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.err
}

// Watchdog supervises a single Colab session: provisioning, Drive restore,
// kernel heartbeat keep-alive, crash recovery, warm-idle holding, sequential
// job queueing, mid-flight job replacement, and notifications.
type Watchdog struct {
	Cfg                     *config.RunConfig
	Store                   *config.SessionStore
	AccountStore            *config.AccountStore     // optional multi-account registry for quota learning & resolution
	CandidateAccounts       []*config.AccountProfile // optional candidate accounts (defaults to AccountStore / "default")
	Client                  colab.Client
	Notifier                *notify.Notifier
	Out                     io.Writer
	SleepFn                 func(context.Context, time.Duration) bool                    // overridable for fast unit tests
	NowFn                   func() time.Time                                             // overridable for deterministic idle TTL tests
	ReplaceExistingOnAttach bool                                                         // if attaching to an already-running VM without a watchdog, stop its tmux job first
	ReplaceNoSyncOnAttach   bool                                                         // skip Drive sync when stopping existing job on attach
	ReplaceForceOnAttach    bool                                                         // force-kill existing job on attach without waiting for SIGTERM
	AttachOnly              bool                                                         // attach to an already-running Colab VM without seeding, provisioning, or restarting tmux job
	AttachIfRunning         bool                                                         // if starting without a local watchdog while remote tmux job is already running, attach seamlessly
	StopPollInterval        time.Duration                                                // poll interval while a detached remote stop/sync op is running (default 3s)
	BootstrapPollInterval   time.Duration                                                // poll interval while a detached remote bootstrap op is running (default 10s)
	StandbyPollInterval     time.Duration                                                // optional override for standby acquire/bootstrap poll cadence in tests
	DriveAuthCheckInterval  time.Duration                                                // proactive Drive OAuth health check cadence during acquisition waits (default 30m)
	DriveConfPollInterval   time.Duration                                                // local rclone.conf watch cadence while holding a VM after a Drive auth bootstrap failure (default 30s)
	DriveAuthCheckFn        func(ctx context.Context, confPath, remoteSpec string) error // overridable for deterministic unit tests (defaults to colab.CheckDriveOAuthHealth)
	RaceStagger             time.Duration                                                // stagger delay between parallel GPU racers (default 2s; 0 when SleepFn is overridden)
	RaceDrainTimeout        time.Duration                                                // max time to let in-flight parallel racers finish after a winner is found (default 45s)
	AccountLockRoot         string                                                       // optional override for per-account assign lock dir (defaults to parent of Store.Dir)
	OnBeforeExit            func(rc int, err error)                                      // optional callback invoked BEFORE ClearPID & watchdog.lock release (eliminates exit-ordering races)

	logMu                      sync.Mutex
	activeAccount              *config.AccountProfile
	seededRemote               string // Drive remote path where code.tar.gz was last uploaded
	localArchivePath           string // cached local code.tar.gz path (for --no-drive-sync or cross-account remote switch)
	hasNewCode                 bool   // true when a fresh code archive was prepared for the current launch
	rcloneUploaded             bool   // true once rclone.conf has been uploaded to the current VM
	rcloneUploadedHash         string // SHA-256 hex of the local Drive config last uploaded to the current VM
	reattachedToRunningJob     bool   // true when ProvisionAndLaunch/acquireVM reattached to an already-running tmux job
	networkOffline             bool   // true while paused waiting for local DNS/network connectivity
	lastOfflineLog             time.Time
	vmAcquiredAt               time.Time         // timestamp when current VM was acquired (for VM age, rotation & early-preemption detection)
	vmAcquiredAtEstimated      bool              // true when attached to a legacy VM with no persisted vm_acquired_at
	earlyLossCount             int               // consecutive early (<5m) VM losses/preemptions
	earlyLossCleared           bool              // true once current VM passed >=5m healthy mark
	earlyPreemptSlept          map[string]string // account -> last CooldownUntil timestamp this watchdog already slept through
	lowDiskNotified            bool              // throttles low-disk warning to once per job
	gpuName                    string
	vramGB                     float64
	lastKnownRestored          *bool // latest observed remote .colab-runner/restored.ok state on current VM
	lastKnownSetupDone         *bool // latest observed remote /tmp/colab_runner_setup.sha256 state on current VM
	jobSeq                     int
	idleSince                  time.Time
	idleExpiresAt              time.Time
	bootstrapHold              bool      // true while holding a live GPU-verified VM warm after a bootstrap/seed error
	bootstrapHoldWarmReuse     bool      // warmReuse flag to pass when auto-retrying bootstrap
	bootstrapHoldNeedsSeed     bool      // true if deferred code seeding also needs to run before bootstrap retry
	bootstrapHoldAuthErr       bool      // true when bootstrap failed due to a Drive OAuth/credential error
	bootstrapHoldConfHash      string    // SHA-256 hex of local rclone.conf at failure / last failed check
	bootstrapHoldNextConfCheck time.Time // next time to stat/hash local rclone.conf during bootstrap hold
	bootstrapHoldErr           string    // last bootstrap failure error summary
	acquireDriveAuthLastCheck  time.Time
	acquireDriveAuthBroken     map[string]time.Time // confKey -> last notification timestamp
	acquireDriveAuthBrokenHash map[string]string    // confKey -> local rclone.conf SHA-256 when broken check ran
	lastTransitionLog          time.Time
	lastTransitionPhase        string
	pendingCutoverDeltaRestore bool // true after promoting a standby into idle so the first warm launch pulls Drive delta
	standby                    *standbyRuntime
	standbyNextRetryAt         time.Time
	standbyPermanentBlocked    bool
	standbyRotateSyncFails     int    // consecutive rotation aborts caused by primary Drive sync errors
	standbyRotateSyncFailAt    string // st.LastSyncAt observed when last sync-fail abort occurred
	standbyMu                  sync.Mutex
	standbyAcqCancel           context.CancelFunc
	standbyAcqDone             chan standbyAcquireResult
	standbyAcqWG               sync.WaitGroup
	standbyAcqAttempt          int
	standbyAcqLastErr          string
	standbyWakeCh              chan struct{}
}

// StopOptions configures remote job stop and Drive sync behavior for full VM shutdown (`stop`).
type StopOptions struct {
	DoSync       bool
	Force        bool
	GraceSec     int
	Timeout      time.Duration
	AccountStore *config.AccountStore // optional: allows stopping a standby VM residing on another Colab account
}

func New(cfg *config.RunConfig, store *config.SessionStore, client colab.Client, notifier *notify.Notifier, out io.Writer) *Watchdog {
	if out == nil {
		out = os.Stdout
	}
	return &Watchdog{
		Cfg:           cfg,
		Store:         store,
		Client:        client,
		Notifier:      notifier,
		Out:           out,
		standbyWakeCh: make(chan struct{}, 1),
	}
}

func (w *Watchdog) now() time.Time {
	if w.NowFn != nil {
		return w.NowFn()
	}
	return time.Now()
}

func (w *Watchdog) sleep(ctx context.Context, d time.Duration) bool {
	if w.SleepFn != nil {
		return w.SleepFn(ctx, d)
	}
	return sleepCtx(ctx, d)
}

func sleepCtx(ctx context.Context, d time.Duration) bool {
	if d <= 0 {
		select {
		case <-ctx.Done():
			return false
		default:
			return true
		}
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-t.C:
		return true
	}
}

// waitForTick waits up to d for the next heartbeat/poll tick, returning early if a
// SIGUSR1 wake signal arrives, a control command file is written, or (when idle)
// a runnable queued job appears.
func (w *Watchdog) waitForTick(ctx context.Context, d time.Duration, wakeCh <-chan os.Signal, isIdle bool) (woken bool, ok bool) {
	if w.SleepFn != nil {
		if !w.SleepFn(ctx, d) {
			return false, false
		}
		if w.hasPendingWork(isIdle) {
			return true, true
		}
		return false, true
	}

	deadline := time.NewTimer(d)
	defer deadline.Stop()

	checkInterval := time.Second
	if d < checkInterval && d > 0 {
		checkInterval = d
	}
	checkTicker := time.NewTicker(checkInterval)
	defer checkTicker.Stop()

	for {
		if w.hasPendingWork(isIdle) {
			return true, true
		}
		select {
		case <-ctx.Done():
			return false, false
		case <-wakeCh:
			return true, true
		case <-w.standbyWakeCh:
			return true, true
		case <-deadline.C:
			return false, true
		case <-checkTicker.C:
			if w.hasPendingWork(isIdle) {
				return true, true
			}
			if isIdle && !w.idleExpiresAt.IsZero() && !w.now().Before(w.idleExpiresAt) {
				return false, true
			}
		}
	}
}

func (w *Watchdog) hasPendingWork(isIdle bool) bool {
	if w.standbyAcqReady() {
		return true
	}
	if cmds, err := w.Store.ListCommands(); err == nil && len(cmds) > 0 {
		return true
	}
	if isIdle {
		if q, err := w.Store.LoadQueue(); err == nil && !q.Paused && len(q.Jobs) > 0 {
			return true
		}
	}
	return false
}

func (w *Watchdog) logf(format string, args ...any) {
	ts := w.now().Format("2006-01-02 15:04:05")
	w.logMu.Lock()
	defer w.logMu.Unlock()
	_, _ = fmt.Fprintf(w.Out, "[%s] [%s] "+format+"\n", append([]any{ts, w.Cfg.Session}, args...)...)
}

func (w *Watchdog) colabSession() string {
	return w.Cfg.EffectiveColabSession()
}

func (w *Watchdog) resolveCandidateAccounts() []*config.AccountProfile {
	if len(w.CandidateAccounts) > 0 {
		return w.CandidateAccounts
	}
	if w.AccountStore != nil {
		if strings.TrimSpace(w.Cfg.Account) != "" && len(w.Cfg.Accounts) == 0 {
			if p, err := w.AccountStore.Get(w.Cfg.Account); err == nil && p != nil {
				return []*config.AccountProfile{p}
			}
		}
		if len(w.Cfg.Accounts) > 0 {
			if list, err := w.AccountStore.ResolveCandidates("", strings.Join(w.Cfg.Accounts, ",")); err == nil && len(list) > 0 {
				return list
			}
		}
		if p, err := w.AccountStore.Get(w.Cfg.Account); err == nil && p != nil {
			return []*config.AccountProfile{p}
		}
	}
	name := w.Cfg.EffectiveAccount()
	return []*config.AccountProfile{{Name: name, AuthProvider: config.AuthProviderOAuth2}}
}

func (w *Watchdog) clientForAccount(prof *config.AccountProfile) colab.Client {
	return clientForProfile(w.Client, prof)
}

func (w *Watchdog) activeClient() colab.Client {
	if w.activeAccount != nil {
		return w.clientForAccount(w.activeAccount)
	}
	if strings.TrimSpace(w.Cfg.Account) != "" {
		for _, p := range w.resolveCandidateAccounts() {
			if p.Name == w.Cfg.Account {
				return w.clientForAccount(p)
			}
		}
		if w.AccountStore != nil {
			if p, err := w.AccountStore.Get(w.Cfg.Account); err == nil && p != nil {
				return w.clientForAccount(p)
			}
		}
	}
	return w.Client
}

func (w *Watchdog) setActiveAccount(prof *config.AccountProfile) {
	w.activeAccount = prof
	if prof == nil {
		return
	}
	// Preserve empty Account on single-account default runs for 100% backward compatibility.
	if !prof.IsDefault() || len(w.resolveCandidateAccounts()) > 1 || w.Cfg.Account != "" {
		w.Cfg.Account = prof.Name
	}
	if !w.Cfg.RcloneConfigExplicit && strings.TrimSpace(prof.RcloneConfig) != "" {
		w.Cfg.RcloneConfig = config.ExpandPath(prof.RcloneConfig)
	}
	if !w.Cfg.RemoteExplicit && strings.TrimSpace(prof.RemotePrefix) != "" {
		w.Cfg.Remote = strings.TrimRight(strings.TrimSpace(prof.RemotePrefix), "/") + "/" + w.Cfg.Session
	}
	if w.Store != nil {
		_ = w.Store.SaveConfig(w.Cfg)
	}
}

func (w *Watchdog) setColabSession(sess string) {
	sess = strings.TrimSpace(sess)
	if sess == "" || sess == w.Cfg.Session {
		w.Cfg.ColabSession = ""
	} else {
		w.Cfg.ColabSession = sess
	}
	if w.Store != nil {
		_ = w.Store.SaveConfig(w.Cfg)
	}
}

func (w *Watchdog) ensureCodeSeededForActiveRemote(ctx context.Context) error {
	if w.Cfg.NoDriveSync || !w.hasNewCode || w.localArchivePath == "" {
		return nil
	}
	if w.Cfg.Remote == w.seededRemote {
		return nil
	}
	if err := w.uploadArchiveToDrive(ctx, w.localArchivePath); err != nil {
		return err
	}
	w.seededRemote = w.Cfg.Remote
	return nil
}

func (w *Watchdog) accountLockRoot() string {
	if w.Cfg != nil && w.Cfg.NoAccountLock {
		return ""
	}
	if strings.TrimSpace(w.AccountLockRoot) != "" {
		return w.AccountLockRoot
	}
	if w.Store != nil && strings.TrimSpace(w.Store.Dir) != "" {
		return filepath.Dir(w.Store.Dir)
	}
	return ""
}

// discoveryAccounts returns accounts to scan when adopting an existing/orphaned Colab VM:
// configured/active account first, then candidate accounts, then any remaining enabled accounts in AccountStore.
func (w *Watchdog) discoveryAccounts() []*config.AccountProfile {
	seen := make(map[string]bool)
	var out []*config.AccountProfile
	add := func(p *config.AccountProfile) {
		if p == nil || p.Disabled || !p.HasCredentials() || seen[p.Name] {
			return
		}
		seen[p.Name] = true
		out = append(out, p)
	}
	add(w.activeAccount)
	if w.AccountStore != nil && strings.TrimSpace(w.Cfg.Account) != "" {
		if p, err := w.AccountStore.Get(w.Cfg.Account); err == nil {
			add(p)
		}
	}
	for _, p := range w.resolveCandidateAccounts() {
		add(p)
	}
	if w.AccountStore != nil {
		if all, err := w.AccountStore.ResolveCandidates("", "auto"); err == nil {
			for _, p := range all {
				add(p)
			}
		}
	}
	if len(out) == 0 {
		return w.resolveCandidateAccounts()
	}
	return out
}

// findActiveColabSessionExact checks the active/candidate accounts for exact matches on
// the configured colabSession or primary session name via SessionExists (without running
// a full multi-account `colab sessions` scan).
func (w *Watchdog) findActiveColabSessionExact(ctx context.Context) (exists bool, uncertain bool) {
	checkOn := func(c colab.Client) (bool, bool) {
		cur := w.colabSession()
		ex, unc := c.SessionExists(ctx, cur)
		if ex || unc || cur == w.Cfg.Session {
			return ex, unc
		}
		ex, unc = c.SessionExists(ctx, w.Cfg.Session)
		if ex {
			w.setColabSession(w.Cfg.Session)
		}
		return ex, unc
	}

	if w.activeAccount != nil || strings.TrimSpace(w.Cfg.Account) != "" {
		return checkOn(w.activeClient())
	}
	accts := w.resolveCandidateAccounts()
	if len(accts) <= 1 {
		return checkOn(w.activeClient())
	}
	allUncertain := true
	for _, a := range accts {
		ex, unc := checkOn(w.clientForAccount(a))
		if ex {
			w.setActiveAccount(a)
			return true, false
		}
		if !unc {
			allUncertain = false
		}
	}
	return false, allUncertain
}

// findActiveColabSession checks the active account's effective Colab session name (and
// fallback primary session name). If not found directly, it scans all enabled accounts
// for any live `<session>` or parallel-race `<session>-<gpu>` (e.g. `<session>-a100`)
// assignment so orphaned VMs are adopted seamlessly instead of allocating duplicates.
func (w *Watchdog) findActiveColabSession(ctx context.Context) (exists bool, uncertain bool) {
	if ex, unc := w.findActiveColabSessionExact(ctx); ex || unc {
		return ex, unc
	}

	// Fallback discovery across all enabled accounts for exact or race-suffixed VMs
	// (e.g. "<session>-a100", "<session>-g4") left behind after a killed parallel race.
	discAccts := w.discoveryAccounts()
	if foundAcct, foundSess, discUnc := DiscoverExistingColabSession(ctx, w.Client, discAccts, w.Cfg.Session, w.Cfg.ColabSession); foundSess != "" {
		if foundSess != w.colabSession() || (foundAcct != nil && foundAcct.Name != w.Cfg.EffectiveAccount()) {
			acctLabel := config.DefaultAccountName
			if foundAcct != nil {
				acctLabel = foundAcct.Name
			}
			w.logf("adopted existing live Colab VM %q on account %q (for session %q)", foundSess, acctLabel, w.Cfg.Session)
		}
		if foundAcct != nil {
			w.setActiveAccount(foundAcct)
		}
		w.setColabSession(foundSess)
		return true, false
	} else if discUnc {
		return false, true
	}
	return false, false
}

func (w *Watchdog) notify(title, msg string, level notify.Level) {
	if w.Notifier == nil {
		return
	}
	errs := w.Notifier.Send(title, msg, level)
	for _, err := range errs {
		w.logf("notify error: %v", err)
	}
}

// SeedCodeArchive packs either a git archive (--git-repo/--git-ref) or a local directory (--local-dir)
// into a single .tar.gz and uploads it once to <remote>/.colab-runner/code.tar.gz (or keeps it for direct VM upload if --no-drive-sync).
func (w *Watchdog) SeedCodeArchive(ctx context.Context) error {
	if w.Cfg.GitRepo == "" && w.Cfg.LocalDir == "" {
		w.hasNewCode = false
		return nil
	}
	archivePath := filepath.Join(w.Store.Dir, "code.tar.gz")

	if w.Cfg.GitRepo != "" {
		w.logf("exporting git archive from %s at ref %q...", w.Cfg.GitRepo, w.Cfg.GitRef)
		res, err := archive.CreateGitArchive(w.Cfg.GitRepo, w.Cfg.GitRef, archivePath)
		if err != nil {
			return err
		}
		w.Cfg.GitCommit = res.CommitSHA
		_ = w.Store.SaveConfig(w.Cfg)
		w.logf("git archive ready: commit=%s size=%.2f MiB", res.CommitSHA[:minInt(12, len(res.CommitSHA))], float64(res.SizeBytes)/(1024*1024))
	} else {
		w.logf("packing local dir %s into single tar.gz...", w.Cfg.LocalDir)
		count, size, err := archive.PackLocalDir(w.Cfg.LocalDir, archivePath, w.Cfg.Excludes)
		if err != nil {
			return err
		}
		w.logf("packed %d files into %.2f MiB archive", count, float64(size)/(1024*1024))
	}

	w.hasNewCode = true
	w.localArchivePath = archivePath
	if w.Cfg.NoDriveSync {
		return nil
	}
	// If multiple candidate accounts have distinct per-account Drive remotes/configs and
	// the user didn't pass an explicit --remote, defer Drive seeding until after acquireVM
	// picks the winning account (handled by ensureCodeSeededForActiveRemote).
	if w.activeAccount == nil && !w.Cfg.RemoteExplicit {
		if accts := w.resolveCandidateAccounts(); len(accts) > 1 {
			for _, a := range accts {
				if strings.TrimSpace(a.RemotePrefix) != "" || strings.TrimSpace(a.RcloneConfig) != "" {
					return nil
				}
			}
		}
	}

	return w.uploadArchiveToDrive(ctx, archivePath)
}

func (w *Watchdog) uploadArchiveToDrive(ctx context.Context, archivePath string) error {
	remoteCode := strings.TrimRight(w.Cfg.Remote, "/") + "/.colab-runner/code.tar.gz"
	w.logf("uploading code archive -> %s", remoteCode)
	up := w.activeClient().RcloneCopyFile(ctx, archivePath, remoteCode, w.Cfg.RcloneConfig)
	if !up.OK() {
		_ = w.Store.SaveLastErrorLog("rclone code archive upload", up.ExitCode, up.Stdout, up.Stderr, up.Err)
		return fmt.Errorf("rclone code archive upload failed (exit %d): %s", up.ExitCode, summarizeCmdError(up, nil, 500))
	}
	w.seededRemote = w.Cfg.Remote
	w.logf("code archive uploaded (1 file, bypasses Drive small-file QPS)")
	return nil
}

// parseGPUCandidates splits a comma-separated GPU preference list like "A100,L4,T4".
// Returns []string{""} when no GPU is requested (CPU/TPU mode).
type gpuCandidate struct {
	Name    string // Accelerator name passed to `colab new --gpu`, e.g. "G4", "H100", "A100", or ""
	HighMem bool   // Request --high-mem for this candidate (global --high-mem or per-candidate :high-mem / :hm)
	Raw     string // Human label (e.g. "A100:high-mem" or "G4")
	OrigIdx int    // Priority index in --gpu list (0 = highest priority)
}

func parseGPUCandidateSpecs(gpuFlag string, globalHighMem bool) []gpuCandidate {
	if strings.TrimSpace(gpuFlag) == "" {
		return []gpuCandidate{{Name: "", HighMem: globalHighMem, Raw: "", OrigIdx: 0}}
	}
	var out []gpuCandidate
	for _, part := range strings.Split(gpuFlag, ",") {
		p := strings.TrimSpace(part)
		if p == "" {
			continue
		}
		name := p
		hm := globalHighMem
		if idx := strings.IndexByte(p, ':'); idx >= 0 {
			base := strings.TrimSpace(p[:idx])
			mod := strings.ToLower(strings.TrimSpace(p[idx+1:]))
			if mod == "hm" || mod == "high-mem" || mod == "highmem" || mod == "high_mem" || mod == "high-ram" || mod == "highram" {
				name = base
				hm = true
			}
		}
		out = append(out, gpuCandidate{
			Name:    name,
			HighMem: hm,
			Raw:     p,
			OrigIdx: len(out),
		})
	}
	if len(out) == 0 {
		return []gpuCandidate{{Name: "", HighMem: globalHighMem, Raw: "", OrigIdx: 0}}
	}
	return out
}

func parseGPUCandidates(gpuFlag string) []string {
	specs := parseGPUCandidateSpecs(gpuFlag, false)
	out := make([]string, len(specs))
	for i, s := range specs {
		out[i] = s.Name
	}
	return out
}

func raceSessionName(baseSession string, cand gpuCandidate, used map[string]bool) string {
	// Primary preferred GPU (index 0) uses the exact session name so the common winner
	// needs no suffix and works directly with `colab ssh -s <session>` as well.
	if cand.OrigIdx == 0 && !used[baseSession] {
		used[baseSession] = true
		return baseSession
	}
	tag := strings.ToLower(strings.TrimSpace(cand.Name))
	var b strings.Builder
	for _, r := range tag {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') {
			b.WriteRune(r)
		}
	}
	cleanTag := b.String()
	if cleanTag == "" {
		cleanTag = fmt.Sprintf("r%d", cand.OrigIdx)
	}
	name := fmt.Sprintf("%s-%s", baseSession, cleanTag)
	if !used[name] {
		used[name] = true
		return name
	}
	for n := 2; ; n++ {
		alt := fmt.Sprintf("%s-%s-%d", baseSession, cleanTag, n)
		if !used[alt] {
			used[alt] = true
			return alt
		}
	}
}

// computeAcquireWaitSec calculates the inter-round sleep after a failed acquisition round.
// When Colab's server already held the assign POST(s) open (>=25s), it avoids stacking a
// 60–120s local sleep on top of server wait time; when calls fail fast (<25s, e.g. 412/429),
// it preserves full linear backoff up to 120s from round start.
func computeAcquireWaitSec(baseWait, attempt int, roundElapsed time.Duration) int {
	if baseWait <= 0 {
		baseWait = 30
	}
	if attempt < 1 {
		attempt = 1
	}
	elapsedSec := int(roundElapsed.Seconds())
	if elapsedSec < 0 {
		elapsedSec = 0
	}
	if elapsedSec >= 25 {
		minPause := minInt(baseWait, 15)
		if elapsedSec >= 60 {
			minPause = minInt(baseWait, 10)
		}
		if rem := baseWait - elapsedSec; rem > minPause {
			return rem
		}
		return minPause
	}
	target := minInt(baseWait*attempt, 120)
	rem := target - elapsedSec
	floor := minInt(baseWait, 10)
	if rem < floor {
		rem = floor
	}
	return rem
}

func mismatchCooldownSkipRounds(mismatchCount int) int {
	if mismatchCount <= 0 {
		return 0
	}
	// 1st mismatch -> skip 2 rounds (probe every 3rd); 2nd -> skip 4; 3rd+ -> skip 8 (cap).
	if mismatchCount >= 3 {
		return 8
	}
	return 1 << uint(mismatchCount)
}

func isPermanentProvisionError(combined string) bool {
	lower := strings.ToLower(colab.StripRichTracebackFrames(combined))
	for _, marker := range []string{
		"unsupported gpu",
		"invalid gpu",
		"invalid value for",
		"no such option",
		"unrecognized arguments",
		"not logged in",
		"invalid_grant",
	} {
		if strings.Contains(lower, marker) {
			return true
		}
	}
	return false
}

// RunDetachedStopOp launches a non-blocking detached stop/sync worker on the remote VM and polls
// it with short kernel-friendly RPCs until completion, error, or timeout.
func RunDetachedStopOp(
	ctx context.Context,
	client colab.Client,
	session string,
	opts colab.StopOpOptions,
	timeout time.Duration,
	sleepFn func(context.Context, time.Duration) bool,
	progressFn func(*colab.StopOpStatus),
) (*colab.StopOpStatus, error) {
	if opts.OpID == "" {
		opts.OpID = config.NewRunID()
	}
	if opts.Kind == "" {
		opts.Kind = "stop"
	}
	if opts.Workdir == "" {
		opts.Workdir = config.DefaultWorkdir
	}
	if opts.GraceSec <= 0 {
		opts.GraceSec = config.DefaultGraceTimeoutSec
	}
	doSleep := sleepFn
	if doSleep == nil {
		doSleep = sleepCtx
	}

	var status *colab.StopOpStatus
	var startErr error
	startScript := colab.BuildStartStopOpPython(opts)
	for try := 1; try <= 3; try++ {
		res := client.ExecPython(ctx, session, startScript, 45)
		st, parseErr := colab.ParseStopOpStatus(res.Stdout)
		if res.OK() && parseErr == nil {
			status = st
			startErr = nil
			break
		}
		startErr = fmt.Errorf("start remote %s op (exit %d): %s", opts.Kind, res.ExitCode, summarizeCmdError(res, parseErr, 300))
		if try < 3 && (colab.IsTransientExecError(res, parseErr) || colab.IsExecTimeoutError(res, parseErr)) {
			if !doSleep(ctx, 2*time.Second) {
				return nil, ctx.Err()
			}
			continue
		}
		return nil, startErr
	}
	if status == nil {
		return nil, startErr
	}
	if progressFn != nil {
		progressFn(status)
	}
	if status.Phase == "done" {
		return status, nil
	}
	if status.Phase == "error" {
		msg := status.Error
		if msg == "" {
			msg = fmt.Sprintf("remote %s op failed (rc=%d)", opts.Kind, status.ExitCode)
		}
		return status, fmt.Errorf("%s", msg)
	}

	var deadline time.Time
	if timeout > 0 {
		deadline = time.Now().Add(timeout)
	}
	consecutiveFailures := 0
	pollScript := colab.BuildPollStopOpPython(opts.OpID, opts.Kind, opts.Workdir)

	for {
		if !deadline.IsZero() && time.Now().After(deadline) {
			return status, fmt.Errorf("timed out after %s waiting for remote %s op (last phase=%s)", timeout, opts.Kind, status.Phase)
		}
		if !doSleep(ctx, 3*time.Second) {
			return status, ctx.Err()
		}
		res := client.ExecPython(ctx, session, pollScript, 45)
		st, parseErr := colab.ParseStopOpStatus(res.Stdout)
		if !res.OK() || parseErr != nil {
			consecutiveFailures++
			if consecutiveFailures >= 6 {
				return status, fmt.Errorf("lost contact polling remote %s op after %d failures: %s",
					opts.Kind, consecutiveFailures, summarizeCmdError(res, parseErr, 300))
			}
			if consecutiveFailures >= 3 {
				if exists, uncertain := client.SessionExists(ctx, session); !exists && !uncertain {
					return status, fmt.Errorf("Colab VM session %q is no longer active during %s op", session, opts.Kind)
				}
			}
			continue
		}
		consecutiveFailures = 0
		status = st
		if progressFn != nil {
			progressFn(status)
		}
		if status.Phase == "done" {
			return status, nil
		}
		if status.Phase == "error" {
			msg := status.Error
			if msg == "" {
				msg = fmt.Sprintf("remote %s op failed (rc=%d)", opts.Kind, status.ExitCode)
			}
			return status, fmt.Errorf("%s", msg)
		}
	}
}

func errString(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

// GPUMatchesRequested reports whether an nvidia-smi GPU name matches a requested Colab GPU tier.
func GPUMatchesRequested(requested, actualName string) bool {
	return gpuMatchesRequested(requested, actualName)
}

func gpuMatchesRequested(requested, actualName string) bool {
	if requested == "" {
		return true
	}
	req := strings.ToUpper(strings.TrimSpace(requested))
	act := strings.ToUpper(actualName)
	switch req {
	case "G4":
		return strings.Contains(act, "RTX PRO 6000") || strings.Contains(act, "BLACKWELL") || strings.Contains(act, "G4")
	default:
		return strings.Contains(act, req)
	}
}

// CheckGPURequirements verifies whether a live VM's GPU/VRAM satisfies requestedGPU (comma-separated) and minVRAMGB.
func CheckGPURequirements(gpuName string, vramGB float64, requestedGPU string, minVRAMGB float64) error {
	if minVRAMGB > 0 && vramGB+0.2 < minVRAMGB {
		return fmt.Errorf("live VM has %s (%.1f GiB VRAM), below required --min-vram-gb %.1f", dashEmpty(gpuName), vramGB, minVRAMGB)
	}
	if strings.TrimSpace(requestedGPU) != "" && !strings.EqualFold(strings.TrimSpace(requestedGPU), "auto") {
		candidates := parseGPUCandidates(requestedGPU)
		matched := false
		for _, c := range candidates {
			if gpuMatchesRequested(c, gpuName) {
				matched = true
				break
			}
		}
		if !matched {
			return fmt.Errorf("live VM has %s (%.1f GiB VRAM), which does not match requested --gpu %q", dashEmpty(gpuName), vramGB, requestedGPU)
		}
	}
	return nil
}

func (w *Watchdog) clearVMMarkers() {
	w.lastKnownRestored = nil
	w.lastKnownSetupDone = nil
}

func (w *Watchdog) setVMMarkers(restored, setupDone bool) {
	r, s := restored, setupDone
	w.lastKnownRestored = &r
	w.lastKnownSetupDone = &s
}

func (w *Watchdog) recordVMMarkersFromGPUInfo(info *colab.GPUInfo) {
	if info == nil {
		return
	}
	if info.Restored != nil {
		v := *info.Restored
		w.lastKnownRestored = &v
	}
	if info.SetupDone != nil {
		v := *info.SetupDone
		w.lastKnownSetupDone = &v
	}
}

func (w *Watchdog) probeGPUWithClient(ctx context.Context, c colab.Client, colabSess string, saveErrLog bool) (*colab.GPUInfo, string) {
	info, detail, _, _, _ := w.probeGPUWithClientStatus(ctx, c, colabSess, saveErrLog)
	return info, detail
}

func (w *Watchdog) probeGPUWithClientStatus(ctx context.Context, c colab.Client, colabSess string, saveErrLog bool) (info *colab.GPUInfo, lastDetail string, offline bool, lockBusy bool, vanished bool) {
	// Retry nvidia-smi up to 3 times on transient initial kernel websocket errors
	// so we never throw away a healthy newly-allocated GPU.
	gpuCheckCode := colab.BuildGPUCheckPythonWithWorkdir(w.Cfg.Workdir)
	for try := 1; try <= 3; try++ {
		res := c.ExecPython(ctx, colabSess, gpuCheckCode, 30)
		parsed, err := colab.ParseGPUInfo(res.Stdout)
		if res.OK() && err == nil {
			return parsed, "", false, false, false
		}
		if saveErrLog && w.Store != nil {
			_ = w.Store.SaveLastErrorLog(fmt.Sprintf("gpu probe (try %d/3)", try), res.ExitCode, res.Stdout, res.Stderr, firstNonNilErr(res.Err, err))
		}
		lockBusy = errors.Is(res.Err, colab.ErrExecLockBusy)
		offline = colab.IsLocalNetworkError(res, err)
		lastDetail = fmt.Sprintf("failed to inspect GPU via nvidia-smi (try %d/3): %s", try, summarizeCmdError(res, err, 240))
		if !res.OK() && colab.IsDefinitiveSessionLost(res.Stdout+" "+res.Stderr) {
			exists, uncertain := c.SessionExists(ctx, colabSess)
			if !exists && !uncertain {
				return nil, lastDetail, false, false, true
			}
			if uncertain {
				return nil, lastDetail, true, false, false
			}
		}
		if try < 3 {
			w.logf("transient GPU probe error; retrying in 3s: %s", lastDetail)
			if !w.sleep(ctx, 3*time.Second) {
				return nil, "cancelled", false, false, false
			}
		}
	}
	// Before classifying a runtime-proxy connection/DNS error as local offline,
	// cross-check the Colab API via SessionExists so a reclaimed VM's dead proxy isn't misclassified.
	if offline {
		if exists, uncertain := c.SessionExists(ctx, colabSess); !exists && !uncertain {
			return nil, lastDetail, false, false, true
		}
	}
	return nil, lastDetail, offline, lockBusy, false
}

func (w *Watchdog) probeGPU(ctx context.Context) (*colab.GPUInfo, string) {
	return w.probeGPUWithClient(ctx, w.activeClient(), w.colabSession(), true)
}

func (w *Watchdog) verifyAcquiredGPUWithClient(ctx context.Context, c colab.Client, colabSess, requestedGPU string, saveErrLog bool) (detail string, info *colab.GPUInfo, ok bool) {
	if requestedGPU == "" && w.Cfg.MinVRAMGB <= 0 {
		return "", nil, true
	}
	parsed, lastDetail := w.probeGPUWithClient(ctx, c, colabSess, saveErrLog)
	if parsed == nil {
		return lastDetail, nil, false
	}
	vramGB := parsed.VRAMMiB / 1024.0
	if !parsed.HasGPU {
		return fmt.Sprintf("requested GPU %q but VM has no NVIDIA GPU attached", requestedGPU), parsed, false
	}
	if requestedGPU != "" && !gpuMatchesRequested(requestedGPU, parsed.Name) {
		return fmt.Sprintf("requested GPU %q but Colab assigned %q (%.1f GiB)", requestedGPU, parsed.Name, vramGB), parsed, false
	}
	if w.Cfg.MinVRAMGB > 0 && vramGB+0.2 < w.Cfg.MinVRAMGB {
		return fmt.Sprintf("Colab assigned %q with %.1f GiB VRAM (< required --min-vram-gb %.1f)", parsed.Name, vramGB, w.Cfg.MinVRAMGB), parsed, false
	}
	w.logf("GPU verified: %s (%.1f GiB VRAM)", parsed.Name, vramGB)
	return parsed.Name, parsed, true
}

func (w *Watchdog) verifyAcquiredGPU(ctx context.Context, requestedGPU string) (string, bool) {
	detail, info, ok := w.verifyAcquiredGPUWithClient(ctx, w.activeClient(), w.colabSession(), requestedGPU, true)
	if ok && info != nil {
		w.gpuName = info.Name
		w.vramGB = info.VRAMMiB / 1024.0
	}
	return detail, ok
}

func (w *Watchdog) verifyLiveVMRequirements(ctx context.Context, requestedGPU string, minVRAMGB float64) error {
	if strings.TrimSpace(requestedGPU) == "" && minVRAMGB <= 0 {
		return nil
	}
	if w.gpuName == "" && w.vramGB == 0 {
		info, detail, offline, lockBusy, vanished := w.probeGPUWithClientStatus(ctx, w.activeClient(), w.colabSession(), true)
		if info == nil {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			if lockBusy {
				return fmt.Errorf("failed to inspect live VM GPU: %s: %w", detail, colab.ErrExecLockBusy)
			}
			if offline {
				return fmt.Errorf("failed to inspect live VM GPU: %s: %w", detail, errLocalNetworkOffline)
			}
			if vanished {
				return fmt.Errorf("failed to inspect live VM GPU: %s: %w", detail, errVMVanished)
			}
			return fmt.Errorf("failed to inspect live VM GPU: %s", detail)
		}
		w.recordVMMarkersFromGPUInfo(info)
		if info.HasGPU {
			w.gpuName = info.Name
			w.vramGB = info.VRAMMiB / 1024.0
			w.logf("attached live VM GPU: %s (%.1f GiB VRAM)", w.gpuName, w.vramGB)
		} else {
			w.gpuName = "CPU"
			w.vramGB = 0
		}
	}
	return CheckGPURequirements(w.gpuName, w.vramGB, requestedGPU, minVRAMGB)
}

func (w *Watchdog) markNetworkOffline(st *config.SessionState, detail string) {
	now := w.now()
	if !w.networkOffline {
		w.networkOffline = true
		w.lastOfflineLog = now
		st.Status = "network_offline"
		st.LastError = truncate(detail, 300)
		_ = w.Store.SaveState(st)
		w.logf("local network/DNS offline (%s); pausing health checks in network_offline state (VM left intact)", truncate(detail, 160))
		return
	}
	if now.Sub(w.lastOfflineLog) >= 5*time.Minute {
		w.lastOfflineLog = now
		st.LastError = truncate(detail, 300)
		_ = w.Store.SaveState(st)
		w.logf("still in network_offline state (%s); waiting for local connectivity (VM left intact)", truncate(detail, 140))
	}
}

func (w *Watchdog) clearNetworkOffline(st *config.SessionState, contextMsg string) {
	if !w.networkOffline {
		return
	}
	w.networkOffline = false
	if w.bootstrapHold {
		st.Status = "bootstrap_failed"
		st.BootstrapPhase = "error"
		st.BootstrapDetail = truncate(w.bootstrapHoldErr, 240)
		st.LastError = truncate(w.bootstrapHoldErr, 500)
	} else {
		if st.VMState != "" {
			st.Status = st.VMState
		} else {
			st.Status = "running"
		}
		st.LastError = ""
	}
	w.logf("network connectivity restored; %s", contextMsg)
}

// tryReattachExistingVM probes an active Colab session to see whether the existing VM
// is still healthy (and either actively running tmux 'job' or reusable as a warm VM)
// so we NEVER destroy or double-allocate a live GPU after a network outage or stall.
func (w *Watchdog) tryReattachExistingVM(ctx context.Context) (reattached bool, warmReusable bool, err error) {
	pRes := w.activeClient().ExecPython(ctx, w.colabSession(), colab.BuildProbePython(w.Cfg.Workdir, 15), 30)
	probe, parseErr := colab.ParseProbeOutput(pRes.Stdout)
	if !pRes.OK() || parseErr != nil {
		if colab.IsLocalNetworkError(pRes, parseErr) {
			return false, false, errLocalNetworkOffline
		}
		return false, false, nil
	}
	if err := w.verifyLiveVMRequirements(ctx, w.Cfg.GPU, w.Cfg.MinVRAMGB); err != nil {
		if errors.Is(err, context.Canceled) || ctx.Err() != nil || errors.Is(err, errLocalNetworkOffline) || errors.Is(err, colab.ErrExecLockBusy) {
			return false, false, err
		}
		if w.gpuName == "" && w.vramGB == 0 {
			vanished, uncertain := w.vmVanishedBeforeJobStart(ctx, err)
			if vanished {
				return false, false, nil
			}
			if uncertain {
				return false, false, fmt.Errorf("%w: %w", err, errLocalNetworkOffline)
			}
		}
		return false, false, err
	}
	if w.gpuName == "" && w.vramGB == 0 {
		if info, _ := w.probeGPU(ctx); info != nil && info.HasGPU {
			w.gpuName = info.Name
			w.vramGB = info.VRAMMiB / 1024.0
		}
	}
	w.setVMMarkers(probe.Restored, probe.SetupDone)
	w.rcloneUploaded = !w.Cfg.NoDriveSync && probe.Restored
	if w.rcloneUploaded {
		w.rcloneUploadedHash = unknownDriveConfHash
	} else {
		w.rcloneUploadedHash = ""
	}
	if probe.JobAlive {
		w.reattachedToRunningJob = true
		return true, false, nil
	}
	return false, true, nil
}

type raceOutcome struct {
	pair           acquirePair
	colabSess      string
	res            colab.CmdResult
	matched        bool
	mismatched     bool
	mismatchDetail string
	gpuInfo        *colab.GPUInfo
}

type quotaHoldEntry struct {
	until              time.Time
	totalActiveAtBlock int
}

// acquireRoundParallel probes multiple (account, GPU) pairs concurrently using isolated
// per-account Colab clients & session names. It picks the highest-priority valid VM that
// passes --min-vram-gb (respecting GPU tier preference and account priority/headroom) and
// guarantees every losing/mismatched/cancelled VM is cleanly stopped so zero GPUs leak.
func (w *Watchdog) acquireRoundParallel(
	ctx context.Context,
	attempt int,
	maxAttempts int,
	roundPairs []acquirePair,
	multiAccount bool,
) (winner *raceOutcome, outcomes []raceOutcome) {
	raceCtx, raceCancel := context.WithCancel(ctx)
	defer raceCancel()

	stagger := w.RaceStagger
	if stagger == 0 && w.SleepFn == nil {
		stagger = 2 * time.Second
	}
	drainTimeout := w.RaceDrainTimeout
	if drainTimeout <= 0 {
		drainTimeout = 45 * time.Second
	}

	usedByAccount := make(map[string]map[string]bool)
	sessions := make([]string, len(roundPairs))
	var namesDesc []string
	for i, pair := range roundPairs {
		sessions[i] = raceSessionNameForPair(w.Cfg.Session, pair, usedByAccount)
		if multiAccount {
			namesDesc = append(namesDesc, fmt.Sprintf("%s/%s(%s)", pair.Account.Name, pair.GPU.Raw, sessions[i]))
		} else {
			namesDesc = append(namesDesc, fmt.Sprintf("%s(%s)", pair.GPU.Raw, sessions[i]))
		}
	}
	w.logf("racing %d candidate(s) in parallel (attempt %d%s, min_vram=%.1fGiB): %s",
		len(roundPairs), attempt, formatMaxAttempts(maxAttempts), w.Cfg.MinVRAMGB, strings.Join(namesDesc, ", "))

	resultsCh := make(chan raceOutcome, len(roundPairs))
	var wg sync.WaitGroup

	stopWithCleanup := func(acct *config.AccountProfile, sess string) {
		cleanCtx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		defer cancel()
		_ = w.clientForAccount(acct).StopSession(cleanCtx, sess)
	}

	launched := 0
	var matched []raceOutcome
	drainStarted := false
	var drainTimer *time.Timer
	var drainCh <-chan time.Time
	defer func() {
		if drainTimer != nil {
			drainTimer.Stop()
		}
	}()

	collectReady := func() {
		for {
			select {
			case out := <-resultsCh:
				outcomes = append(outcomes, out)
				if out.matched {
					matched = append(matched, out)
					if !drainStarted {
						drainStarted = true
						drainTimer = time.NewTimer(drainTimeout)
						drainCh = drainTimer.C
					}
				}
			default:
				return
			}
		}
	}

	for i, pair := range roundPairs {
		if i > 0 && stagger > 0 {
			if !w.sleep(raceCtx, stagger) {
				break
			}
		}
		collectReady()
		if len(matched) > 0 || raceCtx.Err() != nil {
			break
		}
		sess := sessions[i]
		launched++
		wg.Add(1)
		go func(p acquirePair, raceSess string) {
			defer wg.Done()
			acctClient := w.clientForAccount(p.Account)
			assignDesc := colab.DescribeAssignQuery(p.GPU.Name, w.Cfg.TPU, p.GPU.HighMem)
			acctDebug := colab.DescribeAccountDebug(p.Account)
			w.logf("acquiring VM (parallel attempt %d%s, %s %s session=%q min_vram=%.1fGiB)...",
				attempt, formatMaxAttempts(maxAttempts), acctDebug, assignDesc, raceSess, w.Cfg.MinVRAMGB)
			res := acctClient.NewSession(raceCtx, raceSess, p.GPU.Name, w.Cfg.TPU, p.GPU.HighMem)
			if res.OK() {
				if ctx.Err() != nil {
					stopWithCleanup(p.Account, raceSess)
					resultsCh <- raceOutcome{pair: p, colabSess: raceSess, res: colab.CmdResult{ExitCode: -1, Err: ctx.Err()}}
					return
				}
				detail, info, ok := w.verifyAcquiredGPUWithClient(ctx, acctClient, raceSess, p.GPU.Name, false)
				if ok {
					resultsCh <- raceOutcome{pair: p, colabSess: raceSess, res: res, matched: true, gpuInfo: info}
					return
				}
				w.logf("rejecting mismatched VM (account=%q, gpu=%q, session=%q: %s); releasing...", p.Account.Name, p.GPU.Name, raceSess, detail)
				stopWithCleanup(p.Account, raceSess)
				resultsCh <- raceOutcome{pair: p, colabSess: raceSess, res: res, mismatched: true, mismatchDetail: detail, gpuInfo: info}
				return
			}
			if res.ExitCode == -1 {
				// Clean up any late-arriving assignment if colab new timed out or was cancelled mid-POST.
				stopWithCleanup(p.Account, raceSess)
			}
			resultsCh <- raceOutcome{pair: p, colabSess: raceSess, res: res}
		}(pair, sess)
	}

	for len(outcomes) < launched {
		select {
		case out := <-resultsCh:
			outcomes = append(outcomes, out)
			if out.matched {
				matched = append(matched, out)
				if !drainStarted {
					drainStarted = true
					drainTimer = time.NewTimer(drainTimeout)
					drainCh = drainTimer.C
				}
			}
		case <-drainCh:
			w.logf("parallel race drain timeout (%s) reached after valid GPU found; cancelling remaining in-flight racers...", drainTimeout)
			raceCancel()
			drainCh = nil
		}
	}
	wg.Wait()

	// If parent ctx was cancelled while racers were settling, release EVERY matched VM so nothing leaks!
	if ctx.Err() != nil {
		for _, m := range matched {
			stopWithCleanup(m.pair.Account, m.colabSess)
		}
		return nil, outcomes
	}

	if len(matched) == 0 {
		return nil, outcomes
	}

	// Pick the highest-priority matched (account, GPU) pair (lowest Rank) and stop all extras!
	bestIdx := 0
	for i := 1; i < len(matched); i++ {
		if matched[i].pair.Rank < matched[bestIdx].pair.Rank {
			bestIdx = i
		}
	}
	best := matched[bestIdx]
	for i, m := range matched {
		if i == bestIdx {
			continue
		}
		w.logf("releasing extra racing VM (account=%q, gpu=%q, colab_session=%q) in favor of higher-priority %s/%s",
			m.pair.Account.Name, m.pair.GPU.Name, m.colabSess, best.pair.Account.Name, best.pair.GPU.Name)
		stopWithCleanup(m.pair.Account, m.colabSess)
	}
	return &best, outcomes
}

// acquireVM loops until a Colab VM is allocated and passes GPU/VRAM verification.
// Supports multi-account credential profiles, live per-GPU quota tracking (/tun/m/assignments),
// HTTP 412 quota learning (distinct from HTTP 503 capacity), per-account CU budget floors,
// cost-aware GPU & account ordering, adaptive VRAM-mismatch cooldown, optional --acquire-parallel
// racing, and elapsed-aware inter-round waits.
func (w *Watchdog) acquireVM(ctx context.Context) (gpu string, reattached bool, reusedExisting bool, err error) {
	gpuCandidates := resolveGPUCandidates(w.Cfg.GPU, w.Cfg.GPUOrder, w.Cfg.MinVRAMGB, w.Cfg.HighMem)
	accounts := w.resolveCandidateAccounts()
	multiAccount := len(accounts) > 1
	maxAttempts := w.Cfg.AcquireRetries // 0 means wait indefinitely until ctx cancelled
	baseWait := w.Cfg.AcquireInterval
	if baseWait <= 0 {
		baseWait = 30
	}

	notifiedWaiting := false
	hintedA100HighMem := false
	mismatchCount := make(map[string]int)
	cooldownUntil := make(map[string]int)
	quota412Hold := make(map[string]quotaHoldEntry)
	standardFallbacks := make(map[string]bool)
	entitlementBlocked := make(map[string]bool)
	hasRealCmdFailure := false
	var lastErr string

	totalPairsCount := len(gpuCandidates) * len(accounts)

	recordMismatch := func(pair acquirePair, attempt int, detail string, info *colab.GPUInfo) {
		if !hintedA100HighMem && !pair.GPU.HighMem && strings.EqualFold(pair.GPU.Name, "A100") && w.Cfg.MinVRAMGB > 42 &&
			(info == nil || info.VRAMMiB/1024.0 < 45.0) {
			hintedA100HighMem = true
			w.logf("hint: Colab assigned Standard A100-40GB; pass --gpu ...,A100:high-mem (or --high-mem) to request Colab's High-RAM A100 shape")
		}
		if totalPairsCount <= 1 && len(standardFallbacks) == 0 {
			return
		}
		mismatchCount[pair.ShapeKey]++
		skipRounds := mismatchCooldownSkipRounds(mismatchCount[pair.ShapeKey])
		cooldownUntil[pair.ShapeKey] = attempt + skipRounds + 1
		if multiAccount {
			w.logf("cooling down %s/%s for %d round(s) after %d VRAM/GPU mismatch(es) (next eligible attempt %d)",
				pair.Account.Name, pair.GPU.Raw, skipRounds, mismatchCount[pair.ShapeKey], cooldownUntil[pair.ShapeKey])
		} else {
			w.logf("cooling down gpu=%q for %d round(s) after %d VRAM/GPU mismatch(es) (next eligible attempt %d)",
				pair.GPU.Raw, skipRounds, mismatchCount[pair.ShapeKey], cooldownUntil[pair.ShapeKey])
		}
	}

	classifyNewFailure := func(pair acquirePair, res colab.CmdResult, snap *AccountSnapshot, candidateCount int) (isOffline bool, isQuota bool, isCapacity bool, unlockedFallback bool, permErr error) {
		combined := strings.TrimSpace(res.Stdout + "\n" + res.Stderr)
		summary := summarizeCmdError(res, nil, 500)
		gpuKey := config.NormalizeGPUKey(pair.GPU.Name)
		acctDebug := colab.DescribeAccountDebug(pair.Account)
		assignDesc := colab.DescribeAssignQuery(pair.GPU.Name, w.Cfg.TPU, pair.GPU.HighMem)
		hasRealCmdFailure = true

		if colab.IsLocalNetworkError(res, nil) {
			_ = w.Store.SaveLastErrorLog(fmt.Sprintf("colab new network offline (%s %s)", acctDebug, assignDesc), res.ExitCode, res.Stdout, res.Stderr, res.Err)
			lastErr = fmt.Sprintf("local network/DNS offline during colab new (%s %s): %s", acctDebug, assignDesc, truncate(summary, 240))
			w.recordStateLastError(lastErr)
			w.logf("%s — pausing before re-checking existing VM...", lastErr)
			return true, false, false, false, nil
		}

		if colab.IsQuotaRefusedError(res) {
			// Refresh live assignments on this account to learn exact per-GPU cap (fall back to round snapshot).
			liveActive := 0
			totalActive := 0
			if snap != nil {
				liveActive = snap.ActiveByGPU[gpuKey]
				totalActive = len(snap.Assignments)
				if totalActive == 0 {
					totalActive = snap.Usage.ActiveAssignments
				}
			}
			if freshRes := w.clientForAccount(pair.Account).SessionsRaw(ctx); freshRes.OK() {
				assigns := colab.ParseSessionsOutput(freshRes.Stdout)
				counts := colab.CountAssignmentsByAccelerator(assigns)
				liveActive = counts[gpuKey]
				totalActive = len(assigns)
			}

			var msg string
			switch {
			case gpuKey != "" && liveActive > 0:
				if pair.Account.LearnedCaps == nil {
					pair.Account.LearnedCaps = map[string]int{}
				}
				pair.Account.LearnedCaps[gpuKey] = liveActive
				learnedNew := false
				if w.AccountStore != nil {
					learnedNew, _ = w.AccountStore.RecordLearnedCap(pair.Account.Name, gpuKey, liveActive)
				}
				// If an explicit --cap override is higher (or 0 = uncapped), still pause probes
				// with quota412Hold so we never hammer HTTP 412 every round.
				if effCap, _ := pair.Account.EffectiveCap(gpuKey); effCap == 0 || effCap > liveActive {
					quota412Hold[pair.ShapeKey] = quotaHoldEntry{
						until:              w.now().Add(10 * time.Minute),
						totalActiveAtBlock: totalActive,
					}
				}
				if learnedNew {
					msg = fmt.Sprintf("%s quota reached on account %q (%d/%d active; learned cap=%d from HTTP 412)", gpuKey, pair.Account.Name, liveActive, liveActive, liveActive)
				} else {
					msg = fmt.Sprintf("%s quota reached on account %q (%d/%d active; HTTP 412 allocation refused)", gpuKey, pair.Account.Name, liveActive, liveActive)
				}
			case pair.GPU.HighMem:
				// HTTP 412 at 0 active on High-RAM shape (e.g. plan/shape restriction):
				// hold High-RAM for 5m and automatically fall back to Standard shape for this (account, GPU).
				quota412Hold[pair.ShapeKey] = quotaHoldEntry{
					until:              w.now().Add(5 * time.Minute),
					totalActiveAtBlock: totalActive,
				}
				if gpuKey != "" && !standardFallbacks[pair.PairKey] {
					standardFallbacks[pair.PairKey] = true
					unlockedFallback = true
				}
				msg = fmt.Sprintf("%s High-RAM shape refused on account %q (HTTP 412 with 0 %s active, %d total active; holding shape=hm for 5m and falling back to standard shape)",
					dashEmpty(gpuKey), pair.Account.Name, dashEmpty(gpuKey), totalActive)
			case totalActive > 0 || candidateCount > 1:
				// HTTP 412 at 0 active on non-high-mem while other shapes/GPUs/accounts exist (or other VMs are running):
				// short 2m hold on this pair so we immediately retry the next shape/GPU/account instead of pausing 10m.
				quota412Hold[pair.ShapeKey] = quotaHoldEntry{
					until:              w.now().Add(2 * time.Minute),
					totalActiveAtBlock: totalActive,
				}
				msg = fmt.Sprintf("%s allocation refused on account %q (HTTP 412 with 0 %s active, %d total active; cooling down 2m and trying next shape/GPU/account)",
					dashEmpty(gpuKey), pair.Account.Name, dashEmpty(gpuKey), totalActive)
			default:
				// HTTP 412 at 0 active and 0 total active on the only non-high-mem candidate:
				// Colab uses 412 for temporary usage/capacity limits too; retry on normal backoff rather than freezing 10m.
				msg = fmt.Sprintf("%s allocation refused on account %q (HTTP 412 with 0 %s active, 0 total active; temporary usage/capacity refusal — retrying without 10m hold)",
					dashEmpty(gpuKey), pair.Account.Name, dashEmpty(gpuKey))
			}
			lastErr = msg
			_ = w.Store.SaveLastErrorLog(fmt.Sprintf("colab new HTTP 412 (%s %s) — %s", acctDebug, assignDesc, msg), res.ExitCode, res.Stdout, res.Stderr, res.Err)
			w.recordStateLastError(msg)
			w.logf("quota reached: %s [%s %s] (full output: %s)", msg, acctDebug, assignDesc, w.Store.LastErrorLogPath)
			return false, true, false, unlockedFallback, nil
		}

		if colab.IsAcceleratorEntitlementError(res) {
			entitlementBlocked[pair.PairKey] = true
			msg := fmt.Sprintf("account %q is not entitled to %s (HTTP 400): %s", pair.Account.Name, dashEmpty(gpuKey), truncate(summary, 240))
			lastErr = msg
			_ = w.Store.SaveLastErrorLog(fmt.Sprintf("colab new HTTP 400 entitlement rejected (%s %s)", acctDebug, assignDesc), res.ExitCode, res.Stdout, res.Stderr, res.Err)
			w.recordStateLastError(msg)
			w.logf("entitlement rejected: %s [%s %s] (skipping %s on %q)", msg, acctDebug, assignDesc, dashEmpty(gpuKey), pair.Account.Name)
			return false, true, false, false, nil
		}

		_ = w.Store.SaveLastErrorLog(fmt.Sprintf("colab new failed (%s %s)", acctDebug, assignDesc), res.ExitCode, res.Stdout, res.Stderr, res.Err)
		lastErr = fmt.Sprintf("colab new [%s %s] failed (exit %d): %s", acctDebug, assignDesc, res.ExitCode, summary)
		w.recordStateLastError(lastErr)
		w.logf("acquisition failed: %s (full output: %s)", lastErr, w.Store.LastErrorLogPath)
		if isPermanentProvisionError(combined) {
			return false, false, false, false, fmt.Errorf("permanent provisioning error: %s", lastErr)
		}
		return false, false, colab.IsCapacityError(res) || true, false, nil
	}

	for attempt := 1; maxAttempts == 0 || attempt <= maxAttempts; attempt++ {
		// On retry rounds, ALWAYS re-check whether our existing VM is still alive on Colab
		// before calling `colab new` (protects against network-outage reconnects or late assignments).
		if attempt > 1 {
			exists, uncertain := w.findActiveColabSessionExact(ctx)
			if uncertain {
				w.logf("local network/Colab API unreachable while waiting to acquire VM; waiting 30s before re-checking existing session...")
				if !w.sleep(ctx, 30*time.Second) {
					return "", false, false, ctx.Err()
				}
				attempt-- // don't consume finite acquire attempts while locally offline
				continue
			}
			if exists {
				reatt, warmOK, checkErr := w.tryReattachExistingVM(ctx)
				if errors.Is(checkErr, errLocalNetworkOffline) {
					w.logf("local network/DNS offline while probing existing VM; waiting 30s...")
					if !w.sleep(ctx, 30*time.Second) {
						return "", false, false, ctx.Err()
					}
					attempt--
					continue
				}
				if reatt {
					w.logf("existing VM session %s is STILL ALIVE with running tmux job — reattaching instead of allocating a new VM!", w.colabSession())
					return "", true, false, nil
				}
				if warmOK {
					w.logf("existing VM session %s is active and healthy — reusing warm VM instead of calling colab new!", w.colabSession())
					return "", false, true, nil
				}
				if checkErr != nil && !w.Cfg.Reprovision {
					return "", false, false, fmt.Errorf("%w; refusing to clobber existing live VM without --reprovision", checkErr)
				}
			}
		}

		// Refresh live per-account assignments, CU balances, and caps before probing.
		fleet := InspectAccounts(ctx, w.Client, accounts, w.Cfg.MinBalanceCU)
		snapByName := make(map[string]*AccountSnapshot, len(fleet.Accounts))
		allOffline := len(fleet.Accounts) > 0
		for _, s := range fleet.Accounts {
			if s == nil {
				continue
			}
			snapByName[s.Account] = s
			if !s.Offline {
				allOffline = false
			}
		}
		if allOffline {
			w.logf("all candidate accounts appear locally offline/unreachable; waiting 30s before re-checking...")
			if !w.sleep(ctx, 30*time.Second) {
				return "", false, false, ctx.Err()
			}
			attempt--
			continue
		}

		// Proactively verify Drive OAuth refresh tokens at startup and every ~30m during long
		// acquisition waits so expired/revoked credentials alert early — before winning a rare GPU.
		if !w.Cfg.NoDriveSync {
			w.maybeCheckDriveAuthDuringAcquire(ctx, accounts)
		}

		// Reuse the freshly fetched assignments from InspectAccounts to detect & adopt any
		// late-arriving or race-suffixed ("<session>-a100", etc.) VM with zero extra API calls!
		if attempt > 1 {
			if foundAcct, foundSess := matchExistingColabSessionInSnapshots(fleet.Accounts, w.Cfg.Session, w.Cfg.ColabSession); foundSess != "" {
				if foundAcct != nil {
					w.setActiveAccount(foundAcct)
				}
				w.setColabSession(foundSess)
				reatt, warmOK, checkErr := w.tryReattachExistingVM(ctx)
				if errors.Is(checkErr, errLocalNetworkOffline) {
					w.logf("local network/DNS offline while probing discovered VM %q; waiting 30s...", foundSess)
					if !w.sleep(ctx, 30*time.Second) {
						return "", false, false, ctx.Err()
					}
					attempt--
					continue
				}
				if reatt {
					w.logf("adopted live Colab VM %q on account %q with running tmux job — reattaching instead of allocating!", foundSess, w.Cfg.EffectiveAccount())
					return "", true, false, nil
				}
				if warmOK {
					w.logf("adopted healthy Colab VM %q on account %q — reusing warm VM instead of calling colab new!", foundSess, w.Cfg.EffectiveAccount())
					return "", false, true, nil
				}
				if checkErr != nil && !w.Cfg.Reprovision {
					return "", false, false, fmt.Errorf("%w; refusing to clobber existing live VM without --reprovision", checkErr)
				}
			}
		}

		allPairs := buildAcquirePairs(gpuCandidates, accounts, snapByName, standardFallbacks)
		now := w.now()
		lockRoot := w.accountLockRoot()
		preemptByAcct := make(map[string]colab.AccountPreemptState, len(accounts))
		for _, a := range accounts {
			if a != nil {
				preemptByAcct[a.Name] = colab.LoadAccountPreemptState(lockRoot, a.Name)
			}
		}

		var eligiblePairs []acquirePair
		var mismatchCooled []acquirePair
		var blockedReasons []string
		loggedPreemptCooldown := make(map[string]bool)
		var minPreemptWait time.Duration
		preemptBlockedCount := 0
		waitableBlocked := 0
		entitlementBlockedCount := 0

		for _, pair := range allPairs {
			snap := snapByName[pair.Account.Name]
			gpuKey := config.NormalizeGPUKey(pair.GPU.Name)

			if snap != nil && snap.Offline {
				waitableBlocked++
				blockedReasons = append(blockedReasons, fmt.Sprintf("%s/%s: account offline", pair.Account.Name, dashEmpty(gpuKey)))
				continue
			}
			if ps := preemptByAcct[pair.Account.Name]; ps.CooldownUntil != "" && w.earlyPreemptSlept[pair.Account.Name] != ps.CooldownUntil {
				if rem := ps.CooldownRemaining(now); rem > 0 {
					waitableBlocked++
					preemptBlockedCount++
					if minPreemptWait == 0 || rem < minPreemptWait {
						minPreemptWait = rem
					}
					if !loggedPreemptCooldown[pair.Account.Name] {
						loggedPreemptCooldown[pair.Account.Name] = true
						reason := fmt.Sprintf("account %q in early-preemption capacity cooldown (streak=%d, retrying in %s)", pair.Account.Name, ps.ConsecutiveLosses, rem.Round(time.Second))
						w.logf("skipping %s: %s", pair.Account.Name, reason)
						blockedReasons = append(blockedReasons, reason)
					}
					continue
				}
			}
			if snap != nil && snap.BelowBudget {
				waitableBlocked++
				reason := fmt.Sprintf("account %q at/below CU budget floor (balance=%.2f <= floor=%.2f)", pair.Account.Name, snap.Usage.Balance, snap.BudgetFloorCU)
				w.logf("skipping %s/%s: %s", pair.Account.Name, dashEmpty(gpuKey), reason)
				blockedReasons = append(blockedReasons, reason)
				continue
			}
			if entitlementBlocked[pair.PairKey] {
				entitlementBlockedCount++
				blockedReasons = append(blockedReasons, fmt.Sprintf("%s/%s: not entitled (HTTP 400)", pair.Account.Name, dashEmpty(gpuKey)))
				continue
			}
			if gpuKey != "" && snap != nil {
				capVal, capSrc := pair.Account.EffectiveCap(gpuKey)
				liveActive := snap.ActiveByGPU[gpuKey]
				if capVal > 0 && liveActive >= capVal {
					waitableBlocked++
					reason := formatQuotaReachedReason(pair.Account.Name, gpuKey, liveActive, capVal, capSrc)
					w.logf("skipping %s/%s: %s", pair.Account.Name, gpuKey, reason)
					blockedReasons = append(blockedReasons, reason)
					continue
				}
			}
			if hold, ok := quota412Hold[pair.ShapeKey]; ok {
				curTotal := 0
				if snap != nil {
					curTotal = len(snap.Assignments)
					if curTotal == 0 {
						curTotal = snap.Usage.ActiveAssignments
					}
				}
				if now.Before(hold.until) && (hold.totalActiveAtBlock == 0 || curTotal >= hold.totalActiveAtBlock) {
					waitableBlocked++
					rem := hold.until.Sub(now).Round(time.Second)
					shapeLabel := "standard"
					if pair.GPU.HighMem {
						shapeLabel = "hm"
					}
					reason := fmt.Sprintf("%s (shape=%s) HTTP 412 hold on account %q (re-probing in %s or when a session ends)", dashEmpty(gpuKey), shapeLabel, pair.Account.Name, rem)
					w.logf("skipping %s/%s: %s", pair.Account.Name, pair.GPU.Raw, reason)
					blockedReasons = append(blockedReasons, reason)
					continue
				}
				delete(quota412Hold, pair.ShapeKey)
			}
			if nextEligible := cooldownUntil[pair.ShapeKey]; nextEligible > attempt {
				mismatchCooled = append(mismatchCooled, pair)
				if multiAccount {
					w.logf("skipping cooled-down %s/%s (mismatches=%d, next eligible attempt %d)",
						pair.Account.Name, pair.GPU.Raw, mismatchCount[pair.ShapeKey], nextEligible)
				} else {
					w.logf("skipping cooled-down gpu=%q (mismatches=%d, next eligible attempt %d)",
						pair.GPU.Raw, mismatchCount[pair.ShapeKey], nextEligible)
				}
				continue
			}
			eligiblePairs = append(eligiblePairs, pair)
		}

		// If every non-blocked pair was only on VRAM-mismatch cooldown, pick the earliest-eligible one(s).
		if len(eligiblePairs) == 0 && len(mismatchCooled) > 0 {
			minEligible := cooldownUntil[mismatchCooled[0].ShapeKey]
			for _, p := range mismatchCooled[1:] {
				if e := cooldownUntil[p.ShapeKey]; e < minEligible {
					minEligible = e
				}
			}
			for _, p := range mismatchCooled {
				if cooldownUntil[p.ShapeKey] == minEligible {
					eligiblePairs = append(eligiblePairs, p)
				}
			}
		}

		// All (account, GPU) pairs are blocked by quota / budget floor / entitlement!
		if len(eligiblePairs) == 0 {
			summaryReason := strings.Join(blockedReasons, "; ")
			if summaryReason == "" {
				summaryReason = "all candidate (account, GPU) pairs are currently unavailable"
			}
			lastErr = summaryReason
			w.recordStateLastError(summaryReason)
			// Only write synthetic precheck summary to last_error.log if we haven't already captured
			// a real colab new failure output, so `logs --last-error` never loses the raw traceback.
			if !hasRealCmdFailure {
				_ = w.Store.SaveLastErrorLog("acquire quota/budget precheck", 1, "", summaryReason, nil)
			}

			if entitlementBlockedCount > 0 && waitableBlocked == 0 {
				return "", false, false, fmt.Errorf("permanent provisioning error: %s", summaryReason)
			}
			preemptOnlyBlocked := len(allPairs) > 0 && preemptBlockedCount == len(allPairs)
			if maxAttempts > 0 && attempt >= maxAttempts && !preemptOnlyBlocked {
				break
			}
			if !notifiedWaiting {
				notifiedWaiting = true
				w.notify(
					"Waiting for Colab GPU Quota",
					fmt.Sprintf("All candidate GPUs blocked (%s). Watching for a slot to open...", truncate(summaryReason, 240)),
					notify.LevelWarning,
				)
			}
			waitSec := minInt(baseWait, 60)
			if minPreemptWait > 0 {
				waitSec = minInt(int(minPreemptWait.Seconds())+1, 60)
			}
			if waitSec <= 0 {
				waitSec = 30
			}
			w.logf("all candidate (account, GPU) pairs blocked: %s — waiting %ds for a slot to free up...", truncate(summaryReason, 320), waitSec)
			beforeSleep := w.now()
			if !w.sleep(ctx, time.Duration(waitSec)*time.Second) {
				return "", false, false, ctx.Err()
			}
			// Don't burn finite --acquire-retries while waiting out a sibling's preemption cooldown
			// (only decrement when clock actually advanced so frozen-clock tests remain bounded).
			if preemptOnlyBlocked && w.now().After(beforeSleep) {
				attempt--
			}
			continue
		}

		// During an active early-preemption streak on an account when --acquire-parallel is on,
		// enforce single-racer mode (1 GPU candidate per round for that account, rotating across
		// fallback GPUs each round so no fallback tier is starved and no parallel assign burst
		// hits an unstable pool). Sequential mode (--acquire-parallel=false) already probes 1 at a time.
		if w.Cfg.AcquireParallel && len(eligiblePairs) > 1 {
			byAcct := make(map[string][]acquirePair)
			for _, p := range eligiblePairs {
				byAcct[p.Account.Name] = append(byAcct[p.Account.Name], p)
			}
			singlePicked := make(map[string]bool)
			var filtered []acquirePair
			for _, p := range eligiblePairs {
				ps := preemptByAcct[p.Account.Name]
				if inSingle, until := ps.InSingleRacerMode(now); inSingle && len(byAcct[p.Account.Name]) > 1 {
					if singlePicked[p.Account.Name] {
						continue
					}
					singlePicked[p.Account.Name] = true
					cands := byAcct[p.Account.Name]
					chosen := cands[(attempt-1)%len(cands)]
					w.logf("account %q in single-racer mode (early-preemption streak=%d, until %s); probing 1 candidate (%s, %d/%d) at a time",
						chosen.Account.Name, ps.ConsecutiveLosses, until.Local().Format("15:04:05"), chosen.GPU.Raw, ((attempt-1)%len(cands))+1, len(cands))
					filtered = append(filtered, chosen)
					continue
				}
				filtered = append(filtered, p)
			}
			if len(filtered) > 0 {
				eligiblePairs = filtered
			}
		}

		// Serialize in-flight `colab new` POST /tun/m/assign rounds per account across all local
		// colab-runner sessions (prevents multi-watchdog burst assign storms & colliding 412s).
		var releaseAccountLocks func()
		if lockRoot != "" {
			acctSet := make(map[string]bool)
			var sortedAccts []string
			for _, p := range eligiblePairs {
				if !acctSet[p.Account.Name] {
					acctSet[p.Account.Name] = true
					sortedAccts = append(sortedAccts, p.Account.Name)
				}
			}
			sort.Strings(sortedAccts)

			var releases []func()
			lockedAccts := make(map[string]bool)
			waitedForLock := false

			if len(sortedAccts) > 1 {
				// Fast try on each account so we immediately probe free accounts while another session uses a busy one.
				for _, acctName := range sortedAccts {
					rel, lErr := colab.AcquireAccountAssignLock(ctx, lockRoot, acctName, 100*time.Millisecond)
					if lErr == nil {
						releases = append(releases, rel)
						lockedAccts[acctName] = true
					} else if !errors.Is(lErr, colab.ErrExecLockBusy) && ctx.Err() != nil {
						for _, r := range releases {
							r()
						}
						return "", false, false, ctx.Err()
					}
				}
			}
			if len(lockedAccts) == 0 && len(sortedAccts) > 0 {
				targetAcct := sortedAccts[0]
				rel, lErr := colab.AcquireAccountAssignLock(ctx, lockRoot, targetAcct, 50*time.Millisecond)
				if errors.Is(lErr, colab.ErrExecLockBusy) {
					waitedForLock = true
					w.logf("waiting for per-account assign lock on %q (another local colab-runner session is currently acquiring on this account)...", targetAcct)
					rel, lErr = colab.AcquireAccountAssignLock(ctx, lockRoot, targetAcct, 45*time.Second)
				}
				if lErr != nil {
					if ctx.Err() != nil {
						return "", false, false, ctx.Err()
					}
					if errors.Is(lErr, colab.ErrExecLockBusy) {
						w.logf("per-account assign lock on %q still busy after 45s; retrying next cycle...", targetAcct)
						attempt-- // don't burn finite retries while another local session is acquiring
						continue
					}
					w.logf("WARN: per-account assign lock error on %q (%v); proceeding unlocked", targetAcct, lErr)
				} else {
					releases = append(releases, rel)
					lockedAccts[targetAcct] = true
				}
			}
			releaseAccountLocks = func() {
				for i := len(releases) - 1; i >= 0; i-- {
					releases[i]()
				}
			}

			// Filter eligiblePairs to accounts we actually locked this round.
			if len(lockedAccts) > 0 && len(lockedAccts) < len(sortedAccts) {
				var filtered []acquirePair
				for _, p := range eligiblePairs {
					if lockedAccts[p.Account.Name] {
						filtered = append(filtered, p)
					}
				}
				if len(filtered) > 0 {
					w.logf("deferring busy account(s); acquiring on unlocked account(s) first")
					eligiblePairs = filtered
				}
			}

			// If we waited for another watchdog to finish acquiring, refresh live assignments and
			// account caps on our locked account(s) so we immediately respect any VM or cap it recorded!
			if waitedForLock && len(lockedAccts) > 0 {
				var lockedProfs []*config.AccountProfile
				for idx, a := range accounts {
					if lockedAccts[a.Name] {
						if w.AccountStore != nil {
							if fresh, err := w.AccountStore.Get(a.Name); err == nil && fresh != nil {
								accounts[idx] = fresh
								a = fresh
							}
						}
						lockedProfs = append(lockedProfs, a)
					}
				}
				refreshed := InspectAccounts(ctx, w.Client, lockedProfs, w.Cfg.MinBalanceCU)
				for _, s := range refreshed.Accounts {
					if s != nil {
						snapByName[s.Account] = s
					}
				}
				var stillEligible []acquirePair
				for _, p := range eligiblePairs {
					if w.AccountStore != nil {
						if fresh, err := w.AccountStore.Get(p.Account.Name); err == nil && fresh != nil {
							p.Account = fresh
						}
					}
					snap := snapByName[p.Account.Name]
					gpuKey := config.NormalizeGPUKey(p.GPU.Name)
					if snap != nil && snap.BelowBudget {
						w.logf("skipping %s/%s after lock refresh: account at/below CU budget floor", p.Account.Name, dashEmpty(gpuKey))
						continue
					}
					if gpuKey != "" && snap != nil {
						capVal, capSrc := p.Account.EffectiveCap(gpuKey)
						if capVal > 0 && snap.ActiveByGPU[gpuKey] >= capVal {
							w.logf("skipping %s/%s after lock refresh: %s", p.Account.Name, gpuKey, formatQuotaReachedReason(p.Account.Name, gpuKey, snap.ActiveByGPU[gpuKey], capVal, capSrc))
							continue
						}
					}
					stillEligible = append(stillEligible, p)
				}
				if len(stillEligible) == 0 {
					releaseAccountLocks()
					if !w.sleep(ctx, 15*time.Second) {
						return "", false, false, ctx.Err()
					}
					continue
				}
				eligiblePairs = stillEligible
			}
		} else {
			releaseAccountLocks = func() {}
		}

		roundStart := w.now()
		sawLocalOffline := false
		sawQuotaFailure := false
		sawCapacityFailure := false
		unlockedFallback := false

		if w.Cfg.AcquireParallel && len(eligiblePairs) > 1 {
			winner, outcomes := w.acquireRoundParallel(ctx, attempt, maxAttempts, eligiblePairs, multiAccount)
			releaseAccountLocks()
			if ctx.Err() != nil {
				return "", false, false, ctx.Err()
			}
			if winner != nil {
				if winner.gpuInfo != nil {
					w.gpuName = winner.gpuInfo.Name
					w.vramGB = winner.gpuInfo.VRAMMiB / 1024.0
				}
				w.vmAcquiredAt = w.now().UTC()
				w.vmAcquiredAtEstimated = false
				w.earlyLossCleared = false
				w.standbyPermanentBlocked = false
				w.standbyRotateSyncFails = 0
				w.standbyRotateSyncFailAt = ""
				w.standbyNextRetryAt = time.Time{}
				w.setActiveAccount(winner.pair.Account)
				w.setColabSession(winner.colabSess)
				if multiAccount || winner.colabSess != w.Cfg.Session || !winner.pair.Account.IsDefault() {
					w.logf("VM acquired (%s %s colab_session=%q)",
						colab.DescribeAccountDebug(winner.pair.Account),
						colab.DescribeAssignQuery(winner.pair.GPU.Name, w.Cfg.TPU, winner.pair.GPU.HighMem),
						winner.colabSess)
				} else {
					w.logf("VM acquired (gpu=%q)", winner.pair.GPU.Name)
				}
				return winner.pair.GPU.Name, false, false, nil
			}
			var permanentErr error
			for _, out := range outcomes {
				if out.mismatched {
					lastErr = out.mismatchDetail
					recordMismatch(out.pair, attempt, out.mismatchDetail, out.gpuInfo)
					continue
				}
				off, quota, capErr, fallbackNew, pErr := classifyNewFailure(out.pair, out.res, snapByName[out.pair.Account.Name], len(allPairs))
				if off {
					sawLocalOffline = true
				}
				if quota {
					sawQuotaFailure = true
				}
				if capErr {
					sawCapacityFailure = true
				}
				if fallbackNew {
					unlockedFallback = true
				}
				if permanentErr == nil && pErr != nil {
					permanentErr = pErr
				}
			}
			if permanentErr != nil {
				return "", false, false, permanentErr
			}
		} else {
			var seqWon bool
			var seqWinnerGPU string
			var seqPermErr error
			for _, pair := range eligiblePairs {
				acctClient := w.clientForAccount(pair.Account)
				acctDebug := colab.DescribeAccountDebug(pair.Account)
				assignDesc := colab.DescribeAssignQuery(pair.GPU.Name, w.Cfg.TPU, pair.GPU.HighMem)
				w.logf("acquiring VM (attempt %d%s, %s %s min_vram=%.1fGiB)...",
					attempt, formatMaxAttempts(maxAttempts), acctDebug, assignDesc, w.Cfg.MinVRAMGB)
				res := acctClient.NewSession(ctx, w.Cfg.Session, pair.GPU.Name, w.Cfg.TPU, pair.GPU.HighMem)
				if res.OK() {
					detail, info, ok := w.verifyAcquiredGPUWithClient(ctx, acctClient, w.Cfg.Session, pair.GPU.Name, true)
					if ok {
						if info != nil {
							w.gpuName = info.Name
							w.vramGB = info.VRAMMiB / 1024.0
						}
						w.vmAcquiredAt = w.now().UTC()
						w.vmAcquiredAtEstimated = false
						w.earlyLossCleared = false
						w.standbyPermanentBlocked = false
						w.standbyRotateSyncFails = 0
						w.standbyRotateSyncFailAt = ""
						w.standbyNextRetryAt = time.Time{}
						w.setActiveAccount(pair.Account)
						w.setColabSession(w.Cfg.Session)
						if multiAccount || !pair.Account.IsDefault() {
							w.logf("VM acquired (%s %s)", acctDebug, assignDesc)
						} else {
							w.logf("VM acquired (gpu=%q)", pair.GPU.Name)
						}
						seqWon = true
						seqWinnerGPU = pair.GPU.Name
						break
					}
					lastErr = detail
					w.logf("rejecting mismatched VM (%s %s: %s); releasing and retrying...", acctDebug, assignDesc, detail)
					_ = acctClient.StopSession(ctx, w.Cfg.Session)
					recordMismatch(pair, attempt, detail, info)
					continue
				}
				if res.ExitCode == -1 && ctx.Err() == nil {
					// Clean up any late-arriving assignment if colab new timed out locally.
					_ = acctClient.StopSession(ctx, w.Cfg.Session)
				}
				off, quota, capErr, fallbackNew, pErr := classifyNewFailure(pair, res, snapByName[pair.Account.Name], len(allPairs))
				if pErr != nil {
					seqPermErr = pErr
					break
				}
				if off {
					sawLocalOffline = true
					break
				}
				if quota {
					sawQuotaFailure = true
				}
				if capErr {
					sawCapacityFailure = true
				}
				if fallbackNew {
					unlockedFallback = true
				}
			}
			releaseAccountLocks()
			if seqWon {
				return seqWinnerGPU, false, false, nil
			}
			if seqPermErr != nil {
				return "", false, false, seqPermErr
			}
		}

		if sawLocalOffline {
			if !w.sleep(ctx, 30*time.Second) {
				return "", false, false, ctx.Err()
			}
			// Ensure next iteration triggers the `attempt > 1` SessionExists re-check even if attempt was 1!
			if maxAttempts > 0 && attempt == 1 {
				maxAttempts++
			}
			continue
		}

		if maxAttempts > 0 && attempt >= maxAttempts {
			break
		}

		// If a High-RAM HTTP 412 just unlocked a standard-shape fallback, try it immediately without waiting.
		if unlockedFallback {
			w.logf("retrying immediately with standard shape fallback...")
			continue
		}

		if !notifiedWaiting {
			notifiedWaiting = true
			title := "Waiting for Colab GPU Capacity"
			if sawQuotaFailure && !sawCapacityFailure {
				title = "Waiting for Colab GPU Quota"
			}
			w.notify(
				title,
				fmt.Sprintf("Could not acquire %q yet (%s). Retrying automatically...", w.Cfg.GPU, truncate(lastErr, 240)),
				notify.LevelWarning,
			)
		}

		roundElapsed := w.now().Sub(roundStart)
		waitSec := computeAcquireWaitSec(baseWait, attempt, roundElapsed)
		if sawQuotaFailure && !sawCapacityFailure {
			w.logf("quota reached (%s); waiting %ds before re-checking active assignments...", truncate(lastErr, 200), waitSec)
		} else if roundElapsed >= 5*time.Second {
			w.logf("no capacity available yet (round took %s); waiting %ds before retry...", roundElapsed.Round(time.Second), waitSec)
		} else {
			w.logf("no capacity available yet; waiting %ds before retry...", waitSec)
		}
		if !w.sleep(ctx, time.Duration(waitSec)*time.Second) {
			return "", false, false, ctx.Err()
		}
	}

	return "", false, false, fmt.Errorf("exhausted %d VM acquisition attempts; last error: %s", maxAttempts, lastErr)
}

func (w *Watchdog) recordStateLastError(msg string) {
	if w.Store == nil || strings.TrimSpace(msg) == "" {
		return
	}
	st, err := w.Store.LoadState()
	if err != nil || st == nil {
		return
	}
	st.LastError = truncate(msg, 500)
	_ = w.Store.SaveState(st)
}

func formatMaxAttempts(max int) string {
	if max <= 0 {
		return "/∞"
	}
	return fmt.Sprintf("/%d", max)
}

func formatBytesShort(n int64) string {
	if n <= 0 {
		return "0B"
	}
	const (
		kib = 1024
		mib = 1024 * kib
	)
	if n >= mib {
		return fmt.Sprintf("%.1fMiB", float64(n)/float64(mib))
	}
	if n >= kib {
		return fmt.Sprintf("%.1fKiB", float64(n)/float64(kib))
	}
	return fmt.Sprintf("%dB", n)
}

func isRetryableBootstrapWorkerError(st *colab.BootstrapOpStatus) bool {
	if st == nil {
		return false
	}
	lower := strings.ToLower(st.Error + " " + st.Detail)
	if strings.Contains(lower, "tmux session 'job' is already running") ||
		strings.Contains(lower, "rclone config missing") ||
		strings.Contains(lower, "drive config missing") ||
		strings.Contains(lower, "missing client_id") ||
		strings.Contains(lower, "invalid_grant") ||
		strings.Contains(lower, "oauth refresh failed") ||
		strings.Contains(lower, "token has been expired or revoked") {
		return false
	}
	for _, marker := range []string{
		"exited unexpectedly",
		"failed to initialize",
		"operation state missing or superseded",
		"curl:",
		"could not resolve host",
		"connection timed out",
		"operation timed out",
		"temporary failure",
		"tls handshake",
		"unexpected eof",
		"connection reset",
	} {
		if strings.Contains(lower, marker) {
			return true
		}
	}
	return false
}

func (w *Watchdog) recordBootstrapProgress(phase, detail string, diskTotal, diskUsed, diskFree float64) {
	if w.Store == nil {
		return
	}
	st, err := w.Store.LoadState()
	if err != nil || st == nil {
		return
	}
	st.Status = "bootstrapping"
	st.VMState = "bootstrapping"
	st.Account = w.Cfg.Account
	st.ColabSession = w.Cfg.ColabSession
	if w.gpuName != "" {
		st.GPUName = w.gpuName
		st.VRAMGB = w.vramGB
	}
	st.BootstrapPhase = phase
	st.BootstrapDetail = truncate(detail, 240)
	st.LastHeartbeatAt = w.now().Format(time.RFC3339)
	if diskTotal > 0 {
		st.DiskTotalGB = diskTotal
		st.DiskUsedGB = diskUsed
		st.DiskFreeGB = diskFree
	}
	_ = w.Store.SaveState(st)
}

// isZeroRateRcloneStatsLine reports whether a log tail line is an rclone periodic --stats line
// showing zero transfer rate (0 B/s). Hung rclone transfers still print a 0 B/s stats line every
// 10s, so log_bytes/mtime growth from these lines alone must NOT reset the bootstrap stall timer.
func isZeroRateRcloneStatsLine(tail string) bool {
	lower := strings.ToLower(strings.TrimSpace(tail))
	if !strings.Contains(lower, "transferred:") {
		return false
	}
	return strings.Contains(lower, ", 0 b/s") || strings.Contains(lower, " 0 b/s") || strings.Contains(lower, "0 / 0,")
}

// extractRcloneTransferredPrefix returns the normalized "transferred: X / Y" portion of an
// rclone --stats-one-line string (ignoring elapsed seconds / ETA so identical transferred bytes
// across ticks don't look like forward progress).
func extractRcloneTransferredPrefix(tail string) string {
	lower := strings.ToLower(tail)
	idx := strings.Index(lower, "transferred:")
	if idx < 0 {
		return ""
	}
	rest := strings.TrimSpace(lower[idx:])
	if comma := strings.IndexByte(rest, ','); comma >= 0 {
		rest = strings.TrimSpace(rest[:comma])
	}
	return rest
}

func bootstrapProgressAdvanced(prev, cur *colab.BootstrapOpStatus) bool {
	if prev == nil || cur == nil {
		return true
	}
	if cur.Phase != prev.Phase {
		return true
	}
	// Process-group CPU/IO activity (Linux /proc): catches quiet but active work such as
	// `uv pip install -q`, wheel compilation, apt-get -qq, or tar extraction.
	isRclonePhase := cur.Phase == "drive_restore" || cur.Phase == "unpack_code"
	if isRclonePhase {
		// In rclone phases, ignore tiny 50-byte log writes from 0 B/s stats lines; require
		// meaningful I/O (>=64 KiB) or actual transferred-byte advancement.
		if cur.ProcIOBytes >= prev.ProcIOBytes+65536 {
			return true
		}
		if isZeroRateRcloneStatsLine(cur.LogTail) {
			prevXfer := extractRcloneTransferredPrefix(prev.LogTail)
			curXfer := extractRcloneTransferredPrefix(cur.LogTail)
			return prevXfer != "" && curXfer != "" && curXfer != prevXfer
		}
	} else {
		if cur.ProcCPUTicks >= prev.ProcCPUTicks+5 || cur.ProcIOBytes >= prev.ProcIOBytes+4096 {
			return true
		}
	}
	return cur.LogBytes > prev.LogBytes ||
		cur.LogMtimeNS > prev.LogMtimeNS ||
		(cur.LogTail != "" && cur.LogTail != prev.LogTail)
}

func (w *Watchdog) runDetachedBootstrapWithRecovery(ctx context.Context, opts colab.BootstrapOptions) error {
	overallSec := w.Cfg.BootstrapTimeoutSec
	if overallSec <= 0 {
		overallSec = config.DefaultBootstrapTimeout
	}
	overallTimeout := time.Duration(overallSec) * time.Second
	overallDeadline := w.now().Add(overallTimeout)

	var stallTimeout time.Duration
	if !w.Cfg.BootstrapStallTimeoutDisabled {
		stallSec := w.Cfg.BootstrapStallTimeoutSec
		if stallSec <= 0 {
			stallSec = config.DefaultBootstrapStallTimeout
		}
		stallTimeout = time.Duration(stallSec) * time.Second
	}

	pollInterval := w.BootstrapPollInterval
	if pollInterval <= 0 {
		pollInterval = 10 * time.Second
	}

	client := w.activeClient()
	session := w.colabSession()
	const maxAttempts = 3

	tryRestartKernel := func(kctx context.Context, reason string) {
		kr, ok := client.(colab.KernelRestarter)
		if !ok {
			return
		}
		w.logf("Jupyter kernel unresponsive %s on live VM %q; restarting kernel (detached/tmux processes untouched)...", reason, session)
		kRes := kr.RestartKernel(kctx, session)
		if !kRes.OK() {
			w.logf("WARN: colab restart-kernel failed (exit %d): %s", kRes.ExitCode, truncate(summarizeCmdError(kRes, nil, 180), 180))
		}
	}

	// killRemoteBootstrap terminates a stalled/timed-out remote bootstrap worker cleanly and
	// inspects its post-kill state: if the worker actually finished launching this run's tmux
	// job right as the kill fired (H1 race), returns alreadyLaunched=true so we succeed instead
	// of stranding a live job without a watchdog!
	killRemoteBootstrap := func(kctx context.Context, opID string) (alreadyLaunched bool) {
		kRes := client.ExecPython(kctx, session, colab.BuildKillBootstrapOpPython(opID, w.Cfg.Workdir), 30)
		kr, parseErr := colab.ParseBootstrapKillResult(kRes.Stdout)
		if kRes.OK() && parseErr == nil {
			sameOp := kr.OpID == "" || kr.OpID == opID
			sameRun := kr.LaunchedRunID != "" && kr.LaunchedRunID == w.Cfg.RunID
			if (sameOp && kr.Phase == "done") || (kr.JobAlive && kr.Restored && sameRun) {
				w.setVMMarkers(kr.Restored, kr.SetupDone)
				w.logf("remote detached bootstrap finished launching job (run_id=%s) right as kill/timeout fired — treating as success!", w.Cfg.RunID)
				return true
			}
			return false
		}
		if kctx.Err() == nil && (colab.IsTransientExecError(kRes, parseErr) || colab.IsExecTimeoutError(kRes, parseErr)) {
			tryRestartKernel(kctx, "while stopping stalled bootstrap worker")
		}
		return false
	}

	bestEffortCleanup := func(opID string) (alreadyLaunched bool) {
		cleanCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 15*time.Second)
		defer cancel()
		return killRemoteBootstrap(cleanCtx, opID)
	}

	var lastErr error
	for attempt := 1; attempt <= maxAttempts; attempt++ {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if !w.now().Before(overallDeadline) {
			if lastErr != nil {
				return fmt.Errorf("bootstrap timed out after %s: %w", overallTimeout, lastErr)
			}
			return fmt.Errorf("bootstrap timed out after %s", overallTimeout)
		}

		opID := config.NewRunID()
		attemptOpts := opts
		attemptOpts.OpID = opID
		attemptOpts.KillPrevOp = attempt > 1
		startScript := colab.BuildStartBootstrapOpPython(w.Cfg, attemptOpts)

		var status *colab.BootstrapOpStatus
		var startErr error
		lastStartOffline := false
		sawAmbiguousStart := false
		for try := 1; try <= 3; try++ {
			res := client.ExecPython(ctx, session, startScript, 45)
			st, parseErr := colab.ParseBootstrapOpStatus(res.Stdout)
			if res.OK() && parseErr == nil {
				status = st
				startErr = nil
				lastStartOffline = false
				break
			}
			_ = w.Store.SaveLastErrorLog(
				fmt.Sprintf("bootstrap start (attempt %d/%d, try %d/3)", attempt, maxAttempts, try),
				res.ExitCode, res.Stdout, res.Stderr, firstNonNilErr(res.Err, parseErr),
			)
			if ctx.Err() != nil {
				return ctx.Err()
			}
			lastStartOffline = colab.IsLocalNetworkError(res, parseErr)
			retryableStart := colab.IsTransientExecError(res, parseErr) || colab.IsExecTimeoutError(res, parseErr)
			if retryableStart && !lastStartOffline {
				sawAmbiguousStart = true
			}
			errDetail := summarizeCmdError(res, parseErr, 400)
			startErr = fmt.Errorf("bootstrap start failed (exit %d): %s (full output: %s)", res.ExitCode, errDetail, w.Store.LastErrorLogPath)
			if try < 3 && retryableStart {
				w.logf("transient error starting detached bootstrap (attempt %d/%d, try %d/3): %s; retrying...",
					attempt, maxAttempts, try, truncate(errDetail, 180))
				if try == 2 && !lastStartOffline {
					exists, uncertain := client.SessionExists(ctx, session)
					if !exists && !uncertain {
						return fmt.Errorf("Colab VM session %q is no longer active during bootstrap start: %w: %w", session, startErr, errVMVanished)
					}
					if exists {
						tryRestartKernel(ctx, "during bootstrap start")
						if !w.sleep(ctx, 3*time.Second) {
							return ctx.Err()
						}
						continue
					}
				}
				if !w.sleep(ctx, 2*time.Second) {
					return ctx.Err()
				}
				continue
			}
			break
		}
		if status == nil {
			if lastStartOffline {
				if exists, uncertain := client.SessionExists(ctx, session); !exists && !uncertain {
					return fmt.Errorf("Colab VM session %q is no longer active during bootstrap start: %w: %w", session, startErr, errVMVanished)
				}
				return fmt.Errorf("%v: %w", startErr, errLocalNetworkOffline)
			}
			if sawAmbiguousStart {
				if bestEffortCleanup(opID) {
					return nil
				}
			}
			return startErr
		}

		// M1: If the VM already had a live bootstrap worker for this exact run_id, adopt its opID cleanly.
		if status.OpID != "" && status.OpID != opID {
			if status.RunID != "" && status.RunID == w.Cfg.RunID {
				w.logf("adopted already-running detached bootstrap op %s (phase=%s, run_id=%s) on VM %q",
					status.OpID, status.Phase, status.RunID, session)
				opID = status.OpID
			} else {
				return fmt.Errorf("remote bootstrap returned unexpected op_id %q (want %q)", status.OpID, opID)
			}
		}
		pollScript := colab.BuildPollBootstrapOpPython(opID, w.Cfg.Workdir)

		attemptStart := w.now()
		lastProgressSnap := *status
		lastProgressAt := attemptStart
		lastLoggedPhase := ""
		lastLogPrintAt := time.Time{}
		lastOfflineLogAt := time.Time{}
		lastLockBusyLogAt := time.Time{}
		pollFailStartedAt := time.Time{}
		lastPollOK := true
		consecutivePollFailures := 0
		consecutiveOfflinePolls := 0
		kernelRestartedOnPoll := false
		sawOfflinePoll := false

		reportProgress := func(st *colab.BootstrapOpStatus) {
			detail := st.Detail
			if st.LogTail != "" {
				detail = st.LogTail
			}
			w.recordBootstrapProgress(st.Phase, detail, st.DiskTotalGB, st.DiskUsedGB, st.DiskFreeGB)
			now := w.now()
			if st.Phase != lastLoggedPhase || now.Sub(lastLogPrintAt) >= 30*time.Second {
				lastLoggedPhase = st.Phase
				lastLogPrintAt = now
				elapsed := now.Sub(attemptStart).Round(time.Second)
				if elapsed < 0 {
					elapsed = 0
				}
				w.logf("[bootstrap] phase=%s elapsed=%s log=%s | %s",
					st.Phase, elapsed, formatBytesShort(st.LogBytes), dashEmpty(truncate(detail, 140)))
			}
		}

		reportProgress(status)

		retrySameVM := false
		for {
			if status.Phase == "done" {
				w.setVMMarkers(status.Restored, status.SetupDone)
				elapsed := w.now().Sub(attemptStart).Round(time.Second)
				if elapsed < 0 {
					elapsed = 0
				}
				w.logf("[bootstrap] complete (warm_reuse=%v, restored=%v, setup_ran=%v, elapsed=%s)",
					status.WarmReuse, status.Restored, status.SetupRan, elapsed)
				if status.LogExcerpt != "" {
					for _, line := range strings.Split(strings.TrimSpace(status.LogExcerpt), "\n") {
						trimmed := strings.TrimSpace(line)
						if strings.HasPrefix(trimmed, "[bootstrap]") {
							w.logf("remote: %s", trimmed)
						}
					}
				} else if status.LogTail != "" {
					w.logf("remote: %s", status.LogTail)
				}
				return nil
			}
			if status.Phase == "error" || status.Phase == "killed" {
				// H1 defense-in-depth: if job is already running for this exact run_id, succeed!
				if status.JobAlive && status.Restored && status.LaunchedRunID != "" && status.LaunchedRunID == w.Cfg.RunID {
					w.setVMMarkers(status.Restored, status.SetupDone)
					w.logf("[bootstrap] tmux job is already live for run_id=%s; continuing cleanly.", w.Cfg.RunID)
					return nil
				}
				errMsg := status.Error
				if errMsg == "" {
					errMsg = fmt.Sprintf("remote bootstrap failed (phase=%s, rc=%d)", status.Phase, status.ExitCode)
				}
				_ = w.Store.SaveLastErrorLog(
					fmt.Sprintf("bootstrap worker (attempt %d/%d)", attempt, maxAttempts),
					status.ExitCode, status.LogExcerpt, errMsg, nil,
				)
				lastErr = fmt.Errorf("bootstrap failed (exit %d): %s (full output: %s)", status.ExitCode, truncate(errMsg, 400), w.Store.LastErrorLogPath)
				if attempt < maxAttempts && isRetryableBootstrapWorkerError(status) {
					w.logf("WARN: detached bootstrap worker failed transiently (%s); retrying cleanly on same VM (attempt %d/%d)...",
						truncate(errMsg, 180), attempt+1, maxAttempts)
					retrySameVM = true
					break
				}
				return lastErr
			}

			now := w.now()
			if !now.Before(overallDeadline) {
				if sawOfflinePoll {
					return fmt.Errorf("local network offline while polling bootstrap (last phase=%s): %w", status.Phase, errLocalNetworkOffline)
				}
				w.logf("WARN: bootstrap reached overall timeout (%s) in phase=%q (log=%s); terminating remote bootstrap worker...",
					overallTimeout, status.Phase, formatBytesShort(status.LogBytes))
				if bestEffortCleanup(opID) {
					return nil
				}
				_ = w.Store.SaveLastErrorLog(
					fmt.Sprintf("bootstrap timeout (attempt %d/%d)", attempt, maxAttempts),
					-1, status.LogExcerpt, fmt.Sprintf("timed out after %s in phase=%s tail=%q", overallTimeout, status.Phase, status.LogTail), context.DeadlineExceeded,
				)
				return fmt.Errorf("bootstrap timed out after %s (last phase=%s, log=%s, last_line=%q; full output: %s)",
					overallTimeout, status.Phase, formatBytesShort(status.LogBytes), truncate(status.LogTail, 140), w.Store.LastErrorLogPath)
			}

			// M2: Only evaluate stall detection after a successful poll (never while kernel polls are failing).
			if stallTimeout > 0 && lastPollOK && now.Sub(lastProgressAt) >= stallTimeout {
				stalledFor := now.Sub(lastProgressAt).Round(time.Second)
				w.logf("WARN: bootstrap stalled in phase=%q for %s with no progress (log=%s, last_line=%q) — killing stalled worker (attempt %d/%d)...",
					status.Phase, stalledFor, formatBytesShort(status.LogBytes), truncate(status.LogTail, 140), attempt, maxAttempts)
				if killRemoteBootstrap(ctx, opID) {
					return nil
				}
				_ = w.Store.SaveLastErrorLog(
					fmt.Sprintf("bootstrap stall (attempt %d/%d)", attempt, maxAttempts),
					-1, status.LogExcerpt, fmt.Sprintf("stalled in phase=%s for %s (log=%d bytes, last_line=%q)", status.Phase, stalledFor, status.LogBytes, status.LogTail), nil,
				)
				lastErr = fmt.Errorf("bootstrap stalled in phase=%q for %s with no progress (log=%s, last_line=%q; full output: %s)",
					status.Phase, stalledFor, formatBytesShort(status.LogBytes), truncate(status.LogTail, 140), w.Store.LastErrorLogPath)
				if attempt < maxAttempts {
					w.logf("retrying bootstrap cleanly on same VM %q (attempt %d/%d)...", session, attempt+1, maxAttempts)
					retrySameVM = true
					break
				}
				return lastErr
			}

			if !w.sleep(ctx, pollInterval) {
				return ctx.Err()
			}

			res := client.ExecPython(ctx, session, pollScript, 30)
			st, parseErr := colab.ParseBootstrapOpStatus(res.Stdout)
			if !res.OK() || parseErr != nil {
				_ = w.Store.SaveLastErrorLog(
					fmt.Sprintf("bootstrap poll (attempt %d/%d)", attempt, maxAttempts),
					res.ExitCode, res.Stdout, res.Stderr, firstNonNilErr(res.Err, parseErr),
				)
				if ctx.Err() != nil {
					return ctx.Err()
				}
				errDetail := summarizeCmdError(res, parseErr, 300)
				// L5: Local exec.lock contention from another colab-runner CLI call must NEVER
				// count toward remote failure limits or trigger a Jupyter kernel restart.
				if errors.Is(res.Err, colab.ErrExecLockBusy) {
					lastPollOK = false
					if pollFailStartedAt.IsZero() {
						pollFailStartedAt = w.now()
					}
					if lastLockBusyLogAt.IsZero() || w.now().Sub(lastLockBusyLogAt) >= 30*time.Second {
						lastLockBusyLogAt = w.now()
						w.logf("local exec.lock busy while polling detached bootstrap; retrying shortly...")
					}
					continue
				}
				if colab.IsLocalNetworkError(res, parseErr) {
					sawOfflinePoll = true
					lastPollOK = false
					consecutiveOfflinePolls++
					if pollFailStartedAt.IsZero() {
						pollFailStartedAt = w.now()
					}
					// Cross-check the Colab API every 3 offline polls so a reclaimed VM's dead
					// runtime proxy (NewConnectionError / DNS failure on the VM host) is detected
					// as vanished instead of spinning until overallDeadline.
					if consecutiveOfflinePolls >= 3 && consecutiveOfflinePolls%3 == 0 {
						exists, uncertain := client.SessionExists(ctx, session)
						if !exists && !uncertain {
							return fmt.Errorf("Colab VM session %q is no longer active during bootstrap (last phase=%s): %s: %w",
								session, status.Phase, errDetail, errVMVanished)
						}
					}
					if lastOfflineLogAt.IsZero() || w.now().Sub(lastOfflineLogAt) >= 5*time.Minute {
						lastOfflineLogAt = w.now()
						w.logf("local network/DNS offline while polling detached bootstrap (%s); waiting for connectivity (VM left intact)...", truncate(errDetail, 160))
					}
					continue
				}
				sawOfflinePoll = false
				consecutiveOfflinePolls = 0
				lastPollOK = false
				if pollFailStartedAt.IsZero() {
					pollFailStartedAt = w.now()
				}
				consecutivePollFailures++
				w.logf("bootstrap poll failed (%d/8): %s", consecutivePollFailures, truncate(errDetail, 180))
				if consecutivePollFailures >= 3 {
					exists, uncertain := client.SessionExists(ctx, session)
					if !exists && !uncertain {
						return fmt.Errorf("Colab VM session %q is no longer active during bootstrap (last phase=%s): %s: %w",
							session, status.Phase, errDetail, errVMVanished)
					}
					if uncertain {
						sawOfflinePoll = true
						consecutivePollFailures = 0
						continue
					}
					if exists && consecutivePollFailures == 4 && !kernelRestartedOnPoll {
						kernelRestartedOnPoll = true
						tryRestartKernel(ctx, "while polling detached bootstrap")
					}
				}
				if consecutivePollFailures >= 8 {
					if bestEffortCleanup(opID) {
						return nil
					}
					return fmt.Errorf("lost contact polling detached bootstrap after %d consecutive failures (last phase=%s): %s",
						consecutivePollFailures, status.Phase, errDetail)
				}
				continue
			}

			// Verify returned op_id matches the op we are polling.
			if st.OpID != "" && st.OpID != opID {
				st.Phase = "error"
				st.Error = fmt.Sprintf("remote bootstrap operation state missing or superseded (got %s, want %s)", st.OpID, opID)
				st.ExitCode = 1
			}

			// M2: Exclude downtime spent on failed/offline/lock-busy polls from the stall clock.
			nowPoll := w.now()
			if !pollFailStartedAt.IsZero() {
				if downtime := nowPoll.Sub(pollFailStartedAt); downtime > 0 {
					lastProgressAt = lastProgressAt.Add(downtime)
				}
				pollFailStartedAt = time.Time{}
			}
			lastPollOK = true
			sawOfflinePoll = false
			consecutivePollFailures = 0
			consecutiveOfflinePolls = 0

			if bootstrapProgressAdvanced(&lastProgressSnap, st) {
				lastProgressSnap = *st
				lastProgressAt = nowPoll
			}
			status = st
			reportProgress(status)
		}

		if !retrySameVM {
			break
		}
		if !w.sleep(ctx, 2*time.Second) {
			return ctx.Err()
		}
	}

	if lastErr != nil {
		return lastErr
	}
	return fmt.Errorf("bootstrap failed after %d attempts", maxAttempts)
}

// ProvisionAndLaunch creates a fresh VM (or reuses an active VM safely),
// uploads rclone.conf, restores the workdir (or preserves it on warm reuse),
// runs smart --setup, and starts tmux sessions `sync` and `job`.
func (w *Watchdog) ProvisionAndLaunch(ctx context.Context, forceNew bool) error {
	if !w.Cfg.NoDriveSync && len(w.CandidateAccounts) <= 1 && strings.TrimSpace(w.Cfg.RcloneConfig) != "" {
		if err := colab.ValidateDriveConfig(w.Cfg.RcloneConfig, w.Cfg.Remote); err != nil {
			return err
		}
	}
	w.reattachedToRunningJob = false
	exists, uncertain := w.findActiveColabSession(ctx)
	if uncertain {
		return errLocalNetworkOffline
	}
	if forceNew && exists {
		// Before destroying an active GPU VM, verify it hasn't recovered with a healthy live job!
		reatt, warmOK, checkErr := w.tryReattachExistingVM(ctx)
		if errors.Is(checkErr, errLocalNetworkOffline) {
			return errLocalNetworkOffline
		}
		if reatt {
			w.logf("existing VM session %s recovered with live tmux job — reattaching instead of destroying VM!", w.colabSession())
			return nil
		}
		if warmOK {
			w.logf("existing VM session %s is healthy — reusing warm VM instead of destroying it", w.colabSession())
			forceNew = false
		} else {
			w.logf("cleaning up stale session %s before reprovision", w.colabSession())
			_ = w.activeClient().StopSession(ctx, w.colabSession())
			exists = false
			w.gpuName = ""
			w.vramGB = 0
			w.rcloneUploaded = false
			w.rcloneUploadedHash = ""
			w.clearVMMarkers()
		}
	}

	preStartLosses := 0
	handlePreStartVMLoss := func(causeErr error, stage string, uncertainVanish bool, acquiredFresh bool) error {
		preStartLosses++
		acct := w.Cfg.EffectiveAccount()
		if uncertainVanish {
			// Best-effort cleanup in case the session still exists behind an uncertain check.
			_ = w.activeClient().StopSession(ctx, w.colabSession())
		}
		// Only record an early-preemption capacity streak when this VM was freshly
		// acquired, lived <5m, or was an adopted unbootstrapped VM (restored.ok missing).
		// Older warm VMs (e.g. a 12h runtime reclaimed during --retry-nonzero / crash relaunch)
		// still re-acquire cleanly without falsely penalizing sibling sessions on the account.
		isEarlyLoss := acquiredFresh ||
			(!w.vmAcquiredAt.IsZero() && !w.vmAcquiredAtEstimated && w.now().Sub(w.vmAcquiredAt) < 5*time.Minute) ||
			(w.lastKnownRestored != nil && !*w.lastKnownRestored)

		if isEarlyLoss {
			ageLabel := "unbootstrapped adopted VM"
			if !w.vmAcquiredAt.IsZero() {
				lived := w.now().Sub(w.vmAcquiredAt).Round(time.Second)
				if lived < 0 {
					lived = 0
				}
				ageLabel = fmt.Sprintf("lived %s", lived)
			}
			ps, cooldown := colab.RecordAccountEarlyLoss(w.accountLockRoot(), acct, w.now(), fmt.Sprintf("VM lost during %s before job start", stage))
			w.earlyLossCount = ps.ConsecutiveLosses
			if w.Cfg.AcquireRetries > 0 && preStartLosses >= w.Cfg.AcquireRetries {
				return fmt.Errorf("VM lost before job start (%d/%d pre-start losses, streak=%d on account=%q): %w",
					preStartLosses, w.Cfg.AcquireRetries, ps.ConsecutiveLosses, acct, causeErr)
			}
			msg := fmt.Sprintf("VM lost during %s before job started (%s on account=%q colab_session=%q; Colab capacity crunch streak=%d) — backing off %s and enforcing single-racer mode on account %q before re-acquiring...",
				stage, ageLabel, acct, w.colabSession(), ps.ConsecutiveLosses, cooldown.Round(time.Second), acct)
			w.logf("WARN: %s", msg)
			w.recordStateLastError(msg)
			w.notify("Colab Capacity Crunch — Early Pre-Start VM Loss", msg, notify.LevelWarning)
			if !w.sleep(ctx, cooldown) {
				return ctx.Err()
			}
			w.markSleptPreemptCooldown(acct, ps.CooldownUntil)
		} else {
			if w.Cfg.AcquireRetries > 0 && preStartLosses >= w.Cfg.AcquireRetries {
				return fmt.Errorf("VM lost before job start (%d/%d pre-start losses on account=%q): %w",
					preStartLosses, w.Cfg.AcquireRetries, acct, causeErr)
			}
			msg := fmt.Sprintf("existing/warm VM lost during %s before job started (account=%q colab_session=%q) — re-acquiring a fresh VM...",
				stage, acct, w.colabSession())
			w.logf("WARN: %s", msg)
			w.recordStateLastError(msg)
			if !w.sleep(ctx, 5*time.Second) {
				return ctx.Err()
			}
		}

		exists = false
		w.ReplaceExistingOnAttach = false
		w.setColabSession("")
		w.gpuName = ""
		w.vramGB = 0
		w.rcloneUploaded = false
		w.rcloneUploadedHash = ""
		w.clearVMMarkers()
		w.vmAcquiredAt = time.Time{}
		w.vmAcquiredAtEstimated = false
		return nil
	}

	for {
		warmReuse := false
		acquiredFresh := false
		if !exists {
			w.rcloneUploaded = false
			w.rcloneUploadedHash = ""
			w.clearVMMarkers()
			_, reatt, reusedExisting, err := w.acquireVM(ctx)
			if err != nil {
				return err
			}
			if reatt {
				return nil
			}
			if reusedExisting {
				warmReuse = true
			} else {
				acquiredFresh = true
			}
		} else {
			w.logf("reusing active VM session %s", w.colabSession())
			if err := w.verifyLiveVMRequirements(ctx, w.Cfg.GPU, w.Cfg.MinVRAMGB); err != nil {
				if errors.Is(err, context.Canceled) || ctx.Err() != nil {
					return err
				}
				if errors.Is(err, errLocalNetworkOffline) || errors.Is(err, colab.ErrExecLockBusy) {
					return err
				}
				// If GPU inspection failed because the adopted VM itself already vanished
				// (NOT a verified GPU/VRAM mismatch!), treat as pre-start VM loss instead
				// of falsely aborting with "refusing to tear down live VM without --reprovision".
				if w.gpuName == "" && w.vramGB == 0 {
					vanished, uncertainVanish := w.vmVanishedBeforeJobStart(ctx, err)
					if vanished {
						if retryErr := handlePreStartVMLoss(err, "GPU verification", uncertainVanish, false); retryErr != nil {
							return retryErr
						}
						continue
					}
					if uncertainVanish {
						return fmt.Errorf("%w: %w", err, errLocalNetworkOffline)
					}
				}
				if !w.Cfg.Reprovision {
					return fmt.Errorf("%w; refusing to tear down live VM without --reprovision", err)
				}
				w.logf("live VM does not meet requirements (%v) and --reprovision set; syncing and replacing VM...", err)
				_, _ = RunDetachedStopOp(ctx, w.activeClient(), w.colabSession(), colab.StopOpOptions{
					Kind:         "stop",
					Workdir:      w.Cfg.Workdir,
					StopJob:      true,
					StopSyncLoop: true,
					DoSync:       !w.Cfg.NoDriveSync,
					KillPrevOp:   true,
				}, 30*time.Minute, w.sleep, nil)
				_ = w.activeClient().StopSession(ctx, w.colabSession())
				w.setColabSession("")
				w.gpuName = ""
				w.vramGB = 0
				w.rcloneUploaded = false
				w.rcloneUploadedHash = ""
				w.clearVMMarkers()
				_, reatt, reusedExisting, acqErr := w.acquireVM(ctx)
				if acqErr != nil {
					return acqErr
				}
				if reatt {
					return nil
				}
				if reusedExisting {
					warmReuse = true
				} else {
					acquiredFresh = true
				}
			} else {
				warmReuse = true
				if w.ReplaceExistingOnAttach {
					w.logf("stopping any active remote tmux job on reused VM before launch...")
					if _, stopErr := RunDetachedStopOp(ctx, w.activeClient(), w.colabSession(), colab.StopOpOptions{
						Kind:         "stop",
						Workdir:      w.Cfg.Workdir,
						StopJob:      true,
						StopSyncLoop: false,
						DoSync:       !w.ReplaceNoSyncOnAttach && !w.Cfg.NoDriveSync,
						Force:        w.ReplaceForceOnAttach,
						KillPrevOp:   true,
					}, 30*time.Minute, w.sleep, nil); stopErr != nil {
						w.logf("WARN: stop-job before attach failed: %v", stopErr)
					}
					w.ReplaceExistingOnAttach = false
				}
			}
		}

		if seedErr := w.ensureCodeSeededForActiveRemote(ctx); seedErr != nil {
			if errors.Is(seedErr, context.Canceled) || ctx.Err() != nil {
				return seedErr
			}
			if errors.Is(seedErr, errLocalNetworkOffline) || errors.Is(seedErr, colab.ErrExecLockBusy) {
				return seedErr
			}
			vanished, uncertainVanish := w.vmVanishedBeforeJobStart(ctx, seedErr)
			if vanished {
				if retryErr := handlePreStartVMLoss(seedErr, "code archive seed", uncertainVanish, acquiredFresh); retryErr != nil {
					return retryErr
				}
				continue
			}
			if uncertainVanish {
				return fmt.Errorf("%w: %w", seedErr, errLocalNetworkOffline)
			}
			return &bootstrapFailedVMAliveError{err: seedErr, warmReuse: warmReuse, needsSeed: true}
		}
		bootErr := w.bootstrapAndStartJob(ctx, warmReuse, true)
		if bootErr == nil {
			return nil
		}
		if errors.Is(bootErr, context.Canceled) || ctx.Err() != nil {
			return bootErr
		}
		// M3: Never classify a local offline / DNS outage as VM preemption or call StopSession on a live VM!
		if errors.Is(bootErr, errLocalNetworkOffline) || errors.Is(bootErr, colab.ErrExecLockBusy) {
			return bootErr
		}
		// Any VM (freshly acquired OR adopted) that disappears during upload/bootstrap before the
		// job starts recovers by re-acquiring instead of failing fatally and terminating supervision!
		vanished, uncertainVanish := w.vmVanishedBeforeJobStart(ctx, bootErr)
		if vanished {
			if retryErr := handlePreStartVMLoss(bootErr, "bootstrap", uncertainVanish, acquiredFresh); retryErr != nil {
				return retryErr
			}
			continue
		}
		// When SessionExists is uncertain (e.g. Colab API 5xx), treat as retryable
		// rather than returning a terminal error that deletes the supervisor unit.
		if uncertainVanish {
			return fmt.Errorf("%w: %w", bootErr, errLocalNetworkOffline)
		}
		return &bootstrapFailedVMAliveError{err: bootErr, warmReuse: warmReuse, needsSeed: false}
	}
}

func (w *Watchdog) markSleptPreemptCooldown(accountName, cooldownUntil string) {
	if cooldownUntil == "" {
		return
	}
	if w.earlyPreemptSlept == nil {
		w.earlyPreemptSlept = make(map[string]string)
	}
	w.earlyPreemptSlept[accountName] = cooldownUntil
}

// vmVanishedBeforeJobStart checks whether a GPU-check/upload/bootstrap failure on an assigned
// or adopted VM was caused by Colab reclaiming the VM before the job started (as opposed to a
// user --setup failure or local config error). Never classifies a definitively live VM as vanished.
func (w *Watchdog) vmVanishedBeforeJobStart(ctx context.Context, bootErr error) (vanished bool, uncertain bool) {
	if bootErr == nil || errors.Is(bootErr, errLocalNetworkOffline) {
		return false, false
	}
	if errors.Is(bootErr, errVMVanished) {
		return true, false
	}
	lower := strings.ToLower(bootErr.Error())
	if strings.Contains(lower, "rclone config not found at ") ||
		strings.Contains(lower, "drive config not found at ") ||
		strings.Contains(lower, "drive config missing") ||
		strings.Contains(lower, "missing client_id") ||
		isDriveAuthError(bootErr) {
		return false, false
	}
	exists, unc := w.activeClient().SessionExists(ctx, w.colabSession())
	if !unc {
		return !exists, false
	}
	// Only fall back to error-text heuristic when SessionExists itself was uncertain.
	if colab.IsDefinitiveSessionLost(bootErr.Error()) || strings.Contains(lower, "404 not found") {
		return true, true
	}
	return false, true
}

func (w *Watchdog) classifyUploadError(ctx context.Context, label string, up colab.CmdResult) error {
	if errors.Is(up.Err, colab.ErrExecLockBusy) {
		return fmt.Errorf("%s failed: %w", label, colab.ErrExecLockBusy)
	}
	if colab.IsLocalNetworkError(up, up.Err) {
		// Cross-check the Colab API so a dead runtime proxy on a reclaimed VM is classified
		// as vanished rather than local offline.
		if exists, uncertain := w.activeClient().SessionExists(ctx, w.colabSession()); !exists && !uncertain {
			return fmt.Errorf("%s failed (exit %d): %s: %w", label, up.ExitCode, summarizeCmdError(up, nil, 400), errVMVanished)
		}
		return fmt.Errorf("%s failed (exit %d): %s: %w", label, up.ExitCode, summarizeCmdError(up, nil, 400), errLocalNetworkOffline)
	}
	errLogPath := ""
	if w.Store != nil {
		errLogPath = w.Store.LastErrorLogPath
	}
	return fmt.Errorf("%s failed (exit %d): %s (full output: %s)", label, up.ExitCode, summarizeCmdError(up, nil, 400), errLogPath)
}

func isDriveConfigMissingErr(err error) bool {
	if err == nil {
		return false
	}
	lower := strings.ToLower(err.Error())
	return strings.Contains(lower, "drive config missing") || strings.Contains(lower, "rclone config missing")
}

func isDriveAuthError(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, colab.ErrDriveAuthExpired) {
		return true
	}
	lower := strings.ToLower(err.Error())
	for _, marker := range []string{
		"invalid_grant",
		"token has been expired or revoked",
		"token has been revoked",
		"oauth refresh failed",
		"oauth access token expired",
		"invalid_client",
		"unauthorized_client",
		"deleted_client",
		"couldn't fetch token",
		"failed to refresh token",
		"drive config missing",
		"drive config not found at ",
		"rclone config missing",
		"rclone config not found at ",
		"invalid oauth token json",
		"missing client_id",
		"could not determine client id",
	} {
		if strings.Contains(lower, marker) {
			return true
		}
	}
	return strings.Contains(lower, "drive api") && strings.Contains(lower, "http 401")
}

func hashFileSHA256(path string) (string, error) {
	if strings.TrimSpace(path) == "" {
		return "", os.ErrNotExist
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:]), nil
}

func (w *Watchdog) driveAuthCheckInterval() time.Duration {
	if w.DriveAuthCheckInterval > 0 {
		return w.DriveAuthCheckInterval
	}
	return 30 * time.Minute
}

func (w *Watchdog) driveConfPollInterval() time.Duration {
	if w.DriveConfPollInterval > 0 {
		return w.DriveConfPollInterval
	}
	return 30 * time.Second
}

func (w *Watchdog) checkDriveOAuthHealth(ctx context.Context, confPath, remoteSpec string) error {
	if w.DriveAuthCheckFn != nil {
		return w.DriveAuthCheckFn(ctx, confPath, remoteSpec)
	}
	return colab.CheckDriveOAuthHealth(ctx, confPath, remoteSpec)
}

func (w *Watchdog) shouldHoldOnBootstrapFailure() bool {
	return w.Cfg.IdleTimeoutSec > 0 || w.Cfg.KeepOnExit
}

func (w *Watchdog) clearBootstrapFailedHold() {
	w.bootstrapHold = false
	w.bootstrapHoldWarmReuse = false
	w.bootstrapHoldNeedsSeed = false
	w.bootstrapHoldAuthErr = false
	w.bootstrapHoldConfHash = ""
	w.bootstrapHoldNextConfCheck = time.Time{}
	w.bootstrapHoldErr = ""
}

func isTransientBootstrapRetryError(err error) bool {
	if err == nil {
		return false
	}
	return errors.Is(err, errLocalNetworkOffline) || errors.Is(err, colab.ErrExecLockBusy)
}

func (w *Watchdog) enterBootstrapFailedHold(ctx context.Context, st *config.SessionState, bfErr *bootstrapFailedVMAliveError, notifyUser bool) {
	w.cleanupStandby(ctx, st, "entering bootstrap_failed warm hold")
	now := w.now()
	w.bootstrapHold = true
	w.bootstrapHoldWarmReuse = bfErr.warmReuse
	w.bootstrapHoldNeedsSeed = bfErr.needsSeed
	w.bootstrapHoldErr = bfErr.Error()
	w.bootstrapHoldAuthErr = isDriveAuthError(bfErr)

	// Baseline against the exact local Drive config hash that failed (preferring the hash
	// uploaded to the VM so an update made mid-bootstrap is detected immediately on the next tick).
	if w.rcloneUploadedHash != "" && w.rcloneUploadedHash != unknownDriveConfHash {
		w.bootstrapHoldConfHash = w.rcloneUploadedHash
	} else {
		w.bootstrapHoldConfHash, _ = hashFileSHA256(w.Cfg.RcloneConfig)
	}
	w.bootstrapHoldNextConfCheck = now.Add(w.driveConfPollInterval())

	w.idleSince = now
	keepCapped := false
	if w.Cfg.IdleTimeoutSec > 0 {
		w.idleExpiresAt = now.Add(time.Duration(w.Cfg.IdleTimeoutSec) * time.Second)
		st.IdleTimeoutSec = w.Cfg.IdleTimeoutSec
		st.IdleExpiresAt = w.idleExpiresAt.UTC().Format(time.RFC3339)
	} else if w.Cfg.KeepOnExit && w.Cfg.AllowLongIdle {
		// --keep with explicit --allow-long-idle: hold warm with heartbeats indefinitely until user acts.
		w.idleExpiresAt = time.Time{}
		st.IdleTimeoutSec = 0
		st.IdleExpiresAt = ""
	} else {
		// Cap heartbeat hold at DefaultCancelIdleSec (15m) for bare --keep (without --allow-long-idle)
		// or defensive fallback so a forgotten VM cannot bill forever.
		ttl := config.DefaultCancelIdleSec
		w.idleExpiresAt = now.Add(time.Duration(ttl) * time.Second)
		st.IdleTimeoutSec = ttl
		st.IdleExpiresAt = w.idleExpiresAt.UTC().Format(time.RFC3339)
		keepCapped = w.Cfg.KeepOnExit
	}
	st.Account = w.Cfg.Account
	st.ColabSession = w.Cfg.ColabSession
	st.GPUName = w.gpuName
	st.VRAMGB = w.vramGB
	if acq := w.vmAcquiredAtRFC3339(); acq != "" {
		st.VMAcquiredAt = acq
	}
	st.NeedsDeltaRestore = w.pendingCutoverDeltaRestore
	st.Status = "bootstrap_failed"
	st.VMState = "idle"
	st.BootstrapPhase = "error"
	st.BootstrapDetail = truncate(bfErr.Error(), 240)
	st.LastError = truncate(bfErr.Error(), 500)
	st.IdleSince = now.UTC().Format(time.RFC3339)
	st.LastHeartbeatAt = now.Format(time.RFC3339)
	st.CurrentJob = nil
	w.refreshQueueMeta(st)
	w.refreshCURate(ctx, st)
	_ = w.Store.SaveState(st)

	holdDesc := "indefinitely (--keep --allow-long-idle)"
	if !w.idleExpiresAt.IsZero() {
		holdDesc = fmt.Sprintf("for %s (expires %s)", config.FormatDurationSec(st.IdleTimeoutSec), w.idleExpiresAt.Format("15:04:05"))
		if keepCapped {
			holdDesc += " [capped under --keep without --allow-long-idle; extend with `colab-runner hold`]"
		}
	}
	remoteName := colab.DriveRemoteName(w.Cfg.Remote)
	if !notifyUser {
		w.logf("reattached to live %s VM in bootstrap_failed warm hold %s (auto_retry_auth=%v, last_error=%s)",
			dashEmpty(st.GPUName), holdDesc, w.bootstrapHoldAuthErr && !w.Cfg.NoDriveSync, truncate(bfErr.Error(), 200))
		return
	}
	if w.bootstrapHoldAuthErr && !w.Cfg.NoDriveSync {
		w.logf("ERROR: bootstrap failed due to Drive OAuth/config error (%s) — keeping live %s VM warm with heartbeats %s (watching %s every %s for fresh credentials to auto-retry; or run `colab-runner replace -s %s ...`)",
			truncate(bfErr.Error(), 240), dashEmpty(st.GPUName), holdDesc, w.Cfg.RcloneConfig, w.driveConfPollInterval().Round(time.Second), w.Cfg.Session)
		w.notify(
			"Drive OAuth Expired — Holding Live VM Warm",
			fmt.Sprintf("Session %q acquired %s but bootstrap failed: %s\nHolding VM warm with heartbeats %s.\nRun `rclone config reconnect %s:` — colab-runner will auto-upload fresh credentials and retry bootstrap on this same VM (or run `colab-runner replace -s %s ...`).",
				w.Cfg.Session, dashEmpty(st.GPUName), truncate(bfErr.Error(), 220), holdDesc, remoteName, w.Cfg.Session),
			notify.LevelError,
		)
	} else {
		w.logf("ERROR: bootstrap failed (%s) — keeping live %s VM warm with heartbeats %s (fix and run `colab-runner replace -s %s ...`, or `colab-runner stop -s %s` to release)",
			truncate(bfErr.Error(), 240), dashEmpty(st.GPUName), holdDesc, w.Cfg.Session, w.Cfg.Session)
		w.notify(
			"Bootstrap Failed — Holding Live VM Warm",
			fmt.Sprintf("Session %q acquired %s but bootstrap failed: %s\nHolding VM warm with heartbeats %s.\nInspect via `colab-runner ssh -s %s` or run `colab-runner replace -s %s ...` on the same VM.",
				w.Cfg.Session, dashEmpty(st.GPUName), truncate(bfErr.Error(), 220), holdDesc, w.Cfg.Session, w.Cfg.Session),
			notify.LevelError,
		)
	}
}

func (w *Watchdog) maybeCheckDriveAuthDuringAcquire(ctx context.Context, accounts []*config.AccountProfile) {
	if w.Cfg.NoDriveSync {
		return
	}
	now := w.now()
	interval := w.driveAuthCheckInterval()

	type confPair struct {
		confPath   string
		remoteSpec string
	}
	var pairs []confPair
	seen := make(map[string]bool)
	addPair := func(confPath, remSpec string) {
		if strings.TrimSpace(confPath) == "" {
			confPath = w.Cfg.RcloneConfig
		}
		confPath = config.ExpandPath(confPath)
		if strings.TrimSpace(remSpec) == "" {
			remSpec = w.Cfg.Remote
		}
		if confPath == "" {
			return
		}
		key := confPath + "\x00" + colab.DriveRemoteName(remSpec)
		if seen[key] {
			return
		}
		seen[key] = true
		pairs = append(pairs, confPair{confPath: confPath, remoteSpec: remSpec})
	}

	if len(accounts) > 0 {
		for _, acct := range accounts {
			if acct == nil {
				continue
			}
			cPath := w.Cfg.RcloneConfig
			if !w.Cfg.RcloneConfigExplicit && strings.TrimSpace(acct.RcloneConfig) != "" {
				cPath = acct.RcloneConfig
			}
			rSpec := w.Cfg.Remote
			if !w.Cfg.RemoteExplicit && strings.TrimSpace(acct.RemotePrefix) != "" {
				rSpec = strings.TrimRight(strings.TrimSpace(acct.RemotePrefix), "/") + "/" + w.Cfg.Session
			}
			addPair(cPath, rSpec)
		}
	} else {
		addPair(w.Cfg.RcloneConfig, w.Cfg.Remote)
	}
	if len(pairs) == 0 {
		return
	}

	dueByInterval := w.acquireDriveAuthLastCheck.IsZero() || now.Sub(w.acquireDriveAuthLastCheck) >= interval
	// Also re-check early if a previously broken rclone.conf was updated by the user.
	changedWhileBroken := false
	if !dueByInterval && len(w.acquireDriveAuthBroken) > 0 {
		for _, p := range pairs {
			key := p.confPath + "\x00" + colab.DriveRemoteName(p.remoteSpec)
			if _, broken := w.acquireDriveAuthBroken[key]; broken {
				if curHash, err := hashFileSHA256(p.confPath); err == nil && curHash != "" && curHash != w.acquireDriveAuthBrokenHash[key] {
					changedWhileBroken = true
					break
				}
			}
		}
	}
	if !dueByInterval && !changedWhileBroken {
		return
	}

	if dueByInterval {
		w.acquireDriveAuthLastCheck = now
	}
	if w.acquireDriveAuthBroken == nil {
		w.acquireDriveAuthBroken = make(map[string]time.Time)
	}
	if w.acquireDriveAuthBrokenHash == nil {
		w.acquireDriveAuthBrokenHash = make(map[string]string)
	}

	const reminderInterval = 2 * time.Hour
	for _, p := range pairs {
		remoteName := colab.DriveRemoteName(p.remoteSpec)
		key := p.confPath + "\x00" + remoteName
		err := w.checkDriveOAuthHealth(ctx, p.confPath, p.remoteSpec)
		if err == nil {
			if _, wasBroken := w.acquireDriveAuthBroken[key]; wasBroken {
				delete(w.acquireDriveAuthBroken, key)
				delete(w.acquireDriveAuthBrokenHash, key)
				w.logf("proactive Drive OAuth health check RECOVERED for remote %q (%s) — ready for VM bootstrap", remoteName, p.confPath)
				w.notify("Drive OAuth Restored", fmt.Sprintf("Session %q: Drive OAuth token for remote %q is healthy again; acquisition continues.", w.Cfg.Session, remoteName), notify.LevelInfo)
			}
			continue
		}

		var authErr *colab.DriveAuthError
		if errors.As(err, &authErr) && !authErr.Permanent {
			// Transient network/5xx/429 blip during health check — do not fire false auth alerts.
			continue
		}

		curHash, _ := hashFileSHA256(p.confPath)
		w.acquireDriveAuthBrokenHash[key] = curHash
		lastNotified, alreadyBroken := w.acquireDriveAuthBroken[key]
		w.logf("WARN: proactive Drive OAuth health check failed while waiting for GPU (%s, remote=%q): %v", p.confPath, remoteName, err)
		if !alreadyBroken || now.Sub(lastNotified) >= reminderInterval {
			w.acquireDriveAuthBroken[key] = now
			w.notify(
				"Drive OAuth Token Expired (During GPU Wait)",
				fmt.Sprintf("Session %q is still waiting for a GPU, but Drive OAuth for remote %q failed: %s\nRun `rclone config reconnect %s:` now so bootstrap succeeds immediately once a GPU is acquired.",
					w.Cfg.Session, remoteName, truncate(err.Error(), 220), remoteName),
				notify.LevelWarning,
			)
		}
	}
}

func (w *Watchdog) maybeRetryBootstrapFromRefreshedDriveConf(ctx context.Context, st *config.SessionState) (recovered bool, vmDied bool) {
	if !w.bootstrapHold || !w.bootstrapHoldAuthErr || w.Cfg.NoDriveSync || w.networkOffline {
		return false, false
	}
	now := w.now()
	if !w.bootstrapHoldNextConfCheck.IsZero() && now.Before(w.bootstrapHoldNextConfCheck) {
		return false, false
	}
	w.bootstrapHoldNextConfCheck = now.Add(w.driveConfPollInterval())

	curHash, err := hashFileSHA256(w.Cfg.RcloneConfig)
	if err != nil || curHash == "" || curHash == w.bootstrapHoldConfHash {
		return false, false
	}

	if valErr := colab.ValidateDriveConfig(w.Cfg.RcloneConfig, w.Cfg.Remote); valErr != nil {
		// Record non-empty invalid file hash so we don't log the exact same error every 30s;
		// leave empty (0-byte) files unrecorded in case an editor is mid-save.
		if fi, statErr := os.Stat(w.Cfg.RcloneConfig); statErr == nil && fi.Size() > 0 {
			w.bootstrapHoldConfHash = curHash
		}
		w.logf("local Drive config %s changed, but validation still fails (%v); continuing warm VM hold", w.Cfg.RcloneConfig, valErr)
		return false, false
	}

	if healthErr := w.checkDriveOAuthHealth(ctx, w.Cfg.RcloneConfig, w.Cfg.Remote); healthErr != nil {
		var authErr *colab.DriveAuthError
		if errors.As(healthErr, &authErr) && !authErr.Permanent {
			// Transient network/429/5xx error while verifying refreshed config: keep old hash so we retry next tick.
			w.logf("local Drive config %s changed, but OAuth health check hit transient error (%v); will re-check in %s",
				w.Cfg.RcloneConfig, healthErr, w.driveConfPollInterval().Round(time.Second))
			return false, false
		}
		// Still permanently failing for this exact file content — record hash to avoid hammering Google every 30s.
		w.bootstrapHoldConfHash = curHash
		w.logf("local Drive config %s changed, but OAuth refresh for remote %q is still failing (%v); continuing warm VM hold",
			w.Cfg.RcloneConfig, colab.DriveRemoteName(w.Cfg.Remote), healthErr)
		return false, false
	}

	prevConfHash := w.bootstrapHoldConfHash
	w.bootstrapHoldConfHash = curHash
	w.logf("detected refreshed local Drive credentials (%s); re-uploading and automatically retrying bootstrap on live warm %s VM...",
		w.Cfg.RcloneConfig, dashEmpty(st.GPUName))

	handleRetryErr := func(stage string, retryErr error) (bool, bool) {
		if isTransientBootstrapRetryError(retryErr) {
			// Keep watcher enabled & roll back hash so we automatically retry once offline/lock clears!
			w.bootstrapHoldConfHash = prevConfHash
			w.bootstrapHoldAuthErr = true
			if errors.Is(retryErr, errLocalNetworkOffline) {
				w.markNetworkOffline(st, retryErr.Error())
			} else {
				w.logf("auto-retry %s hit transient error (%v); will retry on next poll", stage, retryErr)
			}
			return false, false
		}
		vanished, uncertain := w.vmVanishedBeforeJobStart(ctx, retryErr)
		if uncertain {
			w.bootstrapHoldConfHash = prevConfHash
			w.bootstrapHoldAuthErr = true
			w.markNetworkOffline(st, retryErr.Error())
			return false, false
		}
		if vanished {
			w.logf("held VM vanished during auto-retry %s: %v", stage, retryErr)
			return false, true
		}
		w.logf("auto-retry %s failed on live warm VM: %v — continuing warm VM hold", stage, retryErr)
		w.bootstrapHoldErr = retryErr.Error()
		w.bootstrapHoldAuthErr = isDriveAuthError(retryErr)
		st.Status = "bootstrap_failed"
		st.VMState = "idle"
		st.BootstrapPhase = "error"
		st.BootstrapDetail = truncate(retryErr.Error(), 240)
		st.LastError = truncate(retryErr.Error(), 500)
		_ = w.Store.SaveState(st)
		w.notify(
			"Auto-Retry Bootstrap Failed — Still Holding VM Warm",
			fmt.Sprintf("Session %q detected refreshed Drive credentials and retried on %s, but %s failed: %s\nContinuing warm VM hold.",
				w.Cfg.Session, dashEmpty(st.GPUName), stage, truncate(retryErr.Error(), 220)),
			notify.LevelError,
		)
		return false, false
	}

	if w.bootstrapHoldNeedsSeed || (!w.Cfg.NoDriveSync && w.hasNewCode && w.localArchivePath != "" && w.seededRemote != w.Cfg.Remote) {
		if seedErr := w.ensureCodeSeededForActiveRemote(ctx); seedErr != nil {
			return handleRetryErr("code archive seed", seedErr)
		}
		w.bootstrapHoldNeedsSeed = false
	}

	// Force re-upload of fresh local Drive config on retry.
	if bootErr := w.bootstrapAndStartJob(ctx, w.bootstrapHoldWarmReuse, true); bootErr != nil {
		return handleRetryErr("bootstrap", bootErr)
	}

	w.clearBootstrapFailedHold()
	w.idleSince = time.Time{}
	w.idleExpiresAt = time.Time{}
	w.lowDiskNotified = false
	st.Account = w.Cfg.Account
	st.ColabSession = w.Cfg.ColabSession
	st.GPUName = w.gpuName
	st.VRAMGB = w.vramGB
	st.NeedsDeltaRestore = false
	w.startNewJobRecord(st, fmt.Sprintf("job-%03d", w.jobSeq), w.Cfg.JobName)
	st.LastHeartbeatAt = w.now().Format(time.RFC3339)
	w.refreshCURate(ctx, st)
	w.refreshQueueMeta(st)
	_ = w.Store.SaveState(st)
	w.logf("auto-recovery succeeded on same live %s VM (run_id=%s, log=%s)", dashEmpty(st.GPUName), w.Cfg.RunID, st.CurrentJob.LogFile)
	w.notify(
		"Recovered on Same Live VM — Job Started",
		fmt.Sprintf("Session %q detected fresh Drive credentials and started %s on the held warm %s VM without reprovisioning.",
			w.Cfg.Session, st.CurrentJob.ID, dashEmpty(st.GPUName)),
		notify.LevelSuccess,
	)
	return true, false
}

func (w *Watchdog) bootstrapAndStartJob(ctx context.Context, warmReuse bool, uploadRclone bool) error {
	forceDelta := warmReuse && w.pendingCutoverDeltaRestore && !w.Cfg.NoDriveSync
	err := w.bootstrapAndStartJobWithOptions(ctx, warmReuse, uploadRclone, forceDelta)
	if err == nil && (forceDelta || !warmReuse) {
		w.pendingCutoverDeltaRestore = false
	}
	return err
}

func (w *Watchdog) bootstrapAndStartJobWithOptions(ctx context.Context, warmReuse bool, uploadRclone bool, forceDriveRestore bool) error {
	rcloneUploaded := false
	if !w.Cfg.NoDriveSync {
		if err := colab.ValidateDriveConfig(w.Cfg.RcloneConfig, w.Cfg.Remote); err != nil {
			return err
		}
		curConfHash, _ := hashFileSHA256(w.Cfg.RcloneConfig)
		confChanged := curConfHash != "" && w.rcloneUploadedHash != "" && curConfHash != w.rcloneUploadedHash
		if uploadRclone || !w.rcloneUploaded || confChanged {
			if confChanged && !uploadRclone && w.rcloneUploaded {
				w.logf("local Drive credentials changed; uploading refreshed Drive config to VM...")
			} else {
				w.logf("uploading Drive credentials...")
			}
			up := w.activeClient().Upload(ctx, w.colabSession(), w.Cfg.RcloneConfig, "/content/.colab_runner_drive.conf")
			if !up.OK() {
				_ = w.Store.SaveLastErrorLog("upload drive.conf", up.ExitCode, up.Stdout, up.Stderr, up.Err)
				return w.classifyUploadError(ctx, "upload drive.conf", up)
			}
			rcloneUploaded = true
			w.rcloneUploaded = true
			w.rcloneUploadedHash = curConfHash
		}
	}

	if w.Cfg.NoDriveSync && w.localArchivePath != "" && w.hasNewCode {
		w.logf("uploading code archive directly to VM...")
		upCode := w.activeClient().Upload(ctx, w.colabSession(), w.localArchivePath, "/content/.colab_runner_code.tar.gz")
		if !upCode.OK() {
			_ = w.Store.SaveLastErrorLog("upload code archive", upCode.ExitCode, upCode.Stdout, upCode.Stderr, upCode.Err)
			return w.classifyUploadError(ctx, "upload code archive", upCode)
		}
	}

	if w.jobSeq <= 0 {
		w.jobSeq = 1
	}
	jobLogFile := config.FormatJobLogName(w.jobSeq)

	effectiveWarm := warmReuse
	effectiveRerunSetup := w.Cfg.RerunSetup
	if effectiveWarm {
		if !forceDriveRestore && w.lastKnownRestored != nil && !*w.lastKnownRestored {
			w.logf("adopted VM is missing restore marker (.colab-runner/restored.ok); running full bootstrap & Drive restore")
			effectiveWarm = false
		}
		if w.Cfg.Setup != "" && !effectiveRerunSetup && w.lastKnownSetupDone != nil && !*w.lastKnownSetupDone {
			w.logf("adopted VM is missing setup marker (/tmp/colab_runner_setup.sha256); forcing rerun_setup=true")
			effectiveRerunSetup = true
		}
	}

	if effectiveWarm {
		setupMode := fmt.Sprintf("%v", effectiveRerunSetup)
		if w.Cfg.Setup != "" && !effectiveRerunSetup && w.lastKnownSetupDone == nil {
			setupMode = "auto"
		}
		w.logf("launching job %s on warm VM (new_code=%v, rerun_setup=%s, log=%s)...", w.Cfg.RunID, w.hasNewCode, setupMode, jobLogFile)
	} else {
		w.logf("bootstrapping VM, restoring workdir (%s), and launching tmux job (log=%s)...", w.Cfg.Remote, jobLogFile)
	}

	opts := colab.BootstrapOptions{
		RcloneConfUploaded: rcloneUploaded,
		WarmReuse:          effectiveWarm,
		HasNewCode:         w.hasNewCode,
		RerunSetup:         effectiveRerunSetup,
		ForceDriveRestore:  forceDriveRestore && !w.Cfg.NoDriveSync,
		JobLogFile:         jobLogFile,
	}
	err := w.runDetachedBootstrapWithRecovery(ctx, opts)
	if err != nil && !w.Cfg.NoDriveSync && isDriveConfigMissingErr(err) {
		w.rcloneUploaded = false
		w.rcloneUploadedHash = ""
		if !rcloneUploaded {
			w.logf("remote VM is missing Drive credentials; uploading Drive config and retrying bootstrap...")
			curConfHash, _ := hashFileSHA256(w.Cfg.RcloneConfig)
			up := w.activeClient().Upload(ctx, w.colabSession(), w.Cfg.RcloneConfig, "/content/.colab_runner_drive.conf")
			if !up.OK() {
				_ = w.Store.SaveLastErrorLog("upload drive.conf", up.ExitCode, up.Stdout, up.Stderr, up.Err)
				return w.classifyUploadError(ctx, "upload drive.conf", up)
			}
			w.rcloneUploaded = true
			w.rcloneUploadedHash = curConfHash
			opts.RcloneConfUploaded = true
			return w.runDetachedBootstrapWithRecovery(ctx, opts)
		}
	}
	return err
}

func (w *Watchdog) refreshQueueMeta(st *config.SessionState) {
	if q, err := w.Store.LoadQueue(); err == nil && q != nil {
		st.QueueLen = len(q.Jobs)
		st.QueuePaused = q.Paused
		st.QueuePauseReason = q.PauseReason
	}
}

func (w *Watchdog) refreshCURate(ctx context.Context, st *config.SessionState) {
	u := w.activeClient().UsageRaw(ctx)
	if rate := colab.ParseUsageRate(u.Stdout); rate != "" {
		st.CURate = rate
	}
}

func archiveJob(st *config.SessionState, status string, exitCode *int, finishedAt string) {
	if st.CurrentJob == nil {
		return
	}
	rec := *st.CurrentJob
	rec.Status = status
	rec.ExitCode = exitCode
	rec.FinishedAt = finishedAt
	st.LastJob = &rec
	st.JobHistory = append(st.JobHistory, rec)
	if len(st.JobHistory) > maxJobHistory {
		st.JobHistory = st.JobHistory[len(st.JobHistory)-maxJobHistory:]
	}
	st.CurrentJob = nil
}

func (w *Watchdog) startNewJobRecord(st *config.SessionState, jobID, jobName string) {
	logFile := config.FormatJobLogName(w.jobSeq)
	if jobID == "" {
		jobID = fmt.Sprintf("job-%03d", w.jobSeq)
	}
	st.JobSeq = w.jobSeq
	st.RunID = w.Cfg.RunID
	st.Status = "running"
	st.VMState = "running"
	st.BootstrapPhase = ""
	st.BootstrapDetail = ""
	st.IdleSince = ""
	st.IdleExpiresAt = ""
	st.LastError = ""
	st.CurrentJob = &config.JobRecord{
		ID:        jobID,
		Seq:       w.jobSeq,
		Name:      jobName,
		RunID:     w.Cfg.RunID,
		Cmd:       w.Cfg.Cmd,
		LogFile:   logFile,
		Status:    "running",
		StartedAt: w.now().UTC().Format(time.RFC3339),
	}
}

func (w *Watchdog) enterIdle(ctx context.Context, st *config.SessionState, reason string) {
	ttl := w.Cfg.IdleTimeoutSec
	if ttl <= 0 {
		ttl = config.DefaultCancelIdleSec
	}
	now := w.now()
	w.idleSince = now
	w.idleExpiresAt = now.Add(time.Duration(ttl) * time.Second)
	st.Status = "idle"
	st.VMState = "idle"
	st.BootstrapPhase = ""
	st.BootstrapDetail = ""
	st.IdleTimeoutSec = ttl
	st.IdleSince = now.UTC().Format(time.RFC3339)
	st.IdleExpiresAt = w.idleExpiresAt.UTC().Format(time.RFC3339)
	w.refreshQueueMeta(st)
	w.refreshCURate(ctx, st)
	_ = w.Store.SaveState(st)
	w.logf("entering warm idle hold for %s (expires %s, gpu=%s, rate=%s) — %s",
		config.FormatDurationSec(ttl), w.idleExpiresAt.Format("15:04:05"), dashEmpty(st.GPUName), dashEmpty(st.CURate), reason)
}

func (w *Watchdog) prepareJobConfigAndArchive(ctx context.Context, job *config.JobSpec, st *config.SessionState) (string, error) {
	newRunID := config.NewRunID()
	w.jobSeq++
	w.Cfg.RunID = newRunID
	w.Cfg.Cmd = job.Cmd
	w.Cfg.JobName = job.Name
	if job.NoSetup {
		w.Cfg.Setup = ""
	} else if job.Setup != "" {
		w.Cfg.Setup = job.Setup
	}
	w.Cfg.RerunSetup = job.RerunSetup
	if job.RetryNonZero != nil {
		w.Cfg.RetryNonZero = *job.RetryNonZero
	}
	if job.ContinueOnError != nil {
		w.Cfg.ContinueOnError = *job.ContinueOnError
	}
	if job.IdleTimeoutSec != nil {
		w.Cfg.IdleTimeoutSec = *job.IdleTimeoutSec
		w.Cfg.AllowLongIdle = job.AllowLongIdle
		if st != nil {
			st.IdleTimeoutSec = *job.IdleTimeoutSec
		}
	}
	if job.PreAcquireAfterSec != nil {
		w.Cfg.PreAcquireAfterSec = *job.PreAcquireAfterSec
		w.standbyPermanentBlocked = false
		w.standbyRotateSyncFails = 0
		w.standbyRotateSyncFailAt = ""
		w.standbyNextRetryAt = time.Time{}
		if *job.PreAcquireAfterSec <= 0 && (st == nil || st.PendingTransition == nil) && w.standby != nil {
			w.cleanupStandby(ctx, st, "pre-acquire disabled on replace")
		}
	}
	if job.PreAcquireCutover != "" {
		w.Cfg.PreAcquireCutover = job.PreAcquireCutover
	}
	if job.RotateGraceSec != nil && *job.RotateGraceSec > 0 {
		w.Cfg.RotateGraceSec = *job.RotateGraceSec
	}
	// Apply per-job excludes on top of session baseline excludes (never bleeds into subsequent jobs).
	if len(w.Cfg.BaseExcludes) == 0 {
		w.Cfg.BaseExcludes = append([]string(nil), w.Cfg.Excludes...)
	}
	w.Cfg.Excludes = config.MergeUniqueExcludes(w.Cfg.BaseExcludes, job.Excludes)

	// Apply per-job --no-drive-sync override (reverting to session baseline on subsequent jobs).
	if w.Cfg.BaseNoDriveSync == nil {
		v := w.Cfg.NoDriveSync
		w.Cfg.BaseNoDriveSync = &v
	}
	if job.NoDriveSync != nil {
		w.Cfg.NoDriveSync = *job.NoDriveSync
	} else {
		w.Cfg.NoDriveSync = *w.Cfg.BaseNoDriveSync
	}

	if job.LocalDir != "" {
		w.Cfg.LocalDir = job.LocalDir
		w.Cfg.GitRepo = ""
		w.Cfg.GitRef = ""
		w.Cfg.GitCommit = ""
	} else if job.GitRepo != "" {
		w.Cfg.GitRepo = job.GitRepo
		w.Cfg.GitRef = job.GitRef
		w.Cfg.GitCommit = job.GitCommit
		w.Cfg.LocalDir = ""
	}
	_ = w.Store.SaveConfig(w.Cfg)

	// Upload staged code archive if provided for this job.
	w.hasNewCode = false
	if job.ArchivePath != "" {
		w.hasNewCode = true
		latestArchive := filepath.Join(w.Store.Dir, "code.tar.gz")
		if err := copyFile(job.ArchivePath, latestArchive); err == nil {
			w.localArchivePath = latestArchive
		} else {
			w.localArchivePath = job.ArchivePath
		}
		if !w.Cfg.NoDriveSync {
			if err := w.uploadArchiveToDrive(ctx, w.localArchivePath); err != nil {
				return "", err
			}
		}
		if job.ArchivePath != latestArchive {
			_ = os.Remove(job.ArchivePath)
		}
	}
	return newRunID, nil
}

func (w *Watchdog) launchJobOnWarmVM(ctx context.Context, job *config.JobSpec, st *config.SessionState, stopExisting bool, noSyncBeforeStop bool) error {
	if job == nil || strings.TrimSpace(job.Cmd) == "" {
		return fmt.Errorf("job command is required")
	}

	// Validate GPU/VRAM BEFORE touching any running job so an incompatible request is non-destructive.
	if err := w.verifyLiveVMRequirements(ctx, job.GPU, job.MinVRAMGB); err != nil {
		return err
	}
	if w.gpuName != "" {
		st.GPUName = w.gpuName
		st.VRAMGB = w.vramGB
	}

	if stopExisting {
		w.logf("gracefully stopping current remote job (%s) before switching to %s...", st.RunID, jobLabel(job))
		doSync := !noSyncBeforeStop && !w.Cfg.NoDriveSync
		if _, err := RunDetachedStopOp(ctx, w.activeClient(), w.colabSession(), colab.StopOpOptions{
			Kind:         "stop",
			Workdir:      w.Cfg.Workdir,
			StopJob:      true,
			StopSyncLoop: false,
			DoSync:       doSync,
		}, 30*time.Minute, w.sleep, nil); err != nil {
			return fmt.Errorf("failed to stop running remote job: %w", err)
		}
		archiveJob(st, "replaced", nil, w.now().UTC().Format(time.RFC3339))
	}

	newRunID, err := w.prepareJobConfigAndArchive(ctx, job, st)
	if err != nil {
		if w.bootstrapHold {
			w.bootstrapHoldErr = err.Error()
			if !isTransientBootstrapRetryError(err) {
				w.bootstrapHoldAuthErr = isDriveAuthError(err)
			}
			st.Status = "bootstrap_failed"
			st.VMState = "idle"
			st.BootstrapPhase = "error"
			st.BootstrapDetail = truncate(err.Error(), 240)
			st.LastError = truncate(err.Error(), 500)
			_ = w.Store.SaveState(st)
		}
		return err
	}
	if job.ArchivePath == "" && w.bootstrapHoldNeedsSeed && !w.Cfg.NoDriveSync && w.localArchivePath != "" {
		if err := w.ensureCodeSeededForActiveRemote(ctx); err != nil {
			w.bootstrapHoldErr = err.Error()
			if !isTransientBootstrapRetryError(err) {
				w.bootstrapHoldAuthErr = isDriveAuthError(err)
			}
			st.Status = "bootstrap_failed"
			st.VMState = "idle"
			st.BootstrapPhase = "error"
			st.BootstrapDetail = truncate(err.Error(), 240)
			st.LastError = truncate(err.Error(), 500)
			_ = w.Store.SaveState(st)
			return err
		}
		w.bootstrapHoldNeedsSeed = false
	}

	if err := w.bootstrapAndStartJob(ctx, true, false); err != nil {
		if w.bootstrapHold {
			w.bootstrapHoldErr = err.Error()
			if !isTransientBootstrapRetryError(err) {
				w.bootstrapHoldAuthErr = isDriveAuthError(err)
				if w.rcloneUploadedHash != "" && w.rcloneUploadedHash != unknownDriveConfHash {
					w.bootstrapHoldConfHash = w.rcloneUploadedHash
				}
			}
			st.Status = "bootstrap_failed"
			st.VMState = "idle"
			st.BootstrapPhase = "error"
			st.BootstrapDetail = truncate(err.Error(), 240)
		} else {
			st.BootstrapPhase = ""
			st.BootstrapDetail = ""
		}
		st.LastError = err.Error()
		_ = w.Store.SaveState(st)
		return err
	}

	w.clearBootstrapFailedHold()
	w.idleSince = time.Time{}
	w.idleExpiresAt = time.Time{}
	w.lowDiskNotified = false
	st.NeedsDeltaRestore = false
	w.startNewJobRecord(st, job.ID, job.Name)
	w.refreshQueueMeta(st)
	st.LastHeartbeatAt = w.now().Format(time.RFC3339)
	_ = w.Store.SaveState(st)
	w.logf("started %s on warm VM (run_id=%s, log=%s)", jobLabel(job), newRunID, st.CurrentJob.LogFile)
	w.notify("Job Started (Reused VM)", fmt.Sprintf("Session %q running %s on warm VM (%s).", w.Cfg.Session, jobLabel(job), dashEmpty(st.GPUName)), notify.LevelInfo)
	return nil
}

func (w *Watchdog) tryPopAndLaunchQueued(ctx context.Context, st *config.SessionState) (bool, error) {
	nextJob, q, err := w.Store.PopNextJob()
	if err != nil {
		return false, err
	}
	if q != nil {
		st.QueueLen = len(q.Jobs)
		st.QueuePaused = q.Paused
		st.QueuePauseReason = q.PauseReason
	}
	if nextJob == nil {
		return false, nil
	}
	w.logf("dequeued next job %s (%d remaining in queue)", jobLabel(nextJob), st.QueueLen)
	if err := w.launchJobOnWarmVM(ctx, nextJob, st, false, false); err != nil {
		return false, err
	}
	return true, nil
}

func currentJobID(st *config.SessionState) string {
	if st != nil && st.CurrentJob != nil {
		return st.CurrentJob.ID
	}
	return ""
}

func (w *Watchdog) supersedePendingTransition(st *config.SessionState, newAction config.ControlAction, newCmdID string, newArchivePath string) {
	if st.PendingTransition == nil {
		return
	}
	old := st.PendingTransition
	if old.CommandID != "" {
		_ = w.Store.WriteAck(&config.ControlAck{
			ID:      old.CommandID,
			OK:      false,
			Error:   fmt.Sprintf("superseded by newer %s request (%s)", newAction, newCmdID),
			VMState: st.VMState,
		})
	}
	if old.TargetJob != nil && old.TargetJob.ArchivePath != "" && old.TargetJob.ArchivePath != newArchivePath {
		_ = os.Remove(old.TargetJob.ArchivePath)
	}
	st.PendingTransition = nil
}

func (w *Watchdog) beginPendingTransition(ctx context.Context, st *config.SessionState, tr *config.PendingTransition) {
	if tr.OpID == "" {
		tr.OpID = config.NewRunID()
	}
	if tr.GraceSec <= 0 {
		tr.GraceSec = config.DefaultGraceTimeoutSec
	}
	if tr.StartedAt == "" {
		tr.StartedAt = w.now().UTC().Format(time.RFC3339)
	}
	switch tr.Action {
	case config.ActionReplace:
		st.VMState = "replacing"
		st.Status = "replacing"
	case config.ActionRotate:
		st.VMState = "rotating"
		st.Status = "rotating"
	default:
		st.VMState = "cancelling"
		st.Status = "cancelling"
	}
	st.PendingTransition = tr
	w.lastTransitionPhase = ""
	w.lastTransitionLog = time.Time{}

	// CRITICAL: persist PendingTransition BEFORE sending SIGTERM so the watchdog
	// never misclassifies the intentional stop as an unexpected crash of the old job.
	_ = w.Store.SaveState(st)

	// Immediately trigger the fast (<1s) detached stop/sync start RPC; if it completes
	// immediately (e.g. --no-sync --force or idle job), finish the transition right away.
	_, _, _ = w.stepPendingTransition(ctx, st, nil, nil)
}

func (w *Watchdog) stepPendingTransition(ctx context.Context, st *config.SessionState, consecutiveFailures *int, lastExitCode *int) (exitNow bool, exitRC int, exitErr error) {
	tr := st.PendingTransition
	if tr == nil {
		return false, 0, nil
	}

	doSync := !tr.NoSync && !w.Cfg.NoDriveSync
	var res colab.CmdResult
	if !tr.StopStarted {
		res = w.activeClient().ExecPython(ctx, w.colabSession(), colab.BuildStartStopOpPython(colab.StopOpOptions{
			OpID:         tr.OpID,
			Kind:         "stop",
			Workdir:      w.Cfg.Workdir,
			StopJob:      true,
			StopSyncLoop: tr.Action == config.ActionRotate,
			DoSync:       doSync,
			Force:        tr.Force,
			GraceSec:     tr.GraceSec,
			KillPrevOp:   tr.KillPrevOp,
		}), 45)
	} else {
		res = w.activeClient().ExecPython(ctx, w.colabSession(), colab.BuildPollStopOpPython(tr.OpID, "stop", w.Cfg.Workdir), 45)
	}

	stopRes, parseErr := colab.ParseStopOpStatus(res.Stdout)
	if !res.OK() || parseErr != nil {
		_ = w.Store.SaveLastErrorLog(fmt.Sprintf("transition %s stop/sync poll", tr.Action), res.ExitCode, res.Stdout, res.Stderr, firstNonNilErr(res.Err, parseErr))
		errDetail := summarizeCmdError(res, parseErr, 300)
		if consecutiveFailures == nil {
			// Initial kick inside processControlCommands hit a transient blip;
			// OpID makes retry 100% idempotent on the next main-loop tick.
			w.logf("transient error starting detached %s stop op (will retry): %s", tr.Action, truncate(errDetail, 180))
			return false, 0, nil
		}
		if colab.IsLocalNetworkError(res, parseErr) {
			w.markNetworkOffline(st, errDetail)
			return false, 0, nil
		}
		*consecutiveFailures++
		w.logf("transition (%s) stop/sync poll failed (%d/%d): %s", tr.Action, *consecutiveFailures, w.Cfg.FailureThreshold, truncate(errDetail, 180))
		if *consecutiveFailures < w.Cfg.FailureThreshold {
			return false, 0, nil
		}

		exists, uncertain := w.activeClient().SessionExists(ctx, w.colabSession())
		aliveLimit := maxInt(w.Cfg.FailureThreshold*3, 6)
		if exists && *consecutiveFailures < aliveLimit {
			w.logf("VM still listed on Colab backend during %s transition; retrying poll (%d/%d)", tr.Action, *consecutiveFailures, aliveLimit)
			return false, 0, nil
		}
		if uncertain {
			*consecutiveFailures = 0
			w.markNetworkOffline(st, "cannot reach Colab API during "+string(tr.Action)+" transition: "+errDetail)
			return false, 0, nil
		}

		// VM genuinely disappeared/preempted while stopping old job — NEVER relaunch the old aborted job!
		return w.handleVMLostDuringTransition(ctx, st, tr, errDetail, lastExitCode)
	}

	if consecutiveFailures != nil {
		*consecutiveFailures = 0
	}
	w.clearNetworkOffline(st, fmt.Sprintf("resumed %s transition polling (phase=%s)", tr.Action, stopRes.Phase))
	tr.StopStarted = true
	tr.Phase = stopRes.Phase
	if stopRes.Phase == "syncing" && stopRes.LogTail != "" {
		tr.Detail = stopRes.LogTail
	} else if stopRes.Detail != "" {
		tr.Detail = stopRes.Detail
	}

	now := w.now()
	st.LastHeartbeatAt = now.Format(time.RFC3339)
	if stopRes.LastSync != "" {
		st.LastSyncAt = stopRes.LastSync
	}
	if stopRes.DiskTotalGB > 0 {
		st.DiskTotalGB = stopRes.DiskTotalGB
		st.DiskUsedGB = stopRes.DiskUsedGB
		st.DiskFreeGB = stopRes.DiskFreeGB
	}
	_ = w.Store.SaveState(st)
	_ = w.Store.SaveCachedProbe(&config.CachedProbe{
		CapturedAt:  now.UTC().Format(time.RFC3339),
		JobAlive:    stopRes.JobAlive,
		SyncAlive:   stopRes.SyncAlive,
		Restored:    true,
		LastSync:    st.LastSyncAt,
		DiskTotalGB: stopRes.DiskTotalGB,
		DiskUsedGB:  stopRes.DiskUsedGB,
		DiskFreeGB:  stopRes.DiskFreeGB,
	}, stopRes.LogTail)

	if tr.Phase != w.lastTransitionPhase || now.Sub(w.lastTransitionLog) >= 30*time.Second {
		w.lastTransitionPhase = tr.Phase
		w.lastTransitionLog = now
		switch tr.Action {
		case config.ActionReplace:
			w.logf("replace transition (%s): phase=%s | %s", jobLabel(tr.TargetJob), tr.Phase, dashEmpty(truncate(tr.Detail, 140)))
		case config.ActionRotate:
			w.logf("rotate transition: phase=%s | %s", tr.Phase, dashEmpty(truncate(tr.Detail, 140)))
		default:
			w.logf("cancel transition: phase=%s | %s", tr.Phase, dashEmpty(truncate(tr.Detail, 140)))
		}
	}

	switch stopRes.Phase {
	case "done":
		if tr.Action == config.ActionRotate {
			return w.completeRotateTransition(ctx, st, tr, false)
		}
		w.completePendingTransition(ctx, st, tr)
	case "error":
		errMsg := stopRes.Error
		if errMsg == "" {
			errMsg = fmt.Sprintf("remote %s stop/sync failed (rc=%d)", tr.Action, stopRes.ExitCode)
		}
		w.logf("remote %s stop/sync failed: %s (job_alive=%v)", tr.Action, errMsg, stopRes.JobAlive)
		if tr.Action == config.ActionRotate {
			// Only cut over on stop error if sync was explicitly NOT requested (--no-sync) and the job stopped.
			// When final Drive sync was requested (doSync=true) and FAILED, NEVER destroy the old primary VM
			// (which still holds unsynced local checkpoints on NVMe!) — abort rotation, release standby,
			// alert loudly, and preserve/resume on the live primary VM!
			if !doSync && !stopRes.JobAlive {
				return w.completeRotateTransition(ctx, st, tr, false)
			}
			st.PendingTransition = nil
			w.cleanupStandby(ctx, st, "aborted rotation: primary final Drive sync failed — preserving primary VM")
			w.standbyRotateSyncFails++
			w.standbyRotateSyncFailAt = st.LastSyncAt
			backoff := 10 * time.Minute
			if w.standbyRotateSyncFails == 2 {
				backoff = 30 * time.Minute
			} else if w.standbyRotateSyncFails >= 3 {
				backoff = 60 * time.Minute
				w.logf("WARN: [rotate] pausing further automatic VM rotations for this VM after %d consecutive Drive sync failures (will auto-resume once Drive sync succeeds or updated via `colab-runner hold`)", w.standbyRotateSyncFails)
			}
			w.standbyNextRetryAt = w.now().Add(backoff)
			st.LastError = errMsg
			w.notify(
				"VM Rotation Aborted — Primary Preserved",
				fmt.Sprintf("Session %q aborted proactive VM rotation because primary stop/Drive sync failed (%s; failure #%d). Released standby and kept live primary VM %q intact to protect unsynced outputs.",
					w.Cfg.Session, truncate(errMsg, 180), w.standbyRotateSyncFails, w.colabSession()),
				notify.LevelError,
			)
			if stopRes.JobAlive {
				st.VMState = "running"
				st.Status = "running"
				_ = w.Store.SaveState(st)
				if tr.CommandID != "" {
					_ = w.Store.WriteAck(&config.ControlAck{ID: tr.CommandID, OK: false, Error: errMsg, VMState: st.VMState})
				}
				return false, 0, nil
			}
			// Primary job already stopped, sync failed -> preserve live primary VM without destroying it!
			if tr.TargetJob != nil {
				archiveJob(st, "replaced", nil, w.now().UTC().Format(time.RFC3339))
				if tr.ClearQueue {
					_, _ = w.Store.ClearQueue()
				}
				if err := w.launchJobOnWarmVM(ctx, tr.TargetJob, st, false, false); err != nil {
					if !w.bootstrapHold {
						if w.Cfg.IdleTimeoutSec <= 0 {
							w.Cfg.IdleTimeoutSec = config.DefaultCancelIdleSec
							_ = w.Store.SaveConfig(w.Cfg)
						}
						w.enterIdle(ctx, st, "rotation aborted after primary sync failure; holding primary VM warm")
					}
					if tr.CommandID != "" {
						_ = w.Store.WriteAck(&config.ControlAck{ID: tr.CommandID, OK: false, Error: err.Error(), VMState: st.VMState})
					}
					return false, 0, nil
				}
				if tr.CommandID != "" {
					ack := &config.ControlAck{ID: tr.CommandID, OK: true, RunID: st.RunID, VMState: st.VMState, Message: fmt.Sprintf("rotation aborted (sync error); launched %s on preserved primary VM", jobLabel(tr.TargetJob))}
					if st.CurrentJob != nil {
						ack.JobID = st.CurrentJob.ID
					}
					_ = w.Store.WriteAck(ack)
				}
				return false, 0, nil
			}
			if tr.CancelAfterRotate {
				archiveJob(st, "cancelled", nil, w.now().UTC().Format(time.RFC3339))
				if tr.ClearQueue {
					_, _ = w.Store.ClearQueue()
				}
				if tr.AdvanceNext {
					_, _ = w.Store.SetQueuePaused(false, "")
					launched, qErr := w.tryPopAndLaunchQueued(ctx, st)
					if qErr != nil {
						if !w.bootstrapHold {
							if w.Cfg.IdleTimeoutSec <= 0 {
								w.Cfg.IdleTimeoutSec = config.DefaultCancelIdleSec
								_ = w.Store.SaveConfig(w.Cfg)
							}
							w.enterIdle(ctx, st, "next queued job failed after rotation cancel")
						}
						if tr.CommandID != "" {
							_ = w.Store.WriteAck(&config.ControlAck{ID: tr.CommandID, OK: false, Error: qErr.Error(), VMState: st.VMState})
						}
						return false, 0, nil
					}
					if launched && st.CurrentJob != nil {
						if tr.CommandID != "" {
							_ = w.Store.WriteAck(&config.ControlAck{ID: tr.CommandID, OK: true, JobID: st.CurrentJob.ID, RunID: st.RunID, VMState: st.VMState, Message: fmt.Sprintf("rotation aborted (sync error); cancelled previous job and started queued job %s on preserved primary VM", st.CurrentJob.ID)})
						}
						return false, 0, nil
					}
				} else if q, qErr := w.Store.LoadQueue(); qErr == nil && len(q.Jobs) > 0 {
					_, _ = w.Store.SetQueuePaused(true, "paused after manual cancel during aborted rotation")
				}
				if w.Cfg.IdleTimeoutSec <= 0 {
					w.Cfg.IdleTimeoutSec = config.DefaultCancelIdleSec
					_ = w.Store.SaveConfig(w.Cfg)
				}
				w.enterIdle(ctx, st, "rotation aborted after primary sync failure; holding primary VM warm")
				if tr.CommandID != "" {
					_ = w.Store.WriteAck(&config.ControlAck{ID: tr.CommandID, OK: true, VMState: st.VMState, Message: "job cancelled; rotation aborted due to sync error, primary VM held warm"})
				}
				return false, 0, nil
			}
			// Relaunch the interrupted job on the preserved primary VM (WarmReuse=true keeps all NVMe checkpoints!).
			if isDriveAuthError(errors.New(errMsg)) && w.shouldHoldOnBootstrapFailure() {
				archiveJob(st, "interrupted", nil, w.now().UTC().Format(time.RFC3339))
				w.enterBootstrapFailedHold(ctx, st, &bootstrapFailedVMAliveError{err: errors.New(errMsg), warmReuse: true}, true)
				return false, 0, nil
			}
			w.Cfg.RunID = config.NewRunID()
			_ = w.Store.SaveConfig(w.Cfg)
			if err := w.bootstrapAndStartJob(ctx, true, false); err != nil {
				w.logf("WARN: [rotate] failed to relaunch on preserved primary after sync error: %v", err)
				if w.shouldHoldOnBootstrapFailure() {
					w.enterBootstrapFailedHold(ctx, st, &bootstrapFailedVMAliveError{err: err, warmReuse: true}, true)
				} else {
					st.VMState = "running"
					st.Status = "running"
					st.LastError = err.Error()
					_ = w.Store.SaveState(st)
				}
				return false, 0, nil
			}
			st.RunID = w.Cfg.RunID
			if st.CurrentJob != nil {
				st.CurrentJob.RunID = w.Cfg.RunID
				st.CurrentJob.Status = "running"
			}
			st.VMState = "running"
			st.Status = "running"
			st.LastHeartbeatAt = w.now().Format(time.RFC3339)
			_ = w.Store.SaveState(st)
			w.logf("[rotate] aborted rotation after sync error and resumed job on preserved primary VM %q (run_id=%s; next standby retry in 10m)", w.colabSession(), w.Cfg.RunID)
			return false, 0, nil
		}
		st.PendingTransition = nil
		if tr.TargetJob != nil && tr.TargetJob.ArchivePath != "" {
			_ = os.Remove(tr.TargetJob.ArchivePath)
		}
		if !stopRes.JobAlive {
			// Old job is ALREADY stopped: archive it and hold VM warm in idle so we NEVER
			// misclassify it as an unexpected crash or relaunch the old aborted job!
			archiveStatus := "cancelled"
			if tr.Action == config.ActionReplace {
				archiveStatus = "replaced"
			}
			archiveJob(st, archiveStatus, nil, w.now().UTC().Format(time.RFC3339))
			if w.Cfg.IdleTimeoutSec <= 0 {
				w.Cfg.IdleTimeoutSec = config.DefaultCancelIdleSec
			}
			w.enterIdle(ctx, st, fmt.Sprintf("%s stop/sync failed after stopping old job; holding VM warm", tr.Action))
		} else {
			st.VMState = "running"
			st.Status = "running"
			st.LastError = errMsg
			_ = w.Store.SaveState(st)
		}
		if tr.CommandID != "" {
			_ = w.Store.WriteAck(&config.ControlAck{
				ID:      tr.CommandID,
				OK:      false,
				Error:   errMsg,
				VMState: st.VMState,
			})
		}
	}
	return false, 0, nil
}

func (w *Watchdog) handleVMLostDuringTransition(ctx context.Context, st *config.SessionState, tr *config.PendingTransition, errDetail string, lastExitCode *int) (bool, int, error) {
	if tr.Action == config.ActionRotate {
		w.logf("[rotate] primary VM disconnected mid-cutover (%s); promoting ready standby immediately...", truncate(errDetail, 160))
		return w.completeRotateTransition(ctx, st, tr, true)
	}
	rc := 0
	if lastExitCode != nil {
		rc = *lastExitCode
	}
	archiveStatus := "cancelled"
	if tr.Action == config.ActionReplace {
		archiveStatus = "replaced"
	}
	archiveJob(st, archiveStatus, nil, w.now().UTC().Format(time.RFC3339))
	if tr.ClearQueue {
		_, _ = w.Store.ClearQueue()
	}

	if tr.Action == config.ActionCancel {
		w.logf("VM disconnected during cancel transition; exiting cleanly without reprovisioning old job.")
		st.PendingTransition = nil
		st.Status = "stopped"
		st.VMState = "stopped"
		st.IdleSince = ""
		st.IdleExpiresAt = ""
		_ = w.Store.SaveState(st)
		if tr.CommandID != "" {
			_ = w.Store.WriteAck(&config.ControlAck{
				ID:      tr.CommandID,
				OK:      true,
				VMState: "stopped",
				Message: "old job stopped; VM disconnected by Colab during cancel",
			})
		}
		return true, rc, nil
	}

	// ActionReplace: VM disappeared while stopping the old job — recover directly onto TargetJob (NEVER the old job!).
	// H2: If a standby VM is ready/bootstrapping, promote it directly onto TargetJob instead of reprovisioning a 3rd VM!
	if tr.TargetJob != nil && w.standby != nil {
		if w.standby.State == standbyStateBootstrapping {
			if !w.waitStandbyBootstrapDone(ctx, st) {
				w.cleanupStandby(ctx, st, "standby unavailable during mid-replace primary loss")
			}
		} else if w.standby.State == standbyStateAcquiring {
			won := w.cancelStandbyAcquire(false)
			w.standby = nil
			st.Standby = nil
			if won != nil {
				w.standby = &standbyRuntime{
					Account:      won.Account,
					ColabSession: won.ColabSession,
					GPUName:      won.GPUName,
					VRAMGB:       won.VRAMGB,
					State:        standbyStateReady,
					AcquiredAt:   won.AcquiredAt,
				}
			}
		}
		if w.standby != nil && w.standby.State == standbyStateReady {
			if alive, unc := w.verifyStandbyLiveForCutover(ctx); alive || unc {
				oldClient := w.activeClient()
				oldSess := w.colabSession()
				oldAcct := w.Cfg.EffectiveAccount()
				sbAcct := config.DefaultAccountName
				if w.standby.Account != nil && w.standby.Account.Name != "" {
					sbAcct = w.standby.Account.Name
				}
				w.stopOldPrimaryBestEffort(ctx, oldClient, oldSess, oldAcct, w.standby.ColabSession, sbAcct, "primary lost mid-replace before promoting standby")
				_, promotedSess := w.promoteStandbyToPrimary(st)
				if err := w.launchJobOnWarmVM(ctx, tr.TargetJob, st, false, false); err == nil {
					if tr.CommandID != "" {
						_ = w.Store.WriteAck(&config.ControlAck{
							ID:      tr.CommandID,
							OK:      true,
							JobID:   st.CurrentJob.ID,
							RunID:   st.RunID,
							VMState: st.VMState,
							Message: fmt.Sprintf("primary VM lost mid-replace; promoted standby %q and started %s (log=%s)", promotedSess, jobLabel(tr.TargetJob), st.CurrentJob.LogFile),
						})
					}
					w.notify("Replaced on Promoted Standby", fmt.Sprintf("Session %q promoted standby %q onto replacement %s.", w.Cfg.Session, promotedSess, jobLabel(tr.TargetJob)), notify.LevelInfo)
					return false, 0, nil
				}
			} else {
				w.standby = nil
				st.Standby = nil
			}
		}
	}
	if w.standby != nil {
		w.cleanupStandby(ctx, st, "cleaning up standby before fresh replace reprovision")
	}

	if tr.TargetJob == nil || st.Restarts >= w.Cfg.MaxRestarts {
		msg := fmt.Sprintf("VM lost during replace transition (%s)", truncate(errDetail, 180))
		w.logf("FATAL: %s", msg)
		st.PendingTransition = nil
		st.Status = "failed"
		st.VMState = "stopped"
		st.LastError = msg
		_ = w.Store.SaveState(st)
		if tr.CommandID != "" {
			_ = w.Store.WriteAck(&config.ControlAck{
				ID:      tr.CommandID,
				OK:      false,
				Error:   msg,
				VMState: "stopped",
			})
		}
		w.notify("Replace Failed — VM Lost", msg, notify.LevelError)
		return true, 1, fmt.Errorf("%s", msg)
	}

	w.logf("VM lost during replace transition; reprovisioning directly onto replacement job %s (never relaunching old job %s)...", jobLabel(tr.TargetJob), tr.PreviousRunID)
	st.Restarts++
	st.PendingTransition = nil
	st.Status = "recovering"
	st.VMState = "recovering"
	st.LastError = truncate(errDetail, 300)
	_ = w.Store.SaveState(st)

	newRunID, prepErr := w.prepareJobConfigAndArchive(ctx, tr.TargetJob, st)
	if prepErr != nil {
		st.Status = "failed"
		st.VMState = "stopped"
		st.LastError = prepErr.Error()
		_ = w.Store.SaveState(st)
		if tr.CommandID != "" {
			_ = w.Store.WriteAck(&config.ControlAck{ID: tr.CommandID, OK: false, Error: prepErr.Error(), VMState: "stopped"})
		}
		return true, 1, prepErr
	}
	if err := w.ProvisionAndLaunch(ctx, true); err != nil {
		var bfErr *bootstrapFailedVMAliveError
		if errors.As(err, &bfErr) && w.shouldHoldOnBootstrapFailure() {
			w.enterBootstrapFailedHold(ctx, st, bfErr, true)
			if lastExitCode != nil {
				*lastExitCode = 1
			}
			if tr.CommandID != "" {
				_ = w.Store.WriteAck(&config.ControlAck{ID: tr.CommandID, OK: false, Error: bfErr.Error(), VMState: st.VMState})
			}
			return false, 0, nil
		}
		st.Status = "failed"
		st.VMState = "stopped"
		st.LastError = err.Error()
		_ = w.Store.SaveState(st)
		if tr.CommandID != "" {
			_ = w.Store.WriteAck(&config.ControlAck{ID: tr.CommandID, OK: false, Error: err.Error(), VMState: "stopped"})
		}
		return true, 1, err
	}

	st.Account = w.Cfg.Account
	st.ColabSession = w.Cfg.ColabSession
	st.GPUName = w.gpuName
	st.VRAMGB = w.vramGB
	if acq := w.vmAcquiredAtRFC3339(); acq != "" {
		st.VMAcquiredAt = acq
	}
	w.lowDiskNotified = false
	w.startNewJobRecord(st, tr.TargetJob.ID, tr.TargetJob.Name)
	st.LastHeartbeatAt = w.now().Format(time.RFC3339)
	w.refreshCURate(ctx, st)
	w.refreshQueueMeta(st)
	_ = w.Store.SaveState(st)
	if tr.CommandID != "" {
		_ = w.Store.WriteAck(&config.ControlAck{
			ID:      tr.CommandID,
			OK:      true,
			JobID:   st.CurrentJob.ID,
			RunID:   newRunID,
			VMState: st.VMState,
			Message: fmt.Sprintf("VM was lost mid-replace; reprovisioned and started %s (log=%s)", jobLabel(tr.TargetJob), st.CurrentJob.LogFile),
		})
	}
	w.notify("Replaced on Fresh VM", fmt.Sprintf("Session %q reprovisioned onto replacement %s.", w.Cfg.Session, jobLabel(tr.TargetJob)), notify.LevelInfo)
	return false, 0, nil
}

func (w *Watchdog) completePendingTransition(ctx context.Context, st *config.SessionState, tr *config.PendingTransition) {
	ack := &config.ControlAck{ID: tr.CommandID}
	doSync := !tr.NoSync && !w.Cfg.NoDriveSync

	if tr.Action == config.ActionReplace {
		archiveJob(st, "replaced", nil, w.now().UTC().Format(time.RFC3339))
		if tr.ClearQueue {
			_, _ = w.Store.ClearQueue()
		}
		// L6: If a ready standby exists (e.g. on-job-end mode) and the old job synced to Drive
		// (not --no-sync relying on unsynced local workdir), use this job boundary to rotate now!
		if doSync && w.standby != nil && w.standby.State == standbyStateReady {
			w.cutoverStandbyAfterJobExit(ctx, st)
		}
		tr.Phase = "launching"
		tr.Detail = fmt.Sprintf("launching %s on warm VM", jobLabel(tr.TargetJob))
		_ = w.Store.SaveState(st)

		if err := w.launchJobOnWarmVM(ctx, tr.TargetJob, st, false, false); err != nil {
			st.PendingTransition = nil
			if w.Cfg.IdleTimeoutSec <= 0 {
				w.Cfg.IdleTimeoutSec = config.DefaultCancelIdleSec
			}
			w.enterIdle(ctx, st, "replace launch failed; holding VM for inspection")
			ack.OK = false
			ack.Error = err.Error()
			ack.VMState = st.VMState
			if tr.CommandID != "" {
				_ = w.Store.WriteAck(ack)
			}
			return
		}
		st.PendingTransition = nil
		_ = w.Store.SaveState(st)
		ack.OK = true
		if st.CurrentJob != nil {
			ack.JobID = st.CurrentJob.ID
		}
		ack.RunID = st.RunID
		ack.VMState = st.VMState
		ack.Message = fmt.Sprintf("replaced job with %s on same VM (log=%s)", jobLabel(tr.TargetJob), st.CurrentJob.LogFile)
		if tr.CommandID != "" {
			_ = w.Store.WriteAck(ack)
		}
		return
	}

	// ActionCancel completion
	archiveJob(st, "cancelled", nil, w.now().UTC().Format(time.RFC3339))
	st.PendingTransition = nil
	if tr.ClearQueue {
		_, _ = w.Store.ClearQueue()
	}
	// L6 + M1: Use cancel job boundary to cut over a ready standby (ending double-CU overlap before
	// entering idle or starting next job), or stop background acquisition if entering idle.
	if w.standby != nil && w.standby.State == standbyStateReady && (!tr.NoSync || w.Cfg.NoDriveSync) {
		w.cutoverStandbyAfterJobExit(ctx, st)
	} else if !tr.AdvanceNext && w.standby != nil && w.standby.State == standbyStateAcquiring {
		w.cleanupStandby(ctx, st, "active job cancelled; entering idle")
	}
	if tr.AdvanceNext {
		_, _ = w.Store.SetQueuePaused(false, "")
		launched, err := w.tryPopAndLaunchQueued(ctx, st)
		if err != nil {
			w.enterIdle(ctx, st, "next queued job failed to launch after cancel")
			ack.OK = false
			ack.Error = err.Error()
			ack.VMState = st.VMState
			if tr.CommandID != "" {
				_ = w.Store.WriteAck(ack)
			}
			return
		}
		if launched && st.CurrentJob != nil {
			ack.OK = true
			ack.JobID = st.CurrentJob.ID
			ack.RunID = st.RunID
			ack.VMState = st.VMState
			ack.Message = fmt.Sprintf("cancelled current job and started next queued job %s", st.CurrentJob.ID)
			if tr.CommandID != "" {
				_ = w.Store.WriteAck(ack)
			}
			return
		}
	} else {
		if q, err := w.Store.LoadQueue(); err == nil && len(q.Jobs) > 0 {
			_, _ = w.Store.SetQueuePaused(true, "paused after manual cancel")
		}
	}
	if w.Cfg.IdleTimeoutSec <= 0 {
		w.Cfg.IdleTimeoutSec = config.DefaultCancelIdleSec
		_ = w.Store.SaveConfig(w.Cfg)
	}
	w.enterIdle(ctx, st, "active job cancelled; VM kept warm")
	w.notify("Job Cancelled — Holding VM Idle", fmt.Sprintf("Stopped job on %q (synced=%v); holding VM warm until %s.", w.Cfg.Session, doSync, w.idleExpiresAt.Format("15:04:05")), notify.LevelInfo)
	ack.OK = true
	ack.VMState = st.VMState
	ack.Message = fmt.Sprintf("job cancelled; VM held idle for %s (expires %s)", config.FormatDurationSec(st.IdleTimeoutSec), w.idleExpiresAt.Format("15:04:05"))
	if tr.CommandID != "" {
		_ = w.Store.WriteAck(ack)
	}
}

func (w *Watchdog) processControlCommands(ctx context.Context, st *config.SessionState) (stopNow bool) {
	cmds, err := w.Store.ListCommands()
	if err != nil || len(cmds) == 0 {
		return false
	}

	for _, cmd := range cmds {
		w.Store.DeleteCommand(cmd.FileName)
		ack := &config.ControlAck{ID: cmd.ID}

		switch cmd.Action {
		case config.ActionHold:
			hasPreAcquireUpdate := cmd.PreAcquireAfterSec != nil || cmd.PreAcquireCutover != "" || cmd.RotateGraceSec != nil
			if cmd.IdleTimeoutSec == nil && !hasPreAcquireUpdate {
				ack.OK = false
				ack.Error = "missing idle_timeout_sec or pre-acquire configuration"
				_ = w.Store.WriteAck(ack)
				continue
			}

			var updates []string
			if cmd.PreAcquireAfterSec != nil {
				sec := *cmd.PreAcquireAfterSec
				if sec < 0 {
					sec = 0
				}
				w.Cfg.PreAcquireAfterSec = sec
				w.standbyPermanentBlocked = false
				w.standbyRotateSyncFails = 0
				w.standbyRotateSyncFailAt = ""
				w.standbyNextRetryAt = time.Time{}
				if sec == 0 {
					if st.PendingTransition == nil || st.PendingTransition.Action != config.ActionRotate {
						w.cleanupStandby(ctx, st, "pre-acquire disabled via hold")
					}
					updates = append(updates, "pre-acquire disabled")
				} else {
					updates = append(updates, fmt.Sprintf("pre-acquire after %s", config.FormatDurationSec(sec)))
				}
			}
			if cmd.PreAcquireCutover != "" {
				w.Cfg.PreAcquireCutover = cmd.PreAcquireCutover
				updates = append(updates, fmt.Sprintf("cutover=%s", w.Cfg.EffectivePreAcquireCutover()))
			}
			if cmd.RotateGraceSec != nil && *cmd.RotateGraceSec > 0 {
				w.Cfg.RotateGraceSec = *cmd.RotateGraceSec
				updates = append(updates, fmt.Sprintf("rotate-grace=%s", config.FormatDurationSec(w.Cfg.EffectiveRotateGraceSec())))
			}

			if cmd.IdleTimeoutSec != nil {
				ttl := *cmd.IdleTimeoutSec
				w.Cfg.IdleTimeoutSec = ttl
				w.Cfg.AllowLongIdle = cmd.AllowLongIdle
				st.IdleTimeoutSec = ttl
				_ = w.Store.SaveConfig(w.Cfg)

				if st.VMState == "idle" {
					if ttl == 0 {
						w.idleExpiresAt = w.now()
						st.IdleExpiresAt = w.idleExpiresAt.UTC().Format(time.RFC3339)
						_ = w.Store.SaveState(st)
						ack.OK = true
						ack.VMState = "stopping"
						ack.Message = "idle hold released; stopping VM"
						_ = w.Store.WriteAck(ack)
						return true
					}
					w.idleExpiresAt = w.now().Add(time.Duration(ttl) * time.Second)
					st.IdleExpiresAt = w.idleExpiresAt.UTC().Format(time.RFC3339)
					updates = append(updates, fmt.Sprintf("idle hold=%s (expires %s)", config.FormatDurationSec(ttl), w.idleExpiresAt.Format("15:04:05")))
				} else {
					updates = append(updates, fmt.Sprintf("post-job idle timeout=%s", config.FormatDurationSec(ttl)))
				}
			} else {
				_ = w.Store.SaveConfig(w.Cfg)
			}
			w.syncStandbyToState(st)
			_ = w.Store.SaveState(st)
			msg := strings.Join(updates, ", ")
			w.logf("updated live session policy: %s", msg)
			ack.OK = true
			ack.VMState = st.VMState
			ack.Message = msg
			_ = w.Store.WriteAck(ack)

		case config.ActionResumeQueue:
			q, err := w.Store.SetQueuePaused(false, "")
			if err != nil {
				ack.OK = false
				ack.Error = err.Error()
				_ = w.Store.WriteAck(ack)
				continue
			}
			st.QueueLen = len(q.Jobs)
			st.QueuePaused = false
			st.QueuePauseReason = ""
			_ = w.Store.SaveState(st)
			if st.VMState == "idle" && !w.bootstrapHold && len(q.Jobs) > 0 {
				launched, err := w.tryPopAndLaunchQueued(ctx, st)
				if err != nil {
					ack.OK = false
					ack.Error = err.Error()
					_ = w.Store.WriteAck(ack)
					continue
				}
				if launched && st.CurrentJob != nil {
					ack.JobID = st.CurrentJob.ID
					ack.RunID = st.RunID
					ack.Message = fmt.Sprintf("resumed queue and started %s on warm VM", st.CurrentJob.ID)
				}
			} else if w.bootstrapHold {
				ack.Message = fmt.Sprintf("queue resumed (%d job(s) pending; held while VM is in bootstrap_failed warm hold)", len(q.Jobs))
			} else {
				ack.Message = fmt.Sprintf("queue resumed (%d job(s) pending)", len(q.Jobs))
			}
			ack.OK = true
			ack.VMState = st.VMState
			_ = w.Store.WriteAck(ack)

		case config.ActionWake:
			w.refreshQueueMeta(st)
			if st.VMState == "idle" && !w.bootstrapHold && !st.QueuePaused && st.QueueLen > 0 {
				launched, err := w.tryPopAndLaunchQueued(ctx, st)
				if err != nil {
					w.logf("failed to start queued job: %v", err)
					ack.OK = false
					ack.Error = err.Error()
					_ = w.Store.WriteAck(ack)
					continue
				}
				if launched && st.CurrentJob != nil {
					ack.JobID = st.CurrentJob.ID
					ack.RunID = st.RunID
					ack.Message = fmt.Sprintf("started queued job %s on warm VM", st.CurrentJob.ID)
				}
			} else if w.bootstrapHold {
				_ = w.Store.SaveState(st)
				ack.Message = fmt.Sprintf("queue updated (%d job(s) pending; held while VM is in bootstrap_failed warm hold)", st.QueueLen)
			} else if st.PendingTransition != nil {
				_ = w.Store.SaveState(st)
				ack.Message = fmt.Sprintf("transition in progress (%s: %s); queue has %d job(s)", st.PendingTransition.Action, st.PendingTransition.Phase, st.QueueLen)
			} else {
				_ = w.Store.SaveState(st)
				ack.Message = fmt.Sprintf("queue updated (%d job(s) pending)", st.QueueLen)
			}
			ack.OK = true
			ack.VMState = st.VMState
			_ = w.Store.WriteAck(ack)

		case config.ActionCancel:
			if cmd.IdleTimeoutSec != nil {
				w.Cfg.IdleTimeoutSec = *cmd.IdleTimeoutSec
				w.Cfg.AllowLongIdle = cmd.AllowLongIdle
				st.IdleTimeoutSec = *cmd.IdleTimeoutSec
				_ = w.Store.SaveConfig(w.Cfg)
			}
			if st.PendingTransition != nil && st.PendingTransition.Action == config.ActionRotate {
				tr := st.PendingTransition
				if tr.CommandID != "" {
					_ = w.Store.WriteAck(&config.ControlAck{ID: tr.CommandID, OK: false, Error: fmt.Sprintf("superseded by newer cancel request (%s)", cmd.ID), VMState: st.VMState})
				}
				if tr.TargetJob != nil && tr.TargetJob.ArchivePath != "" {
					_ = os.Remove(tr.TargetJob.ArchivePath)
				}
				tr.CommandID = cmd.ID
				tr.TargetJob = nil
				tr.CancelAfterRotate = true
				tr.ClearQueue = cmd.ClearQueue
				tr.AdvanceNext = cmd.AdvanceNext
				if (cmd.Force && !tr.Force) || (cmd.NoSync && !tr.NoSync) {
					tr.Force = tr.Force || cmd.Force
					tr.NoSync = tr.NoSync || cmd.NoSync
					tr.OpID = config.NewRunID()
					tr.KillPrevOp = true
					tr.StopStarted = false
				}
				_ = w.Store.SaveState(st)
				w.logf("[rotate] queued cancel to apply on promoted standby after current primary stop completes")
				continue
			}

			if st.VMState == "running" || st.PendingTransition != nil {
				killPrev := st.PendingTransition != nil
				if killPrev {
					w.supersedePendingTransition(st, config.ActionCancel, cmd.ID, "")
				}
				doSync := !cmd.NoSync && !w.Cfg.NoDriveSync
				w.logf("cancelling active job (%s) while keeping VM alive (sync=%v, force=%v)...", st.RunID, doSync, cmd.Force)
				w.beginPendingTransition(ctx, st, &config.PendingTransition{
					Action:        config.ActionCancel,
					CommandID:     cmd.ID,
					Phase:         "starting_stop",
					KillPrevOp:    killPrev,
					PreviousRunID: st.RunID,
					PreviousJobID: currentJobID(st),
					NoSync:        cmd.NoSync,
					Force:         cmd.Force,
					GraceSec:      cmd.GraceSec,
					ClearQueue:    cmd.ClearQueue,
					AdvanceNext:   cmd.AdvanceNext,
				})
			} else {
				if cmd.ClearQueue {
					_, _ = w.Store.ClearQueue()
				}
				if cmd.IdleTimeoutSec != nil && *cmd.IdleTimeoutSec > 0 {
					if w.bootstrapHold {
						ttl := *cmd.IdleTimeoutSec
						w.idleExpiresAt = w.now().Add(time.Duration(ttl) * time.Second)
						st.IdleTimeoutSec = ttl
						st.IdleExpiresAt = w.idleExpiresAt.UTC().Format(time.RFC3339)
						w.logf("updated bootstrap_failed warm hold to %s (new expiry %s)", config.FormatDurationSec(ttl), w.idleExpiresAt.Format("15:04:05"))
					} else {
						w.enterIdle(ctx, st, "idle timeout updated on cancel")
					}
				}
				w.refreshQueueMeta(st)
				_ = w.Store.SaveState(st)
				ack.OK = true
				ack.VMState = st.VMState
				ack.Message = "VM is already idle (no active job to cancel)"
				_ = w.Store.WriteAck(ack)
			}

		case config.ActionSubmit:
			if st.VMState == "running" || st.PendingTransition != nil {
				ack.OK = false
				ack.Error = fmt.Sprintf("session %q is currently %s (job %s); use 'replace' to swap or 'queue add' to run next", w.Cfg.Session, st.VMState, st.RunID)
				_ = w.Store.WriteAck(ack)
				continue
			}
			if err := w.launchJobOnWarmVM(ctx, cmd.Job, st, false, false); err != nil {
				ack.OK = false
				ack.Error = err.Error()
				_ = w.Store.WriteAck(ack)
				continue
			}
			ack.OK = true
			if st.CurrentJob != nil {
				ack.JobID = st.CurrentJob.ID
			}
			ack.RunID = st.RunID
			ack.VMState = st.VMState
			ack.Message = fmt.Sprintf("started %s on warm VM (log=%s)", jobLabel(cmd.Job), st.CurrentJob.LogFile)
			_ = w.Store.WriteAck(ack)

		case config.ActionReplace:
			if cmd.Job == nil || strings.TrimSpace(cmd.Job.Cmd) == "" {
				ack.OK = false
				ack.Error = "missing job specification"
				_ = w.Store.WriteAck(ack)
				continue
			}
			// Pre-validate GPU/VRAM before clearing queue or stopping running job.
			if err := w.verifyLiveVMRequirements(ctx, cmd.Job.GPU, cmd.Job.MinVRAMGB); err != nil {
				ack.OK = false
				ack.Error = err.Error()
				_ = w.Store.WriteAck(ack)
				continue
			}

			if st.PendingTransition != nil && st.PendingTransition.Action == config.ActionRotate {
				tr := st.PendingTransition
				if tr.CommandID != "" {
					_ = w.Store.WriteAck(&config.ControlAck{ID: tr.CommandID, OK: false, Error: fmt.Sprintf("superseded by newer replace request (%s)", cmd.ID), VMState: st.VMState})
				}
				if tr.TargetJob != nil && tr.TargetJob.ArchivePath != "" && tr.TargetJob.ArchivePath != cmd.Job.ArchivePath {
					_ = os.Remove(tr.TargetJob.ArchivePath)
				}
				tr.CommandID = cmd.ID
				tr.TargetJob = cmd.Job
				tr.CancelAfterRotate = false
				tr.ClearQueue = cmd.ClearQueue
				if (cmd.Force && !tr.Force) || (cmd.NoSync && !tr.NoSync) {
					tr.Force = tr.Force || cmd.Force
					tr.NoSync = tr.NoSync || cmd.NoSync
					tr.OpID = config.NewRunID()
					tr.KillPrevOp = true
					tr.StopStarted = false
				}
				_ = w.Store.SaveState(st)
				w.logf("[rotate] queued replacement %s to launch directly on promoted standby once primary stop finishes", jobLabel(cmd.Job))
				continue
			}

			if st.VMState == "running" || st.PendingTransition != nil {
				killPrev := st.PendingTransition != nil
				if killPrev {
					w.supersedePendingTransition(st, config.ActionReplace, cmd.ID, cmd.Job.ArchivePath)
				}
				doSync := !cmd.NoSync && !w.Cfg.NoDriveSync
				w.logf("initiating non-blocking replace of job (%s) -> %s (sync=%v, force=%v)...", st.RunID, jobLabel(cmd.Job), doSync, cmd.Force)
				w.beginPendingTransition(ctx, st, &config.PendingTransition{
					Action:        config.ActionReplace,
					CommandID:     cmd.ID,
					Phase:         "starting_stop",
					KillPrevOp:    killPrev,
					PreviousRunID: st.RunID,
					PreviousJobID: currentJobID(st),
					TargetJob:     cmd.Job,
					NoSync:        cmd.NoSync,
					Force:         cmd.Force,
					GraceSec:      cmd.GraceSec,
					ClearQueue:    cmd.ClearQueue,
				})
				continue
			}

			// VM is already idle: launch replacement directly without stopping anything.
			if cmd.ClearQueue {
				_, _ = w.Store.ClearQueue()
			}
			// L6: If a ready standby is waiting while primary is idle, promote it before launching.
			if w.standby != nil && w.standby.State == standbyStateReady && (!cmd.NoSync || w.Cfg.NoDriveSync) {
				w.cutoverStandbyAfterJobExit(ctx, st)
			}
			if err := w.launchJobOnWarmVM(ctx, cmd.Job, st, false, false); err != nil {
				ack.OK = false
				ack.Error = err.Error()
				_ = w.Store.WriteAck(ack)
				continue
			}
			ack.OK = true
			if st.CurrentJob != nil {
				ack.JobID = st.CurrentJob.ID
			}
			ack.RunID = st.RunID
			ack.VMState = st.VMState
			ack.Message = fmt.Sprintf("replaced job with %s on same VM (log=%s)", jobLabel(cmd.Job), st.CurrentJob.LogFile)
			_ = w.Store.WriteAck(ack)

		default:
			ack.OK = false
			ack.Error = fmt.Sprintf("unknown control action %q", cmd.Action)
			_ = w.Store.WriteAck(ack)
		}
	}
	return false
}

// attachToLiveVM attaches the watchdog to an already-running Colab VM without
// seeding code, provisioning a new VM, or interrupting an active tmux 'job'.
// Returns (attached, skipInitialWait, err). When AttachOnly is false (i.e. AttachIfRunning),
// returns (false, false, nil) if no live tmux job is running so startup proceeds normally.
func (w *Watchdog) attachToLiveVM(ctx context.Context, prevState *config.SessionState, st *config.SessionState) (attached bool, skipInitialWait bool, err error) {
	if w.Cfg.Account == "" && prevState != nil && prevState.Account != "" {
		w.Cfg.Account = prevState.Account
	}
	if w.Cfg.ColabSession == "" && prevState != nil && prevState.ColabSession != "" {
		w.Cfg.ColabSession = prevState.ColabSession
	}
	exists, uncertain := w.findActiveColabSession(ctx)
	if uncertain {
		return false, false, fmt.Errorf("cannot reach Colab API to inspect session %q (check network connectivity): %w", w.Cfg.Session, ErrLocalNetworkOffline)
	}
	adoptedStandbyOnAttach := false
	if !exists && prevState != nil && prevState.Standby != nil && strings.TrimSpace(prevState.Standby.ColabSession) != "" {
		// M6: Only check the exact persisted standby (account + session) when primary is gone —
		// never guess by string prefix across unrelated logical sessions!
		sbAcct := w.resolveAccountProfileByName(prevState.Standby.Account)
		sbClient := w.clientForAccount(sbAcct)
		if sbExists, sbUnc := sbClient.SessionExists(ctx, prevState.Standby.ColabSession); sbExists {
			oldAcct := w.Cfg.EffectiveAccount()
			savedRemote := w.Cfg.Remote
			savedRclone := w.Cfg.RcloneConfig
			w.activeAccount = sbAcct
			if !sbAcct.IsDefault() || len(w.resolveCandidateAccounts()) > 1 || w.Cfg.Account != "" {
				w.Cfg.Account = sbAcct.Name
			}
			w.Cfg.Remote = savedRemote
			w.Cfg.RcloneConfig = savedRclone
			if sbAcct.Name != "" && sbAcct.Name != oldAcct {
				if w.Cfg.Remote != "" {
					w.Cfg.RemoteExplicit = true
				}
				if w.Cfg.RcloneConfig != "" {
					w.Cfg.RcloneConfigExplicit = true
				}
			}
			w.setColabSession(prevState.Standby.ColabSession)
			exists = true
			adoptedStandbyOnAttach = true
			w.logf("primary VM absent on attach; adopting recorded standby VM %q (account=%q)", prevState.Standby.ColabSession, sbAcct.Name)
		} else if sbUnc {
			return false, false, fmt.Errorf("cannot reach Colab API to inspect standby session %q: %w", prevState.Standby.ColabSession, ErrLocalNetworkOffline)
		}
	}
	if !exists {
		if w.AttachOnly {
			return false, false, fmt.Errorf("no active Colab VM found for session %q (start one with 'colab-runner start -s %s ...')", w.Cfg.Session, w.Cfg.Session)
		}
		return false, false, nil
	}

	var probe *colab.ProbeResult
	var lastProbeErr error
	lastProbeOffline := false
	lastProbeLockBusy := false
	for try := 1; try <= 3; try++ {
		pRes := w.activeClient().ExecPython(ctx, w.colabSession(), colab.BuildProbePython(w.Cfg.Workdir, 100), 30)
		p, pErr := colab.ParseProbeOutput(pRes.Stdout)
		if pRes.OK() && pErr == nil {
			probe = p
			lastProbeErr = nil
			lastProbeOffline = false
			lastProbeLockBusy = false
			break
		}
		_ = w.Store.SaveLastErrorLog(fmt.Sprintf("attach probe (try %d/3)", try), pRes.ExitCode, pRes.Stdout, pRes.Stderr, firstNonNilErr(pRes.Err, pErr))
		lastProbeOffline = colab.IsLocalNetworkError(pRes, pErr)
		lastProbeLockBusy = errors.Is(pRes.Err, colab.ErrExecLockBusy)
		lastProbeErr = fmt.Errorf("probe remote VM (try %d/3): %s", try, summarizeCmdError(pRes, pErr, 300))
		if try < 3 && (colab.IsTransientExecError(pRes, pErr) || lastProbeLockBusy) {
			if !w.sleep(ctx, 2*time.Second) {
				return false, false, ctx.Err()
			}
			continue
		}
		break
	}
	if probe == nil {
		if lastProbeOffline {
			if exists, uncertain := w.activeClient().SessionExists(ctx, w.colabSession()); !exists && !uncertain {
				if w.AttachOnly {
					return false, false, fmt.Errorf("Colab VM session %q is no longer active during attach: %w", w.Cfg.Session, lastProbeErr)
				}
				w.logf("live VM vanished during attach probe; falling back to provision/acquire...")
				w.setColabSession("")
				return false, false, nil
			}
			return false, false, fmt.Errorf("failed to probe live Colab VM %q: %v: %w", w.Cfg.Session, lastProbeErr, ErrLocalNetworkOffline)
		}
		if lastProbeLockBusy {
			return false, false, fmt.Errorf("failed to probe live Colab VM %q: %w", w.Cfg.Session, colab.ErrExecLockBusy)
		}
		if w.AttachOnly {
			return false, false, fmt.Errorf("failed to probe live Colab VM %q: %w", w.Cfg.Session, lastProbeErr)
		}
		return false, false, nil
	}

	// In --attach-if-running mode, attach if a remote tmux job is alive, OR if THIS EXACT
	// supervised run (matching our pinned w.Cfg.RunID) already finished on this VM or entered
	// warm-idle hold before a crash/SIGKILL respawn — while a fresh `start --launchd --cmd NEW`
	// carries a brand-new RunID and therefore reuses the warm VM to execute NEW!
	sameRunCompleted := w.Cfg.RunID != "" &&
		((probe.StatusRun != "" && probe.StatusRun == w.Cfg.RunID) ||
			(prevState != nil && prevState.VMState == "idle" &&
				(prevState.RunID == w.Cfg.RunID || (prevState.LastJob != nil && prevState.LastJob.RunID == w.Cfg.RunID))))
	if !w.AttachOnly && !probe.JobAlive && !sameRunCompleted {
		w.setVMMarkers(probe.Restored, probe.SetupDone)
		return false, false, nil
	}
	// Preserve exact vm_acquired_at across watchdog restarts / launchd respawns on the same VM.
	nowAttach := w.now().UTC()
	w.vmAcquiredAt = time.Time{}
	w.vmAcquiredAtEstimated = false
	if prevState != nil {
		prevColabSess := prevState.ColabSession
		if prevColabSess == "" {
			prevColabSess = w.Cfg.Session
		}
		if prevState.VMAcquiredAt != "" && prevColabSess == w.colabSession() {
			if parsed, pErr := time.Parse(time.RFC3339, prevState.VMAcquiredAt); pErr == nil {
				w.vmAcquiredAt = parsed
				w.earlyLossCleared = nowAttach.Sub(parsed) >= 5*time.Minute
			}
		} else if prevState.Standby != nil && prevState.Standby.ColabSession == w.colabSession() && prevState.Standby.AcquiredAt != "" {
			if parsed, pErr := time.Parse(time.RFC3339, prevState.Standby.AcquiredAt); pErr == nil {
				w.vmAcquiredAt = parsed
				w.earlyLossCleared = nowAttach.Sub(parsed) >= 5*time.Minute
			}
		}
	}
	if w.vmAcquiredAt.IsZero() {
		w.vmAcquiredAt = nowAttach
		w.vmAcquiredAtEstimated = true
		w.earlyLossCleared = true
		if w.Cfg.PreAcquireAfterSec > 0 {
			w.logf("no persisted vm_acquired_at in state.json; tracking VM age from attach time (%s)", nowAttach.Format(time.RFC3339))
		}
	}

	// Inspect GPU & validate any explicit GPU/VRAM requirements (never tears down live VM!).
	if err := w.verifyLiveVMRequirements(ctx, w.Cfg.GPU, w.Cfg.MinVRAMGB); err != nil {
		if errors.Is(err, context.Canceled) || ctx.Err() != nil || errors.Is(err, errLocalNetworkOffline) || errors.Is(err, colab.ErrExecLockBusy) {
			return false, false, err
		}
		if !w.AttachOnly && !sameRunCompleted && w.gpuName == "" && w.vramGB == 0 {
			vanished, uncertain := w.vmVanishedBeforeJobStart(ctx, err)
			if vanished {
				w.logf("live VM vanished during attach GPU check; falling back to provision/acquire...")
				if uncertain {
					_ = w.activeClient().StopSession(ctx, w.colabSession())
				}
				w.setColabSession("")
				return false, false, nil
			}
			if uncertain {
				return false, false, fmt.Errorf("%w: %w", err, errLocalNetworkOffline)
			}
		}
		if errors.Is(err, errVMVanished) {
			return false, false, fmt.Errorf("Colab VM session %q is no longer active during attach: %w", w.Cfg.Session, err)
		}
		return false, false, fmt.Errorf("%w; refusing to tear down live VM during attach", err)
	}
	if w.gpuName == "" && w.vramGB == 0 {
		if info, _ := w.probeGPU(ctx); info != nil && info.HasGPU {
			w.gpuName = info.Name
			w.vramGB = info.VRAMMiB / 1024.0
		} else if prevState != nil && prevState.GPUName != "" {
			w.gpuName = prevState.GPUName
			w.vramGB = prevState.VRAMGB
		}
	}

	// Preserve existing job sequence, run ID, and history from the previous watchdog state.
	if prevState != nil && prevState.JobSeq > 0 {
		w.jobSeq = prevState.JobSeq
	} else if w.jobSeq <= 0 {
		w.jobSeq = 1
	}
	if prevState != nil && prevState.CurrentJob != nil && prevState.CurrentJob.RunID != "" {
		w.Cfg.RunID = prevState.CurrentJob.RunID
		if w.Cfg.Cmd == "" {
			w.Cfg.Cmd = prevState.CurrentJob.Cmd
		}
		if w.Cfg.JobName == "" {
			w.Cfg.JobName = prevState.CurrentJob.Name
		}
	} else if prevState != nil && prevState.RunID != "" {
		w.Cfg.RunID = prevState.RunID
	}
	_ = w.Store.SaveConfig(w.Cfg)

	now := w.now()
	w.setVMMarkers(probe.Restored, probe.SetupDone)
	// C1: If this VM is a promoted/adopted standby that only has standby_prepped.ok (no restored.ok yet)
	// or prevState persisted NeedsDeltaRestore=true, keep outbound sync blocked until Drive delta restore completes!
	needsDelta := !w.Cfg.NoDriveSync && (adoptedStandbyOnAttach || (probe.StandbyPrepped && !probe.Restored) || (prevState != nil && prevState.NeedsDeltaRestore && !probe.Restored))
	w.pendingCutoverDeltaRestore = needsDelta
	st.NeedsDeltaRestore = needsDelta
	w.rcloneUploaded = !w.Cfg.NoDriveSync && (probe.Restored || probe.StandbyPrepped)
	if w.rcloneUploaded {
		w.rcloneUploadedHash = unknownDriveConfHash
	} else {
		w.rcloneUploadedHash = ""
	}
	st.JobSeq = w.jobSeq
	st.RunID = w.Cfg.RunID
	st.Account = w.Cfg.Account
	st.ColabSession = w.Cfg.ColabSession
	st.GPUName = w.gpuName
	st.VRAMGB = w.vramGB
	st.VMAcquiredAt = w.vmAcquiredAtRFC3339()
	st.LastHeartbeatAt = now.Format(time.RFC3339)
	st.LastError = ""
	st.PendingTransition = nil
	if prevState != nil {
		st.Restarts = prevState.Restarts
		st.Rotations = prevState.Rotations
		st.LastJob = prevState.LastJob
		st.JobHistory = prevState.JobHistory
	}
	w.restoreStandbyOnAttach(ctx, prevState, st)
	if probe.LastSync != "" {
		st.LastSyncAt = probe.LastSync
	}
	if probe.DiskTotalGB > 0 {
		st.DiskTotalGB = probe.DiskTotalGB
		st.DiskUsedGB = probe.DiskUsedGB
		st.DiskFreeGB = probe.DiskFreeGB
	}
	_ = w.Store.SaveCachedProbe(&config.CachedProbe{
		CapturedAt:  now.UTC().Format(time.RFC3339),
		JobAlive:    probe.JobAlive,
		SyncAlive:   probe.SyncAlive,
		Restored:    probe.Restored,
		LastSync:    st.LastSyncAt,
		LogFile:     probe.LogFile,
		DiskTotalGB: probe.DiskTotalGB,
		DiskUsedGB:  probe.DiskUsedGB,
		DiskFreeGB:  probe.DiskFreeGB,
	}, probe.LogTail)
	w.refreshCURate(ctx, st)
	w.refreshQueueMeta(st)

	restoreCurrentJob := func() {
		if prevState != nil && prevState.CurrentJob != nil {
			rec := *prevState.CurrentJob
			rec.Status = "running"
			if probe.LogFile != "" {
				rec.LogFile = probe.LogFile
			}
			st.CurrentJob = &rec
			return
		}
		logFile := probe.LogFile
		if logFile == "" {
			logFile = config.FormatJobLogName(w.jobSeq)
		}
		st.CurrentJob = &config.JobRecord{
			ID:        fmt.Sprintf("job-%03d", w.jobSeq),
			Seq:       w.jobSeq,
			Name:      w.Cfg.JobName,
			RunID:     w.Cfg.RunID,
			Cmd:       w.Cfg.Cmd,
			LogFile:   logFile,
			Status:    "running",
			StartedAt: now.UTC().Format(time.RFC3339),
		}
	}

	// If a supervised respawn occurred mid-ActionRotate while primary's stop/sync op was running
	// and standby is still live, resume the rotate transition instead of treating the stopped job as idle/crashed!
	if prevState != nil && prevState.PendingTransition != nil && prevState.PendingTransition.Action == config.ActionRotate && w.standby != nil {
		trCopy := *prevState.PendingTransition
		restoreCurrentJob()
		st.PendingTransition = &trCopy
		st.Status = "rotating"
		st.VMState = "rotating"
		w.standby.State = standbyStateCuttingOver
		w.syncStandbyToState(st)
		_ = w.Store.SaveState(st)
		w.logf("attached to live VM %s mid-rotation -> standby %q (phase=%s); resuming cutover transition",
			w.Cfg.Session, w.standby.ColabSession, trCopy.Phase)
		return true, true, nil
	}

	if probe.JobAlive {
		restoreCurrentJob()
		st.Status = "running"
		st.VMState = "running"
		_ = w.Store.SaveState(st)
		w.logf("attached to live VM %s (gpu=%s, job=%s, run_id=%s, log=%s, queue=%d)",
			w.Cfg.Session, dashEmpty(st.GPUName), st.CurrentJob.ID, st.RunID, dashEmpty(st.CurrentJob.LogFile), st.QueueLen)
		w.notify("Attached to Live VM", fmt.Sprintf("Session %q attached to running job %s on %s (queue=%d).", w.Cfg.Session, st.CurrentJob.ID, dashEmpty(st.GPUName), st.QueueLen), notify.LevelInfo)
		return true, false, nil
	}

	// Job finished while watchdog was detached: restore CurrentJob and let the main loop
	// immediately process status.json + advance queue.json!
	if probe.StatusRun != "" && probe.StatusRun == w.Cfg.RunID && probe.ExitCode != nil {
		restoreCurrentJob()
		st.Status = "running"
		st.VMState = "running"
		_ = w.Store.SaveState(st)
		w.logf("attached to live VM %s where job %s already exited (code=%d) — processing completion and queue immediately",
			w.Cfg.Session, st.CurrentJob.ID, *probe.ExitCode)
		return true, true, nil
	}

	// AttachOnly / supervised respawn on a warm idle VM (no active tmux job).
	st.CurrentJob = nil
	prevBootstrapFailed := prevState != nil && (prevState.Status == "bootstrap_failed" ||
		(prevState.Status == "network_offline" && prevState.BootstrapPhase == "error" && prevState.CurrentJob == nil))
	if prevBootstrapFailed {
		prevErr := prevState.LastError
		if prevState.Status == "network_offline" && prevState.BootstrapDetail != "" {
			prevErr = prevState.BootstrapDetail
		}
		if prevErr == "" {
			prevErr = prevState.BootstrapDetail
		}
		if prevErr == "" {
			prevErr = "previous bootstrap failed"
		}
		// Never assume the VM has the current local rclone.conf after a watchdog respawn.
		w.rcloneUploaded = false
		w.rcloneUploadedHash = ""
		w.enterBootstrapFailedHold(ctx, st, &bootstrapFailedVMAliveError{
			err:       errors.New(prevErr),
			warmReuse: probe.Restored,
		}, false)
		// Force an immediate OAuth health probe on the first tick so credentials reconnected
		// while the watchdog was down auto-recover right away!
		w.bootstrapHoldConfHash = ""
		w.bootstrapHoldNextConfCheck = now
		// Preserve remaining idle hold window from before respawn if still present.
		if prevState.IdleExpiresAt != "" {
			if exp, parseErr := time.Parse(time.RFC3339, prevState.IdleExpiresAt); parseErr == nil {
				w.idleExpiresAt = exp
				st.IdleExpiresAt = prevState.IdleExpiresAt
				_ = w.Store.SaveState(st)
			}
		}
		return true, false, nil
	}
	if q, qErr := w.Store.LoadQueue(); qErr == nil && q != nil && !q.Paused && len(q.Jobs) > 0 {
		st.Status = "idle"
		st.VMState = "idle"
		_ = w.Store.SaveState(st)
		w.logf("attached to warm idle VM %s with %d pending queued job(s) — starting next queued job", w.Cfg.Session, len(q.Jobs))
		return true, false, nil
	}
	w.enterIdle(ctx, st, "attached to warm idle VM")
	w.notify("Attached to Idle VM", fmt.Sprintf("Session %q attached to warm idle %s (expires %s).", w.Cfg.Session, dashEmpty(st.GPUName), w.idleExpiresAt.Format("15:04:05")), notify.LevelInfo)
	return true, false, nil
}

// Run supervises the session lifecycle: initial job, queued follow-up jobs,
// warm-idle heartbeat hold with safety TTL, mid-flight replace/cancel, and crash recovery.
// Returns the last job's exit code (0 on success) or a non-nil error.
func (w *Watchdog) Run(ctx context.Context) (finalRC int, finalErr error) {
	// Guard against competing watchdogs on the same session (checks flock first, legacy PID fallback).
	if pid, alive := w.Store.IsWatchdogAlive(); alive && pid != os.Getpid() {
		return 1, fmt.Errorf("%w for session %q (pid %d)", config.ErrWatchdogAlreadyRunning, w.Cfg.Session, pid)
	}
	releaseWatchdogLock, lockErr := w.Store.AcquireWatchdogLock(os.Getpid())
	if lockErr != nil {
		if errors.Is(lockErr, config.ErrWatchdogAlreadyRunning) {
			pid, _ := w.Store.ReadPID()
			return 1, fmt.Errorf("%w for session %q (pid %d)", config.ErrWatchdogAlreadyRunning, w.Cfg.Session, pid)
		}
		return 1, fmt.Errorf("acquire watchdog lock: %w", lockErr)
	}
	defer releaseWatchdogLock()

	// Preserve monotonic job sequence & history across separate sessions in the same state dir.
	prevState, _ := w.Store.LoadState()
	if w.AttachOnly && prevState != nil && prevState.JobSeq > 0 {
		w.jobSeq = prevState.JobSeq
	} else if prevState != nil && prevState.JobSeq > 0 {
		w.jobSeq = prevState.JobSeq + 1
	} else {
		w.jobSeq = 1
	}

	if err := w.Store.SaveConfig(w.Cfg); err != nil {
		return 1, fmt.Errorf("save config: %w", err)
	}
	if err := w.Store.WritePID(os.Getpid()); err != nil {
		return 1, fmt.Errorf("write pid: %w", err)
	}
	defer w.Store.ClearPID()
	// Registered AFTER ClearPID and releaseWatchdogLock so LIFO order runs OnBeforeExit FIRST
	// (eliminates any window where watchdog.pid/lock is gone before supervision unit is removed).
	defer func() {
		if w.OnBeforeExit != nil {
			w.OnBeforeExit(finalRC, finalErr)
		}
	}()

	w.Store.CleanupStaleAcks(24 * time.Hour)
	if w.standbyWakeCh == nil {
		w.standbyWakeCh = make(chan struct{}, 1)
	}

	wakeCh, stopWake := subscribeWakeSignal()
	defer stopWake()

	st := &config.SessionState{
		Session:        w.Cfg.Session,
		RunID:          w.Cfg.RunID,
		Status:         "starting",
		VMState:        "starting",
		ControlVersion: config.ControlProtocolVersion,
		JobSeq:         w.jobSeq,
		IdleTimeoutSec: w.Cfg.IdleTimeoutSec,
	}
	if prevState != nil {
		if len(prevState.JobHistory) > 0 {
			st.JobHistory = prevState.JobHistory
		}
		st.Rotations = prevState.Rotations
		// H2 + C1: Carry forward Standby & NeedsDeltaRestore so a failed attach never erases them!
		st.Standby = prevState.Standby
		st.NeedsDeltaRestore = prevState.NeedsDeltaRestore
	}
	defer func() {
		if errors.Is(finalErr, context.Canceled) || errors.Is(finalErr, ErrLocalNetworkOffline) || errors.Is(finalErr, colab.ErrExecLockBusy) {
			// Local detach or retryable offline/lock failure: stop any in-flight standby racer
			// so no goroutine/unrecorded VM leaks, while leaving any recorded standby intact in state.json.
			_ = w.cancelStandbyAcquire(true)
			return
		}
		// H2: On ANY terminal or fatal exit where this watchdog owns a standby, stop it so zero CUs leak!
		// (When attach fails before taking ownership, w.standby is nil and prevState.Standby stays preserved in state.json.)
		if w.standby != nil {
			w.cleanupStandby(context.Background(), st, "watchdog exiting")
		} else {
			_ = w.cancelStandbyAcquire(true)
		}
	}()
	w.refreshQueueMeta(st)
	_ = w.Store.SaveState(st)

	attached := false
	skipInitialWait := false
	lastExitCode := 0
	if w.AttachOnly || w.AttachIfRunning {
		var attachErr error
		attached, skipInitialWait, attachErr = w.attachToLiveVM(ctx, prevState, st)
		if attachErr != nil {
			if errors.Is(attachErr, context.Canceled) || ctx.Err() != nil {
				st.Status = "detached"
				_ = w.Store.SaveState(st)
				return 0, ctx.Err()
			}
			// Preserve prior VMState on failed attach (never mark a live VM as stopped!).
			if prevState != nil && prevState.VMState != "" {
				st.VMState = prevState.VMState
			}
			if errors.Is(attachErr, ErrLocalNetworkOffline) {
				st.Status = "network_offline"
			} else {
				st.Status = "failed"
			}
			st.LastError = attachErr.Error()
			_ = w.Store.SaveState(st)
			return 1, attachErr
		}
		if attached && st.Status == "bootstrap_failed" {
			lastExitCode = 1
		}
	}

	if !attached {
		// Preserve prior vm_acquired_at if ProvisionAndLaunch reuses the exact same warm VM
		// without calling acquireVM (acquireVM overwrites vmAcquiredAt on any fresh allocation).
		if prevState != nil && prevState.VMAcquiredAt != "" {
			prevColabSess := prevState.ColabSession
			if prevColabSess == "" {
				prevColabSess = w.Cfg.Session
			}
			if prevColabSess == w.colabSession() {
				if parsed, pErr := time.Parse(time.RFC3339, prevState.VMAcquiredAt); pErr == nil {
					w.vmAcquiredAt = parsed
					w.vmAcquiredAtEstimated = false
					w.earlyLossCleared = w.now().Sub(parsed) >= 5*time.Minute
				}
			}
		}
		if err := w.SeedCodeArchive(ctx); err != nil {
			if errors.Is(err, context.Canceled) || ctx.Err() != nil {
				st.Status = "cancelled"
				st.VMState = "stopped"
				_ = w.Store.SaveState(st)
				return 0, ctx.Err()
			}
			st.Status = "failed"
			st.VMState = "stopped"
			st.LastError = err.Error()
			_ = w.Store.SaveState(st)
			w.notify("Seed Failed", err.Error(), notify.LevelError)
			return 1, err
		}

		if err := w.ProvisionAndLaunch(ctx, false); err != nil {
			if errors.Is(err, context.Canceled) || ctx.Err() != nil {
				st.Status = "cancelled"
				st.VMState = "stopped"
				_ = w.Store.SaveState(st)
				return 0, ctx.Err()
			}
			if errors.Is(err, ErrLocalNetworkOffline) {
				if prevState != nil && prevState.VMState != "" {
					st.VMState = prevState.VMState
				}
				st.Status = "network_offline"
				st.LastError = err.Error()
				_ = w.Store.SaveState(st)
				return 1, err
			}
			var bfErr *bootstrapFailedVMAliveError
			if errors.As(err, &bfErr) && w.shouldHoldOnBootstrapFailure() {
				w.enterBootstrapFailedHold(ctx, st, bfErr, true)
				lastExitCode = 1
			} else {
				if errors.As(err, &bfErr) && w.colabSession() != "" {
					w.logf("bootstrap failed without --idle-timeout/--keep; stopping live VM %s to avoid idle billing...", w.colabSession())
					_ = w.activeClient().StopSession(ctx, w.colabSession())
				}
				st.Status = "failed"
				st.VMState = "stopped"
				st.LastError = err.Error()
				_ = w.Store.SaveState(st)
				w.notify("Startup Failed", err.Error(), notify.LevelError)
				return 1, err
			}
		} else {
			if w.vmAcquiredAt.IsZero() {
				w.vmAcquiredAt = w.now().UTC()
			}
			st.Account = w.Cfg.Account
			st.ColabSession = w.Cfg.ColabSession
			st.GPUName = w.gpuName
			st.VRAMGB = w.vramGB
			st.VMAcquiredAt = w.vmAcquiredAtRFC3339()
			w.startNewJobRecord(st, fmt.Sprintf("job-%03d", w.jobSeq), w.Cfg.JobName)
			st.LastHeartbeatAt = w.now().Format(time.RFC3339)
			w.refreshCURate(ctx, st)
			w.refreshQueueMeta(st)
			_ = w.Store.SaveState(st)
			w.notify("Started", fmt.Sprintf("Session %q running (run_id=%s, sync=%s)", w.Cfg.Session, w.Cfg.RunID, remoteLabel(w.Cfg)), notify.LevelInfo)
		}
	}

	// Tick at min(poll_interval, heartbeat_interval) so every probe also refreshes Colab's Jupyter kernel liveness.
	tickSec := w.Cfg.PollInterval
	if w.Cfg.HeartbeatInterval < tickSec {
		tickSec = w.Cfg.HeartbeatInterval
	}
	if tickSec < 1 {
		tickSec = 1
	}

	consecutiveFailures := 0
	lastLogTail := ""
	lastProbeTime := w.now()

	for {
		// Handle any queued control commands immediately before waiting.
		prevStateBeforeCmd := st.VMState
		if w.processControlCommands(ctx, st) {
			return w.stopFromIdle(ctx, st, lastExitCode, "idle hold released")
		}
		if prevStateBeforeCmd != "running" && st.VMState == "running" {
			consecutiveFailures = 0
			lastLogTail = ""
			lastProbeTime = w.now()
			lastExitCode = 0
		}

		// If a non-blocking replace or cancel transition is in progress, poll it at short
		// intervals (3s) so the Jupyter kernel stays responsive, heartbeats remain fresh,
		// superseding commands (--no-sync / --force) apply immediately, and the old job is
		// NEVER misclassified as an unexpected crash.
		if st.PendingTransition != nil {
			pollDur := w.StopPollInterval
			if pollDur <= 0 {
				pollDur = 3 * time.Second
			}
			if w.networkOffline && pollDur < 15*time.Second {
				pollDur = 15 * time.Second
			}
			woken, ok := w.waitForTick(ctx, pollDur, wakeCh, false)
			if !ok {
				w.logf("watchdog interrupted locally during %s transition (VM left intact unless stopped via `colab-runner stop`)", st.PendingTransition.Action)
				st.Status = "detached"
				_ = w.Store.SaveState(st)
				return 0, ctx.Err()
			}
			if woken {
				if w.processControlCommands(ctx, st) {
					return w.stopFromIdle(ctx, st, lastExitCode, "idle hold released")
				}
				if st.PendingTransition == nil {
					consecutiveFailures = 0
					lastLogTail = ""
					lastProbeTime = w.now()
					continue
				}
			}
			if st.PendingTransition.Action == config.ActionRotate {
				w.heartbeatStandby(ctx, st, false, tickSec)
			}
			exitNow, exitRC, exitErr := w.stepPendingTransition(ctx, st, &consecutiveFailures, &lastExitCode)
			if exitNow {
				return exitRC, exitErr
			}
			if st.PendingTransition == nil {
				consecutiveFailures = 0
				lastLogTail = ""
				lastProbeTime = w.now()
			}
			continue
		}

		// While holding a live VM after a Drive auth bootstrap failure, watch local rclone.conf
		// and automatically re-upload fresh credentials + retry bootstrap once updated.
		if w.bootstrapHold && w.bootstrapHoldAuthErr && !w.Cfg.NoDriveSync && !w.networkOffline {
			recovered, vmDied := w.maybeRetryBootstrapFromRefreshedDriveConf(ctx, st)
			if vmDied {
				return w.handleIdleVMLost(ctx, st, lastExitCode)
			}
			if recovered {
				consecutiveFailures = 0
				lastLogTail = ""
				lastProbeTime = w.now()
				lastExitCode = 0
				continue
			}
		}

		// If idle (and not held after a failed bootstrap) and an unpaused queued job exists, launch it immediately.
		if st.VMState == "idle" && !w.bootstrapHold && !w.networkOffline {
			launched, err := w.tryPopAndLaunchQueued(ctx, st)
			if err != nil {
				w.logf("failed to launch queued job: %v", err)
				_, _ = w.Store.SetQueuePaused(true, err.Error())
				w.refreshQueueMeta(st)
				st.LastError = err.Error()
				_ = w.Store.SaveState(st)
			} else if launched {
				consecutiveFailures = 0
				lastLogTail = ""
				lastProbeTime = w.now()
			}
		}

		// Advance non-blocking proactive VM pre-acquisition / standby bootstrap / immediate cutover.
		if w.stepStandby(ctx, st) {
			continue
		}

		// If idle and TTL expired (and we have connectivity to actually call `colab stop`), stop VM cleanly to 0.00/hr!
		if st.VMState == "idle" && !w.networkOffline && !w.idleExpiresAt.IsZero() && !w.now().Before(w.idleExpiresAt) {
			return w.stopFromIdle(ctx, st, lastExitCode, "idle timeout expired")
		}

		if skipInitialWait {
			skipInitialWait = false
		} else {
			waitDur := time.Duration(tickSec) * time.Second
			if w.networkOffline && waitDur < 30*time.Second {
				waitDur = 30 * time.Second
			}
			if w.SleepFn == nil {
				elapsed := w.now().Sub(lastProbeTime)
				if elapsed > 0 && elapsed < waitDur {
					waitDur -= elapsed
				}
			}
			if st.VMState == "idle" && !w.networkOffline && !w.idleExpiresAt.IsZero() {
				rem := w.idleExpiresAt.Sub(w.now())
				if rem < waitDur && rem > 0 {
					waitDur = rem
				}
			}
			cappedForConfCheck := false
			if w.bootstrapHold && w.bootstrapHoldAuthErr && !w.Cfg.NoDriveSync && !w.networkOffline && !w.bootstrapHoldNextConfCheck.IsZero() {
				confRem := w.bootstrapHoldNextConfCheck.Sub(w.now())
				if confRem > 0 && confRem < waitDur {
					waitDur = confRem
					cappedForConfCheck = true
				}
			}
			cappedForStandby := false
			if w.standby != nil && w.standby.State == standbyStateBootstrapping && !w.networkOffline {
				sbPoll := w.standbyBootstrapPollInterval()
				if sbPoll > 0 && sbPoll < waitDur {
					waitDur = sbPoll
					cappedForStandby = true
				}
			}

			woken, ok := w.waitForTick(ctx, waitDur, wakeCh, st.VMState == "idle" && !w.bootstrapHold)
			if !ok {
				w.logf("watchdog interrupted locally (VM left intact unless stopped via `colab-runner stop`)")
				st.Status = "detached"
				_ = w.Store.SaveState(st)
				return 0, ctx.Err()
			}

			// Process any control commands that woke us up.
			prevStateAfterWake := st.VMState
			if w.processControlCommands(ctx, st) {
				return w.stopFromIdle(ctx, st, lastExitCode, "idle hold released")
			}
			if prevStateAfterWake != "running" && st.VMState == "running" {
				consecutiveFailures = 0
				lastLogTail = ""
				lastProbeTime = w.now()
				lastExitCode = 0
			}

			// If a control command just started a non-blocking replace/cancel transition,
			// loop directly into the transition poller instead of running a normal job probe.
			if st.PendingTransition != nil {
				continue
			}

			// Advance non-blocking standby state machine right after waking (e.g. standby acquired or bootstrap poll tick).
			if w.stepStandby(ctx, st) {
				continue
			}

			// Re-check local rclone.conf immediately after waking from the watch timer.
			if w.bootstrapHold && w.bootstrapHoldAuthErr && !w.Cfg.NoDriveSync && !w.networkOffline {
				recovered, vmDied := w.maybeRetryBootstrapFromRefreshedDriveConf(ctx, st)
				if vmDied {
					return w.handleIdleVMLost(ctx, st, lastExitCode)
				}
				if recovered {
					consecutiveFailures = 0
					lastLogTail = ""
					lastProbeTime = w.now()
					lastExitCode = 0
					continue
				}
			}

			// If woken early (e.g., by `hold`, `queue add`, standby wake/poll, or the 30s rclone.conf watch tick),
			// don't spam remote probes faster than tickSec.
			if (woken || cappedForConfCheck || cappedForStandby) && w.SleepFn == nil && w.now().Sub(lastProbeTime) < time.Duration(tickSec)*time.Second {
				continue
			}

			// Re-check idle expiry right before polling.
			if st.VMState == "idle" && !w.networkOffline && !w.idleExpiresAt.IsZero() && !w.now().Before(w.idleExpiresAt) {
				return w.stopFromIdle(ctx, st, lastExitCode, "idle timeout expired")
			}
		}

		// Probe remote VM (keeps Colab Jupyter kernel alive in BOTH `running` AND `idle` states!).
		lastProbeTime = w.now()
		probeCode := colab.BuildProbePython(w.Cfg.Workdir, 100)
		res := w.activeClient().ExecPython(ctx, w.colabSession(), probeCode, 45)
		probe, parseErr := colab.ParseProbeOutput(res.Stdout)

		if !res.OK() || parseErr != nil {
			_ = w.Store.SaveLastErrorLog("health/heartbeat probe", res.ExitCode, res.Stdout, res.Stderr, firstNonNilErr(res.Err, parseErr))
			errDetail := summarizeCmdError(res, parseErr, 300)

			// Local DNS / network outage: NEVER count toward VM death or trigger reprovision!
			if colab.IsLocalNetworkError(res, parseErr) {
				w.markNetworkOffline(st, errDetail)
				continue
			}

			consecutiveFailures++
			w.logf("health/heartbeat probe failed (%d/%d): %s", consecutiveFailures, w.Cfg.FailureThreshold, truncate(errDetail, 180))

			if consecutiveFailures < w.Cfg.FailureThreshold {
				continue
			}

			// Cross-check backend session list before declaring VM dead (protects scarce GPUs from transient blips).
			exists, uncertain := w.activeClient().SessionExists(ctx, w.colabSession())
			aliveLimit := maxInt(w.Cfg.FailureThreshold*3, 6)
			if exists && consecutiveFailures < aliveLimit {
				w.logf("VM still listed on Colab backend (likely transient network/kernel stall); retrying before reprovision (%d/%d)", consecutiveFailures, aliveLimit)
				continue
			}
			if uncertain {
				// Colab API itself is unreachable (local offline / DNS outage): pause cleanly until connectivity returns!
				consecutiveFailures = 0
				w.markNetworkOffline(st, "cannot reach Colab API: "+errDetail)
				continue
			}

			// If VM died/was preempted while IDLE with no runnable work, do NOT reprovision a new VM just to sit idle!
			if st.VMState == "idle" {
				return w.handleIdleVMLost(ctx, st, lastExitCode)
			}

			// Record early (<5m) Colab preemption on the account even if MaxRestarts is already
			// exhausted, so sibling sessions immediately back off and drop to single-racer mode.
			var earlyPreemptState colab.AccountPreemptState
			var earlyCooldown time.Duration
			var earlyLived time.Duration
			isEarlyLoss := false
			if !w.vmAcquiredAt.IsZero() && !w.vmAcquiredAtEstimated {
				earlyLived = w.now().Sub(w.vmAcquiredAt).Round(time.Second)
				if earlyLived >= 0 && earlyLived < 5*time.Minute {
					isEarlyLoss = true
					earlyPreemptState, earlyCooldown = colab.RecordAccountEarlyLoss(
						w.accountLockRoot(),
						w.Cfg.EffectiveAccount(),
						w.now(),
						fmt.Sprintf("VM vanished %s after acquisition (%s)", earlyLived, truncate(errDetail, 120)),
					)
					w.earlyLossCount = earlyPreemptState.ConsecutiveLosses
				}
				// Reset immediately so a failed recovery attempt cannot double-record the same lost VM.
				w.vmAcquiredAt = time.Time{}
				w.vmAcquiredAtEstimated = false
			}

			// If a standby VM is ready, pre-bootstrapping, or just acquired, fail over immediately
			// instead of waiting through fresh GPU acquisition (and never leak an in-flight standby racer!).
			if handled, enteredHold := w.failoverToStandbyOnPrimaryLoss(ctx, st); handled {
				consecutiveFailures = 0
				w.networkOffline = false
				lastLogTail = ""
				lastProbeTime = w.now()
				if enteredHold {
					lastExitCode = 1
				}
				continue
			}

			// VM died, was preempted, or kernel permanently wedged while running a job -> auto-recover!
			if st.Restarts >= w.Cfg.MaxRestarts {
				w.cleanupStandby(ctx, st, "primary VM lost and max restarts exceeded")
				msg := fmt.Sprintf("VM lost and max restarts (%d) exceeded. Last log:\n%s", w.Cfg.MaxRestarts, truncate(lastLogTail, 300))
				w.logf("FATAL: %s", msg)
				st.Status = "failed"
				st.VMState = "stopped"
				st.LastError = msg
				_ = w.Store.SaveState(st)
				w.notify("Max Restarts Exceeded", msg, notify.LevelError)
				return 1, fmt.Errorf("%s", msg)
			}

			st.Restarts++
			st.Status = "recovering"
			st.VMState = "recovering"
			st.LastError = truncate(errDetail, 300)
			_ = w.Store.SaveState(st)

			backoff := time.Duration(minInt(st.Restarts*5, 30)) * time.Second
			if isEarlyLoss {
				backoff = earlyCooldown
				earlyMsg := fmt.Sprintf("early VM loss/preemption detected (lived %s on account=%q gpu=%q colab_session=%q; Colab reclaimed assignment without local unassign, streak=%d) — backing off %s and enforcing single-racer mode on account %q before re-acquiring (attempt %d/%d)...",
					earlyLived, w.Cfg.EffectiveAccount(), dashEmpty(st.GPUName), w.colabSession(), earlyPreemptState.ConsecutiveLosses, backoff.Round(time.Second), w.Cfg.EffectiveAccount(), st.Restarts, w.Cfg.MaxRestarts)
				w.logf("WARN: %s", earlyMsg)
				st.LastError = truncate(earlyMsg, 400)
				_ = w.Store.SaveState(st)
				w.notify("VM Disconnected — Auto-Resuming (Early Preemption)", earlyMsg, notify.LevelWarning)
			} else {
				w.logf("VM disconnected/unhealthy — auto-resuming (attempt %d/%d)...", st.Restarts, w.Cfg.MaxRestarts)
				w.notify(
					"VM Disconnected — Auto-Resuming",
					fmt.Sprintf("Attempt %d/%d. Reprovisioning VM and restoring %s.\nLast output: %s", st.Restarts, w.Cfg.MaxRestarts, remoteLabel(w.Cfg), truncate(lastLine(lastLogTail), 140)),
					notify.LevelWarning,
				)
			}

			// Backoff briefly before reprovisioning.
			if !w.sleep(ctx, backoff) {
				return 0, ctx.Err()
			}
			if isEarlyLoss {
				w.markSleptPreemptCooldown(w.Cfg.EffectiveAccount(), earlyPreemptState.CooldownUntil)
			}

			if err := w.ProvisionAndLaunch(ctx, true); err != nil {
				if errors.Is(err, errLocalNetworkOffline) {
					st.Restarts--
					st.VMState = "running"
					consecutiveFailures = 0
					w.markNetworkOffline(st, "local network offline during recovery; pausing without reprovision")
					continue
				}
				var bfErr *bootstrapFailedVMAliveError
				if errors.As(err, &bfErr) && w.shouldHoldOnBootstrapFailure() {
					w.enterBootstrapFailedHold(ctx, st, bfErr, true)
					consecutiveFailures = 0
					w.networkOffline = false
					lastExitCode = 1
					continue
				}
				w.logf("recovery attempt %d failed: %v", st.Restarts, err)
				st.LastError = err.Error()
				_ = w.Store.SaveState(st)
				// Keep consecutiveFailures >= threshold so next loop retries recovery until MaxRestarts.
				continue
			}

			consecutiveFailures = 0
			w.networkOffline = false
			st.Status = "running"
			st.VMState = "running"
			st.Account = w.Cfg.Account
			st.ColabSession = w.Cfg.ColabSession
			st.GPUName = w.gpuName
			st.VRAMGB = w.vramGB
			if acq := w.vmAcquiredAtRFC3339(); acq != "" {
				st.VMAcquiredAt = acq
			}
			st.LastError = ""
			st.LastHeartbeatAt = w.now().Format(time.RFC3339)
			w.refreshCURate(ctx, st)
			if w.reattachedToRunningJob {
				st.Restarts--
				w.reattachedToRunningJob = false
				_ = w.Store.SaveState(st)
				w.logf("reattached to live running VM without reprovisioning (gpu=%s)", dashEmpty(st.GPUName))
				w.notify("Reattached to Live VM", fmt.Sprintf("Existing VM %q recovered with active job intact; resumed monitoring without reprovision.", w.Cfg.Session), notify.LevelInfo)
				continue
			}
			_ = w.Store.SaveState(st)
			w.logf("auto-resume succeeded on fresh VM (restart #%d)", st.Restarts)
			w.notify("Auto-Resumed", fmt.Sprintf("Recovered on fresh VM (restart #%d/%d); workdir restored.", st.Restarts, w.Cfg.MaxRestarts), notify.LevelInfo)
			continue
		}

		// Probe succeeded — kernel heartbeat is fresh!
		consecutiveFailures = 0
		w.clearNetworkOffline(st, fmt.Sprintf("resumed monitoring live VM (vm_state=%s, job_alive=%v)", st.VMState, probe.JobAlive))
		now := w.now()
		if !w.earlyLossCleared && !w.vmAcquiredAt.IsZero() && now.Sub(w.vmAcquiredAt) >= 5*time.Minute {
			w.earlyLossCleared = true
			w.earlyLossCount = 0
			colab.ClearAccountEarlyLoss(w.accountLockRoot(), w.Cfg.EffectiveAccount(), w.vmAcquiredAt)
		}
		st.LastHeartbeatAt = now.Format(time.RFC3339)
		w.noteDriveSyncObserved(st, probe.LastSync)
		if probe.LogTail != "" {
			lastLogTail = probe.LogTail
		}
		if probe.DiskTotalGB > 0 {
			st.DiskTotalGB = probe.DiskTotalGB
			st.DiskUsedGB = probe.DiskUsedGB
			st.DiskFreeGB = probe.DiskFreeGB
			if probe.DiskFreeGB < 10.0 && !w.lowDiskNotified {
				w.lowDiskNotified = true
				w.logf("WARN: low remote disk space on %s: %.1f GiB free (%.1f / %.1f GiB used)", w.Cfg.Workdir, probe.DiskFreeGB, probe.DiskUsedGB, probe.DiskTotalGB)
				w.notify("Low Remote Disk Space", fmt.Sprintf("Session %q has only %.1f GiB free on %s (%.1f / %.1f GiB used).", w.Cfg.Session, probe.DiskFreeGB, w.Cfg.Workdir, probe.DiskUsedGB, probe.DiskTotalGB), notify.LevelWarning)
			}
		}
		_ = w.Store.SaveCachedProbe(&config.CachedProbe{
			CapturedAt:  now.UTC().Format(time.RFC3339),
			JobAlive:    probe.JobAlive,
			SyncAlive:   probe.SyncAlive,
			Restored:    probe.Restored,
			LastSync:    st.LastSyncAt,
			LogFile:     probe.LogFile,
			DiskTotalGB: probe.DiskTotalGB,
			DiskUsedGB:  probe.DiskUsedGB,
			DiskFreeGB:  probe.DiskFreeGB,
		}, probe.LogTail)
		w.refreshQueueMeta(st)

		// Keep any ready standby VM's Jupyter kernel warm alongside primary heartbeats.
		w.heartbeatStandby(ctx, st, true, tickSec)

		// In idle mode (including bootstrap_failed warm hold), heartbeat keeps the VM alive until
		// credentials refresh, new work arrives via replace/queue, or idle TTL expires.
		if st.VMState == "idle" {
			_ = w.Store.SaveState(st)
			remStr := "indefinite (--keep)"
			if !w.idleExpiresAt.IsZero() {
				rem := w.idleExpiresAt.Sub(w.now()).Round(time.Second)
				if rem < 0 {
					rem = 0
				}
				remStr = rem.String()
			}
			diskSuffix := ""
			if probe.DiskTotalGB > 0 {
				diskSuffix = fmt.Sprintf(" disk_free=%.1fGiB", probe.DiskFreeGB)
			}
			if w.bootstrapHold {
				w.logf("bootstrap-failed warm hold heartbeat ok | vm=warm remaining=%s auto_retry_auth=%v queue=%d%s | err: %s",
					remStr, w.bootstrapHoldAuthErr && !w.Cfg.NoDriveSync, st.QueueLen, diskSuffix, truncate(w.bootstrapHoldErr, 120))
			} else {
				w.logf("idle heartbeat ok | vm=warm remaining=%s queue=%d (paused=%v) last_sync=%s%s",
					remStr, st.QueueLen, st.QueuePaused, dashEmpty(st.LastSyncAt), diskSuffix)
			}
			continue
		}

		// Self-heal VM-side sync loop if it ever exited while job is still running.
		if !w.Cfg.NoDriveSync && probe.JobAlive && !probe.SyncAlive {
			w.logf("sync tmux session died while job running; restarting sync loop...")
			_ = w.activeClient().ExecPython(ctx, w.colabSession(), colab.BuildRestartSyncLoopPython(w.Cfg.Workdir), 30)
		}

		// Check whether this specific run finished.
		if !probe.JobAlive {
			if probe.StatusRun == w.Cfg.RunID && probe.ExitCode != nil {
				rc := *probe.ExitCode
				lastExitCode = rc
				st.LastExitCode = &rc
				finishedAt := probe.FinishedAt
				if finishedAt == "" {
					finishedAt = w.now().UTC().Format(time.RFC3339)
				}
				w.logf("job finished with exit code %d (last_sync=%s)", rc, st.LastSyncAt)

				if rc == 0 {
					archiveJob(st, "completed", &rc, finishedAt)

					// Determine whether the session continues (queued work or warm-idle hold) or terminates.
					hasQueuedWork := false
					if q, qErr := w.Store.LoadQueue(); qErr == nil && q != nil && !q.Paused && len(q.Jobs) > 0 {
						hasQueuedWork = true
					}
					sessionContinues := hasQueuedWork || w.Cfg.IdleTimeoutSec > 0 || w.Cfg.KeepOnExit
					if !sessionContinues {
						// Session is done and stopping: release any standby VM too so zero CUs leak!
						w.cleanupStandby(ctx, st, "session completed")
					} else if w.standby != nil && w.standby.State == standbyStateReady {
						// on-job-end cutover: stop old primary & promote ready standby before next job or idle hold!
						w.cutoverStandbyAfterJobExit(ctx, st)
					} else if !hasQueuedWork && w.standby != nil && w.standby.State == standbyStateAcquiring {
						// Entering idle with empty queue: stop background standby acquisition to avoid idle GPU burn.
						w.cleanupStandby(ctx, st, "entering idle with empty queue")
					}

					// Check if another job is waiting in the sequential queue!
					launched, qErr := w.tryPopAndLaunchQueued(ctx, st)
					if qErr != nil {
						w.logf("next queued job failed to launch: %v", qErr)
						_, _ = w.Store.SetQueuePaused(true, qErr.Error())
						st.LastError = qErr.Error()
						w.refreshQueueMeta(st)
						if w.Cfg.IdleTimeoutSec > 0 {
							w.enterIdle(ctx, st, "queued job launch failed; holding VM for inspection")
							w.notify("Queued Job Launch Failed", fmt.Sprintf("Previous job succeeded, but next queued job failed to launch (%v). Holding VM warm.", qErr), notify.LevelWarning)
							continue
						}
					} else if launched {
						consecutiveFailures = 0
						lastLogTail = ""
						continue
					}

					// No queued job to run: hold warm if --idle-timeout > 0, else legacy --keep or auto-stop!
					if w.Cfg.IdleTimeoutSec > 0 {
						w.enterIdle(ctx, st, "job exited 0; awaiting next job or idle timeout")
						w.notify("Completed — Holding VM Idle", fmt.Sprintf("Job exited 0 (restarts=%d). Holding %s warm for %s (expires %s).", st.Restarts, dashEmpty(st.GPUName), config.FormatDurationSec(st.IdleTimeoutSec), w.idleExpiresAt.Format("15:04:05")), notify.LevelSuccess)
						continue
					}

					st.Status = "completed"
					if w.Cfg.KeepOnExit {
						st.VMState = "idle"
					} else {
						st.VMState = "stopped"
					}
					_ = w.Store.SaveState(st)
					usageMsg := w.finishVM(ctx, st)
					w.notify("Completed", fmt.Sprintf("Job exited 0 (restarts=%d). %s", st.Restarts, usageMsg), notify.LevelSuccess)
					return 0, nil
				}

				// Non-zero job exit code.
				if w.Cfg.RetryNonZero && st.Restarts < w.Cfg.MaxRestarts {
					if w.standby != nil && w.standby.State == standbyStateReady {
						w.cutoverStandbyAfterJobExit(ctx, st)
					}
					st.Restarts++
					st.Status = "recovering"
					st.VMState = "recovering"
					_ = w.Store.SaveState(st)
					w.logf("job exited %d with --retry-nonzero enabled; relaunching (attempt %d/%d)...", rc, st.Restarts, w.Cfg.MaxRestarts)
					w.notify("Job Failed — Retrying", fmt.Sprintf("Exit %d; retrying (%d/%d). Tail: %s", rc, st.Restarts, w.Cfg.MaxRestarts, truncate(lastLine(lastLogTail), 140)), notify.LevelWarning)
					if err := w.ProvisionAndLaunch(ctx, false); err != nil {
						var bfErr *bootstrapFailedVMAliveError
						if errors.As(err, &bfErr) && w.shouldHoldOnBootstrapFailure() {
							archiveJob(st, "failed", &rc, finishedAt)
							w.enterBootstrapFailedHold(ctx, st, bfErr, true)
							consecutiveFailures = 0
							lastExitCode = 1
						} else {
							w.logf("retry relaunch failed: %v", err)
						}
					} else {
						st.Account = w.Cfg.Account
						st.ColabSession = w.Cfg.ColabSession
						st.GPUName = w.gpuName
						st.VRAMGB = w.vramGB
						if acq := w.vmAcquiredAtRFC3339(); acq != "" {
							st.VMAcquiredAt = acq
						}
						st.Status = "running"
						st.VMState = "running"
						_ = w.Store.SaveState(st)
					}
					continue
				}

				archiveJob(st, "failed", &rc, finishedAt)
				st.LastError = fmt.Sprintf("job exited with code %d", rc)

				// Check queue policy on non-zero exit: fail-stop by default unless --continue-on-error!
				q, _ := w.Store.LoadQueue()
				willContinueQueue := q != nil && !q.Paused && len(q.Jobs) > 0 && w.Cfg.ContinueOnError
				sessionContinuesAfterFail := willContinueQueue || w.Cfg.IdleTimeoutSec > 0 || w.Cfg.KeepOnExit
				if !sessionContinuesAfterFail {
					w.cleanupStandby(ctx, st, "job failed; stopping session")
				} else if w.standby != nil && w.standby.State == standbyStateReady {
					w.cutoverStandbyAfterJobExit(ctx, st)
				} else if !willContinueQueue && w.standby != nil && w.standby.State == standbyStateAcquiring {
					w.cleanupStandby(ctx, st, "job failed; entering idle")
				}
				if q != nil && !q.Paused && len(q.Jobs) > 0 {
					if w.Cfg.ContinueOnError {
						w.logf("job exited %d with --continue-on-error; advancing to next queued job", rc)
						w.notify("Job Failed — Continuing Queue", fmt.Sprintf("Job exited %d; advancing to next queued job (--continue-on-error).", rc), notify.LevelWarning)
						launched, qErr := w.tryPopAndLaunchQueued(ctx, st)
						if qErr == nil && launched {
							consecutiveFailures = 0
							lastLogTail = ""
							continue
						}
						if qErr != nil {
							w.logf("failed to advance queue: %v", qErr)
							_, _ = w.Store.SetQueuePaused(true, qErr.Error())
						}
					} else {
						w.logf("job exited %d; fail-stopping and pausing %d queued job(s) to protect GPU CUs", rc, len(q.Jobs))
						_, _ = w.Store.SetQueuePaused(true, fmt.Sprintf("paused after job %s exited %d", w.Cfg.RunID, rc))
					}
				}
				w.refreshQueueMeta(st)

				if w.Cfg.IdleTimeoutSec > 0 {
					w.enterIdle(ctx, st, fmt.Sprintf("job exited %d; holding VM for inspection", rc))
					w.notify("Job Failed — Holding VM Idle", fmt.Sprintf("Job exited %d (workdir synced, queue paused). Holding VM warm for %s (expires %s).\nTail: %s",
						rc, config.FormatDurationSec(st.IdleTimeoutSec), w.idleExpiresAt.Format("15:04:05"), truncate(lastLine(lastLogTail), 140)), notify.LevelError)
					continue
				}

				st.Status = "failed"
				if w.Cfg.KeepOnExit {
					st.VMState = "idle"
				} else {
					st.VMState = "stopped"
				}
				_ = w.Store.SaveState(st)
				usageMsg := w.finishVM(ctx, st)
				w.notify("Job Failed", fmt.Sprintf("Job exited %d (workdir synced). %s\nTail: %s", rc, usageMsg, truncate(lastLine(lastLogTail), 160)), notify.LevelError)
				return rc, nil
			}

			// Belt-and-suspenders guard: only treat missing tmux job as an unexpected crash
			// when we genuinely expect an active job to be running (never during/after an intentional replace or cancel).
			if st.VMState != "running" || st.CurrentJob == nil || st.PendingTransition != nil {
				continue
			}

			// Job tmux session vanished WITHOUT writing status.json for this run (e.g., OOM-killed tmux or kernel reset)!
			w.logf("job tmux session missing without status.json — treating as unexpected crash")
			if st.Restarts >= w.Cfg.MaxRestarts {
				w.cleanupStandby(ctx, st, "job crashed and max restarts exceeded")
				msg := fmt.Sprintf("job vanished without exit status and max restarts (%d) exceeded", w.Cfg.MaxRestarts)
				st.Status = "failed"
				st.VMState = "stopped"
				st.LastError = msg
				_ = w.Store.SaveState(st)
				w.notify("Job Crashed", msg, notify.LevelError)
				return 1, fmt.Errorf("%s", msg)
			}
			st.Restarts++
			st.Status = "recovering"
			st.VMState = "recovering"
			_ = w.Store.SaveState(st)
			w.notify("Job Crashed — Relaunching", fmt.Sprintf("tmux job vanished unexpectedly; relaunching (%d/%d)", st.Restarts, w.Cfg.MaxRestarts), notify.LevelWarning)
			if err := w.ProvisionAndLaunch(ctx, false); err != nil {
				var bfErr *bootstrapFailedVMAliveError
				if errors.As(err, &bfErr) && w.shouldHoldOnBootstrapFailure() {
					archiveJob(st, "crashed", nil, w.now().UTC().Format(time.RFC3339))
					w.enterBootstrapFailedHold(ctx, st, bfErr, true)
					consecutiveFailures = 0
					lastExitCode = 1
				} else {
					w.logf("relaunch failed: %v", err)
				}
			} else {
				st.Account = w.Cfg.Account
				st.ColabSession = w.Cfg.ColabSession
				st.GPUName = w.gpuName
				st.VRAMGB = w.vramGB
				if acq := w.vmAcquiredAtRFC3339(); acq != "" {
					st.VMAcquiredAt = acq
				}
				st.Status = "running"
				st.VMState = "running"
				_ = w.Store.SaveState(st)
			}
			continue
		}

		_ = w.Store.SaveState(st)
		diskSuffix := ""
		if probe.DiskTotalGB > 0 {
			diskSuffix = fmt.Sprintf(" disk_free=%.1fGiB", probe.DiskFreeGB)
		}
		w.logf("heartbeat ok | job=alive sync=%v last_sync=%s restarts=%d queue=%d%s | tail: %s",
			probe.SyncAlive, dashEmpty(st.LastSyncAt), st.Restarts, st.QueueLen, diskSuffix, truncate(lastLine(probe.LogTail), 100))

		// Immediately check pre-acquire / standby progression right after a healthy heartbeat!
		if w.stepStandby(ctx, st) {
			continue
		}
	}
}

func (w *Watchdog) handleIdleVMLost(ctx context.Context, st *config.SessionState, lastExitCode int) (int, error) {
	w.cleanupStandby(ctx, st, "primary idle VM lost")
	wasBootstrapHold := w.bootstrapHold
	holdErr := w.bootstrapHoldErr
	w.clearBootstrapFailedHold()

	usageRes := w.activeClient().UsageRaw(ctx)
	summary := compactUsage(usageRes.Stdout)
	w.logf("final usage | %s", summary)
	st.VMState = "stopped"
	st.IdleSince = ""
	st.IdleExpiresAt = ""
	st.CURate = colab.ParseUsageRate(usageRes.Stdout)

	if wasBootstrapHold {
		w.logf("held VM disconnected/terminated by Colab during bootstrap_failed warm hold (last_error=%s); exiting.", truncate(holdErr, 200))
		st.Status = "failed"
		st.LastError = truncate(holdErr, 500)
		_ = w.Store.SaveState(st)
		w.notify(
			"Held VM Lost During Bootstrap Failure",
			fmt.Sprintf("Warm VM %q was reclaimed by Colab while waiting for bootstrap recovery (%s). %s", w.Cfg.Session, truncate(holdErr, 180), summary),
			notify.LevelError,
		)
		return 1, nil
	}

	w.logf("idle VM disconnected/terminated by Colab; exiting cleanly without reprovisioning.")
	st.Status = "stopped"
	_ = w.Store.SaveState(st)
	w.notify("Idle VM Ended", fmt.Sprintf("Warm VM %q was released by Colab while idle. %s", w.Cfg.Session, summary), notify.LevelInfo)
	return lastExitCode, nil
}

func (w *Watchdog) stopFromIdle(ctx context.Context, st *config.SessionState, exitCode int, reason string) (int, error) {
	w.cleanupStandby(ctx, st, reason)
	doSync := !w.Cfg.NoDriveSync
	if w.pendingCutoverDeltaRestore || (st != nil && st.NeedsDeltaRestore) {
		w.logf("skipping outbound Drive sync on promoted standby before delta restore (protects newer Drive checkpoints)")
		doSync = false
	}
	if w.bootstrapHold && (w.lastKnownRestored == nil || !*w.lastKnownRestored) {
		doSync = false
	}
	w.clearBootstrapFailedHold()
	if doSync {
		w.logf("%s; running final Drive sync and stopping VM %s to verify 0.00/hr...", reason, w.Cfg.Session)
	} else {
		w.logf("%s; stopping VM %s to verify 0.00/hr...", reason, w.Cfg.Session)
	}
	st.VMState = "stopping"
	st.PendingTransition = nil
	_ = w.Store.SaveState(st)

	lastPhase := ""
	var lastProg time.Time
	_, stopErr := RunDetachedStopOp(ctx, w.activeClient(), w.colabSession(), colab.StopOpOptions{
		Kind:         "stop",
		Workdir:      w.Cfg.Workdir,
		StopJob:      true,
		StopSyncLoop: true,
		DoSync:       doSync,
		KillPrevOp:   true,
	}, 30*time.Minute, w.sleep, func(s *colab.StopOpStatus) {
		now := w.now()
		if s.Phase != lastPhase || now.Sub(lastProg) >= 30*time.Second {
			lastPhase = s.Phase
			lastProg = now
			detail := s.Detail
			if s.Phase == "syncing" && s.LogTail != "" {
				detail = s.LogTail
			}
			w.logf("idle shutdown: phase=%s | %s", s.Phase, dashEmpty(truncate(detail, 140)))
		}
	})
	if stopErr != nil {
		w.logf("WARN: final idle shutdown sync failed: %v", stopErr)
	}

	res := w.activeClient().StopSession(ctx, w.colabSession())
	usageMsg := ""
	if !res.OK() {
		_ = w.Store.SaveLastErrorLog("colab stop (idle shutdown)", res.ExitCode, res.Stdout, res.Stderr, res.Err)
		w.logf("WARN: colab stop failed: %s (full output: %s)", summarizeCmdError(res, nil, 300), w.Store.LastErrorLogPath)
		usageMsg = "WARN: failed to stop VM automatically — check `colab sessions`!"
	} else {
		u := w.activeClient().UsageRaw(ctx)
		summary := compactUsage(u.Stdout)
		st.CURate = colab.ParseUsageRate(u.Stdout)
		w.logf("VM stopped after idle | %s", summary)
		usageMsg = "VM stopped. " + summary
	}

	st.Status = "stopped"
	st.VMState = "stopped"
	st.IdleSince = ""
	st.IdleExpiresAt = ""
	st.PendingTransition = nil
	_ = w.Store.SaveState(st)
	w.notify("Idle Hold Ended — VM Stopped", fmt.Sprintf("Session %q (%s). %s", w.Cfg.Session, reason, usageMsg), notify.LevelInfo)
	return exitCode, nil
}

func (w *Watchdog) finishVM(ctx context.Context, st *config.SessionState) string {
	w.cleanupStandby(ctx, st, "session finishing")
	if w.Cfg.KeepOnExit {
		w.logf("--keep set: leaving VM %s running", w.Cfg.Session)
		return "VM kept running (--keep)."
	}
	w.logf("stopping VM %s to stop billing...", w.colabSession())
	res := w.activeClient().StopSession(ctx, w.colabSession())
	if !res.OK() {
		_ = w.Store.SaveLastErrorLog("colab stop (finish)", res.ExitCode, res.Stdout, res.Stderr, res.Err)
		w.logf("WARN: colab stop failed: %s (full output: %s)", summarizeCmdError(res, nil, 300), w.Store.LastErrorLogPath)
		return "WARN: failed to stop VM automatically — check `colab sessions`!"
	}
	u := w.activeClient().UsageRaw(ctx)
	summary := compactUsage(u.Stdout)
	if st != nil {
		st.CURate = colab.ParseUsageRate(u.Stdout)
		_ = w.Store.SaveState(st)
	}
	w.logf("VM stopped | %s", summary)
	return "VM stopped. " + summary
}

// GracefulStop stops any running local watchdog, clears any pending job queue,
// flushes a final Drive sync on the VM, terminates the Colab VM, verifies billing rate,
// and sends a Stopped notification. Always performs full teardown for billing safety.
func GracefulStop(ctx context.Context, session string, store *config.SessionStore, client colab.Client, notifier *notify.Notifier, doSync bool, out io.Writer) error {
	return GracefulStopWithOptions(ctx, session, store, client, notifier, StopOptions{
		DoSync:  doSync,
		Timeout: 30 * time.Minute,
	}, out)
}

// GracefulStopWithOptions performs full teardown using a non-blocking detached remote stop/sync worker.
func GracefulStopWithOptions(ctx context.Context, session string, store *config.SessionStore, client colab.Client, notifier *notify.Notifier, opts StopOptions, out io.Writer) error {
	if out == nil {
		out = os.Stdout
	}
	if opts.Timeout <= 0 {
		opts.Timeout = 30 * time.Minute
	}
	// 1. Stop local watchdog process if alive.
	if pid, alive := store.IsWatchdogAlive(); alive && pid != os.Getpid() {
		_, _ = fmt.Fprintf(out, "Stopping local watchdog (pid %d)...\n", pid)
		_ = config.TerminateProcess(pid)
		for range 10 {
			if _, still := store.IsWatchdogAlive(); !still {
				break
			}
			time.Sleep(500 * time.Millisecond)
		}
		store.ClearPID()
	}

	// 2. Clear any pending queued jobs so nothing remains dangling.
	if cleared, err := store.ClearQueue(); err == nil && cleared > 0 {
		_, _ = fmt.Fprintf(out, "Cleared %d pending queued job(s).\n", cleared)
	}

	workdir := config.DefaultWorkdir
	colabSess := session
	if cfg, err := store.LoadConfig(); err == nil && cfg != nil {
		if cfg.Workdir != "" {
			workdir = cfg.Workdir
		}
		if eff := cfg.EffectiveColabSession(); eff != "" {
			colabSess = eff
		}
	}
	stPrev, _ := store.LoadState()
	if colabSess == session {
		if stPrev != nil && stPrev.ColabSession != "" {
			colabSess = stPrev.ColabSession
		}
	}

	// 3. Gracefully (or force) stop remote tmux job + final locked sync via detached worker if VM is active.
	exists, _ := client.SessionExists(ctx, colabSess)
	if !exists && colabSess != session {
		if altExists, _ := client.SessionExists(ctx, session); altExists {
			colabSess = session
			exists = true
		}
	}
	doPrimarySync := opts.DoSync
	if stPrev != nil && stPrev.NeedsDeltaRestore {
		_, _ = fmt.Fprintf(out, "Skipping outbound Drive sync on promoted standby before delta restore (protects newer Drive checkpoints).\n")
		doPrimarySync = false
	}

	var primaryStopErr error
	if exists {
		if doPrimarySync {
			_, _ = fmt.Fprintf(out, "Stopping remote job and flushing final Drive sync on %q (force=%v)...\n", colabSess, opts.Force)
		} else {
			_, _ = fmt.Fprintf(out, "Stopping remote job on %q (skipping Drive sync, force=%v)...\n", colabSess, opts.Force)
		}
		lastPhase := ""
		var lastProg time.Time
		_, stopErr := RunDetachedStopOp(ctx, client, colabSess, colab.StopOpOptions{
			Kind:         "stop",
			Workdir:      workdir,
			StopJob:      true,
			StopSyncLoop: true,
			DoSync:       doPrimarySync,
			Force:        opts.Force,
			GraceSec:     opts.GraceSec,
			KillPrevOp:   true,
		}, opts.Timeout, nil, func(s *colab.StopOpStatus) {
			now := time.Now()
			if s.Phase != lastPhase || now.Sub(lastProg) >= 15*time.Second {
				lastPhase = s.Phase
				lastProg = now
				detail := s.Detail
				if s.Phase == "syncing" && s.LogTail != "" {
					detail = s.LogTail
				}
				if s.Phase != "done" && detail != "" {
					_, _ = fmt.Fprintf(out, "  [stop] phase=%s: %s\n", s.Phase, truncate(detail, 140))
				}
			}
		})
		if stopErr != nil {
			_, _ = fmt.Fprintf(out, "WARN: remote shutdown/sync error: %v\n", stopErr)
		} else {
			_, _ = fmt.Fprintf(out, "Remote shutdown & sync complete.\n")
		}

		// 4. Stop the Colab VM (H3: do NOT return early before stopping any standby VM!).
		_, _ = fmt.Fprintf(out, "Stopping Colab VM %q...\n", colabSess)
		stopRes := client.StopSession(ctx, colabSess)
		if !stopRes.OK() {
			if store != nil {
				_ = store.SaveLastErrorLog("colab stop", stopRes.ExitCode, stopRes.Stdout, stopRes.Stderr, stopRes.Err)
			}
			primaryStopErr = fmt.Errorf("colab stop failed (exit %d): %s", stopRes.ExitCode, summarizeCmdError(stopRes, nil, 300))
			_, _ = fmt.Fprintf(out, "WARN: %v\n", primaryStopErr)
		}
	} else {
		_, _ = fmt.Fprintf(out, "Colab VM %q is not active.\n", colabSess)
	}

	// 4b. Also stop any active pre-acquired standby VM (even if primary stop failed or standby is on another account!) so zero CUs leak.
	var standbyStopErr error
	stopStandbyOnAccount := func(sbClient colab.Client, sbSess string, label string) {
		if sbExists, _ := sbClient.SessionExists(ctx, sbSess); sbExists {
			_, _ = fmt.Fprintf(out, "Stopping %s Colab VM %q...\n", label, sbSess)
			sbRes := sbClient.StopSession(ctx, sbSess)
			if !sbRes.OK() {
				err := fmt.Errorf("failed to stop standby Colab VM %q (exit %d): %s", sbSess, sbRes.ExitCode, summarizeCmdError(sbRes, nil, 300))
				_, _ = fmt.Fprintf(out, "WARN: %v\n", err)
				if standbyStopErr == nil {
					standbyStopErr = err
				}
			} else {
				_, _ = fmt.Fprintf(out, "Standby Colab VM %q stopped.\n", sbSess)
			}
		}
	}

	// Build candidate account list for scanning unrecorded/mid-acquire standbys across multi-account configs.
	scanStandbyAcrossAccounts := func(sbSess string, label string) {
		if sbSess == "" {
			return
		}
		if sbSess != session && store != nil && store.Dir != "" {
			separateDir := filepath.Join(filepath.Dir(store.Dir), sbSess)
			if _, statErr := os.Stat(separateDir); statErr == nil {
				return // belongs to a separate local logical session literally named sbSess
			}
		}
		scannedAny := false
		if opts.AccountStore != nil {
			var profs []*config.AccountProfile
			seenAcct := map[string]bool{}
			if cfgPrev, cErr := store.LoadConfig(); cErr == nil && cfgPrev != nil && len(cfgPrev.Accounts) > 0 {
				for _, name := range cfgPrev.Accounts {
					name = strings.TrimSpace(name)
					if name == "" || seenAcct[name] {
						continue
					}
					seenAcct[name] = true
					if prof, gErr := opts.AccountStore.Get(name); gErr == nil && prof != nil {
						profs = append(profs, prof)
					}
				}
			}
			if len(profs) == 0 {
				if allProfs, lErr := opts.AccountStore.List(); lErr == nil {
					profs = allProfs
				}
			}
			for _, prof := range profs {
				if prof == nil {
					continue
				}
				if sbSess == colabSess && (prof.Name == stPrevAccount(stPrev) || (prof.IsDefault() && stPrevAccount(stPrev) == "")) {
					continue
				}
				scannedAny = true
				stopStandbyOnAccount(clientForProfile(client, prof), sbSess, label)
			}
		}
		if !scannedAny && sbSess != colabSess {
			stopStandbyOnAccount(client, sbSess, label)
		}
	}

	checkedStandby := false
	if stPrev != nil && stPrev.Standby != nil && strings.TrimSpace(stPrev.Standby.ColabSession) != "" {
		checkedStandby = true
		sbSess := strings.TrimSpace(stPrev.Standby.ColabSession)
		sbAcctName := strings.TrimSpace(stPrev.Standby.Account)
		if sbAcctName == "" && stPrev.Standby.State == standbyStateAcquiring {
			// Watchdog was SIGKILLed mid-acquisition across candidate accounts: scan all candidates!
			scanStandbyAcrossAccounts(sbSess, "standby")
		} else {
			sameVM := sbSess == colabSess && (sbAcctName == "" || sbAcctName == stPrev.Account)
			if !sameVM {
				sbClient := client
				if sbAcctName != "" && opts.AccountStore != nil {
					if prof, err := opts.AccountStore.Get(sbAcctName); err == nil && prof != nil {
						sbClient = clientForProfile(client, prof)
					}
				}
				stopStandbyOnAccount(sbClient, sbSess, "standby")
			}
		}
	}
	// L3 fallback: if no Standby was recorded in state.json (e.g. watchdog killed mid-POST), check
	// "<session>-standby" across candidate accounts ONLY when no separate local session dir exists!
	if !checkedStandby {
		candStandby := standbyBaseSessionName(session, colabSess)
		if candStandby != "" && candStandby != colabSess {
			scanStandbyAcrossAccounts(candStandby, "unrecorded standby")
		}
	}

	// 5. Verify usage & update state.
	usageRes := client.UsageRaw(ctx)
	usageSummary := compactUsage(usageRes.Stdout)
	_, _ = fmt.Fprintf(out, "Done. %s\n", usageSummary)

	st, _ := store.LoadState()
	if st == nil {
		st = &config.SessionState{Session: session}
	}
	if st.CurrentJob != nil {
		archiveJob(st, "cancelled", nil, time.Now().UTC().Format(time.RFC3339))
	}
	if primaryStopErr == nil {
		st.Status = "stopped"
		st.VMState = "stopped"
		st.IdleSince = ""
		st.IdleExpiresAt = ""
		st.PendingTransition = nil
		st.NeedsDeltaRestore = false
	}
	if standbyStopErr == nil {
		st.Standby = nil
	}
	st.QueueLen = 0
	st.QueuePaused = false
	st.QueuePauseReason = ""
	if rate := colab.ParseUsageRate(usageRes.Stdout); rate != "" {
		st.CURate = rate
	}
	_ = store.SaveState(st)

	if primaryStopErr != nil && standbyStopErr != nil {
		return fmt.Errorf("%v; %v", primaryStopErr, standbyStopErr)
	}
	if primaryStopErr != nil {
		return primaryStopErr
	}
	if standbyStopErr != nil {
		return standbyStopErr
	}
	if notifier != nil {
		notifier.Send("Stopped Manually", fmt.Sprintf("Session %q stopped (synced=%v). %s", session, doPrimarySync, usageSummary), notify.LevelInfo)
	}
	return nil
}

func jobLabel(job *config.JobSpec) string {
	if job == nil {
		return "job"
	}
	if job.Name != "" {
		return fmt.Sprintf("%s (%s)", job.Name, job.ID)
	}
	if job.ID != "" {
		return job.ID
	}
	return truncate(job.Cmd, 48)
}

func copyFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	tmp := dst + ".tmp"
	out, err := os.Create(tmp)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		_ = out.Close()
		_ = os.Remove(tmp)
		return err
	}
	if err := out.Close(); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return os.Rename(tmp, dst)
}

func compactUsage(raw string) string {
	var parts []string
	for _, line := range strings.Split(raw, "\n") {
		line = strings.TrimSpace(line)
		if line != "" {
			parts = append(parts, line)
		}
	}
	if len(parts) == 0 {
		return ""
	}
	return strings.Join(parts, " | ")
}

func remoteLabel(cfg *config.RunConfig) string {
	if cfg.NoDriveSync {
		return "disabled"
	}
	return cfg.Remote
}

func dashEmpty(s string) string {
	if s == "" {
		return "-"
	}
	return s
}

var ansiEscapeRe = regexp.MustCompile(`\x1b\[[0-9;?]*[ -/]*[@-~]`)

func stripANSI(s string) string {
	return ansiEscapeRe.ReplaceAllString(s, "")
}

func isBoxBorderLine(s string) bool {
	t := strings.TrimSpace(s)
	if t == "" {
		return true
	}
	if (strings.HasPrefix(t, "╭") && strings.HasSuffix(t, "╮")) ||
		(strings.HasPrefix(t, "╰") && strings.HasSuffix(t, "╯")) ||
		(strings.HasPrefix(t, "┌") && strings.HasSuffix(t, "┐")) ||
		(strings.HasPrefix(t, "└") && strings.HasSuffix(t, "┘")) {
		return true
	}
	for _, r := range t {
		switch r {
		case ' ', '\t', '╭', '╮', '╰', '╯', '─', '│', '┌', '┐', '└', '┘', '━', '┃', '=', '-':
		default:
			return false
		}
	}
	return true
}

func cleanBoxLine(s string) string {
	t := strings.TrimSpace(s)
	t = strings.TrimLeft(t, "│┃|")
	t = strings.TrimRight(t, "│┃|")
	t = strings.TrimSpace(t)
	return t
}

func isColabBannerLine(s string) bool {
	if colab.IsColabUpdateBannerLine(s) {
		return true
	}
	lower := strings.ToLower(strings.TrimSpace(s))
	return strings.HasPrefix(lower, "[colab] creating session ") ||
		strings.HasPrefix(lower, "[colab] connecting to ") ||
		strings.HasPrefix(lower, "traceback (most recent call last)")
}

// SummarizeCLIError extracts the meaningful tail / exception lines from Python Rich/Typer
// tracebacks and general CLI failures so logs and alerts always show the real exception
// (e.g. httpx.ReadTimeout, HTTP 503/403, Session not found, etc.) instead of a truncated
// traceback box header or unsolicited `colab` CLI auto-update banner.
func SummarizeCLIError(raw string, maxChars int) string {
	cleaned := colab.StripColabBanner(stripANSI(raw))
	cleaned = strings.ReplaceAll(cleaned, "\r\n", "\n")
	cleaned = strings.ReplaceAll(cleaned, "\r", "\n")
	rawLines := strings.Split(cleaned, "\n")

	var lines []string
	for _, l := range rawLines {
		if t := strings.TrimSpace(l); t != "" {
			lines = append(lines, t)
		}
	}
	if len(lines) == 0 {
		return "(no output yet)"
	}

	// 1. Python Rich traceback: everything after the last box-closing footer (`╰...╯`)
	// contains the exact exception type, HTTP status, and error message.
	lastRichFooter := -1
	for i, l := range lines {
		if strings.HasPrefix(l, "╰") || (strings.HasPrefix(l, "└") && strings.Contains(l, "─")) {
			lastRichFooter = i
		}
	}
	var extracted []string
	if lastRichFooter >= 0 && lastRichFooter+1 < len(lines) {
		for _, l := range lines[lastRichFooter+1:] {
			if !isBoxBorderLine(l) {
				extracted = append(extracted, l)
			}
		}
	}

	// 2. Standard Python traceback (`Traceback (most recent call last):` without Rich box):
	// extract the exception lines after the final `File "..."` stack frame.
	if len(extracted) == 0 {
		hasStdTB := false
		lastFileIdx := -1
		for i, l := range rawLines {
			t := strings.TrimSpace(l)
			if strings.Contains(t, "Traceback (most recent call last)") {
				hasStdTB = true
			}
			if strings.HasPrefix(t, `File "`) {
				lastFileIdx = i
			}
		}
		if hasStdTB && lastFileIdx >= 0 {
			// Skip the `File "..."` line and indented source/caret lines underneath it.
			j := lastFileIdx + 1
			for j < len(rawLines) {
				rl := rawLines[j]
				t := strings.TrimSpace(rl)
				if t == "" || strings.HasPrefix(rl, " ") || strings.HasPrefix(rl, "\t") {
					j++
					continue
				}
				break
			}
			for ; j < len(rawLines); j++ {
				if t := strings.TrimSpace(rawLines[j]); t != "" && !isBoxBorderLine(t) {
					extracted = append(extracted, t)
				}
			}
		}
	}

	// 3. Fallback: strip box borders/pipes and take the last 4 informative lines (tail-first).
	if len(extracted) == 0 {
		var informative []string
		for _, l := range lines {
			if isBoxBorderLine(l) {
				continue
			}
			c := cleanBoxLine(l)
			if c == "" || isBoxBorderLine(c) {
				continue
			}
			informative = append(informative, c)
		}
		// Drop purely boilerplate banner lines when more specific lines follow.
		var filtered []string
		for _, l := range informative {
			if !isColabBannerLine(l) {
				filtered = append(filtered, l)
			}
		}
		if len(filtered) > 0 {
			informative = filtered
		}
		if len(informative) > 4 {
			informative = informative[len(informative)-4:]
		}
		extracted = informative
	}

	if len(extracted) == 0 {
		extracted = lines
		if len(extracted) > 4 {
			extracted = extracted[len(extracted)-4:]
		}
	}

	out := strings.Join(extracted, " | ")
	return truncateSmart(out, maxChars)
}

func summarizeCmdError(res colab.CmdResult, extraErr error, maxChars int) string {
	combined := strings.TrimSpace(res.Stdout + "\n" + res.Stderr)
	summary := SummarizeCLIError(combined, maxChars)

	// If stdout/stderr had nothing useful (or only a "[colab] Creating session..." banner before a local timeout),
	// surface the underlying Go/parse error cleanly.
	errNote := ""
	if res.Err != nil && (errors.Is(res.Err, context.DeadlineExceeded) || errors.Is(res.Err, colab.ErrExecLockBusy)) {
		errNote = res.Err.Error()
	} else if extraErr != nil {
		errNote = extraErr.Error()
	} else if res.Err != nil && (summary == "(no output yet)" || isColabBannerLine(summary)) {
		errNote = res.Err.Error()
	}

	if errNote != "" {
		if summary == "(no output yet)" || isColabBannerLine(summary) {
			return truncateSmart(errNote, maxChars)
		}
		if !strings.Contains(strings.ToLower(summary), strings.ToLower(errNote)) {
			return truncateSmart(summary+" ("+errNote+")", maxChars)
		}
	}
	return summary
}

func firstNonNilErr(errs ...error) error {
	for _, e := range errs {
		if e != nil {
			return e
		}
	}
	return nil
}

// truncateSmart bounds s to maxChars runes, keeping both the leading exception type
// and the trailing detail when trimming long single-line error summaries.
func truncateSmart(s string, maxChars int) string {
	if maxChars <= 0 {
		return s
	}
	runes := []rune(s)
	if len(runes) <= maxChars {
		return s
	}
	if maxChars < 20 {
		return string(runes[:maxChars])
	}
	if maxChars >= 120 {
		head := maxChars / 3
		tail := maxChars - head - 5
		return string(runes[:head]) + " ... " + string(runes[len(runes)-tail:])
	}
	return "..." + string(runes[len(runes)-(maxChars-3):])
}

func lastLine(s string) string {
	lines := strings.Split(strings.TrimSpace(s), "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		if t := strings.TrimSpace(lines[i]); t != "" {
			return t
		}
	}
	return "(no output yet)"
}

func truncate(s string, max int) string {
	runes := []rune(s)
	if len(runes) <= max {
		return s
	}
	if max <= 3 {
		return string(runes[:max])
	}
	return string(runes[:max-3]) + "..."
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
