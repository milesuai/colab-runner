package watchdog

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/milesuai/colab-runner/internal/colab"
	"github.com/milesuai/colab-runner/internal/config"
	"github.com/milesuai/colab-runner/internal/notify"
)

const (
	standbyStateAcquiring     = "acquiring"
	standbyStateBootstrapping = "bootstrapping"
	standbyStateReady         = "ready"
	standbyStateCuttingOver   = "cutting_over"
)

type standbyRuntime struct {
	Account                  *config.AccountProfile
	ColabSession             string
	GPUName                  string
	VRAMGB                   float64
	State                    string // acquiring, bootstrapping, ready, cutting_over
	AcquiredAt               time.Time
	ConfHash                 string
	BootstrapOpID            string
	BootstrapStarted         bool
	BootstrapStartFails      int
	BootstrapPhase           string
	BootstrapDetail          string
	BootstrapStartedAt       time.Time
	BootstrapLastProgAt      time.Time
	BootstrapLastPollAt      time.Time
	BootstrapLastSnap        colab.BootstrapOpStatus
	BootstrapLastPollOK      bool
	BootstrapFailStart       time.Time
	BootstrapConsecFails     int
	BootstrapOfflinePolls    int
	BootstrapKernelRestarted bool
	BootstrapLastLogAt       time.Time
	BootstrapLastPhaseLog    string
	LastHeartbeatAt          time.Time
	ConsecHBFails            int
	LastError                string
	Restored                 bool
	Prepped                  bool
	SetupDone                bool
	OverlapNotified          bool
}

type standbyAcquireSpec struct {
	LogicalSession   string
	StandbyBaseSess  string
	PrimaryAccount   string
	PrimaryColabSess string
	GPUCandidates    []gpuCandidate
	Accounts         []*config.AccountProfile
	TPU              string
	MinVRAMGB        float64
	MinBalanceCU     float64
	AcquireInterval  int
	AcquireParallel  bool
	LockRoot         string
}

type standbyAcquireResult struct {
	OK           bool
	Account      *config.AccountProfile
	ColabSession string
	GPUName      string
	VRAMGB       float64
	AcquiredAt   time.Time
	Permanent    bool
	Err          error
}

func cloneAccountProfile(p *config.AccountProfile) *config.AccountProfile {
	if p == nil {
		return nil
	}
	cp := *p
	if p.GPUCaps != nil {
		cp.GPUCaps = maps.Clone(p.GPUCaps)
	}
	if p.LearnedCaps != nil {
		cp.LearnedCaps = maps.Clone(p.LearnedCaps)
	}
	if p.LearnedAt != nil {
		cp.LearnedAt = maps.Clone(p.LearnedAt)
	}
	return &cp
}

// standbyBaseSessionName selects a distinct Colab session base name for standby acquisition
// that never collides with the currently active primary Colab session — toggling cleanly
// between "<session>-standby" and "<session>" across repeated rotation cycles.
func standbyBaseSessionName(logicalSession, primaryColabSession string) string {
	base := strings.TrimSpace(logicalSession)
	primary := strings.TrimSpace(primaryColabSession)
	standbyName := base + "-standby"
	if primary == standbyName || strings.HasPrefix(primary, standbyName+"-") {
		return base
	}
	return standbyName
}

func (w *Watchdog) vmAcquiredAtRFC3339() string {
	if w.vmAcquiredAt.IsZero() {
		return ""
	}
	return w.vmAcquiredAt.UTC().Format(time.RFC3339)
}

func (w *Watchdog) standbyClientForAccount(prof *config.AccountProfile) colab.Client {
	c := w.clientForAccount(prof)
	if w.Store != nil && strings.TrimSpace(w.Store.Dir) != "" {
		if lf, ok := c.(colab.LockFileClientFactory); ok {
			c = lf.WithLockFile(filepath.Join(w.Store.Dir, "standby_exec.lock"))
		}
	}
	return c
}

func (w *Watchdog) standbyClient() colab.Client {
	if w.standby == nil {
		return nil
	}
	return w.standbyClientForAccount(w.standby.Account)
}

func (w *Watchdog) resolveAccountProfileByName(name string) *config.AccountProfile {
	target := strings.TrimSpace(name)
	if target == "" {
		target = config.DefaultAccountName
	}
	for _, p := range w.resolveCandidateAccounts() {
		if p != nil && p.Name == target {
			return cloneAccountProfile(p)
		}
	}
	if w.AccountStore != nil {
		if p, err := w.AccountStore.Get(target); err == nil && p != nil {
			return cloneAccountProfile(p)
		}
	}
	return &config.AccountProfile{Name: target, AuthProvider: config.AuthProviderOAuth2}
}

func (w *Watchdog) setStandbyAcqStatus(attempt int, lastErr string) {
	w.standbyMu.Lock()
	w.standbyAcqAttempt = attempt
	w.standbyAcqLastErr = lastErr
	w.standbyMu.Unlock()
}

func (w *Watchdog) getStandbyAcqStatus() (int, string) {
	w.standbyMu.Lock()
	defer w.standbyMu.Unlock()
	return w.standbyAcqAttempt, w.standbyAcqLastErr
}

func (w *Watchdog) standbyAcqReady() bool {
	w.standbyMu.Lock()
	ch := w.standbyAcqDone
	w.standbyMu.Unlock()
	return ch != nil && len(ch) > 0
}

func (w *Watchdog) notifyStandbyWake() {
	if w.standbyWakeCh == nil {
		return
	}
	select {
	case w.standbyWakeCh <- struct{}{}:
	default:
	}
}

func (w *Watchdog) syncStandbyToState(st *config.SessionState) {
	if st == nil {
		return
	}
	if w.standby == nil {
		st.Standby = nil
		return
	}
	sb := w.standby
	acctName := ""
	if sb.Account != nil {
		acctName = sb.Account.Name
	}
	acqAt := ""
	if !sb.AcquiredAt.IsZero() {
		acqAt = sb.AcquiredAt.UTC().Format(time.RFC3339)
	}
	lastHB := ""
	if !sb.LastHeartbeatAt.IsZero() {
		lastHB = sb.LastHeartbeatAt.UTC().Format(time.RFC3339)
	}
	attempt, acqErr := w.getStandbyAcqStatus()
	lastErr := sb.LastError
	if sb.State == standbyStateAcquiring && acqErr != "" {
		lastErr = acqErr
	}
	st.Standby = &config.StandbyState{
		ColabSession:    sb.ColabSession,
		Account:         acctName,
		GPUName:         sb.GPUName,
		VRAMGB:          sb.VRAMGB,
		State:           sb.State,
		AcquiredAt:      acqAt,
		BootstrapOpID:   sb.BootstrapOpID,
		BootstrapPhase:  sb.BootstrapPhase,
		BootstrapDetail: sb.BootstrapDetail,
		LastHeartbeatAt: lastHB,
		LastError:       truncate(lastErr, 300),
		Restored:        sb.Restored,
		Prepped:         sb.Prepped,
		SetupDone:       sb.SetupDone,
		Attempt:         attempt,
	}
}

func (w *Watchdog) standbyBootstrapPollInterval() time.Duration {
	if w.StandbyPollInterval > 0 {
		return w.StandbyPollInterval
	}
	if w.BootstrapPollInterval > 0 {
		return w.BootstrapPollInterval
	}
	return 10 * time.Second
}

func (w *Watchdog) shouldStartStandby(st *config.SessionState) bool {
	if w.Cfg.PreAcquireAfterSec <= 0 {
		return false
	}
	if w.standby != nil || w.standbyPermanentBlocked || w.standbyRotateSyncFails >= 3 {
		return false
	}
	if w.networkOffline || w.bootstrapHold || st == nil || st.PendingTransition != nil {
		return false
	}
	if st.VMState != "running" {
		return false
	}
	if w.vmAcquiredAt.IsZero() {
		return false
	}
	now := w.now()
	if !w.standbyNextRetryAt.IsZero() && now.Before(w.standbyNextRetryAt) {
		return false
	}
	threshold := time.Duration(w.Cfg.PreAcquireAfterSec) * time.Second
	return now.Sub(w.vmAcquiredAt) >= threshold
}

// noteDriveSyncObserved records a probe's last Drive sync timestamp and, if it advanced
// past the timestamp seen when rotation Drive syncs failed, resets the rotation sync-failure
// backoff/circuit breaker without touching any unrelated Colab entitlement permanent block.
func (w *Watchdog) noteDriveSyncObserved(st *config.SessionState, lastSync string) {
	if lastSync == "" {
		return
	}
	if st != nil {
		st.LastSyncAt = lastSync
	}
	if w.standbyRotateSyncFails > 0 && lastSync != w.standbyRotateSyncFailAt {
		w.logf("[rotate] Drive sync recovered (last_sync=%s); resetting rotation sync-failure backoff/breaker", lastSync)
		w.standbyRotateSyncFails = 0
		w.standbyRotateSyncFailAt = ""
		w.standbyNextRetryAt = time.Time{}
	}
}

// startStandbyAcquire launches a single cancellable background goroutine to acquire a
// verified standby VM without blocking or disturbing the live primary VM.
func (w *Watchdog) startStandbyAcquire(ctx context.Context, st *config.SessionState) {
	cands := w.resolveCandidateAccounts()
	clonedAccts := make([]*config.AccountProfile, 0, len(cands))
	for _, a := range cands {
		if a != nil {
			clonedAccts = append(clonedAccts, cloneAccountProfile(a))
		}
	}
	if len(clonedAccts) == 0 {
		clonedAccts = []*config.AccountProfile{{Name: config.DefaultAccountName, AuthProvider: config.AuthProviderOAuth2}}
	}

	spec := standbyAcquireSpec{
		LogicalSession:   w.Cfg.Session,
		StandbyBaseSess:  standbyBaseSessionName(w.Cfg.Session, w.colabSession()),
		PrimaryAccount:   w.Cfg.EffectiveAccount(),
		PrimaryColabSess: w.colabSession(),
		GPUCandidates:    resolveGPUCandidates(w.Cfg.GPU, w.Cfg.GPUOrder, w.Cfg.MinVRAMGB, w.Cfg.HighMem),
		Accounts:         clonedAccts,
		TPU:              w.Cfg.TPU,
		MinVRAMGB:        w.Cfg.MinVRAMGB,
		MinBalanceCU:     w.Cfg.MinBalanceCU,
		AcquireInterval:  w.Cfg.AcquireInterval,
		AcquireParallel:  w.Cfg.AcquireParallel,
		LockRoot:         w.accountLockRoot(),
	}

	acqCtx, cancel := context.WithCancel(ctx)
	doneCh := make(chan standbyAcquireResult, 1)

	w.standbyMu.Lock()
	w.standbyAcqCancel = cancel
	w.standbyAcqDone = doneCh
	w.standbyAcqAttempt = 0
	w.standbyAcqLastErr = ""
	w.standbyMu.Unlock()

	// Record target standby base session name immediately in state.json so `colab-runner stop`
	// can detect and clean up a late-arriving standby even if the watchdog is killed mid-POST!
	w.standby = &standbyRuntime{
		ColabSession: spec.StandbyBaseSess,
		State:        standbyStateAcquiring,
	}
	w.syncStandbyToState(st)
	_ = w.Store.SaveState(st)

	age := w.now().Sub(w.vmAcquiredAt).Round(time.Second)
	w.logf("[standby] VM age %s >= --pre-acquire-after %s; starting non-disruptive background standby acquisition (base_session=%q, cutover=%s, primary=%q undisturbed)",
		age, config.FormatDurationSec(w.Cfg.PreAcquireAfterSec), spec.StandbyBaseSess, w.Cfg.EffectivePreAcquireCutover(), spec.PrimaryColabSess)

	w.standbyAcqWG.Add(1)
	go func() {
		defer w.standbyAcqWG.Done()
		res := w.runStandbyAcquire(acqCtx, spec)
		doneCh <- res
		w.notifyStandbyWake()
	}()
}

// cancelStandbyAcquire stops any in-flight background standby acquisition goroutine and waits
// for it to finish. If stopAcquiredVM is true, any VM that arrived right as cancellation landed
// is immediately stopped so zero VMs leak; if false, that freshly acquired VM is returned so
// the caller (e.g. primary-loss failover) can promote it directly!
func (w *Watchdog) cancelStandbyAcquire(stopAcquiredVM bool) *standbyAcquireResult {
	w.standbyMu.Lock()
	cancel := w.standbyAcqCancel
	doneCh := w.standbyAcqDone
	w.standbyAcqCancel = nil
	w.standbyMu.Unlock()

	if cancel != nil {
		cancel()
		w.standbyAcqWG.Wait()
	}

	w.standbyMu.Lock()
	if w.standbyAcqDone == doneCh {
		w.standbyAcqDone = nil
	}
	w.standbyMu.Unlock()

	if doneCh == nil {
		return nil
	}
	select {
	case res := <-doneCh:
		if res.OK && res.ColabSession != "" {
			if stopAcquiredVM {
				w.stopStandbyVMWithCleanCtx(res.Account, res.ColabSession, "standby acquisition cancelled right after win")
				return nil
			}
			return &res
		}
	default:
	}
	return nil
}

func (w *Watchdog) stopStandbyVMWithCleanCtx(acct *config.AccountProfile, colabSess string, reason string) {
	if strings.TrimSpace(colabSess) == "" {
		return
	}
	cleanCtx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	c := w.standbyClientForAccount(acct)
	w.logf("[standby] stopping standby VM %q (%s)...", colabSess, reason)
	res := c.StopSession(cleanCtx, colabSess)
	if !res.OK() {
		w.logf("WARN: [standby] failed to stop standby VM %q (%s): %s", colabSess, reason, summarizeCmdError(res, nil, 240))
	}
}

// cleanupStandby cancels any in-flight standby racer AND stops any live standby VM,
// clearing in-memory and persisted standby state so zero extra CUs ever leak.
func (w *Watchdog) cleanupStandby(ctx context.Context, st *config.SessionState, reason string) {
	_ = w.cancelStandbyAcquire(true)
	if w.standby != nil {
		sb := w.standby
		w.standby = nil
		// Only call StopSession if a standby VM was actually acquired (not merely in "acquiring" state,
		// where cancelStandbyAcquire already cleaned up any late win).
		if sb.State != standbyStateAcquiring && sb.ColabSession != "" {
			sameVM := sb.ColabSession == w.colabSession() && (sb.Account == nil || sb.Account.Name == w.Cfg.EffectiveAccount())
			if !sameVM {
				stopCtx := ctx
				var cancel context.CancelFunc
				if stopCtx == nil || stopCtx.Err() != nil {
					stopCtx, cancel = context.WithTimeout(context.Background(), 30*time.Second)
					defer cancel()
				}
				c := w.standbyClientForAccount(sb.Account)
				w.logf("[standby] stopping standby VM %q (%s)...", sb.ColabSession, reason)
				res := c.StopSession(stopCtx, sb.ColabSession)
				if !res.OK() {
					w.logf("WARN: [standby] failed to stop standby VM %q (%s): %s", sb.ColabSession, reason, summarizeCmdError(res, nil, 240))
				}
			}
		}
	}
	if st != nil && st.Standby != nil {
		st.Standby = nil
		_ = w.Store.SaveState(st)
	}
}

func (w *Watchdog) standbyAcquireSleep(ctx context.Context, d time.Duration) bool {
	if w.StandbyPollInterval > 0 {
		d = w.StandbyPollInterval
	}
	return sleepCtx(ctx, d)
}

func standbySeqSessionName(spec standbyAcquireSpec, pair acquirePair) string {
	acct := config.DefaultAccountName
	if pair.Account != nil && pair.Account.Name != "" {
		acct = pair.Account.Name
	}
	if acct == spec.PrimaryAccount && spec.StandbyBaseSess == spec.PrimaryColabSess {
		return spec.StandbyBaseSess + "-2"
	}
	return spec.StandbyBaseSess
}

// runStandbyAcquire runs in a background goroutine, trying eligible (account, GPU) candidates
// without ever modifying primary Watchdog fields or clobbering the live primary VM.
func (w *Watchdog) runStandbyAcquire(ctx context.Context, spec standbyAcquireSpec) standbyAcquireResult {
	multiAccount := len(spec.Accounts) > 1
	baseWait := spec.AcquireInterval
	if baseWait <= 0 {
		baseWait = 30
	}

	mismatchCount := make(map[string]int)
	cooldownUntil := make(map[string]int)
	quota412Hold := make(map[string]quotaHoldEntry)
	standardFallbacks := make(map[string]bool)
	entitlementBlocked := make(map[string]bool)
	totalPairsCount := len(spec.GPUCandidates) * len(spec.Accounts)
	var lastBlockedLogAt time.Time
	var lastBlockedMsg string

	recordMismatch := func(pair acquirePair, attempt int) {
		if totalPairsCount <= 1 && len(standardFallbacks) == 0 {
			return
		}
		mismatchCount[pair.ShapeKey]++
		skipRounds := mismatchCooldownSkipRounds(mismatchCount[pair.ShapeKey])
		cooldownUntil[pair.ShapeKey] = attempt + skipRounds + 1
	}

	classifyFailure := func(pair acquirePair, res colab.CmdResult, snap *AccountSnapshot, candidateCount int) (isOffline bool, isQuota bool, unlockedFallback bool, permErr error) {
		combined := strings.TrimSpace(res.Stdout + "\n" + res.Stderr)
		summary := summarizeCmdError(res, nil, 300)
		gpuKey := config.NormalizeGPUKey(pair.GPU.Name)
		acctDebug := colab.DescribeAccountDebug(pair.Account)
		assignDesc := colab.DescribeAssignQuery(pair.GPU.Name, spec.TPU, pair.GPU.HighMem)

		if colab.IsLocalNetworkError(res, nil) {
			return true, false, false, nil
		}

		if colab.IsQuotaRefusedError(res) {
			liveActive := 0
			totalActive := 0
			if snap != nil {
				liveActive = snap.ActiveByGPU[gpuKey]
				totalActive = len(snap.Assignments)
				if totalActive == 0 {
					totalActive = snap.Usage.ActiveAssignments
				}
			}
			if freshRes := w.standbyClientForAccount(pair.Account).SessionsRaw(ctx); freshRes.OK() {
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
				if w.AccountStore != nil {
					_, _ = w.AccountStore.RecordLearnedCap(pair.Account.Name, gpuKey, liveActive)
				}
				if effCap, _ := pair.Account.EffectiveCap(gpuKey); effCap == 0 || effCap > liveActive {
					quota412Hold[pair.ShapeKey] = quotaHoldEntry{
						until:              w.now().Add(10 * time.Minute),
						totalActiveAtBlock: totalActive,
					}
				}
				msg = fmt.Sprintf("%s quota reached on account %q (%d/%d active; HTTP 412 — primary VM undisturbed)", gpuKey, pair.Account.Name, liveActive, liveActive)
			case pair.GPU.HighMem:
				quota412Hold[pair.ShapeKey] = quotaHoldEntry{
					until:              w.now().Add(5 * time.Minute),
					totalActiveAtBlock: totalActive,
				}
				if gpuKey != "" && !standardFallbacks[pair.PairKey] {
					standardFallbacks[pair.PairKey] = true
					unlockedFallback = true
				}
				msg = fmt.Sprintf("%s High-RAM refused on account %q (HTTP 412; falling back to standard shape)", dashEmpty(gpuKey), pair.Account.Name)
			default:
				quota412Hold[pair.ShapeKey] = quotaHoldEntry{
					until:              w.now().Add(2 * time.Minute),
					totalActiveAtBlock: totalActive,
				}
				msg = fmt.Sprintf("%s allocation refused on account %q (HTTP 412; cooling down 2m — primary VM undisturbed)", dashEmpty(gpuKey), pair.Account.Name)
			}
			w.logf("[standby] quota reached: %s [%s %s]", msg, acctDebug, assignDesc)
			return false, true, unlockedFallback, nil
		}

		if colab.IsAcceleratorEntitlementError(res) {
			entitlementBlocked[pair.PairKey] = true
			w.logf("[standby] entitlement rejected on %s/%s (HTTP 400): %s", pair.Account.Name, dashEmpty(gpuKey), truncate(summary, 200))
			return false, true, false, nil
		}

		if isPermanentProvisionError(combined) {
			return false, false, false, fmt.Errorf("permanent standby provisioning error (%s %s): %s", acctDebug, assignDesc, summary)
		}
		w.logf("[standby] acquisition attempt failed [%s %s]: %s", acctDebug, assignDesc, truncate(summary, 200))
		return false, false, false, nil
	}

	for attempt := 1; ; attempt++ {
		if ctx.Err() != nil {
			return standbyAcquireResult{Err: ctx.Err()}
		}
		w.setStandbyAcqStatus(attempt, "")

		if w.AccountStore != nil {
			for idx, a := range spec.Accounts {
				if fresh, err := w.AccountStore.Get(a.Name); err == nil && fresh != nil {
					spec.Accounts[idx] = cloneAccountProfile(fresh)
				}
			}
		}

		fleet := InspectAccounts(ctx, w.Client, spec.Accounts, spec.MinBalanceCU)
		if ctx.Err() != nil {
			return standbyAcquireResult{Err: ctx.Err()}
		}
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
			w.setStandbyAcqStatus(attempt, "candidate accounts offline/unreachable")
			if !w.standbyAcquireSleep(ctx, 30*time.Second) {
				return standbyAcquireResult{Err: ctx.Err()}
			}
			continue
		}

		allPairs := buildAcquirePairs(spec.GPUCandidates, spec.Accounts, snapByName, standardFallbacks)
		now := w.now()
		preemptByAcct := make(map[string]colab.AccountPreemptState, len(spec.Accounts))
		for _, a := range spec.Accounts {
			if a != nil {
				preemptByAcct[a.Name] = colab.LoadAccountPreemptState(spec.LockRoot, a.Name)
			}
		}

		var eligiblePairs []acquirePair
		var mismatchCooled []acquirePair
		var blockedReasons []string
		waitableBlocked := 0
		entitlementBlockedCount := 0

		for _, pair := range allPairs {
			snap := snapByName[pair.Account.Name]
			gpuKey := config.NormalizeGPUKey(pair.GPU.Name)

			if snap != nil && snap.Offline {
				waitableBlocked++
				blockedReasons = append(blockedReasons, fmt.Sprintf("%s/%s: offline", pair.Account.Name, dashEmpty(gpuKey)))
				continue
			}
			if ps := preemptByAcct[pair.Account.Name]; ps.CooldownUntil != "" {
				if rem := ps.CooldownRemaining(now); rem > 0 {
					waitableBlocked++
					blockedReasons = append(blockedReasons, fmt.Sprintf("%s: preemption cooldown (%s)", pair.Account.Name, rem.Round(time.Second)))
					continue
				}
			}
			if snap != nil && snap.BelowBudget {
				waitableBlocked++
				blockedReasons = append(blockedReasons, fmt.Sprintf("%s: CU balance %.2f <= floor %.2f", pair.Account.Name, snap.Usage.Balance, snap.BudgetFloorCU))
				continue
			}
			if entitlementBlocked[pair.PairKey] {
				entitlementBlockedCount++
				blockedReasons = append(blockedReasons, fmt.Sprintf("%s/%s: not entitled", pair.Account.Name, dashEmpty(gpuKey)))
				continue
			}
			if gpuKey != "" && snap != nil {
				capVal, capSrc := pair.Account.EffectiveCap(gpuKey)
				liveActive := snap.ActiveByGPU[gpuKey]
				if capVal > 0 && liveActive >= capVal {
					waitableBlocked++
					blockedReasons = append(blockedReasons, formatQuotaReachedReason(pair.Account.Name, gpuKey, liveActive, capVal, capSrc))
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
					blockedReasons = append(blockedReasons, fmt.Sprintf("%s/%s: HTTP 412 hold (%s)", pair.Account.Name, pair.GPU.Raw, hold.until.Sub(now).Round(time.Second)))
					continue
				}
				delete(quota412Hold, pair.ShapeKey)
			}
			if nextEligible := cooldownUntil[pair.ShapeKey]; nextEligible > attempt {
				mismatchCooled = append(mismatchCooled, pair)
				continue
			}
			eligiblePairs = append(eligiblePairs, pair)
		}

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

		if len(eligiblePairs) == 0 {
			summary := strings.Join(blockedReasons, "; ")
			if summary == "" {
				summary = "all standby (account, GPU) candidates currently blocked"
			}
			w.setStandbyAcqStatus(attempt, summary)
			if entitlementBlockedCount > 0 && waitableBlocked == 0 {
				return standbyAcquireResult{Permanent: true, Err: fmt.Errorf("standby acquisition permanently blocked: %s", summary)}
			}
			if summary != lastBlockedMsg || now.Sub(lastBlockedLogAt) >= 5*time.Minute {
				lastBlockedMsg = summary
				lastBlockedLogAt = now
				w.logf("[standby] waiting for standby slot (%s); primary VM remains undisturbed", truncate(summary, 280))
			}
			waitDur := time.Duration(minInt(maxInt(baseWait, 30), 60)) * time.Second
			if !w.standbyAcquireSleep(ctx, waitDur) {
				return standbyAcquireResult{Err: ctx.Err()}
			}
			continue
		}

		// Serialize per-account assign calls across local colab-runner sessions.
		var releaseLocks func()
		if spec.LockRoot != "" {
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
			for _, acctName := range sortedAccts {
				rel, lErr := colab.AcquireAccountAssignLock(ctx, spec.LockRoot, acctName, 100*time.Millisecond)
				if lErr == nil {
					releases = append(releases, rel)
					lockedAccts[acctName] = true
				} else if ctx.Err() != nil {
					for i := len(releases) - 1; i >= 0; i-- {
						releases[i]()
					}
					return standbyAcquireResult{Err: ctx.Err()}
				}
			}
			if len(lockedAccts) == 0 && len(sortedAccts) > 0 {
				rel, lErr := colab.AcquireAccountAssignLock(ctx, spec.LockRoot, sortedAccts[0], 30*time.Second)
				if lErr != nil {
					if ctx.Err() != nil {
						return standbyAcquireResult{Err: ctx.Err()}
					}
					if !w.standbyAcquireSleep(ctx, 10*time.Second) {
						return standbyAcquireResult{Err: ctx.Err()}
					}
					continue
				}
				releases = append(releases, rel)
				lockedAccts[sortedAccts[0]] = true
			}
			releaseLocks = func() {
				for i := len(releases) - 1; i >= 0; i-- {
					releases[i]()
				}
			}
			if len(lockedAccts) > 0 && len(lockedAccts) < len(sortedAccts) {
				var filtered []acquirePair
				for _, p := range eligiblePairs {
					if lockedAccts[p.Account.Name] {
						filtered = append(filtered, p)
					}
				}
				if len(filtered) > 0 {
					eligiblePairs = filtered
				}
			}
		} else {
			releaseLocks = func() {}
		}

		roundStart := w.now()
		sawOffline := false
		unlockedFallback := false

		if spec.AcquireParallel && len(eligiblePairs) > 1 {
			winner, outcomes := w.standbyAcquireRoundParallel(ctx, spec, attempt, eligiblePairs, multiAccount)
			releaseLocks()
			if winner != nil {
				gpuName := winner.pair.GPU.Name
				vramGB := 0.0
				if winner.gpuInfo != nil {
					gpuName = winner.gpuInfo.Name
					vramGB = winner.gpuInfo.VRAMMiB / 1024.0
				}
				return standbyAcquireResult{
					OK:           true,
					Account:      cloneAccountProfile(winner.pair.Account),
					ColabSession: winner.colabSess,
					GPUName:      gpuName,
					VRAMGB:       vramGB,
					AcquiredAt:   w.now().UTC(),
				}
			}
			if ctx.Err() != nil {
				return standbyAcquireResult{Err: ctx.Err()}
			}
			for _, out := range outcomes {
				if out.mismatched {
					recordMismatch(out.pair, attempt)
					continue
				}
				off, _, fb, pErr := classifyFailure(out.pair, out.res, snapByName[out.pair.Account.Name], len(allPairs))
				if pErr != nil {
					return standbyAcquireResult{Permanent: true, Err: pErr}
				}
				if off {
					sawOffline = true
				}
				if fb {
					unlockedFallback = true
				}
			}
		} else {
			var seqPermErr error
			for _, pair := range eligiblePairs {
				if ctx.Err() != nil {
					break
				}
				sess := standbySeqSessionName(spec, pair)
				acctClient := w.standbyClientForAccount(pair.Account)
				assignDesc := colab.DescribeAssignQuery(pair.GPU.Name, spec.TPU, pair.GPU.HighMem)
				acctDebug := colab.DescribeAccountDebug(pair.Account)
				w.logf("[standby] acquiring standby VM (attempt %d, %s %s session=%q min_vram=%.1fGiB)...",
					attempt, acctDebug, assignDesc, sess, spec.MinVRAMGB)
				res := acctClient.NewSession(ctx, sess, pair.GPU.Name, spec.TPU, pair.GPU.HighMem)
				if res.OK() {
					if ctx.Err() != nil {
						w.stopStandbyVMWithCleanCtx(pair.Account, sess, "context cancelled right after NewSession")
						break
					}
					detail, info, ok := w.verifyAcquiredGPUWithClient(ctx, acctClient, sess, pair.GPU.Name, false)
					if ok {
						if ctx.Err() != nil {
							w.stopStandbyVMWithCleanCtx(pair.Account, sess, "context cancelled right after GPU verification")
							break
						}
						releaseLocks()
						gpuName := pair.GPU.Name
						vramGB := 0.0
						if info != nil {
							gpuName = info.Name
							vramGB = info.VRAMMiB / 1024.0
						}
						return standbyAcquireResult{
							OK:           true,
							Account:      cloneAccountProfile(pair.Account),
							ColabSession: sess,
							GPUName:      gpuName,
							VRAMGB:       vramGB,
							AcquiredAt:   w.now().UTC(),
						}
					}
					w.logf("[standby] rejecting mismatched standby VM (%s %s session=%q: %s); releasing...", acctDebug, assignDesc, sess, detail)
					w.stopStandbyVMWithCleanCtx(pair.Account, sess, "mismatched GPU/VRAM")
					recordMismatch(pair, attempt)
					continue
				}
				if res.ExitCode == -1 {
					w.stopStandbyVMWithCleanCtx(pair.Account, sess, "cleanup after NewSession timeout/cancel")
				}
				if ctx.Err() != nil {
					break
				}
				off, _, fb, pErr := classifyFailure(pair, res, snapByName[pair.Account.Name], len(allPairs))
				if pErr != nil {
					seqPermErr = pErr
					break
				}
				if off {
					sawOffline = true
					break
				}
				if fb {
					unlockedFallback = true
				}
			}
			releaseLocks()
			if ctx.Err() != nil {
				return standbyAcquireResult{Err: ctx.Err()}
			}
			if seqPermErr != nil {
				return standbyAcquireResult{Permanent: true, Err: seqPermErr}
			}
		}

		if unlockedFallback {
			continue
		}
		waitDur := time.Duration(baseWait) * time.Second
		if sawOffline {
			waitDur = 30 * time.Second
		} else {
			elapsed := w.now().Sub(roundStart)
			if elapsed > 0 && elapsed < waitDur {
				waitDur -= elapsed
			} else if elapsed >= waitDur {
				waitDur = 5 * time.Second
			}
		}
		if !w.standbyAcquireSleep(ctx, waitDur) {
			return standbyAcquireResult{Err: ctx.Err()}
		}
	}
}

func (w *Watchdog) standbyAcquireRoundParallel(
	ctx context.Context,
	spec standbyAcquireSpec,
	attempt int,
	roundPairs []acquirePair,
	multiAccount bool,
) (winner *raceOutcome, outcomes []raceOutcome) {
	raceCtx, raceCancel := context.WithCancel(ctx)
	defer raceCancel()

	stagger := w.RaceStagger
	if stagger == 0 && w.SleepFn == nil && w.StandbyPollInterval == 0 {
		stagger = 2 * time.Second
	}
	drainTimeout := w.RaceDrainTimeout
	if drainTimeout <= 0 {
		drainTimeout = 45 * time.Second
	}

	// Pre-seed primary session on primary account so standby racers NEVER collide with primary!
	usedByAccount := map[string]map[string]bool{
		spec.PrimaryAccount: {
			spec.PrimaryColabSess: true,
		},
	}
	sessions := make([]string, len(roundPairs))
	for i, pair := range roundPairs {
		sessions[i] = raceSessionNameForPair(spec.StandbyBaseSess, pair, usedByAccount)
	}

	resultsCh := make(chan raceOutcome, len(roundPairs))
	var wg sync.WaitGroup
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
			if !sleepCtx(raceCtx, stagger) {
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
			acctClient := w.standbyClientForAccount(p.Account)
			assignDesc := colab.DescribeAssignQuery(p.GPU.Name, spec.TPU, p.GPU.HighMem)
			acctDebug := colab.DescribeAccountDebug(p.Account)
			w.logf("[standby] acquiring VM (parallel attempt %d, %s %s session=%q min_vram=%.1fGiB)...",
				attempt, acctDebug, assignDesc, raceSess, spec.MinVRAMGB)
			res := acctClient.NewSession(raceCtx, raceSess, p.GPU.Name, spec.TPU, p.GPU.HighMem)
			if res.OK() {
				if ctx.Err() != nil {
					w.stopStandbyVMWithCleanCtx(p.Account, raceSess, "cancelled mid-parallel standby acquire")
					resultsCh <- raceOutcome{pair: p, colabSess: raceSess, res: colab.CmdResult{ExitCode: -1, Err: ctx.Err()}}
					return
				}
				detail, info, ok := w.verifyAcquiredGPUWithClient(ctx, acctClient, raceSess, p.GPU.Name, false)
				if ok {
					resultsCh <- raceOutcome{pair: p, colabSess: raceSess, res: res, matched: true, gpuInfo: info}
					return
				}
				w.logf("[standby] rejecting mismatched standby VM (%s %s session=%q: %s); releasing...", acctDebug, assignDesc, raceSess, detail)
				w.stopStandbyVMWithCleanCtx(p.Account, raceSess, "mismatched GPU/VRAM in parallel race")
				resultsCh <- raceOutcome{pair: p, colabSess: raceSess, res: res, mismatched: true, mismatchDetail: detail, gpuInfo: info}
				return
			}
			if res.ExitCode == -1 {
				w.stopStandbyVMWithCleanCtx(p.Account, raceSess, "cleanup after parallel NewSession timeout/cancel")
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
			raceCancel()
			drainCh = nil
		}
	}
	wg.Wait()

	if ctx.Err() != nil {
		for _, m := range matched {
			w.stopStandbyVMWithCleanCtx(m.pair.Account, m.colabSess, "parent context cancelled during parallel standby acquire")
		}
		return nil, outcomes
	}
	if len(matched) == 0 {
		return nil, outcomes
	}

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
		w.stopStandbyVMWithCleanCtx(m.pair.Account, m.colabSess, "extra parallel standby racer")
	}
	return &best, outcomes
}

// stepStandby advances the non-blocking standby state machine on each main-loop turn:
//  1. Starts background acquisition when VM age >= --pre-acquire-after.
//  2. Receives completed acquisition and launches non-blocking StandbyPrep pre-bootstrap
//     (or releases immediately if primary is no longer running).
//  3. Polls in-flight StandbyPrep bootstrap until ready.
//  4. Triggers immediate cutover once ready (if --pre-acquire-cutover=immediate OR if primary is idle
//     to eliminate double-CU overlap immediately!).
//
// Returns true if an immediate rotation transition was initiated (caller should enter transition poller).
func (w *Watchdog) stepStandby(ctx context.Context, st *config.SessionState) bool {
	if st == nil || w.networkOffline {
		return false
	}

	// Never hold/burn a standby VM while in bootstrap_failed hold.
	if w.bootstrapHold && w.standby != nil {
		w.cleanupStandby(ctx, st, "entering bootstrap_failed warm hold")
		return false
	}

	// 1. Trigger background standby acquisition if eligible.
	if w.shouldStartStandby(st) {
		w.startStandbyAcquire(ctx, st)
		return false
	}

	if w.standby == nil {
		return false
	}

	// If primary is idle (and not running a job), never keep acquiring a new standby!
	if st.VMState == "idle" && w.standby.State == standbyStateAcquiring {
		w.cleanupStandby(ctx, st, "primary VM is idle")
		return false
	}

	// 2. Check for background standby acquisition completion.
	if w.standby.State == standbyStateAcquiring {
		w.standbyMu.Lock()
		doneCh := w.standbyAcqDone
		w.standbyMu.Unlock()
		if doneCh == nil {
			w.standby = nil
			st.Standby = nil
			_ = w.Store.SaveState(st)
			return false
		}
		select {
		case res := <-doneCh:
			w.standbyMu.Lock()
			if w.standbyAcqDone == doneCh {
				w.standbyAcqDone = nil
				w.standbyAcqCancel = nil
			}
			w.standbyMu.Unlock()
			w.standbyAcqWG.Wait()

			if !res.OK {
				w.standby = nil
				st.Standby = nil
				if res.Permanent {
					w.standbyPermanentBlocked = true
					w.logf("WARN: [standby] %v (disabling standby retries for current VM generation; primary VM undisturbed)", res.Err)
				} else if res.Err != nil && !errors.Is(res.Err, context.Canceled) {
					w.standbyNextRetryAt = w.now().Add(2 * time.Minute)
					w.logf("WARN: [standby] standby acquisition stopped: %v (retrying in 2m; primary VM undisturbed)", res.Err)
				}
				_ = w.Store.SaveState(st)
				return false
			}

			// M1: Only keep a newly acquired standby when primary is still actively running and pre-acquire is enabled!
			if w.Cfg.PreAcquireAfterSec <= 0 || st.VMState != "running" {
				w.stopStandbyVMWithCleanCtx(res.Account, res.ColabSession, "primary no longer running when standby won")
				w.standby = nil
				st.Standby = nil
				_ = w.Store.SaveState(st)
				return false
			}

			now := w.now()
			w.standby = &standbyRuntime{
				Account:             res.Account,
				ColabSession:        res.ColabSession,
				GPUName:             res.GPUName,
				VRAMGB:              res.VRAMGB,
				State:               standbyStateBootstrapping,
				AcquiredAt:          res.AcquiredAt,
				BootstrapOpID:       config.NewRunID(),
				BootstrapStartedAt:  now,
				BootstrapLastProgAt: now,
				LastHeartbeatAt:     now,
			}
			w.syncStandbyToState(st)
			_ = w.Store.SaveState(st)
			acctName := config.DefaultAccountName
			if res.Account != nil && res.Account.Name != "" {
				acctName = res.Account.Name
			}
			w.logf("[standby] acquired standby VM %q (account=%q, gpu=%s, %.1f GiB) — starting non-blocking pre-bootstrap while primary %q keeps running",
				res.ColabSession, acctName, dashEmpty(res.GPUName), res.VRAMGB, w.colabSession())
			w.notify(
				"Standby VM Acquired — Pre-Bootstrapping",
				fmt.Sprintf("Session %q acquired standby VM %q (%s, %.1f GiB, account=%q) for proactive rotation (cutover=%s).",
					w.Cfg.Session, res.ColabSession, dashEmpty(res.GPUName), res.VRAMGB, acctName, w.Cfg.EffectivePreAcquireCutover()),
				notify.LevelInfo,
			)
			w.startStandbyPreBootstrap(ctx, st)
		default:
			w.syncStandbyToState(st)
			return false
		}
	}

	// 3. Drive or poll non-blocking StandbyPrep bootstrap.
	if w.standby != nil && w.standby.State == standbyStateBootstrapping {
		if !w.standby.BootstrapStarted {
			w.startStandbyPreBootstrap(ctx, st)
		} else {
			pollInterval := w.standbyBootstrapPollInterval()
			if w.SleepFn != nil || w.standby.BootstrapLastPollAt.IsZero() || w.now().Sub(w.standby.BootstrapLastPollAt) >= pollInterval {
				w.pollStandbyBootstrapOnce(ctx, st)
			}
		}
	}

	// 4. Cutover once standby is READY:
	//    - Always cut over immediately if primary is IDLE (ends double-CU burn right away!).
	//    - If primary is RUNNING and cutover policy is "immediate", initiate ActionRotate!
	//    - If primary is RUNNING and cutover policy is "on-job-end", emit clear double-CU overlap notice.
	if w.standby != nil && w.standby.State == standbyStateReady && st.PendingTransition == nil {
		if st.VMState == "idle" {
			// M1: Never burn double CUs while primary sits idle — swap onto fresh standby immediately!
			w.cutoverStandbyAfterJobExit(ctx, st)
			return false
		}
		if w.Cfg.EffectivePreAcquireCutover() == config.CutoverImmediate && st.VMState == "running" {
			return w.beginRotateTransition(ctx, st)
		}
		if w.Cfg.EffectivePreAcquireCutover() == config.CutoverOnJobEnd && !w.standby.OverlapNotified {
			w.standby.OverlapNotified = true
			msg := fmt.Sprintf("Standby VM %q (%s, %.1f GiB) is pre-bootstrapped and warm. Cutover policy is 'on-job-end': NOTE — BOTH primary (%q) and standby (%q) are active and billing CUs until the current job exits or primary disconnects.",
				w.standby.ColabSession, dashEmpty(w.standby.GPUName), w.standby.VRAMGB, w.colabSession(), w.standby.ColabSession)
			w.logf("[standby] %s", msg)
			w.notify("Standby VM Ready (Double-CU Overlap Active)", msg, notify.LevelInfo)
		}
	}
	return false
}

func (w *Watchdog) failStandbyBootstrap(ctx context.Context, st *config.SessionState, errMsg string, vmAlreadyGone bool) {
	sb := w.standby
	if sb == nil {
		return
	}
	w.logf("WARN: [standby] pre-bootstrap failed on standby VM %q: %s (releasing standby; primary VM undisturbed)", sb.ColabSession, truncate(errMsg, 240))
	if !vmAlreadyGone {
		w.stopStandbyVMWithCleanCtx(sb.Account, sb.ColabSession, "standby pre-bootstrap failed")
	}
	w.standby = nil
	st.Standby = nil
	retryDelay := 2 * time.Minute
	if isDriveAuthError(errors.New(errMsg)) {
		retryDelay = 5 * time.Minute
	}
	w.standbyNextRetryAt = w.now().Add(retryDelay)
	_ = w.Store.SaveState(st)
}

func (w *Watchdog) startStandbyPreBootstrap(ctx context.Context, st *config.SessionState) {
	sb := w.standby
	if sb == nil || sb.State != standbyStateBootstrapping {
		return
	}
	c := w.standbyClient()

	// Upload session's active Drive credentials (same Remote & RcloneConfig as primary so checkpoints stay unified!).
	rcloneUploaded := false
	if !w.Cfg.NoDriveSync {
		if err := colab.ValidateDriveConfig(w.Cfg.RcloneConfig, w.Cfg.Remote); err != nil {
			w.failStandbyBootstrap(ctx, st, err.Error(), false)
			return
		}
		curHash, _ := hashFileSHA256(w.Cfg.RcloneConfig)
		if sb.ConfHash == "" || sb.ConfHash != curHash {
			up := c.Upload(ctx, sb.ColabSession, w.Cfg.RcloneConfig, "/content/.colab_runner_drive.conf")
			if !up.OK() {
				if colab.IsLocalNetworkError(up, nil) {
					sb.LastError = "local network offline uploading Drive config to standby"
					w.syncStandbyToState(st)
					return
				}
				exists, unc := c.SessionExists(ctx, sb.ColabSession)
				if !exists && !unc {
					w.failStandbyBootstrap(ctx, st, "standby VM vanished during Drive config upload", true)
					return
				}
				sb.BootstrapStartFails++
				sb.LastError = summarizeCmdError(up, nil, 240)
				if sb.BootstrapStartFails >= 3 {
					w.failStandbyBootstrap(ctx, st, "upload Drive config to standby failed: "+sb.LastError, false)
					return
				}
				w.syncStandbyToState(st)
				return
			}
			sb.ConfHash = curHash
			rcloneUploaded = true
		}
	}

	hasNewCode := false
	if w.Cfg.NoDriveSync && w.localArchivePath != "" {
		if _, statErr := os.Stat(w.localArchivePath); statErr == nil {
			upCode := c.Upload(ctx, sb.ColabSession, w.localArchivePath, "/content/.colab_runner_code.tar.gz")
			if upCode.OK() {
				hasNewCode = true
			} else {
				w.logf("WARN: [standby] failed to upload direct code archive to standby %q: %s", sb.ColabSession, summarizeCmdError(upCode, nil, 180))
			}
		}
	}

	if sb.BootstrapOpID == "" {
		sb.BootstrapOpID = config.NewRunID()
	}
	sbCfg := *w.Cfg
	sbCfg.RunID = "standby-" + sb.BootstrapOpID[:minInt(8, len(sb.BootstrapOpID))]
	startScript := colab.BuildStartBootstrapOpPython(&sbCfg, colab.BootstrapOptions{
		OpID:               sb.BootstrapOpID,
		KillPrevOp:         true,
		RcloneConfUploaded: rcloneUploaded || !w.Cfg.NoDriveSync,
		WarmReuse:          false,
		HasNewCode:         hasNewCode,
		RerunSetup:         false,
		StandbyPrep:        true,
		JobLogFile:         config.FormatJobLogName(w.jobSeq),
	})

	res := c.ExecPython(ctx, sb.ColabSession, startScript, 45)
	bSt, parseErr := colab.ParseBootstrapOpStatus(res.Stdout)
	if !res.OK() || parseErr != nil {
		if colab.IsLocalNetworkError(res, parseErr) || errors.Is(res.Err, colab.ErrExecLockBusy) {
			sb.LastError = summarizeCmdError(res, parseErr, 200)
			w.syncStandbyToState(st)
			return
		}
		exists, unc := c.SessionExists(ctx, sb.ColabSession)
		if !exists && !unc {
			w.failStandbyBootstrap(ctx, st, "standby VM vanished starting pre-bootstrap", true)
			return
		}
		sb.BootstrapStartFails++
		sb.LastError = summarizeCmdError(res, parseErr, 240)
		if sb.BootstrapStartFails >= 3 {
			w.failStandbyBootstrap(ctx, st, "failed to launch standby pre-bootstrap: "+sb.LastError, false)
			return
		}
		w.syncStandbyToState(st)
		return
	}

	now := w.now()
	sb.BootstrapStarted = true
	sb.BootstrapStartFails = 0
	sb.BootstrapLastPollAt = now
	sb.BootstrapLastPollOK = true
	sb.BootstrapLastProgAt = now
	sb.BootstrapLastSnap = *bSt
	sb.LastHeartbeatAt = now
	sb.LastError = ""
	w.applyStandbyBootstrapStatus(ctx, st, bSt)
}

func (w *Watchdog) pollStandbyBootstrapOnce(ctx context.Context, st *config.SessionState) {
	sb := w.standby
	if sb == nil || sb.State != standbyStateBootstrapping || !sb.BootstrapStarted {
		return
	}
	now := w.now()
	sb.BootstrapLastPollAt = now

	overallTimeout := time.Duration(w.Cfg.BootstrapTimeoutSec) * time.Second
	if overallTimeout <= 0 {
		overallTimeout = time.Duration(config.DefaultBootstrapTimeout) * time.Second
	}
	if !sb.BootstrapStartedAt.IsZero() && now.Sub(sb.BootstrapStartedAt) >= overallTimeout {
		w.failStandbyBootstrap(ctx, st, fmt.Sprintf("standby pre-bootstrap timed out after %s (last phase=%s)", overallTimeout, sb.BootstrapPhase), false)
		return
	}

	stallTimeout := time.Duration(w.Cfg.BootstrapStallTimeoutSec) * time.Second
	if !w.Cfg.BootstrapStallTimeoutDisabled && stallTimeout > 0 && sb.BootstrapLastPollOK && !sb.BootstrapLastProgAt.IsZero() && now.Sub(sb.BootstrapLastProgAt) >= stallTimeout {
		w.failStandbyBootstrap(ctx, st, fmt.Sprintf("standby pre-bootstrap stalled in phase=%q for %s", sb.BootstrapPhase, now.Sub(sb.BootstrapLastProgAt).Round(time.Second)), false)
		return
	}

	c := w.standbyClient()
	pollScript := colab.BuildPollBootstrapOpPython(sb.BootstrapOpID, w.Cfg.Workdir)
	res := c.ExecPython(ctx, sb.ColabSession, pollScript, 30)
	bSt, parseErr := colab.ParseBootstrapOpStatus(res.Stdout)
	if !res.OK() || parseErr != nil {
		if ctx.Err() != nil {
			return
		}
		errDetail := summarizeCmdError(res, parseErr, 240)
		if errors.Is(res.Err, colab.ErrExecLockBusy) {
			sb.BootstrapLastPollOK = false
			if sb.BootstrapFailStart.IsZero() {
				sb.BootstrapFailStart = now
			}
			return
		}
		if colab.IsLocalNetworkError(res, parseErr) {
			sb.BootstrapLastPollOK = false
			sb.BootstrapOfflinePolls++
			if sb.BootstrapFailStart.IsZero() {
				sb.BootstrapFailStart = now
			}
			if sb.BootstrapOfflinePolls >= 3 && sb.BootstrapOfflinePolls%3 == 0 {
				if exists, unc := c.SessionExists(ctx, sb.ColabSession); !exists && !unc {
					w.failStandbyBootstrap(ctx, st, "standby VM vanished during pre-bootstrap", true)
				}
			}
			return
		}
		sb.BootstrapLastPollOK = false
		sb.BootstrapOfflinePolls = 0
		if sb.BootstrapFailStart.IsZero() {
			sb.BootstrapFailStart = now
		}
		sb.BootstrapConsecFails++
		sb.LastError = errDetail
		w.logf("[standby] pre-bootstrap poll failed (%d/6): %s", sb.BootstrapConsecFails, truncate(errDetail, 160))
		if sb.BootstrapConsecFails >= 3 {
			exists, unc := c.SessionExists(ctx, sb.ColabSession)
			if !exists && !unc {
				w.failStandbyBootstrap(ctx, st, "standby VM vanished during pre-bootstrap: "+errDetail, true)
				return
			}
			if unc {
				sb.BootstrapConsecFails = 0
				return
			}
			if exists && sb.BootstrapConsecFails == 4 && !sb.BootstrapKernelRestarted {
				if kr, ok := c.(colab.KernelRestarter); ok {
					sb.BootstrapKernelRestarted = true
					_ = kr.RestartKernel(ctx, sb.ColabSession)
				}
			}
		}
		if sb.BootstrapConsecFails >= 6 {
			w.failStandbyBootstrap(ctx, st, "lost contact polling standby pre-bootstrap: "+errDetail, false)
			return
		}
		w.syncStandbyToState(st)
		_ = w.Store.SaveState(st)
		return
	}

	if !sb.BootstrapFailStart.IsZero() {
		if down := now.Sub(sb.BootstrapFailStart); down > 0 {
			sb.BootstrapLastProgAt = sb.BootstrapLastProgAt.Add(down)
		}
		sb.BootstrapFailStart = time.Time{}
	}
	sb.BootstrapLastPollOK = true
	sb.BootstrapConsecFails = 0
	sb.BootstrapOfflinePolls = 0
	sb.LastHeartbeatAt = now
	sb.LastError = ""
	if bootstrapProgressAdvanced(&sb.BootstrapLastSnap, bSt) {
		sb.BootstrapLastSnap = *bSt
		sb.BootstrapLastProgAt = now
	}
	w.applyStandbyBootstrapStatus(ctx, st, bSt)
}

func (w *Watchdog) applyStandbyBootstrapStatus(ctx context.Context, st *config.SessionState, bSt *colab.BootstrapOpStatus) {
	sb := w.standby
	if sb == nil || bSt == nil {
		return
	}
	now := w.now()
	sb.BootstrapPhase = bSt.Phase
	if bSt.LogTail != "" {
		sb.BootstrapDetail = truncate(bSt.LogTail, 180)
	} else if bSt.Detail != "" {
		sb.BootstrapDetail = truncate(bSt.Detail, 180)
	}
	// C1: StandbyPrep writes standby_prepped.ok (NEVER restored.ok), so Restored stays false until
	// cutover delta restore completes on promotion!
	sb.Restored = bSt.Restored
	sb.SetupDone = bSt.SetupDone

	if bSt.Phase != sb.BootstrapLastPhaseLog || now.Sub(sb.BootstrapLastLogAt) >= 30*time.Second {
		sb.BootstrapLastPhaseLog = bSt.Phase
		sb.BootstrapLastLogAt = now
		w.logf("[standby] pre-bootstrap phase=%s | %s", bSt.Phase, dashEmpty(truncate(sb.BootstrapDetail, 140)))
	}

	switch bSt.Phase {
	case "done":
		sb.State = standbyStateReady
		sb.Prepped = true
		if bSt.SetupDone {
			sb.SetupDone = true
		}
		sb.LastHeartbeatAt = now
		w.syncStandbyToState(st)
		_ = w.Store.SaveState(st)
		w.logf("[standby] pre-bootstrap complete on %q (gpu=%s, %.1f GiB, setup_ran=%v) — READY for cutover (policy=%s)",
			sb.ColabSession, dashEmpty(sb.GPUName), sb.VRAMGB, bSt.SetupRan, w.Cfg.EffectivePreAcquireCutover())
	case "error", "killed":
		errMsg := bSt.Error
		if errMsg == "" {
			errMsg = fmt.Sprintf("standby pre-bootstrap failed (phase=%s, rc=%d)", bSt.Phase, bSt.ExitCode)
		}
		w.failStandbyBootstrap(ctx, st, errMsg, false)
	default:
		w.syncStandbyToState(st)
		_ = w.Store.SaveState(st)
	}
}

// heartbeatStandby sends a lightweight Jupyter kernel probe to a ready/cutting-over standby VM
// so both primary and standby stay alive simultaneously.
func (w *Watchdog) heartbeatStandby(ctx context.Context, st *config.SessionState, force bool, tickSec int) {
	sb := w.standby
	if sb == nil || (sb.State != standbyStateReady && sb.State != standbyStateCuttingOver) {
		return
	}
	if w.networkOffline {
		return
	}
	now := w.now()
	if !force && !sb.LastHeartbeatAt.IsZero() && now.Sub(sb.LastHeartbeatAt) < time.Duration(tickSec)*time.Second {
		return
	}

	c := w.standbyClient()
	res := c.ExecPython(ctx, sb.ColabSession, colab.BuildProbePython(w.Cfg.Workdir, 5), 30)
	_, parseErr := colab.ParseProbeOutput(res.Stdout)
	if !res.OK() || parseErr != nil {
		if colab.IsLocalNetworkError(res, parseErr) || errors.Is(res.Err, colab.ErrExecLockBusy) {
			return
		}
		sb.ConsecHBFails++
		errDetail := summarizeCmdError(res, parseErr, 200)
		sb.LastError = errDetail
		w.logf("[standby] heartbeat probe failed on %q (%d/%d): %s", sb.ColabSession, sb.ConsecHBFails, w.Cfg.FailureThreshold, truncate(errDetail, 160))
		if sb.ConsecHBFails >= w.Cfg.FailureThreshold {
			exists, unc := c.SessionExists(ctx, sb.ColabSession)
			if !exists && !unc {
				w.logf("WARN: [standby] standby VM %q vanished before cutover; clearing standby (primary VM undisturbed)", sb.ColabSession)
				w.standby = nil
				st.Standby = nil
				w.standbyNextRetryAt = now.Add(30 * time.Second)
				_ = w.Store.SaveState(st)
				return
			}
			if unc {
				sb.ConsecHBFails = 0
			} else {
				// L1: Release a permanently wedged standby VM even if still listed on Colab so it never bills forever.
				aliveLimit := maxInt(w.Cfg.FailureThreshold*3, 6)
				if sb.ConsecHBFails >= aliveLimit {
					w.logf("WARN: [standby] standby VM %q kernel unresponsive (%d/%d failures); stopping standby to avoid wasted CUs (primary VM undisturbed)",
						sb.ColabSession, sb.ConsecHBFails, aliveLimit)
					w.stopStandbyVMWithCleanCtx(sb.Account, sb.ColabSession, "standby kernel unresponsive")
					w.standby = nil
					st.Standby = nil
					w.standbyNextRetryAt = now.Add(2 * time.Minute)
					_ = w.Store.SaveState(st)
					return
				}
			}
		}
		w.syncStandbyToState(st)
		return
	}

	sb.ConsecHBFails = 0
	sb.LastHeartbeatAt = now
	sb.LastError = ""
	w.syncStandbyToState(st)
}

func (w *Watchdog) beginRotateTransition(ctx context.Context, st *config.SessionState) bool {
	if w.standby == nil || w.standby.State != standbyStateReady {
		return false
	}
	w.standby.State = standbyStateCuttingOver
	w.syncStandbyToState(st)
	graceSec := w.Cfg.EffectiveRotateGraceSec()
	doSync := !w.Cfg.NoDriveSync
	w.logf("[rotate] starting proactive VM cutover: primary %q -> ready standby %q (sync=%v, rotate_grace=%ds)",
		w.colabSession(), w.standby.ColabSession, doSync, graceSec)
	w.beginPendingTransition(ctx, st, &config.PendingTransition{
		Action:        config.ActionRotate,
		Phase:         "starting_stop",
		PreviousRunID: st.RunID,
		PreviousJobID: currentJobID(st),
		NoSync:        w.Cfg.NoDriveSync,
		GraceSec:      graceSec,
	})
	return true
}

// stopOldPrimaryBestEffort ensures the previous primary VM is ALWAYS explicitly stopped
// before/during promotion (including wedged-kernel VMs that were still listed on Colab!),
// preventing double CU billing and split-brain Drive mirror-syncs (H1).
func (w *Watchdog) stopOldPrimaryBestEffort(ctx context.Context, oldClient colab.Client, oldSess, oldAcct, nextSess, nextAcct string, reason string) {
	if strings.TrimSpace(oldSess) == "" {
		return
	}
	if oldSess == nextSess && (oldAcct == "" || oldAcct == nextAcct) {
		return
	}
	stopCtx := ctx
	var cancel context.CancelFunc
	if stopCtx == nil || stopCtx.Err() != nil {
		stopCtx, cancel = context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
	}
	w.logf("[rotate] stopping old primary VM %q (account=%q, %s)...", oldSess, oldAcct, reason)
	stopRes := oldClient.StopSession(stopCtx, oldSess)
	if !stopRes.OK() && !colab.IsDefinitiveSessionLost(stopRes.Stdout+" "+stopRes.Stderr) {
		stopRes = oldClient.StopSession(stopCtx, oldSess)
	}
	if !stopRes.OK() && !colab.IsDefinitiveSessionLost(stopRes.Stdout+" "+stopRes.Stderr) {
		w.logf("WARN: [rotate] failed to stop old primary VM %q (account=%q): %s — check `colab sessions`!",
			oldSess, oldAcct, summarizeCmdError(stopRes, nil, 240))
	} else {
		w.logf("[rotate] old primary VM %q stopped cleanly.", oldSess)
	}
}

// promoteStandbyToPrimary swaps the active primary VM identity to the ready standby VM,
// permanently pinning the session's active Drive Remote & RcloneConfig across cross-account
// rotation (M4), and marking NeedsDeltaRestore until the post-cutover Drive delta pull succeeds (C1).
func (w *Watchdog) promoteStandbyToPrimary(st *config.SessionState) (oldPrimarySess string, promotedSess string) {
	sb := w.standby
	oldPrimarySess = w.colabSession()
	oldAccount := w.Cfg.EffectiveAccount()
	promotedSess = sb.ColabSession

	// M4: Permanently pin session's active Drive Remote & RcloneConfig when switching accounts
	// so future setActiveAccount calls (attach/adopt/acquire) never split checkpoints across Drives!
	savedRemote := w.Cfg.Remote
	savedRcloneConf := w.Cfg.RcloneConfig
	savedRemoteExp := w.Cfg.RemoteExplicit
	savedRcloneExp := w.Cfg.RcloneConfigExplicit

	crossAccount := sb.Account != nil && sb.Account.Name != "" && sb.Account.Name != oldAccount
	if sb.Account != nil {
		w.activeAccount = cloneAccountProfile(sb.Account)
		if !sb.Account.IsDefault() || len(w.resolveCandidateAccounts()) > 1 || w.Cfg.Account != "" {
			w.Cfg.Account = sb.Account.Name
		}
	}
	w.Cfg.Remote = savedRemote
	w.Cfg.RcloneConfig = savedRcloneConf
	if crossAccount {
		if w.Cfg.Remote != "" {
			w.Cfg.RemoteExplicit = true
		}
		if w.Cfg.RcloneConfig != "" {
			w.Cfg.RcloneConfigExplicit = true
		}
	} else {
		w.Cfg.RemoteExplicit = savedRemoteExp
		w.Cfg.RcloneConfigExplicit = savedRcloneExp
	}

	w.setColabSession(sb.ColabSession)
	w.gpuName = sb.GPUName
	w.vramGB = sb.VRAMGB
	if !sb.AcquiredAt.IsZero() {
		w.vmAcquiredAt = sb.AcquiredAt
	} else {
		w.vmAcquiredAt = w.now().UTC()
	}
	w.vmAcquiredAtEstimated = false
	w.earlyLossCleared = w.now().Sub(w.vmAcquiredAt) >= 5*time.Minute
	w.earlyLossCount = 0
	w.lowDiskNotified = false
	w.rcloneUploaded = !w.Cfg.NoDriveSync
	if sb.ConfHash != "" {
		w.rcloneUploadedHash = sb.ConfHash
	} else if w.rcloneUploaded {
		w.rcloneUploadedHash = unknownDriveConfHash
	} else {
		w.rcloneUploadedHash = ""
	}
	// C1: Mark Restored=false & NeedsDeltaRestore=true (persisted in state.json) until the
	// post-cutover ForceDriveRestore bootstrap succeeds and writes restored.ok on the VM!
	needsDelta := !w.Cfg.NoDriveSync
	w.pendingCutoverDeltaRestore = needsDelta
	w.setVMMarkers(false, sb.SetupDone)

	w.standby = nil
	w.standbyNextRetryAt = time.Time{}
	w.standbyPermanentBlocked = false
	w.standbyRotateSyncFails = 0
	w.standbyRotateSyncFailAt = ""

	st.Rotations++
	st.Account = w.Cfg.Account
	st.ColabSession = w.Cfg.ColabSession
	st.GPUName = w.gpuName
	st.VRAMGB = w.vramGB
	st.VMAcquiredAt = w.vmAcquiredAtRFC3339()
	st.NeedsDeltaRestore = needsDelta
	st.Standby = nil
	st.PendingTransition = nil

	_ = w.Store.SaveConfig(w.Cfg)
	_ = w.Store.SaveState(st)
	return oldPrimarySess, promotedSess
}

// verifyStandbyLiveForCutover checks whether the standby VM is confirmed alive.
// Returns (alive, uncertain). Never treats an uncertain API blip as alive when primary is still live (L4).
func (w *Watchdog) verifyStandbyLiveForCutover(ctx context.Context) (alive bool, uncertain bool) {
	if w.standby == nil || strings.TrimSpace(w.standby.ColabSession) == "" {
		return false, false
	}
	sbClient := w.standbyClient()
	exists, unc := sbClient.SessionExists(ctx, w.standby.ColabSession)
	if exists {
		return true, false
	}
	if !unc {
		return false, false
	}
	// SessionExists uncertain (e.g. API blip): try a direct probe on standby to disambiguate!
	pRes := sbClient.ExecPython(ctx, w.standby.ColabSession, colab.BuildProbePython(w.Cfg.Workdir, 1), 15)
	if _, pErr := colab.ParseProbeOutput(pRes.Stdout); pRes.OK() && pErr == nil {
		return true, false
	}
	if !pRes.OK() && colab.IsDefinitiveSessionLost(pRes.Stdout+" "+pRes.Stderr) {
		return false, false
	}
	return false, true
}

// completeRotateTransition finishes a proactive ActionRotate cutover after the old primary job
// has stopped and flushed its final Drive sync (or after the old primary vanished/wedged mid-stop).
// Returns (exitNow, exitRC, exitErr) if fatal.
func (w *Watchdog) completeRotateTransition(ctx context.Context, st *config.SessionState, tr *config.PendingTransition, primaryLost bool) (bool, int, error) {
	ack := &config.ControlAck{ID: tr.CommandID}
	oldClient := w.activeClient()
	oldSess := w.colabSession()
	oldAcct := w.Cfg.EffectiveAccount()

	// Verify standby is confirmed alive BEFORE stopping a still-live primary (L4).
	standbyAlive, standbyUncertain := w.verifyStandbyLiveForCutover(ctx)
	if standbyUncertain && !primaryLost {
		// L4: Do not blindly kill a live primary while Colab API is unreachable/uncertain!
		// Keep PendingTransition intact so the next tick retries cutover once connectivity returns.
		tr.Phase = "waiting_cutover"
		tr.Detail = "standby status uncertain (Colab API unreachable); deferring cutover before stopping primary"
		_ = w.Store.SaveState(st)
		w.logf("WARN: [rotate] %s", tr.Detail)
		return false, 0, nil
	}

	if !standbyAlive && !standbyUncertain {
		if w.standby != nil {
			w.logf("WARN: [rotate] standby VM %q vanished right before cutover!", w.standby.ColabSession)
		}
		w.standby = nil
		st.Standby = nil
		st.PendingTransition = nil
		// M2: Add backoff so we don't immediately re-acquire & SIGTERM the job again on the next tick!
		w.standbyNextRetryAt = w.now().Add(5 * time.Minute)
		if !primaryLost {
			w.logf("WARN: [rotate] standby unavailable after stopping primary job; recovering on existing primary %q (next standby retry in 5m)", oldSess)
			if tr.TargetJob != nil {
				archiveJob(st, "replaced", nil, w.now().UTC().Format(time.RFC3339))
				if tr.ClearQueue {
					_, _ = w.Store.ClearQueue()
				}
				if err := w.launchJobOnWarmVM(ctx, tr.TargetJob, st, false, false); err != nil {
					ack.OK = false
					ack.Error = err.Error()
					ack.VMState = st.VMState
					if tr.CommandID != "" {
						_ = w.Store.WriteAck(ack)
					}
					return false, 0, nil
				}
				ack.OK = true
				if st.CurrentJob != nil {
					ack.JobID = st.CurrentJob.ID
				}
				ack.RunID = st.RunID
				ack.VMState = st.VMState
				ack.Message = fmt.Sprintf("standby unavailable; launched %s on existing primary VM", jobLabel(tr.TargetJob))
				if tr.CommandID != "" {
					_ = w.Store.WriteAck(ack)
				}
				return false, 0, nil
			}
			if tr.CancelAfterRotate {
				archiveJob(st, "cancelled", nil, w.now().UTC().Format(time.RFC3339))
				if tr.ClearQueue {
					_, _ = w.Store.ClearQueue()
				}
				w.enterIdle(ctx, st, "job cancelled during rotation (standby unavailable)")
				ack.OK = true
				ack.VMState = st.VMState
				ack.Message = "job cancelled; holding primary VM idle"
				if tr.CommandID != "" {
					_ = w.Store.WriteAck(ack)
				}
				return false, 0, nil
			}
			w.Cfg.RunID = config.NewRunID()
			_ = w.Store.SaveConfig(w.Cfg)
			if err := w.bootstrapAndStartJob(ctx, true, false); err != nil {
				w.logf("WARN: [rotate] relaunch on primary failed: %v", err)
				st.LastError = err.Error()
				st.Status = "running"
				st.VMState = "running"
				_ = w.Store.SaveState(st)
				return false, 0, nil
			}
			st.RunID = w.Cfg.RunID
			if st.CurrentJob != nil {
				st.CurrentJob.RunID = w.Cfg.RunID
			}
			st.Status = "running"
			st.VMState = "running"
			st.LastHeartbeatAt = w.now().Format(time.RFC3339)
			_ = w.Store.SaveState(st)
			return false, 0, nil
		}

		// Both primary AND standby vanished: clean up wedged primary best-effort and fall back to fresh recovery!
		w.stopOldPrimaryBestEffort(ctx, oldClient, oldSess, oldAcct, "", "", "primary lost during rotation")
		w.logf("WARN: [rotate] both primary and standby vanished; falling back to fresh VM recovery...")
		if tr.CancelAfterRotate {
			archiveJob(st, "cancelled", nil, w.now().UTC().Format(time.RFC3339))
			st.Status = "stopped"
			st.VMState = "stopped"
			_ = w.Store.SaveState(st)
			if tr.CommandID != "" {
				ack.OK = true
				ack.VMState = "stopped"
				ack.Message = "job cancelled; VMs disconnected"
				_ = w.Store.WriteAck(ack)
			}
			return true, 0, nil
		}
		if tr.TargetJob != nil {
			archiveJob(st, "replaced", nil, w.now().UTC().Format(time.RFC3339))
			if tr.ClearQueue {
				_, _ = w.Store.ClearQueue()
			}
			if _, err := w.prepareJobConfigAndArchive(ctx, tr.TargetJob, st); err != nil {
				st.Status = "failed"
				st.VMState = "stopped"
				st.LastError = err.Error()
				_ = w.Store.SaveState(st)
				if tr.CommandID != "" {
					ack.OK = false
					ack.Error = err.Error()
					ack.VMState = "stopped"
					_ = w.Store.WriteAck(ack)
				}
				return true, 1, err
			}
		}
		if err := w.ProvisionAndLaunch(ctx, true); err != nil {
			st.Status = "failed"
			st.VMState = "stopped"
			st.LastError = err.Error()
			_ = w.Store.SaveState(st)
			if tr.CommandID != "" {
				ack.OK = false
				ack.Error = err.Error()
				ack.VMState = "stopped"
				_ = w.Store.WriteAck(ack)
			}
			return true, 1, err
		}
		st.Account = w.Cfg.Account
		st.ColabSession = w.Cfg.ColabSession
		st.GPUName = w.gpuName
		st.VRAMGB = w.vramGB
		st.VMAcquiredAt = w.vmAcquiredAtRFC3339()
		st.NeedsDeltaRestore = false
		st.Status = "running"
		st.VMState = "running"
		st.LastHeartbeatAt = w.now().Format(time.RFC3339)
		_ = w.Store.SaveState(st)
		if tr.CommandID != "" {
			ack.OK = true
			ack.RunID = st.RunID
			ack.VMState = st.VMState
			ack.Message = "recovered on fresh VM after primary and standby disconnected"
			_ = w.Store.WriteAck(ack)
		}
		return false, 0, nil
	}

	// H1: ALWAYS explicitly stop the old primary VM FIRST (even if primaryLost was triggered via a
	// wedged kernel still listed on Colab!) to end double-CU billing and prevent split-brain syncs!
	sbAcct := config.DefaultAccountName
	if w.standby.Account != nil && w.standby.Account.Name != "" {
		sbAcct = w.standby.Account.Name
	}
	stopReason := "ending double-CU overlap on cutover"
	if primaryLost {
		stopReason = "cleaning up unresponsive/lost primary before promoting standby"
	}
	w.stopOldPrimaryBestEffort(ctx, oldClient, oldSess, oldAcct, w.standby.ColabSession, sbAcct, stopReason)

	// Step 2: Promote standby -> primary (persists NeedsDeltaRestore=true until delta pull succeeds!).
	_, promotedSess := w.promoteStandbyToPrimary(st)

	// Step 3: Resume or launch target work on promoted standby with fast delta Drive pull!
	if tr.TargetJob != nil {
		archiveJob(st, "replaced", nil, w.now().UTC().Format(time.RFC3339))
		if tr.ClearQueue {
			_, _ = w.Store.ClearQueue()
		}
		if err := w.launchJobOnWarmVM(ctx, tr.TargetJob, st, false, false); err != nil {
			if w.Cfg.IdleTimeoutSec <= 0 {
				w.Cfg.IdleTimeoutSec = config.DefaultCancelIdleSec
			}
			if !w.bootstrapHold {
				w.enterIdle(ctx, st, "replace launch failed after rotation; holding fresh VM warm")
			}
			ack.OK = false
			ack.Error = err.Error()
			ack.VMState = st.VMState
			if tr.CommandID != "" {
				_ = w.Store.WriteAck(ack)
			}
			return false, 0, nil
		}
		ack.OK = true
		if st.CurrentJob != nil {
			ack.JobID = st.CurrentJob.ID
		}
		ack.RunID = st.RunID
		ack.VMState = st.VMState
		ack.Message = fmt.Sprintf("rotated to standby VM %q and launched replacement %s", promotedSess, jobLabel(tr.TargetJob))
		if tr.CommandID != "" {
			_ = w.Store.WriteAck(ack)
		}
		w.notify("VM Rotated & Job Replaced", fmt.Sprintf("Session %q promoted standby %q (%s) and started %s.", w.Cfg.Session, promotedSess, dashEmpty(st.GPUName), jobLabel(tr.TargetJob)), notify.LevelInfo)
		return false, 0, nil
	}

	if tr.CancelAfterRotate {
		archiveJob(st, "cancelled", nil, w.now().UTC().Format(time.RFC3339))
		if tr.ClearQueue {
			_, _ = w.Store.ClearQueue()
		}
		if tr.AdvanceNext {
			_, _ = w.Store.SetQueuePaused(false, "")
			launched, err := w.tryPopAndLaunchQueued(ctx, st)
			if err != nil {
				w.enterIdle(ctx, st, "next queued job failed after rotation cancel")
				ack.OK = false
				ack.Error = err.Error()
				ack.VMState = st.VMState
				if tr.CommandID != "" {
					_ = w.Store.WriteAck(ack)
				}
				return false, 0, nil
			}
			if launched && st.CurrentJob != nil {
				ack.OK = true
				ack.JobID = st.CurrentJob.ID
				ack.RunID = st.RunID
				ack.VMState = st.VMState
				ack.Message = fmt.Sprintf("rotated to standby %q, cancelled previous job, and started queued job %s", promotedSess, st.CurrentJob.ID)
				if tr.CommandID != "" {
					_ = w.Store.WriteAck(ack)
				}
				return false, 0, nil
			}
		} else if q, err := w.Store.LoadQueue(); err == nil && len(q.Jobs) > 0 {
			_, _ = w.Store.SetQueuePaused(true, "paused after manual cancel during rotation")
		}
		if w.Cfg.IdleTimeoutSec <= 0 {
			w.Cfg.IdleTimeoutSec = config.DefaultCancelIdleSec
			_ = w.Store.SaveConfig(w.Cfg)
		}
		w.enterIdle(ctx, st, fmt.Sprintf("cancelled job and rotated onto fresh standby VM %q", promotedSess))
		ack.OK = true
		ack.VMState = st.VMState
		ack.Message = fmt.Sprintf("cancelled job and rotated onto fresh standby VM %q (held idle for %s)", promotedSess, config.FormatDurationSec(st.IdleTimeoutSec))
		if tr.CommandID != "" {
			_ = w.Store.WriteAck(ack)
		}
		return false, 0, nil
	}

	// Normal immediate rotation cutover: generate fresh RunID (so old status.json from Drive
	// can NEVER be mistaken for this resumed run exiting!) and launch with fast delta pull.
	newRunID := config.NewRunID()
	w.Cfg.RunID = newRunID
	_ = w.Store.SaveConfig(w.Cfg)

	if w.Cfg.NoDriveSync {
		w.logf("WARN: [rotate] --no-drive-sync is set; local outputs from old primary %q were not synced to Drive before cutover", oldSess)
	}
	w.logf("[rotate] pulling delta Drive state and resuming job on promoted VM %q (run_id=%s)...", promotedSess, newRunID)
	// Use bootstrapAndStartJob (which honors w.pendingCutoverDeltaRestore -> ForceDriveRestore=true
	// and clears it ONLY on success!).
	if err := w.bootstrapAndStartJob(ctx, true, false); err != nil {
		vanished, _ := w.vmVanishedBeforeJobStart(ctx, err)
		if !vanished && w.shouldHoldOnBootstrapFailure() {
			w.enterBootstrapFailedHold(ctx, st, &bootstrapFailedVMAliveError{err: err, warmReuse: true}, true)
			return false, 0, nil
		}
		w.logf("WARN: [rotate] failed to launch resumed job on promoted standby %q: %v — falling back to recovery", promotedSess, err)
		st.Status = "running"
		st.VMState = "running"
		st.LastError = err.Error()
		_ = w.Store.SaveState(st)
		return false, 0, nil
	}

	st.NeedsDeltaRestore = false
	st.RunID = newRunID
	if st.CurrentJob != nil {
		st.CurrentJob.RunID = newRunID
		st.CurrentJob.Status = "running"
	} else {
		w.startNewJobRecord(st, fmt.Sprintf("job-%03d", w.jobSeq), w.Cfg.JobName)
	}
	st.Status = "running"
	st.VMState = "running"
	st.BootstrapPhase = ""
	st.BootstrapDetail = ""
	st.LastError = ""
	st.LastHeartbeatAt = w.now().Format(time.RFC3339)
	w.refreshCURate(ctx, st)
	w.refreshQueueMeta(st)
	_ = w.Store.SaveState(st)
	w.logf("[rotate] rotation #%d complete: promoted %q (account=%q, gpu=%s %.1f GiB) and resumed %s (run_id=%s); old primary %q released",
		st.Rotations, promotedSess, w.Cfg.EffectiveAccount(), dashEmpty(st.GPUName), st.VRAMGB, currentJobID(st), newRunID, oldSess)
	w.notify(
		"VM Rotated — Resumed on Fresh Standby",
		fmt.Sprintf("Session %q rotated (#%d) from %q to fresh %s (%.1f GiB, session=%q, account=%q) with zero reprovision gap.",
			w.Cfg.Session, st.Rotations, oldSess, dashEmpty(st.GPUName), st.VRAMGB, promotedSess, w.Cfg.EffectiveAccount()),
		notify.LevelInfo,
	)
	return false, 0, nil
}

// cutoverStandbyAfterJobExit handles job-boundary & idle cutover: verifies standby is alive,
// stops the old expiring primary VM, and promotes the ready standby VM (with NeedsDeltaRestore=true
// so outbound sync is blocked until the next warm job pulls Drive delta!).
func (w *Watchdog) cutoverStandbyAfterJobExit(ctx context.Context, st *config.SessionState) bool {
	if w.standby == nil || w.standby.State != standbyStateReady {
		return false
	}
	alive, unc := w.verifyStandbyLiveForCutover(ctx)
	if !alive {
		if !unc {
			w.logf("WARN: [rotate] ready standby %q vanished before cutover; staying on primary %q", w.standby.ColabSession, w.colabSession())
			w.standby = nil
			st.Standby = nil
			w.standbyNextRetryAt = w.now().Add(5 * time.Minute)
			_ = w.Store.SaveState(st)
		} else {
			w.logf("WARN: [rotate] standby %q status uncertain; deferring cutover (staying on primary %q)", w.standby.ColabSession, w.colabSession())
		}
		return false
	}

	oldClient := w.activeClient()
	oldSess := w.colabSession()
	oldAcct := w.Cfg.EffectiveAccount()
	sbAcct := config.DefaultAccountName
	if w.standby.Account != nil && w.standby.Account.Name != "" {
		sbAcct = w.standby.Account.Name
	}
	w.stopOldPrimaryBestEffort(ctx, oldClient, oldSess, oldAcct, w.standby.ColabSession, sbAcct, "job-boundary/idle cutover")

	_, promotedSess := w.promoteStandbyToPrimary(st)
	w.logf("[rotate] rotation #%d complete: promoted %q (%s, %.1f GiB, account=%q); old primary %q released",
		st.Rotations, promotedSess, dashEmpty(st.GPUName), st.VRAMGB, w.Cfg.EffectiveAccount(), oldSess)
	w.notify(
		"VM Rotated",
		fmt.Sprintf("Session %q rotated (#%d) onto fresh standby %q (%s, %.1f GiB); old primary %q stopped.",
			w.Cfg.Session, st.Rotations, promotedSess, dashEmpty(st.GPUName), st.VRAMGB, oldSess),
		notify.LevelInfo,
	)
	return true
}

func stPrevAccount(st *config.SessionState) string {
	if st == nil {
		return ""
	}
	return strings.TrimSpace(st.Account)
}

// serviceControlCommandsDuringFailover handles non-destructive control commands (hold, wake,
// resume-queue) while waiting for an in-flight standby bootstrap during primary failover so
// CLI calls never time out after 30s (M3). Just like the main running loop, `hold --release`
// updates post-job idle_timeout_sec=0 WITHOUT discarding the live standby VM!
func (w *Watchdog) serviceControlCommandsDuringFailover(ctx context.Context, st *config.SessionState) {
	cmds, err := w.Store.ListCommands()
	if err != nil || len(cmds) == 0 {
		return
	}
	for _, cmd := range cmds {
		switch cmd.Action {
		case config.ActionHold:
			w.Store.DeleteCommand(cmd.FileName)
			hasPreAcquireUpdate := cmd.PreAcquireAfterSec != nil || cmd.PreAcquireCutover != "" || cmd.RotateGraceSec != nil
			if cmd.IdleTimeoutSec == nil && !hasPreAcquireUpdate {
				_ = w.Store.WriteAck(&config.ControlAck{
					ID:      cmd.ID,
					OK:      false,
					Error:   "missing idle_timeout_sec or pre-acquire configuration",
					VMState: st.VMState,
				})
				continue
			}
			ack := &config.ControlAck{ID: cmd.ID, OK: true, VMState: st.VMState}
			var parts []string
			if cmd.PreAcquireAfterSec != nil {
				sec := *cmd.PreAcquireAfterSec
				if sec < 0 {
					sec = 0
				}
				w.Cfg.PreAcquireAfterSec = sec
				if sec == 0 {
					parts = append(parts, "pre-acquire disabled")
				} else {
					parts = append(parts, fmt.Sprintf("pre-acquire after %s", config.FormatDurationSec(sec)))
				}
			}
			if cmd.PreAcquireCutover != "" {
				w.Cfg.PreAcquireCutover = cmd.PreAcquireCutover
				parts = append(parts, "cutover="+w.Cfg.EffectivePreAcquireCutover())
			}
			if cmd.RotateGraceSec != nil && *cmd.RotateGraceSec > 0 {
				w.Cfg.RotateGraceSec = *cmd.RotateGraceSec
				parts = append(parts, "rotate-grace="+config.FormatDurationSec(w.Cfg.EffectiveRotateGraceSec()))
			}
			if cmd.IdleTimeoutSec != nil {
				w.Cfg.IdleTimeoutSec = *cmd.IdleTimeoutSec
				w.Cfg.AllowLongIdle = cmd.AllowLongIdle
				st.IdleTimeoutSec = *cmd.IdleTimeoutSec
				parts = append(parts, "post-job idle timeout="+config.FormatDurationSec(*cmd.IdleTimeoutSec))
			}
			_ = w.Store.SaveConfig(w.Cfg)
			_ = w.Store.SaveState(st)
			ack.Message = strings.Join(parts, ", ")
			_ = w.Store.WriteAck(ack)
		case config.ActionWake:
			w.Store.DeleteCommand(cmd.FileName)
			w.refreshQueueMeta(st)
			_ = w.Store.SaveState(st)
			_ = w.Store.WriteAck(&config.ControlAck{
				ID:      cmd.ID,
				OK:      true,
				VMState: st.VMState,
				Message: fmt.Sprintf("failover in progress onto standby; queue has %d job(s)", st.QueueLen),
			})
		case config.ActionResumeQueue:
			w.Store.DeleteCommand(cmd.FileName)
			if q, qErr := w.Store.SetQueuePaused(false, ""); qErr == nil && q != nil {
				st.QueueLen = len(q.Jobs)
				st.QueuePaused = false
				st.QueuePauseReason = ""
				_ = w.Store.SaveState(st)
				_ = w.Store.WriteAck(&config.ControlAck{
					ID:      cmd.ID,
					OK:      true,
					VMState: st.VMState,
					Message: fmt.Sprintf("queue resumed (%d job(s) pending; failover in progress)", len(q.Jobs)),
				})
			}
		}
	}
}

// waitStandbyBootstrapDone waits for an already-running StandbyPrep op to finish during primary
// failover while still servicing control commands so CLI calls never stall (M3).
func (w *Watchdog) waitStandbyBootstrapDone(ctx context.Context, st *config.SessionState) bool {
	if w.standby == nil {
		return false
	}
	if w.standby.State == standbyStateReady {
		return true
	}
	if w.standby.State != standbyStateBootstrapping {
		return false
	}
	w.logf("[rotate] primary VM lost while standby %q is pre-bootstrapping (phase=%s); finishing standby prep for fast failover...",
		w.standby.ColabSession, dashEmpty(w.standby.BootstrapPhase))
	for w.standby != nil && w.standby.State == standbyStateBootstrapping {
		if ctx.Err() != nil {
			return false
		}
		w.serviceControlCommandsDuringFailover(ctx, st)
		if !w.standby.BootstrapStarted {
			w.startStandbyPreBootstrap(ctx, st)
		} else {
			w.pollStandbyBootstrapOnce(ctx, st)
		}
		if w.standby == nil || w.standby.State != standbyStateBootstrapping {
			break
		}
		if !w.sleep(ctx, w.standbyBootstrapPollInterval()) {
			return false
		}
	}
	return w.standby != nil && w.standby.State == standbyStateReady
}

// failoverToStandbyOnPrimaryLoss attempts instant failover when the primary VM unexpectedly
// disappears (or becomes permanently unresponsive/wedged) while running a job, ALWAYS stopping
// the old primary best-effort before promoting (H1).
// Returns (handled, enteredBootstrapHold).
func (w *Watchdog) failoverToStandbyOnPrimaryLoss(ctx context.Context, st *config.SessionState) (handled bool, enteredHold bool) {
	if w.standby == nil {
		return false, false
	}
	oldClient := w.activeClient()
	oldSess := w.colabSession()
	oldAcct := w.Cfg.EffectiveAccount()

	// Case 1: Standby was still racing in background — cancel racer cleanly (capturing any instant win!).
	if w.standby.State == standbyStateAcquiring {
		won := w.cancelStandbyAcquire(false)
		w.standby = nil
		st.Standby = nil
		if won == nil {
			_ = w.Store.SaveState(st)
			return false, false
		}
		sbAcct := config.DefaultAccountName
		if won.Account != nil && won.Account.Name != "" {
			sbAcct = won.Account.Name
		}
		// H1: Stop any wedged old primary VM before promoting!
		w.stopOldPrimaryBestEffort(ctx, oldClient, oldSess, oldAcct, won.ColabSession, sbAcct, "primary lost/wedged before promoting just-won standby")

		w.standby = &standbyRuntime{
			Account:      won.Account,
			ColabSession: won.ColabSession,
			GPUName:      won.GPUName,
			VRAMGB:       won.VRAMGB,
			State:        standbyStateReady,
			AcquiredAt:   won.AcquiredAt,
		}
		_, promotedSess := w.promoteStandbyToPrimary(st)
		newRunID := config.NewRunID()
		w.Cfg.RunID = newRunID
		_ = w.Store.SaveConfig(w.Cfg)
		w.logf("[rotate] primary VM lost just as standby %q was acquired — bootstrapping & resuming directly on standby!", promotedSess)
		if err := w.bootstrapAndStartJob(ctx, false, true); err != nil {
			vanished, _ := w.vmVanishedBeforeJobStart(ctx, err)
			if !vanished && w.shouldHoldOnBootstrapFailure() {
				w.enterBootstrapFailedHold(ctx, st, &bootstrapFailedVMAliveError{err: err, warmReuse: false}, true)
				return true, true
			}
			w.logf("WARN: [rotate] bootstrap on just-won standby %q failed: %v; falling back to normal recovery", promotedSess, err)
			return false, false
		}
		st.NeedsDeltaRestore = false
		st.RunID = newRunID
		if st.CurrentJob != nil {
			st.CurrentJob.RunID = newRunID
			st.CurrentJob.Status = "running"
		}
		st.Status = "running"
		st.VMState = "running"
		st.LastError = ""
		st.LastHeartbeatAt = w.now().Format(time.RFC3339)
		w.refreshCURate(ctx, st)
		w.refreshQueueMeta(st)
		_ = w.Store.SaveState(st)
		w.notify("Primary VM Lost — Promoted Fresh Standby", fmt.Sprintf("Session %q failed over immediately onto standby %q (%s, %.1f GiB).", w.Cfg.Session, promotedSess, dashEmpty(st.GPUName), st.VRAMGB), notify.LevelInfo)
		return true, false
	}

	// Case 2: Standby is pre-bootstrapping — let StandbyPrep finish rather than throwing away the GPU!
	if w.standby.State == standbyStateBootstrapping {
		if !w.waitStandbyBootstrapDone(ctx, st) {
			return false, false
		}
	}

	// Case 3: Standby is READY — verify live, stop old primary (H1), promote immediately with 0 reprovision wait!
	if w.standby == nil || w.standby.State != standbyStateReady {
		return false, false
	}
	if alive, unc := w.verifyStandbyLiveForCutover(ctx); !alive && !unc {
		w.logf("WARN: [rotate] standby VM %q also vanished during primary failover; falling back to fresh acquisition", w.standby.ColabSession)
		w.standby = nil
		st.Standby = nil
		_ = w.Store.SaveState(st)
		return false, false
	}

	sbAcct := config.DefaultAccountName
	if w.standby.Account != nil && w.standby.Account.Name != "" {
		sbAcct = w.standby.Account.Name
	}
	// H1: ALWAYS best-effort stop the old primary VM before promoting so a wedged-kernel VM never double-bills or split-brain syncs!
	w.stopOldPrimaryBestEffort(ctx, oldClient, oldSess, oldAcct, w.standby.ColabSession, sbAcct, "primary lost/wedged before promoting ready standby")

	_, promotedSess := w.promoteStandbyToPrimary(st)
	newRunID := config.NewRunID()
	w.Cfg.RunID = newRunID
	_ = w.Store.SaveConfig(w.Cfg)

	w.logf("[rotate] primary VM %q lost — promoting ready standby %q (%s, %.1f GiB) for immediate failover (run_id=%s)...",
		oldSess, promotedSess, dashEmpty(st.GPUName), st.VRAMGB, newRunID)
	// Use bootstrapAndStartJob (which honors w.pendingCutoverDeltaRestore -> ForceDriveRestore=true
	// and clears it ONLY on success!).
	if err := w.bootstrapAndStartJob(ctx, true, false); err != nil {
		vanished, _ := w.vmVanishedBeforeJobStart(ctx, err)
		if !vanished && w.shouldHoldOnBootstrapFailure() {
			w.enterBootstrapFailedHold(ctx, st, &bootstrapFailedVMAliveError{err: err, warmReuse: true}, true)
			return true, true
		}
		w.logf("WARN: [rotate] failover launch on standby %q failed: %v; falling back to normal recovery", promotedSess, err)
		return false, false
	}

	st.NeedsDeltaRestore = false
	st.RunID = newRunID
	if st.CurrentJob != nil {
		st.CurrentJob.RunID = newRunID
		st.CurrentJob.Status = "running"
	}
	st.Status = "running"
	st.VMState = "running"
	st.BootstrapPhase = ""
	st.BootstrapDetail = ""
	st.LastError = ""
	st.LastHeartbeatAt = w.now().Format(time.RFC3339)
	w.refreshCURate(ctx, st)
	w.refreshQueueMeta(st)
	_ = w.Store.SaveState(st)
	w.notify(
		"Primary VM Lost — Promoted Ready Standby",
		fmt.Sprintf("Session %q primary VM %q disconnected; immediately promoted ready standby %q (%s, %.1f GiB, rotation #%d) with zero reprovision wait.",
			w.Cfg.Session, oldSess, promotedSess, dashEmpty(st.GPUName), st.VRAMGB, st.Rotations),
		notify.LevelWarning,
	)
	return true, false
}

// restoreStandbyOnAttach checks whether a persisted standby VM from before a watchdog respawn
// is still live on Colab and either re-adopts it (if pre-acquire is enabled or rotation is in flight)
// or stops it cleanly if pre-acquire was disabled on attach (M5).
func (w *Watchdog) restoreStandbyOnAttach(ctx context.Context, prevState *config.SessionState, st *config.SessionState) {
	if prevState == nil || prevState.Standby == nil || strings.TrimSpace(prevState.Standby.ColabSession) == "" {
		return
	}
	prevSB := prevState.Standby
	if prevSB.ColabSession == w.colabSession() && (prevSB.Account == "" || prevSB.Account == w.Cfg.EffectiveAccount()) {
		// Attached directly onto what used to be the standby (primary already gone!).
		st.Standby = nil
		return
	}
	acctProf := w.resolveAccountProfileByName(prevSB.Account)
	c := w.standbyClientForAccount(acctProf)
	exists, unc := c.SessionExists(ctx, prevSB.ColabSession)
	if !exists && !unc {
		w.logf("[standby] previous standby VM %q is no longer active; clearing standby state", prevSB.ColabSession)
		st.Standby = nil
		return
	}

	// M5: If pre-acquire is disabled (e.g. `attach --pre-acquire-after 0`) and no ActionRotate is
	// already mid-flight, stop the orphaned standby immediately instead of re-adopting it!
	inFlightRotate := prevState.PendingTransition != nil && prevState.PendingTransition.Action == config.ActionRotate
	if w.Cfg.PreAcquireAfterSec <= 0 && !inFlightRotate {
		w.stopStandbyVMWithCleanCtx(acctProf, prevSB.ColabSession, "pre-acquire disabled on attach")
		st.Standby = nil
		return
	}

	var acqAt time.Time
	if prevSB.AcquiredAt != "" {
		if parsed, err := time.Parse(time.RFC3339, prevSB.AcquiredAt); err == nil {
			acqAt = parsed
		}
	}
	if acqAt.IsZero() {
		acqAt = w.now().UTC()
	}

	state := prevSB.State
	if state == "" || state == standbyStateAcquiring || state == standbyStateCuttingOver {
		if prevSB.Prepped || prevSB.Restored {
			state = standbyStateReady
		} else {
			state = standbyStateBootstrapping
		}
	}
	now := w.now()
	w.standby = &standbyRuntime{
		Account:             acctProf,
		ColabSession:        prevSB.ColabSession,
		GPUName:             prevSB.GPUName,
		VRAMGB:              prevSB.VRAMGB,
		State:               state,
		AcquiredAt:          acqAt,
		ConfHash:            unknownDriveConfHash,
		BootstrapOpID:       prevSB.BootstrapOpID,
		BootstrapStarted:    state == standbyStateBootstrapping && prevSB.BootstrapOpID != "",
		BootstrapPhase:      prevSB.BootstrapPhase,
		BootstrapDetail:     prevSB.BootstrapDetail,
		BootstrapStartedAt:  now,
		BootstrapLastProgAt: now,
		LastHeartbeatAt:     now,
		Restored:            prevSB.Restored,
		Prepped:             prevSB.Prepped || state == standbyStateReady,
		SetupDone:           prevSB.SetupDone,
	}
	w.syncStandbyToState(st)
	w.logf("[standby] re-adopted live standby VM %q (account=%q, state=%s, gpu=%s %.1f GiB)",
		prevSB.ColabSession, acctProf.Name, state, dashEmpty(prevSB.GPUName), prevSB.VRAMGB)
}
