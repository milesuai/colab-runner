package watchdog

import (
	"context"
	"fmt"
	"sort"
	"strings"
	"sync"

	"github.com/milesuai/colab-runner/internal/colab"
	"github.com/milesuai/colab-runner/internal/config"
)

// GPUQuotaStatus describes live usage, known/learned cap, and immediate acquirability for one GPU tier on one account.
type GPUQuotaStatus struct {
	GPU       string  `json:"gpu"`
	Active    int     `json:"active"`
	Cap       int     `json:"cap"` // 0 = unknown / uncapped
	CapSource string  `json:"cap_source,omitempty"`
	RateCUHr  float64 `json:"rate_cu_hr,omitempty"`
	Available bool    `json:"available"`
	Reason    string  `json:"reason,omitempty"`
}

// AccountSnapshot captures live balance, burn rate, active assignments, and GPU quota availability for one account.
type AccountSnapshot struct {
	Account       string                   `json:"account"`
	Email         string                   `json:"email,omitempty"`
	AuthProvider  string                   `json:"auth_provider"`
	Profile       *config.AccountProfile   `json:"-"`
	Usage         colab.UsageInfo          `json:"usage"`
	Assignments   []colab.ActiveAssignment `json:"assignments,omitempty"`
	ActiveByGPU   map[string]int           `json:"active_by_gpu"`
	BudgetFloorCU float64                  `json:"budget_floor_cu,omitempty"`
	HeadroomCU    float64                  `json:"headroom_cu,omitempty"`
	BelowBudget   bool                     `json:"below_budget,omitempty"`
	Offline       bool                     `json:"offline,omitempty"`
	Err           string                   `json:"error,omitempty"`
	GPUs          []GPUQuotaStatus         `json:"gpus"`
	Acquirable    []string                 `json:"acquirable"`
}

// FleetLimitsReport aggregates snapshots across all inspected accounts.
type FleetLimitsReport struct {
	Accounts          []*AccountSnapshot `json:"accounts"`
	TotalBalanceCU    float64            `json:"total_balance_cu"`
	TotalUsageRateHr  float64            `json:"total_usage_rate_hourly"`
	TotalActiveVMs    int                `json:"total_active_vms"`
	BestNextGPU       string             `json:"best_next_gpu,omitempty"`
	BestNextAccount   string             `json:"best_next_account,omitempty"`
	BestNextRateCUHr  float64            `json:"best_next_rate_cu_hr,omitempty"`
}

func clientForProfile(base colab.Client, prof *config.AccountProfile) colab.Client {
	if base == nil {
		return nil
	}
	if prof == nil {
		return base
	}
	if fac, ok := base.(colab.AccountClientFactory); ok {
		return fac.ForAccount(colab.AccountConfigFromProfile(prof))
	}
	return base
}

func effectiveBudgetFloor(prof *config.AccountProfile, runMinBalanceCU float64) float64 {
	floor := runMinBalanceCU
	if prof != nil && prof.MinBalanceCU > floor {
		floor = prof.MinBalanceCU
	}
	return floor
}

// InspectAccount queries live `colab sessions` and `colab usage` for a single account profile.
func InspectAccount(ctx context.Context, baseClient colab.Client, prof *config.AccountProfile, runMinBalanceCU float64) *AccountSnapshot {
	if prof == nil {
		prof = &config.AccountProfile{Name: config.DefaultAccountName, AuthProvider: config.AuthProviderOAuth2}
	}
	snap := &AccountSnapshot{
		Account:       prof.Name,
		Email:         prof.Email,
		AuthProvider:  prof.EffectiveAuthProvider(),
		Profile:       prof,
		ActiveByGPU:   make(map[string]int),
		BudgetFloorCU: effectiveBudgetFloor(prof, runMinBalanceCU),
	}

	c := clientForProfile(baseClient, prof)
	if c == nil {
		snap.Err = "no colab client configured"
		return snap
	}

	var sRes, uRes colab.CmdResult
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		sRes = c.SessionsRaw(ctx)
	}()
	go func() {
		defer wg.Done()
		uRes = c.UsageRaw(ctx)
	}()
	wg.Wait()

	if colab.IsLocalNetworkError(sRes, nil) || colab.IsLocalNetworkError(uRes, nil) {
		snap.Offline = true
		snap.Err = "local network/DNS unreachable"
	} else {
		if !sRes.OK() && strings.TrimSpace(sRes.Stdout) == "" {
			snap.Err = summarizeCmdError(sRes, nil, 240)
		}
		if !uRes.OK() && strings.TrimSpace(uRes.Stdout) == "" && snap.Err == "" {
			snap.Err = summarizeCmdError(uRes, nil, 240)
		}
	}

	snap.Assignments = colab.ParseSessionsOutput(sRes.Stdout)
	snap.ActiveByGPU = colab.CountAssignmentsByAccelerator(snap.Assignments)
	snap.Usage = colab.ParseUsageInfo(uRes.Stdout)
	if !snap.Usage.HasActiveCount && len(snap.Assignments) > 0 {
		snap.Usage.ActiveAssignments = len(snap.Assignments)
		snap.Usage.HasActiveCount = true
	}

	if snap.Usage.HasBalance {
		snap.HeadroomCU = snap.Usage.Balance - snap.BudgetFloorCU
		if snap.BudgetFloorCU > 0 && snap.Usage.Balance <= snap.BudgetFloorCU {
			snap.BelowBudget = true
		}
	}

	for _, gpu := range config.CostAwareGPUOrder {
		active := snap.ActiveByGPU[gpu]
		capVal, capSrc := prof.EffectiveCap(gpu)
		st := GPUQuotaStatus{
			GPU:       gpu,
			Active:    active,
			Cap:       capVal,
			CapSource: capSrc,
			RateCUHr:  config.DefaultGPURate(gpu),
			Available: true,
		}
		switch {
		case snap.Offline:
			st.Available = false
			st.Reason = "network offline"
		case snap.Err != "" && !snap.Usage.HasBalance && len(snap.Assignments) == 0:
			st.Available = false
			st.Reason = snap.Err
		case snap.BelowBudget:
			st.Available = false
			st.Reason = fmt.Sprintf("account %q at/below CU budget floor (balance=%.2f <= floor=%.2f)", prof.Name, snap.Usage.Balance, snap.BudgetFloorCU)
		case capVal > 0 && active >= capVal:
			st.Available = false
			st.Reason = formatQuotaReachedReason(prof.Name, gpu, active, capVal, capSrc)
		}
		snap.GPUs = append(snap.GPUs, st)
		if st.Available {
			snap.Acquirable = append(snap.Acquirable, gpu)
		}
	}
	return snap
}

// InspectAccounts inspects multiple accounts concurrently and returns a combined FleetLimitsReport.
func InspectAccounts(ctx context.Context, baseClient colab.Client, profiles []*config.AccountProfile, runMinBalanceCU float64) *FleetLimitsReport {
	if len(profiles) == 0 {
		profiles = []*config.AccountProfile{{Name: config.DefaultAccountName, AuthProvider: config.AuthProviderOAuth2}}
	}
	snaps := make([]*AccountSnapshot, len(profiles))
	var wg sync.WaitGroup
	for i, p := range profiles {
		wg.Add(1)
		go func(idx int, prof *config.AccountProfile) {
			defer wg.Done()
			snaps[idx] = InspectAccount(ctx, baseClient, prof, runMinBalanceCU)
		}(i, p)
	}
	wg.Wait()

	rep := &FleetLimitsReport{Accounts: snaps}
	for _, s := range snaps {
		if s == nil {
			continue
		}
		if s.Usage.HasBalance {
			rep.TotalBalanceCU += s.Usage.Balance
		}
		if s.Usage.HasUsageRate {
			rep.TotalUsageRateHr += s.Usage.UsageRateHourly
		}
		if len(s.Assignments) > 0 {
			rep.TotalActiveVMs += len(s.Assignments)
		} else if s.Usage.HasActiveCount {
			rep.TotalActiveVMs += s.Usage.ActiveAssignments
		}
	}

	// Pick best cost-efficient acquirable GPU across the fleet (G4 -> A100 -> H100 -> L4 -> T4, preferring highest headroom account).
	for _, gpu := range config.CostAwareGPUOrder {
		var bestSnap *AccountSnapshot
		for _, s := range snaps {
			if s == nil || s.Offline || s.BelowBudget {
				continue
			}
			avail := false
			for _, gs := range s.GPUs {
				if gs.GPU == gpu && gs.Available {
					avail = true
					break
				}
			}
			if !avail {
				continue
			}
			if bestSnap == nil || preferAccountSnapshot(s, bestSnap) {
				bestSnap = s
			}
		}
		if bestSnap != nil {
			rep.BestNextGPU = gpu
			rep.BestNextAccount = bestSnap.Account
			rep.BestNextRateCUHr = config.DefaultGPURate(gpu)
			break
		}
	}
	return rep
}

func preferAccountSnapshot(a, b *AccountSnapshot) bool {
	if a == nil {
		return false
	}
	if b == nil {
		return true
	}
	if a.Profile != nil && b.Profile != nil && a.Profile.Priority != b.Profile.Priority {
		return a.Profile.Priority < b.Profile.Priority
	}
	if a.Usage.HasBalance && b.Usage.HasBalance && a.HeadroomCU != b.HeadroomCU {
		return a.HeadroomCU > b.HeadroomCU
	}
	return false
}

func formatQuotaReachedReason(accountName, gpu string, active, capVal int, capSource string) string {
	key := config.NormalizeGPUKey(gpu)
	if capSource != "" {
		return fmt.Sprintf("%s quota reached on account %q (%d/%d active, %s cap)", key, accountName, active, capVal, capSource)
	}
	return fmt.Sprintf("%s quota reached on account %q (%d/%d active)", key, accountName, active, capVal)
}

type acquirePair struct {
	Account  *config.AccountProfile
	GPU      gpuCandidate
	PairKey  string // "<account>|<GPU_KEY>"
	ShapeKey string // "<account>|<GPU_KEY>|hm" or "<account>|<GPU_KEY>|std"
	Rank     int    // 0 = highest priority across all (account, GPU) pairs
}

func makeShapeKey(accountName, gpuKey string, highMem bool) string {
	shape := "std"
	if highMem {
		shape = "hm"
	}
	return accountName + "|" + gpuKey + "|" + shape
}

// buildAcquirePairs constructs the priority-ordered list of (account, GPU) pairs.
// Ordering is GPU-tier-first (respecting explicit --gpu order unless --gpu auto / --gpu-order cost),
// and within each GPU tier prefers lower Priority, then higher CU headroom above floor.
// If standardFallbacks marks an "<account>|<GPU_KEY>" whose High-RAM request hit HTTP 412 at 0 active,
// a standard-shape fallback candidate for that (account, GPU) is automatically appended if not already present.
func buildAcquirePairs(
	gpuCandidates []gpuCandidate,
	accounts []*config.AccountProfile,
	snapshots map[string]*AccountSnapshot,
	standardFallbacks map[string]bool,
) []acquirePair {
	if len(accounts) == 0 {
		accounts = []*config.AccountProfile{{Name: config.DefaultAccountName, AuthProvider: config.AuthProviderOAuth2}}
	}
	orderedAccts := make([]*config.AccountProfile, len(accounts))
	copy(orderedAccts, accounts)
	acctOrigIdx := make(map[string]int, len(accounts))
	for i, a := range accounts {
		acctOrigIdx[a.Name] = i
	}
	sort.SliceStable(orderedAccts, func(i, j int) bool {
		ai, aj := orderedAccts[i], orderedAccts[j]
		if ai.Priority != aj.Priority {
			return ai.Priority < aj.Priority
		}
		si, sj := snapshots[ai.Name], snapshots[aj.Name]
		if si != nil && sj != nil && si.Usage.HasBalance && sj.Usage.HasBalance && si.HeadroomCU != sj.HeadroomCU {
			return si.HeadroomCU > sj.HeadroomCU
		}
		return acctOrigIdx[ai.Name] < acctOrigIdx[aj.Name]
	})

	pairs := make([]acquirePair, 0, len(gpuCandidates)*len(orderedAccts))
	seenShape := make(map[string]bool)
	rank := 0
	for _, g := range gpuCandidates {
		gKey := config.NormalizeGPUKey(g.Name)
		for _, a := range orderedAccts {
			pk := a.Name + "|" + gKey
			sk := makeShapeKey(a.Name, gKey, g.HighMem)
			if seenShape[sk] {
				continue
			}
			seenShape[sk] = true
			pairs = append(pairs, acquirePair{
				Account:  a,
				GPU:      g,
				PairKey:  pk,
				ShapeKey: sk,
				Rank:     rank,
			})
			rank++
			// If High-RAM was refused (412 at 0 active) on this (account, GPU), also offer standard shape fallback.
			if g.HighMem && standardFallbacks != nil && standardFallbacks[pk] {
				stdKey := makeShapeKey(a.Name, gKey, false)
				if !seenShape[stdKey] {
					seenShape[stdKey] = true
					stdGPU := g
					stdGPU.HighMem = false
					stdGPU.Raw = g.Name + ":standard-fallback"
					pairs = append(pairs, acquirePair{
						Account:  a,
						GPU:      stdGPU,
						PairKey:  pk,
						ShapeKey: stdKey,
						Rank:     rank,
					})
					rank++
				}
			}
		}
	}
	return pairs
}

// resolveGPUCandidates expands `--gpu auto` (or empty `--gpu` with `--min-vram-gb >= 70`) into
// cost-aware order (`G4,A100:high-mem,H100`), and optionally applies `--gpu-order cost`.
func resolveGPUCandidates(gpuFlag string, gpuOrder string, minVRAMGB float64, globalHighMem bool) []gpuCandidate {
	trimmed := strings.TrimSpace(gpuFlag)
	effectiveFlag := trimmed
	applyCostSort := strings.EqualFold(strings.TrimSpace(gpuOrder), "cost")
	if strings.EqualFold(trimmed, "auto") || (trimmed == "" && minVRAMGB >= 70) {
		effectiveFlag = "G4,A100:high-mem,H100"
		applyCostSort = true
	}
	specs := parseGPUCandidateSpecs(effectiveFlag, globalHighMem)
	if applyCostSort && len(specs) > 1 {
		sort.SliceStable(specs, func(i, j int) bool {
			return config.CostRankGPU(specs[i].Name) < config.CostRankGPU(specs[j].Name)
		})
		for i := range specs {
			specs[i].OrigIdx = i
		}
	}
	return specs
}

func raceSessionNameForPair(baseSession string, pair acquirePair, usedByAccount map[string]map[string]bool) string {
	acct := config.DefaultAccountName
	if pair.Account != nil && pair.Account.Name != "" {
		acct = pair.Account.Name
	}
	used := usedByAccount[acct]
	if used == nil {
		used = make(map[string]bool)
		usedByAccount[acct] = used
	}
	// First racer on each account gets the exact baseSession name cleanly (isolated per account sessions.json!).
	if !used[baseSession] {
		used[baseSession] = true
		return baseSession
	}
	return raceSessionName(baseSession, pair.GPU, used)
}

var knownRaceAccelSlugs = map[string]bool{
	"g4":   true,
	"a100": true,
	"h100": true,
	"l4":   true,
	"t4":   true,
	"v5e1": true,
	"v6e1": true,
	"cpu":  true,
}

// MatchesRaceSessionName reports whether candidate is either exact baseSession or a
// colab-runner parallel-race variant of baseSession such as "<baseSession>-a100",
// "<baseSession>-g4", "<baseSession>-h100", or "<baseSession>-a100-2".
// Unrelated sibling sessions (e.g. "proj-v5-t1" vs "proj-v5") return false.
func MatchesRaceSessionName(candidate, baseSession string) bool {
	cand := strings.TrimSpace(candidate)
	base := strings.TrimSpace(baseSession)
	if cand == "" || base == "" {
		return false
	}
	if cand == base {
		return true
	}
	prefix := base + "-"
	if !strings.HasPrefix(cand, prefix) {
		return false
	}
	rest := strings.ToLower(strings.TrimPrefix(cand, prefix))
	if knownRaceAccelSlugs[rest] {
		return true
	}
	// Handle numeric collision suffix like "<base>-a100-2".
	if idx := strings.LastIndex(rest, "-"); idx > 0 {
		slug := rest[:idx]
		numPart := rest[idx+1:]
		if knownRaceAccelSlugs[slug] && len(numPart) > 0 {
			allDigits := true
			for _, r := range numPart {
				if r < '0' || r > '9' {
					allDigits = false
					break
				}
			}
			return allDigits
		}
	}
	return false
}

// DiscoverExistingColabSession scans the given accounts (in order) for a live Colab
// assignment matching configuredColabSession, baseSession, or a race-suffixed variant
// like "<baseSession>-a100". Returns the matched account & session name if found.
func DiscoverExistingColabSession(
	ctx context.Context,
	baseClient colab.Client,
	accounts []*config.AccountProfile,
	baseSession string,
	configuredColabSession string,
) (foundAccount *config.AccountProfile, foundSession string, uncertain bool) {
	if baseClient == nil || strings.TrimSpace(baseSession) == "" {
		return nil, "", false
	}
	if len(accounts) == 0 {
		accounts = []*config.AccountProfile{{Name: config.DefaultAccountName, AuthProvider: config.AuthProviderOAuth2}}
	}

	type acctScan struct {
		acct      *config.AccountProfile
		assigns   []colab.ActiveAssignment
		uncertain bool
	}
	scans := make([]acctScan, len(accounts))
	var wg sync.WaitGroup
	for i, a := range accounts {
		wg.Add(1)
		go func(idx int, prof *config.AccountProfile) {
			defer wg.Done()
			c := clientForProfile(baseClient, prof)
			res := c.SessionsRaw(ctx)
			if colab.IsLocalNetworkError(res, nil) {
				scans[idx] = acctScan{acct: prof, uncertain: true}
				return
			}
			if !res.OK() && strings.TrimSpace(res.Stdout) == "" {
				scans[idx] = acctScan{acct: prof, uncertain: true}
				return
			}
			scans[idx] = acctScan{
				acct:    prof,
				assigns: colab.ParseSessionsOutput(res.Stdout),
			}
		}(i, a)
	}
	wg.Wait()

	// Pass 1: exact match for configuredColabSession (if distinct from baseSession).
	cfgSess := strings.TrimSpace(configuredColabSession)
	if cfgSess != "" && cfgSess != baseSession {
		for _, sc := range scans {
			for _, asg := range sc.assigns {
				if asg.Name == cfgSess {
					return sc.acct, asg.Name, false
				}
			}
		}
	}
	// Pass 2: exact match for baseSession.
	for _, sc := range scans {
		for _, asg := range sc.assigns {
			if asg.Name == baseSession {
				return sc.acct, asg.Name, false
			}
		}
	}
	// Pass 3: race-suffixed variant (e.g. "<baseSession>-a100", "<baseSession>-g4").
	for _, sc := range scans {
		for _, asg := range sc.assigns {
			if MatchesRaceSessionName(asg.Name, baseSession) {
				return sc.acct, asg.Name, false
			}
		}
	}

	allUncertain := len(scans) > 0
	for _, sc := range scans {
		if !sc.uncertain {
			allUncertain = false
			break
		}
	}
	return nil, "", allUncertain
}

// matchExistingColabSessionInSnapshots matches configuredColabSession, baseSession, or any
// race-suffixed variant (e.g. "<baseSession>-a100") using already-fetched AccountSnapshots
// without issuing extra `colab sessions` subprocess calls.
func matchExistingColabSessionInSnapshots(
	snaps []*AccountSnapshot,
	baseSession string,
	configuredColabSession string,
) (*config.AccountProfile, string) {
	if strings.TrimSpace(baseSession) == "" {
		return nil, ""
	}
	cfgSess := strings.TrimSpace(configuredColabSession)
	if cfgSess != "" && cfgSess != baseSession {
		for _, s := range snaps {
			if s == nil {
				continue
			}
			for _, asg := range s.Assignments {
				if asg.Name == cfgSess {
					return s.Profile, asg.Name
				}
			}
		}
	}
	for _, s := range snaps {
		if s == nil {
			continue
		}
		for _, asg := range s.Assignments {
			if asg.Name == baseSession {
				return s.Profile, asg.Name
			}
		}
	}
	for _, s := range snaps {
		if s == nil {
			continue
		}
		for _, asg := range s.Assignments {
			if MatchesRaceSessionName(asg.Name, baseSession) {
				return s.Profile, asg.Name
			}
		}
	}
	return nil, ""
}
