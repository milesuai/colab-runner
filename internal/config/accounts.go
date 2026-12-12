package config

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

const (
	DefaultAccountName = "default"
	AuthProviderOAuth2 = "oauth2"
	AuthProviderADC    = "adc"
)

// DefaultGPUCaps encodes observed per-account concurrent GPU quotas on Colab.
// Users can override any entry per-account in accounts.json (`colab-runner account set`).
var DefaultGPUCaps = map[string]int{
	"G4":   2,
	"H100": 1,
}

// DefaultGPURates maps Colab GPU tiers to observed CU/hr burn rates (used for cost-aware ordering & limits display).
var DefaultGPURates = map[string]float64{
	"G4":   12.35,
	"A100": 13.10, // A100-80GB High-RAM
	"H100": 29.40,
	"L4":   2.70,
	"T4":   1.30,
}

// CostAwareGPUOrder orders GPUs by best work-per-CU value (G4 -> A100 -> H100 -> L4 -> T4).
var CostAwareGPUOrder = []string{"G4", "A100", "H100", "L4", "T4"}

// AccountProfile defines a Colab account / credential profile and its quota & budget settings.
// Credentials are NEVER embedded in this file — only the path to a 0600 credentials.json file
// (for auth_provider="adc") or empty for the default OS-keyring OAuth2 account.
type AccountProfile struct {
	Name            string            `json:"name"`
	Email           string            `json:"email,omitempty"`
	AuthProvider    string            `json:"auth_provider,omitempty"`    // "oauth2" (default keyring) or "adc" (isolated credentials_file)
	CredentialsFile string            `json:"credentials_file,omitempty"` // path to authorized_user JSON (for auth_provider="adc")
	SessionsFile    string            `json:"sessions_file,omitempty"`    // path to isolated colab sessions.json
	RemotePrefix    string            `json:"remote_prefix,omitempty"`    // optional rclone remote prefix override (e.g. "gdrive2:colab-work")
	RcloneConfig    string            `json:"rclone_config,omitempty"`    // optional per-account rclone.conf path
	MinBalanceCU    float64           `json:"min_balance_cu,omitempty"`   // per-account CU budget floor (skip acquiring if balance <= floor)
	Priority        int               `json:"priority,omitempty"`         // tie-break priority when selecting accounts (lower = preferred)
	GPUCaps         map[string]int    `json:"gpu_caps,omitempty"`         // explicit per-GPU concurrent cap overrides (0 = uncapped/ignored)
	LearnedCaps     map[string]int    `json:"learned_caps,omitempty"`     // caps dynamically learned from HTTP 412 responses
	LearnedAt       map[string]string `json:"learned_at,omitempty"`       // RFC3339 timestamps per GPU when learned
	Disabled        bool              `json:"disabled,omitempty"`
}

// AccountRegistry is persisted at ~/.config/colab-runner/accounts.json.
type AccountRegistry struct {
	Version  int                       `json:"version"`
	Accounts map[string]AccountProfile `json:"accounts"`
	Order    []string                  `json:"order,omitempty"`
}

// AccountStore manages ~/.config/colab-runner/accounts.json and per-account credential dirs.
type AccountStore struct {
	Root         string
	RegistryPath string
	LockPath     string
	AccountsDir  string
}

// DefaultConfigRoot returns ~/.config/colab-runner (or $COLAB_RUNNER_CONFIG_DIR if set).
func DefaultConfigRoot() string {
	if env := strings.TrimSpace(os.Getenv("COLAB_RUNNER_CONFIG_DIR")); env != "" {
		return ExpandPath(env)
	}
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".config", "colab-runner")
}

// NewAccountStore opens (without mutating) the account registry under root.
func NewAccountStore(root string) (*AccountStore, error) {
	if strings.TrimSpace(root) == "" {
		root = DefaultConfigRoot()
	}
	root = ExpandPath(root)
	return &AccountStore{
		Root:         root,
		RegistryPath: filepath.Join(root, "accounts.json"),
		LockPath:     filepath.Join(root, "accounts.json.lock"),
		AccountsDir:  filepath.Join(root, "accounts"),
	}, nil
}

// ValidateAccountName ensures profile names are safe path components.
func ValidateAccountName(name string) error {
	name = strings.TrimSpace(name)
	if name == "" {
		return fmt.Errorf("account name is required")
	}
	if len(name) > 48 {
		return fmt.Errorf("account name %q too long (max 48 chars)", name)
	}
	if name == "auto" || name == "all" {
		return fmt.Errorf("account name %q is reserved", name)
	}
	for i, r := range name {
		ok := (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') ||
			(i > 0 && (r == '-' || r == '_' || r == '.'))
		if !ok {
			return fmt.Errorf("invalid account name %q (use letters, digits, '-', '_', '.')", name)
		}
	}
	if strings.Contains(name, "..") {
		return fmt.Errorf("invalid account name %q", name)
	}
	return nil
}

// NormalizeGPUKey uppercases and strips any :high-mem modifier from a GPU label.
func NormalizeGPUKey(gpu string) string {
	s := strings.TrimSpace(gpu)
	if idx := strings.IndexByte(s, ':'); idx >= 0 {
		s = strings.TrimSpace(s[:idx])
	}
	return strings.ToUpper(s)
}

// CostRankGPU returns the cost-efficiency rank of a GPU (lower = preferred: G4 < A100 < H100 < L4 < T4).
func CostRankGPU(gpu string) int {
	key := NormalizeGPUKey(gpu)
	for i, g := range CostAwareGPUOrder {
		if g == key {
			return i
		}
	}
	return len(CostAwareGPUOrder) + 1
}

// DefaultGPURate returns the estimated CU/hr burn rate for a GPU tier (0 if unknown).
func DefaultGPURate(gpu string) float64 {
	return DefaultGPURates[NormalizeGPUKey(gpu)]
}

func (p *AccountProfile) IsDefault() bool {
	return p == nil || p.Name == "" || p.Name == DefaultAccountName
}

func (p *AccountProfile) EffectiveAuthProvider() string {
	if p == nil {
		return AuthProviderOAuth2
	}
	if strings.EqualFold(p.AuthProvider, AuthProviderADC) {
		return AuthProviderADC
	}
	if !p.IsDefault() && strings.TrimSpace(p.CredentialsFile) != "" {
		return AuthProviderADC
	}
	return AuthProviderOAuth2
}

// DefaultLearnedCapTTL controls how long a dynamically learned HTTP 412 cap stays active
// before expiring back to the built-in default cap (so transient capacity-crunch 412s
// that temporarily throttle G4 to 1 never permanently downgrade an account from G4=2).
var DefaultLearnedCapTTL = 2 * time.Hour

// EffectiveCap returns the concurrent VM cap for gpu and its source ("override", "learned", "default", or "").
// Learned HTTP 412 caps expire automatically after DefaultLearnedCapTTL; explicit overrides never expire.
// A cap <= 0 means no known cap.
func (p *AccountProfile) EffectiveCap(gpu string) (int, string) {
	return p.EffectiveCapAt(gpu, time.Now().UTC())
}

// EffectiveCapAt evaluates EffectiveCap at an explicit timestamp (used by unit tests).
func (p *AccountProfile) EffectiveCapAt(gpu string, now time.Time) (int, string) {
	key := NormalizeGPUKey(gpu)
	if key == "" {
		return 0, ""
	}
	if p != nil && p.GPUCaps != nil {
		if v, ok := p.GPUCaps[key]; ok {
			if v > 0 {
				return v, "override"
			}
			// Explicit 0 in GPUCaps disables default/learned cap for this GPU.
			return 0, "override"
		}
	}
	if p != nil && p.LearnedCaps != nil {
		if v, ok := p.LearnedCaps[key]; ok && v > 0 {
			expired := false
			if DefaultLearnedCapTTL > 0 && p.LearnedAt != nil {
				if tsStr := strings.TrimSpace(p.LearnedAt[key]); tsStr != "" {
					if ts, err := time.Parse(time.RFC3339, tsStr); err == nil && now.Sub(ts) > DefaultLearnedCapTTL {
						expired = true
					}
				}
			}
			if !expired {
				return v, "learned"
			}
		}
	}
	if v, ok := DefaultGPUCaps[key]; ok && v > 0 {
		return v, "default"
	}
	return 0, ""
}

// HasCredentials reports whether the account appears ready to authenticate.
func (p *AccountProfile) HasCredentials() bool {
	if p == nil {
		return false
	}
	if p.EffectiveAuthProvider() == AuthProviderOAuth2 {
		return true // managed via colab OS keyring
	}
	if strings.TrimSpace(p.CredentialsFile) == "" {
		return false
	}
	fi, err := os.Stat(ExpandPath(p.CredentialsFile))
	return err == nil && !fi.IsDir() && fi.Size() > 0
}

func defaultAccountProfile() AccountProfile {
	return AccountProfile{
		Name:         DefaultAccountName,
		AuthProvider: AuthProviderOAuth2,
	}
}

func (s *AccountStore) AccountDir(name string) string {
	return filepath.Join(s.AccountsDir, name)
}

func (s *AccountStore) DefaultCredentialsPath(name string) string {
	return filepath.Join(s.AccountDir(name), "credentials.json")
}

func (s *AccountStore) DefaultSessionsPath(name string) string {
	return filepath.Join(s.AccountDir(name), "sessions.json")
}

func (s *AccountStore) withLock(fn func() error) error {
	if err := os.MkdirAll(s.Root, 0o700); err != nil {
		return fmt.Errorf("create config dir: %w", err)
	}
	deadline := time.Now().Add(10 * time.Second)
	for {
		f, err := os.OpenFile(s.LockPath, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
		if err == nil {
			_, _ = fmt.Fprintf(f, "%d\n%s\n", os.Getpid(), time.Now().UTC().Format(time.RFC3339))
			_ = f.Close()
			defer func() { _ = os.Remove(s.LockPath) }()
			return fn()
		}
		if !os.IsExist(err) {
			return fmt.Errorf("acquire account registry lock: %w", err)
		}
		if isStaleLock(s.LockPath) {
			_ = os.Remove(s.LockPath)
			continue
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("timed out waiting for account registry lock %s", s.LockPath)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func (s *AccountStore) loadUnlocked() (*AccountRegistry, error) {
	reg := &AccountRegistry{
		Version:  1,
		Accounts: map[string]AccountProfile{DefaultAccountName: defaultAccountProfile()},
		Order:    []string{DefaultAccountName},
	}
	data, err := os.ReadFile(s.RegistryPath)
	if err != nil {
		if os.IsNotExist(err) {
			return reg, nil
		}
		return nil, err
	}
	var loaded AccountRegistry
	if err := json.Unmarshal(data, &loaded); err != nil {
		return nil, fmt.Errorf("parse %s: %w", s.RegistryPath, err)
	}
	if loaded.Accounts == nil {
		loaded.Accounts = map[string]AccountProfile{}
	}
	if _, ok := loaded.Accounts[DefaultAccountName]; !ok {
		loaded.Accounts[DefaultAccountName] = defaultAccountProfile()
	}
	// Normalize each profile.
	for k, p := range loaded.Accounts {
		if p.Name == "" {
			p.Name = k
		}
		p.CredentialsFile = ExpandPath(p.CredentialsFile)
		p.SessionsFile = ExpandPath(p.SessionsFile)
		p.RcloneConfig = ExpandPath(p.RcloneConfig)
		if p.AuthProvider == "" {
			p.AuthProvider = p.EffectiveAuthProvider()
		}
		loaded.Accounts[k] = p
	}
	loaded.Order = normalizeAccountOrder(loaded.Order, loaded.Accounts)
	if loaded.Version == 0 {
		loaded.Version = 1
	}
	return &loaded, nil
}

func normalizeAccountOrder(order []string, accounts map[string]AccountProfile) []string {
	seen := make(map[string]bool, len(accounts))
	var out []string
	for _, name := range order {
		if _, ok := accounts[name]; ok && !seen[name] {
			seen[name] = true
			out = append(out, name)
		}
	}
	// Guarantee default is first if not already placed.
	if !seen[DefaultAccountName] {
		if _, ok := accounts[DefaultAccountName]; ok {
			seen[DefaultAccountName] = true
			out = append([]string{DefaultAccountName}, out...)
		}
	}
	var rest []string
	for name := range accounts {
		if !seen[name] {
			rest = append(rest, name)
		}
	}
	sort.Strings(rest)
	return append(out, rest...)
}

func (s *AccountStore) saveUnlocked(reg *AccountRegistry) error {
	if err := os.MkdirAll(s.Root, 0o700); err != nil {
		return err
	}
	reg.Version = 1
	reg.Order = normalizeAccountOrder(reg.Order, reg.Accounts)
	b, err := json.MarshalIndent(reg, "", "  ")
	if err != nil {
		return err
	}
	tmp := s.RegistryPath + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, s.RegistryPath)
}

// Load returns the current AccountRegistry (non-mutating; always includes "default").
func (s *AccountStore) Load() (*AccountRegistry, error) {
	return s.loadUnlocked()
}

// List returns all accounts in deterministic order (starting with "default").
func (s *AccountStore) List() ([]*AccountProfile, error) {
	reg, err := s.loadUnlocked()
	if err != nil {
		return nil, err
	}
	out := make([]*AccountProfile, 0, len(reg.Order))
	for _, name := range reg.Order {
		p := reg.Accounts[name]
		cp := cloneAccountProfile(p)
		out = append(out, &cp)
	}
	return out, nil
}

// Get returns the named account profile (empty string resolves to "default").
func (s *AccountStore) Get(name string) (*AccountProfile, error) {
	if strings.TrimSpace(name) == "" {
		name = DefaultAccountName
	}
	reg, err := s.loadUnlocked()
	if err != nil {
		return nil, err
	}
	p, ok := reg.Accounts[name]
	if !ok {
		return nil, fmt.Errorf("account %q not found (run 'colab-runner account ls' or 'colab-runner account login %s')", name, name)
	}
	cp := cloneAccountProfile(p)
	return &cp, nil
}

// Upsert inserts or updates an account profile atomically.
func (s *AccountStore) Upsert(profile AccountProfile) error {
	if err := ValidateAccountName(profile.Name); err != nil {
		return err
	}
	return s.withLock(func() error {
		reg, err := s.loadUnlocked()
		if err != nil {
			return err
		}
		if profile.Name != DefaultAccountName {
			if profile.AuthProvider == "" {
				profile.AuthProvider = AuthProviderADC
			}
			if profile.AuthProvider == AuthProviderADC && profile.CredentialsFile == "" {
				profile.CredentialsFile = s.DefaultCredentialsPath(profile.Name)
			}
			if profile.SessionsFile == "" {
				profile.SessionsFile = s.DefaultSessionsPath(profile.Name)
			}
		} else {
			if profile.AuthProvider == "" {
				profile.AuthProvider = AuthProviderOAuth2
			}
		}
		if profile.GPUCaps != nil {
			norm := make(map[string]int, len(profile.GPUCaps))
			for k, v := range profile.GPUCaps {
				nk := NormalizeGPUKey(k)
				if nk != "" {
					norm[nk] = v
				}
			}
			profile.GPUCaps = norm
		}
		reg.Accounts[profile.Name] = cloneAccountProfile(profile)
		return s.saveUnlocked(reg)
	})
}

// Remove deletes a non-default account from accounts.json (does not delete credentials/sessions files on disk unless user removes them).
func (s *AccountStore) Remove(name string) error {
	name = strings.TrimSpace(name)
	if name == "" || name == DefaultAccountName {
		return fmt.Errorf("cannot remove the built-in %q account", DefaultAccountName)
	}
	return s.withLock(func() error {
		reg, err := s.loadUnlocked()
		if err != nil {
			return err
		}
		if _, ok := reg.Accounts[name]; !ok {
			return fmt.Errorf("account %q not found", name)
		}
		delete(reg.Accounts, name)
		var newOrder []string
		for _, n := range reg.Order {
			if n != name {
				newOrder = append(newOrder, n)
			}
		}
		reg.Order = newOrder
		return s.saveUnlocked(reg)
	})
}

// RecordLearnedCap persists a dynamically discovered per-GPU cap (from HTTP 412) into accounts.json.
// Only records positive caps (liveCount > 0) so transient account-wide 412s at 0 active don't brick a GPU permanently.
func (s *AccountStore) RecordLearnedCap(accountName, gpu string, cap int) (bool, error) {
	if cap <= 0 {
		return false, nil
	}
	if strings.TrimSpace(accountName) == "" {
		accountName = DefaultAccountName
	}
	key := NormalizeGPUKey(gpu)
	if key == "" {
		return false, nil
	}
	changed := false
	err := s.withLock(func() error {
		reg, err := s.loadUnlocked()
		if err != nil {
			return err
		}
		p, ok := reg.Accounts[accountName]
		if !ok {
			if accountName != DefaultAccountName {
				return nil
			}
			p = defaultAccountProfile()
		}
		// Never overwrite an explicit user override in GPUCaps.
		if p.GPUCaps != nil {
			if _, hasOverride := p.GPUCaps[key]; hasOverride {
				return nil
			}
		}
		if p.LearnedCaps == nil {
			p.LearnedCaps = map[string]int{}
		}
		if p.LearnedAt == nil {
			p.LearnedAt = map[string]string{}
		}
		prev, existed := p.LearnedCaps[key]
		if existed && prev == cap {
			return nil
		}
		p.LearnedCaps[key] = cap
		p.LearnedAt[key] = time.Now().UTC().Format(time.RFC3339)
		reg.Accounts[accountName] = p
		changed = true
		return s.saveUnlocked(reg)
	})
	return changed, err
}

// ClearLearnedCaps wipes all dynamically learned caps for an account.
func (s *AccountStore) ClearLearnedCaps(accountName string) error {
	if strings.TrimSpace(accountName) == "" {
		accountName = DefaultAccountName
	}
	return s.withLock(func() error {
		reg, err := s.loadUnlocked()
		if err != nil {
			return err
		}
		p, ok := reg.Accounts[accountName]
		if !ok {
			return fmt.Errorf("account %q not found", accountName)
		}
		p.LearnedCaps = nil
		p.LearnedAt = nil
		reg.Accounts[accountName] = p
		return s.saveUnlocked(reg)
	})
}

// ResolveCandidates resolves CLI --account / --accounts flags into an ordered list of enabled AccountProfiles.
//   - If accountFlag != "": returns only that specific account.
//   - If accountsFlag is "" / "auto" / "all": returns all enabled registered accounts with usable credentials
//     (always at least "default" when no extra accounts are registered).
//   - Otherwise parses comma-separated account names in order.
func (s *AccountStore) ResolveCandidates(accountFlag, accountsFlag string) ([]*AccountProfile, error) {
	accountFlag = strings.TrimSpace(accountFlag)
	accountsFlag = strings.TrimSpace(accountsFlag)
	if accountFlag != "" && accountsFlag != "" {
		return nil, fmt.Errorf("use either --account OR --accounts, not both")
	}
	reg, err := s.loadUnlocked()
	if err != nil {
		return nil, err
	}

	if accountFlag != "" {
		p, ok := reg.Accounts[accountFlag]
		if !ok {
			return nil, fmt.Errorf("account %q not found (run 'colab-runner account login %s' or 'colab-runner account ls')", accountFlag, accountFlag)
		}
		if p.Disabled {
			return nil, fmt.Errorf("account %q is disabled (re-enable with 'colab-runner account set %s --enable')", accountFlag, accountFlag)
		}
		if !p.HasCredentials() {
			return nil, fmt.Errorf("account %q has no credentials at %s (run 'colab-runner account login %s')", accountFlag, p.CredentialsFile, accountFlag)
		}
		cp := cloneAccountProfile(p)
		return []*AccountProfile{&cp}, nil
	}

	if accountsFlag == "" || strings.EqualFold(accountsFlag, "auto") || strings.EqualFold(accountsFlag, "all") {
		var out []*AccountProfile
		for _, name := range reg.Order {
			p := reg.Accounts[name]
			if p.Disabled || !p.HasCredentials() {
				continue
			}
			cp := cloneAccountProfile(p)
			out = append(out, &cp)
		}
		if len(out) == 0 {
			def := defaultAccountProfile()
			out = append(out, &def)
		}
		return out, nil
	}

	seen := map[string]bool{}
	var out []*AccountProfile
	for _, raw := range strings.Split(accountsFlag, ",") {
		name := strings.TrimSpace(raw)
		if name == "" || seen[name] {
			continue
		}
		seen[name] = true
		p, ok := reg.Accounts[name]
		if !ok {
			return nil, fmt.Errorf("account %q not found (run 'colab-runner account ls')", name)
		}
		if p.Disabled {
			return nil, fmt.Errorf("account %q is disabled", name)
		}
		if !p.HasCredentials() {
			return nil, fmt.Errorf("account %q has no credentials at %s (run 'colab-runner account login %s')", name, p.CredentialsFile, name)
		}
		cp := cloneAccountProfile(p)
		out = append(out, &cp)
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("no valid accounts specified in --accounts %q", accountsFlag)
	}
	return out, nil
}

func cloneAccountProfile(p AccountProfile) AccountProfile {
	cp := p
	if p.GPUCaps != nil {
		cp.GPUCaps = make(map[string]int, len(p.GPUCaps))
		for k, v := range p.GPUCaps {
			cp.GPUCaps[k] = v
		}
	}
	if p.LearnedCaps != nil {
		cp.LearnedCaps = make(map[string]int, len(p.LearnedCaps))
		for k, v := range p.LearnedCaps {
			cp.LearnedCaps[k] = v
		}
	}
	if p.LearnedAt != nil {
		cp.LearnedAt = make(map[string]string, len(p.LearnedAt))
		for k, v := range p.LearnedAt {
			cp.LearnedAt[k] = v
		}
	}
	return cp
}

// ParseCapSpec parses a CLI `--cap GPU=N` flag (e.g. "G4=2", "H100=1", "A100=0").
func ParseCapSpec(raw string) (string, int, error) {
	parts := strings.SplitN(strings.TrimSpace(raw), "=", 2)
	if len(parts) != 2 {
		return "", 0, fmt.Errorf("invalid --cap %q (expected GPU=N, e.g. G4=2 or H100=1)", raw)
	}
	gpu := NormalizeGPUKey(parts[0])
	if gpu == "" {
		return "", 0, fmt.Errorf("invalid --cap %q: missing GPU name", raw)
	}
	var n int
	if _, err := fmt.Sscanf(strings.TrimSpace(parts[1]), "%d", &n); err != nil || n < 0 {
		return "", 0, fmt.Errorf("invalid --cap %q: cap must be a non-negative integer", raw)
	}
	return gpu, n, nil
}
