package colab

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/milesuai/colab-runner/internal/config"
)

// AccountConfig binds an ExecClient to a specific Colab credential profile and sessions.json.
// When empty (or AuthProvider="oauth2" with empty SessionsFile), ExecClient runs bare `colab`
// using the default OS keyring and ~/.config/colab-cli/sessions.json (100% backward compatible).
type AccountConfig struct {
	Name            string
	AuthProvider    string // "" / "oauth2" or "adc"
	CredentialsFile string // GOOGLE_APPLICATION_CREDENTIALS path when AuthProvider == "adc"
	SessionsFile    string // colab --config <path> when non-empty
}

// AccountConfigFromProfile converts a config.AccountProfile into a colab.AccountConfig.
func AccountConfigFromProfile(p *config.AccountProfile) AccountConfig {
	if p == nil || p.IsDefault() && p.EffectiveAuthProvider() == config.AuthProviderOAuth2 && p.SessionsFile == "" {
		name := config.DefaultAccountName
		if p != nil && p.Name != "" {
			name = p.Name
		}
		return AccountConfig{
			Name:         name,
			AuthProvider: config.AuthProviderOAuth2,
		}
	}
	return AccountConfig{
		Name:            p.Name,
		AuthProvider:    p.EffectiveAuthProvider(),
		CredentialsFile: config.ExpandPath(p.CredentialsFile),
		SessionsFile:    config.ExpandPath(p.SessionsFile),
	}
}

// AccountClientFactory is an optional interface implemented by ExecClient (and multi-account test doubles)
// to derive an account-scoped Client without breaking single-account Client mocks.
type AccountClientFactory interface {
	ForAccount(acct AccountConfig) Client
}

// ActiveAssignment represents one live VM line from `colab sessions` (GET /tun/m/assignments).
type ActiveAssignment struct {
	Name        string `json:"name"`
	Endpoint    string `json:"endpoint"`
	Accelerator string `json:"accelerator"` // uppercase: G4, A100, H100, L4, T4, CPU, V5E1, V6E1
	Shape       string `json:"shape"`       // Standard or High-RAM
	Variant     string `json:"variant"`     // GPU, TPU, DEFAULT
}

// UsageInfo holds parsed fields from `colab usage` (GET /tun/m/ccu-info).
type UsageInfo struct {
	Balance           float64 `json:"balance"`
	HasBalance        bool    `json:"has_balance"`
	UsageRateHourly   float64 `json:"usage_rate_hourly"`
	HasUsageRate      bool    `json:"has_usage_rate"`
	ActiveAssignments int     `json:"active_assignments"`
	HasActiveCount    bool    `json:"has_active_count"`
}

var (
	sessionLineRe = regexp.MustCompile(`^\[([^\]]+)\]\s+(\S+)\s+\|\s+Hardware:\s*([^|]+)\|\s*Shape:\s*([^|]+)\|\s*Variant:\s*(\S+)`)
	balanceRe     = regexp.MustCompile(`(?i)Current balance:\s*([0-9]+(?:\.[0-9]+)?)`)
	usageRateRe   = regexp.MustCompile(`(?i)Usage rate:\s*([0-9]+(?:\.[0-9]+)?)/hr`)
	activeCountRe = regexp.MustCompile(`(?i)Active assignments:\s*([0-9]+)`)
	whoamiEmailRe = regexp.MustCompile(`(?i)^(?:Email|Logged in as):\s*(\S+)`)
	ansiStripRe   = regexp.MustCompile(`\x1b\[[0-9;]*[a-zA-Z]`)
)

// ParseSessionsOutput parses `colab sessions` stdout into structured ActiveAssignment records.
func ParseSessionsOutput(raw string) []ActiveAssignment {
	var out []ActiveAssignment
	for _, line := range strings.Split(raw, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || !strings.HasPrefix(line, "[") {
			continue
		}
		if strings.HasPrefix(line, "[colab]") {
			continue
		}
		m := sessionLineRe.FindStringSubmatch(line)
		if len(m) != 6 {
			continue
		}
		out = append(out, ActiveAssignment{
			Name:        strings.TrimSpace(m[1]),
			Endpoint:    strings.TrimSpace(m[2]),
			Accelerator: strings.ToUpper(strings.TrimSpace(m[3])),
			Shape:       strings.TrimSpace(m[4]),
			Variant:     strings.ToUpper(strings.TrimSpace(m[5])),
		})
	}
	return out
}

// CountAssignmentsByAccelerator aggregates live assignments by normalized uppercase accelerator name.
func CountAssignmentsByAccelerator(assignments []ActiveAssignment) map[string]int {
	counts := make(map[string]int)
	for _, a := range assignments {
		acc := config.NormalizeGPUKey(a.Accelerator)
		if acc != "" {
			counts[acc]++
		}
	}
	return counts
}

// ParseUsageInfo parses balance, hourly CU burn rate, and active assignments count from `colab usage`.
func ParseUsageInfo(raw string) UsageInfo {
	var u UsageInfo
	if m := balanceRe.FindStringSubmatch(raw); len(m) == 2 {
		if v, err := strconv.ParseFloat(m[1], 64); err == nil {
			u.Balance = v
			u.HasBalance = true
		}
	}
	if m := usageRateRe.FindStringSubmatch(raw); len(m) == 2 {
		if v, err := strconv.ParseFloat(m[1], 64); err == nil {
			u.UsageRateHourly = v
			u.HasUsageRate = true
		}
	}
	if m := activeCountRe.FindStringSubmatch(raw); len(m) == 2 {
		if v, err := strconv.Atoi(m[1]); err == nil {
			u.ActiveAssignments = v
			u.HasActiveCount = true
		}
	}
	return u
}

// ParseWhoamiEmail extracts the authenticated email address from `colab whoami` output.
func ParseWhoamiEmail(raw string) string {
	for _, line := range strings.Split(raw, "\n") {
		line = strings.TrimSpace(line)
		if m := whoamiEmailRe.FindStringSubmatch(line); len(m) == 2 {
			email := strings.TrimSpace(m[1])
			if strings.Contains(email, "@") {
				return email
			}
		}
	}
	return ""
}

// IsColabUpdateBannerLine reports whether a line is part of google-colab-cli's unsolicited
// upgrade banner (`[colab] A new version of Colab CLI is available: ...`).
func IsColabUpdateBannerLine(line string) bool {
	lower := strings.ToLower(strings.TrimSpace(ansiStripRe.ReplaceAllString(line, "")))
	return strings.HasPrefix(lower, "[colab] a new version of colab cli is available:") ||
		strings.HasPrefix(lower, "[colab] you can run 'colab update") ||
		strings.HasPrefix(lower, "[colab] run 'colab update'") ||
		strings.HasPrefix(lower, "[colab] run 'uv tool install") ||
		strings.HasPrefix(lower, "[colab] run 'pip install") ||
		strings.HasPrefix(lower, "[colab] to silence this check, set \"enable_update_check\": false")
}

// StripColabBanner removes google-colab-cli's unsolicited auto-update banner lines so they
// never pollute bootstrap logs or truncate real probe/assign errors.
func StripColabBanner(raw string) string {
	clean := strings.ReplaceAll(raw, "\r\n", "\n")
	lines := strings.Split(clean, "\n")
	out := make([]string, 0, len(lines))
	for _, line := range lines {
		if IsColabUpdateBannerLine(line) {
			continue
		}
		out = append(out, line)
	}
	return strings.Join(out, "\n")
}

// AcquireAccountAssignLock serializes in-flight `colab new` POST /tun/m/assign rounds per
// Colab account across all local colab-runner watchdogs using a kernel-backed flock file.
// Because the OS releases flocks immediately on process death/SIGKILL, dead watchdogs can
// never leave stale locks behind.
func AcquireAccountAssignLock(ctx context.Context, stateRoot, accountName string, wait time.Duration) (func(), error) {
	if strings.TrimSpace(stateRoot) == "" {
		return func() {}, nil
	}
	acct := strings.TrimSpace(accountName)
	if acct == "" {
		acct = config.DefaultAccountName
	}
	lockPath := filepath.Join(stateRoot, "_account_locks", acct+".assign.lock")
	return AcquireSessionExecLock(ctx, lockPath, wait)
}

const (
	DefaultPreemptStreakReset       = 30 * time.Minute
	DefaultPreemptBaseCooldown      = 2 * time.Minute
	DefaultPreemptMaxCooldown       = 6 * time.Minute
	DefaultPreemptSingleRacerWindow = 20 * time.Minute
)

// AccountPreemptState persists a cross-session per-account Colab capacity-crunch streak
// when newly assigned VMs vanish before job start or within <5m of assignment.
// While active, all local sessions on that account share the capacity cooldown and
// drop to single-racer sequential probing (never firing parallel GPU races onto an
// unstable pool).
type AccountPreemptState struct {
	Account           string `json:"account"`
	ConsecutiveLosses int    `json:"consecutive_losses"`
	LastLossAt        string `json:"last_loss_at,omitempty"`
	CooldownUntil     string `json:"cooldown_until,omitempty"`
	SingleRacerUntil  string `json:"single_racer_until,omitempty"`
	LastReason        string `json:"last_reason,omitempty"`
}

func accountPreemptPath(stateRoot, accountName string) string {
	acct := strings.TrimSpace(accountName)
	if acct == "" {
		acct = config.DefaultAccountName
	}
	return filepath.Join(stateRoot, "_account_locks", acct+".preempt.json")
}

// CooldownRemaining reports how long acquisition should wait before probing this account again.
func (s AccountPreemptState) CooldownRemaining(now time.Time) time.Duration {
	if strings.TrimSpace(s.CooldownUntil) == "" {
		return 0
	}
	until, err := time.Parse(time.RFC3339, s.CooldownUntil)
	if err != nil || !now.Before(until) {
		return 0
	}
	return until.Sub(now)
}

// InSingleRacerMode reports whether this account is currently restricted to 1 racer at a time
// due to recent early VM loss / preemption.
func (s AccountPreemptState) InSingleRacerMode(now time.Time) (bool, time.Time) {
	if strings.TrimSpace(s.SingleRacerUntil) == "" {
		return false, time.Time{}
	}
	until, err := time.Parse(time.RFC3339, s.SingleRacerUntil)
	if err != nil || !now.Before(until) {
		return false, time.Time{}
	}
	return true, until
}

// LoadAccountPreemptState reads the persisted cross-session preemption state for an account.
func LoadAccountPreemptState(stateRoot, accountName string) AccountPreemptState {
	if strings.TrimSpace(stateRoot) == "" {
		return AccountPreemptState{}
	}
	data, err := os.ReadFile(accountPreemptPath(stateRoot, accountName))
	if err != nil {
		return AccountPreemptState{}
	}
	var st AccountPreemptState
	if err := json.Unmarshal(data, &st); err != nil {
		return AccountPreemptState{}
	}
	return st
}

// RecordAccountEarlyLoss increments the cross-session per-account early-preemption streak,
// sets a graduated capacity-signal cooldown (2m -> 4m -> 6m), and enables single-racer mode
// for 20m across all local sessions targeting that account.
func RecordAccountEarlyLoss(stateRoot, accountName string, now time.Time, reason string) (AccountPreemptState, time.Duration) {
	acct := strings.TrimSpace(accountName)
	if acct == "" {
		acct = config.DefaultAccountName
	}
	if now.IsZero() {
		now = time.Now()
	}
	if strings.TrimSpace(stateRoot) == "" {
		cooldown := DefaultPreemptBaseCooldown
		return AccountPreemptState{
			Account:           acct,
			ConsecutiveLosses: 1,
			LastLossAt:        now.UTC().Format(time.RFC3339),
			CooldownUntil:     now.Add(cooldown).UTC().Format(time.RFC3339),
			SingleRacerUntil:  now.Add(DefaultPreemptSingleRacerWindow).UTC().Format(time.RFC3339),
			LastReason:        strings.TrimSpace(reason),
		}, cooldown
	}

	lockPath := filepath.Join(stateRoot, "_account_locks", acct+".preempt.lock")
	release, err := AcquireSessionExecLock(context.Background(), lockPath, 2*time.Second)
	if err == nil {
		defer release()
	}

	cur := LoadAccountPreemptState(stateRoot, acct)
	streak := 1
	if cur.ConsecutiveLosses > 0 && cur.LastLossAt != "" {
		if prev, pErr := time.Parse(time.RFC3339, cur.LastLossAt); pErr == nil && now.Sub(prev) <= DefaultPreemptStreakReset {
			streak = cur.ConsecutiveLosses + 1
		}
	}
	cooldown := time.Duration(streak) * DefaultPreemptBaseCooldown
	if cooldown > DefaultPreemptMaxCooldown {
		cooldown = DefaultPreemptMaxCooldown
	}

	next := AccountPreemptState{
		Account:           acct,
		ConsecutiveLosses: streak,
		LastLossAt:        now.UTC().Format(time.RFC3339),
		CooldownUntil:     now.Add(cooldown).UTC().Format(time.RFC3339),
		SingleRacerUntil:  now.Add(DefaultPreemptSingleRacerWindow).UTC().Format(time.RFC3339),
		LastReason:        strings.TrimSpace(reason),
	}
	path := accountPreemptPath(stateRoot, acct)
	_ = os.MkdirAll(filepath.Dir(path), 0o700)
	if data, mErr := json.MarshalIndent(next, "", "  "); mErr == nil {
		tmp := fmt.Sprintf("%s.tmp.%d", path, os.Getpid())
		if wErr := os.WriteFile(tmp, data, 0o600); wErr == nil {
			if rErr := os.Rename(tmp, path); rErr != nil {
				_ = os.Remove(tmp)
			}
		}
	}
	return next, cooldown
}

// ClearAccountEarlyLoss resets an account's preemption streak once a VM stays healthy >=5m.
// Protected by the per-account preempt lock and guarded by acquiredAt so a healthy older VM
// never erases a fresher preemption recorded by a sibling session after acquiredAt.
func ClearAccountEarlyLoss(stateRoot, accountName string, acquiredAt time.Time) {
	if strings.TrimSpace(stateRoot) == "" {
		return
	}
	acct := strings.TrimSpace(accountName)
	if acct == "" {
		acct = config.DefaultAccountName
	}
	lockPath := filepath.Join(stateRoot, "_account_locks", acct+".preempt.lock")
	release, err := AcquireSessionExecLock(context.Background(), lockPath, 2*time.Second)
	if err == nil {
		defer release()
	}
	if !acquiredAt.IsZero() {
		cur := LoadAccountPreemptState(stateRoot, acct)
		if cur.LastLossAt != "" {
			if lastLoss, pErr := time.Parse(time.RFC3339, cur.LastLossAt); pErr == nil && lastLoss.After(acquiredAt) {
				return
			}
		}
	}
	_ = os.Remove(accountPreemptPath(stateRoot, acct))
}

// StripRichTracebackFrames strips ANSI escapes, unsolicited colab update banners, and
// Python/Rich traceback source-context frames (e.g. `│ 170 │ except TooManyAssignmentsError: │`)
// while preserving actual CLI messages and final exception lines. This prevents source-code
// snippets inside a 503 traceback from being misclassified as HTTP 412 quota errors.
func StripRichTracebackFrames(raw string) string {
	clean := StripColabBanner(ansiStripRe.ReplaceAllString(raw, ""))
	clean = strings.ReplaceAll(clean, "\r\n", "\n")
	lines := strings.Split(clean, "\n")
	out := make([]string, 0, len(lines))
	inRichBox := false
	inStdTraceback := false
	for _, line := range lines {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "╭") || strings.HasPrefix(trimmed, "┌") {
			inRichBox = true
			continue
		}
		if strings.HasPrefix(trimmed, "╰") || strings.HasPrefix(trimmed, "└") {
			inRichBox = false
			continue
		}
		if inRichBox || strings.HasPrefix(trimmed, "│") || strings.HasPrefix(trimmed, "┃") || strings.HasPrefix(trimmed, "├") {
			continue
		}
		if strings.HasPrefix(trimmed, "Traceback (most recent call last):") {
			inStdTraceback = true
			continue
		}
		if inStdTraceback {
			if trimmed == "" || strings.HasPrefix(line, " ") || strings.HasPrefix(line, "\t") {
				continue
			}
			inStdTraceback = false
		}
		out = append(out, line)
	}
	return strings.Join(out, "\n")
}

// DescribeAssignQuery formats the exact /tun/m/assign accelerator & shape parameters
// corresponding to `colab new --gpu ... --tpu ... [--high-mem]` for diagnostic logging.
func DescribeAssignQuery(gpu, tpu string, highMem bool) string {
	g := strings.ToUpper(strings.TrimSpace(gpu))
	t := strings.ToUpper(strings.TrimSpace(tpu))
	variant := "DEFAULT"
	acc := "NONE"
	if t != "" {
		variant = "TPU"
		acc = t
	} else if g != "" {
		variant = "GPU"
		acc = g
	}
	shape := "standard"
	if highMem && acc != "L4" && acc != "V5E1" && acc != "V6E1" {
		shape = "hm"
	}
	return fmt.Sprintf("variant=%s accelerator=%s shape=%s", variant, acc, shape)
}

// DescribeAccountDebug formats safe (token-free) account auth diagnostics for watchdog logs & last_error.log.
func DescribeAccountDebug(p *config.AccountProfile) string {
	if p == nil {
		return `account="default" auth=oauth2`
	}
	auth := p.EffectiveAuthProvider()
	if auth == config.AuthProviderADC {
		return fmt.Sprintf(`account=%q auth=%s creds=%q sessions=%q`, p.Name, auth, config.ExpandPath(p.CredentialsFile), config.ExpandPath(p.SessionsFile))
	}
	if sf := strings.TrimSpace(p.SessionsFile); sf != "" {
		return fmt.Sprintf(`account=%q auth=%s sessions=%q`, p.Name, auth, config.ExpandPath(sf))
	}
	return fmt.Sprintf(`account=%q auth=%s`, p.Name, auth)
}

// IsQuotaRefusedError reports whether `colab new` failed due to HTTP 412 (per-GPU/account quota refused).
// Strips Rich/Python traceback source-context boxes first so `except TooManyAssignmentsError:`
// inside a 503 traceback frame is never misclassified as HTTP 412.
func IsQuotaRefusedError(res CmdResult) bool {
	filtered := StripRichTracebackFrames(res.Stdout + "\n" + res.Stderr)
	lower := strings.ToLower(filtered)
	for _, marker := range []string{
		"allocation refused",
		"precondition failed",
		"http 412",
		"status 412",
		"412 precondition",
	} {
		if strings.Contains(lower, marker) {
			return true
		}
	}
	for _, line := range strings.Split(lower, "\n") {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "toomanyassignmentserror") ||
			strings.HasPrefix(trimmed, "colab_cli.client.toomanyassignmentserror") {
			return true
		}
	}
	return false
}

// IsAcceleratorEntitlementError reports whether `colab new` returned HTTP 400 because the account
// lacks quota/entitlement for the requested accelerator.
func IsAcceleratorEntitlementError(res CmdResult) bool {
	lower := strings.ToLower(StripRichTracebackFrames(res.Stdout + "\n" + res.Stderr))
	for _, marker := range []string{
		"backend rejected accelerator",
		"not have quota or entitlement",
	} {
		if strings.Contains(lower, marker) {
			return true
		}
	}
	return false
}

// IsCapacityError reports whether `colab new` failed due to backend capacity / transient 5xx / read timeout.
func IsCapacityError(res CmdResult) bool {
	lower := strings.ToLower(StripRichTracebackFrames(res.Stdout + "\n" + res.Stderr))
	for _, marker := range []string{
		"service unavailable",
		"503",
		"502",
		"504",
		"read timed out",
		"readtimeout",
	} {
		if strings.Contains(lower, marker) {
			return true
		}
	}
	return false
}

// resolveColabPython discovers the Python interpreter backing the installed `colab` CLI
// (by reading the shebang of `which colab`), falling back to python3 on PATH.
func resolveColabPython() (string, error) {
	colabPath, err := exec.LookPath("colab")
	if err == nil {
		if f, oErr := os.Open(colabPath); oErr == nil {
			defer f.Close()
			r := bufio.NewReader(f)
			line, _ := r.ReadString('\n')
			line = strings.TrimSpace(line)
			if strings.HasPrefix(line, "#!") {
				shebang := strings.TrimSpace(strings.TrimPrefix(line, "#!"))
				fields := strings.Fields(shebang)
				if len(fields) > 0 {
					py := fields[0]
					if filepath.Base(py) == "env" && len(fields) > 1 {
						if resolved, lErr := exec.LookPath(fields[1]); lErr == nil {
							return resolved, nil
						}
					} else if _, statErr := os.Stat(py); statErr == nil {
						return py, nil
					}
				}
			}
		}
	}
	if py3, pErr := exec.LookPath("python3"); pErr == nil {
		return py3, nil
	}
	return "", fmt.Errorf("could not locate Python interpreter for google-colab-cli (is `colab` installed on PATH?)")
}

// LoginAccountADC runs `colab_cli`'s official remote OAuth2 browser copy-paste flow in a subprocess
// and writes an isolated `authorized_user` credentials JSON atomically (0600) to credsPath.
// Never echoes tokens or refresh tokens to stdout/stderr or logs.
func LoginAccountADC(ctx context.Context, credsPath string, in io.Reader, out, errOut io.Writer) error {
	credsPath = config.ExpandPath(strings.TrimSpace(credsPath))
	if credsPath == "" {
		return fmt.Errorf("credentials path is required")
	}
	py, err := resolveColabPython()
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(credsPath), 0o700); err != nil {
		return fmt.Errorf("create credentials dir: %w", err)
	}

	const pyScript = `
import json, os, sys
from importlib import resources
from colab_cli.auth import _run_remote_flow

out_path = sys.argv[1]
oauth_cfg_path = os.path.expanduser("~/.colab-cli-oauth-config.json")
client_config = None
if os.path.exists(oauth_cfg_path):
    with open(oauth_cfg_path, "r") as f:
        client_config = json.load(f)
else:
    ref = resources.files("colab_cli").joinpath("oauth_config.json")
    if ref.is_file():
        client_config = json.loads(ref.read_text())

if not client_config:
    sys.stderr.write("error: colab_cli oauth_config.json not found\n")
    sys.exit(1)

creds = _run_remote_flow(client_config)
data = json.loads(creds.to_json())
data["type"] = "authorized_user"

os.makedirs(os.path.dirname(out_path), exist_ok=True)
tmp_path = out_path + ".tmp"
fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
try:
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.chmod(tmp_path, 0o600)
    os.replace(tmp_path, out_path)
    os.chmod(out_path, 0o600)
except Exception:
    try:
        os.unlink(tmp_path)
    except OSError:
        pass
    raise
`

	cmd := exec.CommandContext(ctx, py, "-c", pyScript, credsPath)
	cmd.Stdin = in
	cmd.Stdout = out
	cmd.Stderr = errOut
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("oauth login failed: %w", err)
	}
	return nil
}
