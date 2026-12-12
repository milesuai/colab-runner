package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"sort"
	"strings"
	"time"

	"github.com/milesuai/colab-runner/internal/colab"
	"github.com/milesuai/colab-runner/internal/config"
	"github.com/milesuai/colab-runner/internal/watchdog"
)

func loadAccountStore() (*config.AccountStore, error) {
	return config.NewAccountStore("")
}

func resolveSessionAccountProfile(store *config.SessionStore, explicitAccount string) (*config.AccountStore, *config.AccountProfile, error) {
	acctStore, err := loadAccountStore()
	if err != nil {
		return nil, nil, err
	}
	acctName := strings.TrimSpace(explicitAccount)
	if acctName == "" && store != nil {
		if st, err := store.LoadState(); err == nil && st != nil && strings.TrimSpace(st.Account) != "" {
			acctName = strings.TrimSpace(st.Account)
		}
	}
	if acctName == "" && store != nil {
		if cfg, err := store.LoadConfig(); err == nil && cfg != nil && strings.TrimSpace(cfg.Account) != "" {
			acctName = strings.TrimSpace(cfg.Account)
		}
	}
	if acctName == "" {
		acctName = config.DefaultAccountName
	}
	prof, err := acctStore.Get(acctName)
	if err != nil {
		if acctName == config.DefaultAccountName {
			return acctStore, &config.AccountProfile{Name: config.DefaultAccountName, AuthProvider: config.AuthProviderOAuth2}, nil
		}
		return acctStore, nil, err
	}
	return acctStore, prof, nil
}

func newAccountExecClient(session string, prof *config.AccountProfile) *colab.ExecClient {
	c := colab.NewExecClient()
	c.LockSession = session
	if prof != nil {
		c = c.WithAccount(colab.AccountConfigFromProfile(prof))
	}
	return c
}

func cmdAccount(args []string) error {
	if len(args) < 1 {
		printAccountUsage()
		os.Exit(2)
	}
	sub := args[0]
	rest := args[1:]
	switch sub {
	case "login":
		return cmdAccountLogin(rest)
	case "add":
		return cmdAccountAdd(rest)
	case "ls", "list":
		return cmdAccountList(rest)
	case "set", "update":
		return cmdAccountSet(rest)
	case "rm", "remove", "del":
		return cmdAccountRemove(rest)
	case "help", "-h", "--help":
		printAccountUsage()
		return nil
	default:
		fmt.Fprintf(os.Stderr, "unknown account subcommand: %s\n\n", sub)
		printAccountUsage()
		os.Exit(2)
		return nil
	}
}

func printAccountUsage() {
	fmt.Print(`Usage:
  colab-runner account <subcommand> [flags]

Subcommands:
  login <name>   Interactive Google OAuth2 login for an isolated Colab account profile (no gcloud required)
  add   <name>   Register or update an account profile (optionally importing an existing ADC credentials file)
  ls             List configured accounts, credentials status, budget floors, and known/learned GPU caps
  set   <name>   Update budget floor (--min-balance-cu), GPU caps (--cap G4=2), priority, remote, or enable/disable
  rm    <name>   Remove a non-default account profile from accounts.json

Notes:
  - The built-in "default" account uses your existing 'colab' OS-keyring OAuth login and ~/.config/colab-cli/sessions.json.
  - Additional accounts store isolated 0600 credentials & sessions under ~/.config/colab-runner/accounts/<name>/
    and authenticate via official 'colab --auth adc --config <sessions.json>'.
`)
}

func cmdAccountLogin(args []string) error {
	fs := flag.NewFlagSet("account login", flag.ExitOnError)
	remotePrefix := fs.String("remote-prefix", "", "Optional rclone remote prefix for this account (default: shared gdrive:colab-work)")
	rcloneConf := fs.String("rclone-config", "", "Optional rclone.conf path for this account")
	minBalance := fs.Float64("min-balance-cu", 0, "Optional CU budget floor (skip acquiring on this account when balance <= floor)")
	priority := fs.Int("priority", 0, "Optional account selection priority (lower = preferred; default 0)")
	forceADC := fs.Bool("force-adc", false, "Allow switching the built-in 'default' account to isolated ADC credentials")
	var capFlags stringSliceFlag
	fs.Var(&capFlags, "cap", "Explicit per-GPU concurrent cap override (repeatable, e.g. --cap G4=2 --cap H100=1)")

	// Support `account login <name> [flags]` as well as `account login [flags] <name>`.
	name, flagArgs := extractLeadingPositional(args)
	if err := fs.Parse(flagArgs); err != nil {
		return err
	}
	if name == "" && fs.NArg() > 0 {
		name = fs.Arg(0)
	}
	if err := config.ValidateAccountName(name); err != nil {
		return fmt.Errorf("%w (usage: colab-runner account login <name>)", err)
	}
	if name == config.DefaultAccountName && !*forceADC {
		return fmt.Errorf("the built-in %q account already uses your existing `colab` CLI login; pick a new profile name such as `colab-runner account login acct2` (or pass --force-adc to override default)", config.DefaultAccountName)
	}

	acctStore, err := loadAccountStore()
	if err != nil {
		return err
	}
	existing, _ := acctStore.Get(name)
	prof := config.AccountProfile{
		Name:            name,
		AuthProvider:    config.AuthProviderADC,
		CredentialsFile: acctStore.DefaultCredentialsPath(name),
		SessionsFile:    acctStore.DefaultSessionsPath(name),
	}
	if existing != nil {
		prof = *existing
		prof.AuthProvider = config.AuthProviderADC
		if prof.CredentialsFile == "" {
			prof.CredentialsFile = acctStore.DefaultCredentialsPath(name)
		}
		if prof.SessionsFile == "" {
			prof.SessionsFile = acctStore.DefaultSessionsPath(name)
		}
	}
	if flagWasSet(fs, "remote-prefix") {
		prof.RemotePrefix = *remotePrefix
	}
	if flagWasSet(fs, "rclone-config") {
		prof.RcloneConfig = config.ExpandPath(*rcloneConf)
	}
	if flagWasSet(fs, "min-balance-cu") {
		prof.MinBalanceCU = *minBalance
	}
	if flagWasSet(fs, "priority") {
		prof.Priority = *priority
	}
	if len(capFlags) > 0 {
		if prof.GPUCaps == nil {
			prof.GPUCaps = map[string]int{}
		}
		for _, raw := range capFlags {
			g, n, err := config.ParseCapSpec(raw)
			if err != nil {
				return err
			}
			prof.GPUCaps[g] = n
		}
	}

	fmt.Printf("Signing in Google Colab account profile %q...\n", name)
	fmt.Printf("Credentials will be saved (mode 0600) to %s\n", prof.CredentialsFile)
	if err := colab.LoginAccountADC(context.Background(), prof.CredentialsFile, os.Stdin, os.Stdout, os.Stderr); err != nil {
		return err
	}

	// Verify credentials cleanly via `colab --auth adc --config ... whoami` & `usage`.
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	client := newAccountExecClient("", &prof)
	if wRes := client.WhoamiRaw(ctx); wRes.OK() {
		if email := colab.ParseWhoamiEmail(wRes.Stdout); email != "" {
			prof.Email = email
		}
	}
	if err := acctStore.Upsert(prof); err != nil {
		return err
	}

	fmt.Printf("\nAccount %q configured successfully!\n", prof.Name)
	if prof.Email != "" {
		fmt.Printf("  Email        : %s\n", prof.Email)
	}
	fmt.Printf("  Auth         : %s (%s)\n", prof.AuthProvider, prof.CredentialsFile)
	fmt.Printf("  Sessions File: %s\n", prof.SessionsFile)
	if uRes := client.UsageRaw(ctx); uRes.OK() {
		u := colab.ParseUsageInfo(uRes.Stdout)
		if u.HasBalance {
			fmt.Printf("  Balance      : %.2f CU (rate: %.2f/hr, active: %d)\n", u.Balance, u.UsageRateHourly, u.ActiveAssignments)
		}
	}
	fmt.Printf("Check all accounts and caps: colab-runner limits\n")
	return nil
}

func cmdAccountAdd(args []string) error {
	fs := flag.NewFlagSet("account add", flag.ExitOnError)
	credsFile := fs.String("credentials-file", "", "Path to Google ADC authorized_user credentials JSON")
	sessionsFile := fs.String("sessions-file", "", "Optional custom colab sessions.json path")
	email := fs.String("email", "", "Optional email label")
	remotePrefix := fs.String("remote-prefix", "", "Optional rclone remote prefix (e.g. gdrive2:colab-work)")
	rcloneConf := fs.String("rclone-config", "", "Optional per-account rclone.conf path")
	minBalance := fs.Float64("min-balance-cu", 0, "Optional CU budget floor (skip acquiring when balance <= floor)")
	priority := fs.Int("priority", 0, "Optional account priority (lower = preferred; default 0)")
	var capFlags stringSliceFlag
	fs.Var(&capFlags, "cap", "Explicit per-GPU concurrent cap override (repeatable, e.g. --cap G4=2)")

	name, flagArgs := extractLeadingPositional(args)
	if err := fs.Parse(flagArgs); err != nil {
		return err
	}
	if name == "" && fs.NArg() > 0 {
		name = fs.Arg(0)
	}
	if err := config.ValidateAccountName(name); err != nil {
		return fmt.Errorf("%w (usage: colab-runner account add <name> [flags])", err)
	}

	acctStore, err := loadAccountStore()
	if err != nil {
		return err
	}
	prof := config.AccountProfile{Name: name}
	if existing, err := acctStore.Get(name); err == nil && existing != nil {
		prof = *existing
	}
	if name != config.DefaultAccountName {
		prof.AuthProvider = config.AuthProviderADC
		if *credsFile != "" {
			prof.CredentialsFile = config.ExpandPath(*credsFile)
		} else if prof.CredentialsFile == "" {
			prof.CredentialsFile = acctStore.DefaultCredentialsPath(name)
		}
		if *sessionsFile != "" {
			prof.SessionsFile = config.ExpandPath(*sessionsFile)
		} else if prof.SessionsFile == "" {
			prof.SessionsFile = acctStore.DefaultSessionsPath(name)
		}
	} else {
		if *credsFile != "" {
			prof.AuthProvider = config.AuthProviderADC
			prof.CredentialsFile = config.ExpandPath(*credsFile)
		} else if prof.AuthProvider == "" {
			prof.AuthProvider = config.AuthProviderOAuth2
		}
		if *sessionsFile != "" {
			prof.SessionsFile = config.ExpandPath(*sessionsFile)
		}
	}

	if flagWasSet(fs, "email") {
		prof.Email = strings.TrimSpace(*email)
	}
	if flagWasSet(fs, "remote-prefix") {
		prof.RemotePrefix = strings.TrimSpace(*remotePrefix)
	}
	if flagWasSet(fs, "rclone-config") {
		prof.RcloneConfig = config.ExpandPath(*rcloneConf)
	}
	if flagWasSet(fs, "min-balance-cu") {
		prof.MinBalanceCU = *minBalance
	}
	if flagWasSet(fs, "priority") {
		prof.Priority = *priority
	}
	if len(capFlags) > 0 {
		if prof.GPUCaps == nil {
			prof.GPUCaps = map[string]int{}
		}
		for _, raw := range capFlags {
			g, n, err := config.ParseCapSpec(raw)
			if err != nil {
				return err
			}
			prof.GPUCaps[g] = n
		}
	}

	// Best-effort email detection if credentials already exist.
	if prof.Email == "" && prof.HasCredentials() {
		ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		if wRes := newAccountExecClient("", &prof).WhoamiRaw(ctx); wRes.OK() {
			prof.Email = colab.ParseWhoamiEmail(wRes.Stdout)
		}
		cancel()
	}

	if err := acctStore.Upsert(prof); err != nil {
		return err
	}
	fmt.Printf("Saved account profile %q in %s\n", prof.Name, acctStore.RegistryPath)
	if !prof.HasCredentials() {
		fmt.Printf("Note: credentials file %s not found yet. Run 'colab-runner account login %s' to sign in.\n", prof.CredentialsFile, prof.Name)
	}
	return nil
}

func cmdAccountSet(args []string) error {
	fs := flag.NewFlagSet("account set", flag.ExitOnError)
	remotePrefix := fs.String("remote-prefix", "", "Set rclone remote prefix override (pass \"\" to clear)")
	rcloneConf := fs.String("rclone-config", "", "Set rclone.conf path override (pass \"\" to clear)")
	minBalance := fs.Float64("min-balance-cu", 0, "Set CU budget floor (0 = no floor)")
	priority := fs.Int("priority", 0, "Set account priority (lower = preferred)")
	clearLearned := fs.Bool("clear-learned-caps", false, "Clear dynamically learned HTTP 412 GPU caps")
	enable := fs.Bool("enable", false, "Enable this account")
	disable := fs.Bool("disable", false, "Disable this account from automatic selection")
	var capFlags stringSliceFlag
	fs.Var(&capFlags, "cap", "Set per-GPU cap override (repeatable, e.g. --cap G4=2 --cap A100=2; 0 removes cap)")

	name, flagArgs := extractLeadingPositional(args)
	if err := fs.Parse(flagArgs); err != nil {
		return err
	}
	if name == "" && fs.NArg() > 0 {
		name = fs.Arg(0)
	}
	if name == "" {
		return fmt.Errorf("account name is required (usage: colab-runner account set <name> [flags])")
	}
	if *enable && *disable {
		return fmt.Errorf("use either --enable OR --disable, not both")
	}

	acctStore, err := loadAccountStore()
	if err != nil {
		return err
	}
	prof, err := acctStore.Get(name)
	if err != nil {
		return err
	}
	if flagWasSet(fs, "remote-prefix") {
		prof.RemotePrefix = strings.TrimSpace(*remotePrefix)
	}
	if flagWasSet(fs, "rclone-config") {
		prof.RcloneConfig = config.ExpandPath(strings.TrimSpace(*rcloneConf))
	}
	if flagWasSet(fs, "min-balance-cu") {
		prof.MinBalanceCU = *minBalance
	}
	if flagWasSet(fs, "priority") {
		prof.Priority = *priority
	}
	if *enable {
		prof.Disabled = false
	}
	if *disable {
		prof.Disabled = true
	}
	if *clearLearned {
		prof.LearnedCaps = nil
		prof.LearnedAt = nil
	}
	if len(capFlags) > 0 {
		if prof.GPUCaps == nil {
			prof.GPUCaps = map[string]int{}
		}
		for _, raw := range capFlags {
			g, n, err := config.ParseCapSpec(raw)
			if err != nil {
				return err
			}
			prof.GPUCaps[g] = n
		}
	}
	if err := acctStore.Upsert(*prof); err != nil {
		return err
	}
	fmt.Printf("Updated account %q.\n", prof.Name)
	return nil
}

func cmdAccountList(args []string) error {
	fs := flag.NewFlagSet("account ls", flag.ExitOnError)
	if err := fs.Parse(args); err != nil {
		return err
	}
	acctStore, err := loadAccountStore()
	if err != nil {
		return err
	}
	accounts, err := acctStore.List()
	if err != nil {
		return err
	}
	fmt.Printf("=== Configured Colab Accounts (%s) ===\n", acctStore.RegistryPath)
	for _, a := range accounts {
		status := "ready"
		if a.Disabled {
			status = "disabled"
		} else if !a.HasCredentials() {
			status = "needs login"
		}
		emailStr := ""
		if a.Email != "" {
			emailStr = " (" + a.Email + ")"
		}
		fmt.Printf("\n- %s%s [%s, auth=%s, priority=%d]\n", a.Name, emailStr, status, a.EffectiveAuthProvider(), a.Priority)
		if a.CredentialsFile != "" {
			fmt.Printf("    credentials  : %s\n", a.CredentialsFile)
		}
		if a.SessionsFile != "" {
			fmt.Printf("    sessions     : %s\n", a.SessionsFile)
		}
		if a.RemotePrefix != "" || a.RcloneConfig != "" {
			fmt.Printf("    drive sync   : remote_prefix=%q rclone_config=%q\n", a.RemotePrefix, a.RcloneConfig)
		}
		if a.MinBalanceCU > 0 {
			fmt.Printf("    budget floor : %.2f CU\n", a.MinBalanceCU)
		}
		fmt.Printf("    gpu caps     : %s\n", formatAccountCapsSummary(a))
	}
	return nil
}

func formatAccountCapsSummary(a *config.AccountProfile) string {
	var parts []string
	seen := map[string]bool{}
	for _, g := range config.CostAwareGPUOrder {
		if c, src := a.EffectiveCap(g); c > 0 {
			parts = append(parts, fmt.Sprintf("%s=%d(%s)", g, c, src))
			seen[g] = true
		}
	}
	var extra []string
	for g := range a.GPUCaps {
		if !seen[g] {
			extra = append(extra, g)
		}
	}
	for g := range a.LearnedCaps {
		if !seen[g] {
			extra = append(extra, g)
		}
	}
	sort.Strings(extra)
	for _, g := range extra {
		if c, src := a.EffectiveCap(g); c > 0 {
			parts = append(parts, fmt.Sprintf("%s=%d(%s)", g, c, src))
		}
	}
	if len(parts) == 0 {
		return "(none)"
	}
	return strings.Join(parts, ", ")
}

func cmdAccountRemove(args []string) error {
	fs := flag.NewFlagSet("account rm", flag.ExitOnError)
	name, flagArgs := extractLeadingPositional(args)
	if err := fs.Parse(flagArgs); err != nil {
		return err
	}
	if name == "" && fs.NArg() > 0 {
		name = fs.Arg(0)
	}
	if name == "" {
		return fmt.Errorf("account name is required (usage: colab-runner account rm <name>)")
	}
	acctStore, err := loadAccountStore()
	if err != nil {
		return err
	}
	if err := acctStore.Remove(name); err != nil {
		return err
	}
	fmt.Printf("Removed account %q from %s (credentials/sessions files left on disk for safety).\n", name, acctStore.RegistryPath)
	return nil
}

func cmdLimits(args []string) error {
	fs := flag.NewFlagSet("limits", flag.ExitOnError)
	account := fs.String("account", "", "Inspect only this account profile")
	accounts := fs.String("accounts", "auto", "Comma-separated accounts to inspect, or 'auto' for all enabled accounts")
	minBalance := fs.Float64("min-balance-cu", 0, "Optional extra CU budget floor override to evaluate against")
	asJSON := fs.Bool("json", false, "Output machine-readable JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	acctStore, err := loadAccountStore()
	if err != nil {
		return err
	}
	acctListFlag := *accounts
	if *account != "" {
		acctListFlag = ""
	}
	profiles, err := acctStore.ResolveCandidates(*account, acctListFlag)
	if err != nil {
		return err
	}

	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	baseClient := colab.NewExecClient()
	report := watchdog.InspectAccounts(ctx, baseClient, profiles, *minBalance)

	if *asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(report)
	}

	fmt.Println("=== Colab Account Limits & Quotas ===")
	for _, s := range report.Accounts {
		emailPart := ""
		if s.Email != "" {
			emailPart = s.Email + ", "
		}
		fmt.Printf("\nAccount: %s (%sauth=%s)\n", s.Account, emailPart, s.AuthProvider)
		if s.Offline {
			fmt.Printf("  Status       : OFFLINE (%s)\n", s.Err)
			continue
		}
		if s.Err != "" && !s.Usage.HasBalance && len(s.Assignments) == 0 {
			fmt.Printf("  Status       : ERROR (%s)\n", s.Err)
			continue
		}

		balStr := "unknown"
		if s.Usage.HasBalance {
			balStr = fmt.Sprintf("%.2f CU", s.Usage.Balance)
			if s.BudgetFloorCU > 0 {
				if s.BelowBudget {
					balStr += fmt.Sprintf(" [AT/BELOW FLOOR %.2f CU]", s.BudgetFloorCU)
				} else {
					balStr += fmt.Sprintf(" (floor: %.2f CU, headroom: %.2f CU)", s.BudgetFloorCU, s.HeadroomCU)
				}
			} else {
				balStr += " (floor: none)"
			}
		}
		fmt.Printf("  Balance      : %s\n", balStr)
		if s.Usage.HasUsageRate || s.Usage.HasActiveCount {
			fmt.Printf("  Burn Rate    : %.2f CU/hr (%d active assignment(s))\n", s.Usage.UsageRateHourly, s.Usage.ActiveAssignments)
		}
		if len(s.Assignments) == 0 {
			fmt.Printf("  Active VMs   : (none)\n")
		} else {
			var byType []string
			for _, g := range config.CostAwareGPUOrder {
				if n := s.ActiveByGPU[g]; n > 0 {
					byType = append(byType, fmt.Sprintf("%s=%d", g, n))
				}
			}
			for k, n := range s.ActiveByGPU {
				if n <= 0 {
					continue
				}
				found := false
				for _, g := range config.CostAwareGPUOrder {
					if g == k {
						found = true
						break
					}
				}
				if !found {
					byType = append(byType, fmt.Sprintf("%s=%d", k, n))
				}
			}
			fmt.Printf("  Active VMs   : %s\n", strings.Join(byType, ", "))
			for _, a := range s.Assignments {
				fmt.Printf("    - [%s] %s (%s, %s)\n", a.Name, a.Endpoint, a.Accelerator, a.Shape)
			}
		}

		fmt.Println("  GPU Capacity :")
		for _, gs := range s.GPUs {
			capStr := "?"
			if gs.Cap > 0 {
				capStr = fmt.Sprintf("%d", gs.Cap)
			}
			srcTag := ""
			if gs.CapSource != "" {
				srcTag = fmt.Sprintf(" [%s cap]", gs.CapSource)
			}
			rateTag := ""
			if gs.RateCUHr > 0 {
				rateTag = fmt.Sprintf(" (~%.2f CU/hr)", gs.RateCUHr)
			}
			stateTag := "[AVAILABLE]"
			if !gs.Available {
				if s.BelowBudget {
					stateTag = "[BELOW FLOOR]"
				} else {
					stateTag = "[AT QUOTA]"
				}
			}
			fmt.Printf("    %-4s : %d/%-2s %-13s%s%s\n", gs.GPU, gs.Active, capStr, stateTag, rateTag, srcTag)
		}
		if len(s.Acquirable) == 0 {
			fmt.Println("  Acquirable   : (none right now)")
		} else {
			fmt.Printf("  Acquirable   : %s (cost order: %s)\n", strings.Join(s.Acquirable, ", "), strings.Join(s.Acquirable, " -> "))
		}
	}

	fmt.Println("\n=== Combined Fleet Summary ===")
	fmt.Printf("  Accounts     : %d | Total Balance: %.2f CU | Total Burn: %.2f CU/hr | Active VMs: %d\n",
		len(report.Accounts), report.TotalBalanceCU, report.TotalUsageRateHr, report.TotalActiveVMs)
	if report.BestNextGPU != "" {
		fmt.Printf("  Best Next GPU: %s on %q (~%.2f CU/hr)\n", report.BestNextGPU, report.BestNextAccount, report.BestNextRateCUHr)
	} else {
		fmt.Println("  Best Next GPU: (none currently acquirable across configured accounts)")
	}
	return nil
}

// extractLeadingPositional allows `colab-runner account <subcmd> <name> --flag val`
// (Go's flag package stops parsing flags at the first positional arg).
func extractLeadingPositional(args []string) (string, []string) {
	if len(args) == 0 {
		return "", args
	}
	if !strings.HasPrefix(args[0], "-") {
		return args[0], args[1:]
	}
	return "", args
}
