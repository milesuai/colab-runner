//go:build darwin

package main

import (
	"bytes"
	"encoding/xml"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/milesuai/colab-runner/internal/config"
)

const (
	legacyLaunchdLabelPrefix = "io.github.milesuai.colab-runner."
	supervisorLaunchdLabel   = "io.github.milesuai.colab-runner.supervisor"
)

func legacyLaunchdLabel(session string) string {
	return legacyLaunchdLabelPrefix + sanitizeSupervisorName(session)
}

func legacyLaunchdPlistPath(session string) (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, "Library", "LaunchAgents", legacyLaunchdLabel(session)+".plist"), nil
}

func supervisorPlistPath() (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, "Library", "LaunchAgents", supervisorLaunchdLabel+".plist"), nil
}

func xmlEscapeString(s string) string {
	var buf bytes.Buffer
	_ = xml.EscapeText(&buf, []byte(s))
	return buf.String()
}

func canonicalExecutablePath(exe string) string {
	if resolved, err := filepath.EvalSymlinks(exe); err == nil && resolved != "" {
		return resolved
	}
	if abs, err := filepath.Abs(exe); err == nil && abs != "" {
		return abs
	}
	return exe
}

func isTemporaryBuildExecutable(exe string) bool {
	clean := filepath.Clean(exe)
	if strings.Contains(clean, string(os.PathSeparator)+"go-build") {
		return true
	}
	tmpDir := filepath.Clean(os.TempDir())
	if tmpDir != "" && tmpDir != "/" && strings.HasPrefix(clean, tmpDir+string(os.PathSeparator)) {
		return true
	}
	return false
}

// buildSupervisorPlistXML builds the single persistent LaunchAgent plist for
// `colab-runner _supervisor --state-dir <stateRoot>`. It contains NO per-session
// arguments, NO multi-line commands, and NO secrets; it is installed ONCE so macOS
// does not repeatedly show "Background Items Added" notifications for new sessions.
func buildSupervisorPlistXML(exe, stateRoot, logPath string, env map[string]string) string {
	var b strings.Builder
	b.WriteString(`<?xml version="1.0" encoding="UTF-8"?>` + "\n")
	b.WriteString(`<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">` + "\n")
	b.WriteString(`<plist version="1.0">` + "\n")
	b.WriteString("<dict>\n")
	b.WriteString("  <key>Label</key>\n")
	b.WriteString("  <string>" + xmlEscapeString(supervisorLaunchdLabel) + "</string>\n")
	b.WriteString("  <key>ProgramArguments</key>\n")
	b.WriteString("  <array>\n")
	b.WriteString("    <string>" + xmlEscapeString(exe) + "</string>\n")
	b.WriteString("    <string>_supervisor</string>\n")
	b.WriteString("    <string>--state-dir</string>\n")
	b.WriteString("    <string>" + xmlEscapeString(stateRoot) + "</string>\n")
	b.WriteString("  </array>\n")
	b.WriteString("  <key>RunAtLoad</key>\n")
	b.WriteString("  <true/>\n")
	b.WriteString("  <key>KeepAlive</key>\n")
	b.WriteString("  <true/>\n")
	b.WriteString("  <key>ThrottleInterval</key>\n")
	b.WriteString("  <integer>5</integer>\n")
	b.WriteString("  <key>AbandonProcessGroup</key>\n")
	b.WriteString("  <true/>\n")
	b.WriteString("  <key>ProcessType</key>\n")
	b.WriteString("  <string>Standard</string>\n")
	b.WriteString("  <key>StandardOutPath</key>\n")
	b.WriteString("  <string>" + xmlEscapeString(logPath) + "</string>\n")
	b.WriteString("  <key>StandardErrorPath</key>\n")
	b.WriteString("  <string>" + xmlEscapeString(logPath) + "</string>\n")
	if len(env) > 0 {
		keys := make([]string, 0, len(env))
		for k := range env {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		b.WriteString("  <key>EnvironmentVariables</key>\n")
		b.WriteString("  <dict>\n")
		for _, k := range keys {
			b.WriteString("    <key>" + xmlEscapeString(k) + "</key>\n")
			b.WriteString("    <string>" + xmlEscapeString(env[k]) + "</string>\n")
		}
		b.WriteString("  </dict>\n")
	}
	b.WriteString("</dict>\n")
	b.WriteString("</plist>\n")
	return b.String()
}

func supervisorPlistMatches(existingXML, exe, stateRoot string) bool {
	if !strings.Contains(existingXML, "<string>_supervisor</string>") {
		return false
	}
	wantStateTag := "<string>" + xmlEscapeString(stateRoot) + "</string>"
	if !strings.Contains(existingXML, "<string>--state-dir</string>") || !strings.Contains(existingXML, wantStateTag) {
		return false
	}
	// Check exact match or same underlying file (handles symlinks like /opt/homebrew vs /usr/local).
	wantExeTag := "<string>" + xmlEscapeString(exe) + "</string>"
	if strings.Contains(existingXML, wantExeTag) {
		return true
	}
	if idx := strings.Index(existingXML, "<key>ProgramArguments</key>"); idx >= 0 {
		rest := existingXML[idx:]
		if s1 := strings.Index(rest, "<string>"); s1 >= 0 {
			rest = rest[s1+len("<string>"):]
			if s2 := strings.Index(rest, "</string>"); s2 >= 0 {
				installedExe := rest[:s2]
				if fi1, err1 := os.Stat(installedExe); err1 == nil {
					if fi2, err2 := os.Stat(exe); err2 == nil && os.SameFile(fi1, fi2) {
						return true
					}
				}
			}
		}
	}
	return false
}

// ensureSupervisorLaunchdRunning ensures the ONE persistent macOS LaunchAgent
// (`io.github.milesuai.colab-runner.supervisor`) is installed and running.
// If the plist already exists with the same executable + stateRoot, it NEVER
// rewrites the plist or re-bootstraps, avoiding repeated macOS "Background Items
// Added" notifications. On in-place binary upgrade (same path, newer version),
// it kickstarts the daemon cleanly without touching the plist.
func ensureSupervisorLaunchdRunning(stateRoot, exe string) (plistPath string, installedNow bool, err error) {
	exe = canonicalExecutablePath(exe)
	if isTemporaryBuildExecutable(exe) {
		return "", false, fmt.Errorf("refusing to install persistent launchd supervisor pointing to temporary binary %q (install colab-runner permanently first, e.g. 'make install')", exe)
	}
	stateRoot = resolveStateRoot(stateRoot)

	plistPath, err = supervisorPlistPath()
	if err != nil {
		return "", false, fmt.Errorf("resolve LaunchAgents path: %w", err)
	}
	logPath := supervisorLogPath(stateRoot)
	if err := os.MkdirAll(filepath.Dir(logPath), 0o700); err != nil {
		return "", false, fmt.Errorf("create supervisor dir: %w", err)
	}

	domain := "gui/" + strconv.Itoa(os.Getuid())
	serviceTarget := domain + "/" + supervisorLaunchdLabel

	plistMatches := false
	if existing, readErr := os.ReadFile(plistPath); readErr == nil {
		plistMatches = supervisorPlistMatches(string(existing), exe, stateRoot)
	}

	if plistMatches {
		_, runningVer, alive := supervisorDaemonStatus(stateRoot)
		if alive && (runningVer == "" || runningVer == version) {
			return plistPath, false, nil
		}
		// Either daemon stopped or binary was upgraded in place: kickstart without modifying plist (zero BTM notification).
		if exec.Command("launchctl", "kickstart", "-k", serviceTarget).Run() == nil {
			if waitForSupervisorDaemon(stateRoot, 3*time.Second) {
				return plistPath, false, nil
			}
		}
	}

	// First-time install (or binary/stateRoot moved, or agent was previously booted out).
	if err := os.MkdirAll(filepath.Dir(plistPath), 0o755); err != nil {
		return "", false, fmt.Errorf("create LaunchAgents dir: %w", err)
	}
	env := curatedSupervisorDaemonEnv(os.Environ())
	env[supervisorDaemonEnv] = "1"
	xmlStr := buildSupervisorPlistXML(exe, stateRoot, logPath, env)
	tmp := plistPath + ".tmp"
	if err := os.WriteFile(tmp, []byte(xmlStr), 0o600); err != nil {
		return "", false, fmt.Errorf("write supervisor plist: %w", err)
	}
	if err := os.Rename(tmp, plistPath); err != nil {
		_ = os.Remove(tmp)
		return "", false, fmt.Errorf("install supervisor plist: %w", err)
	}

	_ = exec.Command("launchctl", "bootout", serviceTarget).Run()
	// Retry launchctl bootstrap briefly to handle macOS's async bootout->bootstrap race (EIO / exit 5).
	var bErr error
	var bOut []byte
	for try, wait := range []time.Duration{0, 300 * time.Millisecond, 700 * time.Millisecond} {
		if wait > 0 {
			time.Sleep(wait)
		}
		cmd := exec.Command("launchctl", "bootstrap", domain, plistPath)
		bOut, bErr = cmd.CombinedOutput()
		if bErr == nil {
			break
		}
		// If already loaded (race), kickstart it directly.
		if try > 0 && exec.Command("launchctl", "kickstart", "-k", serviceTarget).Run() == nil {
			bErr = nil
			break
		}
	}
	if bErr != nil {
		return "", false, fmt.Errorf("launchctl bootstrap %s %s failed: %w (%s)", domain, plistPath, bErr, strings.TrimSpace(string(bOut)))
	}
	if !waitForSupervisorDaemon(stateRoot, 3*time.Second) {
		return "", false, fmt.Errorf("launchd supervisor %q did not start within 3s (check macOS System Settings -> General -> Login Items & Extensions to ensure colab-runner is allowed, or inspect %s)", supervisorLaunchdLabel, logPath)
	}
	return plistPath, true, nil
}

func waitForSupervisorDaemon(stateRoot string, timeout time.Duration) bool {
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if _, alive := isSupervisorDaemonAlive(stateRoot); alive {
			return true
		}
		time.Sleep(50 * time.Millisecond)
	}
	return false
}

func stopLegacyLaunchdAgent(session string) bool {
	label := legacyLaunchdLabel(session)
	plistPath, err := legacyLaunchdPlistPath(session)
	hadPlist := false
	if err == nil {
		if _, statErr := os.Stat(plistPath); statErr == nil {
			hadPlist = true
		}
	}
	if !hadPlist {
		return false
	}
	domain := "gui/" + strconv.Itoa(os.Getuid())
	_ = exec.Command("launchctl", "bootout", domain+"/"+label).Run()
	if err == nil {
		_ = os.Remove(plistPath)
	}
	return true
}

// startLaunchdAgent registers a supervised session unit with the single persistent
// macOS launchd supervisor daemon (`io.github.milesuai.colab-runner.supervisor`).
// `programArgs` starts with the executable path followed by subcommand + args
// (preserving multi-line --cmd / --setup losslessly in a 0600 unit JSON file).
func startLaunchdAgent(session string, programArgs []string, logPath string) (label string, unitPath string, pid int, err error) {
	if len(programArgs) < 2 {
		return "", "", 0, fmt.Errorf("invalid supervised command arguments")
	}
	exe := programArgs[0]
	subArgs := programArgs[1:]
	stateRoot := config.DefaultStateRoot()

	// Ensure the single persistent supervisor daemon is running BEFORE writing the unit file
	// so invalid binaries or disabled Login Items fail cleanly with zero orphan units.
	if _, _, err := ensureSupervisorLaunchdRunning(stateRoot, exe); err != nil {
		return "", "", 0, err
	}

	// Clean up any legacy v0.4.2 per-session plist for this session so there is never a duplicate watchdog.
	stopLegacyLaunchdAgent(session)

	workDir, _ := os.Getwd()
	unit := &SupervisorUnit{
		Session: session,
		Args:    subArgs,
		WorkDir: workDir,
		LogPath: logPath,
		Env:     curatedSupervisorUnitEnv(os.Environ()),
	}
	unitPath, err = saveSupervisorUnit(stateRoot, unit)
	if err != nil {
		return "", "", 0, err
	}

	// Wait briefly for the supervisor daemon's 1s reconcile loop to spawn the child watchdog.
	if store, sErr := config.NewSessionStore(session, stateRoot); sErr == nil {
		deadline := time.Now().Add(3 * time.Second)
		for time.Now().Before(deadline) {
			if p, alive := store.IsWatchdogAlive(); alive {
				pid = p
				break
			}
			time.Sleep(75 * time.Millisecond)
		}
	}
	return supervisorLaunchdLabel, unitPath, pid, nil
}

// stopLaunchdAgent unregisters a session from the supervisor daemon (and boots out
// any legacy v0.4.2 per-session plist) without touching the remote Colab VM.
func stopLaunchdAgent(session string) bool {
	stateRoot := config.DefaultStateRoot()
	removedUnit := removeSupervisorUnit(stateRoot, session)
	removedLegacy := stopLegacyLaunchdAgent(session)
	return removedUnit || removedLegacy
}

// endOwnSessionSupervision removes the session's unit file (and any legacy v0.4.2
// per-session plist) on an intentional terminal exit (job completed, job exited non-zero,
// max-restarts exceeded, exhausted retries, or permanent error) so supervision stops cleanly.
func endOwnSessionSupervision(session string) {
	if !isRunningSupervised() {
		return
	}
	stateRoot := config.DefaultStateRoot()
	removeSupervisorUnit(stateRoot, session)
	if plistPath, err := legacyLaunchdPlistPath(session); err == nil {
		_ = os.Remove(plistPath)
	}
}

func uninstallSupervisorDaemon() error {
	plistPath, err := supervisorPlistPath()
	if err != nil {
		return err
	}
	domain := "gui/" + strconv.Itoa(os.Getuid())
	_ = exec.Command("launchctl", "bootout", domain+"/"+supervisorLaunchdLabel).Run()
	if rmErr := os.Remove(plistPath); rmErr != nil && !os.IsNotExist(rmErr) {
		return rmErr
	}
	return nil
}

func isLaunchdAgentInstalled(session string) (string, bool) {
	stateRoot := config.DefaultStateRoot()
	if hasSupervisorUnit(stateRoot, session) {
		if pid, alive := isSupervisorDaemonAlive(stateRoot); alive {
			return fmt.Sprintf("%s (daemon pid %d)", supervisorLaunchdLabel, pid), true
		}
		return supervisorLaunchdLabel, true
	}
	if plistPath, err := legacyLaunchdPlistPath(session); err == nil {
		if _, statErr := os.Stat(plistPath); statErr == nil {
			return legacyLaunchdLabel(session) + " (legacy)", true
		}
	}
	return "", false
}
