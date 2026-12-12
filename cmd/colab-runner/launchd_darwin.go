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
)

const (
	launchdLabelPrefix  = "io.github.milesuai.colab-runner."
	launchdManagedEnv   = "COLAB_RUNNER_LAUNCHD_MANAGED"
)

func sanitizeLaunchdSession(session string) string {
	var b strings.Builder
	for _, r := range strings.TrimSpace(session) {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '-' || r == '_' || r == '.' {
			b.WriteRune(r)
		} else {
			b.WriteByte('-')
		}
	}
	out := strings.Trim(b.String(), ".-_")
	if out == "" {
		return "session"
	}
	return out
}

func launchdLabel(session string) string {
	return launchdLabelPrefix + sanitizeLaunchdSession(session)
}

func launchdPlistPath(session string) (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, "Library", "LaunchAgents", launchdLabel(session)+".plist"), nil
}

func xmlEscapeString(s string) string {
	var buf bytes.Buffer
	_ = xml.EscapeText(&buf, []byte(s))
	return buf.String()
}

// curatedLaunchdEnv extracts only safe runtime environment variables for a launchd-supervised
// watchdog, stripping agent/IDE harness markers (T3_*, CLAUDE*, CODEX*, ANTIGRAVITY*, etc.)
// and avoiding any credentials/secrets in the on-disk LaunchAgent plist.
func curatedLaunchdEnv(base []string) map[string]string {
	env := make(map[string]string)
	for _, kv := range base {
		k, v, ok := strings.Cut(kv, "=")
		if !ok || k == "" {
			continue
		}
		if k == "COLAB_RUNNER_LAUNCHD" || k == launchdManagedEnv {
			continue
		}
		keep := false
		switch k {
		case "HOME", "USER", "LOGNAME", "PATH", "TMPDIR", "SHELL", "LANG", "TERM",
			"SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE",
			"HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy",
			"COLAB_RUNNER_STATE_DIR", "COLAB_RUNNER_CONFIG_DIR", "RCLONE_CONFIG":
			keep = true
		default:
			if strings.HasPrefix(k, "LC_") {
				keep = true
			}
		}
		if keep {
			env[k] = v
		}
	}
	env[launchdManagedEnv] = "1"
	return env
}

func buildLaunchdPlistXML(label string, programArgs []string, workDir string, logPath string, env map[string]string) string {
	var b strings.Builder
	b.WriteString(`<?xml version="1.0" encoding="UTF-8"?>` + "\n")
	b.WriteString(`<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">` + "\n")
	b.WriteString(`<plist version="1.0">` + "\n")
	b.WriteString("<dict>\n")
	b.WriteString("  <key>Label</key>\n")
	b.WriteString("  <string>" + xmlEscapeString(label) + "</string>\n")
	b.WriteString("  <key>ProgramArguments</key>\n")
	b.WriteString("  <array>\n")
	for _, a := range programArgs {
		b.WriteString("    <string>" + xmlEscapeString(a) + "</string>\n")
	}
	b.WriteString("  </array>\n")
	if strings.TrimSpace(workDir) != "" {
		b.WriteString("  <key>WorkingDirectory</key>\n")
		b.WriteString("  <string>" + xmlEscapeString(workDir) + "</string>\n")
	}
	b.WriteString("  <key>RunAtLoad</key>\n")
	b.WriteString("  <true/>\n")
	b.WriteString("  <key>KeepAlive</key>\n")
	b.WriteString("  <dict>\n")
	b.WriteString("    <key>SuccessfulExit</key>\n")
	b.WriteString("    <false/>\n")
	b.WriteString("  </dict>\n")
	b.WriteString("  <key>ThrottleInterval</key>\n")
	b.WriteString("  <integer>15</integer>\n")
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

func startLaunchdAgent(session string, programArgs []string, logPath string) (string, string, error) {
	label := launchdLabel(session)
	plistPath, err := launchdPlistPath(session)
	if err != nil {
		return "", "", fmt.Errorf("resolve LaunchAgents path: %w", err)
	}
	if err := os.MkdirAll(filepath.Dir(plistPath), 0o755); err != nil {
		return "", "", fmt.Errorf("create LaunchAgents dir: %w", err)
	}
	if err := os.MkdirAll(filepath.Dir(logPath), 0o755); err != nil {
		return "", "", fmt.Errorf("create log dir: %w", err)
	}

	env := curatedLaunchdEnv(os.Environ())
	workDir, _ := os.Getwd()
	xmlStr := buildLaunchdPlistXML(label, programArgs, workDir, logPath, env)
	tmp := plistPath + ".tmp"
	if err := os.WriteFile(tmp, []byte(xmlStr), 0o600); err != nil {
		return "", "", fmt.Errorf("write launchd plist: %w", err)
	}
	if err := os.Rename(tmp, plistPath); err != nil {
		_ = os.Remove(tmp)
		return "", "", fmt.Errorf("install launchd plist: %w", err)
	}

	domain := "gui/" + strconv.Itoa(os.Getuid())
	// Best-effort unload any prior agent with the same label before bootstrapping.
	_ = exec.Command("launchctl", "bootout", domain+"/"+label).Run()

	cmd := exec.Command("launchctl", "bootstrap", domain, plistPath)
	out, err := cmd.CombinedOutput()
	if err != nil {
		_ = os.Remove(plistPath)
		return "", "", fmt.Errorf("launchctl bootstrap %s %s failed: %w (%s)", domain, plistPath, err, strings.TrimSpace(string(out)))
	}
	return label, plistPath, nil
}

func stopLaunchdAgent(session string) bool {
	label := launchdLabel(session)
	plistPath, err := launchdPlistPath(session)
	hadPlist := false
	if err == nil {
		if _, statErr := os.Stat(plistPath); statErr == nil {
			hadPlist = true
		}
	}
	domain := "gui/" + strconv.Itoa(os.Getuid())
	outErr := exec.Command("launchctl", "bootout", domain+"/"+label).Run()
	if err == nil {
		_ = os.Remove(plistPath)
	}
	return hadPlist || outErr == nil
}

// cleanupOwnLaunchdAgentIfManaged removes the LaunchAgent plist on a clean exit (rc == 0)
// so launchd neither restarts the finished session nor reloads it at next login.
func cleanupOwnLaunchdAgentIfManaged(session string) {
	if os.Getenv(launchdManagedEnv) != "1" {
		return
	}
	if plistPath, err := launchdPlistPath(session); err == nil {
		_ = os.Remove(plistPath)
	}
}

func isLaunchdAgentInstalled(session string) (string, bool) {
	label := launchdLabel(session)
	plistPath, err := launchdPlistPath(session)
	if err != nil {
		return label, false
	}
	if _, err := os.Stat(plistPath); err == nil {
		return label, true
	}
	return label, false
}
