//go:build darwin

package main

import (
	"encoding/xml"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestBuildSupervisorPlistXMLAndCuratedEnv(t *testing.T) {
	baseEnv := []string{
		"PATH=/opt/homebrew/bin:/usr/bin",
		"HOME=/Users/tester",
		"LANG=en_US.UTF-8",
		"LC_ALL=en_US.UTF-8",
		"COLAB_RUNNER_STATE_DIR=/tmp/state",
		"COLAB_RUNNER_ACCOUNT=tr",
		"COLAB_RUNNER_ACCOUNTS=default,tr",
		"COLAB_IDLE_TIMEOUT=45m",
		"COLAB_RUNNER_LAUNCHD=1",
		"T3_THREAD_ID=secret-harness",
		"CLAUDECODE=1",
		"CODEX_SESSION=1",
		"ANTIGRAVITY_PID=999",
		"GOOGLE_API_KEY=should-not-leak",
		"COLAB_SLACK_WEBHOOK_URL=https://hooks.slack.com/secret",
		"COLAB_WEBHOOK_URL=https://ntfy.sh/secret",
		"RCLONE_CONFIG_PASS=secret-pass",
	}

	// Daemon plist env MUST omit webhooks, credentials, and harness vars.
	daemonEnv := curatedSupervisorDaemonEnv(baseEnv)
	if daemonEnv["PATH"] != "/opt/homebrew/bin:/usr/bin" || daemonEnv["COLAB_RUNNER_STATE_DIR"] != "/tmp/state" || daemonEnv["LC_ALL"] != "en_US.UTF-8" {
		t.Fatalf("missing expected runtime env vars: %+v", daemonEnv)
	}
	for _, forbidden := range []string{
		"COLAB_RUNNER_LAUNCHD", "T3_THREAD_ID", "CLAUDECODE", "CODEX_SESSION", "ANTIGRAVITY_PID",
		"GOOGLE_API_KEY", "COLAB_SLACK_WEBHOOK_URL", "COLAB_WEBHOOK_URL", "RCLONE_CONFIG_PASS",
	} {
		if _, exists := daemonEnv[forbidden]; exists {
			t.Fatalf("curatedSupervisorDaemonEnv must not include %q: %+v", forbidden, daemonEnv)
		}
	}

	// 0600 per-session unit env MUST preserve colab-runner's session-level env settings while still stripping harness/other secrets!
	unitEnv := curatedSupervisorUnitEnv(baseEnv)
	for _, wantKey := range []string{"COLAB_RUNNER_ACCOUNT", "COLAB_RUNNER_ACCOUNTS", "COLAB_IDLE_TIMEOUT", "COLAB_SLACK_WEBHOOK_URL", "COLAB_WEBHOOK_URL"} {
		if unitEnv[wantKey] == "" {
			t.Fatalf("curatedSupervisorUnitEnv must preserve %q for supervised child: %+v", wantKey, unitEnv)
		}
	}
	for _, forbidden := range []string{"T3_THREAD_ID", "CLAUDECODE", "GOOGLE_API_KEY", "RCLONE_CONFIG_PASS"} {
		if _, exists := unitEnv[forbidden]; exists {
			t.Fatalf("curatedSupervisorUnitEnv must not include %q: %+v", forbidden, unitEnv)
		}
	}

	daemonEnv[supervisorDaemonEnv] = "1"
	exe := "/Users/tester/.local/bin/colab-runner"
	stateRoot := "/Users/tester/.local/state/colab-runner"
	plist := buildSupervisorPlistXML(exe, stateRoot, stateRoot+"/_supervisor/supervisor.log", daemonEnv)

	dec := xml.NewDecoder(strings.NewReader(plist))
	for {
		_, err := dec.Token()
		if err != nil {
			if err.Error() == "EOF" {
				break
			}
			t.Fatalf("generated supervisor plist is not valid XML: %v\n%s", err, plist)
		}
	}

	for _, must := range []string{
		"<string>" + supervisorLaunchdLabel + "</string>",
		"<string>" + exe + "</string>",
		"<string>_supervisor</string>",
		"<string>--state-dir</string>",
		"<string>" + stateRoot + "</string>",
		"<key>KeepAlive</key>",
		"<true/>",
		"<key>AbandonProcessGroup</key>",
		"<key>" + supervisorDaemonEnv + "</key>",
	} {
		if !strings.Contains(plist, must) {
			t.Fatalf("supervisor plist missing %q:\n%s", must, plist)
		}
	}
	if strings.Contains(plist, "--cmd") || strings.Contains(plist, "hooks.slack.com") {
		t.Fatalf("single persistent supervisor plist must never embed per-session --cmd or webhooks:\n%s", plist)
	}

	// Verify plist matching respects BOTH exe and stateRoot!
	if !supervisorPlistMatches(plist, exe, stateRoot) {
		t.Fatalf("expected supervisorPlistMatches=true for matching exe & stateRoot")
	}
	if supervisorPlistMatches(plist, exe, "/different/state/root") {
		t.Fatalf("expected supervisorPlistMatches=false when stateRoot differs")
	}
	if supervisorPlistMatches(plist, "/other/bin/colab-runner", stateRoot) {
		t.Fatalf("expected supervisorPlistMatches=false when exe differs")
	}

	// Verify temp / go-build executables are rejected.
	if !isTemporaryBuildExecutable(filepath.Join(os.TempDir(), "go-build12345", "b001", "exe", "colab-runner")) {
		t.Fatalf("expected go-build temp binary to be flagged")
	}
	if isTemporaryBuildExecutable("/Users/tester/.local/bin/colab-runner") {
		t.Fatalf("expected installed ~/.local/bin/colab-runner to be allowed")
	}
}
