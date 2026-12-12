//go:build darwin

package main

import (
	"encoding/xml"
	"strings"
	"testing"
)

func TestBuildLaunchdPlistXMLAndCuratedEnv(t *testing.T) {
	baseEnv := []string{
		"PATH=/opt/homebrew/bin:/usr/bin",
		"HOME=/Users/tester",
		"LANG=en_US.UTF-8",
		"LC_ALL=en_US.UTF-8",
		"COLAB_RUNNER_STATE_DIR=/tmp/state",
		"COLAB_RUNNER_LAUNCHD=1",
		"T3_THREAD_ID=secret-harness",
		"CLAUDECODE=1",
		"CODEX_SESSION=1",
		"ANTIGRAVITY_PID=999",
		"GOOGLE_API_KEY=should-not-leak",
		"COLAB_SLACK_WEBHOOK_URL=https://hooks.slack.com/secret",
		"RCLONE_CONFIG_PASS=secret-pass",
	}
	env := curatedLaunchdEnv(baseEnv)
	if env["PATH"] != "/opt/homebrew/bin:/usr/bin" || env["COLAB_RUNNER_STATE_DIR"] != "/tmp/state" || env["LC_ALL"] != "en_US.UTF-8" {
		t.Fatalf("missing expected runtime env vars: %+v", env)
	}
	if env[launchdManagedEnv] != "1" {
		t.Fatalf("expected %s=1, got %+v", launchdManagedEnv, env)
	}
	for _, forbidden := range []string{
		"COLAB_RUNNER_LAUNCHD", "T3_THREAD_ID", "CLAUDECODE", "CODEX_SESSION", "ANTIGRAVITY_PID",
		"GOOGLE_API_KEY", "COLAB_SLACK_WEBHOOK_URL", "RCLONE_CONFIG_PASS",
	} {
		if _, exists := env[forbidden]; exists {
			t.Fatalf("curatedLaunchdEnv must not include %q in plist env: %+v", forbidden, env)
		}
	}

	label := launchdLabel("vector-draw/v5:t2")
	if label != launchdLabelPrefix+"vector-draw-v5-t2" {
		t.Fatalf("unexpected sanitized launchd label: %q", label)
	}

	args := []string{
		"/Users/tester/.local/bin/colab-runner",
		"start", "-s", "vector-draw-v5-t2",
		"--cmd", `python3 train.py --lr 1e-4 && echo "<ok>"`,
		"--attach-if-running",
	}
	plist := buildLaunchdPlistXML(label, args, "/Users/tester/proj", "/tmp/watchdog.log", env)

	// Must parse cleanly as well-formed XML despite &, <, >, and quotes in --cmd!
	dec := xml.NewDecoder(strings.NewReader(plist))
	for {
		_, err := dec.Token()
		if err != nil {
			if err.Error() == "EOF" {
				break
			}
			t.Fatalf("generated launchd plist is not valid XML: %v\n%s", err, plist)
		}
	}

	for _, must := range []string{
		"<string>io.github.milesuai.colab-runner.vector-draw-v5-t2</string>",
		"<key>WorkingDirectory</key>",
		"<string>/Users/tester/proj</string>",
		"<key>SuccessfulExit</key>",
		"<false/>",
		"<key>ThrottleInterval</key>",
		"<integer>15</integer>",
		"<key>AbandonProcessGroup</key>",
		"<key>COLAB_RUNNER_LAUNCHD_MANAGED</key>",
		`python3 train.py --lr 1e-4 &amp;&amp; echo &#34;&lt;ok&gt;&#34;`,
	} {
		if !strings.Contains(plist, must) {
			t.Fatalf("launchd plist missing %q:\n%s", must, plist)
		}
	}
}
