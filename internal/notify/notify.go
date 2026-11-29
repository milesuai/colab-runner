package notify

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"os/exec"
	"runtime"
	"strings"
	"time"
)

type Level string

const (
	LevelInfo    Level = "info"
	LevelWarning Level = "warning"
	LevelError   Level = "error"
	LevelSuccess Level = "success"
)

var levelEmoji = map[Level]string{
	LevelInfo:    "ℹ️",
	LevelWarning: "⚠️",
	LevelError:   "🚨",
	LevelSuccess: "✅",
}

var macOSSound = map[Level]string{
	LevelInfo:    "Pop",
	LevelWarning: "Basso",
	LevelError:   "Sosumi",
	LevelSuccess: "Glass",
}

// Notifier dispatches alerts to macOS Notification Center, Slack, and generic webhooks.
type Notifier struct {
	Session      string
	MacOSEnabled bool
	SlackWebhook string
	Webhook      string
	HTTPClient   *http.Client
	OsascriptFn  func(script string) error // overridable for tests
}

func New(session string, macos bool, slackWebhook, webhook string) *Notifier {
	return &Notifier{
		Session:      session,
		MacOSEnabled: macos,
		SlackWebhook: slackWebhook,
		Webhook:      webhook,
		HTTPClient:   &http.Client{Timeout: 10 * time.Second},
	}
}

// Send delivers a notification to every configured channel and returns any per-channel errors.
func (n *Notifier) Send(title, message string, level Level) []error {
	var errs []error
	fullTitle := fmt.Sprintf("[colab-runner:%s] %s", n.Session, title)

	if n.MacOSEnabled && (runtime.GOOS == "darwin" || n.OsascriptFn != nil) {
		if err := n.sendMacOS(fullTitle, message, level); err != nil {
			errs = append(errs, fmt.Errorf("macos: %w", err))
		}
	}

	if n.SlackWebhook != "" {
		if err := n.sendSlack(n.SlackWebhook, fullTitle, message, level); err != nil {
			errs = append(errs, fmt.Errorf("slack: %w", err))
		}
	}

	if n.Webhook != "" {
		if err := n.sendGenericWebhook(n.Webhook, fullTitle, message, level); err != nil {
			errs = append(errs, fmt.Errorf("webhook: %w", err))
		}
	}

	return errs
}

func escapeAppleScript(s string) string {
	s = strings.ReplaceAll(s, "\\", "\\\\")
	s = strings.ReplaceAll(s, "\"", "\\\"")
	s = strings.ReplaceAll(s, "\r", " ")
	s = strings.ReplaceAll(s, "\n", " ")
	return s
}

func (n *Notifier) sendMacOS(title, message string, level Level) error {
	sound := macOSSound[level]
	if sound == "" {
		sound = "Pop"
	}
	if len(message) > 240 {
		message = message[:237] + "..."
	}
	script := fmt.Sprintf(
		`display notification "%s" with title "%s" sound name "%s"`,
		escapeAppleScript(message),
		escapeAppleScript(title),
		sound,
	)
	if n.OsascriptFn != nil {
		return n.OsascriptFn(script)
	}
	cmd := exec.Command("osascript", "-e", script)
	if out, err := cmd.CombinedOutput(); err != nil {
		return fmt.Errorf("%w: %s", err, strings.TrimSpace(string(out)))
	}
	return nil
}

func (n *Notifier) sendSlack(url, title, message string, level Level) error {
	emoji := levelEmoji[level]
	if emoji == "" {
		emoji = "ℹ️"
	}
	payload := map[string]string{
		"text": fmt.Sprintf("%s *%s*\n%s", emoji, title, message),
	}
	return n.postJSON(url, payload)
}

func (n *Notifier) sendGenericWebhook(url, title, message string, level Level) error {
	lower := strings.ToLower(url)
	emoji := levelEmoji[level]
	if emoji == "" {
		emoji = "ℹ️"
	}

	switch {
	case strings.Contains(lower, "hooks.slack.com/"):
		return n.sendSlack(url, title, message, level)
	case strings.Contains(lower, "discord.com/api/webhooks") || strings.Contains(lower, "discordapp.com/api/webhooks"):
		return n.postJSON(url, map[string]string{
			"content": fmt.Sprintf("%s **%s**\n%s", emoji, title, message),
		})
	case strings.Contains(lower, "ntfy.sh/") || strings.Contains(lower, "/ntfy/"):
		priority := "3"
		switch level {
		case LevelWarning:
			priority = "4"
		case LevelError:
			priority = "5"
		}
		req, err := http.NewRequest(http.MethodPost, url, strings.NewReader(message))
		if err != nil {
			return err
		}
		req.Header.Set("Title", title)
		req.Header.Set("Priority", priority)
		req.Header.Set("Content-Type", "text/plain; charset=utf-8")
		return n.doReq(req)
	default:
		return n.postJSON(url, map[string]any{
			"session":   n.Session,
			"level":     string(level),
			"title":     title,
			"message":   message,
			"timestamp": time.Now().UTC().Format(time.RFC3339),
		})
	}
}

func (n *Notifier) postJSON(url string, payload any) error {
	body, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	req, err := http.NewRequest(http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json; charset=utf-8")
	return n.doReq(req)
}

func (n *Notifier) doReq(req *http.Request) error {
	client := n.HTTPClient
	if client == nil {
		client = &http.Client{Timeout: 10 * time.Second}
	}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		return fmt.Errorf("HTTP %d", resp.StatusCode)
	}
	return nil
}
