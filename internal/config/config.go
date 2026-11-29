package config

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

const (
	DefaultWorkdir      = "/content/work"
	DefaultRemotePrefix = "gdrive:colab-work"
)

var DefaultExcludes = []string{
	".venv/**",
	"venv/**",
	"__pycache__/**",
	"*.pyc",
	".pytest_cache/**",
	".mypy_cache/**",
	".ruff_cache/**",
	"node_modules/**",
	".git/objects/**",
	"*.tmp",
	"*.partial",
}

// RunConfig holds all settings for a supervised Colab session.
type RunConfig struct {
	Session           string   `json:"session"`
	Cmd               string   `json:"cmd"`
	Remote            string   `json:"remote"`
	Workdir           string   `json:"workdir"`
	Setup             string   `json:"setup,omitempty"`
	LocalDir          string   `json:"local_dir,omitempty"`
	GitRepo           string   `json:"git_repo,omitempty"`
	GitRef            string   `json:"git_ref,omitempty"`
	GitCommit         string   `json:"git_commit,omitempty"`
	GPU               string   `json:"gpu,omitempty"`
	TPU               string   `json:"tpu,omitempty"`
	HighMem           bool     `json:"high_mem"`
	MinVRAMGB         float64  `json:"min_vram_gb,omitempty"`
	AcquireRetries    int      `json:"acquire_retries"`
	AcquireInterval   int      `json:"acquire_interval"`
	HeartbeatInterval int      `json:"heartbeat_interval"`
	SyncInterval      int      `json:"sync_interval"`
	PollInterval      int      `json:"poll_interval"`
	FailureThreshold  int      `json:"failure_threshold"`
	MaxRestarts       int      `json:"max_restarts"`
	RetryNonZero      bool     `json:"retry_nonzero"`
	KeepOnExit        bool     `json:"keep_on_exit"`
	NoDriveSync       bool     `json:"no_drive_sync"`
	SSHKey            string   `json:"ssh_key"`
	RcloneConfig      string   `json:"rclone_config"`
	Excludes          []string `json:"excludes"`
	MacOSNotify       bool     `json:"macos_notify"`
	SlackWebhook      string   `json:"slack_webhook,omitempty"`
	Webhook           string   `json:"webhook,omitempty"`
	RunID             string   `json:"run_id"`
}

// DefaultSSHKey returns the dedicated Colab SSH key path (never touches other user keys).
func DefaultSSHKey() string {
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".ssh", "colab_ed25519")
}

// DefaultRcloneConfig returns the default rclone.conf path.
func DefaultRcloneConfig() string {
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".config", "rclone", "rclone.conf")
}

// DefaultStateRoot returns ~/.local/state/colab-runner.
func DefaultStateRoot() string {
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".local", "state", "colab-runner")
}

// NewRunID creates a 12-character random hex run identifier.
func NewRunID() string {
	b := make([]byte, 6)
	_, _ = rand.Read(b)
	return hex.EncodeToString(b)
}

// ExpandPath expands leading ~/ to the current user's home directory.
func ExpandPath(p string) string {
	if p == "" {
		return ""
	}
	if strings.HasPrefix(p, "~/") {
		home, err := os.UserHomeDir()
		if err == nil {
			return filepath.Join(home, p[2:])
		}
	}
	return p
}

// Normalize fills default fields and environment fallbacks.
func (c *RunConfig) Normalize() {
	if c.Workdir == "" {
		c.Workdir = DefaultWorkdir
	}
	if c.Remote == "" && c.Session != "" {
		c.Remote = fmt.Sprintf("%s/%s", DefaultRemotePrefix, c.Session)
	}
	if c.HeartbeatInterval <= 0 {
		c.HeartbeatInterval = 300
	}
	if c.SyncInterval <= 0 {
		c.SyncInterval = 300
	}
	if c.PollInterval <= 0 {
		c.PollInterval = 30
	}
	if c.FailureThreshold <= 0 {
		c.FailureThreshold = 3
	}
	if c.MaxRestarts < 0 {
		c.MaxRestarts = 0
	}
	if c.AcquireRetries < 0 {
		c.AcquireRetries = 0
	}
	if c.AcquireInterval <= 0 {
		c.AcquireInterval = 30
	}
	if c.SSHKey == "" {
		c.SSHKey = DefaultSSHKey()
	}
	c.SSHKey = ExpandPath(c.SSHKey)
	if c.RcloneConfig == "" {
		c.RcloneConfig = DefaultRcloneConfig()
	}
	c.RcloneConfig = ExpandPath(c.RcloneConfig)
	if c.LocalDir != "" {
		if abs, err := filepath.Abs(ExpandPath(c.LocalDir)); err == nil {
			c.LocalDir = abs
		}
	}
	if c.GitRepo != "" {
		if abs, err := filepath.Abs(ExpandPath(c.GitRepo)); err == nil {
			c.GitRepo = abs
		}
		if c.GitRef == "" {
			c.GitRef = "HEAD"
		}
	} else if c.GitRef != "" {
		if abs, err := filepath.Abs("."); err == nil {
			c.GitRepo = abs
		}
	}
	if len(c.Excludes) == 0 {
		c.Excludes = append([]string(nil), DefaultExcludes...)
	}
	if c.SlackWebhook == "" {
		c.SlackWebhook = os.Getenv("COLAB_SLACK_WEBHOOK_URL")
	}
	if c.Webhook == "" {
		c.Webhook = os.Getenv("COLAB_WEBHOOK_URL")
	}
	if c.RunID == "" {
		c.RunID = NewRunID()
	}
}

// EnsureDedicatedSSHKey ensures the dedicated Colab ed25519 keypair exists.
// It never reads or modifies any other SSH keys on the host.
func EnsureDedicatedSSHKey(keyPath string) (string, error) {
	path := ExpandPath(keyPath)
	if path == "" {
		path = DefaultSSHKey()
	}
	pubPath := path + ".pub"
	if fileExists(path) && fileExists(pubPath) {
		return path, nil
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return "", fmt.Errorf("mkdir ssh dir: %w", err)
	}
	cmd := exec.Command("ssh-keygen", "-t", "ed25519", "-f", path, "-N", "", "-C", "colab-runner-dedicated")
	if out, err := cmd.CombinedOutput(); err != nil {
		return "", fmt.Errorf("ssh-keygen failed: %w: %s", err, strings.TrimSpace(string(out)))
	}
	_ = os.Chmod(path, 0o600)
	return path, nil
}

func fileExists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}

// SessionState tracks local watchdog runtime state for a session.
type SessionState struct {
	Session          string `json:"session"`
	RunID            string `json:"run_id"`
	Status           string `json:"status"` // starting, running, recovering, completed, failed, stopped
	Restarts         int    `json:"restarts"`
	LastHeartbeatAt  string `json:"last_heartbeat_at,omitempty"`
	LastSyncAt       string `json:"last_sync_at,omitempty"`
	LastExitCode     *int   `json:"last_exit_code,omitempty"`
	LastError        string `json:"last_error,omitempty"`
	UpdatedAt        string `json:"updated_at"`
}

// SessionStore manages per-session files under ~/.local/state/colab-runner/<session>.
type SessionStore struct {
	Session    string
	Dir        string
	ConfigPath string
	StatePath  string
	PIDPath    string
	LogPath    string
}

func NewSessionStore(session string, root string) (*SessionStore, error) {
	if root == "" {
		root = DefaultStateRoot()
	}
	dir := filepath.Join(root, session)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, fmt.Errorf("create state dir: %w", err)
	}
	return &SessionStore{
		Session:    session,
		Dir:        dir,
		ConfigPath: filepath.Join(dir, "config.json"),
		StatePath:  filepath.Join(dir, "state.json"),
		PIDPath:    filepath.Join(dir, "watchdog.pid"),
		LogPath:    filepath.Join(dir, "watchdog.log"),
	}, nil
}

func (s *SessionStore) SaveConfig(cfg *RunConfig) error {
	return atomicWriteJSON(s.ConfigPath, cfg)
}

func (s *SessionStore) LoadConfig() (*RunConfig, error) {
	data, err := os.ReadFile(s.ConfigPath)
	if err != nil {
		return nil, err
	}
	var cfg RunConfig
	if err := json.Unmarshal(data, &cfg); err != nil {
		return nil, err
	}
	return &cfg, nil
}

func (s *SessionStore) SaveState(st *SessionState) error {
	st.Session = s.Session
	st.UpdatedAt = time.Now().Format(time.RFC3339)
	return atomicWriteJSON(s.StatePath, st)
}

func (s *SessionStore) LoadState() (*SessionState, error) {
	data, err := os.ReadFile(s.StatePath)
	if err != nil {
		if os.IsNotExist(err) {
			return &SessionState{Session: s.Session}, nil
		}
		return nil, err
	}
	var st SessionState
	if err := json.Unmarshal(data, &st); err != nil {
		return nil, err
	}
	return &st, nil
}

func (s *SessionStore) WritePID(pid int) error {
	tmp := s.PIDPath + ".tmp"
	if err := os.WriteFile(tmp, []byte(strconv.Itoa(pid)+"\n"), 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, s.PIDPath)
}

func (s *SessionStore) ReadPID() (int, error) {
	b, err := os.ReadFile(s.PIDPath)
	if err != nil {
		return 0, err
	}
	return strconv.Atoi(strings.TrimSpace(string(b)))
}

func (s *SessionStore) ClearPID() {
	_ = os.Remove(s.PIDPath)
}

func (s *SessionStore) IsWatchdogAlive() (int, bool) {
	pid, err := s.ReadPID()
	if err != nil || pid <= 0 {
		return 0, false
	}
	err = syscall.Kill(pid, 0)
	if err == nil || err == syscall.EPERM {
		return pid, true
	}
	return pid, false
}

func atomicWriteJSON(path string, v any) error {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}
