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
	"time"
)

const (
	DefaultWorkdir          = "/content/work"
	DefaultRemotePrefix     = "gdrive:colab-work"
	DefaultBootstrapTimeout = 600 // 10 minutes max per bootstrap exec
	MaxSafeIdleTimeoutSec   = 3600 // 60 minutes guardrail unless --allow-long-idle
	MaxFailureIdleCapSec    = 900  // 15 minutes cap when entering idle after non-zero exit
	DefaultCancelIdleSec    = 900  // 15 minutes default idle hold on `cancel` if session had 0
	ControlProtocolVersion  = 1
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
	Session             string   `json:"session"`
	Cmd                 string   `json:"cmd"`
	JobName             string   `json:"job_name,omitempty"`
	Remote              string   `json:"remote"`
	Workdir             string   `json:"workdir"`
	Setup               string   `json:"setup,omitempty"`
	RerunSetup          bool     `json:"rerun_setup,omitempty"`
	LocalDir            string   `json:"local_dir,omitempty"`
	GitRepo             string   `json:"git_repo,omitempty"`
	GitRef              string   `json:"git_ref,omitempty"`
	GitCommit           string   `json:"git_commit,omitempty"`
	GPU                 string   `json:"gpu,omitempty"`
	TPU                 string   `json:"tpu,omitempty"`
	HighMem             bool     `json:"high_mem"`
	MinVRAMGB           float64  `json:"min_vram_gb,omitempty"`
	Reprovision         bool     `json:"reprovision,omitempty"`
	AcquireRetries      int      `json:"acquire_retries"`
	AcquireInterval     int      `json:"acquire_interval"`
	BootstrapTimeoutSec int      `json:"bootstrap_timeout_sec,omitempty"`
	HeartbeatInterval   int      `json:"heartbeat_interval"`
	SyncInterval        int      `json:"sync_interval"`
	PollInterval        int      `json:"poll_interval"`
	FailureThreshold    int      `json:"failure_threshold"`
	MaxRestarts         int      `json:"max_restarts"`
	RetryNonZero        bool     `json:"retry_nonzero"`
	ContinueOnError     bool     `json:"continue_on_error,omitempty"`
	KeepOnExit          bool     `json:"keep_on_exit"`
	IdleTimeoutSec      int      `json:"idle_timeout_sec,omitempty"`
	AllowLongIdle       bool     `json:"allow_long_idle,omitempty"`
	NoDriveSync         bool     `json:"no_drive_sync"`
	SSHKey              string   `json:"ssh_key"`
	RcloneConfig        string   `json:"rclone_config"`
	Excludes            []string `json:"excludes"`
	MacOSNotify         bool     `json:"macos_notify"`
	SlackWebhook        string   `json:"slack_webhook,omitempty"`
	Webhook             string   `json:"webhook,omitempty"`
	RunID               string   `json:"run_id"`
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
	if c.BootstrapTimeoutSec <= 0 {
		c.BootstrapTimeoutSec = DefaultBootstrapTimeout
	}
	if c.IdleTimeoutSec < 0 {
		c.IdleTimeoutSec = 0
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

// JobRecord summarizes a running or completed job executed on this session's VM.
type JobRecord struct {
	ID         string `json:"id"`
	Seq        int    `json:"seq"`
	Name       string `json:"name,omitempty"`
	RunID      string `json:"run_id"`
	Cmd        string `json:"cmd"`
	LogFile    string `json:"log_file,omitempty"`
	Status     string `json:"status"` // running, completed, failed, cancelled, replaced
	ExitCode   *int   `json:"exit_code,omitempty"`
	StartedAt  string `json:"started_at,omitempty"`
	FinishedAt string `json:"finished_at,omitempty"`
}

// SessionState tracks local watchdog runtime state for a session.
// All fields added for server-reuse are strictly additive with omitempty so
// existing state.json files remain 100% compatible.
type SessionState struct {
	Session          string      `json:"session"`
	RunID            string      `json:"run_id"`
	Status           string      `json:"status"` // starting, running, idle, recovering, completed, failed, stopped, detached, cancelled
	VMState          string      `json:"vm_state,omitempty"` // starting, running, idle, recovering, stopping, stopped
	ControlVersion   int         `json:"control_version,omitempty"`
	GPUName          string      `json:"gpu_name,omitempty"`
	VRAMGB           float64     `json:"vram_gb,omitempty"`
	CURate           string      `json:"cu_rate,omitempty"`
	JobSeq           int         `json:"job_seq,omitempty"`
	CurrentJob       *JobRecord  `json:"current_job,omitempty"`
	LastJob          *JobRecord  `json:"last_job,omitempty"`
	JobHistory       []JobRecord `json:"job_history,omitempty"`
	QueueLen         int         `json:"queue_len,omitempty"`
	QueuePaused      bool        `json:"queue_paused,omitempty"`
	QueuePauseReason string      `json:"queue_pause_reason,omitempty"`
	IdleTimeoutSec   int         `json:"idle_timeout_sec,omitempty"`
	IdleSince        string      `json:"idle_since,omitempty"`
	IdleExpiresAt    string      `json:"idle_expires_at,omitempty"`
	Restarts         int         `json:"restarts"`
	LastHeartbeatAt  string      `json:"last_heartbeat_at,omitempty"`
	LastSyncAt       string      `json:"last_sync_at,omitempty"`
	LastExitCode     *int        `json:"last_exit_code,omitempty"`
	LastError        string      `json:"last_error,omitempty"`
	UpdatedAt        string      `json:"updated_at"`
}

// SessionStore manages per-session files under ~/.local/state/colab-runner/<session>.
type SessionStore struct {
	Session       string
	Dir           string
	ConfigPath    string
	StatePath     string
	PIDPath       string
	LogPath       string
	QueuePath     string
	QueueLockPath string
	CommandsDir   string
	AcksDir       string
	JobsDir       string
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
		Session:       session,
		Dir:           dir,
		ConfigPath:    filepath.Join(dir, "config.json"),
		StatePath:     filepath.Join(dir, "state.json"),
		PIDPath:       filepath.Join(dir, "watchdog.pid"),
		LogPath:       filepath.Join(dir, "watchdog.log"),
		QueuePath:     filepath.Join(dir, "queue.json"),
		QueueLockPath: filepath.Join(dir, "queue.lock"),
		CommandsDir:   filepath.Join(dir, "commands"),
		AcksDir:       filepath.Join(dir, "acks"),
		JobsDir:       filepath.Join(dir, "jobs"),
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
	return pid, processAlive(pid)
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
