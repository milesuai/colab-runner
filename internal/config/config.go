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
	DefaultWorkdir               = "/content/work"
	DefaultRemotePrefix          = "gdrive:colab-work"
	DefaultBootstrapTimeout      = 600  // 10 minutes max per bootstrap op
	DefaultBootstrapStallTimeout = 300  // 5 minutes without phase/log progress before killing & retrying bootstrap
	DefaultGraceTimeoutSec       = 60   // 60 seconds graceful SIGTERM checkpoint wait before SIGKILL
	MaxSafeIdleTimeoutSec        = 3600 // 60 minutes guardrail unless --allow-long-idle
	DefaultCancelIdleSec         = 900  // 15 minutes default idle hold on `cancel` if session had 0
	ControlProtocolVersion       = 1
	CutoverImmediate             = "immediate"
	CutoverOnJobEnd              = "on-job-end"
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
	Session                       string   `json:"session"`
	ColabSession                  string   `json:"colab_session,omitempty"` // actual `colab` CLI session name (equals Session unless a parallel fallback racer won)
	Account                       string   `json:"account,omitempty"`       // active/pinned Colab account profile (empty = "default")
	Accounts                      []string `json:"accounts,omitempty"`      // candidate accounts for multi-account acquisition/recovery
	Cmd                           string   `json:"cmd"`
	JobName                       string   `json:"job_name,omitempty"`
	Remote                        string   `json:"remote"`
	RemoteExplicit                bool     `json:"remote_explicit,omitempty"`
	Workdir                       string   `json:"workdir"`
	Setup                         string   `json:"setup,omitempty"`
	RerunSetup                    bool     `json:"rerun_setup,omitempty"`
	LocalDir                      string   `json:"local_dir,omitempty"`
	GitRepo                       string   `json:"git_repo,omitempty"`
	GitRef                        string   `json:"git_ref,omitempty"`
	GitCommit                     string   `json:"git_commit,omitempty"`
	GPU                           string   `json:"gpu,omitempty"`
	GPUOrder                      string   `json:"gpu_order,omitempty"` // "explicit" (default) or "cost" (G4 -> A100 -> H100)
	TPU                           string   `json:"tpu,omitempty"`
	HighMem                       bool     `json:"high_mem"`
	MinVRAMGB                     float64  `json:"min_vram_gb,omitempty"`
	MinBalanceCU                  float64  `json:"min_balance_cu,omitempty"` // optional per-run CU budget floor override
	Reprovision                   bool     `json:"reprovision,omitempty"`
	AcquireRetries                int      `json:"acquire_retries"`
	AcquireInterval               int      `json:"acquire_interval"`
	AcquireParallel               bool     `json:"acquire_parallel,omitempty"`
	NoAccountLock                 bool     `json:"no_account_lock,omitempty"` // disable cross-session per-account assign serialization lock
	BootstrapTimeoutSec           int      `json:"bootstrap_timeout_sec,omitempty"`
	BootstrapStallTimeoutSec      int      `json:"bootstrap_stall_timeout_sec,omitempty"`
	BootstrapStallTimeoutDisabled bool     `json:"bootstrap_stall_timeout_disabled,omitempty"`
	HeartbeatInterval             int      `json:"heartbeat_interval"`
	SyncInterval                  int      `json:"sync_interval"`
	PollInterval                  int      `json:"poll_interval"`
	FailureThreshold              int      `json:"failure_threshold"`
	MaxRestarts                   int      `json:"max_restarts"`
	RetryNonZero                  bool     `json:"retry_nonzero"`
	ContinueOnError               bool     `json:"continue_on_error,omitempty"`
	KeepOnExit                    bool     `json:"keep_on_exit"`
	IdleTimeoutSec                int      `json:"idle_timeout_sec,omitempty"`
	AllowLongIdle                 bool     `json:"allow_long_idle,omitempty"`
	PreAcquireAfterSec            int      `json:"pre_acquire_after_sec,omitempty"` // 0 = disabled; start background standby VM acquisition after this VM age
	PreAcquireCutover             string   `json:"pre_acquire_cutover,omitempty"`   // "immediate" (default) or "on-job-end"
	RotateGraceSec                int      `json:"rotate_grace_sec,omitempty"`      // graceful SIGTERM checkpoint wait before SIGKILL on proactive cutover
	NoDriveSync                   bool     `json:"no_drive_sync"`
	BaseNoDriveSync               *bool    `json:"base_no_drive_sync,omitempty"`
	SSHKey                        string   `json:"ssh_key"`
	RcloneConfig                  string   `json:"rclone_config"`
	RcloneConfigExplicit          bool     `json:"rclone_config_explicit,omitempty"`
	Excludes                      []string `json:"excludes"`
	BaseExcludes                  []string `json:"base_excludes,omitempty"`
	MacOSNotify                   bool     `json:"macos_notify"`
	SlackWebhook                  string   `json:"slack_webhook,omitempty"`
	Webhook                       string   `json:"webhook,omitempty"`
	RunID                         string   `json:"run_id"`
}

// EffectiveColabSession returns the underlying `colab` CLI session name for this run.
func (c *RunConfig) EffectiveColabSession() string {
	if c == nil {
		return ""
	}
	if strings.TrimSpace(c.ColabSession) != "" {
		return strings.TrimSpace(c.ColabSession)
	}
	return c.Session
}

// EffectiveAccount returns the active Colab account profile name (defaulting to "default").
func (c *RunConfig) EffectiveAccount() string {
	if c == nil || strings.TrimSpace(c.Account) == "" {
		return DefaultAccountName
	}
	return strings.TrimSpace(c.Account)
}

// EffectivePreAcquireCutover returns the normalized cutover policy ("immediate" or "on-job-end").
func (c *RunConfig) EffectivePreAcquireCutover() string {
	if c != nil && strings.EqualFold(strings.TrimSpace(c.PreAcquireCutover), CutoverOnJobEnd) {
		return CutoverOnJobEnd
	}
	return CutoverImmediate
}

// EffectiveRotateGraceSec returns the graceful SIGTERM checkpoint wait for proactive VM cutover.
func (c *RunConfig) EffectiveRotateGraceSec() int {
	if c != nil && c.RotateGraceSec > 0 {
		return c.RotateGraceSec
	}
	return DefaultGraceTimeoutSec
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
	if env := strings.TrimSpace(os.Getenv("COLAB_RUNNER_STATE_DIR")); env != "" {
		return ExpandPath(env)
	}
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
	if c.BootstrapStallTimeoutDisabled {
		c.BootstrapStallTimeoutSec = 0
	} else if c.BootstrapStallTimeoutSec <= 0 {
		c.BootstrapStallTimeoutSec = DefaultBootstrapStallTimeout
	}
	if c.IdleTimeoutSec < 0 {
		c.IdleTimeoutSec = 0
	}
	if c.PreAcquireAfterSec < 0 {
		c.PreAcquireAfterSec = 0
	}
	if strings.TrimSpace(c.PreAcquireCutover) != "" {
		if strings.EqualFold(strings.TrimSpace(c.PreAcquireCutover), CutoverOnJobEnd) {
			c.PreAcquireCutover = CutoverOnJobEnd
		} else {
			c.PreAcquireCutover = CutoverImmediate
		}
	}
	if c.RotateGraceSec < 0 {
		c.RotateGraceSec = 0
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
	if len(c.BaseExcludes) == 0 {
		c.BaseExcludes = append([]string(nil), c.Excludes...)
	}
	if c.BaseNoDriveSync == nil {
		v := c.NoDriveSync
		c.BaseNoDriveSync = &v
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

// PendingTransition records an intentional mid-flight replace or cancel transition
// persisted BEFORE sending SIGTERM so the watchdog never treats the resulting stop
// as an unexpected crash of the previous job.
type PendingTransition struct {
	Action            ControlAction `json:"action"`
	CommandID         string        `json:"command_id,omitempty"`
	OpID              string        `json:"op_id"`
	Phase             string        `json:"phase"` // starting_stop, stopping_job, syncing, launching
	Detail            string        `json:"detail,omitempty"`
	StopStarted       bool          `json:"stop_started,omitempty"`
	KillPrevOp        bool          `json:"kill_prev_op,omitempty"`
	PreviousRunID     string        `json:"previous_run_id,omitempty"`
	PreviousJobID     string        `json:"previous_job_id,omitempty"`
	TargetJob         *JobSpec      `json:"target_job,omitempty"`
	NoSync            bool          `json:"no_sync,omitempty"`
	Force             bool          `json:"force,omitempty"`
	GraceSec          int           `json:"grace_sec,omitempty"`
	ClearQueue        bool          `json:"clear_queue,omitempty"`
	AdvanceNext       bool          `json:"advance_next,omitempty"`
	CancelAfterRotate bool          `json:"cancel_after_rotate,omitempty"`
	StartedAt         string        `json:"started_at"`
}

// StandbyState tracks an optional pre-acquired standby VM preparing for proactive VM rotation.
type StandbyState struct {
	ColabSession    string  `json:"colab_session,omitempty"`
	Account         string  `json:"account,omitempty"`
	GPUName         string  `json:"gpu_name,omitempty"`
	VRAMGB          float64 `json:"vram_gb,omitempty"`
	State           string  `json:"state,omitempty"` // acquiring, bootstrapping, ready, cutting_over
	AcquiredAt      string  `json:"acquired_at,omitempty"`
	BootstrapOpID   string  `json:"bootstrap_op_id,omitempty"`
	BootstrapPhase  string  `json:"bootstrap_phase,omitempty"`
	BootstrapDetail string  `json:"bootstrap_detail,omitempty"`
	LastHeartbeatAt string  `json:"last_heartbeat_at,omitempty"`
	LastError       string  `json:"last_error,omitempty"`
	Restored        bool    `json:"restored,omitempty"`
	Prepped         bool    `json:"prepped,omitempty"`
	SetupDone       bool    `json:"setup_done,omitempty"`
	Attempt         int     `json:"attempt,omitempty"`
}

// CachedProbe holds the most recent lightweight remote probe snapshot saved by the watchdog
// so `status` and `logs --cached` remain responsive even when the Jupyter kernel is busy.
type CachedProbe struct {
	CapturedAt  string  `json:"captured_at"`
	JobAlive    bool    `json:"job_alive"`
	SyncAlive   bool    `json:"sync_alive"`
	Restored    bool    `json:"restored"`
	LastSync    string  `json:"last_sync,omitempty"`
	LogFile     string  `json:"log_file,omitempty"`
	DiskTotalGB float64 `json:"disk_total_gb,omitempty"`
	DiskUsedGB  float64 `json:"disk_used_gb,omitempty"`
	DiskFreeGB  float64 `json:"disk_free_gb,omitempty"`
}

// SessionState tracks local watchdog runtime state for a session.
// All fields added for server-reuse are strictly additive with omitempty so
// existing state.json files remain 100% compatible.
type SessionState struct {
	Session           string             `json:"session"`
	ColabSession      string             `json:"colab_session,omitempty"`
	Account           string             `json:"account,omitempty"`
	RunID             string             `json:"run_id"`
	Status            string             `json:"status"`             // starting, bootstrapping, bootstrap_failed, running, idle, replacing, cancelling, rotating, recovering, completed, failed, stopped, detached, cancelled
	VMState           string             `json:"vm_state,omitempty"` // starting, running, idle, replacing, cancelling, rotating, recovering, stopping, stopped
	ControlVersion    int                `json:"control_version,omitempty"`
	GPUName           string             `json:"gpu_name,omitempty"`
	VRAMGB            float64            `json:"vram_gb,omitempty"`
	VMAcquiredAt      string             `json:"vm_acquired_at,omitempty"`
	Rotations         int                `json:"rotations,omitempty"`
	NeedsDeltaRestore bool               `json:"needs_delta_restore,omitempty"` // true after standby promotion until Drive delta pull completes (blocks outbound sync)
	Standby           *StandbyState      `json:"standby,omitempty"`
	CURate            string             `json:"cu_rate,omitempty"`
	DiskTotalGB       float64            `json:"disk_total_gb,omitempty"`
	DiskUsedGB        float64            `json:"disk_used_gb,omitempty"`
	DiskFreeGB        float64            `json:"disk_free_gb,omitempty"`
	BootstrapPhase    string             `json:"bootstrap_phase,omitempty"`
	BootstrapDetail   string             `json:"bootstrap_detail,omitempty"`
	PendingTransition *PendingTransition `json:"pending_transition,omitempty"`
	JobSeq            int                `json:"job_seq,omitempty"`
	CurrentJob        *JobRecord         `json:"current_job,omitempty"`
	LastJob           *JobRecord         `json:"last_job,omitempty"`
	JobHistory        []JobRecord        `json:"job_history,omitempty"`
	QueueLen          int                `json:"queue_len,omitempty"`
	QueuePaused       bool               `json:"queue_paused,omitempty"`
	QueuePauseReason  string             `json:"queue_pause_reason,omitempty"`
	IdleTimeoutSec    int                `json:"idle_timeout_sec,omitempty"`
	IdleSince         string             `json:"idle_since,omitempty"`
	IdleExpiresAt     string             `json:"idle_expires_at,omitempty"`
	Restarts          int                `json:"restarts"`
	LastHeartbeatAt   string             `json:"last_heartbeat_at,omitempty"`
	LastSyncAt        string             `json:"last_sync_at,omitempty"`
	LastExitCode      *int               `json:"last_exit_code,omitempty"`
	LastError         string             `json:"last_error,omitempty"`
	UpdatedAt         string             `json:"updated_at"`
}

// SessionStore manages per-session files under ~/.local/state/colab-runner/<session>.
type SessionStore struct {
	Session          string
	Dir              string
	ConfigPath       string
	StatePath        string
	PIDPath          string
	WatchdogLockPath string
	LogPath          string
	LastErrorLogPath string
	QueuePath        string
	QueueLockPath    string
	ExecLockPath     string
	LastProbePath    string
	LastLogPath      string
	CommandsDir      string
	AcksDir          string
	JobsDir          string
}

// ValidateSessionName rejects empty, path-traversal, and reserved internal directory names.
func ValidateSessionName(session string) error {
	s := strings.TrimSpace(session)
	if s == "" {
		return fmt.Errorf("session name cannot be empty")
	}
	if s == "." || s == ".." || strings.ContainsAny(s, "/\\") || strings.Contains(s, "..") {
		return fmt.Errorf("invalid session name %q: must not contain path separators or '..'", session)
	}
	if s == "_supervisor" || s == "_account_locks" {
		return fmt.Errorf("invalid session name %q: reserved internal name", session)
	}
	return nil
}

func NewSessionStore(session string, root string) (*SessionStore, error) {
	if err := ValidateSessionName(session); err != nil {
		return nil, err
	}
	if root == "" {
		root = DefaultStateRoot()
	}
	dir := filepath.Join(root, session)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, fmt.Errorf("create state dir: %w", err)
	}
	return &SessionStore{
		Session:          session,
		Dir:              dir,
		ConfigPath:       filepath.Join(dir, "config.json"),
		StatePath:        filepath.Join(dir, "state.json"),
		PIDPath:          filepath.Join(dir, "watchdog.pid"),
		WatchdogLockPath: filepath.Join(dir, "watchdog.lock"),
		LogPath:          filepath.Join(dir, "watchdog.log"),
		LastErrorLogPath: filepath.Join(dir, "last_error.log"),
		QueuePath:        filepath.Join(dir, "queue.json"),
		QueueLockPath:    filepath.Join(dir, "queue.lock"),
		ExecLockPath:     filepath.Join(dir, "exec.lock"),
		LastProbePath:    filepath.Join(dir, "last_probe.json"),
		LastLogPath:      filepath.Join(dir, "last_log_tail.txt"),
		CommandsDir:      filepath.Join(dir, "commands"),
		AcksDir:          filepath.Join(dir, "acks"),
		JobsDir:          filepath.Join(dir, "jobs"),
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

// AcquireWatchdogLock acquires an exclusive kernel-enforced advisory flock for the
// lifetime of this session's watchdog. Because the OS releases flocks immediately on
// SIGKILL/crash/reboot, liveness checks are immune to stale PID reuse.
func (s *SessionStore) AcquireWatchdogLock(pid int) (func(), error) {
	if s.WatchdogLockPath == "" {
		return func() {}, nil
	}
	return acquireLifetimeLock(s.WatchdogLockPath, pid)
}

func (s *SessionStore) IsWatchdogAlive() (int, bool) {
	if s.WatchdogLockPath != "" {
		exists, held, lockPID := inspectLifetimeLock(s.WatchdogLockPath)
		if exists {
			if !held {
				return 0, false
			}
			if lockPID > 0 {
				return lockPID, true
			}
			if pid, err := s.ReadPID(); err == nil && pid > 0 {
				return pid, true
			}
			return 0, true
		}
	}
	pid, err := s.ReadPID()
	if err != nil || pid <= 0 {
		return 0, false
	}
	return pid, processAlive(pid)
}

// SaveCachedProbe atomically stores the latest probe metadata and log tail for fast local fallback.
func (s *SessionStore) SaveCachedProbe(p *CachedProbe, logTail string) error {
	if p == nil {
		return nil
	}
	if p.CapturedAt == "" {
		p.CapturedAt = time.Now().UTC().Format(time.RFC3339)
	}
	if err := atomicWriteJSON(s.LastProbePath, p); err != nil {
		return err
	}
	tmp := s.LastLogPath + ".tmp"
	if err := os.WriteFile(tmp, []byte(logTail), 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, s.LastLogPath)
}

// LoadCachedProbe reads the last cached probe snapshot and log tail written by the watchdog.
func (s *SessionStore) LoadCachedProbe() (*CachedProbe, string, error) {
	data, err := os.ReadFile(s.LastProbePath)
	if err != nil {
		return nil, "", err
	}
	var p CachedProbe
	if err := json.Unmarshal(data, &p); err != nil {
		return nil, "", err
	}
	logBytes, _ := os.ReadFile(s.LastLogPath)
	return &p, string(logBytes), nil
}

// SaveLastErrorLog atomically writes the full untruncated output of the most recent
// failed `colab`/`rclone` subprocess to last_error.log for operator debugging.
func (s *SessionStore) SaveLastErrorLog(op string, exitCode int, stdout, stderr string, err error) error {
	if s == nil || s.LastErrorLogPath == "" {
		return nil
	}
	var b strings.Builder
	fmt.Fprintf(&b, "timestamp: %s\n", time.Now().UTC().Format(time.RFC3339))
	fmt.Fprintf(&b, "operation: %s\n", op)
	fmt.Fprintf(&b, "exit_code: %d\n", exitCode)
	if err != nil {
		fmt.Fprintf(&b, "error: %v\n", err)
	}
	if strings.TrimSpace(stdout) != "" {
		b.WriteString("\n--- stdout ---\n")
		b.WriteString(strings.TrimRight(stdout, "\n"))
		b.WriteByte('\n')
	}
	if strings.TrimSpace(stderr) != "" {
		b.WriteString("\n--- stderr ---\n")
		b.WriteString(strings.TrimRight(stderr, "\n"))
		b.WriteByte('\n')
	}
	tmp := s.LastErrorLogPath + ".tmp"
	if wErr := os.WriteFile(tmp, []byte(b.String()), 0o600); wErr != nil {
		return wErr
	}
	return os.Rename(tmp, s.LastErrorLogPath)
}

// MergeUniqueExcludes merges base and extra exclude patterns preserving order without duplicates.
func MergeUniqueExcludes(base, extra []string) []string {
	seen := make(map[string]struct{}, len(base)+len(extra))
	var out []string
	for _, list := range [][]string{base, extra} {
		for _, raw := range list {
			pat := strings.TrimSpace(raw)
			if pat == "" {
				continue
			}
			if _, ok := seen[pat]; ok {
				continue
			}
			seen[pat] = struct{}{}
			out = append(out, pat)
		}
	}
	return out
}

// ParseDurationFlag parses a CLI duration like "15m", "90s", "0", or integer seconds ("300").
func ParseDurationFlag(raw string) (time.Duration, error) {
	s := strings.TrimSpace(raw)
	if s == "" || s == "0" || s == "0s" || s == "0m" {
		return 0, nil
	}
	if n, err := strconv.Atoi(s); err == nil {
		if n < 0 {
			return 0, fmt.Errorf("duration must be >= 0 (got %q)", raw)
		}
		return time.Duration(n) * time.Second, nil
	}
	d, err := time.ParseDuration(s)
	if err != nil {
		return 0, fmt.Errorf("invalid duration %q (use e.g. 60s, 15m, 1h, or 0): %w", raw, err)
	}
	if d < 0 {
		return 0, fmt.Errorf("duration must be >= 0 (got %q)", raw)
	}
	return d, nil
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
