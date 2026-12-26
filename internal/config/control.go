package config

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

// ParseIdleTimeout parses a duration string (e.g. "30m", "1h", "900", "0") into seconds.
// Enforces the 60m safety guardrail unless allowLong is true.
func ParseIdleTimeout(raw string, allowLong bool) (int, error) {
	s := strings.TrimSpace(raw)
	if s == "" || s == "0" || s == "0s" || s == "0m" {
		return 0, nil
	}
	var sec int
	if n, err := strconv.Atoi(s); err == nil {
		sec = n
	} else {
		d, err := time.ParseDuration(s)
		if err != nil {
			return 0, fmt.Errorf("invalid idle timeout %q (use e.g. 15m, 30m, 1h, or 0): %w", raw, err)
		}
		sec = int(d.Seconds())
	}
	if sec < 0 {
		return 0, fmt.Errorf("idle timeout must be >= 0 (got %q)", raw)
	}
	if sec > MaxSafeIdleTimeoutSec && !allowLong {
		return 0, fmt.Errorf(
			"--idle-timeout %s exceeds 60m safety limit (to prevent unintended GPU CU burn); pass --allow-long-idle to confirm",
			FormatDurationSec(sec),
		)
	}
	return sec, nil
}

// ParsePreAcquireAfter parses --pre-acquire-after (e.g. "22h", "23h30m", "90m", "0") into seconds.
// 0 disables proactive pre-acquisition (no hardcoded default VM lifetime).
func ParsePreAcquireAfter(raw string) (int, error) {
	s := strings.TrimSpace(raw)
	if s == "" || s == "0" || s == "0s" || s == "0m" || s == "0h" {
		return 0, nil
	}
	if n, err := strconv.Atoi(s); err == nil {
		if n < 0 {
			return 0, fmt.Errorf("--pre-acquire-after must be >= 0 (got %q)", raw)
		}
		return n, nil
	}
	d, err := time.ParseDuration(s)
	if err != nil {
		return 0, fmt.Errorf("invalid --pre-acquire-after %q (use e.g. 22h, 23h30m, 45m, or 0 to disable): %w", raw, err)
	}
	if d < 0 {
		return 0, fmt.Errorf("--pre-acquire-after must be >= 0 (got %q)", raw)
	}
	if d > 0 && d < time.Second {
		return 0, fmt.Errorf("--pre-acquire-after must be at least 1s or 0 to disable (got %q)", raw)
	}
	return int(d.Seconds()), nil
}

// ParsePreAcquireCutover validates --pre-acquire-cutover ("immediate" or "on-job-end").
func ParsePreAcquireCutover(raw string) (string, error) {
	s := strings.ToLower(strings.TrimSpace(raw))
	switch s {
	case "", CutoverImmediate:
		return CutoverImmediate, nil
	case CutoverOnJobEnd:
		return CutoverOnJobEnd, nil
	default:
		return "", fmt.Errorf("invalid --pre-acquire-cutover %q (expected %q or %q)", raw, CutoverImmediate, CutoverOnJobEnd)
	}
}

// ParseRotateGrace parses --rotate-grace (e.g. "60s", "2m") into positive seconds.
func ParseRotateGrace(raw string) (int, error) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return DefaultGraceTimeoutSec, nil
	}
	if n, err := strconv.Atoi(s); err == nil {
		if n <= 0 {
			return 0, fmt.Errorf("--rotate-grace must be >= 1s (got %q)", raw)
		}
		return n, nil
	}
	d, err := time.ParseDuration(s)
	if err != nil {
		return 0, fmt.Errorf("invalid --rotate-grace %q (use e.g. 60s, 2m): %w", raw, err)
	}
	if d < time.Second {
		return 0, fmt.Errorf("--rotate-grace must be >= 1s (got %q)", raw)
	}
	return int(d.Seconds()), nil
}

// FormatDurationSec formats seconds into a compact human-readable duration (e.g. "30m", "1h15m", "45s").
func FormatDurationSec(sec int) string {
	if sec <= 0 {
		return "0s"
	}
	d := time.Duration(sec) * time.Second
	if d%time.Minute == 0 {
		if d%time.Hour == 0 {
			return fmt.Sprintf("%dh", int(d/time.Hour))
		}
		h := int(d / time.Hour)
		m := int((d % time.Hour) / time.Minute)
		if h > 0 {
			return fmt.Sprintf("%dh%dm", h, m)
		}
		return fmt.Sprintf("%dm", m)
	}
	return d.String()
}

// FormatJobLogName returns the canonical per-job remote log filename (e.g. "job-001.log").
func FormatJobLogName(seq int) string {
	if seq <= 0 {
		seq = 1
	}
	return fmt.Sprintf("job-%03d.log", seq)
}

// JobSpec describes a queued or hot-swapped job to run on an acquired Colab VM.
type JobSpec struct {
	ID                 string   `json:"id"`
	Name               string   `json:"name,omitempty"`
	Cmd                string   `json:"cmd"`
	Setup              string   `json:"setup,omitempty"`
	NoSetup            bool     `json:"no_setup,omitempty"`
	RerunSetup         bool     `json:"rerun_setup,omitempty"`
	LocalDir           string   `json:"local_dir,omitempty"`
	GitRepo            string   `json:"git_repo,omitempty"`
	GitRef             string   `json:"git_ref,omitempty"`
	GitCommit          string   `json:"git_commit,omitempty"`
	ArchivePath        string   `json:"archive_path,omitempty"`
	Excludes           []string `json:"excludes,omitempty"`
	NoDriveSync        *bool    `json:"no_drive_sync,omitempty"`
	RetryNonZero       *bool    `json:"retry_nonzero,omitempty"`
	ContinueOnError    *bool    `json:"continue_on_error,omitempty"`
	MinVRAMGB          float64  `json:"min_vram_gb,omitempty"`
	GPU                string   `json:"gpu,omitempty"`
	IdleTimeoutSec     *int     `json:"idle_timeout_sec,omitempty"`
	AllowLongIdle      bool     `json:"allow_long_idle,omitempty"`
	PreAcquireAfterSec *int     `json:"pre_acquire_after_sec,omitempty"`
	PreAcquireCutover  string   `json:"pre_acquire_cutover,omitempty"`
	RotateGraceSec     *int     `json:"rotate_grace_sec,omitempty"`
	CreatedAt          string   `json:"created_at"`
}

// QueueState persists the sequential job queue for a session in queue.json.
type QueueState struct {
	Jobs        []JobSpec `json:"jobs"`
	Paused      bool      `json:"paused,omitempty"`
	PauseReason string    `json:"pause_reason,omitempty"`
	UpdatedAt   string    `json:"updated_at,omitempty"`
}

// ControlAction identifies an interactive command sent to a live watchdog.
type ControlAction string

const (
	ActionSubmit      ControlAction = "submit"
	ActionReplace     ControlAction = "replace"
	ActionCancel      ControlAction = "cancel"
	ActionRotate      ControlAction = "rotate"
	ActionHold        ControlAction = "hold"
	ActionResumeQueue ControlAction = "resume_queue"
	ActionWake        ControlAction = "wake"
)

// ControlCommand is an atomic request dropped into commands/ for the single live watchdog.
type ControlCommand struct {
	ID                 string        `json:"id"`
	Action             ControlAction `json:"action"`
	Job                *JobSpec      `json:"job,omitempty"`
	NoSync             bool          `json:"no_sync,omitempty"`
	Force              bool          `json:"force,omitempty"`
	GraceSec           int           `json:"grace_sec,omitempty"`
	ClearQueue         bool          `json:"clear_queue,omitempty"`
	AdvanceNext        bool          `json:"advance_next,omitempty"`
	IdleTimeoutSec     *int          `json:"idle_timeout_sec,omitempty"`
	AllowLongIdle      bool          `json:"allow_long_idle,omitempty"`
	PreAcquireAfterSec *int          `json:"pre_acquire_after_sec,omitempty"`
	PreAcquireCutover  string        `json:"pre_acquire_cutover,omitempty"`
	RotateGraceSec     *int          `json:"rotate_grace_sec,omitempty"`
	CreatedAt          string        `json:"created_at"`
	FileName           string        `json:"-"` // populated by ListCommands
}

// ControlAck is written by the watchdog to acks/<id>.json after handling a ControlCommand.
type ControlAck struct {
	ID        string `json:"id"`
	OK        bool   `json:"ok"`
	Message   string `json:"message,omitempty"`
	Error     string `json:"error,omitempty"`
	JobID     string `json:"job_id,omitempty"`
	RunID     string `json:"run_id,omitempty"`
	VMState   string `json:"vm_state,omitempty"`
	CreatedAt string `json:"created_at"`
}

// StageJobArchivePath ensures jobs/ exists and returns the staged archive path for a job ID.
func (s *SessionStore) StageJobArchivePath(jobID string) (string, error) {
	if err := os.MkdirAll(s.JobsDir, 0o755); err != nil {
		return "", fmt.Errorf("create jobs dir: %w", err)
	}
	return filepath.Join(s.JobsDir, jobID+".tar.gz"), nil
}

// withQueueLock acquires an exclusive cross-platform lockfile around queue.json mutations.
func (s *SessionStore) withQueueLock(fn func() error) error {
	deadline := time.Now().Add(10 * time.Second)
	for {
		f, err := os.OpenFile(s.QueueLockPath, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
		if err == nil {
			_, _ = fmt.Fprintf(f, "%d\n%s\n", os.Getpid(), time.Now().UTC().Format(time.RFC3339))
			_ = f.Close()
			defer func() { _ = os.Remove(s.QueueLockPath) }()
			return fn()
		}
		if !os.IsExist(err) {
			return fmt.Errorf("acquire queue lock: %w", err)
		}
		// Check for stale lock from a dead process or >30s old.
		if isStaleLock(s.QueueLockPath) {
			_ = os.Remove(s.QueueLockPath)
			continue
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("timed out waiting for queue lock %s", s.QueueLockPath)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func isStaleLock(path string) bool {
	fi, err := os.Stat(path)
	if err != nil {
		return false
	}
	if time.Since(fi.ModTime()) > 30*time.Second {
		return true
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return false
	}
	lines := strings.Split(strings.TrimSpace(string(b)), "\n")
	if len(lines) > 0 {
		if pid, err := strconv.Atoi(strings.TrimSpace(lines[0])); err == nil && pid > 0 {
			if !processAlive(pid) {
				return true
			}
		}
	}
	return false
}

// LoadQueue reads queue.json without mutating disk if absent.
func (s *SessionStore) LoadQueue() (*QueueState, error) {
	data, err := os.ReadFile(s.QueuePath)
	if err != nil {
		if os.IsNotExist(err) {
			return &QueueState{}, nil
		}
		return nil, err
	}
	var q QueueState
	if err := json.Unmarshal(data, &q); err != nil {
		return nil, err
	}
	return &q, nil
}

func (s *SessionStore) saveQueueLocked(q *QueueState) error {
	q.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	return atomicWriteJSON(s.QueuePath, q)
}

// EnqueueJob appends a job to queue.json safely under lock.
func (s *SessionStore) EnqueueJob(job JobSpec) (*QueueState, error) {
	if job.ID == "" {
		job.ID = "q-" + NewRunID()[:8]
	}
	if job.CreatedAt == "" {
		job.CreatedAt = time.Now().UTC().Format(time.RFC3339)
	}
	var out *QueueState
	err := s.withQueueLock(func() error {
		q, err := s.LoadQueue()
		if err != nil {
			return err
		}
		q.Jobs = append(q.Jobs, job)
		if err := s.saveQueueLocked(q); err != nil {
			return err
		}
		out = q
		return nil
	})
	return out, err
}

// PopNextJob pops the first pending job if the queue is not paused and non-empty.
func (s *SessionStore) PopNextJob() (*JobSpec, *QueueState, error) {
	var popped *JobSpec
	var out *QueueState
	err := s.withQueueLock(func() error {
		q, err := s.LoadQueue()
		if err != nil {
			return err
		}
		out = q
		if q.Paused || len(q.Jobs) == 0 {
			return nil
		}
		j := q.Jobs[0]
		popped = &j
		q.Jobs = q.Jobs[1:]
		if err := s.saveQueueLocked(q); err != nil {
			return err
		}
		out = q
		return nil
	})
	return popped, out, err
}

// RemoveQueuedJob removes a queued job by ID and deletes its staged archive if any.
func (s *SessionStore) RemoveQueuedJob(jobID string) (*JobSpec, *QueueState, error) {
	var removed *JobSpec
	var out *QueueState
	err := s.withQueueLock(func() error {
		q, err := s.LoadQueue()
		if err != nil {
			return err
		}
		idx := -1
		for i := range q.Jobs {
			if q.Jobs[i].ID == jobID {
				idx = i
				break
			}
		}
		if idx < 0 {
			return fmt.Errorf("queued job %q not found", jobID)
		}
		j := q.Jobs[idx]
		removed = &j
		q.Jobs = append(q.Jobs[:idx], q.Jobs[idx+1:]...)
		if err := s.saveQueueLocked(q); err != nil {
			return err
		}
		out = q
		return nil
	})
	if err == nil && removed != nil && removed.ArchivePath != "" {
		_ = os.Remove(removed.ArchivePath)
	}
	return removed, out, err
}

// ClearQueue removes all pending jobs and cleans up their staged archives.
func (s *SessionStore) ClearQueue() (int, error) {
	var archives []string
	var removed int
	err := s.withQueueLock(func() error {
		q, err := s.LoadQueue()
		if err != nil {
			return err
		}
		removed = len(q.Jobs)
		for _, j := range q.Jobs {
			if j.ArchivePath != "" {
				archives = append(archives, j.ArchivePath)
			}
		}
		q.Jobs = nil
		q.Paused = false
		q.PauseReason = ""
		if removed == 0 && !fileExists(s.QueuePath) {
			return nil
		}
		return s.saveQueueLocked(q)
	})
	for _, p := range archives {
		_ = os.Remove(p)
	}
	return removed, err
}

// SetQueuePaused updates the paused flag and reason on queue.json.
func (s *SessionStore) SetQueuePaused(paused bool, reason string) (*QueueState, error) {
	var out *QueueState
	err := s.withQueueLock(func() error {
		q, err := s.LoadQueue()
		if err != nil {
			return err
		}
		q.Paused = paused
		if paused {
			q.PauseReason = reason
		} else {
			q.PauseReason = ""
		}
		if err := s.saveQueueLocked(q); err != nil {
			return err
		}
		out = q
		return nil
	})
	return out, err
}

// WriteCommand atomically writes a ControlCommand into commands/ for the watchdog.
func (s *SessionStore) WriteCommand(cmd *ControlCommand) error {
	if cmd.ID == "" {
		cmd.ID = NewRunID()
	}
	if cmd.CreatedAt == "" {
		cmd.CreatedAt = time.Now().UTC().Format(time.RFC3339)
	}
	if err := os.MkdirAll(s.CommandsDir, 0o755); err != nil {
		return fmt.Errorf("create commands dir: %w", err)
	}
	fname := fmt.Sprintf("%020d-%s.json", time.Now().UnixNano(), cmd.ID)
	cmd.FileName = fname
	return atomicWriteJSON(filepath.Join(s.CommandsDir, fname), cmd)
}

// ListCommands returns all pending control commands in FIFO order. Non-mutating if commands/ does not exist.
func (s *SessionStore) ListCommands() ([]*ControlCommand, error) {
	entries, err := os.ReadDir(s.CommandsDir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	var names []string
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".json") {
			continue
		}
		names = append(names, e.Name())
	}
	sort.Strings(names)
	var cmds []*ControlCommand
	for _, name := range names {
		p := filepath.Join(s.CommandsDir, name)
		b, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		var cmd ControlCommand
		if err := json.Unmarshal(b, &cmd); err != nil {
			// Corrupt/partial file: drop it so it doesn't wedge the queue.
			_ = os.Remove(p)
			continue
		}
		cmd.FileName = name
		cmds = append(cmds, &cmd)
	}
	return cmds, nil
}

// DeleteCommand removes a processed control command file.
func (s *SessionStore) DeleteCommand(fileName string) {
	if fileName == "" {
		return
	}
	_ = os.Remove(filepath.Join(s.CommandsDir, fileName))
}

// WriteAck atomically writes a ControlAck into acks/<id>.json.
func (s *SessionStore) WriteAck(ack *ControlAck) error {
	if ack.CreatedAt == "" {
		ack.CreatedAt = time.Now().UTC().Format(time.RFC3339)
	}
	if err := os.MkdirAll(s.AcksDir, 0o755); err != nil {
		return fmt.Errorf("create acks dir: %w", err)
	}
	return atomicWriteJSON(filepath.Join(s.AcksDir, ack.ID+".json"), ack)
}

// ReadAck reads acks/<id>.json if it exists.
func (s *SessionStore) ReadAck(cmdID string) (*ControlAck, bool, error) {
	p := filepath.Join(s.AcksDir, cmdID+".json")
	b, err := os.ReadFile(p)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, false, nil
		}
		return nil, false, err
	}
	var ack ControlAck
	if err := json.Unmarshal(b, &ack); err != nil {
		return nil, false, err
	}
	return &ack, true, nil
}

// DeleteAck removes acks/<id>.json.
func (s *SessionStore) DeleteAck(cmdID string) {
	if cmdID == "" {
		return
	}
	_ = os.Remove(filepath.Join(s.AcksDir, cmdID+".json"))
}

// CleanupStaleAcks removes old ack files to keep state dir tidy.
func (s *SessionStore) CleanupStaleAcks(maxAge time.Duration) {
	entries, err := os.ReadDir(s.AcksDir)
	if err != nil {
		return
	}
	cutoff := time.Now().Add(-maxAge)
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		if fi, err := e.Info(); err == nil && fi.ModTime().Before(cutoff) {
			_ = os.Remove(filepath.Join(s.AcksDir, e.Name()))
		}
	}
}
