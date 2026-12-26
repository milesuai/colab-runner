package colab

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/milesuai/colab-runner/internal/config"
)

// CmdResult holds captured stdout/stderr and exit code from a subprocess.
type CmdResult struct {
	ExitCode int
	Stdout   string
	Stderr   string
	Err      error
}

func (r CmdResult) OK() bool {
	return r.ExitCode == 0 && r.Err == nil
}

// Client abstracts all interactions with `colab` CLI and local `rclone` for clean testing.
type Client interface {
	NewSession(ctx context.Context, session, gpu, tpu string, highMem bool) CmdResult
	StopSession(ctx context.Context, session string) CmdResult
	StatusRaw(ctx context.Context, session string) CmdResult
	SessionsRaw(ctx context.Context) CmdResult
	UsageRaw(ctx context.Context) CmdResult
	SessionExists(ctx context.Context, session string) (exists bool, uncertain bool)
	Upload(ctx context.Context, session, localPath, remotePath string) CmdResult
	ExecPython(ctx context.Context, session, code string, kernelTimeoutSec int) CmdResult
	SSHInteractive(session, sshKey, remoteCmd string) error
	RcloneSeedLocal(ctx context.Context, localDir, remote, rcloneConfig string, excludes []string) CmdResult
	RcloneCopyFile(ctx context.Context, localFile, remoteFile, rcloneConfig string) CmdResult
	RclonePull(ctx context.Context, remote, destDir, rcloneConfig string, includeMeta bool) error
	RcloneList(ctx context.Context, remote, rcloneConfig string) CmdResult
}

// KernelRestarter is optionally implemented by Clients that can restart a wedged
// Colab Jupyter kernel (`colab restart-kernel -s <session>`) without stopping the VM
// or disturbing detached/tmux background processes.
type KernelRestarter interface {
	RestartKernel(ctx context.Context, session string) CmdResult
}

// LockFileClientFactory is optionally implemented by Clients that support binding
// per-VM exec serialization locks to an explicit lock file path (used so a standby VM
// never contends with the live primary VM's exec.lock).
type LockFileClientFactory interface {
	WithLockFile(lockFile string) Client
}

// ExecClient invokes the real `colab` and `rclone` binaries on PATH.
type ExecClient struct {
	RequestTimeout int
	AssignRetries  int
	RetryBackoff   int
	StateRoot      string        // per-session lock directory root (default ~/.local/state/colab-runner; empty disables locking)
	LockSession    string        // optional logical session dir name for exec.lock (defaults to the target colab session)
	LockFile       string        // optional explicit exec lock path (overrides StateRoot/LockSession/exec.lock)
	LockWait       time.Duration // max time to wait for per-session exec.lock before returning ErrExecLockBusy
	Account        AccountConfig // optional Colab account credential & sessions.json isolation
}

// WithAccount returns a shallow copy of ExecClient bound to the given Colab account profile.
func (c *ExecClient) WithAccount(acct AccountConfig) *ExecClient {
	cp := *c
	cp.Account = acct
	return &cp
}

// WithLockFile returns a shallow copy of ExecClient whose exec/restart-kernel lock uses lockFile.
func (c *ExecClient) WithLockFile(lockFile string) Client {
	cp := *c
	cp.LockFile = lockFile
	return &cp
}

// ForAccount implements AccountClientFactory.
func (c *ExecClient) ForAccount(acct AccountConfig) Client {
	return c.WithAccount(acct)
}

func NewExecClient() *ExecClient {
	return &ExecClient{
		RequestTimeout: 60,
		// Single-shot per `colab new` call by default: Colab takes ~30s per 503 POST,
		// so internal retries (2 -> 3 POSTs = ~108s/GPU) multiply dead time when
		// colab-runner's own acquireVM loop already rotates GPUs and retries cleanly.
		// Users can still override via COLAB_CLI_ASSIGN_RETRIES env var.
		AssignRetries: 0,
		RetryBackoff:  5,
		StateRoot:     config.DefaultStateRoot(),
		LockWait:      45 * time.Second,
	}
}

// IsLocalNetworkError reports whether a command failed because the LOCAL machine
// lost DNS or internet connectivity rather than because the remote Colab VM died.
func IsLocalNetworkError(res CmdResult, extraErr error) bool {
	if errors.Is(res.Err, ErrExecLockBusy) || errors.Is(extraErr, ErrExecLockBusy) {
		return false
	}
	var parts []string
	if res.Stdout != "" {
		parts = append(parts, res.Stdout)
	}
	if res.Stderr != "" {
		parts = append(parts, res.Stderr)
	}
	if res.Err != nil {
		parts = append(parts, res.Err.Error())
	}
	if extraErr != nil {
		parts = append(parts, extraErr.Error())
	}
	lower := strings.ToLower(strings.Join(parts, " "))
	for _, marker := range []string{
		"nodename nor servname provided",
		"temporary failure in name resolution",
		"failed to resolve",
		"nameresolutionerror",
		"name or service not known",
		"no address associated with hostname",
		"network is unreachable",
		"network is down",
		"no route to host",
		"can't assign requested address",
		"no such host",
		"gaierror",
		"newconnectionerror",
		"failed to establish a new connection",
		"dns lookup failed",
		"getaddrinfo failed",
	} {
		if strings.Contains(lower, marker) {
			return true
		}
	}
	return false
}

var reColabSessionNotFound = regexp.MustCompile(`session\s+['"][^'"]+['"]\s+not found`)

// IsDefinitiveSessionLost reports whether `colab` CLI output explicitly states the session
// no longer exists (without falsely matching Python tracebacks like requests/sessions.py
// or unrelated "marker not found" parse errors).
func IsDefinitiveSessionLost(combined string) bool {
	lower := strings.ToLower(combined)
	return strings.Contains(lower, "appears to be lost") ||
		strings.Contains(lower, "no active session") ||
		reColabSessionNotFound.MatchString(lower)
}

// IsExecTimeoutError reports whether a `colab exec` call hit its local process/kernel
// deadline (distinct from parent context cancellation). Used by detached op launchers
// to recover quickly from upstream `colab exec` prelude hangs without making interactive
// `status`/`logs` probes retry for minutes.
func IsExecTimeoutError(res CmdResult, extraErr error) bool {
	if errors.Is(res.Err, context.Canceled) || errors.Is(extraErr, context.Canceled) {
		return false
	}
	if errors.Is(res.Err, context.DeadlineExceeded) || errors.Is(extraErr, context.DeadlineExceeded) {
		return true
	}
	var parts []string
	if res.Stderr != "" {
		parts = append(parts, res.Stderr)
	}
	if res.Err != nil {
		parts = append(parts, res.Err.Error())
	}
	if extraErr != nil {
		parts = append(parts, extraErr.Error())
	}
	lower := strings.ToLower(strings.Join(parts, " "))
	return strings.Contains(lower, "command timed out") || strings.Contains(lower, "context deadline exceeded")
}

// IsTransientExecError reports whether a `colab exec` failure looks like a transient
// websocket drop, kernel contention, or read timeout that is safe to retry for read-only/idempotent calls.
func IsTransientExecError(res CmdResult, extraErr error) bool {
	if errors.Is(res.Err, ErrExecLockBusy) || errors.Is(extraErr, ErrExecLockBusy) {
		return false
	}
	if errors.Is(res.Err, context.Canceled) || errors.Is(extraErr, context.Canceled) {
		return false
	}
	if IsLocalNetworkError(res, extraErr) {
		return true
	}
	if !res.OK() && IsDefinitiveSessionLost(res.Stdout+" "+res.Stderr) {
		return false
	}
	var parts []string
	if res.Stdout != "" {
		parts = append(parts, res.Stdout)
	}
	if res.Stderr != "" {
		parts = append(parts, res.Stderr)
	}
	if res.Err != nil {
		parts = append(parts, res.Err.Error())
	}
	// Missing-marker parse errors from non-zero `colab exec` exits are just a symptom of empty stdout,
	// not evidence of a transient drop; only inspect extraErr marker errors when the command exited 0.
	if extraErr != nil {
		eStr := extraErr.Error()
		if res.OK() || !strings.Contains(strings.ToLower(eStr), "marker not found") {
			parts = append(parts, eStr)
		}
	}
	lower := strings.ToLower(strings.Join(parts, " "))
	for _, marker := range []string{
		"connection was lost",
		"read timed out",
		"readtimeout",
		"connection reset",
		"broken pipe",
		"unexpected eof",
		"websocket",
		"probe marker not found",
		"stop status marker not found",
		"bootstrap status marker not found",
		"log list marker not found",
		"gpu info marker not found",
	} {
		if strings.Contains(lower, marker) {
			return true
		}
	}
	return false
}

func (c *ExecClient) env() []string {
	env := os.Environ()
	addDefault := func(k, v string) {
		if _, ok := os.LookupEnv(k); !ok {
			env = append(env, k+"="+v)
		}
	}
	addDefault("COLAB_CLI_REQUEST_TIMEOUT", fmt.Sprintf("%d", c.RequestTimeout))
	addDefault("COLAB_CLI_ASSIGN_RETRIES", fmt.Sprintf("%d", c.AssignRetries))
	addDefault("COLAB_CLI_RETRY_BACKOFF", fmt.Sprintf("%d", c.RetryBackoff))
	return env
}

func (c *ExecClient) envForColab() []string {
	base := c.env()
	if strings.EqualFold(c.Account.AuthProvider, config.AuthProviderADC) && strings.TrimSpace(c.Account.CredentialsFile) != "" {
		filtered := make([]string, 0, len(base)+1)
		for _, kv := range base {
			if strings.HasPrefix(kv, "GOOGLE_APPLICATION_CREDENTIALS=") {
				continue
			}
			filtered = append(filtered, kv)
		}
		filtered = append(filtered, "GOOGLE_APPLICATION_CREDENTIALS="+config.ExpandPath(c.Account.CredentialsFile))
		return filtered
	}
	return base
}

func (c *ExecClient) colabArgs(subArgs ...string) []string {
	var prefix []string
	if strings.EqualFold(c.Account.AuthProvider, config.AuthProviderADC) && strings.TrimSpace(c.Account.CredentialsFile) != "" {
		prefix = append(prefix, "--auth", "adc")
	}
	if sf := config.ExpandPath(strings.TrimSpace(c.Account.SessionsFile)); sf != "" {
		_ = os.MkdirAll(filepath.Dir(sf), 0o700)
		prefix = append(prefix, "--config", sf)
	}
	if len(prefix) == 0 {
		return subArgs
	}
	return append(prefix, subArgs...)
}

func (c *ExecClient) runWithEnv(ctx context.Context, timeout time.Duration, env []string, stdin string, name string, args ...string) CmdResult {
	rctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	cmd := exec.CommandContext(rctx, name, args...)
	cmd.Env = env
	if stdin != "" {
		cmd.Stdin = strings.NewReader(stdin)
	}
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	err := cmd.Run()
	if err != nil && errors.Is(rctx.Err(), context.DeadlineExceeded) && ctx.Err() == nil {
		err = fmt.Errorf("command timed out after %s: %w", timeout, context.DeadlineExceeded)
	}
	res := CmdResult{
		Stdout: stdout.String(),
		Stderr: stderr.String(),
		Err:    err,
	}
	if err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) && !errors.Is(err, context.DeadlineExceeded) {
			res.ExitCode = exitErr.ExitCode()
		} else {
			res.ExitCode = -1
		}
	}
	return res
}

func (c *ExecClient) run(ctx context.Context, timeout time.Duration, stdin string, name string, args ...string) CmdResult {
	return c.runWithEnv(ctx, timeout, c.env(), stdin, name, args...)
}

func (c *ExecClient) runColab(ctx context.Context, timeout time.Duration, stdin string, subArgs ...string) CmdResult {
	return c.runWithEnv(ctx, timeout, c.envForColab(), stdin, "colab", c.colabArgs(subArgs...)...)
}

func (c *ExecClient) NewSession(ctx context.Context, session, gpu, tpu string, highMem bool) CmdResult {
	args := []string{"new", "-s", session}
	if gpu != "" {
		args = append(args, "--gpu", gpu)
	}
	if tpu != "" {
		args = append(args, "--tpu", tpu)
	}
	if highMem {
		args = append(args, "--high-mem")
	}
	return c.runColab(ctx, 2*time.Minute, "", args...)
}

func (c *ExecClient) StopSession(ctx context.Context, session string) CmdResult {
	return c.runColab(ctx, 60*time.Second, "", "stop", "-s", session)
}

func (c *ExecClient) StatusRaw(ctx context.Context, session string) CmdResult {
	return c.runColab(ctx, 30*time.Second, "", "status", "-s", session)
}

func (c *ExecClient) SessionsRaw(ctx context.Context) CmdResult {
	return c.runColab(ctx, 30*time.Second, "", "sessions")
}

func (c *ExecClient) UsageRaw(ctx context.Context) CmdResult {
	return c.runColab(ctx, 30*time.Second, "", "usage")
}

func (c *ExecClient) WhoamiRaw(ctx context.Context) CmdResult {
	return c.runColab(ctx, 30*time.Second, "", "whoami")
}

func (c *ExecClient) SessionExists(ctx context.Context, session string) (bool, bool) {
	res := c.StatusRaw(ctx, session)
	combined := res.Stdout + "\n" + res.Stderr
	marker := "[" + session + "]"
	if strings.Contains(combined, marker) {
		return true, false
	}
	if IsLocalNetworkError(res, nil) {
		return false, true
	}
	if res.OK() || IsDefinitiveSessionLost(combined) {
		return false, false
	}
	return false, true
}

func (c *ExecClient) Upload(ctx context.Context, session, localPath, remotePath string) CmdResult {
	return c.runColab(ctx, 2*time.Minute, "", "upload", "-s", session, localPath, remotePath)
}

func (c *ExecClient) resolveExecLockPath(session string) string {
	if strings.TrimSpace(c.LockFile) != "" {
		return c.LockFile
	}
	lockSess := c.LockSession
	if lockSess == "" {
		lockSess = session
	}
	if c.StateRoot != "" && lockSess != "" {
		return filepath.Join(c.StateRoot, lockSess, "exec.lock")
	}
	return ""
}

func (c *ExecClient) ExecPython(ctx context.Context, session, code string, kernelTimeoutSec int) CmdResult {
	if lockPath := c.resolveExecLockPath(session); lockPath != "" {
		wait := c.LockWait
		if wait <= 0 {
			wait = 45 * time.Second
		}
		release, err := AcquireSessionExecLock(ctx, lockPath, wait)
		if err != nil {
			return CmdResult{ExitCode: -1, Stderr: err.Error(), Err: err}
		}
		defer release()
	}
	procTimeout := time.Duration(kernelTimeoutSec+30) * time.Second
	if kernelTimeoutSec == 0 {
		procTimeout = 30 * time.Minute
	}
	return c.runColab(ctx, procTimeout, code, "exec", "-s", session, "--timeout", fmt.Sprintf("%d", kernelTimeoutSec))
}

func (c *ExecClient) RestartKernel(ctx context.Context, session string) CmdResult {
	if lockPath := c.resolveExecLockPath(session); lockPath != "" {
		wait := c.LockWait
		if wait <= 0 {
			wait = 45 * time.Second
		}
		release, err := AcquireSessionExecLock(ctx, lockPath, wait)
		if err != nil {
			return CmdResult{ExitCode: -1, Stderr: err.Error(), Err: err}
		}
		defer release()
	}
	return c.runColab(ctx, 45*time.Second, "", "restart-kernel", "-s", session)
}

func (c *ExecClient) SSHInteractive(session, sshKey, remoteCmd string) error {
	args := []string{"ssh", "-s", session, "-i", sshKey}
	if remoteCmd != "" {
		args = append(args, "--", "bash", "-lc", remoteCmd)
	}
	cmd := exec.Command("colab", c.colabArgs(args...)...)
	cmd.Env = c.envForColab()
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

func (c *ExecClient) RcloneSeedLocal(ctx context.Context, localDir, remote, rcloneConfig string, excludes []string) CmdResult {
	args := []string{
		"copy",
		"--config", rcloneConfig,
		localDir, remote,
		"--drive-chunk-size", "128M",
		"--transfers", "8",
		"--checkers", "16",
		"--fast-list",
	}
	for _, pat := range excludes {
		args = append(args, "--exclude", pat)
	}
	return c.run(ctx, 30*time.Minute, "", "rclone", args...)
}

func (c *ExecClient) RcloneCopyFile(ctx context.Context, localFile, remoteFile, rcloneConfig string) CmdResult {
	return c.run(ctx, 15*time.Minute, "", "rclone",
		"copyto",
		"--config", rcloneConfig,
		localFile, remoteFile,
		"--drive-chunk-size", "128M",
	)
}

func (c *ExecClient) RclonePull(ctx context.Context, remote, destDir, rcloneConfig string, includeMeta bool) error {
	args := []string{
		"copy",
		"--config", rcloneConfig,
		remote, destDir,
		"--transfers", "16",
		"--checkers", "16",
		"--fast-list",
		"--multi-thread-streams", "4",
		"--buffer-size", "64M",
		"--stats", "5s",
		"--stats-one-line",
		"-v",
	}
	if !includeMeta {
		args = append(args, "--exclude", ".colab-runner/**")
	}
	cmd := exec.CommandContext(ctx, "rclone", args...)
	cmd.Env = c.env()
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

func (c *ExecClient) RcloneList(ctx context.Context, remote, rcloneConfig string) CmdResult {
	return c.run(ctx, 2*time.Minute, "", "rclone",
		"lsl",
		"--config", rcloneConfig,
		remote,
		"--fast-list",
	)
}
