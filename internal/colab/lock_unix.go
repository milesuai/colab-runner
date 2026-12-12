//go:build !windows

package colab

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"syscall"
	"time"
)

// ErrExecLockBusy is returned when another local colab-runner process holds the
// per-session Jupyter kernel exec lock longer than the caller's wait timeout.
var ErrExecLockBusy = errors.New("another local colab-runner process is currently using the session kernel")

// AcquireSessionExecLock acquires an exclusive advisory flock on lockPath so
// concurrent local colab-runner invocations (watchdog + status/logs/sync) never
// collide on Google Colab's single Jupyter kernel websocket channel.
func AcquireSessionExecLock(ctx context.Context, lockPath string, wait time.Duration) (func(), error) {
	if lockPath == "" {
		return func() {}, nil
	}
	if err := os.MkdirAll(filepath.Dir(lockPath), 0o755); err != nil {
		return nil, fmt.Errorf("create exec lock dir: %w", err)
	}
	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return nil, fmt.Errorf("open exec lock: %w", err)
	}

	var deadline time.Time
	if wait > 0 {
		deadline = time.Now().Add(wait)
	}
	for {
		err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
		if err == nil {
			// Record holder PID/timestamp for debugging (best-effort; never unlink flock file).
			_ = f.Truncate(0)
			_, _ = f.Seek(0, 0)
			_, _ = fmt.Fprintf(f, "%d\n%s\n", os.Getpid(), time.Now().UTC().Format(time.RFC3339))
			return func() {
				_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
				_ = f.Close()
			}, nil
		}
		if !errors.Is(err, syscall.EWOULDBLOCK) && !errors.Is(err, syscall.EAGAIN) {
			_ = f.Close()
			return nil, fmt.Errorf("flock %s: %w", lockPath, err)
		}
		if !deadline.IsZero() && time.Now().After(deadline) {
			_ = f.Close()
			return nil, ErrExecLockBusy
		}
		select {
		case <-ctx.Done():
			_ = f.Close()
			return nil, ctx.Err()
		case <-time.After(50 * time.Millisecond):
		}
	}
}

// IsLockHeld reports whether lockPath exists on disk and its advisory flock is currently
// held by a live process (kernel-verified; immune to PID reuse after crashes/reboots).
func IsLockHeld(lockPath string) (exists bool, held bool) {
	if lockPath == "" {
		return false, false
	}
	f, err := os.OpenFile(lockPath, os.O_RDWR, 0o600)
	if err != nil {
		if os.IsNotExist(err) {
			return false, false
		}
		return true, false
	}
	defer f.Close()
	err = syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
	if err == nil {
		_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
		return true, false
	}
	if errors.Is(err, syscall.EWOULDBLOCK) || errors.Is(err, syscall.EAGAIN) {
		return true, true
	}
	return true, false
}
