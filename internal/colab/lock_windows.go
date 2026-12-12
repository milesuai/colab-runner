//go:build windows

package colab

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"
)

// ErrExecLockBusy is returned when another local colab-runner process holds the
// per-session Jupyter kernel exec lock longer than the caller's wait timeout.
var ErrExecLockBusy = errors.New("another local colab-runner process is currently using the session kernel")

// AcquireSessionExecLock acquires an exclusive per-session lockfile on Windows.
func AcquireSessionExecLock(ctx context.Context, lockPath string, wait time.Duration) (func(), error) {
	if lockPath == "" {
		return func() {}, nil
	}
	if err := os.MkdirAll(filepath.Dir(lockPath), 0o755); err != nil {
		return nil, fmt.Errorf("create exec lock dir: %w", err)
	}
	var deadline time.Time
	if wait > 0 {
		deadline = time.Now().Add(wait)
	}
	for {
		f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
		if err == nil {
			_, _ = fmt.Fprintf(f, "%d\n%s\n", os.Getpid(), time.Now().UTC().Format(time.RFC3339))
			_ = f.Close()
			return func() {
				_ = os.Remove(lockPath)
			}, nil
		}
		if !os.IsExist(err) {
			return nil, fmt.Errorf("create exec lock: %w", err)
		}
		if fi, statErr := os.Stat(lockPath); statErr == nil && time.Since(fi.ModTime()) > 12*time.Minute {
			_ = os.Remove(lockPath)
			continue
		}
		if !deadline.IsZero() && time.Now().After(deadline) {
			return nil, ErrExecLockBusy
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(50 * time.Millisecond):
		}
	}
}

// IsLockHeld reports whether lockPath currently exists on Windows.
func IsLockHeld(lockPath string) (exists bool, held bool) {
	if lockPath == "" {
		return false, false
	}
	if _, err := os.Stat(lockPath); err != nil {
		return false, false
	}
	return true, true
}
