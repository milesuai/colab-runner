//go:build !windows

package config

import (
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
	"syscall"
	"time"
)

// ErrWatchdogAlreadyRunning is returned when another live watchdog already owns the session lock.
var ErrWatchdogAlreadyRunning = errors.New("watchdog already running")

func processAlive(pid int) bool {
	if pid <= 0 {
		return false
	}
	err := syscall.Kill(pid, 0)
	return err == nil || err == syscall.EPERM
}

// TerminateProcess sends a graceful termination signal to pid.
func TerminateProcess(pid int) error {
	if pid <= 0 {
		return nil
	}
	return syscall.Kill(pid, syscall.SIGTERM)
}

// WakeProcess nudges a live watchdog process to immediately check its control queue.
func WakeProcess(pid int) error {
	if pid <= 0 {
		return nil
	}
	return syscall.Kill(pid, syscall.SIGUSR1)
}

func acquireLifetimeLock(lockPath string, pid int) (func(), error) {
	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return nil, err
	}
	// Retry briefly (~250ms) so a concurrent liveness probe (inspectLifetimeLock) holding
	// a microsecond shared lock can never cause a starting watchdog to falsely fail.
	deadline := time.Now().Add(250 * time.Millisecond)
	for {
		err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
		if err == nil {
			break
		}
		if !errors.Is(err, syscall.EWOULDBLOCK) && !errors.Is(err, syscall.EAGAIN) {
			_ = f.Close()
			return nil, err
		}
		if time.Now().After(deadline) {
			_ = f.Close()
			return nil, ErrWatchdogAlreadyRunning
		}
		time.Sleep(10 * time.Millisecond)
	}
	_ = f.Truncate(0)
	_, _ = f.Seek(0, 0)
	_, _ = fmt.Fprintf(f, "%d\n", pid)
	return func() {
		_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
		_ = f.Close()
	}, nil
}

// inspectLifetimeLock checks whether lockPath exists and its advisory flock is held by a live process.
// Uses LOCK_SH|LOCK_NB so concurrent liveness readers never contend with each other while still
// detecting any live watchdog holding LOCK_EX.
func inspectLifetimeLock(lockPath string) (exists bool, held bool, pid int) {
	f, err := os.OpenFile(lockPath, os.O_RDWR, 0o600)
	if err != nil {
		if os.IsNotExist(err) {
			return false, false, 0
		}
		return true, false, 0
	}
	defer f.Close()
	err = syscall.Flock(int(f.Fd()), syscall.LOCK_SH|syscall.LOCK_NB)
	if err == nil {
		_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
		return true, false, 0
	}
	if errors.Is(err, syscall.EWOULDBLOCK) || errors.Is(err, syscall.EAGAIN) {
		if data, rErr := os.ReadFile(lockPath); rErr == nil {
			if p, pErr := strconv.Atoi(strings.TrimSpace(string(data))); pErr == nil && p > 0 {
				pid = p
			}
		}
		return true, true, pid
	}
	return true, false, 0
}
