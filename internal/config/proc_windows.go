//go:build windows

package config

import (
	"errors"
	"os"
	"syscall"
)

// ErrWatchdogAlreadyRunning is returned when another live watchdog already owns the session lock.
var ErrWatchdogAlreadyRunning = errors.New("watchdog already running")

const (
	processQueryLimitedInfo = 0x1000
	stillActive             = 259
)

func processAlive(pid int) bool {
	h, err := syscall.OpenProcess(processQueryLimitedInfo, false, uint32(pid))
	if err != nil {
		return false
	}
	defer func() { _ = syscall.CloseHandle(h) }()
	var code uint32
	if err := syscall.GetExitCodeProcess(h, &code); err != nil {
		return false
	}
	return code == stillActive
}

// TerminateProcess terminates pid on Windows.
func TerminateProcess(pid int) error {
	p, err := os.FindProcess(pid)
	if err != nil {
		return err
	}
	return p.Kill()
}

// WakeProcess is a no-op on Windows; the watchdog polls control files every second.
func WakeProcess(pid int) error {
	return nil
}

func acquireLifetimeLock(_ string, _ int) (func(), error) {
	return func() {}, nil
}

func inspectLifetimeLock(_ string) (exists bool, held bool, pid int) {
	return false, false, 0
}
