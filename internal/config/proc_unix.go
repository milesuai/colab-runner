//go:build !windows

package config

import "syscall"

func processAlive(pid int) bool {
	err := syscall.Kill(pid, 0)
	return err == nil || err == syscall.EPERM
}

// TerminateProcess sends a graceful termination signal to pid.
func TerminateProcess(pid int) error {
	return syscall.Kill(pid, syscall.SIGTERM)
}

// WakeProcess nudges a live watchdog process to immediately check its control queue.
func WakeProcess(pid int) error {
	return syscall.Kill(pid, syscall.SIGUSR1)
}
