//go:build !darwin

package main

import "fmt"

func startLaunchdAgent(_ string, _ []string, _ string) (string, string, int, error) {
	return "", "", 0, fmt.Errorf("--launchd / --supervised is only supported on macOS")
}

func stopLaunchdAgent(session string) bool {
	return removeSupervisorUnit("", session)
}

func endOwnSessionSupervision(session string) {
	if !isRunningSupervised() {
		return
	}
	removeSupervisorUnit("", session)
}

func uninstallSupervisorDaemon() error {
	return fmt.Errorf("--uninstall-daemon is only supported on macOS")
}

func isLaunchdAgentInstalled(session string) (string, bool) {
	if hasSupervisorUnit("", session) {
		return "supervisor", true
	}
	return "", false
}
