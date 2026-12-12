//go:build !darwin

package main

import "fmt"

const launchdManagedEnv = "COLAB_RUNNER_LAUNCHD_MANAGED"

func startLaunchdAgent(_ string, _ []string, _ string) (string, string, error) {
	return "", "", fmt.Errorf("--launchd / --supervised is only supported on macOS")
}

func stopLaunchdAgent(_ string) bool {
	return false
}

func cleanupOwnLaunchdAgentIfManaged(_ string) {}

func isLaunchdAgentInstalled(_ string) (string, bool) {
	return "", false
}
