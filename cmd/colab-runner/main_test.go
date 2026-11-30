package main

import "testing"

func TestFormatVersion(t *testing.T) {
	origVer, origCommit, origDate := version, commit, date
	t.Cleanup(func() {
		version, commit, date = origVer, origCommit, origDate
	})

	version, commit, date = "0.1.0", "", ""
	if got := formatVersion(); got != "colab-runner v0.1.0" {
		t.Fatalf("got %q, want %q", got, "colab-runner v0.1.0")
	}

	version, commit, date = "v0.2.3", "abcdef123456", "2026-11-30T00:00:00Z"
	if got := formatVersion(); got != "colab-runner v0.2.3 (abcdef1, 2026-11-30T00:00:00Z)" {
		t.Fatalf("got %q", got)
	}
}
