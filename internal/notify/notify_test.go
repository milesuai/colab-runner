package notify

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestNotifierSlackDiscordNtfyAndMacOS(t *testing.T) {
	var slackBody map[string]string
	slackSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(b, &slackBody)
		w.WriteHeader(http.StatusOK)
	}))
	defer slackSrv.Close()

	var genericBody map[string]any
	genericSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(b, &genericBody)
		w.WriteHeader(http.StatusOK)
	}))
	defer genericSrv.Close()

	var capturedScript string
	n := New("gpu1", true, slackSrv.URL, genericSrv.URL)
	n.OsascriptFn = func(script string) error {
		capturedScript = script
		return nil
	}

	errs := n.Send("Disconnected", `line1\n"quoted"`, LevelWarning)
	if len(errs) != 0 {
		t.Fatalf("unexpected errors: %v", errs)
	}
	if !strings.Contains(capturedScript, `[colab-runner:gpu1] Disconnected`) || !strings.Contains(capturedScript, `sound name "Basso"`) {
		t.Fatalf("unexpected osascript: %s", capturedScript)
	}
	if !strings.Contains(slackBody["text"], "*[colab-runner:gpu1] Disconnected*") {
		t.Fatalf("unexpected slack body: %+v", slackBody)
	}
	if genericBody["session"] != "gpu1" || genericBody["level"] != "warning" {
		t.Fatalf("unexpected generic webhook payload: %+v", genericBody)
	}
}

func TestNotifierNtfyHeaders(t *testing.T) {
	var gotTitle, gotPrio, gotBody string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotTitle = r.Header.Get("Title")
		gotPrio = r.Header.Get("Priority")
		b, _ := io.ReadAll(r.Body)
		gotBody = string(b)
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	n := New("job1", false, "", srv.URL+"/ntfy/mytopic")
	errs := n.Send("Failed", "OOM killed", LevelError)
	if len(errs) != 0 {
		t.Fatalf("unexpected errors: %v", errs)
	}
	if gotTitle != "[colab-runner:job1] Failed" || gotPrio != "5" || gotBody != "OOM killed" {
		t.Fatalf("ntfy mismatch: title=%q prio=%q body=%q", gotTitle, gotPrio, gotBody)
	}
}
