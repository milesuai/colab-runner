package colab

import (
	"bufio"
	"bytes"
	"compress/gzip"
	_ "embed"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"sync"
)

//go:embed assets/colab_runner_drive.py
var driveSyncPythonScript string

var (
	driveCLIGzipB64Once sync.Once
	driveCLIGzipB64Val  string
)

// BuildDriveCLIScript returns the self-contained pure-Python Google Drive v3 CLI
// installed on Colab VMs at /usr/local/bin/colab-runner-drive (zero rclone binary usage).
func BuildDriveCLIScript() string {
	return driveSyncPythonScript
}

// buildDriveCLIGzipB64 returns the cached gzip-compressed base64 encoding of colab_runner_drive.py
// so bootstrap payloads stay compact (~30 KB) while installing atomically on the remote VM.
func buildDriveCLIGzipB64() string {
	driveCLIGzipB64Once.Do(func() {
		var buf bytes.Buffer
		gz, err := gzip.NewWriterLevel(&buf, gzip.BestCompression)
		if err != nil {
			panic(fmt.Sprintf("colab: gzip init failed for embedded drive CLI: %v", err))
		}
		if _, err := gz.Write([]byte(driveSyncPythonScript)); err != nil {
			panic(fmt.Sprintf("colab: gzip write failed for embedded drive CLI: %v", err))
		}
		if err := gz.Close(); err != nil {
			panic(fmt.Sprintf("colab: gzip close failed for embedded drive CLI: %v", err))
		}
		driveCLIGzipB64Val = base64.StdEncoding.EncodeToString(buf.Bytes())
	})
	return driveCLIGzipB64Val
}

// ValidateDriveConfig checks that confPath exists and, when the target Drive remote has
// an OAuth refresh_token, also configures client_id and client_secret. Without custom OAuth
// credentials, the pure-Python Drive v3 engine cannot refresh rclone's built-in OAuth client
// on Colab VMs, so transfers would fail once the access token expires (~1h).
func ValidateDriveConfig(confPath, remoteSpec string) error {
	rawBytes, err := os.ReadFile(confPath)
	if err != nil {
		return fmt.Errorf("drive config not found at %s (run `rclone config` or pass --no-drive-sync): %w", confPath, err)
	}
	remoteName := "gdrive"
	if idx := strings.Index(remoteSpec, ":"); idx > 0 {
		if rn := strings.TrimSpace(remoteSpec[:idx]); rn != "" {
			remoteName = rn
		}
	}

	trimmed := strings.TrimSpace(string(rawBytes))
	if strings.HasPrefix(trimmed, "{") {
		var data map[string]any
		if err := json.Unmarshal([]byte(trimmed), &data); err != nil {
			return fmt.Errorf("invalid JSON drive config at %s: %w", confPath, err)
		}
		strField := func(k string) string {
			if v, ok := data[k].(string); ok {
				return strings.TrimSpace(v)
			}
			return ""
		}
		refresh := strField("refresh_token")
		clientID := strField("client_id")
		clientSecret := strField("client_secret")
		if refresh != "" && (clientID == "" || clientSecret == "") {
			return fmt.Errorf(
				"drive config %q (remote %q) has a refresh_token but is missing client_id and/or client_secret; "+
					"pure-Python Drive v3 cannot refresh rclone's built-in OAuth client — run "+
					"`rclone config update %s client_id <YOUR_CLIENT_ID> client_secret <YOUR_CLIENT_SECRET>` "+
					"(see MANUAL.md) or pass --no-drive-sync",
				confPath, remoteName, remoteName,
			)
		}
		return nil
	}

	sections := map[string]map[string]string{}
	var sectionOrder []string
	curSec := ""
	sc := bufio.NewScanner(bytes.NewReader(rawBytes))
	// Allow large token lines cleanly.
	sc.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") || strings.HasPrefix(line, ";") {
			continue
		}
		if strings.HasPrefix(line, "[") && strings.HasSuffix(line, "]") {
			curSec = strings.TrimSpace(line[1 : len(line)-1])
			if _, ok := sections[curSec]; !ok {
				sections[curSec] = map[string]string{}
				sectionOrder = append(sectionOrder, curSec)
			}
			continue
		}
		if curSec == "" {
			continue
		}
		eq := strings.IndexByte(line, '=')
		if eq <= 0 {
			continue
		}
		k := strings.ToLower(strings.TrimSpace(line[:eq]))
		v := strings.TrimSpace(line[eq+1:])
		sections[curSec][k] = v
	}

	secName := remoteName
	sec, ok := sections[secName]
	if !ok {
		var driveSecs []string
		for _, name := range sectionOrder {
			if strings.EqualFold(sections[name]["type"], "drive") {
				driveSecs = append(driveSecs, name)
			}
		}
		if len(driveSecs) == 1 {
			secName = driveSecs[0]
			sec = sections[secName]
			ok = true
		}
	}
	if !ok {
		return nil
	}
	tokRaw := sec["token"]
	if tokRaw == "" {
		return nil
	}
	var tok struct {
		RefreshToken string `json:"refresh_token"`
	}
	if err := json.Unmarshal([]byte(tokRaw), &tok); err != nil {
		return fmt.Errorf("invalid OAuth token JSON in %s for remote [%s]: %w", confPath, secName, err)
	}
	if strings.TrimSpace(tok.RefreshToken) != "" && (sec["client_id"] == "" || sec["client_secret"] == "") {
		return fmt.Errorf(
			"drive config %q (remote %q) has a refresh_token but is missing client_id and/or client_secret; "+
				"pure-Python Drive v3 cannot refresh rclone's built-in OAuth client — run "+
				"`rclone config update %s client_id <YOUR_CLIENT_ID> client_secret <YOUR_CLIENT_SECRET>` "+
				"(see MANUAL.md) or pass --no-drive-sync",
			confPath, secName, secName,
		)
	}
	return nil
}
