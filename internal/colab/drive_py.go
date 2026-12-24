package colab

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"context"
	_ "embed"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"sync"
	"time"
)

//go:embed assets/colab_runner_drive.py
var driveSyncPythonScript string

var (
	driveCLIGzipB64Once sync.Once
	driveCLIGzipB64Val  string
)

const defaultDriveOAuthTokenURL = "https://oauth2.googleapis.com/token"

// ErrDriveAuthExpired indicates the Google Drive OAuth refresh token or client credentials
// are expired, revoked, or misconfigured (action required: `rclone config reconnect <remote>:`).
var ErrDriveAuthExpired = errors.New("Drive OAuth token expired or revoked")

// DriveAuthError classifies a Drive OAuth health check failure as either permanent
// (revoked/expired refresh token or invalid client) or transient (network/5xx/429).
type DriveAuthError struct {
	Remote    string
	Code      string
	Detail    string
	Status    int
	Permanent bool
	Err       error
}

func (e *DriveAuthError) Error() string {
	if e.Permanent {
		if e.Err != nil && (e.Code == "config_error" || e.Code == "missing_client_id" || e.Detail == "") {
			return e.Err.Error()
		}
		remote := e.Remote
		if remote == "" {
			remote = "gdrive"
		}
		if e.Detail != "" {
			return fmt.Sprintf("Drive OAuth token for remote %q failed (%s: %s) — run `rclone config reconnect %s:`", remote, e.Code, e.Detail, remote)
		}
		if e.Code != "" {
			return fmt.Sprintf("Drive OAuth token for remote %q failed (%s) — run `rclone config reconnect %s:`", remote, e.Code, remote)
		}
		if e.Err != nil {
			return e.Err.Error()
		}
		return fmt.Sprintf("Drive OAuth token for remote %q expired or revoked — run `rclone config reconnect %s:`", remote, remote)
	}
	if e.Err != nil {
		return fmt.Sprintf("transient Drive OAuth check failure for remote %q: %v", e.Remote, e.Err)
	}
	return fmt.Sprintf("transient Drive OAuth check failure for remote %q (HTTP %d): %s", e.Remote, e.Status, e.Detail)
}

func (e *DriveAuthError) Unwrap() error {
	if e.Permanent {
		return ErrDriveAuthExpired
	}
	return e.Err
}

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

type driveConfigCreds struct {
	RemoteName   string
	ClientID     string
	ClientSecret string
	RefreshToken string
	AccessToken  string
	FoundSection bool
}

// DriveRemoteName extracts the remote name prefix before ":" from remoteSpec (default "gdrive").
func DriveRemoteName(remoteSpec string) string {
	if idx := strings.Index(remoteSpec, ":"); idx > 0 {
		if rn := strings.TrimSpace(remoteSpec[:idx]); rn != "" {
			return rn
		}
	}
	return "gdrive"
}

func loadDriveConfigCredentials(confPath, remoteSpec string) (*driveConfigCreds, error) {
	rawBytes, err := os.ReadFile(confPath)
	if err != nil {
		return nil, fmt.Errorf("drive config not found at %s (run `rclone config` or pass --no-drive-sync): %w", confPath, err)
	}
	remoteName := DriveRemoteName(remoteSpec)

	trimmed := strings.TrimSpace(string(rawBytes))
	if strings.HasPrefix(trimmed, "{") {
		var data map[string]any
		if err := json.Unmarshal([]byte(trimmed), &data); err != nil {
			return nil, fmt.Errorf("invalid JSON drive config at %s: %w", confPath, err)
		}
		strField := func(k string) string {
			if v, ok := data[k].(string); ok {
				return strings.TrimSpace(v)
			}
			return ""
		}
		return &driveConfigCreds{
			RemoteName:   remoteName,
			ClientID:     strField("client_id"),
			ClientSecret: strField("client_secret"),
			RefreshToken: strField("refresh_token"),
			AccessToken:  strField("access_token"),
			FoundSection: true,
		}, nil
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
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("read drive config %s: %w", confPath, err)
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
		return &driveConfigCreds{RemoteName: remoteName, FoundSection: false}, nil
	}
	if secType := strings.TrimSpace(sec["type"]); secType != "" && !strings.EqualFold(secType, "drive") {
		return &driveConfigCreds{RemoteName: secName, FoundSection: true}, nil
	}

	creds := &driveConfigCreds{
		RemoteName:   secName,
		ClientID:     sec["client_id"],
		ClientSecret: sec["client_secret"],
		FoundSection: true,
	}
	tokRaw := sec["token"]
	if tokRaw != "" {
		var tok struct {
			AccessToken  string `json:"access_token"`
			RefreshToken string `json:"refresh_token"`
		}
		if err := json.Unmarshal([]byte(tokRaw), &tok); err != nil {
			return nil, fmt.Errorf("invalid OAuth token JSON in %s for remote [%s]: %w", confPath, secName, err)
		}
		creds.AccessToken = strings.TrimSpace(tok.AccessToken)
		creds.RefreshToken = strings.TrimSpace(tok.RefreshToken)
	}
	return creds, nil
}

// ValidateDriveConfig checks that confPath exists and, when the target Drive remote has
// an OAuth refresh_token, also configures client_id and client_secret. Without custom OAuth
// credentials, the pure-Python Drive v3 engine cannot refresh rclone's built-in OAuth client
// on Colab VMs, so transfers would fail once the access token expires (~1h).
func ValidateDriveConfig(confPath, remoteSpec string) error {
	creds, err := loadDriveConfigCredentials(confPath, remoteSpec)
	if err != nil {
		return err
	}
	if creds.RefreshToken != "" && (creds.ClientID == "" || creds.ClientSecret == "") {
		return fmt.Errorf(
			"drive config %q (remote %q) has a refresh_token but is missing client_id and/or client_secret; "+
				"pure-Python Drive v3 cannot refresh rclone's built-in OAuth client — run "+
				"`rclone config update %s client_id <YOUR_CLIENT_ID> client_secret <YOUR_CLIENT_SECRET>` "+
				"(see MANUAL.md) or pass --no-drive-sync",
			confPath, creds.RemoteName, creds.RemoteName,
		)
	}
	return nil
}

// CheckDriveOAuthHealth performs a lightweight, read-only OAuth2 refresh_token exchange
// against Google's token endpoint (or COLAB_RUNNER_DRIVE_TOKEN_URL) to verify that the
// local Drive config's refresh token has not expired or been revoked.
//
// Returns nil if healthy (or if the config section has no refresh_token), a permanent
// *DriveAuthError (matching errors.Is(err, ErrDriveAuthExpired)) on invalid_grant /
// invalid_client / missing config, or a non-permanent *DriveAuthError on transient
// network/5xx/429 failures. Never mutates confPath and never logs secrets.
func CheckDriveOAuthHealth(ctx context.Context, confPath, remoteSpec string) error {
	creds, err := loadDriveConfigCredentials(confPath, remoteSpec)
	if err != nil {
		return &DriveAuthError{
			Remote:    DriveRemoteName(remoteSpec),
			Code:      "config_error",
			Permanent: true,
			Err:       err,
		}
	}
	if creds.RefreshToken == "" {
		return nil
	}
	if creds.ClientID == "" || creds.ClientSecret == "" {
		return &DriveAuthError{
			Remote:    creds.RemoteName,
			Code:      "missing_client_id",
			Permanent: true,
			Err:       ValidateDriveConfig(confPath, remoteSpec),
		}
	}

	tokenURL := strings.TrimSpace(os.Getenv("COLAB_RUNNER_DRIVE_TOKEN_URL"))
	if tokenURL == "" {
		tokenURL = defaultDriveOAuthTokenURL
	} else {
		parsed, err := url.Parse(tokenURL)
		if err != nil {
			return &DriveAuthError{Remote: creds.RemoteName, Code: "config_error", Permanent: true, Err: fmt.Errorf("invalid COLAB_RUNNER_DRIVE_TOKEN_URL: %w", err)}
		}
		host := strings.ToLower(parsed.Hostname())
		isLoopback := host == "localhost" || host == "127.0.0.1" || host == "::1"
		if !strings.EqualFold(parsed.Scheme, "https") && !isLoopback {
			return &DriveAuthError{
				Remote:    creds.RemoteName,
				Code:      "config_error",
				Permanent: true,
				Err:       fmt.Errorf("refusing non-HTTPS COLAB_RUNNER_DRIVE_TOKEN_URL %q for non-loopback host", tokenURL),
			}
		}
	}

	form := url.Values{}
	form.Set("grant_type", "refresh_token")
	form.Set("refresh_token", creds.RefreshToken)
	form.Set("client_id", creds.ClientID)
	form.Set("client_secret", creds.ClientSecret)

	reqCtx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()

	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, tokenURL, strings.NewReader(form.Encode()))
	if err != nil {
		return &DriveAuthError{Remote: creds.RemoteName, Permanent: false, Err: err}
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	req.Header.Set("User-Agent", "colab-runner/0.5.1")

	httpClient := &http.Client{Timeout: 15 * time.Second}
	resp, err := httpClient.Do(req)
	if err != nil {
		return &DriveAuthError{Remote: creds.RemoteName, Permanent: false, Err: err}
	}
	defer resp.Body.Close()

	body, _ := io.ReadAll(io.LimitReader(resp.Body, 16*1024))
	if resp.StatusCode == http.StatusOK {
		var okResp struct {
			AccessToken string `json:"access_token"`
		}
		if err := json.Unmarshal(body, &okResp); err != nil || strings.TrimSpace(okResp.AccessToken) == "" {
			return &DriveAuthError{
				Remote:    creds.RemoteName,
				Status:    resp.StatusCode,
				Detail:    "OAuth token response missing access_token",
				Permanent: false,
			}
		}
		return nil
	}

	var errResp struct {
		Err  string `json:"error"`
		Desc string `json:"error_description"`
	}
	_ = json.Unmarshal(body, &errResp)
	code := strings.TrimSpace(errResp.Err)
	desc := strings.TrimSpace(errResp.Desc)
	if desc == "" {
		desc = strings.TrimSpace(string(body))
		if len(desc) > 200 {
			desc = desc[:200]
		}
	}

	if resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode >= 500 || resp.StatusCode == http.StatusRequestTimeout {
		return &DriveAuthError{
			Remote:    creds.RemoteName,
			Code:      code,
			Detail:    desc,
			Status:    resp.StatusCode,
			Permanent: false,
		}
	}

	// Any other HTTP 4xx (400, 401, 403, etc.) from the OAuth token endpoint is a permanent
	// client/credential failure rather than a transient outage to retry every 30s.
	permanent := resp.StatusCode >= 400 && resp.StatusCode < 500

	return &DriveAuthError{
		Remote:    creds.RemoteName,
		Code:      code,
		Detail:    desc,
		Status:    resp.StatusCode,
		Permanent: permanent,
	}
}
