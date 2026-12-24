package colab

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"crypto/md5"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/milesuai/colab-runner/internal/config"
)

func TestRemoteScriptsNeverInvokeRclone(t *testing.T) {
	cfg := &config.RunConfig{
		Session: "s-no-rclone",
		Cmd:     "echo hi",
		RunID:   "run-1",
	}
	cfg.Normalize()

	scripts := map[string]string{
		"sync_helper": BuildSyncHelperScript(cfg),
		"bootstrap":   BuildBootstrapPythonWithOptions(cfg, BootstrapOptions{RcloneConfUploaded: true, HasNewCode: true}),
		"detached":    BuildStartBootstrapOpPython(cfg, BootstrapOptions{OpID: "op-1", RcloneConfUploaded: true, HasNewCode: true}),
		"drive_cli":   BuildDriveCLIScript(),
	}
	forbidden := []string{
		"downloads.rclone.org",
		"rclone sync",
		"rclone copy",
		"rclone copyto",
		"rclone lsf",
		`["rclone"`,
		"shutil.which(\"rclone\")",
	}
	for name, src := range scripts {
		for _, bad := range forbidden {
			if strings.Contains(src, bad) {
				t.Fatalf("remote script %q must NOT contain %q", name, bad)
			}
		}
	}
	if !strings.Contains(scripts["sync_helper"], "colab-runner-drive") {
		t.Fatalf("sync helper must invoke colab-runner-drive")
	}
	if !strings.Contains(scripts["bootstrap"], "colab-runner-drive") {
		t.Fatalf("bootstrap script must install and invoke colab-runner-drive")
	}
	if !strings.Contains(bootstrapWorkerPython, "colab-runner-drive") {
		t.Fatalf("detached bootstrap worker must install and invoke colab-runner-drive")
	}
}

type mockDriveItem struct {
	ID       string
	Name     string
	MimeType string
	Parents  []string
	Data     []byte
	ModTime  time.Time
	Trashed  bool
}

type mockResumableSession struct {
	ID         string
	ExistingID string
	Name       string
	ParentID   string
	TotalSize  int
	ModTime    time.Time
	Buf        []byte
	ChunkCalls int
}

type mockDriveServer struct {
	mu                       sync.Mutex
	nextID                   int
	items                    map[string]*mockDriveItem
	resumables               map[string]*mockResumableSession
	validToken               string
	tokenRefreshCount        int
	rangeRequests            int
	inject503Once            bool
	injected503Done          bool
	inject308NoRangeOnce     bool
	injected308NoRangeDone   bool
	injectQueryOffset401Once bool
	injectedQuery401Done     bool
	forceDownload401Once     bool
	forcedDownload401Done    bool
	corruptRangeByteOnce     bool
	corruptedRangeByteDone   bool
	ignoreRangeHeader        bool
	injectList404Once        bool
	lastListQuery            string
	uploadCallsByName        map[string]int
	srv                      *httptest.Server
}

func newMockDriveServer(t *testing.T) *mockDriveServer {
	t.Helper()
	m := &mockDriveServer{
		nextID:            100,
		items:             map[string]*mockDriveItem{},
		resumables:        map[string]*mockResumableSession{},
		validToken:        "fresh-token-v1",
		uploadCallsByName: map[string]int{},
	}
	m.items["root"] = &mockDriveItem{
		ID:       "root",
		Name:     "root",
		MimeType: "application/vnd.google-apps.folder",
		ModTime:  time.Now().UTC(),
	}
	m.srv = httptest.NewServer(http.HandlerFunc(m.handle))
	t.Cleanup(m.srv.Close)
	return m
}

func (m *mockDriveServer) allocIDLocked(prefix string) string {
	m.nextID++
	return fmt.Sprintf("%s-%d", prefix, m.nextID)
}

func (m *mockDriveServer) ensureFolderLocked(parts ...string) string {
	parent := "root"
	for _, name := range parts {
		if name == "" {
			continue
		}
		found := ""
		for _, it := range m.items {
			if !it.Trashed && it.MimeType == "application/vnd.google-apps.folder" && it.Name == name && containsStr(it.Parents, parent) {
				found = it.ID
				break
			}
		}
		if found == "" {
			id := m.allocIDLocked("dir")
			m.items[id] = &mockDriveItem{
				ID:       id,
				Name:     name,
				MimeType: "application/vnd.google-apps.folder",
				Parents:  []string{parent},
				ModTime:  time.Now().UTC(),
			}
			found = id
		}
		parent = found
	}
	return parent
}

func (m *mockDriveServer) seedFile(relPath string, data []byte) string {
	m.mu.Lock()
	defer m.mu.Unlock()
	parts := strings.Split(strings.Trim(relPath, "/"), "/")
	parent := m.ensureFolderLocked(parts[:len(parts)-1]...)
	name := parts[len(parts)-1]
	id := m.allocIDLocked("file")
	cp := append([]byte(nil), data...)
	m.items[id] = &mockDriveItem{
		ID:       id,
		Name:     name,
		MimeType: "application/octet-stream",
		Parents:  []string{parent},
		Data:     cp,
		ModTime:  time.Now().UTC().Truncate(time.Second),
	}
	return id
}

func (m *mockDriveServer) lookupPath(relPath string) *mockDriveItem {
	m.mu.Lock()
	defer m.mu.Unlock()
	parts := strings.Split(strings.Trim(relPath, "/"), "/")
	parent := "root"
	var cur *mockDriveItem
	for idx, name := range parts {
		if name == "" {
			continue
		}
		cur = nil
		for _, it := range m.items {
			if it.Trashed || it.Name != name || !containsStr(it.Parents, parent) {
				continue
			}
			if idx < len(parts)-1 && it.MimeType != "application/vnd.google-apps.folder" {
				continue
			}
			cur = it
			break
		}
		if cur == nil {
			return nil
		}
		parent = cur.ID
	}
	return cur
}

func containsStr(xs []string, want string) bool {
	for _, x := range xs {
		if x == want {
			return true
		}
	}
	return false
}

func (m *mockDriveServer) itemJSON(it *mockDriveItem) map[string]any {
	sum := md5.Sum(it.Data)
	out := map[string]any{
		"id":           it.ID,
		"name":         it.Name,
		"mimeType":     it.MimeType,
		"modifiedTime": it.ModTime.UTC().Format(time.RFC3339Nano),
		"parents":      it.Parents,
	}
	if it.MimeType != "application/vnd.google-apps.folder" {
		out["size"] = strconv.Itoa(len(it.Data))
		out["md5Checksum"] = hex.EncodeToString(sum[:])
	}
	return out
}

var (
	reParentQ = regexp.MustCompile(`'([^']+)'\s+in\s+parents`)
	reNameQ   = regexp.MustCompile(`name\s*=\s*'((?:\\'|[^'])*)'`)
	reMimeQ   = regexp.MustCompile(`mimeType\s*=\s*'([^']+)'`)
)

func (m *mockDriveServer) handle(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path == "/oauth/token" && r.Method == http.MethodPost {
		body, _ := io.ReadAll(r.Body)
		if !strings.Contains(string(body), "refresh_token=test-refresh-tok") {
			http.Error(w, `{"error":"invalid_grant"}`, http.StatusBadRequest)
			return
		}
		m.mu.Lock()
		m.tokenRefreshCount++
		m.validToken = fmt.Sprintf("fresh-token-v%d", m.tokenRefreshCount+1)
		tok := m.validToken
		m.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"access_token": tok,
			"expires_in":   3599,
			"token_type":   "Bearer",
		})
		return
	}

	m.mu.Lock()
	wantAuth := "Bearer " + m.validToken
	// Allow tests to simulate token expiry right on a media download or resumable status query.
	if m.forceDownload401Once && !m.forcedDownload401Done && r.Method == http.MethodGet && r.URL.Query().Get("alt") == "media" {
		m.forcedDownload401Done = true
		m.validToken = "rotated-on-server-dl"
		wantAuth = "Bearer " + m.validToken
	}
	if m.injectQueryOffset401Once && !m.injectedQuery401Done && strings.HasPrefix(r.URL.Path, "/upload/resumable/") && strings.HasPrefix(r.Header.Get("Content-Range"), "bytes */") {
		m.injectedQuery401Done = true
		m.validToken = "rotated-on-server-query"
		wantAuth = "Bearer " + m.validToken
	}
	m.mu.Unlock()
	if r.Header.Get("Authorization") != wantAuth {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = w.Write([]byte(`{"error":{"code":401,"message":"Invalid Credentials"}}`))
		return
	}

	// Resumable upload PUT chunks
	if strings.HasPrefix(r.URL.Path, "/upload/resumable/") && r.Method == http.MethodPut {
		sid := strings.TrimPrefix(r.URL.Path, "/upload/resumable/")
		m.handleResumablePut(w, r, sid)
		return
	}

	// Upload API: /upload/drive/v3/files or /upload/drive/v3/files/{id}
	if strings.HasPrefix(r.URL.Path, "/upload/drive/v3/files") {
		existingID := strings.Trim(strings.TrimPrefix(r.URL.Path, "/upload/drive/v3/files"), "/")
		upType := r.URL.Query().Get("uploadType")
		if upType == "multipart" {
			m.handleMultipartUpload(w, r, existingID)
			return
		}
		if upType == "resumable" {
			m.handleResumableInit(w, r, existingID)
			return
		}
	}

	// Core Drive v3 API: /drive/v3/files...
	if r.URL.Path == "/drive/v3/files" && r.Method == http.MethodGet {
		m.handleList(w, r)
		return
	}
	if r.URL.Path == "/drive/v3/files" && r.Method == http.MethodPost {
		var meta struct {
			Name     string   `json:"name"`
			MimeType string   `json:"mimeType"`
			Parents  []string `json:"parents"`
		}
		_ = json.NewDecoder(r.Body).Decode(&meta)
		m.mu.Lock()
		id := m.allocIDLocked("dir")
		it := &mockDriveItem{
			ID:       id,
			Name:     meta.Name,
			MimeType: meta.MimeType,
			Parents:  meta.Parents,
			ModTime:  time.Now().UTC(),
		}
		m.items[id] = it
		resp := m.itemJSON(it)
		m.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
		return
	}

	if strings.HasPrefix(r.URL.Path, "/drive/v3/files/") {
		rest := strings.TrimPrefix(r.URL.Path, "/drive/v3/files/")
		if strings.HasSuffix(rest, "/copy") && r.Method == http.MethodPost {
			id := strings.TrimSuffix(rest, "/copy")
			var meta struct {
				Name    string   `json:"name"`
				Parents []string `json:"parents"`
			}
			_ = json.NewDecoder(r.Body).Decode(&meta)
			m.mu.Lock()
			src, ok := m.items[id]
			if !ok || src.Trashed {
				m.mu.Unlock()
				http.Error(w, `{"error":{"message":"not found"}}`, http.StatusNotFound)
				return
			}
			nid := m.allocIDLocked("file")
			cp := &mockDriveItem{
				ID:       nid,
				Name:     meta.Name,
				MimeType: src.MimeType,
				Parents:  meta.Parents,
				Data:     append([]byte(nil), src.Data...),
				ModTime:  time.Now().UTC(),
			}
			m.items[nid] = cp
			resp := m.itemJSON(cp)
			m.mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(resp)
			return
		}

		id := strings.Trim(rest, "/")
		if r.Method == http.MethodGet && r.URL.Query().Get("alt") == "media" {
			m.handleDownload(w, r, id)
			return
		}
		if r.Method == http.MethodPatch {
			m.handlePatchMeta(w, r, id)
			return
		}
	}

	http.Error(w, "unhandled route: "+r.Method+" "+r.URL.String(), http.StatusNotFound)
}

func (m *mockDriveServer) handleList(w http.ResponseWriter, r *http.Request) {
	m.mu.Lock()
	m.lastListQuery = r.URL.RawQuery
	if m.injectList404Once {
		m.injectList404Once = false
		m.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusNotFound)
		_, _ = w.Write([]byte(`{"error":{"code":404,"message":"Shared drive not found"}}`))
		return
	}
	m.mu.Unlock()

	q := r.URL.Query().Get("q")
	parent := ""
	if pm := reParentQ.FindStringSubmatch(q); len(pm) == 2 {
		parent = pm[1]
	}
	nameFilter := ""
	hasName := false
	if nm := reNameQ.FindStringSubmatch(q); len(nm) == 2 {
		hasName = true
		nameFilter = strings.ReplaceAll(strings.ReplaceAll(nm[1], `\'`, `'`), `\\`, `\`)
	}
	mimeFilter := ""
	if mm := reMimeQ.FindStringSubmatch(q); len(mm) == 2 {
		mimeFilter = mm[1]
	}

	m.mu.Lock()
	var files []map[string]any
	for _, it := range m.items {
		if it.Trashed {
			continue
		}
		if parent != "" && !containsStr(it.Parents, parent) {
			continue
		}
		if hasName && it.Name != nameFilter {
			continue
		}
		if mimeFilter != "" && it.MimeType != mimeFilter {
			continue
		}
		files = append(files, m.itemJSON(it))
	}
	m.mu.Unlock()
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{"files": files})
}

func (m *mockDriveServer) handleDownload(w http.ResponseWriter, r *http.Request, id string) {
	m.mu.Lock()
	it, ok := m.items[id]
	var data []byte
	if ok && !it.Trashed {
		data = append([]byte(nil), it.Data...)
	}
	m.mu.Unlock()
	if !ok || it.Trashed {
		http.Error(w, `{"error":{"message":"not found"}}`, http.StatusNotFound)
		return
	}
	rng := r.Header.Get("Range")
	if strings.HasPrefix(rng, "bytes=") {
		m.mu.Lock()
		ignoreRange := m.ignoreRangeHeader
		m.mu.Unlock()
		if ignoreRange {
			// Simulate a broken proxy/server ignoring Range and advertising a huge 200 response.
			w.Header().Set("Content-Length", "1073741824")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte("not-a-206-range-response"))
			return
		}
		spec := strings.TrimPrefix(rng, "bytes=")
		parts := strings.SplitN(spec, "-", 2)
		start, _ := strconv.Atoi(parts[0])
		end := len(data) - 1
		if parts[1] != "" {
			end, _ = strconv.Atoi(parts[1])
		}
		if end >= len(data) {
			end = len(data) - 1
		}
		slice := append([]byte(nil), data[start:end+1]...)
		m.mu.Lock()
		m.rangeRequests++
		if m.corruptRangeByteOnce && !m.corruptedRangeByteDone && len(slice) > 0 {
			m.corruptedRangeByteDone = true
			slice[0] ^= 0xff
		}
		m.mu.Unlock()
		w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, end, len(data)))
		w.Header().Set("Content-Length", strconv.Itoa(len(slice)))
		w.WriteHeader(http.StatusPartialContent)
		_, _ = w.Write(slice)
		return
	}
	w.Header().Set("Content-Length", strconv.Itoa(len(data)))
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(data)
}

func (m *mockDriveServer) handlePatchMeta(w http.ResponseWriter, r *http.Request, id string) {
	var body struct {
		Name    string `json:"name"`
		Trashed *bool  `json:"trashed"`
	}
	_ = json.NewDecoder(r.Body).Decode(&body)
	addParents := r.URL.Query().Get("addParents")
	removeParents := r.URL.Query().Get("removeParents")

	m.mu.Lock()
	it, ok := m.items[id]
	if !ok {
		m.mu.Unlock()
		http.Error(w, `{"error":{"message":"not found"}}`, http.StatusNotFound)
		return
	}
	if body.Trashed != nil {
		it.Trashed = *body.Trashed
	}
	if body.Name != "" {
		it.Name = body.Name
	}
	if removeParents != "" {
		remSet := map[string]bool{}
		for _, p := range strings.Split(removeParents, ",") {
			remSet[p] = true
		}
		var kept []string
		for _, p := range it.Parents {
			if !remSet[p] {
				kept = append(kept, p)
			}
		}
		it.Parents = kept
	}
	if addParents != "" {
		for _, p := range strings.Split(addParents, ",") {
			if p != "" && !containsStr(it.Parents, p) {
				it.Parents = append(it.Parents, p)
			}
		}
	}
	resp := m.itemJSON(it)
	m.mu.Unlock()
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(resp)
}

func (m *mockDriveServer) handleMultipartUpload(w http.ResponseWriter, r *http.Request, existingID string) {
	_, params, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil {
		http.Error(w, "bad content-type", http.StatusBadRequest)
		return
	}
	mr := multipart.NewReader(r.Body, params["boundary"])
	p1, err := mr.NextPart()
	if err != nil {
		http.Error(w, "missing meta part", http.StatusBadRequest)
		return
	}
	var meta struct {
		Name         string   `json:"name"`
		Parents      []string `json:"parents"`
		ModifiedTime string   `json:"modifiedTime"`
	}
	_ = json.NewDecoder(p1).Decode(&meta)
	p2, err := mr.NextPart()
	if err != nil {
		http.Error(w, "missing media part", http.StatusBadRequest)
		return
	}
	payload, _ := io.ReadAll(p2)

	mt := time.Now().UTC()
	if meta.ModifiedTime != "" {
		if parsed, err := time.Parse(time.RFC3339Nano, meta.ModifiedTime); err == nil {
			mt = parsed
		}
	}

	m.mu.Lock()
	var it *mockDriveItem
	if existingID != "" {
		it = m.items[existingID]
		if it == nil {
			m.mu.Unlock()
			http.Error(w, `{"error":{"message":"not found"}}`, http.StatusNotFound)
			return
		}
		it.Data = payload
		it.ModTime = mt
		if meta.Name != "" {
			it.Name = meta.Name
		}
	} else {
		id := m.allocIDLocked("file")
		it = &mockDriveItem{
			ID:       id,
			Name:     meta.Name,
			MimeType: "application/octet-stream",
			Parents:  meta.Parents,
			Data:     payload,
			ModTime:  mt,
		}
		m.items[id] = it
	}
	m.uploadCallsByName[it.Name]++
	resp := m.itemJSON(it)
	m.mu.Unlock()

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(resp)
}

func (m *mockDriveServer) handleResumableInit(w http.ResponseWriter, r *http.Request, existingID string) {
	var meta struct {
		Name         string   `json:"name"`
		Parents      []string `json:"parents"`
		ModifiedTime string   `json:"modifiedTime"`
	}
	_ = json.NewDecoder(r.Body).Decode(&meta)
	totalSize, _ := strconv.Atoi(r.Header.Get("X-Upload-Content-Length"))
	mt := time.Now().UTC()
	if meta.ModifiedTime != "" {
		if parsed, err := time.Parse(time.RFC3339Nano, meta.ModifiedTime); err == nil {
			mt = parsed
		}
	}
	parent := "root"
	if len(meta.Parents) > 0 {
		parent = meta.Parents[0]
	}
	m.mu.Lock()
	sid := m.allocIDLocked("res")
	m.resumables[sid] = &mockResumableSession{
		ID:         sid,
		ExistingID: existingID,
		Name:       meta.Name,
		ParentID:   parent,
		TotalSize:  totalSize,
		ModTime:    mt,
		Buf:        make([]byte, 0, totalSize),
	}
	m.mu.Unlock()
	w.Header().Set("Location", m.srv.URL+"/upload/resumable/"+sid)
	w.WriteHeader(http.StatusOK)
}

func (m *mockDriveServer) handleResumablePut(w http.ResponseWriter, r *http.Request, sid string) {
	cr := r.Header.Get("Content-Range")
	chunk, _ := io.ReadAll(r.Body)

	m.mu.Lock()
	sess, ok := m.resumables[sid]
	if !ok {
		m.mu.Unlock()
		http.Error(w, "expired session", http.StatusGone)
		return
	}

	// Offset query: bytes */total
	if strings.HasPrefix(cr, "bytes */") {
		curLen := len(sess.Buf)
		m.mu.Unlock()
		if curLen > 0 {
			w.Header().Set("Range", fmt.Sprintf("bytes=0-%d", curLen-1))
		}
		w.WriteHeader(308)
		return
	}

	sess.ChunkCalls++
	if m.inject308NoRangeOnce && !m.injected308NoRangeDone && sess.ChunkCalls == 1 {
		m.injected308NoRangeDone = true
		m.mu.Unlock()
		// Per Google Drive spec, HTTP 308 without a Range header means 0 bytes committed!
		w.WriteHeader(308)
		return
	}
	if m.inject503Once && !m.injected503Done && sess.ChunkCalls == 2 {
		m.injected503Done = true
		m.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write([]byte(`{"error":{"code":503,"message":"Backend Error"}}`))
		return
	}

	// Parse bytes start-end/total
	var start, end, total int
	_, _ = fmt.Sscanf(cr, "bytes %d-%d/%d", &start, &end, &total)
	if start != len(sess.Buf) {
		curLen := len(sess.Buf)
		m.mu.Unlock()
		if curLen > 0 {
			w.Header().Set("Range", fmt.Sprintf("bytes=0-%d", curLen-1))
		}
		w.WriteHeader(308)
		return
	}
	sess.Buf = append(sess.Buf, chunk...)
	if len(sess.Buf) < total {
		curLen := len(sess.Buf)
		m.mu.Unlock()
		w.Header().Set("Range", fmt.Sprintf("bytes=0-%d", curLen-1))
		w.WriteHeader(308)
		return
	}

	// Finalize item!
	var it *mockDriveItem
	if sess.ExistingID != "" && m.items[sess.ExistingID] != nil {
		it = m.items[sess.ExistingID]
		it.Data = sess.Buf
		it.ModTime = sess.ModTime
		if sess.Name != "" {
			it.Name = sess.Name
		}
	} else {
		id := m.allocIDLocked("file")
		it = &mockDriveItem{
			ID:       id,
			Name:     sess.Name,
			MimeType: "application/octet-stream",
			Parents:  []string{sess.ParentID},
			Data:     sess.Buf,
			ModTime:  sess.ModTime,
		}
		m.items[id] = it
	}
	delete(m.resumables, sid)
	m.uploadCallsByName[it.Name]++
	resp := m.itemJSON(it)
	m.mu.Unlock()

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(resp)
}

func TestDriveCLIEndToEndAgainstMockDriveV3(t *testing.T) {
	py, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 not found")
	}

	srv := newMockDriveServer(t)
	tmp := t.TempDir()
	driveBin := filepath.Join(tmp, "colab-runner-drive")
	if err := os.WriteFile(driveBin, []byte(BuildDriveCLIScript()), 0o755); err != nil {
		t.Fatalf("write driveBin: %v", err)
	}

	// Seed config with deliberately EXPIRED access token to prove OAuth refresh + atomic persist!
	confPath := filepath.Join(tmp, "drive.conf")
	confContent := `[gdrive]
type = drive
client_id = test-client-id
client_secret = test-client-secret
token = {"access_token":"expired-tok","token_type":"Bearer","refresh_token":"test-refresh-tok","expiry":"2020-01-01T00:00:00Z"}
`
	if err := os.WriteFile(confPath, []byte(confContent), 0o600); err != nil {
		t.Fatalf("write conf: %v", err)
	}

	baseEnv := append(os.Environ(),
		"COLAB_RUNNER_DRIVE_API_BASE="+srv.srv.URL+"/drive/v3",
		"COLAB_RUNNER_DRIVE_UPLOAD_BASE="+srv.srv.URL+"/upload/drive/v3",
		"COLAB_RUNNER_DRIVE_TOKEN_URL="+srv.srv.URL+"/oauth/token",
		"COLAB_RUNNER_DRIVE_CONFIG="+confPath,
	)

	runDrive := func(stdin []byte, args ...string) (int, string, string) {
		t.Helper()
		cmd := exec.Command(py, append([]string{driveBin}, args...)...)
		cmd.Env = baseEnv
		if stdin != nil {
			cmd.Stdin = bytes.NewReader(stdin)
		}
		var outBuf, errBuf bytes.Buffer
		cmd.Stdout = &outBuf
		cmd.Stderr = &errBuf
		err := cmd.Run()
		rc := 0
		if err != nil {
			if ee, ok := err.(*exec.ExitError); ok {
				rc = ee.ExitCode()
			} else {
				t.Fatalf("exec error: %v", err)
			}
		}
		return rc, outBuf.String(), errBuf.String()
	}

	// 1. lsf on missing path -> exit code 3 (also triggers OAuth token refresh!)
	if rc, _, stderr := runDrive(nil, "lsf", "gdrive:does/not/exist"); rc != 3 {
		t.Fatalf("expected exit 3 for missing remote path, got rc=%d stderr=%s", rc, stderr)
	}
	if srv.tokenRefreshCount != 1 {
		t.Fatalf("expected exactly 1 OAuth token refresh, got %d", srv.tokenRefreshCount)
	}
	// Verify refreshed token was persisted back to drive.conf!
	persisted, _ := os.ReadFile(confPath)
	if !strings.Contains(string(persisted), "fresh-token-v2") {
		t.Fatalf("expected refreshed token persisted to drive.conf, got:\n%s", string(persisted))
	}

	// 2. rcat + lsf + cat round-trip (including in-place update!)
	if rc, _, stderr := runDrive([]byte("secret-v1\n"), "rcat", "gdrive:vector-draw-secrets/hf_token"); rc != 0 {
		t.Fatalf("rcat failed: rc=%d stderr=%s", rc, stderr)
	}
	if rc, out, stderr := runDrive(nil, "lsf", "gdrive:vector-draw-secrets/hf_token"); rc != 0 || strings.TrimSpace(out) != "hf_token" {
		t.Fatalf("lsf file failed: rc=%d out=%q stderr=%s", rc, out, stderr)
	}
	if rc, out, stderr := runDrive(nil, "cat", "gdrive:vector-draw-secrets/hf_token"); rc != 0 || out != "secret-v1\n" {
		t.Fatalf("cat failed: rc=%d out=%q stderr=%s", rc, out, stderr)
	}
	// Update same file via rcat -> should update in-place!
	if rc, _, stderr := runDrive([]byte("secret-v2\n"), "rcat", "gdrive:vector-draw-secrets/hf_token"); rc != 0 {
		t.Fatalf("rcat update failed: rc=%d stderr=%s", rc, stderr)
	}
	if rc, out, _ := runDrive(nil, "cat", "gdrive:vector-draw-secrets/hf_token"); rc != 0 || out != "secret-v2\n" {
		t.Fatalf("cat after update failed: rc=%d out=%q", rc, out)
	}

	// 3. copy --include glob tests (exact patterns from vector-draw!)
	srv.seedFile("dataset/judged.jsonl", []byte("root-judged"))
	srv.seedFile("dataset/other.txt", []byte("ignore-me"))
	srv.seedFile("dataset/sft_svg600/train.jsonl", []byte("svg600-train"))
	srv.seedFile("dataset/sft_svg600/notes.txt", []byte("ignore-notes"))
	srv.seedFile("dataset/sft_names/test_unseen.jsonl", []byte("names-test"))
	srv.seedFile("dataset/sft_names/train.jsonl", []byte("ignore-names-train"))

	incOut := filepath.Join(tmp, "inc_out")
	rc, _, stderr := runDrive(nil, "copy", "gdrive:dataset", incOut,
		"--include", "judged.jsonl",
		"--include", "sft_svg600/*.jsonl",
		"--include", "sft*/test*.jsonl",
	)
	if rc != 0 {
		t.Fatalf("copy --include failed: rc=%d stderr=%s", rc, stderr)
	}
	for _, want := range []string{"judged.jsonl", "sft_svg600/train.jsonl", "sft_names/test_unseen.jsonl"} {
		if _, err := os.Stat(filepath.Join(incOut, want)); err != nil {
			t.Fatalf("expected included file %s to exist: %v", want, err)
		}
	}
	for _, reject := range []string{"other.txt", "sft_svg600/notes.txt", "sft_names/train.jsonl"} {
		if _, err := os.Stat(filepath.Join(incOut, reject)); err == nil {
			t.Fatalf("excluded/non-included file %s must NOT have been copied", reject)
		}
	}

	// 4. Large file (> 5 MiB) resumable chunked upload WITH injected HTTP 503 recovery
	//    + multi-connection HTTP Range download!
	bigSize := 6*1024*1024 + 12345 // > 5 MiB triggers resumable upload!
	bigBytes := make([]byte, bigSize)
	for i := range bigBytes {
		bigBytes[i] = byte((i*31 + 17) & 0xff)
	}
	wantSum := sha256.Sum256(bigBytes)
	bigSrc := filepath.Join(tmp, "model.gguf")
	if err := os.WriteFile(bigSrc, bigBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	srv.mu.Lock()
	srv.inject503Once = true
	srv.injected503Done = false
	srv.mu.Unlock()

	if rc, _, stderr := runDrive(nil, "copyto", bigSrc, "gdrive:models/model.gguf", "--drive-chunk-size", "2M", "--retries", "3"); rc != 0 {
		t.Fatalf("resumable chunked upload with 503 injection failed: rc=%d stderr=%s", rc, stderr)
	}
	if !srv.injected503Done {
		t.Fatalf("expected resumable upload to hit and recover from injected HTTP 503")
	}

	bigDst := filepath.Join(tmp, "model_dl.gguf")
	if rc, _, stderr := runDrive(nil, "copyto", "gdrive:models/model.gguf", bigDst, "--multi-thread-cutoff", "1M", "--multi-thread-streams", "4"); rc != 0 {
		t.Fatalf("multi-stream range download failed: rc=%d stderr=%s", rc, stderr)
	}
	gotBig, err := os.ReadFile(bigDst)
	if err != nil {
		t.Fatal(err)
	}
	if gotSum := sha256.Sum256(gotBig); gotSum != wantSum {
		t.Fatalf("multi-stream download SHA256 mismatch: got %x want %x (len=%d/%d)", gotSum, wantSum, len(gotBig), len(bigBytes))
	}
	if srv.rangeRequests < 2 {
		t.Fatalf("expected multi-stream download to issue >=2 HTTP Range requests, got %d", srv.rangeRequests)
	}

	// 5. Server-side O(1) move (remote -> remote)
	if rc, _, stderr := runDrive(nil, "moveto", "gdrive:models/model.gguf", "gdrive:archive/moved.gguf"); rc != 0 {
		t.Fatalf("moveto remote->remote failed: rc=%d stderr=%s", rc, stderr)
	}
	if srv.lookupPath("models/model.gguf") != nil {
		t.Fatalf("expected original path models/model.gguf to be moved away")
	}
	if moved := srv.lookupPath("archive/moved.gguf"); moved == nil || len(moved.Data) != bigSize {
		t.Fatalf("expected archive/moved.gguf with %d bytes, got %+v", bigSize, moved)
	}

	// 6. Full BuildStartBootstrapOpPython + colab-runner-sync end-to-end with NoDriveSync=false!
	//    Proves zero rclone usage, Drive restore, code.tar.gz unpack on top, dynamic unchanged skip,
	//    and sync deleting stale files WITHOUT touching excluded /.colab-runner/code.tar.gz!
	var tarBuf bytes.Buffer
	gzw := gzip.NewWriter(&tarBuf)
	tw := tar.NewWriter(gzw)
	addTar := func(name, body string) {
		hdr := &tar.Header{Name: name, Mode: 0o644, Size: int64(len(body)), ModTime: time.Now()}
		_ = tw.WriteHeader(hdr)
		_, _ = tw.Write([]byte(body))
	}
	addTar("scripts/train.py", "print('new-code')\n")
	addTar("scripts/unchanged.py", "print('stay-unchanged')\n")
	addTar("scripts/data[1].py", "print('bracket-unchanged')\n")
	_ = tw.Close()
	_ = gzw.Close()

	srv.seedFile("colab-work/e2e-drive/outputs/ckpt.bin", []byte("restored-checkpoint"))
	srv.seedFile("colab-work/e2e-drive/outputs/stale.bin", []byte("will-be-deleted"))
	srv.seedFile("colab-work/e2e-drive/scripts/train.py", []byte("print('old-code-must-be-overwritten')\n"))
	srv.seedFile("colab-work/e2e-drive/.colab-runner/code.tar.gz", tarBuf.Bytes())

	workdir := filepath.Join(tmp, "e2e_work")
	bootDir := filepath.Join(tmp, "e2e_boot")
	setupMarker := filepath.Join(tmp, "e2e_setup.sha256")
	syncBin := filepath.Join(tmp, "e2e_bin", "colab-runner-sync")
	installedDriveBin := filepath.Join(tmp, "e2e_bin", "colab-runner-drive")
	installedDriveConf := filepath.Join(tmp, "e2e_conf", "drive.conf")
	_ = os.MkdirAll(filepath.Dir(installedDriveConf), 0o700)
	_ = os.WriteFile(installedDriveConf, persisted, 0o600)

	// Fake tmux so bootstrap doesn't touch real host tmux
	fakeBinDir := filepath.Join(tmp, "e2e_fakebin")
	fakeTmuxState := filepath.Join(tmp, "e2e_tmux")
	_ = os.MkdirAll(fakeBinDir, 0o755)
	_ = os.MkdirAll(fakeTmuxState, 0o755)
	_ = os.WriteFile(filepath.Join(fakeBinDir, "flock"), []byte("#!/usr/bin/env bash\nexit 0\n"), 0o755)
	_ = os.WriteFile(filepath.Join(fakeBinDir, "tmux"), []byte(`#!/usr/bin/env bash
DIR="`+fakeTmuxState+`"
cmd="$1"; shift || true
case "$cmd" in
  has-session) shift; [ -f "$DIR/$1" ] && exit 0 || exit 1 ;;
  new-session) while [ $# -gt 0 ]; do [ "$1" = "-s" ] && { touch "$DIR/$2"; exit 0; }; shift; done ;;
  kill-session) shift; rm -f "$DIR/$1" ;;
esac
exit 0
`), 0o755)

	cfg := &config.RunConfig{
		Session:      "e2e-drive",
		Remote:       "gdrive:colab-work/e2e-drive",
		Cmd:          "echo hello",
		Workdir:      workdir,
		NoDriveSync:  false,
		SyncInterval: 300,
		RunID:        "run-e2e-drive",
		Excludes:     config.DefaultExcludes,
	}
	e2eEnv := append(baseEnv,
		"PATH="+fakeBinDir+":"+os.Getenv("PATH"),
		"COLAB_RUNNER_BOOTSTRAP_DIR="+bootDir,
		"COLAB_RUNNER_SETUP_MARKER="+setupMarker,
		"COLAB_RUNNER_SYNC_BIN="+syncBin,
		"COLAB_RUNNER_DRIVE_BIN="+installedDriveBin,
		"COLAB_RUNNER_DRIVE_CONF="+installedDriveConf,
		"COLAB_RUNNER_DRIVE_CONFIG="+installedDriveConf,
	)
	runPy := func(src string) string {
		t.Helper()
		cmd := exec.Command(py, "-")
		cmd.Env = e2eEnv
		cmd.Stdin = strings.NewReader(src)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("python bootstrap failed: %v\nout:\n%s", err, string(out))
		}
		return string(out)
	}

	opID := "op-drive-e2e"
	st, err := ParseBootstrapOpStatus(runPy(BuildStartBootstrapOpPython(cfg, BootstrapOptions{
		OpID:               opID,
		RcloneConfUploaded: true,
		HasNewCode:         true,
		JobLogFile:         "job-001.log",
	})))
	if err != nil {
		t.Fatalf("ParseBootstrapOpStatus(start): %v", err)
	}
	deadline := time.Now().Add(15 * time.Second)
	for st.Phase != "done" && st.Phase != "error" && time.Now().Before(deadline) {
		time.Sleep(100 * time.Millisecond)
		st, err = ParseBootstrapOpStatus(runPy(BuildPollBootstrapOpPython(opID, workdir)))
		if err != nil {
			t.Fatalf("poll: %v", err)
		}
	}
	if st.Phase != "done" {
		t.Fatalf("expected Drive bootstrap phase=done, got: %+v", st)
	}

	// Verify restored checkpoint AND new code archive winning on top of old Drive code!
	if b, err := os.ReadFile(filepath.Join(workdir, "outputs/ckpt.bin")); err != nil || string(b) != "restored-checkpoint" {
		t.Fatalf("expected restored outputs/ckpt.bin, got %q err=%v", string(b), err)
	}
	if b, err := os.ReadFile(filepath.Join(workdir, "scripts/train.py")); err != nil || string(b) != "print('new-code')\n" {
		t.Fatalf("expected code.tar.gz to overwrite old Drive scripts/train.py, got %q err=%v", string(b), err)
	}

	// Now mutate workdir and execute the generated colab-runner-sync script!
	_ = os.WriteFile(filepath.Join(workdir, "outputs/new_ckpt.bin"), []byte("fresh-weights"), 0o644)
	_ = os.WriteFile(filepath.Join(workdir, "scripts/train.py"), []byte("print('modified-on-vm')\n"), 0o644)
	_ = os.MkdirAll(filepath.Join(workdir, "__pycache__"), 0o755)
	_ = os.WriteFile(filepath.Join(workdir, "__pycache__/skip.pyc"), []byte("pyc"), 0o644)
	_ = os.Remove(filepath.Join(workdir, "outputs/stale.bin"))

	syncCmd := exec.Command("bash", syncBin)
	syncCmd.Env = e2eEnv
	if out, err := syncCmd.CombinedOutput(); err != nil {
		t.Fatalf("colab-runner-sync failed: %v\nout:\n%s", err, string(out))
	}

	if got := srv.lookupPath("colab-work/e2e-drive/outputs/new_ckpt.bin"); got == nil || string(got.Data) != "fresh-weights" {
		t.Fatalf("expected new_ckpt.bin synced to Drive, got %+v", got)
	}
	if got := srv.lookupPath("colab-work/e2e-drive/scripts/train.py"); got == nil || string(got.Data) != "print('modified-on-vm')\n" {
		t.Fatalf("expected modified scripts/train.py synced to Drive, got %+v", got)
	}
	if got := srv.lookupPath("colab-work/e2e-drive/__pycache__/skip.pyc"); got != nil {
		t.Fatalf("excluded __pycache__/skip.pyc must NOT be uploaded")
	}
	if got := srv.lookupPath("colab-work/e2e-drive/outputs/stale.bin"); got != nil {
		t.Fatalf("expected deleted local outputs/stale.bin to be trashed by sync")
	}
	if got := srv.lookupPath("colab-work/e2e-drive/.colab-runner/code.tar.gz"); got == nil {
		t.Fatalf("CRITICAL: sync MUST preserve excluded /.colab-runner/code.tar.gz on Drive!")
	}
	srv.mu.Lock()
	unchangedUploads := srv.uploadCallsByName["unchanged.py"]
	bracketUploads := srv.uploadCallsByName["data[1].py"]
	srv.mu.Unlock()
	if unchangedUploads != 0 {
		t.Fatalf("expected unchanged.py to be skipped via DYN_EXCLUDES, got %d uploads", unchangedUploads)
	}
	if bracketUploads != 0 {
		t.Fatalf("expected data[1].py (literal glob metachar) to be skipped via escaped DYN_EXCLUDES, got %d uploads", bracketUploads)
	}
}

func TestDriveCLIRegressionHardening(t *testing.T) {
	py, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 not found")
	}

	srv := newMockDriveServer(t)
	tmp := t.TempDir()
	driveBin := filepath.Join(tmp, "colab-runner-drive")
	if err := os.WriteFile(driveBin, []byte(BuildDriveCLIScript()), 0o755); err != nil {
		t.Fatalf("write driveBin: %v", err)
	}

	confPath := filepath.Join(tmp, "drive.conf")
	writeConf := func(path, content string) {
		t.Helper()
		if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
			t.Fatalf("write conf %s: %v", path, err)
		}
	}
	writeConf(confPath, `[gdrive]
type = drive
client_id = test-client-id
client_secret = test-client-secret
token = {"access_token":"fresh-token-v1","token_type":"Bearer","refresh_token":"test-refresh-tok","expiry":"2099-01-01T00:00:00Z"}
`)

	baseEnv := append(os.Environ(),
		"COLAB_RUNNER_DRIVE_API_BASE="+srv.srv.URL+"/drive/v3",
		"COLAB_RUNNER_DRIVE_UPLOAD_BASE="+srv.srv.URL+"/upload/drive/v3",
		"COLAB_RUNNER_DRIVE_TOKEN_URL="+srv.srv.URL+"/oauth/token",
		"COLAB_RUNNER_DRIVE_CONFIG="+confPath,
	)
	runDriveEnv := func(env []string, dir string, stdin []byte, args ...string) (int, string, string) {
		t.Helper()
		cmd := exec.Command(py, append([]string{driveBin}, args...)...)
		cmd.Env = env
		if dir != "" {
			cmd.Dir = dir
		}
		if stdin != nil {
			cmd.Stdin = bytes.NewReader(stdin)
		}
		var outBuf, errBuf bytes.Buffer
		cmd.Stdout = &outBuf
		cmd.Stderr = &errBuf
		err := cmd.Run()
		rc := 0
		if err != nil {
			if ee, ok := err.(*exec.ExitError); ok {
				rc = ee.ExitCode()
			} else {
				t.Fatalf("exec error: %v", err)
			}
		}
		return rc, outBuf.String(), errBuf.String()
	}
	runDrive := func(stdin []byte, args ...string) (int, string, string) {
		return runDriveEnv(baseEnv, "", stdin, args...)
	}

	// --- H1: 401 on last retry attempt (retries=1, low-level-retries=0) must refresh & succeed, never truncate! ---
	smallPayload := bytes.Repeat([]byte("H1-SINGLE-OK!"), 1024)
	srv.seedFile("h1/small.bin", smallPayload)
	srv.mu.Lock()
	srv.forceDownload401Once = true
	srv.forcedDownload401Done = false
	srv.mu.Unlock()

	h1SmallDst := filepath.Join(tmp, "h1_small.bin")
	if rc, _, stderr := runDrive(nil, "copyto", "gdrive:h1/small.bin", h1SmallDst, "--retries", "1", "--low-level-retries", "0"); rc != 0 {
		t.Fatalf("H1 single download 401 on last attempt failed: rc=%d stderr=%s", rc, stderr)
	}
	if got, err := os.ReadFile(h1SmallDst); err != nil || !bytes.Equal(got, smallPayload) {
		t.Fatalf("H1 single download corrupted/truncated: len=%d want=%d err=%v", len(got), len(smallPayload), err)
	}

	// Multi-stream range download with 401 on last attempt
	bigPayload := make([]byte, 2*1024*1024+777)
	for i := range bigPayload {
		bigPayload[i] = byte((i*13 + 7) & 0xff)
	}
	srv.seedFile("h1/big.bin", bigPayload)
	srv.mu.Lock()
	srv.forceDownload401Once = true
	srv.forcedDownload401Done = false
	srv.mu.Unlock()

	h1BigDst := filepath.Join(tmp, "h1_big.bin")
	if rc, _, stderr := runDrive(nil, "copyto", "gdrive:h1/big.bin", h1BigDst,
		"--multi-thread-cutoff", "1M", "--multi-thread-streams", "2",
		"--retries", "1", "--low-level-retries", "0"); rc != 0 {
		t.Fatalf("H1 range download 401 on last attempt failed: rc=%d stderr=%s", rc, stderr)
	}
	if got, err := os.ReadFile(h1BigDst); err != nil || !bytes.Equal(got, bigPayload) {
		t.Fatalf("H1 range download corrupted/truncated: len=%d want=%d err=%v", len(got), len(bigPayload), err)
	}

	// Unrecoverable 401 (no refresh token) MUST fail loudly and NEVER leave a 0-byte or sparse file at dst!
	badConf := filepath.Join(tmp, "bad_no_refresh.conf")
	writeConf(badConf, `[gdrive]
type = drive
token = {"access_token":"definitely-invalid","token_type":"Bearer","expiry":"2099-01-01T00:00:00Z"}
`)
	h1FailDst := filepath.Join(tmp, "h1_must_not_exist.bin")
	if rc, _, _ := runDrive(nil, "copyto", "gdrive:h1/small.bin", h1FailDst, "--config", badConf, "--retries", "1", "--low-level-retries", "0"); rc == 0 {
		t.Fatalf("expected unrecoverable 401 download to fail, got rc=0")
	}
	if _, err := os.Stat(h1FailDst); err == nil {
		t.Fatalf("unrecoverable 401 download must NOT create destination file")
	}

	// --- H1: Post-download MD5 mismatch on multi-stream download must fail and not replace dst ---
	srv.mu.Lock()
	srv.corruptRangeByteOnce = true
	srv.corruptedRangeByteDone = false
	srv.mu.Unlock()
	md5FailDst := filepath.Join(tmp, "md5_fail.bin")
	if rc, _, stderr := runDrive(nil, "copyto", "gdrive:h1/big.bin", md5FailDst,
		"--multi-thread-cutoff", "1M", "--multi-thread-streams", "2",
		"--retries", "1", "--low-level-retries", "0"); rc == 0 || !strings.Contains(stderr, "MD5 mismatch") {
		t.Fatalf("expected multi-stream MD5 mismatch failure, got rc=%d stderr=%s", rc, stderr)
	}
	if _, err := os.Stat(md5FailDst); err == nil {
		t.Fatalf("corrupted multi-stream download must NOT replace dst")
	}
	if matches, _ := filepath.Glob(filepath.Join(tmp, ".colab_dl_*.partial")); len(matches) != 0 {
		t.Fatalf("expected .colab_dl_*.partial temp file cleaned up on error, found %v", matches)
	}

	// --- M7: Non-206 HTTP 200 with huge Content-Length on Range request must fail cleanly without OOM ---
	srv.mu.Lock()
	srv.ignoreRangeHeader = true
	srv.mu.Unlock()
	m7Dst := filepath.Join(tmp, "m7_fail.bin")
	rc, _, stderr := runDrive(nil, "copyto", "gdrive:h1/big.bin", m7Dst,
		"--multi-thread-cutoff", "1M", "--multi-thread-streams", "2",
		"--retries", "1", "--low-level-retries", "0")
	srv.mu.Lock()
	srv.ignoreRangeHeader = false
	srv.mu.Unlock()
	if rc == 0 || !strings.Contains(stderr, "ignored Range header") {
		t.Fatalf("M7 expected clean Range-ignored error, got rc=%d stderr=%s", rc, stderr)
	}

	// --- M1: Shared Drive (team_drive) without explicit root_folder_id uses team_drive as root ---
	srv.mu.Lock()
	srv.items["TD-99999"] = &mockDriveItem{
		ID:       "TD-99999",
		Name:     "SharedTeamDrive",
		MimeType: "application/vnd.google-apps.folder",
		ModTime:  time.Now().UTC(),
	}
	srv.items["td-file-1"] = &mockDriveItem{
		ID:       "td-file-1",
		Name:     "weights.bin",
		MimeType: "application/octet-stream",
		Parents:  []string{"TD-99999"},
		Data:     []byte("shared-drive-data"),
		ModTime:  time.Now().UTC(),
	}
	curValidTok := srv.validToken
	srv.mu.Unlock()

	tdConf := filepath.Join(tmp, "teamdrive.conf")
	writeConf(tdConf, fmt.Sprintf(`[gdrive]
type = drive
client_id = test-client-id
client_secret = test-client-secret
team_drive = TD-99999
token = {"access_token":%q,"token_type":"Bearer","refresh_token":"test-refresh-tok","expiry":"2099-01-01T00:00:00Z"}
`, curValidTok))
	if rc, out, stderr := runDrive(nil, "cat", "gdrive:weights.bin", "--config", tdConf); rc != 0 || out != "shared-drive-data" {
		t.Fatalf("M1 Shared Drive cat failed: rc=%d out=%q stderr=%s", rc, out, stderr)
	}
	srv.mu.Lock()
	lastQ := srv.lastListQuery
	srv.mu.Unlock()
	if !strings.Contains(lastQ, "corpora=drive") || !strings.Contains(lastQ, "driveId=TD-99999") || !strings.Contains(lastQ, "TD-99999") {
		t.Fatalf("M1 expected corpora=drive & driveId=TD-99999 in list query, got %q", lastQ)
	}

	// --- M2: API HTTP 404 must exit 1 (NOT 3), distinct from missing path (exit 3) ---
	srv.mu.Lock()
	srv.injectList404Once = true
	srv.mu.Unlock()
	if rc, _, stderr := runDrive(nil, "lsf", "gdrive:h1/small.bin"); rc != 1 {
		t.Fatalf("M2 expected API HTTP 404 to exit 1 (NOT 3), got rc=%d stderr=%s", rc, stderr)
	}

	// --- M6: Resumable upload 308 without Range resets to 0 + 401 during _query_resumable_offset ---
	resData := make([]byte, 6*1024*1024+54321)
	for i := range resData {
		resData[i] = byte((i*17 + 3) & 0xff)
	}
	resSrc := filepath.Join(tmp, "resumable_m6.bin")
	if err := os.WriteFile(resSrc, resData, 0o644); err != nil {
		t.Fatal(err)
	}
	srv.mu.Lock()
	srv.inject308NoRangeOnce = true
	srv.injected308NoRangeDone = false
	srv.inject503Once = true
	srv.injected503Done = false
	srv.injectQueryOffset401Once = true
	srv.injectedQuery401Done = false
	srv.mu.Unlock()
	if rc, _, stderr := runDrive(nil, "copyto", resSrc, "gdrive:m6/resumable.bin", "--drive-chunk-size", "2M", "--retries", "3"); rc != 0 {
		t.Fatalf("M6 resumable upload (308 no-Range + 503 + query-401) failed: rc=%d stderr=%s", rc, stderr)
	}
	if !srv.injected308NoRangeDone || !srv.injected503Done || !srv.injectedQuery401Done {
		t.Fatalf("M6 expected all 3 fault injections hit: 308=%v 503=%v q401=%v",
			srv.injected308NoRangeDone, srv.injected503Done, srv.injectedQuery401Done)
	}
	gotRes := srv.lookupPath("m6/resumable.bin")
	if gotRes == nil || sha256.Sum256(gotRes.Data) != sha256.Sum256(resData) {
		t.Fatalf("M6 resumable upload data corrupted after 308-without-Range recovery!")
	}

	// --- Streaming rcat > 5 MiB (exercises spill-to-temp resumable path without OOM) ---
	if rc, _, stderr := runDrive(resData, "rcat", "gdrive:m6/rcat_big.bin", "--drive-chunk-size", "2M"); rc != 0 {
		t.Fatalf("large streaming rcat failed: rc=%d stderr=%s", rc, stderr)
	}
	gotRcat := srv.lookupPath("m6/rcat_big.bin")
	if gotRcat == nil || sha256.Sum256(gotRcat.Data) != sha256.Sum256(resData) {
		t.Fatalf("large streaming rcat SHA256 mismatch")
	}

	// --- M3 + M4 + M5: Symlinks skipped by default, followed with -L; unreadable dir disables delete; .colab_dl_*.partial excluded ---
	symSrc := filepath.Join(tmp, "sym_src")
	outsideDir := filepath.Join(tmp, "outside_secret")
	_ = os.MkdirAll(symSrc, 0o755)
	_ = os.MkdirAll(outsideDir, 0o755)
	_ = os.WriteFile(filepath.Join(symSrc, "real.txt"), []byte("real"), 0o644)
	_ = os.WriteFile(filepath.Join(symSrc, ".colab_dl_leftover.partial"), []byte("partial"), 0o644)
	_ = os.WriteFile(filepath.Join(outsideDir, "secret.txt"), []byte("outside-secret"), 0o644)
	_ = os.Symlink(filepath.Join(symSrc, "real.txt"), filepath.Join(symSrc, "link.txt"))
	_ = os.Symlink(outsideDir, filepath.Join(symSrc, "linkdir"))

	if rc, _, stderr := runDrive(nil, "sync", symSrc, "gdrive:symtest", "--exclude", "**/.colab_dl_*.partial"); rc != 0 {
		t.Fatalf("M4 sync without -L failed: rc=%d stderr=%s", rc, stderr)
	}
	if srv.lookupPath("symtest/real.txt") == nil {
		t.Fatalf("expected real.txt uploaded")
	}
	if srv.lookupPath("symtest/link.txt") != nil || srv.lookupPath("symtest/linkdir/secret.txt") != nil {
		t.Fatalf("M4 symlinks must be skipped by default during sync")
	}
	if srv.lookupPath("symtest/.colab_dl_leftover.partial") != nil {
		t.Fatalf("M3 leftover .colab_dl_*.partial must be excluded")
	}
	if rc, _, stderr := runDrive(nil, "copy", "-L", symSrc, "gdrive:symtest_follow", "--exclude", "**/.colab_dl_*.partial"); rc != 0 {
		t.Fatalf("M4 copy with -L failed: rc=%d stderr=%s", rc, stderr)
	}
	if srv.lookupPath("symtest_follow/link.txt") == nil || srv.lookupPath("symtest_follow/linkdir/secret.txt") == nil {
		t.Fatalf("M4 expected -L/--copy-links to follow symlinks")
	}

	// M5 unreadable dir disables remote deletions (skip only if root)
	if os.Geteuid() != 0 {
		m5Dir := filepath.Join(tmp, "m5_walk_err")
		lockedSub := filepath.Join(m5Dir, "locked")
		_ = os.MkdirAll(lockedSub, 0o755)
		_ = os.WriteFile(filepath.Join(m5Dir, "keep.txt"), []byte("keep"), 0o644)
		_ = os.WriteFile(filepath.Join(lockedSub, "inside.txt"), []byte("inside"), 0o644)
		srv.seedFile("m5remote/stale_must_survive.txt", []byte("do-not-delete-on-walk-error"))
		if err := os.Chmod(lockedSub, 0o000); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = os.Chmod(lockedSub, 0o755) })
		rc, _, _ := runDrive(nil, "sync", m5Dir, "gdrive:m5remote")
		_ = os.Chmod(lockedSub, 0o755)
		if rc == 0 {
			t.Fatalf("M5 expected non-zero exit when a local directory is unreadable")
		}
		if srv.lookupPath("m5remote/stale_must_survive.txt") == nil {
			t.Fatalf("M5 sync MUST NOT delete remote files when os.walk encountered errors")
		}
	}

	// --- Low: Brace globs (*.{pt,bin}), literal bracket escaping in $DYN_EXCLUDES, timestamp filename, path traversal, same-remote sync delete ---
	srv.seedFile("globs/model.pt", []byte("pt"))
	srv.seedFile("globs/weights.bin", []byte("bin"))
	srv.seedFile("globs/ignore.txt", []byte("txt"))
	srv.seedFile("globs/data[1].py", []byte("bracket-file"))
	globOut := filepath.Join(tmp, "glob_out")
	if rc, _, stderr := runDrive(nil, "copy", "gdrive:globs", globOut,
		"--include", "*.{pt,bin}",
		"--exclude", `/data\[1\].py`,
	); rc != 0 {
		t.Fatalf("brace glob copy failed: rc=%d stderr=%s", rc, stderr)
	}
	if _, err := os.Stat(filepath.Join(globOut, "model.pt")); err != nil {
		t.Fatalf("expected brace glob to include model.pt")
	}
	if _, err := os.Stat(filepath.Join(globOut, "weights.bin")); err != nil {
		t.Fatalf("expected brace glob to include weights.bin")
	}
	if _, err := os.Stat(filepath.Join(globOut, "ignore.txt")); err == nil {
		t.Fatalf("brace glob must not include ignore.txt")
	}
	// Verify escaped literal bracket exclude excludes ONLY data[1].py (not data1.py)
	srv.seedFile("globs/data1.py", []byte("not-bracket"))
	escOut := filepath.Join(tmp, "esc_out")
	if rc, _, stderr := runDrive(nil, "copy", "gdrive:globs", escOut, "--exclude", `/data\[1\].py`); rc != 0 {
		t.Fatalf("escaped bracket exclude failed: rc=%d stderr=%s", rc, stderr)
	}
	if _, err := os.Stat(filepath.Join(escOut, "data[1].py")); err == nil {
		t.Fatalf("escaped literal /data\\[1\\].py must exclude data[1].py")
	}
	if _, err := os.Stat(filepath.Join(escOut, "data1.py")); err != nil {
		t.Fatalf("escaped literal /data\\[1\\].py must NOT exclude data1.py")
	}

	// Timestamp local filename must NOT be treated as a remote path!
	tsDir := filepath.Join(tmp, "ts_dir")
	_ = os.MkdirAll(tsDir, 0o755)
	_ = os.WriteFile(filepath.Join(tsDir, "2024-01-01T00:00.log"), []byte("ts-log"), 0o644)
	if rc, out, stderr := runDriveEnv(baseEnv, tsDir, nil, "lsf", "2024-01-01T00:00.log"); rc != 0 || strings.TrimSpace(out) != "2024-01-01T00:00.log" {
		t.Fatalf("timestamp filename misclassified as remote: rc=%d out=%q stderr=%s", rc, out, stderr)
	}

	// Path traversal in Drive filename must NEVER escape dst
	srv.mu.Lock()
	travParent := srv.ensureFolderLocked("trav")
	srv.items["evil-trav"] = &mockDriveItem{
		ID:       "evil-trav",
		Name:     "../../escaped_pwn.txt",
		MimeType: "application/octet-stream",
		Parents:  []string{travParent},
		Data:     []byte("evil"),
		ModTime:  time.Now().UTC(),
	}
	srv.items["safe-trav"] = &mockDriveItem{
		ID:       "safe-trav",
		Name:     "ok.txt",
		MimeType: "application/octet-stream",
		Parents:  []string{travParent},
		Data:     []byte("ok"),
		ModTime:  time.Now().UTC(),
	}
	srv.mu.Unlock()
	travOut := filepath.Join(tmp, "trav_sub", "dst")
	if rc, _, stderr := runDrive(nil, "copy", "gdrive:trav", travOut); rc != 0 {
		t.Fatalf("traversal safety copy failed: rc=%d stderr=%s", rc, stderr)
	}
	if _, err := os.Stat(filepath.Join(tmp, "escaped_pwn.txt")); err == nil {
		t.Fatalf("CRITICAL: path traversal escaped destination directory!")
	}
	if _, err := os.Stat(filepath.Join(travOut, "ok.txt")); err != nil {
		t.Fatalf("expected safe ok.txt downloaded alongside skipped unsafe entry")
	}

	// Same-remote sync deletes extraneous destination files
	srv.seedFile("sr_src/a.txt", []byte("a"))
	srv.seedFile("sr_dst/a.txt", []byte("old-a"))
	srv.seedFile("sr_dst/extra.txt", []byte("delete-me"))
	if rc, _, stderr := runDrive(nil, "sync", "gdrive:sr_src", "gdrive:sr_dst"); rc != 0 {
		t.Fatalf("same-remote sync failed: rc=%d stderr=%s", rc, stderr)
	}
	if got := srv.lookupPath("sr_dst/a.txt"); got == nil || string(got.Data) != "a" {
		t.Fatalf("expected sr_dst/a.txt updated, got %+v", got)
	}
	if srv.lookupPath("sr_dst/extra.txt") != nil {
		t.Fatalf("expected same-remote sync to delete extraneous sr_dst/extra.txt")
	}

	// Default config lookup without COLAB_RUNNER_DRIVE_CONFIG (via HOME/.config/rclone/rclone.conf)
	fakeHome := filepath.Join(tmp, "fake_home")
	_ = os.MkdirAll(filepath.Join(fakeHome, ".config", "rclone"), 0o700)
	curConfBytes, _ := os.ReadFile(confPath)
	_ = os.WriteFile(filepath.Join(fakeHome, ".config", "rclone", "rclone.conf"), curConfBytes, 0o600)
	noCfgEnv := []string{
		"PATH=" + os.Getenv("PATH"),
		"HOME=" + fakeHome,
		"COLAB_RUNNER_DRIVE_API_BASE=" + srv.srv.URL + "/drive/v3",
		"COLAB_RUNNER_DRIVE_UPLOAD_BASE=" + srv.srv.URL + "/upload/drive/v3",
		"COLAB_RUNNER_DRIVE_TOKEN_URL=" + srv.srv.URL + "/oauth/token",
	}
	// Note: if host happens to have /root/.config/... readable, skip this sub-assertion; on macOS /root is empty.
	if _, err := os.Stat("/root/.config/colab-runner/drive.conf"); err != nil {
		if rc, out, stderr := runDriveEnv(noCfgEnv, "", nil, "lsf", "gdrive:sr_src/a.txt"); rc != 0 || strings.TrimSpace(out) != "a.txt" {
			t.Fatalf("default config fallback (~/.config/rclone/rclone.conf) failed: rc=%d out=%q stderr=%s", rc, out, stderr)
		}
	}

	// --- M-A: Fail fast in Python CLI when refresh_token is present without client_id/client_secret ---
	noClientIDConf := filepath.Join(tmp, "default_rclone_no_cid.conf")
	writeConf(noClientIDConf, `[gdrive]
type = drive
token = {"access_token":"still-valid-for-1h","token_type":"Bearer","refresh_token":"test-refresh-tok","expiry":"2099-01-01T00:00:00Z"}
`)
	if rc, _, stderr := runDrive(nil, "lsf", "gdrive:h1/small.bin", "--config", noClientIDConf); rc == 0 || !strings.Contains(stderr, "missing client_id") || !strings.Contains(stderr, "rclone config update") {
		t.Fatalf("M-A Python CLI must fail fast when refresh_token has no client_id/client_secret: rc=%d stderr=%s", rc, stderr)
	}
	noSecretJSONConf := filepath.Join(tmp, "json_no_secret.conf")
	writeConf(noSecretJSONConf, `{"client_id":"only-id","refresh_token":"test-refresh-tok","access_token":"tok"}`)
	if rc, _, stderr := runDrive(nil, "lsf", "gdrive:h1/small.bin", "--config", noSecretJSONConf); rc == 0 || !strings.Contains(stderr, "missing client_id") {
		t.Fatalf("M-A JSON config must fail fast when client_secret is missing: rc=%d stderr=%s", rc, stderr)
	}

	// --- Low 1: Valid rclone remote names (leading digit, space, plus) are recognized as remotes ---
	specialRemConf := filepath.Join(tmp, "special_remotes.conf")
	writeConf(specialRemConf, fmt.Sprintf(`[2gdrive]
type = drive
client_id = test-client-id
client_secret = test-client-secret
token = {"access_token":%q,"token_type":"Bearer","refresh_token":"test-refresh-tok","expiry":"2099-01-01T00:00:00Z"}

[my drive]
type = drive
client_id = test-client-id
client_secret = test-client-secret
token = {"access_token":%q,"token_type":"Bearer","refresh_token":"test-refresh-tok","expiry":"2099-01-01T00:00:00Z"}

[g+d]
type = drive
client_id = test-client-id
client_secret = test-client-secret
token = {"access_token":%q,"token_type":"Bearer","refresh_token":"test-refresh-tok","expiry":"2099-01-01T00:00:00Z"}
`, srv.validToken, srv.validToken, srv.validToken))
	for _, spec := range []string{"2gdrive:h1/small.bin", "my drive:h1/small.bin", "g+d:h1/small.bin"} {
		if rc, out, stderr := runDrive(nil, "lsf", spec, "--config", specialRemConf); rc != 0 || strings.TrimSpace(out) != "small.bin" {
			t.Fatalf("Low-1 valid remote name %q failed: rc=%d out=%q stderr=%s", spec, rc, out, stderr)
		}
	}

	// --- Low 5: Downloaded files should not be locked down to 0600 (should respect normal umask) ---
	if fi, err := os.Stat(h1SmallDst); err != nil {
		t.Fatalf("stat downloaded file: %v", err)
	} else if fi.Mode().Perm() == 0o600 {
		t.Fatalf("Low-5 downloaded file mode should respect umask (not mkstemp 0600), got %#o", fi.Mode().Perm())
	}
}

func TestValidateDriveConfig(t *testing.T) {
	tmp := t.TempDir()

	// Valid INI config with client_id + client_secret + refresh_token
	okINI := filepath.Join(tmp, "ok.conf")
	_ = os.WriteFile(okINI, []byte("[gdrive]\ntype = drive\nclient_id = cid\nclient_secret = csec\ntoken = {\"access_token\":\"a\",\"refresh_token\":\"r\"}\n"), 0o600)
	if err := ValidateDriveConfig(okINI, "gdrive:colab-work/s1"); err != nil {
		t.Fatalf("expected valid INI config to pass, got: %v", err)
	}

	// Default rclone config missing client_id/client_secret MUST fail fast!
	badINI := filepath.Join(tmp, "default_no_cid.conf")
	_ = os.WriteFile(badINI, []byte("[gdrive]\ntype = drive\ntoken = {\"access_token\":\"a\",\"refresh_token\":\"r\"}\n"), 0o600)
	if err := ValidateDriveConfig(badINI, "gdrive:colab-work/s1"); err == nil || !strings.Contains(err.Error(), "missing client_id") || !strings.Contains(err.Error(), "rclone config update gdrive") {
		t.Fatalf("expected missing client_id/client_secret INI error, got: %v", err)
	}

	// Missing client_secret only MUST also fail fast!
	noSecINI := filepath.Join(tmp, "no_secret.conf")
	_ = os.WriteFile(noSecINI, []byte("[myrem]\ntype = drive\nclient_id = cid\ntoken = {\"access_token\":\"a\",\"refresh_token\":\"r\"}\n"), 0o600)
	if err := ValidateDriveConfig(noSecINI, "myrem:bucket"); err == nil || !strings.Contains(err.Error(), "rclone config update myrem") {
		t.Fatalf("expected missing client_secret INI error, got: %v", err)
	}

	// JSON config missing client_id MUST fail fast; JSON config with both passes!
	badJSON := filepath.Join(tmp, "bad.json")
	_ = os.WriteFile(badJSON, []byte(`{"access_token":"a","refresh_token":"r"}`), 0o600)
	if err := ValidateDriveConfig(badJSON, "gdrive:x"); err == nil || !strings.Contains(err.Error(), "missing client_id") {
		t.Fatalf("expected missing client_id JSON error, got: %v", err)
	}
	okJSON := filepath.Join(tmp, "ok.json")
	_ = os.WriteFile(okJSON, []byte(`{"client_id":"cid","client_secret":"csec","access_token":"a","refresh_token":"r"}`), 0o600)
	if err := ValidateDriveConfig(okJSON, "gdrive:x"); err != nil {
		t.Fatalf("expected valid JSON config to pass, got: %v", err)
	}

	// Missing file fails cleanly
	if err := ValidateDriveConfig(filepath.Join(tmp, "nope.conf"), "gdrive:x"); err == nil || !strings.Contains(err.Error(), "drive config not found") {
		t.Fatalf("expected missing file error, got: %v", err)
	}
}

func TestCheckDriveOAuthHealth(t *testing.T) {
	var (
		mu        sync.Mutex
		mode      = "ok"
		callCount int
		lastForm  string
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		mu.Lock()
		callCount++
		lastForm = string(body)
		curMode := mode
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		switch curMode {
		case "ok":
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"access_token":"fresh-access","expires_in":3599,"token_type":"Bearer"}`))
		case "invalid_grant":
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":"invalid_grant","error_description":"Token has been expired or revoked."}`))
		case "503":
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = w.Write([]byte(`{"error":"temporarily_unavailable"}`))
		case "401":
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = w.Write([]byte(`{"error":"invalid_client","error_description":"Unauthorized"}`))
		case "403":
			w.WriteHeader(http.StatusForbidden)
			_, _ = w.Write([]byte(`non-json forbidden body from proxy`))
		case "429":
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte(`{"error":"rate_limit"}`))
		case "200_no_token":
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"token_type":"Bearer"}`))
		}
	}))
	defer srv.Close()

	t.Setenv("COLAB_RUNNER_DRIVE_TOKEN_URL", srv.URL)
	tmp := t.TempDir()

	// 1. Healthy INI config returns nil and does NOT mutate the file.
	okConf := filepath.Join(tmp, "ok.conf")
	okRaw := "[gdrive]\ntype = drive\nclient_id = cid-1\nclient_secret = csec-1\ntoken = {\"access_token\":\"old\",\"refresh_token\":\"rtok-1\"}\n"
	if err := os.WriteFile(okConf, []byte(okRaw), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := CheckDriveOAuthHealth(t.Context(), okConf, "gdrive:colab-work/s1"); err != nil {
		t.Fatalf("expected healthy OAuth check, got: %v", err)
	}
	afterRaw, _ := os.ReadFile(okConf)
	if string(afterRaw) != okRaw {
		t.Fatalf("CheckDriveOAuthHealth must be read-only and never mutate confPath")
	}
	mu.Lock()
	gotForm := lastForm
	mu.Unlock()
	if !strings.Contains(gotForm, "grant_type=refresh_token") || !strings.Contains(gotForm, "client_id=cid-1") || !strings.Contains(gotForm, "refresh_token=rtok-1") {
		t.Fatalf("unexpected OAuth refresh form: %q", gotForm)
	}

	// 2. HTTP 400 invalid_grant returns permanent DriveAuthError matching ErrDriveAuthExpired.
	mu.Lock()
	mode = "invalid_grant"
	mu.Unlock()
	err := CheckDriveOAuthHealth(t.Context(), okConf, "gdrive:colab-work/s1")
	if err == nil || !errors.Is(err, ErrDriveAuthExpired) {
		t.Fatalf("expected ErrDriveAuthExpired on invalid_grant, got: %v", err)
	}
	var authErr *DriveAuthError
	if !errors.As(err, &authErr) || !authErr.Permanent || !strings.Contains(err.Error(), "rclone config reconnect gdrive:") {
		t.Fatalf("expected permanent DriveAuthError with reconnect guidance, got: %#v (%v)", authErr, err)
	}

	// 3. HTTP 503 returns non-permanent DriveAuthError (NOT ErrDriveAuthExpired).
	mu.Lock()
	mode = "503"
	mu.Unlock()
	err = CheckDriveOAuthHealth(t.Context(), okConf, "gdrive:colab-work/s1")
	if err == nil {
		t.Fatalf("expected transient error on HTTP 503")
	}
	if errors.Is(err, ErrDriveAuthExpired) {
		t.Fatalf("HTTP 503 must NOT match ErrDriveAuthExpired, got: %v", err)
	}
	var transErr *DriveAuthError
	if !errors.As(err, &transErr) || transErr.Permanent {
		t.Fatalf("expected non-permanent DriveAuthError on HTTP 503, got: %#v", transErr)
	}

	// 4. Stub config without refresh_token and non-drive (s3) config return nil without calling server.
	mu.Lock()
	beforeCalls := callCount
	mu.Unlock()
	stubConf := filepath.Join(tmp, "stub.conf")
	_ = os.WriteFile(stubConf, []byte("[gdrive]\ntype = drive\n"), 0o600)
	if err := CheckDriveOAuthHealth(t.Context(), stubConf, "gdrive:x"); err != nil {
		t.Fatalf("stub config without refresh_token should return nil, got: %v", err)
	}
	s3Conf := filepath.Join(tmp, "s3.conf")
	_ = os.WriteFile(s3Conf, []byte("[r2]\ntype = s3\n"), 0o600)
	if err := CheckDriveOAuthHealth(t.Context(), s3Conf, "r2:bucket/path"); err != nil {
		t.Fatalf("non-drive config should return nil, got: %v", err)
	}
	mu.Lock()
	afterCalls := callCount
	mu.Unlock()
	if afterCalls != beforeCalls {
		t.Fatalf("expected 0 HTTP calls for stub/non-drive configs, got %d", afterCalls-beforeCalls)
	}

	// 5. Missing client_id returns permanent DriveAuthError with accurate `rclone config update` fix (NOT `reconnect`),
	//    and missing file returns accurate `drive config not found` error (no secrets leaked!).
	noCidConf := filepath.Join(tmp, "nocid.conf")
	_ = os.WriteFile(noCidConf, []byte("[gdrive]\ntype = drive\ntoken = {\"refresh_token\":\"rt-secret-999\"}\n"), 0o600)
	err = CheckDriveOAuthHealth(t.Context(), noCidConf, "gdrive:x")
	if err == nil || !errors.Is(err, ErrDriveAuthExpired) {
		t.Fatalf("expected permanent ErrDriveAuthExpired for missing client_id, got: %v", err)
	}
	if !strings.Contains(err.Error(), "rclone config update gdrive") || strings.Contains(err.Error(), "rclone config reconnect") {
		t.Fatalf("missing_client_id error must direct user to `rclone config update`, got: %v", err)
	}
	if strings.Contains(err.Error(), "rt-secret-999") {
		t.Fatalf("secret leaked in missing_client_id error: %v", err)
	}
	err = CheckDriveOAuthHealth(t.Context(), filepath.Join(tmp, "missing.conf"), "gdrive:x")
	if err == nil || !errors.Is(err, ErrDriveAuthExpired) || !strings.Contains(err.Error(), "drive config not found") {
		t.Fatalf("expected accurate missing-file error, got: %v", err)
	}

	// 6. Classification of 401 (permanent), 403 non-JSON (permanent, no secret leak), 429 (transient), 200 without access_token (transient).
	for _, tc := range []struct {
		mode      string
		permanent bool
	}{
		{"401", true},
		{"403", true},
		{"429", false},
		{"200_no_token", false},
	} {
		mu.Lock()
		mode = tc.mode
		mu.Unlock()
		err := CheckDriveOAuthHealth(t.Context(), okConf, "gdrive:colab-work/s1")
		if err == nil {
			t.Fatalf("mode %s: expected error", tc.mode)
		}
		if errors.Is(err, ErrDriveAuthExpired) != tc.permanent {
			t.Fatalf("mode %s: errors.Is(ErrDriveAuthExpired)=%v want %v (err=%v)", tc.mode, errors.Is(err, ErrDriveAuthExpired), tc.permanent, err)
		}
		if strings.Contains(err.Error(), "rtok-1") || strings.Contains(err.Error(), "csec-1") {
			t.Fatalf("mode %s: secret leaked in error text: %v", tc.mode, err)
		}
	}

	// 7. Reject non-HTTPS non-loopback COLAB_RUNNER_DRIVE_TOKEN_URL before sending secrets over cleartext HTTP.
	t.Setenv("COLAB_RUNNER_DRIVE_TOKEN_URL", "http://example.com/token")
	err = CheckDriveOAuthHealth(t.Context(), okConf, "gdrive:x")
	if err == nil || !strings.Contains(err.Error(), "refusing non-HTTPS") {
		t.Fatalf("expected non-HTTPS non-loopback URL rejection, got: %v", err)
	}
}
