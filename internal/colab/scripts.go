package colab

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/milesuai/colab-runner/internal/config"
)

// ProbeResult is returned by the lightweight remote health/heartbeat check over `colab exec`.
type ProbeResult struct {
	Heartbeat      bool    `json:"hb"`
	JobAlive       bool    `json:"job_alive"`
	SyncAlive      bool    `json:"sync_alive"`
	Restored       bool    `json:"restored"`
	StandbyPrepped bool    `json:"standby_prepped,omitempty"`
	SetupDone      bool    `json:"setup_done,omitempty"`
	StatusRun      string  `json:"status_run_id"`
	ExitCode       *int    `json:"exit_code"`
	FinishedAt     string  `json:"finished_at"`
	LastSync       string  `json:"last_sync"`
	LogFile        string  `json:"log_file,omitempty"`
	LogTail        string  `json:"log_tail"`
	DiskTotalGB    float64 `json:"disk_total_gb,omitempty"`
	DiskUsedGB     float64 `json:"disk_used_gb,omitempty"`
	DiskFreeGB     float64 `json:"disk_free_gb,omitempty"`
}

// StopOpOptions configures a non-blocking detached remote stop and/or Drive sync operation.
type StopOpOptions struct {
	OpID         string // unique operation identifier (makes start idempotent across retries)
	Kind         string // "stop" (default) or "sync"
	Workdir      string // remote workdir (default /content/work)
	StopJob      bool   // stop remote tmux session 'job'
	StopSyncLoop bool   // stop remote tmux session 'sync' (true for VM shutdown; false for replace/cancel)
	DoSync       bool   // run locked /usr/local/bin/colab-runner-sync
	Force        bool   // skip graceful SIGTERM wait and SIGKILL job process group immediately
	GraceSec     int    // graceful SIGTERM wait seconds before SIGKILL (default 60)
	KillPrevOp   bool   // terminate any previous in-flight detached worker of the same Kind
}

// StopOpStatus is returned by BuildStartStopOpPython and BuildPollStopOpPython.
type StopOpStatus struct {
	OpID        string  `json:"op_id"`
	Kind        string  `json:"kind,omitempty"`
	PID         int     `json:"pid,omitempty"`
	Phase       string  `json:"phase"` // starting, stopping_sync, stopping_job, syncing, done, error
	Detail      string  `json:"detail,omitempty"`
	Error       string  `json:"error,omitempty"`
	ExitCode    int     `json:"rc,omitempty"`
	JobAlive    bool    `json:"job_alive"`
	SyncAlive   bool    `json:"sync_alive"`
	StartedAt   string  `json:"started_at,omitempty"`
	FinishedAt  string  `json:"finished_at,omitempty"`
	LastSync    string  `json:"last_sync,omitempty"`
	LogTail     string  `json:"log_tail,omitempty"`
	DiskTotalGB float64 `json:"disk_total_gb,omitempty"`
	DiskUsedGB  float64 `json:"disk_used_gb,omitempty"`
	DiskFreeGB  float64 `json:"disk_free_gb,omitempty"`
}

// BootstrapOptions controls how BuildBootstrapPythonWithOptions and BuildStartBootstrapOpPython
// configure a fresh or warm VM.
type BootstrapOptions struct {
	OpID               string // unique operation ID for detached bootstrap worker (idempotent across retries)
	KillPrevOp         bool   // terminate any previous in-flight detached bootstrap worker before starting
	RcloneConfUploaded bool
	WarmReuse          bool   // true when reusing an already-restored live VM
	HasNewCode         bool   // true when a new code.tar.gz was uploaded for this job
	RerunSetup         bool   // force running --setup even if unchanged on a warm VM
	StandbyPrep        bool   // pre-bootstrap a standby VM (restore + setup + scripts + tmux install, WITHOUT starting tmux sync/job)
	ForceDriveRestore  bool   // pull incremental Drive delta even when WarmReuse is true (e.g. standby cutover after primary final sync)
	JobLogFile         string // e.g. "job-001.log" under .colab-runner/logs/ (empty => legacy job.log)
}

// BootstrapOpStatus is returned by BuildStartBootstrapOpPython and BuildPollBootstrapOpPython.
type BootstrapOpStatus struct {
	OpID           string  `json:"op_id"`
	RunID          string  `json:"run_id,omitempty"`
	LaunchedRunID  string  `json:"launched_run_id,omitempty"`
	PID            int     `json:"pid,omitempty"`
	PGID           int     `json:"pgid,omitempty"`
	Phase          string  `json:"phase"` // starting, drive_restore, unpack_code, write_scripts, setup, launch_tmux, done, error, killed
	Detail         string  `json:"detail,omitempty"`
	Error          string  `json:"error,omitempty"`
	ExitCode       int     `json:"rc,omitempty"`
	WarmReuse      bool    `json:"warm_reuse,omitempty"`
	Restored       bool    `json:"restored,omitempty"`
	StandbyPrepped bool    `json:"standby_prepped,omitempty"`
	SetupDone      bool    `json:"setup_done,omitempty"`
	SetupRan       bool    `json:"setup_ran,omitempty"`
	JobAlive       bool    `json:"job_alive"`
	SyncAlive      bool    `json:"sync_alive"`
	StartedAt      string  `json:"started_at,omitempty"`
	UpdatedAt      string  `json:"updated_at,omitempty"`
	FinishedAt     string  `json:"finished_at,omitempty"`
	LogBytes       int64   `json:"log_bytes,omitempty"`
	LogMtimeNS     int64   `json:"log_mtime_ns,omitempty"`
	LogTail        string  `json:"log_tail,omitempty"`
	LogExcerpt     string  `json:"log_excerpt,omitempty"`
	ProcCPUTicks   int64   `json:"proc_cpu_ticks,omitempty"`
	ProcIOBytes    int64   `json:"proc_io_bytes,omitempty"`
	DiskTotalGB    float64 `json:"disk_total_gb,omitempty"`
	DiskUsedGB     float64 `json:"disk_used_gb,omitempty"`
	DiskFreeGB     float64 `json:"disk_free_gb,omitempty"`
}

// BootstrapKillResult is returned by BuildKillBootstrapOpPython.
type BootstrapKillResult struct {
	Killed        bool   `json:"killed"`
	PID           int    `json:"pid,omitempty"`
	PGID          int    `json:"pgid,omitempty"`
	OpID          string `json:"op_id,omitempty"`
	RunID         string `json:"run_id,omitempty"`
	Phase         string `json:"phase,omitempty"`
	JobAlive      bool   `json:"job_alive"`
	Restored      bool   `json:"restored"`
	SetupDone     bool   `json:"setup_done"`
	LaunchedRunID string `json:"launched_run_id,omitempty"`
}

func b64(s string) string {
	return base64.StdEncoding.EncodeToString([]byte(s))
}

// BuildSyncHelperScript creates /usr/local/bin/colab-runner-sync on the VM.
// It enforces flock locking, refuses to sync unless .colab-runner/restored.ok exists,
// preserves remote .colab-runner/code.tar.gz, skips symlink log pointers (syncing real logs/ files),
// and skips unchanged files that came from code.tar.gz.
func BuildSyncHelperScript(cfg *config.RunConfig) string {
	return fmt.Sprintf(`#!/usr/bin/env bash
set -euo pipefail
WORKDIR=%q
REMOTE=%q
META="$WORKDIR/.colab-runner"
GUARD="$META/restored.ok"
EXCLUDES="$META/excludes"
BASELINE="${COLAB_RUNNER_BOOTSTRAP_DIR:-/tmp}/colab_code_baseline.json"
DYN_EXCLUDES="${COLAB_RUNNER_BOOTSTRAP_DIR:-/tmp}/colab_unchanged_code.excludes"
LOCK="${COLAB_RUNNER_BOOTSTRAP_DIR:-/tmp}/colab-runner-sync.lock"

if [ ! -f "$GUARD" ]; then
  echo "[colab-runner-sync] REFUSING sync: guard $GUARD missing (restore not confirmed)" >&2
  exit 2
fi

(
  LOCK_WAIT="${COLAB_SYNC_LOCK_WAIT:-300}"
  flock -w "$LOCK_WAIT" 9
  EXTRA_ARGS=(--exclude "/.colab-runner/code.tar.gz" --exclude "**/.colab_dl_*.partial")
  if [ "${COLAB_SYNC_STATS:-0}" = "1" ]; then
    EXTRA_ARGS+=(--stats 10s --stats-one-line -v)
  fi
  if [ -L "$META/current.log" ]; then
    EXTRA_ARGS+=(--exclude "/.colab-runner/current.log")
  fi
  if [ -L "$META/job.log" ]; then
    EXTRA_ARGS+=(--exclude "/.colab-runner/job.log")
  fi
  if [ -f "$EXCLUDES" ]; then
    EXTRA_ARGS+=(--exclude-from "$EXCLUDES")
  fi
  if [ -f "$WORKDIR/.colabignore" ]; then
    EXTRA_ARGS+=(--exclude-from "$WORKDIR/.colabignore")
  fi
  if [ -f "$BASELINE" ]; then
    python3 - "$WORKDIR" "$BASELINE" "$DYN_EXCLUDES" <<'PY'
import json, os, sys
from pathlib import Path
def esc_glob(s):
    return "".join("\\" + ch if ch in "\\*?[]{}" else ch for ch in s)
workdir, base_path, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
base = json.loads(base_path.read_text(encoding="utf-8"))
unchanged = []
for rel, meta in base.items():
    p = workdir / rel
    try:
        st = p.lstat()
        if st.st_size == meta[0] and st.st_mtime_ns == meta[1]:
            unchanged.append("/" + esc_glob(rel))
    except OSError:
        pass
out_path.write_text("\n".join(unchanged) + ("\n" if unchanged else ""), encoding="utf-8")
PY
    if [ -s "$DYN_EXCLUDES" ]; then
      EXTRA_ARGS+=(--exclude-from "$DYN_EXCLUDES")
    fi
  fi
  DRIVE_BIN="${COLAB_RUNNER_DRIVE_BIN:-/usr/local/bin/colab-runner-drive}"
  "$DRIVE_BIN" sync "$WORKDIR" "$REMOTE" \
    --drive-chunk-size 64M \
    --transfers 8 \
    --checkers 16 \
    --fast-list \
    --local-no-check-updated \
    --retries 3 \
    --low-level-retries 5 \
    "${EXTRA_ARGS[@]}"
  date -u +"%%Y-%%m-%%dT%%H:%%M:%%SZ" > "$META/last_sync.txt"
) 9>"$LOCK"
`, cfg.Workdir, cfg.Remote)
}

// BuildJobWrapperScript creates <workdir>/.colab-runner/run_job.sh using legacy job.log.
func BuildJobWrapperScript(cfg *config.RunConfig) string {
	return BuildJobWrapperScriptWithLog(cfg, "")
}

// BuildJobWrapperScriptWithLog creates <workdir>/.colab-runner/run_job.sh executed inside tmux session "job".
// When jobLogFile is set (e.g. "job-001.log"), logs are written to .colab-runner/logs/<jobLogFile> and
// .colab-runner/current.log (plus .colab-runner/job.log) symlink to it so per-job logs stay cleanly separated.
// The user command itself is written verbatim to <workdir>/.colab-runner/user_cmd.sh to avoid shell-quoting bugs.
func BuildJobWrapperScriptWithLog(cfg *config.RunConfig, jobLogFile string) string {
	syncLine := "/usr/local/bin/colab-runner-sync >> /tmp/colab-runner-sync.log 2>&1 || true"
	if cfg.NoDriveSync {
		syncLine = "true"
	}

	logSetup := `LOG="$META/job.log"`
	if jobLogFile != "" {
		logSetup = fmt.Sprintf(`mkdir -p "$META/logs"
JOB_LOG_FILE=%q
LOG="$META/logs/$JOB_LOG_FILE"
touch "$LOG"
ln -sfn "logs/$JOB_LOG_FILE" "$META/current.log"
if [ -f "$META/job.log" ] && [ ! -L "$META/job.log" ]; then
  LEGACY="$META/logs/job-000-legacy.log"
  if [ -e "$LEGACY" ]; then
    LEGACY="$META/logs/job-000-legacy-$(date -u +%%Y%%m%%dT%%H%%M%%SZ).log"
  fi
  mv "$META/job.log" "$LEGACY" || true
fi
ln -sfn "logs/$JOB_LOG_FILE" "$META/job.log"`, jobLogFile)
	}

	return fmt.Sprintf(`#!/usr/bin/env bash
set -u
WORKDIR=%q
META="$WORKDIR/.colab-runner"
STATUS="$META/status.json"
USER_CMD="$META/user_cmd.sh"
RUN_ID=%q
mkdir -p "$META"
%s

CHILD_PID=""
CHILD_PID_FILE="/tmp/colab-runner-job-child.pid"
rm -f "$CHILD_PID_FILE" /tmp/colab-runner-skip-trap-sync /tmp/colab-runner-grace-sec
cleanup_trap() {
  trap - TERM INT
  echo "[colab-runner] $(date -u +%%Y-%%m-%%dT%%H:%%M:%%SZ) signal received, forwarding to job..." | tee -a "$LOG"
  GRACE=30
  if [ -f /tmp/colab-runner-grace-sec ]; then
    GVAL="$(tr -dc '0-9' < /tmp/colab-runner-grace-sec)"
    if [ -n "$GVAL" ]; then
      GRACE="$GVAL"
    fi
  fi
  if [ -n "$CHILD_PID" ] && kill -0 "$CHILD_PID" 2>/dev/null; then
    kill -TERM -- -"$CHILD_PID" 2>/dev/null || kill -TERM "$CHILD_PID" 2>/dev/null || true
    for _ in $(seq 1 "$GRACE"); do
      kill -0 "$CHILD_PID" 2>/dev/null || break
      sleep 1
    done
  fi
  rm -f "$CHILD_PID_FILE"
  if [ -f /tmp/colab-runner-skip-trap-sync ]; then
    echo "[colab-runner] $(date -u +%%Y-%%m-%%dT%%H:%%M:%%SZ) skipping trap sync (managed by colab-runner stop/replace)." | tee -a "$LOG"
    exit 143
  fi
  echo "[colab-runner] $(date -u +%%Y-%%m-%%dT%%H:%%M:%%SZ) running emergency final sync..." | tee -a "$LOG"
  %s
  exit 143
}
trap cleanup_trap TERM INT

echo "[colab-runner] $(date -u +%%Y-%%m-%%dT%%H:%%M:%%SZ) starting run_id=$RUN_ID in $WORKDIR" | tee -a "$LOG"
cd "$WORKDIR"

# Run user command script in its own process group so signals reach children cleanly.
set +e
setsid bash -l "$USER_CMD" >> "$LOG" 2>&1 &
CHILD_PID=$!
echo "$CHILD_PID" > "$CHILD_PID_FILE"
wait "$CHILD_PID"
RC=$?
rm -f "$CHILD_PID_FILE"
set -e

FINISHED_AT="$(date -u +%%Y-%%m-%%dT%%H:%%M:%%SZ)"
echo "[colab-runner] $FINISHED_AT job exited with code $RC" | tee -a "$LOG"

# Write status.json atomically BEFORE final sync so remote Drive also records completion.
python3 - "$STATUS" "$RUN_ID" "$RC" "$FINISHED_AT" <<'PY'
import json, os, sys
path, run_id, rc, finished = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
tmp = path + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump({"run_id": run_id, "exit_code": rc, "finished_at": finished}, f)
os.replace(tmp, path)
PY

echo "[colab-runner] $(date -u +%%Y-%%m-%%dT%%H:%%M:%%SZ) running final sync..." | tee -a "$LOG"
%s
echo "[colab-runner] $(date -u +%%Y-%%m-%%dT%%H:%%M:%%SZ) final sync complete." | tee -a "$LOG"
exit "$RC"
`, cfg.Workdir, cfg.RunID, logSetup, syncLine, syncLine)
}

// BuildSyncLoopScript creates <workdir>/.colab-runner/run_sync_loop.sh inside tmux session "sync".
// Writes its own log to /tmp/colab-runner-sync.log (outside workdir) so Drive sync never races on its own log.
func BuildSyncLoopScript(cfg *config.RunConfig) string {
	return fmt.Sprintf(`#!/usr/bin/env bash
set -u
INTERVAL=%d
SLOG="/tmp/colab-runner-sync.log"
echo "[colab-runner-sync-loop] started interval=${INTERVAL}s" >> "$SLOG"
while true; do
  sleep "$INTERVAL"
  echo "[colab-runner-sync-loop] $(date -u +%%Y-%%m-%%dT%%H:%%M:%%SZ) syncing..." >> "$SLOG"
  if /usr/local/bin/colab-runner-sync >> "$SLOG" 2>&1; then
    echo "[colab-runner-sync-loop] $(date -u +%%Y-%%m-%%dT%%H:%%M:%%SZ) ok" >> "$SLOG"
  else
    echo "[colab-runner-sync-loop] $(date -u +%%Y-%%m-%%dT%%H:%%M:%%SZ) FAILED rc=$?" >> "$SLOG"
  fi
done
`, cfg.SyncInterval)
}

// BuildBootstrapPython is the backward-compatible wrapper around BuildBootstrapPythonWithOptions.
func BuildBootstrapPython(cfg *config.RunConfig, rcloneConfUploaded bool) string {
	return BuildBootstrapPythonWithOptions(cfg, BootstrapOptions{
		RcloneConfUploaded: rcloneConfUploaded,
	})
}

// BuildBootstrapPythonWithOptions returns Python code run via `colab exec` to install colab-runner-drive,
// restore the workdir from Drive (or preserve it on warm reuse), unpack fresh code without Drive
// overwriting it, smartly skip unchanged --setup on warm VMs, and launch tmux sessions `sync` and `job`.
func BuildBootstrapPythonWithOptions(cfg *config.RunConfig, opts BootstrapOptions) string {
	syncHelperB64 := b64(BuildSyncHelperScript(cfg))
	jobScriptB64 := b64(BuildJobWrapperScriptWithLog(cfg, opts.JobLogFile))
	userCmdB64 := b64("#!/usr/bin/env bash\n" + cfg.Cmd + "\n")
	syncLoopB64 := b64(BuildSyncLoopScript(cfg))
	excludesB64 := b64(strings.Join(cfg.Excludes, "\n") + "\n")

	paramsJSON, _ := json.Marshal(map[string]any{
		"workdir":             cfg.Workdir,
		"remote":              cfg.Remote,
		"no_drive_sync":       cfg.NoDriveSync,
		"rclone_conf_up":      opts.RcloneConfUploaded,
		"warm_reuse":          opts.WarmReuse,
		"has_new_code":        opts.HasNewCode,
		"rerun_setup":         opts.RerunSetup,
		"standby_prep":        opts.StandbyPrep,
		"force_drive_restore": opts.ForceDriveRestore,
		"setup":               cfg.Setup,
		"run_id":              cfg.RunID,
		"drive_cli_gz":        buildDriveCLIGzipB64(),
		"sync_helper":         syncHelperB64,
		"job_script":          jobScriptB64,
		"user_cmd":            userCmdB64,
		"sync_loop":           syncLoopB64,
		"excludes":            excludesB64,
	})

	return fmt.Sprintf(`import base64, glob, gzip, hashlib, json, os, shlex, shutil, subprocess, sys, tarfile
from pathlib import Path

P = json.loads(%q)
workdir = Path(P["workdir"])
meta = workdir / ".colab-runner"
workdir.mkdir(parents=True, exist_ok=True)
meta.mkdir(parents=True, exist_ok=True)
(meta / "logs").mkdir(parents=True, exist_ok=True)

def atomic_write_bytes(path, data, mode=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_bytes(data)
    if mode is not None:
        os.chmod(tmp, mode)
    os.replace(tmp, path)

def sh(cmd, check=True):
    r = subprocess.run(["bash", "-lc", cmd], text=True, capture_output=True)
    if r.stdout:
        print(r.stdout, end="")
    if r.stderr:
        print(r.stderr, end="", file=sys.stderr)
    if check and r.returncode != 0:
        raise RuntimeError(f"cmd failed (rc={r.returncode}): {cmd}")
    return r

def unpack_tarball(archive_path):
    baseline = {}
    with tarfile.open(archive_path, "r:gz") as tf:
        members = tf.getmembers()
        if hasattr(tarfile, "data_filter"):
            tf.extractall(workdir, filter="data")
        else:
            tf.extractall(workdir)
        for m in members:
            if m.isfile() or m.issym():
                rel = m.name[2:] if m.name.startswith("./") else m.name.lstrip("/")
                p = workdir / rel
                try:
                    st = p.lstat()
                    baseline[rel] = [st.st_size, st.st_mtime_ns]
                except OSError:
                    pass
    Path("/tmp/colab_code_baseline.json").write_text(json.dumps(baseline), encoding="utf-8")
    return len(baseline)

drive_bin = Path(os.environ.get("COLAB_RUNNER_DRIVE_BIN", "/usr/local/bin/colab-runner-drive"))
drive_conf = Path(os.environ.get("COLAB_RUNNER_DRIVE_CONF", "/root/.config/colab-runner/drive.conf"))
atomic_write_bytes(drive_bin, gzip.decompress(base64.b64decode(P["drive_cli_gz"])), 0o755)

is_warm = bool(P["warm_reuse"]) and (meta / "restored.ok").exists()
is_standby_prepped = bool(P["warm_reuse"]) and (meta / "standby_prepped.ok").exists()
setup_skip_warm = is_warm or is_standby_prepped

if not P["no_drive_sync"]:
    src = Path("/content/.colab_runner_drive.conf")
    if not src.exists():
        src = Path("/content/.colab_runner_rclone.conf")
    legacy_rclone_conf = Path("/root/.config/rclone/rclone.conf")
    if P["rclone_conf_up"] or (not drive_conf.exists() and src.exists()):
        drive_conf.parent.mkdir(parents=True, exist_ok=True)
        if src.exists():
            shutil.move(str(src), str(drive_conf))
            os.chmod(drive_conf, 0o600)
        elif not drive_conf.exists() and not legacy_rclone_conf.exists() and not os.environ.get("COLAB_RUNNER_DRIVE_CONFIG"):
            raise RuntimeError(f"drive config missing at /content/.colab_runner_drive.conf and {drive_conf}")
    elif not drive_conf.exists() and not legacy_rclone_conf.exists() and not os.environ.get("COLAB_RUNNER_DRIVE_CONFIG"):
        raise RuntimeError(f"drive config missing at {drive_conf}")

    remote = P["remote"]
    code_remote = remote.rstrip("/") + "/.colab-runner/code.tar.gz"
    code_tmp = Path("/tmp/colab_code.tar.gz")

    def restore_from_drive():
        probe = subprocess.run([str(drive_bin), "lsf", "--max-depth", "1", remote], capture_output=True, text=True)
        if probe.returncode == 0:
            print(f"[bootstrap] restoring {remote} -> {workdir}...", flush=True)
            sh(
                f"{shlex.quote(str(drive_bin))} copy {json.dumps(remote)} {json.dumps(str(workdir))} "
                "--exclude '/.colab-runner/code.tar.gz' "
                "--transfers 16 --checkers 16 --fast-list --multi-thread-streams 8 --buffer-size 64M "
                "--contimeout 30s --timeout 2m --low-level-retries 3 --retries 2 "
                "--stats 10s --stats-one-line -v"
            )
        elif probe.returncode == 3:
            print(f"[bootstrap] remote {remote} does not exist yet (starting fresh workdir).", flush=True)
        else:
            raise RuntimeError(f"drive remote check failed (rc={probe.returncode}): {(probe.stderr or probe.stdout).strip()}")

    def unpack_drive_code():
        probe = subprocess.run([str(drive_bin), "lsf", code_remote], capture_output=True, text=True)
        if probe.returncode == 0:
            print(f"[bootstrap] downloading & unpacking code archive {code_remote}...", flush=True)
            sh(
                f"{shlex.quote(str(drive_bin))} copyto {json.dumps(code_remote)} {json.dumps(str(code_tmp))} "
                "--contimeout 30s --timeout 2m --low-level-retries 3 --retries 2 "
                "--stats 10s --stats-one-line -v"
            )
            count = unpack_tarball(code_tmp)
            code_tmp.unlink(missing_ok=True)
            print(f"[bootstrap] unpacked {count} archived files into {workdir}.", flush=True)
        elif probe.returncode != 3:
            raise RuntimeError(f"drive code archive check failed (rc={probe.returncode}): {(probe.stderr or probe.stdout).strip()}")

    manifest_path = meta / "standby_drive_manifest.json"

    def list_remote_files():
        r = subprocess.run(
            [str(drive_bin), "lsf", "-R", "--files-only", "--exclude", "/.colab-runner/**", remote],
            capture_output=True,
            text=True,
        )
        if r.returncode == 0:
            return {ln.strip() for ln in r.stdout.splitlines() if ln.strip()}
        if r.returncode == 3:
            return set()
        return None

    def record_standby_drive_manifest():
        rem_files = list_remote_files()
        if rem_files is None:
            return
        manifest = {}
        for rel in sorted(rem_files):
            if rel.startswith(".colab-runner/") or rel == ".colab-runner" or ".." in Path(rel).parts:
                continue
            p = workdir / rel
            try:
                st = p.lstat()
                if not p.is_symlink() and p.is_file():
                    manifest[rel] = [st.st_size, st.st_mtime_ns]
            except OSError:
                pass
        atomic_write_bytes(manifest_path, json.dumps(manifest).encode("utf-8"))

    def prune_deleted_standby_files():
        if not manifest_path.exists():
            return
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest_path.unlink(missing_ok=True)
            return
        rem_files = list_remote_files()
        if rem_files is None:
            return
        pruned = 0
        for rel, sig in manifest.items():
            if rel in rem_files:
                continue
            if rel.startswith(".colab-runner/") or rel == ".colab-runner" or ".." in Path(rel).parts:
                continue
            if not (isinstance(sig, list) and len(sig) == 2):
                continue
            p = workdir / rel
            try:
                st = p.lstat()
                if (not p.is_symlink()) and p.is_file() and st.st_size == sig[0] and st.st_mtime_ns == sig[1]:
                    p.unlink(missing_ok=True)
                    pruned += 1
                    parent = p.parent
                    while parent != workdir and str(parent).startswith(str(workdir)):
                        try:
                            parent.rmdir()
                        except OSError:
                            break
                        parent = parent.parent
            except OSError:
                pass
        manifest_path.unlink(missing_ok=True)
        if pruned > 0:
            print(f"[bootstrap] pruned {pruned} stale prep-time file(s) deleted on Drive before cutover.", flush=True)

    if is_warm and not P.get("force_drive_restore"):
        print("[bootstrap] warm VM reuse: preserving /content/work and /tmp caches (skipping Drive restore).", flush=True)
        if P["has_new_code"]:
            unpack_drive_code()
    elif (is_warm or is_standby_prepped) and (P.get("force_drive_restore") or is_standby_prepped):
        print("[bootstrap] cutover delta restore: pulling latest Drive changes onto pre-bootstrapped VM...", flush=True)
        restore_from_drive()
        prune_deleted_standby_files()
        if P["has_new_code"]:
            unpack_drive_code()
    else:
        if P["has_new_code"]:
            # Restore saved outputs/checkpoints FIRST so newly pushed code archive ALWAYS wins on top.
            restore_from_drive()
            if P.get("standby_prep"):
                record_standby_drive_manifest()
            unpack_drive_code()
        else:
            # Resuming an existing run without pushing new code: unpack saved archive then overlay synced files.
            unpack_drive_code()
            restore_from_drive()
            if P.get("standby_prep"):
                record_standby_drive_manifest()
else:
    direct_code = Path("/content/.colab_runner_code.tar.gz")
    if P["has_new_code"] and direct_code.exists():
        count = unpack_tarball(direct_code)
        direct_code.unlink(missing_ok=True)
        print(f"[bootstrap] unpacked {count} uploaded code files into {workdir}.", flush=True)
    elif setup_skip_warm:
        print("[bootstrap] warm VM reuse: preserving /content/work and /tmp caches.", flush=True)

# Mark restore verified BEFORE allowing any outbound Drive sync.
# During standby pre-bootstrap, write standby_prepped.ok (NEVER restored.ok) so
# colab-runner-sync refuses to mirror a stale standby workdir over newer Drive checkpoints!
if P.get("standby_prep"):
    (meta / "restored.ok").unlink(missing_ok=True)
    (meta / "standby_prepped.ok").write_text(P["run_id"] + "\n", encoding="utf-8")
else:
    (meta / "standby_prepped.ok").unlink(missing_ok=True)
    (meta / "restored.ok").write_text(P["run_id"] + "\n", encoding="utf-8")

# Write excludes & helper scripts atomically.
atomic_write_bytes(meta / "excludes", base64.b64decode(P["excludes"]))

sync_bin = Path("/usr/local/bin/colab-runner-sync")
atomic_write_bytes(sync_bin, base64.b64decode(P["sync_helper"]), 0o755)

job_sh = meta / "run_job.sh"
atomic_write_bytes(job_sh, base64.b64decode(P["job_script"]), 0o755)

user_cmd_sh = meta / "user_cmd.sh"
atomic_write_bytes(user_cmd_sh, base64.b64decode(P["user_cmd"]), 0o755)

sync_sh = meta / "run_sync_loop.sh"
new_sync_bytes = base64.b64decode(P["sync_loop"])
sync_changed = (not sync_sh.exists()) or (sync_sh.read_bytes() != new_sync_bytes)
atomic_write_bytes(sync_sh, new_sync_bytes, 0o755)

# Optional user setup command: on warm VMs, skip when setup command & dependency manifests are unchanged
# unless --rerun-setup is passed. Marker lives in /tmp so fresh/recovered VMs always run setup.
if P["setup"]:
    h = hashlib.sha256()
    h.update(P["setup"].encode("utf-8"))
    manifest_paths = set()
    for pat in ("requirements*.txt", "pyproject.toml", "uv.lock", "setup.py", "setup.cfg"):
        for mp in glob.glob(str(workdir / pat)):
            if os.path.isfile(mp):
                manifest_paths.add(mp)
    for mp in sorted(manifest_paths):
        h.update(b"\0" + os.path.basename(mp).encode("utf-8") + b"\0")
        h.update(Path(mp).read_bytes())
    setup_hash = h.hexdigest()
    setup_marker = Path("/tmp/colab_runner_setup.sha256")
    if setup_skip_warm and (not P["rerun_setup"]) and setup_marker.exists() and setup_marker.read_text(encoding="utf-8").strip() == setup_hash:
        print("[bootstrap] skipping --setup (unchanged on warm VM; pass --rerun-setup to force).", flush=True)
    else:
        print("[bootstrap] running --setup command...", flush=True)
        sh(f"cd {json.dumps(str(workdir))} && {P['setup']}")
        setup_marker.write_text(setup_hash + "\n", encoding="utf-8")

# Ensure tmux exists (preinstalled on Colab, fallback install if ever absent).
if not shutil.which("tmux"):
    sh("apt-get update -qq && apt-get install -y -qq tmux")

if P.get("standby_prep"):
    print("[bootstrap] standby pre-bootstrap complete (sync/job deferred until cutover).", flush=True)
    print("BOOTSTRAP_OK")
    sys.exit(0)

# Start/restart background sync loop in tmux session 'sync' (if Drive sync enabled).
if not P["no_drive_sync"]:
    sync_alive = subprocess.run(["tmux", "has-session", "-t", "sync"], capture_output=True).returncode == 0
    if (not is_warm) or sync_changed or (not sync_alive):
        subprocess.run(["tmux", "kill-session", "-t", "sync"], capture_output=True)
        sh(f"tmux new-session -d -s sync {json.dumps(str(sync_sh))}")
else:
    # Per-job --no-drive-sync on a warm VM: pause periodic Drive sync for this job.
    subprocess.run(["tmux", "kill-session", "-t", "sync"], capture_output=True)

# Start job in tmux session 'job' (fail cleanly if another job is still running).
chk = subprocess.run(["tmux", "has-session", "-t", "job"], capture_output=True)
if chk.returncode != 0:
    sh(f"tmux new-session -d -s job {json.dumps(str(job_sh))}")
    print("[bootstrap] started tmux session 'job'.", flush=True)
else:
    raise RuntimeError("tmux session 'job' is already running; stop or replace it before launching a new job")

print("BOOTSTRAP_OK")
`, string(paramsJSON))
}

// BuildProbePython returns lightweight Python run via `colab exec` on every poll/heartbeat.
// Simultaneously keeps the Jupyter kernel alive (preventing Colab idle timeout) AND reports state.
func BuildProbePython(workdir string, tailLines int) string {
	return BuildProbePythonForLog(workdir, tailLines, "")
}

// BuildProbePythonForLog reads either a specific per-job log file or the active current.log (falling back to job.log).
func BuildProbePythonForLog(workdir string, tailLines int, logFile string) string {
	if tailLines <= 0 {
		tailLines = 20
	}
	return fmt.Sprintf(`import json, os, shutil, subprocess
from pathlib import Path

workdir = Path(%q)
meta = workdir / ".colab-runner"
req_log = %q

def tmux_alive(name):
    try:
        return subprocess.run(["tmux", "has-session", "-t", name], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False

status = {}
sp = meta / "status.json"
if sp.exists():
    try:
        status = json.loads(sp.read_text(encoding="utf-8"))
    except Exception:
        status = {}

last_sync = ""
ls_path = meta / "last_sync.txt"
if ls_path.exists():
    try:
        last_sync = ls_path.read_text(encoding="utf-8").strip()
    except Exception:
        pass

disk_total_gb = 0.0
disk_used_gb = 0.0
disk_free_gb = 0.0
for target in (workdir, Path("/content"), Path("/")):
    if target.exists():
        try:
            du = shutil.disk_usage(str(target))
            disk_total_gb = round(du.total / (1024 ** 3), 2)
            disk_used_gb = round(du.used / (1024 ** 3), 2)
            disk_free_gb = round(du.free / (1024 ** 3), 2)
            break
        except Exception:
            pass

lp = None
if req_log:
    candidates = [
        meta / "logs" / req_log,
        meta / "logs" / (req_log + ".log"),
        meta / "logs" / ("job-" + req_log + ".log"),
        meta / req_log,
    ]
    for c in candidates:
        if c.exists():
            lp = c
            break
else:
    for c in (meta / "current.log", meta / "job.log"):
        if c.exists():
            lp = c
            break

log_tail = ""
log_name = ""
if lp is not None and lp.exists():
    try:
        log_name = lp.resolve().name
    except Exception:
        log_name = lp.name
    try:
        lines = lp.read_text(encoding="utf-8", errors="replace").splitlines()
        log_tail = "\n".join(lines[-%d:])
    except Exception:
        pass

print("COLAB_RUNNER_PROBE=" + json.dumps({
    "hb": True,
    "job_alive": tmux_alive("job"),
    "sync_alive": tmux_alive("sync"),
    "restored": (meta / "restored.ok").exists(),
    "standby_prepped": (meta / "standby_prepped.ok").exists(),
    "setup_done": Path(os.environ.get("COLAB_RUNNER_SETUP_MARKER", "/tmp/colab_runner_setup.sha256")).exists(),
    "status_run_id": status.get("run_id", ""),
    "exit_code": status.get("exit_code"),
    "finished_at": status.get("finished_at", ""),
    "last_sync": last_sync,
    "log_file": log_name,
    "log_tail": log_tail,
    "disk_total_gb": disk_total_gb,
    "disk_used_gb": disk_used_gb,
    "disk_free_gb": disk_free_gb,
}))
`, workdir, logFile, tailLines)
}

// BuildListLogsPython lists available per-job log files under <workdir>/.colab-runner/logs/.
func BuildListLogsPython(workdir string) string {
	return fmt.Sprintf(`import json
from pathlib import Path

meta = Path(%q) / ".colab-runner"
logs = []
logs_dir = meta / "logs"
if logs_dir.is_dir():
    for p in sorted(logs_dir.glob("*.log")):
        try:
            st = p.stat()
            logs.append({"name": p.name, "size": st.st_size})
        except OSError:
            pass
legacy = meta / "job.log"
if legacy.exists() and not legacy.is_symlink():
    try:
        logs.append({"name": "job.log", "size": legacy.stat().st_size})
    except OSError:
        pass
cur = ""
cp = meta / "current.log"
if cp.exists():
    try:
        cur = cp.resolve().name
    except Exception:
        cur = cp.name
print("COLAB_RUNNER_LOGS=" + json.dumps({"current": cur, "logs": logs}))
`, workdir)
}

// RemoteLogEntry describes one remote per-job log file.
type RemoteLogEntry struct {
	Name string `json:"name"`
	Size int64  `json:"size"`
}

// RemoteLogList is returned by BuildListLogsPython.
type RemoteLogList struct {
	Current string           `json:"current"`
	Logs    []RemoteLogEntry `json:"logs"`
}

// ParseRemoteLogList extracts RemoteLogList from `colab exec` stdout.
func ParseRemoteLogList(stdout string) (*RemoteLogList, error) {
	const prefix = "COLAB_RUNNER_LOGS="
	for _, line := range strings.Split(stdout, "\n") {
		line = strings.TrimSpace(line)
		if idx := strings.Index(line, prefix); idx >= 0 {
			var res RemoteLogList
			if err := json.Unmarshal([]byte(line[idx+len(prefix):]), &res); err != nil {
				return nil, fmt.Errorf("decode log list: %w", err)
			}
			return &res, nil
		}
	}
	return nil, fmt.Errorf("log list marker not found")
}

// BuildRestartSyncLoopPython restarts only the VM-side tmux sync loop if it died.
func BuildRestartSyncLoopPython(workdir string) string {
	return fmt.Sprintf(`import subprocess
from pathlib import Path
sync_sh = str(Path(%q) / ".colab-runner" / "run_sync_loop.sh")
subprocess.run(["tmux", "kill-session", "-t", "sync"], capture_output=True)
subprocess.run(["tmux", "new-session", "-d", "-s", "sync", sync_sh], check=True)
print("SYNC_LOOP_RESTARTED")
`, workdir)
}

// BuildManualSyncPython triggers an immediate locked sync via `colab exec`.
func BuildManualSyncPython() string {
	return `import subprocess, sys
r = subprocess.run(["/usr/local/bin/colab-runner-sync"], text=True, capture_output=True)
if r.stdout: print(r.stdout, end="")
if r.stderr: print(r.stderr, end="", file=sys.stderr)
if r.returncode != 0:
    raise SystemExit(r.returncode)
print("SYNC_OK")
`
}

// BuildGracefulShutdownPython gracefully stops the remote tmux job & sync loop and runs a final locked sync.
// Used for full VM teardown (`colab-runner stop` or idle expiry).
func BuildGracefulShutdownPython(doSync bool) string {
	return fmt.Sprintf(`import subprocess, sys, time

# Stop periodic sync loop first so it won't race with final sync.
subprocess.run(["tmux", "kill-session", "-t", "sync"], capture_output=True)

# Ask running job to terminate gracefully via SIGTERM (run_job.sh traps TERM).
if subprocess.run(["tmux", "has-session", "-t", "job"], capture_output=True).returncode == 0:
    subprocess.run(["tmux", "send-keys", "-t", "job", "C-c"], capture_output=True)
    pane = subprocess.run(["tmux", "list-panes", "-t", "job", "-F", "#{pane_pid}"], capture_output=True, text=True)
    for pid in pane.stdout.split():
        subprocess.run(["kill", "-TERM", pid], capture_output=True)
    for _ in range(20):
        if subprocess.run(["tmux", "has-session", "-t", "job"], capture_output=True).returncode != 0:
            break
        time.sleep(1)
    subprocess.run(["tmux", "kill-session", "-t", "job"], capture_output=True)

if %s:
    r = subprocess.run(["/usr/local/bin/colab-runner-sync"], text=True, capture_output=True)
    if r.stdout: print(r.stdout, end="")
    if r.stderr: print(r.stderr, end="", file=sys.stderr)
    if r.returncode != 0:
        raise SystemExit(r.returncode)

print("SHUTDOWN_OK")
`, pyBool(doSync))
}

// BuildStopJobOnlyPython gracefully stops ONLY the remote tmux 'job' session (forwarding SIGTERM
// for checkpoint flush and running an optional flock-locked Drive sync), while keeping the VM,
// tmux 'sync' loop, installed packages, and /tmp caches completely intact.
// Prefer BuildStartStopOpPython + BuildPollStopOpPython for non-blocking execution that keeps
// Colab's single Jupyter kernel responsive during large Drive syncs.
func BuildStopJobOnlyPython(doSync bool) string {
	return fmt.Sprintf(`import os, subprocess, sys, time

if subprocess.run(["tmux", "has-session", "-t", "job"], capture_output=True).returncode == 0:
    pane = subprocess.run(["tmux", "list-panes", "-t", "job", "-F", "#{pane_pid}"], capture_output=True, text=True)
    pids = pane.stdout.split()
    subprocess.run(["tmux", "send-keys", "-t", "job", "C-c"], capture_output=True)
    for pid in pids:
        subprocess.run(["kill", "-TERM", pid], capture_output=True)
    for _ in range(25):
        if subprocess.run(["tmux", "has-session", "-t", "job"], capture_output=True).returncode != 0:
            break
        time.sleep(1)
    if subprocess.run(["tmux", "has-session", "-t", "job"], capture_output=True).returncode == 0:
        for pid in pids:
            subprocess.run(["kill", "-KILL", "--", "-" + pid], capture_output=True)
            subprocess.run(["kill", "-KILL", pid], capture_output=True)
        subprocess.run(["tmux", "kill-session", "-t", "job"], capture_output=True)
        time.sleep(1)

if %s and os.path.exists("/usr/local/bin/colab-runner-sync"):
    r = subprocess.run(["/usr/local/bin/colab-runner-sync"], text=True, capture_output=True)
    if r.stdout: print(r.stdout, end="")
    if r.stderr: print(r.stderr, end="", file=sys.stderr)
    if r.returncode != 0:
        raise SystemExit(r.returncode)

print("JOB_STOP_OK")
`, pyBool(doSync))
}

func normalizeStopOpKind(kind string) string {
	switch strings.ToLower(strings.TrimSpace(kind)) {
	case "sync":
		return "sync"
	default:
		return "stop"
	}
}

const stopOpWorkerPython = `import datetime, json, os, signal, subprocess, sys, time
from pathlib import Path

P = json.loads(sys.argv[1])
op_id = P["op_id"]
kind = P["kind"]
state_path = Path(f"/tmp/colab-runner-op-{kind}.json")
log_path = Path(f"/tmp/colab-runner-op-{kind}.log")
skip_trap_path = Path("/tmp/colab-runner-skip-trap-sync")
grace_path = Path("/tmp/colab-runner-grace-sec")
child_pid_path = Path("/tmp/colab-runner-job-child.pid")

my_pid = os.getpid()
try:
    my_pgid = os.getpgrp()
except Exception:
    my_pgid = my_pid

def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

started_at = utc_now()

def is_superseded():
    if not state_path.exists():
        return False
    try:
        cur = json.loads(state_path.read_text(encoding="utf-8"))
        cur_op = cur.get("op_id")
        if bool(cur_op) and cur_op != op_id:
            return True
        if cur_op == op_id and cur.get("phase") == "killed":
            return True
        return False
    except Exception:
        return False

def write_state(phase, detail="", err="", rc=0, finished_at=""):
    if is_superseded():
        sys.exit(0)
    payload = {
        "op_id": op_id,
        "kind": kind,
        "pid": my_pid,
        "phase": phase,
        "detail": detail,
        "error": err,
        "rc": rc,
        "started_at": started_at,
        "finished_at": finished_at,
    }
    tmp = Path(f"{state_path}.{my_pid}.tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, state_path)

def tmux_alive(name):
    try:
        return subprocess.run(["tmux", "has-session", "-t", name], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False

def collect_descendants(root_pids):
    pids = set()
    pgids = set()
    for p in root_pids:
        if p > 1 and p != my_pid:
            pids.add(p)
    if child_pid_path.exists():
        try:
            cp = int(child_pid_path.read_text(encoding="utf-8").strip())
            if cp > 1 and cp != my_pid:
                pids.add(cp)
                pgids.add(cp)
                try:
                    g = os.getpgid(cp)
                    if g > 1 and g != my_pgid:
                        pgids.add(g)
                except Exception:
                    pass
        except Exception:
            pass
    try:
        out = subprocess.check_output(["ps", "-eo", "pid=,ppid=,pgid="], text=True, stderr=subprocess.DEVNULL)
        children = {}
        pid_pgid = {}
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 3:
                try:
                    pid, ppid, pgid = int(parts[0]), int(parts[1]), int(parts[2])
                    children.setdefault(ppid, []).append(pid)
                    pid_pgid[pid] = pgid
                except ValueError:
                    pass
        queue = list(pids)
        while queue:
            cur = queue.pop(0)
            g = pid_pgid.get(cur, 0)
            if g > 1 and g != my_pgid:
                pgids.add(g)
            for ch in children.get(cur, []):
                if ch > 1 and ch != my_pid and ch not in pids:
                    pids.add(ch)
                    queue.append(ch)
    except Exception:
        pass
    return pids, pgids

def force_kill_job(pane_pids, saved_pids, saved_pgids):
    cur_pids, cur_pgids = collect_descendants(pane_pids)
    all_pgids = saved_pgids | cur_pgids
    all_pids = saved_pids | cur_pids
    for g in all_pgids:
        if g > 1 and g != my_pgid:
            try:
                os.killpg(g, signal.SIGKILL)
            except Exception:
                pass
    for p in all_pids:
        if p > 1 and p != my_pid:
            try:
                os.kill(p, signal.SIGKILL)
            except Exception:
                pass
    subprocess.run(["tmux", "kill-session", "-t", "job"], capture_output=True)

def read_log_tail():
    if not log_path.exists():
        return ""
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in reversed(lines):
            s = line.strip()
            if s:
                return s[-240:]
    except Exception:
        pass
    return ""

try:
    write_state("starting", "detached worker running")

    if P.get("stop_sync_loop"):
        write_state("stopping_sync", "stopping periodic sync loop")
        subprocess.run(["tmux", "kill-session", "-t", "sync"], capture_output=True)

    if P.get("stop_job"):
        # Terminate any in-flight detached bootstrap worker so stop/replace/cancel never races with a pending launch.
        boot_state_path = Path(os.environ.get("COLAB_RUNNER_BOOTSTRAP_DIR", "/tmp")) / "colab-runner-bootstrap.json"
        if boot_state_path.exists():
            try:
                bst = json.loads(boot_state_path.read_text(encoding="utf-8"))
                if bst.get("phase") not in ("done", "error", "killed"):
                    bpid = int(bst.get("pid") or 0)
                    bpgid = int(bst.get("pgid") or bpid)
                    is_worker = bpid > 1 and bpid != my_pid
                    cmd_p = Path(f"/proc/{bpid}/cmdline")
                    if is_worker and cmd_p.exists():
                        try:
                            is_worker = "colab-runner-bootstrap-worker" in cmd_p.read_bytes().decode("utf-8", errors="ignore")
                        except Exception:
                            pass
                    if is_worker:
                        for sig in (signal.SIGTERM, signal.SIGKILL):
                            if bpgid > 1 and bpgid != my_pgid:
                                try:
                                    os.killpg(bpgid, sig)
                                except Exception:
                                    pass
                            try:
                                os.kill(bpid, sig)
                            except Exception:
                                pass
                            if sig == signal.SIGTERM:
                                for _ in range(15):
                                    try:
                                        os.kill(bpid, 0)
                                        time.sleep(0.1)
                                    except Exception:
                                        break
                        try:
                            bst2 = json.loads(boot_state_path.read_text(encoding="utf-8"))
                            if bst2.get("op_id") == bst.get("op_id") and bst2.get("phase") not in ("done", "error", "killed"):
                                bst2["phase"] = "killed"
                                bst2["detail"] = f"cancelled by stop op ({op_id})"
                                tmpb = Path(f"{boot_state_path}.stop.tmp")
                                tmpb.write_text(json.dumps(bst2), encoding="utf-8")
                                os.replace(tmpb, boot_state_path)
                        except Exception:
                            pass
            except Exception:
                pass
        if tmux_alive("job"):
            skip_trap_path.write_text(op_id + "\n", encoding="utf-8")
            try:
                pane = subprocess.run(["tmux", "list-panes", "-t", "job", "-F", "#{pane_pid}"], capture_output=True, text=True)
                pane_pids = [int(x) for x in pane.stdout.split() if x.isdigit()]
                saved_pids, saved_pgids = collect_descendants(pane_pids)

                if P.get("force"):
                    write_state("stopping_job", "force-killing job process group")
                    force_kill_job(pane_pids, saved_pids, saved_pgids)
                    for _ in range(5):
                        if not tmux_alive("job"):
                            break
                        time.sleep(1)
                else:
                    grace_sec = max(int(P.get("grace_sec") or 60), 5)
                    grace_path.write_text(str(grace_sec) + "\n", encoding="utf-8")
                    write_state("stopping_job", f"sending SIGTERM (grace {grace_sec}s)")
                    subprocess.run(["tmux", "send-keys", "-t", "job", "C-c"], capture_output=True)
                    for pid in pane_pids:
                        try:
                            os.kill(pid, signal.SIGTERM)
                        except Exception:
                            pass
                    for elapsed in range(grace_sec):
                        if not tmux_alive("job"):
                            break
                        if elapsed > 0 and elapsed % 5 == 0:
                            write_state("stopping_job", f"waiting for graceful job exit ({elapsed}s/{grace_sec}s)")
                        time.sleep(1)
                    if tmux_alive("job"):
                        write_state("stopping_job", f"grace period ({grace_sec}s) elapsed; force-killing remaining job processes")
                        force_kill_job(pane_pids, saved_pids, saved_pgids)
                        for _ in range(3):
                            if not tmux_alive("job"):
                                break
                            time.sleep(1)

                # Reap any orphaned setsid child process groups that outlived tmux job.
                for g in saved_pgids:
                    if g > 1 and g != my_pgid:
                        try:
                            os.killpg(g, 0)
                            os.killpg(g, signal.SIGKILL)
                        except Exception:
                            pass
            finally:
                skip_trap_path.unlink(missing_ok=True)
                grace_path.unlink(missing_ok=True)
                child_pid_path.unlink(missing_ok=True)

    if P.get("do_sync") and os.path.exists("/usr/local/bin/colab-runner-sync"):
        write_state("syncing", "running locked Drive sync")
        env = dict(os.environ)
        env["COLAB_SYNC_LOCK_WAIT"] = "1800"
        env["COLAB_SYNC_STATS"] = "1"
        r = subprocess.run(["/usr/local/bin/colab-runner-sync"], env=env)
        if r.returncode != 0:
            tail = read_log_tail()
            err = f"colab-runner-sync failed (rc={r.returncode})"
            if tail:
                err += f": {tail}"
            write_state("error", detail="Drive sync failed", err=err, rc=r.returncode, finished_at=utc_now())
            sys.exit(r.returncode)

    write_state("done", "complete", rc=0, finished_at=utc_now())
except Exception as exc:
    write_state("error", detail="unexpected stop worker error", err=str(exc), rc=1, finished_at=utc_now())
    sys.exit(1)
`

// BuildStartStopOpPython launches a detached remote stop/sync worker outside the Jupyter kernel
// and returns immediately (<1s) with COLAB_RUNNER_STOP=<json>. Idempotent on opts.OpID.
func BuildStartStopOpPython(opts StopOpOptions) string {
	kind := normalizeStopOpKind(opts.Kind)
	workdir := opts.Workdir
	if workdir == "" {
		workdir = config.DefaultWorkdir
	}
	graceSec := opts.GraceSec
	if graceSec <= 0 {
		graceSec = config.DefaultGraceTimeoutSec
	}
	workerParams := map[string]any{
		"op_id":          opts.OpID,
		"kind":           kind,
		"workdir":        workdir,
		"stop_job":       opts.StopJob,
		"stop_sync_loop": opts.StopSyncLoop,
		"do_sync":        opts.DoSync,
		"force":          opts.Force,
		"grace_sec":      graceSec,
	}
	paramsJSON, _ := json.Marshal(map[string]any{
		"op_id":         opts.OpID,
		"kind":          kind,
		"workdir":       workdir,
		"kill_prev_op":  opts.KillPrevOp,
		"worker_b64":    b64(stopOpWorkerPython),
		"worker_params": workerParams,
	})

	return fmt.Sprintf(`import base64, datetime, json, os, shutil, signal, subprocess, sys, time
from pathlib import Path

P = json.loads(%q)
op_id = P["op_id"]
kind = P["kind"]
workdir = Path(P["workdir"])
meta = workdir / ".colab-runner"
state_path = Path(f"/tmp/colab-runner-op-{kind}.json")
log_path = Path(f"/tmp/colab-runner-op-{kind}.log")
worker_path = Path(f"/tmp/colab-runner-op-{kind}-worker.py")

def tmux_alive(name):
    try:
        return subprocess.run(["tmux", "has-session", "-t", name], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False

def read_meta_extras():
    last_sync = ""
    ls_path = meta / "last_sync.txt"
    if ls_path.exists():
        try:
            last_sync = ls_path.read_text(encoding="utf-8").strip()
        except Exception:
            pass
    dt, du, df = 0.0, 0.0, 0.0
    for target in (workdir, Path("/content"), Path("/")):
        if target.exists():
            try:
                u = shutil.disk_usage(str(target))
                dt = round(u.total / (1024 ** 3), 2)
                du = round(u.used / (1024 ** 3), 2)
                df = round(u.free / (1024 ** 3), 2)
                break
            except Exception:
                pass
    tail = ""
    if log_path.exists():
        try:
            for line in reversed(log_path.read_text(encoding="utf-8", errors="replace").splitlines()):
                s = line.strip()
                if s:
                    tail = s[-240:]
                    break
        except Exception:
            pass
    return last_sync, tail, dt, du, df

def emit(state):
    last_sync, tail, dt, du, df = read_meta_extras()
    out = dict(state)
    out["op_id"] = out.get("op_id") or op_id
    out["kind"] = kind
    out["job_alive"] = tmux_alive("job")
    out["sync_alive"] = tmux_alive("sync")
    out["last_sync"] = last_sync
    out["log_tail"] = tail
    out["disk_total_gb"] = dt
    out["disk_used_gb"] = du
    out["disk_free_gb"] = df
    print("COLAB_RUNNER_STOP=" + json.dumps(out))

existing = None
if state_path.exists():
    try:
        existing = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        existing = None

if existing and existing.get("op_id") == op_id:
    emit(existing)
    raise SystemExit(0)

if P.get("kill_prev_op") and existing and existing.get("phase") not in ("done", "error"):
    prev_pid = int(existing.get("pid") or 0)
    if prev_pid > 1 and prev_pid != os.getpid():
        try:
            os.killpg(prev_pid, signal.SIGTERM)
        except Exception:
            try:
                os.kill(prev_pid, signal.SIGTERM)
            except Exception:
                pass
        for _ in range(15):
            try:
                os.kill(prev_pid, 0)
                time.sleep(0.1)
            except Exception:
                break
        try:
            os.killpg(prev_pid, signal.SIGKILL)
        except Exception:
            try:
                os.kill(prev_pid, signal.SIGKILL)
            except Exception:
                pass

now = datetime.datetime.now(datetime.timezone.utc).strftime("%%Y-%%m-%%dT%%H:%%M:%%SZ")
init_state = {
    "op_id": op_id,
    "kind": kind,
    "pid": 0,
    "phase": "starting",
    "detail": "launching detached worker",
    "error": "",
    "rc": 0,
    "started_at": now,
    "finished_at": "",
}
tmp_state = Path(f"{state_path}.init.tmp")
tmp_state.write_text(json.dumps(init_state), encoding="utf-8")
os.replace(tmp_state, state_path)

tmp_worker = Path(f"{worker_path}.tmp")
tmp_worker.write_bytes(base64.b64decode(P["worker_b64"]))
os.chmod(tmp_worker, 0o700)
os.replace(tmp_worker, worker_path)

# Spawn via a short-lived intermediate process that immediately exits so the detached
# worker is reparented to PID 1 (preventing zombie accumulation in the Jupyter kernel).
launcher = (
    "import subprocess, sys; "
    "lf = open(sys.argv[1], 'wb'); "
    "subprocess.Popen(sys.argv[2:], stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)"
)
subprocess.run(
    [sys.executable, "-c", launcher, str(log_path), sys.executable, str(worker_path), json.dumps(P["worker_params"])],
    check=True,
)

time.sleep(0.2)
cur = init_state
if state_path.exists():
    try:
        loaded = json.loads(state_path.read_text(encoding="utf-8"))
        if loaded.get("op_id") == op_id:
            cur = loaded
    except Exception:
        pass
emit(cur)
`, string(paramsJSON))
}

// BuildPollStopOpPython polls the non-blocking detached stop/sync worker in <0.5s,
// keeping Colab's Jupyter kernel alive and reporting live phase, Drive sync progress, and disk space.
func BuildPollStopOpPython(opID, kind, workdir string) string {
	k := normalizeStopOpKind(kind)
	if workdir == "" {
		workdir = config.DefaultWorkdir
	}
	return fmt.Sprintf(`import json, os, shutil, subprocess
from pathlib import Path

op_id = %q
kind = %q
workdir = Path(%q)
meta = workdir / ".colab-runner"
state_path = Path(f"/tmp/colab-runner-op-{kind}.json")
log_path = Path(f"/tmp/colab-runner-op-{kind}.log")

def tmux_alive(name):
    try:
        return subprocess.run(["tmux", "has-session", "-t", name], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False

def pid_alive(pid):
    if not pid or pid <= 1:
        return False
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        try:
            raw = stat_path.read_text(encoding="utf-8", errors="replace")
            rparen = raw.rfind(")")
            if rparen > 0:
                fields = raw[rparen + 1:].split()
                if fields and fields[0] == "Z":
                    return False
        except Exception:
            pass
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except Exception:
        return False

def read_state():
    if not state_path.exists():
        return None
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return None

st = read_state()
if not st or st.get("op_id") != op_id:
    st = {
        "op_id": op_id,
        "kind": kind,
        "pid": 0,
        "phase": "error",
        "detail": "operation state missing or superseded",
        "error": "remote stop/sync operation state missing or superseded",
        "rc": 1,
    }
else:
    phase = st.get("phase", "")
    pid = int(st.get("pid") or 0)
    if phase not in ("done", "error") and pid > 0 and not pid_alive(pid):
        # Re-read once in case worker exited right after writing done/error.
        st2 = read_state()
        if st2 and st2.get("op_id") == op_id:
            st = st2
        if st.get("phase") not in ("done", "error"):
            st["phase"] = "error"
            st["error"] = f"remote detached {kind} worker (pid {pid}) exited unexpectedly"
            st["rc"] = 1

last_sync = ""
ls_path = meta / "last_sync.txt"
if ls_path.exists():
    try:
        last_sync = ls_path.read_text(encoding="utf-8").strip()
    except Exception:
        pass

dt, du, df = 0.0, 0.0, 0.0
for target in (workdir, Path("/content"), Path("/")):
    if target.exists():
        try:
            u = shutil.disk_usage(str(target))
            dt = round(u.total / (1024 ** 3), 2)
            du = round(u.used / (1024 ** 3), 2)
            df = round(u.free / (1024 ** 3), 2)
            break
        except Exception:
            pass

tail = ""
if log_path.exists():
    try:
        for line in reversed(log_path.read_text(encoding="utf-8", errors="replace").splitlines()):
            s = line.strip()
            if s:
                tail = s[-240:]
                break
        # Prefer last sync progress line if available while syncing.
    except Exception:
        pass

st["kind"] = kind
st["job_alive"] = tmux_alive("job")
st["sync_alive"] = tmux_alive("sync")
st["last_sync"] = last_sync
st["log_tail"] = tail
st["disk_total_gb"] = dt
st["disk_used_gb"] = du
st["disk_free_gb"] = df

print("COLAB_RUNNER_STOP=" + json.dumps(st))
`, opID, k, workdir)
}

// ParseStopOpStatus extracts StopOpStatus from `colab exec` stdout.
func ParseStopOpStatus(stdout string) (*StopOpStatus, error) {
	const prefix = "COLAB_RUNNER_STOP="
	for _, line := range strings.Split(stdout, "\n") {
		line = strings.TrimSpace(line)
		if idx := strings.Index(line, prefix); idx >= 0 {
			raw := line[idx+len(prefix):]
			var res StopOpStatus
			if err := json.Unmarshal([]byte(raw), &res); err != nil {
				return nil, fmt.Errorf("decode stop status JSON: %w", err)
			}
			return &res, nil
		}
	}
	return nil, fmt.Errorf("stop status marker not found in output")
}

func pyBool(b bool) string {
	if b {
		return "True"
	}
	return "False"
}

const bootstrapWorkerPython = `import base64, datetime, glob, gzip, hashlib, json, os, shlex, shutil, subprocess, sys, tarfile
from pathlib import Path

P = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
op_id = P["op_id"]
state_dir = Path(os.environ.get("COLAB_RUNNER_BOOTSTRAP_DIR", "/tmp"))
state_path = state_dir / "colab-runner-bootstrap.json"
log_path = state_dir / "colab-runner-bootstrap.log"
setup_marker = Path(os.environ.get("COLAB_RUNNER_SETUP_MARKER", "/tmp/colab_runner_setup.sha256"))
sync_bin = Path(os.environ.get("COLAB_RUNNER_SYNC_BIN", "/usr/local/bin/colab-runner-sync"))
drive_bin = Path(os.environ.get("COLAB_RUNNER_DRIVE_BIN", "/usr/local/bin/colab-runner-drive"))
drive_conf = Path(os.environ.get("COLAB_RUNNER_DRIVE_CONF", "/root/.config/colab-runner/drive.conf"))
baseline_path = state_dir / "colab_code_baseline.json"

workdir = Path(P["workdir"])
meta = workdir / ".colab-runner"

my_pid = os.getpid()
try:
    my_pgid = os.getpgrp()
except Exception:
    my_pgid = my_pid

def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

started_at = utc_now()
is_warm = False
setup_ran = False

def is_superseded():
    if not state_path.exists():
        return False
    try:
        cur = json.loads(state_path.read_text(encoding="utf-8"))
        cur_op = cur.get("op_id")
        if bool(cur_op) and cur_op != op_id:
            return True
        if cur_op == op_id and cur.get("phase") == "killed":
            return True
        return False
    except Exception:
        return False

def read_log_tail():
    if not log_path.exists():
        return ""
    try:
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 65536))
            raw = f.read().decode("utf-8", errors="replace")
        for line in reversed(raw.splitlines()):
            parts = [s.strip() for s in line.split("\r") if s.strip()]
            if parts:
                return parts[-1][-240:]
    except Exception:
        pass
    return ""

def write_state(phase, detail="", err="", rc=0, finished_at=""):
    if is_superseded():
        sys.exit(0)
    payload = {
        "op_id": op_id,
        "run_id": P["run_id"],
        "pid": my_pid,
        "pgid": my_pgid,
        "phase": phase,
        "detail": detail,
        "error": err,
        "rc": rc,
        "warm_reuse": is_warm,
        "restored": (meta / "restored.ok").exists(),
        "standby_prepped": (meta / "standby_prepped.ok").exists(),
        "setup_done": setup_marker.exists(),
        "setup_ran": setup_ran,
        "started_at": started_at,
        "updated_at": utc_now(),
        "finished_at": finished_at,
    }
    tmp = Path(f"{state_path}.{my_pid}.tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, state_path)

def sh(cmd, check=True):
    sys.stdout.flush()
    sys.stderr.flush()
    r = subprocess.run(["bash", "-lc", cmd])
    sys.stdout.flush()
    sys.stderr.flush()
    if check and r.returncode != 0:
        raise RuntimeError(f"cmd failed (rc={r.returncode}): {cmd}")
    return r

def atomic_write_bytes(path, data, mode=None):
    tmp = Path(f"{path}.{my_pid}.tmp")
    tmp.write_bytes(data)
    if mode is not None:
        os.chmod(tmp, mode)
    os.replace(tmp, path)

def unpack_tarball(archive_path):
    baseline = {}
    with tarfile.open(archive_path, "r:gz") as tf:
        members = tf.getmembers()
        if hasattr(tarfile, "data_filter"):
            tf.extractall(workdir, filter="data")
        else:
            tf.extractall(workdir)
        for m in members:
            if m.isfile() or m.issym():
                rel = m.name[2:] if m.name.startswith("./") else m.name.lstrip("/")
                p = workdir / rel
                try:
                    st = p.lstat()
                    baseline[rel] = [st.st_size, st.st_mtime_ns]
                except OSError:
                    pass
    baseline_path.write_text(json.dumps(baseline), encoding="utf-8")
    return len(baseline)

try:
    write_state("starting", "preparing workdir")
    workdir.mkdir(parents=True, exist_ok=True)
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "logs").mkdir(parents=True, exist_ok=True)

    is_warm = bool(P["warm_reuse"]) and (meta / "restored.ok").exists()
    is_standby_prepped = bool(P["warm_reuse"]) and (meta / "standby_prepped.ok").exists()
    setup_skip_warm = is_warm or is_standby_prepped
    if bool(P["warm_reuse"]) and not is_warm:
        if is_standby_prepped:
            print("[bootstrap] promoted standby VM detected (standby_prepped.ok without restored.ok); running Drive delta restore before enabling sync.", flush=True)
        else:
            print("[bootstrap] warm_reuse requested but restored.ok missing; running full restore.", flush=True)

    # Always install pure-Python colab-runner-drive CLI atomically on PATH (zero rclone binary!).
    drive_bin.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(drive_bin, gzip.decompress(base64.b64decode(P["drive_cli_gz"])), 0o755)

    drive_conf_src = Path("/content/.colab_runner_drive.conf")
    legacy_conf_src = Path("/content/.colab_runner_rclone.conf")
    direct_code = Path("/content/.colab_runner_code.tar.gz")

    if not P["no_drive_sync"]:
        src = drive_conf_src if drive_conf_src.exists() else legacy_conf_src
        legacy_rclone_conf = Path("/root/.config/rclone/rclone.conf")
        if P["rclone_conf_up"] or (not drive_conf.exists() and src.exists()):
            drive_conf.parent.mkdir(parents=True, exist_ok=True)
            if src.exists():
                shutil.move(str(src), str(drive_conf))
                os.chmod(drive_conf, 0o600)
            elif not drive_conf.exists() and not legacy_rclone_conf.exists() and not os.environ.get("COLAB_RUNNER_DRIVE_CONFIG"):
                raise RuntimeError(f"drive config missing at /content/.colab_runner_drive.conf and {drive_conf}")
        elif not drive_conf.exists() and not legacy_rclone_conf.exists() and not os.environ.get("COLAB_RUNNER_DRIVE_CONFIG"):
            raise RuntimeError(f"drive config missing at {drive_conf}")

        remote = P["remote"]
        code_remote = remote.rstrip("/") + "/.colab-runner/code.tar.gz"
        code_tmp = state_dir / "colab_code.tar.gz"

        def restore_from_drive():
            write_state("drive_restore", f"checking remote {remote}")
            probe = subprocess.run([str(drive_bin), "lsf", "--max-depth", "1", remote], capture_output=True, text=True)
            if probe.returncode == 0:
                write_state("drive_restore", f"restoring {remote} -> {workdir}")
                print(f"[bootstrap] restoring {remote} -> {workdir}...", flush=True)
                sh(
                    f"{shlex.quote(str(drive_bin))} copy {json.dumps(remote)} {json.dumps(str(workdir))} "
                    "--exclude '/.colab-runner/code.tar.gz' "
                    "--transfers 16 --checkers 16 --fast-list --multi-thread-streams 8 --buffer-size 64M "
                    "--contimeout 30s --timeout 2m --low-level-retries 3 --retries 2 "
                    "--stats 10s --stats-one-line -v"
                )
            elif probe.returncode == 3:
                print(f"[bootstrap] remote {remote} does not exist yet (starting fresh workdir).", flush=True)
            else:
                raise RuntimeError(f"drive remote check failed (rc={probe.returncode}): {(probe.stderr or probe.stdout).strip()}")

        def unpack_drive_code():
            write_state("unpack_code", f"checking code archive {code_remote}")
            probe = subprocess.run([str(drive_bin), "lsf", code_remote], capture_output=True, text=True)
            if probe.returncode == 0:
                write_state("unpack_code", f"downloading & unpacking {code_remote}")
                print(f"[bootstrap] downloading & unpacking code archive {code_remote}...", flush=True)
                sh(
                    f"{shlex.quote(str(drive_bin))} copyto {json.dumps(code_remote)} {json.dumps(str(code_tmp))} "
                    "--contimeout 30s --timeout 2m --low-level-retries 3 --retries 2 "
                    "--stats 10s --stats-one-line -v"
                )
                count = unpack_tarball(code_tmp)
                code_tmp.unlink(missing_ok=True)
                print(f"[bootstrap] unpacked {count} archived files into {workdir}.", flush=True)
            elif probe.returncode != 3:
                raise RuntimeError(f"drive code archive check failed (rc={probe.returncode}): {(probe.stderr or probe.stdout).strip()}")

        manifest_path = meta / "standby_drive_manifest.json"

        def list_remote_files():
            r = subprocess.run(
                [str(drive_bin), "lsf", "-R", "--files-only", "--exclude", "/.colab-runner/**", remote],
                capture_output=True,
                text=True,
            )
            if r.returncode == 0:
                return {ln.strip() for ln in r.stdout.splitlines() if ln.strip()}
            if r.returncode == 3:
                return set()
            return None

        def record_standby_drive_manifest():
            rem_files = list_remote_files()
            if rem_files is None:
                return
            manifest = {}
            for rel in sorted(rem_files):
                if rel.startswith(".colab-runner/") or rel == ".colab-runner" or ".." in Path(rel).parts:
                    continue
                p = workdir / rel
                try:
                    st = p.lstat()
                    if not p.is_symlink() and p.is_file():
                        manifest[rel] = [st.st_size, st.st_mtime_ns]
                except OSError:
                    pass
            atomic_write_bytes(manifest_path, json.dumps(manifest).encode("utf-8"))

        def prune_deleted_standby_files():
            if not manifest_path.exists():
                return
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                manifest_path.unlink(missing_ok=True)
                return
            rem_files = list_remote_files()
            if rem_files is None:
                return
            pruned = 0
            for rel, sig in manifest.items():
                if rel in rem_files:
                    continue
                if rel.startswith(".colab-runner/") or rel == ".colab-runner" or ".." in Path(rel).parts:
                    continue
                if not (isinstance(sig, list) and len(sig) == 2):
                    continue
                p = workdir / rel
                try:
                    st = p.lstat()
                    if (not p.is_symlink()) and p.is_file() and st.st_size == sig[0] and st.st_mtime_ns == sig[1]:
                        p.unlink(missing_ok=True)
                        pruned += 1
                        parent = p.parent
                        while parent != workdir and str(parent).startswith(str(workdir)):
                            try:
                                parent.rmdir()
                            except OSError:
                                break
                            parent = parent.parent
                except OSError:
                    pass
            manifest_path.unlink(missing_ok=True)
            if pruned > 0:
                print(f"[bootstrap] pruned {pruned} stale prep-time file(s) deleted on Drive before cutover.", flush=True)

        if is_warm and not P.get("force_drive_restore"):
            print("[bootstrap] warm VM reuse: preserving /content/work and /tmp caches (skipping Drive restore).", flush=True)
            if P["has_new_code"]:
                unpack_drive_code()
        elif (is_warm or is_standby_prepped) and (P.get("force_drive_restore") or is_standby_prepped):
            # Keep 'copy' (not 'sync') during delta restore: outbound colab-runner-sync skips unchanged
            # files from code.tar.gz and excludes .venv/**, so Drive->local sync would delete source files/venvs!
            # Then prune only manifest-tracked prep-time Drive files that disappeared on Drive and remain unchanged.
            print("[bootstrap] cutover delta restore: pulling latest Drive changes onto pre-bootstrapped VM...", flush=True)
            restore_from_drive()
            prune_deleted_standby_files()
            if P["has_new_code"]:
                unpack_drive_code()
        else:
            if P["has_new_code"]:
                restore_from_drive()
                if P.get("standby_prep"):
                    record_standby_drive_manifest()
                unpack_drive_code()
            else:
                unpack_drive_code()
                restore_from_drive()
                if P.get("standby_prep"):
                    record_standby_drive_manifest()
    else:
        if P["has_new_code"] and direct_code.exists():
            write_state("unpack_code", "unpacking uploaded code archive")
            count = unpack_tarball(direct_code)
            print(f"[bootstrap] unpacked {count} uploaded code files into {workdir}.", flush=True)
        elif setup_skip_warm:
            print("[bootstrap] warm VM reuse: preserving /content/work and /tmp caches.", flush=True)

    write_state("write_scripts", "writing runner helper scripts")
    # Mark restore verified BEFORE allowing any outbound Drive sync.
    # During StandbyPrep, NEVER write restored.ok — write standby_prepped.ok instead so
    # colab-runner-sync refuses to run on an un-promoted standby (preventing stale standby
    # state from mirroring over newer primary checkpoints on Drive!).
    if P.get("standby_prep"):
        (meta / "restored.ok").unlink(missing_ok=True)
        (meta / "standby_prepped.ok").write_text(P["run_id"] + "\n", encoding="utf-8")
    else:
        (meta / "standby_prepped.ok").unlink(missing_ok=True)
        (meta / "restored.ok").write_text(P["run_id"] + "\n", encoding="utf-8")

    atomic_write_bytes(meta / "excludes", base64.b64decode(P["excludes"]))
    sync_bin.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(sync_bin, base64.b64decode(P["sync_helper"]), 0o755)

    job_sh = meta / "run_job.sh"
    atomic_write_bytes(job_sh, base64.b64decode(P["job_script"]), 0o755)

    user_cmd_sh = meta / "user_cmd.sh"
    atomic_write_bytes(user_cmd_sh, base64.b64decode(P["user_cmd"]), 0o755)

    sync_sh = meta / "run_sync_loop.sh"
    new_sync_bytes = base64.b64decode(P["sync_loop"])
    sync_changed = (not sync_sh.exists()) or (sync_sh.read_bytes() != new_sync_bytes)
    atomic_write_bytes(sync_sh, new_sync_bytes, 0o755)

    if P["setup"]:
        write_state("setup", "checking --setup hash and marker")
        h = hashlib.sha256()
        h.update(P["setup"].encode("utf-8"))
        manifest_paths = set()
        for pat in ("requirements*.txt", "pyproject.toml", "uv.lock", "setup.py", "setup.cfg"):
            for mp in glob.glob(str(workdir / pat)):
                if os.path.isfile(mp):
                    manifest_paths.add(mp)
        for mp in sorted(manifest_paths):
            h.update(b"\0" + os.path.basename(mp).encode("utf-8") + b"\0")
            h.update(Path(mp).read_bytes())
        setup_hash = h.hexdigest()
        marker_exists = setup_marker.exists()
        marker_matches = False
        if marker_exists:
            try:
                marker_matches = setup_marker.read_text(encoding="utf-8").strip() == setup_hash
            except Exception:
                marker_matches = False
        if setup_skip_warm and (not P["rerun_setup"]) and marker_matches:
            print("[bootstrap] skipping --setup (unchanged on warm VM; pass --rerun-setup to force).", flush=True)
            write_state("setup", "skipped --setup (unchanged on warm VM)")
        else:
            reason = "running --setup command"
            if setup_skip_warm and not marker_exists:
                reason = "setup marker missing on warm VM; running --setup command"
            elif P["rerun_setup"]:
                reason = "running --setup command (--rerun-setup)"
            print(f"[bootstrap] {reason}...", flush=True)
            write_state("setup", reason)
            sh(f"cd {json.dumps(str(workdir))} && {P['setup']}")
            setup_marker.write_text(setup_hash + "\n", encoding="utf-8")
            setup_ran = True

    write_state("launch_tmux", "preparing tmux runtime")
    if not shutil.which("tmux"):
        print("[bootstrap] installing tmux...", flush=True)
        sh("apt-get update -qq && apt-get install -y -qq tmux")

    if P.get("standby_prep"):
        if P["no_drive_sync"] and P["has_new_code"]:
            direct_code.unlink(missing_ok=True)
        print("[bootstrap] standby pre-bootstrap complete (sync/job deferred until cutover).", flush=True)
        write_state("done", "standby pre-bootstrap complete (sync/job deferred until cutover)", rc=0, finished_at=utc_now())
        sys.exit(0)

    write_state("launch_tmux", "launching tmux sessions")

    if not P["no_drive_sync"]:
        sync_alive = subprocess.run(["tmux", "has-session", "-t", "sync"], capture_output=True).returncode == 0
        if (not is_warm) or sync_changed or (not sync_alive):
            subprocess.run(["tmux", "kill-session", "-t", "sync"], capture_output=True)
            r = subprocess.run(["tmux", "new-session", "-d", "-s", "sync", str(sync_sh)])
            if r.returncode != 0:
                raise RuntimeError(f"tmux new-session sync failed (rc={r.returncode})")
    else:
        subprocess.run(["tmux", "kill-session", "-t", "sync"], capture_output=True)

    launched_run_path = meta / "launched_run_id"
    chk = subprocess.run(["tmux", "has-session", "-t", "job"], capture_output=True)
    if chk.returncode != 0:
        # Write launched_run_id atomically BEFORE tmux new-session so a kill/timeout landing
        # right after tmux creates the session never sees the previous run's stale ID.
        atomic_write_bytes(launched_run_path, (P["run_id"] + "\n").encode("utf-8"))
        r = subprocess.run(["tmux", "new-session", "-d", "-s", "job", str(job_sh)])
        if r.returncode != 0:
            launched_run_path.unlink(missing_ok=True)
            raise RuntimeError(f"tmux new-session job failed (rc={r.returncode})")
        print("[bootstrap] started tmux session 'job'.", flush=True)
    else:
        already_same = False
        if launched_run_path.exists():
            try:
                already_same = launched_run_path.read_text(encoding="utf-8").strip() == P["run_id"]
            except Exception:
                already_same = False
        if already_same and (meta / "restored.ok").exists():
            print(f"[bootstrap] tmux session 'job' is already running for run_id={P['run_id']}; treating as launched.", flush=True)
        else:
            raise RuntimeError("tmux session 'job' is already running; stop or replace it before launching a new job")

    # Clean up temporary upload staging file only once bootstrap succeeds (so retries remain idempotent).
    if P["no_drive_sync"] and P["has_new_code"]:
        direct_code.unlink(missing_ok=True)

    write_state("done", "started tmux session 'job'", rc=0, finished_at=utc_now())
except Exception as exc:
    tail = read_log_tail()
    err = str(exc)
    if tail and tail not in err:
        err = f"{err} | {tail}"
    write_state("error", detail="bootstrap failed", err=err, rc=1, finished_at=utc_now())
    print(f"[bootstrap] ERROR: {err}", file=sys.stderr, flush=True)
    sys.exit(1)
`

// BuildStartBootstrapOpPython launches a detached remote bootstrap worker outside the Jupyter
// kernel and returns immediately (<1s) with COLAB_RUNNER_BOOTSTRAP=<json>. Idempotent on opts.OpID.
func BuildStartBootstrapOpPython(cfg *config.RunConfig, opts BootstrapOptions) string {
	opID := opts.OpID
	if opID == "" {
		opID = config.NewRunID()
	}
	syncHelperB64 := b64(BuildSyncHelperScript(cfg))
	jobScriptB64 := b64(BuildJobWrapperScriptWithLog(cfg, opts.JobLogFile))
	userCmdB64 := b64("#!/usr/bin/env bash\n" + cfg.Cmd + "\n")
	syncLoopB64 := b64(BuildSyncLoopScript(cfg))
	excludesB64 := b64(strings.Join(cfg.Excludes, "\n") + "\n")

	workerParams := map[string]any{
		"op_id":               opID,
		"workdir":             cfg.Workdir,
		"remote":              cfg.Remote,
		"no_drive_sync":       cfg.NoDriveSync,
		"rclone_conf_up":      opts.RcloneConfUploaded,
		"warm_reuse":          opts.WarmReuse,
		"has_new_code":        opts.HasNewCode,
		"rerun_setup":         opts.RerunSetup,
		"standby_prep":        opts.StandbyPrep,
		"force_drive_restore": opts.ForceDriveRestore,
		"setup":               cfg.Setup,
		"run_id":              cfg.RunID,
		"drive_cli_gz":        buildDriveCLIGzipB64(),
		"sync_helper":         syncHelperB64,
		"job_script":          jobScriptB64,
		"user_cmd":            userCmdB64,
		"sync_loop":           syncLoopB64,
		"excludes":            excludesB64,
	}
	paramsJSON, _ := json.Marshal(map[string]any{
		"op_id":         opID,
		"workdir":       cfg.Workdir,
		"kill_prev_op":  opts.KillPrevOp,
		"worker_b64":    b64(bootstrapWorkerPython),
		"worker_params": workerParams,
	})

	return fmt.Sprintf(`import base64, datetime, json, os, shutil, signal, subprocess, sys, time
from pathlib import Path

P = json.loads(%q)
op_id = P["op_id"]
workdir = Path(P["workdir"])
meta = workdir / ".colab-runner"
state_dir = Path(os.environ.get("COLAB_RUNNER_BOOTSTRAP_DIR", "/tmp"))
state_dir.mkdir(parents=True, exist_ok=True)
state_path = state_dir / "colab-runner-bootstrap.json"
log_path = state_dir / "colab-runner-bootstrap.log"
worker_path = state_dir / "colab-runner-bootstrap-worker.py"
params_path = state_dir / "colab-runner-bootstrap-params.json"
setup_marker = Path(os.environ.get("COLAB_RUNNER_SETUP_MARKER", "/tmp/colab_runner_setup.sha256"))

def tmux_alive(name):
    try:
        return subprocess.run(["tmux", "has-session", "-t", name], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False

def pid_alive(pid):
    if not pid or pid <= 1:
        return False
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        try:
            raw = stat_path.read_text(encoding="utf-8", errors="replace")
            rparen = raw.rfind(")")
            if rparen > 0:
                fields = raw[rparen + 1:].split()
                if fields and fields[0] == "Z":
                    return False
        except Exception:
            pass
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except Exception:
        return False

def is_bootstrap_worker_pid(pid):
    if not pid_alive(pid):
        return False
    cmd_path = Path(f"/proc/{pid}/cmdline")
    if cmd_path.exists():
        try:
            raw = cmd_path.read_bytes().decode("utf-8", errors="ignore")
            return "colab-runner-bootstrap-worker" in raw
        except Exception:
            return False
    return True

def read_launched_run_id():
    lp = meta / "launched_run_id"
    if lp.exists():
        try:
            return lp.read_text(encoding="utf-8").strip()
        except Exception:
            pass
    return ""

def read_pgid_activity(target_pid, target_pgid):
    cpu_ticks = 0
    io_bytes = 0
    proc_root = Path("/proc")
    if not proc_root.is_dir() or (target_pid <= 1 and target_pgid <= 1):
        return cpu_ticks, io_bytes
    try:
        for entry in os.scandir("/proc"):
            if not entry.name.isdigit():
                continue
            p = int(entry.name)
            try:
                raw = Path(f"/proc/{p}/stat").read_text(encoding="utf-8", errors="replace")
                rparen = raw.rfind(")")
                if rparen <= 0:
                    continue
                fields = raw[rparen + 1:].split()
                if len(fields) < 13:
                    continue
                pgrp = int(fields[2])
                if p != target_pid and (target_pgid <= 1 or pgrp != target_pgid):
                    continue
                cpu_ticks += int(fields[11]) + int(fields[12])
            except Exception:
                continue
            try:
                io_raw = Path(f"/proc/{p}/io").read_text(encoding="utf-8", errors="replace")
                for line in io_raw.splitlines():
                    if line.startswith(("rchar:", "wchar:", "read_bytes:", "write_bytes:")):
                        parts = line.split(":", 1)
                        if len(parts) == 2:
                            io_bytes += int(parts[1].strip())
            except Exception:
                pass
    except Exception:
        pass
    return cpu_ticks, io_bytes

def read_extras(state):
    dt, du, df = 0.0, 0.0, 0.0
    for target in (workdir, Path("/content"), Path("/")):
        if target.exists():
            try:
                u = shutil.disk_usage(str(target))
                dt = round(u.total / (1024 ** 3), 2)
                du = round(u.used / (1024 ** 3), 2)
                df = round(u.free / (1024 ** 3), 2)
                break
            except Exception:
                pass
    log_bytes = 0
    log_mtime_ns = 0
    tail = ""
    if log_path.exists():
        try:
            lst = log_path.stat()
            log_bytes = lst.st_size
            log_mtime_ns = lst.st_mtime_ns
            with open(log_path, "rb") as f:
                f.seek(max(0, log_bytes - 65536))
                raw = f.read().decode("utf-8", errors="replace")
            for line in reversed(raw.splitlines()):
                parts = [s.strip() for s in line.split("\r") if s.strip()]
                if parts:
                    tail = parts[-1][-240:]
                    break
        except Exception:
            pass
    pid = int(state.get("pid") or 0)
    pgid = int(state.get("pgid") or pid)
    cpu_ticks, io_bytes = read_pgid_activity(pid, pgid)
    return log_bytes, log_mtime_ns, tail, cpu_ticks, io_bytes, dt, du, df

def emit(state):
    log_bytes, log_mtime_ns, tail, cpu_ticks, io_bytes, dt, du, df = read_extras(state)
    out = dict(state)
    out["op_id"] = out.get("op_id") or op_id
    out["run_id"] = out.get("run_id") or P["worker_params"].get("run_id", "")
    out["launched_run_id"] = read_launched_run_id()
    out["job_alive"] = tmux_alive("job")
    out["sync_alive"] = tmux_alive("sync")
    out["restored"] = (meta / "restored.ok").exists()
    out["standby_prepped"] = (meta / "standby_prepped.ok").exists()
    out["setup_done"] = setup_marker.exists()
    out["log_bytes"] = log_bytes
    out["log_mtime_ns"] = log_mtime_ns
    out["log_tail"] = tail
    out["proc_cpu_ticks"] = cpu_ticks
    out["proc_io_bytes"] = io_bytes
    out["disk_total_gb"] = dt
    out["disk_used_gb"] = du
    out["disk_free_gb"] = df
    print("COLAB_RUNNER_BOOTSTRAP=" + json.dumps(out))

existing = None
if state_path.exists():
    try:
        existing = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        existing = None

def any_bootstrap_worker_running():
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return False
    my_pid = os.getpid()
    try:
        for entry in os.scandir("/proc"):
            if not entry.name.isdigit():
                continue
            p = int(entry.name)
            if p == my_pid or p <= 1:
                continue
            try:
                raw = Path(f"/proc/{p}/cmdline").read_bytes().decode("utf-8", errors="ignore")
                if "colab-runner-bootstrap-worker" in raw and pid_alive(p):
                    return True
            except Exception:
                continue
    except Exception:
        pass
    return False

if existing and existing.get("op_id") == op_id:
    ex_phase = existing.get("phase", "")
    ex_pid = int(existing.get("pid") or 0)
    should_relaunch_stuck_init = False
    if ex_phase not in ("done", "error", "killed") and ex_pid == 0 and existing.get("started_at"):
        try:
            started = datetime.datetime.strptime(existing["started_at"], "%%Y-%%m-%%dT%%H:%%M:%%SZ").replace(tzinfo=datetime.timezone.utc)
            if (datetime.datetime.now(datetime.timezone.utc) - started).total_seconds() >= 3 and not any_bootstrap_worker_running():
                should_relaunch_stuck_init = True
        except Exception:
            pass
    if not should_relaunch_stuck_init:
        emit(existing)
        raise SystemExit(0)

# M1: Never allow two detached bootstrap workers to run concurrently.
# If an identical run_id bootstrap worker is already alive and kill_prev_op is False
# (e.g. watchdog restarted after local crash/offline), adopt it instead of duplicating work;
# otherwise cleanly terminate the prior worker (verified via /proc cmdline) before starting.
if existing and existing.get("op_id") != op_id and existing.get("phase") not in ("done", "error", "killed"):
    prev_pid = int(existing.get("pid") or 0)
    prev_pgid = int(existing.get("pgid") or prev_pid)
    prev_live = is_bootstrap_worker_pid(prev_pid)
    same_run = bool(P["worker_params"].get("run_id")) and existing.get("run_id") == P["worker_params"].get("run_id")
    if prev_live and same_run and not P.get("kill_prev_op"):
        emit(existing)
        raise SystemExit(0)
    if prev_live:
        my_pid = os.getpid()
        try:
            my_pgid = os.getpgrp()
        except Exception:
            my_pgid = my_pid
        for sig in (signal.SIGTERM, signal.SIGKILL):
            if prev_pgid > 1 and prev_pgid != my_pgid:
                try:
                    os.killpg(prev_pgid, sig)
                except Exception:
                    pass
            if prev_pid > 1 and prev_pid != my_pid:
                try:
                    os.kill(prev_pid, sig)
                except Exception:
                    pass
            if sig == signal.SIGTERM and prev_pid > 1:
                for _ in range(15):
                    if not pid_alive(prev_pid):
                        break
                    time.sleep(0.1)

now = datetime.datetime.now(datetime.timezone.utc).strftime("%%Y-%%m-%%dT%%H:%%M:%%SZ")
init_state = {
    "op_id": op_id,
    "run_id": P["worker_params"].get("run_id", ""),
    "pid": 0,
    "pgid": 0,
    "phase": "starting",
    "detail": "launching detached bootstrap worker",
    "error": "",
    "rc": 0,
    "warm_reuse": bool(P["worker_params"].get("warm_reuse")) and (meta / "restored.ok").exists(),
    "restored": (meta / "restored.ok").exists(),
    "setup_done": setup_marker.exists(),
    "setup_ran": False,
    "started_at": now,
    "updated_at": now,
    "finished_at": "",
}
tmp_state = Path(f"{state_path}.init.tmp")
tmp_state.write_text(json.dumps(init_state), encoding="utf-8")
os.replace(tmp_state, state_path)

tmp_params = Path(f"{params_path}.tmp")
tmp_params.write_text(json.dumps(P["worker_params"]), encoding="utf-8")
os.chmod(tmp_params, 0o600)
os.replace(tmp_params, params_path)

tmp_worker = Path(f"{worker_path}.tmp")
tmp_worker.write_bytes(base64.b64decode(P["worker_b64"]))
os.chmod(tmp_worker, 0o700)
os.replace(tmp_worker, worker_path)

launcher = (
    "import subprocess, sys; "
    "lf = open(sys.argv[1], 'wb'); "
    "subprocess.Popen(sys.argv[2:], stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)"
)
subprocess.run(
    [sys.executable, "-c", launcher, str(log_path), sys.executable, str(worker_path), str(params_path)],
    check=True,
)

time.sleep(0.2)
cur = init_state
if state_path.exists():
    try:
        loaded = json.loads(state_path.read_text(encoding="utf-8"))
        if loaded.get("op_id") == op_id:
            cur = loaded
    except Exception:
        pass
emit(cur)
`, string(paramsJSON))
}

// BuildPollBootstrapOpPython polls the non-blocking detached bootstrap worker in <0.5s,
// keeping Colab's Jupyter kernel alive and reporting phase, live log growth, and disk space.
func BuildPollBootstrapOpPython(opID, workdir string) string {
	if workdir == "" {
		workdir = config.DefaultWorkdir
	}
	return fmt.Sprintf(`import datetime, json, os, shutil, subprocess
from pathlib import Path

op_id = %q
workdir = Path(%q)
meta = workdir / ".colab-runner"
state_dir = Path(os.environ.get("COLAB_RUNNER_BOOTSTRAP_DIR", "/tmp"))
state_path = state_dir / "colab-runner-bootstrap.json"
log_path = state_dir / "colab-runner-bootstrap.log"
setup_marker = Path(os.environ.get("COLAB_RUNNER_SETUP_MARKER", "/tmp/colab_runner_setup.sha256"))

def tmux_alive(name):
    try:
        return subprocess.run(["tmux", "has-session", "-t", name], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False

def pid_alive(pid):
    if not pid or pid <= 1:
        return False
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        try:
            raw = stat_path.read_text(encoding="utf-8", errors="replace")
            rparen = raw.rfind(")")
            if rparen > 0:
                fields = raw[rparen + 1:].split()
                if fields and fields[0] == "Z":
                    return False
        except Exception:
            pass
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except Exception:
        return False

def read_state():
    if not state_path.exists():
        return None
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return None

st = read_state()
if not st or st.get("op_id") != op_id:
    st = {
        "op_id": op_id,
        "pid": 0,
        "phase": "error",
        "detail": "bootstrap state missing or superseded",
        "error": "remote bootstrap operation state missing or superseded",
        "rc": 1,
    }
else:
    phase = st.get("phase", "")
    pid = int(st.get("pid") or 0)
    if phase not in ("done", "error", "killed"):
        if pid > 0 and not pid_alive(pid):
            st2 = read_state()
            if st2 and st2.get("op_id") == op_id:
                st = st2
            if st.get("phase") not in ("done", "error", "killed"):
                st["phase"] = "error"
                st["error"] = f"remote detached bootstrap worker (pid {pid}) exited unexpectedly"
                st["rc"] = 1
        elif pid == 0 and st.get("started_at"):
            try:
                started = datetime.datetime.strptime(st["started_at"], "%%Y-%%m-%%dT%%H:%%M:%%SZ").replace(tzinfo=datetime.timezone.utc)
                age = (datetime.datetime.now(datetime.timezone.utc) - started).total_seconds()
                if age > 30:
                    st["phase"] = "error"
                    st["error"] = "remote detached bootstrap worker failed to initialize (pid=0 after 30s)"
                    st["rc"] = 1
            except Exception:
                pass

def read_launched_run_id():
    lp = meta / "launched_run_id"
    if lp.exists():
        try:
            return lp.read_text(encoding="utf-8").strip()
        except Exception:
            pass
    return ""

def read_pgid_activity(target_pid, target_pgid):
    cpu_ticks = 0
    io_bytes = 0
    proc_root = Path("/proc")
    if not proc_root.is_dir() or (target_pid <= 1 and target_pgid <= 1):
        return cpu_ticks, io_bytes
    try:
        for entry in os.scandir("/proc"):
            if not entry.name.isdigit():
                continue
            p = int(entry.name)
            try:
                raw = Path(f"/proc/{p}/stat").read_text(encoding="utf-8", errors="replace")
                rparen = raw.rfind(")")
                if rparen <= 0:
                    continue
                fields = raw[rparen + 1:].split()
                if len(fields) < 13:
                    continue
                pgrp = int(fields[2])
                if p != target_pid and (target_pgid <= 1 or pgrp != target_pgid):
                    continue
                cpu_ticks += int(fields[11]) + int(fields[12])
            except Exception:
                continue
            try:
                io_raw = Path(f"/proc/{p}/io").read_text(encoding="utf-8", errors="replace")
                for line in io_raw.splitlines():
                    if line.startswith(("rchar:", "wchar:", "read_bytes:", "write_bytes:")):
                        parts = line.split(":", 1)
                        if len(parts) == 2:
                            io_bytes += int(parts[1].strip())
            except Exception:
                pass
    except Exception:
        pass
    return cpu_ticks, io_bytes

dt, du, df = 0.0, 0.0, 0.0
for target in (workdir, Path("/content"), Path("/")):
    if target.exists():
        try:
            u = shutil.disk_usage(str(target))
            dt = round(u.total / (1024 ** 3), 2)
            du = round(u.used / (1024 ** 3), 2)
            df = round(u.free / (1024 ** 3), 2)
            break
        except Exception:
            pass

log_bytes = 0
log_mtime_ns = 0
tail = ""
excerpt = ""
if log_path.exists():
    try:
        lst = log_path.stat()
        log_bytes = lst.st_size
        log_mtime_ns = lst.st_mtime_ns
        with open(log_path, "rb") as f:
            f.seek(max(0, log_bytes - 65536))
            raw = f.read().decode("utf-8", errors="replace")
        lines = raw.splitlines()
        for line in reversed(lines):
            parts = [s.strip() for s in line.split("\r") if s.strip()]
            if parts:
                tail = parts[-1][-240:]
                break
        if st.get("phase") in ("done", "error", "killed"):
            excerpt = "\n".join(lines[-40:])[-4096:]
    except Exception:
        pass

w_pid = int(st.get("pid") or 0)
w_pgid = int(st.get("pgid") or w_pid)
cpu_ticks, io_bytes = read_pgid_activity(w_pid, w_pgid)

st["launched_run_id"] = read_launched_run_id()
st["job_alive"] = tmux_alive("job")
st["sync_alive"] = tmux_alive("sync")
st["restored"] = (meta / "restored.ok").exists()
st["standby_prepped"] = (meta / "standby_prepped.ok").exists()
st["setup_done"] = setup_marker.exists()
st["log_bytes"] = log_bytes
st["log_mtime_ns"] = log_mtime_ns
st["log_tail"] = tail
if excerpt:
    st["log_excerpt"] = excerpt
st["proc_cpu_ticks"] = cpu_ticks
st["proc_io_bytes"] = io_bytes
st["disk_total_gb"] = dt
st["disk_used_gb"] = du
st["disk_free_gb"] = df

print("COLAB_RUNNER_BOOTSTRAP=" + json.dumps(st))
`, opID, workdir)
}

// BuildKillBootstrapOpPython terminates a stalled detached bootstrap worker and its entire
// process group (curl, rclone, uv/pip, etc.) without touching tmux 'job' or the VM itself.
// Never signals or overwrites a worker that already reached a terminal state (done/error),
// and reports final phase + job_alive + launched_run_id so Go can resolve launch/kill races safely.
func BuildKillBootstrapOpPython(opID, workdir string) string {
	if workdir == "" {
		workdir = config.DefaultWorkdir
	}
	return fmt.Sprintf(`import json, os, signal, subprocess, time
from pathlib import Path

op_id = %q
workdir = Path(%q)
meta = workdir / ".colab-runner"
state_dir = Path(os.environ.get("COLAB_RUNNER_BOOTSTRAP_DIR", "/tmp"))
state_path = state_dir / "colab-runner-bootstrap.json"
setup_marker = Path(os.environ.get("COLAB_RUNNER_SETUP_MARKER", "/tmp/colab_runner_setup.sha256"))
my_pid = os.getpid()
try:
    my_pgid = os.getpgrp()
except Exception:
    my_pgid = my_pid

def tmux_alive(name):
    try:
        return subprocess.run(["tmux", "has-session", "-t", name], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False

def pid_alive(pid):
    if not pid or pid <= 1:
        return False
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        try:
            raw = stat_path.read_text(encoding="utf-8", errors="replace")
            rparen = raw.rfind(")")
            if rparen > 0:
                fields = raw[rparen + 1:].split()
                if fields and fields[0] == "Z":
                    return False
        except Exception:
            pass
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except Exception:
        return False

def is_bootstrap_worker_pid(pid):
    if not pid_alive(pid):
        return False
    cmd_path = Path(f"/proc/{pid}/cmdline")
    if cmd_path.exists():
        try:
            raw = cmd_path.read_bytes().decode("utf-8", errors="ignore")
            return "colab-runner-bootstrap-worker" in raw
        except Exception:
            return False
    return True

def read_state():
    if not state_path.exists():
        return None
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return None

def read_launched_run_id():
    lp = meta / "launched_run_id"
    if lp.exists():
        try:
            return lp.read_text(encoding="utf-8").strip()
        except Exception:
            pass
    return ""

killed = False
pid = 0
pgid = 0
st = read_state()

if st and (not op_id or st.get("op_id") == op_id):
    pid = int(st.get("pid") or 0)
    pgid = int(st.get("pgid") or pid)
    if st.get("phase") not in ("done", "error", "killed") and is_bootstrap_worker_pid(pid):
        for sig in (signal.SIGTERM, signal.SIGKILL):
            if pgid > 1 and pgid != my_pgid:
                try:
                    os.killpg(pgid, sig)
                    killed = True
                except Exception:
                    pass
            if pid > 1 and pid != my_pid:
                try:
                    os.kill(pid, sig)
                    killed = True
                except Exception:
                    pass
            if sig == signal.SIGTERM and pid > 1:
                for _ in range(20):
                    if not pid_alive(pid):
                        break
                    time.sleep(0.1)
    # Re-read state AFTER signaling so we NEVER overwrite a concurrent transition to done/error!
    st_latest = read_state()
    if st_latest:
        st = st_latest
    if st and (not op_id or st.get("op_id") == op_id) and st.get("phase") not in ("done", "error", "killed"):
        st["phase"] = "killed"
        st["detail"] = "killed after stall/timeout"
        tmp = Path(f"{state_path}.kill.tmp")
        tmp.write_text(json.dumps(st), encoding="utf-8")
        os.replace(tmp, state_path)

final_phase = st.get("phase", "") if st else ""
final_op_id = st.get("op_id", "") if st else ""
final_run_id = st.get("run_id", "") if st else ""
print("COLAB_RUNNER_BOOTSTRAP_KILL=" + json.dumps({
    "killed": killed,
    "pid": pid,
    "pgid": pgid,
    "op_id": final_op_id,
    "run_id": final_run_id,
    "phase": final_phase,
    "job_alive": tmux_alive("job"),
    "restored": (meta / "restored.ok").exists(),
    "setup_done": setup_marker.exists(),
    "launched_run_id": read_launched_run_id(),
}))
`, opID, workdir)
}

// ParseBootstrapKillResult extracts BootstrapKillResult from `colab exec` stdout.
func ParseBootstrapKillResult(stdout string) (*BootstrapKillResult, error) {
	const prefix = "COLAB_RUNNER_BOOTSTRAP_KILL="
	for _, line := range strings.Split(stdout, "\n") {
		line = strings.TrimSpace(line)
		if idx := strings.Index(line, prefix); idx >= 0 {
			raw := line[idx+len(prefix):]
			var res BootstrapKillResult
			if err := json.Unmarshal([]byte(raw), &res); err != nil {
				return nil, fmt.Errorf("decode bootstrap kill JSON: %w", err)
			}
			return &res, nil
		}
	}
	return nil, fmt.Errorf("bootstrap kill marker not found in output")
}

// ParseBootstrapOpStatus extracts BootstrapOpStatus from `colab exec` stdout.
func ParseBootstrapOpStatus(stdout string) (*BootstrapOpStatus, error) {
	const prefix = "COLAB_RUNNER_BOOTSTRAP="
	for _, line := range strings.Split(stdout, "\n") {
		line = strings.TrimSpace(line)
		if idx := strings.Index(line, prefix); idx >= 0 {
			raw := line[idx+len(prefix):]
			var res BootstrapOpStatus
			if err := json.Unmarshal([]byte(raw), &res); err != nil {
				return nil, fmt.Errorf("decode bootstrap status JSON: %w", err)
			}
			return &res, nil
		}
	}
	return nil, fmt.Errorf("bootstrap status marker not found in output")
}

// GPUInfo is returned by BuildGPUCheckPython right after `colab new` (or live VM attach)
// to verify Colab actually gave us the requested GPU / minimum VRAM (e.g. 80GB vs 40GB A100).
// When present on adopted live VMs, Restored and SetupDone also report whether prior bootstrap
// completed Drive restore (.colab-runner/restored.ok) and --setup (/tmp/colab_runner_setup.sha256).
type GPUInfo struct {
	HasGPU    bool    `json:"has_gpu"`
	Name      string  `json:"name"`
	VRAMMiB   float64 `json:"vram_mib"`
	Restored  *bool   `json:"restored,omitempty"`
	SetupDone *bool   `json:"setup_done,omitempty"`
}

// BuildGPUCheckPython queries nvidia-smi (and default workdir markers) on the allocated VM.
func BuildGPUCheckPython() string {
	return BuildGPUCheckPythonWithWorkdir(config.DefaultWorkdir)
}

// BuildGPUCheckPythonWithWorkdir queries nvidia-smi and restore/setup markers on the allocated VM.
func BuildGPUCheckPythonWithWorkdir(workdir string) string {
	if workdir == "" {
		workdir = config.DefaultWorkdir
	}
	return fmt.Sprintf(`import json, os, subprocess
from pathlib import Path

restored = (Path(%q) / ".colab-runner" / "restored.ok").exists()
setup_done = Path(os.environ.get("COLAB_RUNNER_SETUP_MARKER", "/tmp/colab_runner_setup.sha256")).exists()
try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
        text=True, stderr=subprocess.DEVNULL
    ).strip().splitlines()
    if out:
        parts = [p.strip() for p in out[0].split(",")]
        print("COLAB_RUNNER_GPU=" + json.dumps({"has_gpu": True, "name": parts[0], "vram_mib": float(parts[1]), "restored": restored, "setup_done": setup_done}))
    else:
        print("COLAB_RUNNER_GPU=" + json.dumps({"has_gpu": False, "name": "", "vram_mib": 0, "restored": restored, "setup_done": setup_done}))
except Exception:
    print("COLAB_RUNNER_GPU=" + json.dumps({"has_gpu": False, "name": "", "vram_mib": 0, "restored": restored, "setup_done": setup_done}))
`, workdir)
}

// ParseGPUInfo extracts GPUInfo from `colab exec` stdout.
func ParseGPUInfo(stdout string) (*GPUInfo, error) {
	const prefix = "COLAB_RUNNER_GPU="
	for _, line := range strings.Split(stdout, "\n") {
		line = strings.TrimSpace(line)
		if idx := strings.Index(line, prefix); idx >= 0 {
			var info GPUInfo
			if err := json.Unmarshal([]byte(line[idx+len(prefix):]), &info); err != nil {
				return nil, fmt.Errorf("decode gpu info: %w", err)
			}
			return &info, nil
		}
	}
	return nil, fmt.Errorf("gpu info marker not found")
}

// ParseProbeOutput extracts ProbeResult from `colab exec` stdout.
func ParseProbeOutput(stdout string) (*ProbeResult, error) {
	const prefix = "COLAB_RUNNER_PROBE="
	for _, line := range strings.Split(stdout, "\n") {
		line = strings.TrimSpace(line)
		if idx := strings.Index(line, prefix); idx >= 0 {
			raw := line[idx+len(prefix):]
			var res ProbeResult
			if err := json.Unmarshal([]byte(raw), &res); err != nil {
				return nil, fmt.Errorf("decode probe JSON: %w", err)
			}
			return &res, nil
		}
	}
	return nil, fmt.Errorf("probe marker not found in output")
}

// ParseUsageRate extracts the burn rate string (e.g. "11.06/hr" or "0.00/hr") from `colab usage` output.
func ParseUsageRate(raw string) string {
	for _, line := range strings.Split(raw, "\n") {
		lower := strings.ToLower(strings.TrimSpace(line))
		if idx := strings.Index(lower, "usage rate:"); idx >= 0 {
			val := strings.TrimSpace(line[idx+len("usage rate:"):])
			if fields := strings.Fields(val); len(fields) > 0 {
				return fields[0]
			}
		}
	}
	return ""
}
