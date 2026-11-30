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
	Heartbeat  bool   `json:"hb"`
	JobAlive   bool   `json:"job_alive"`
	SyncAlive  bool   `json:"sync_alive"`
	Restored   bool   `json:"restored"`
	StatusRun  string `json:"status_run_id"`
	ExitCode   *int   `json:"exit_code"`
	FinishedAt string `json:"finished_at"`
	LastSync   string `json:"last_sync"`
	LogTail    string `json:"log_tail"`
}

func b64(s string) string {
	return base64.StdEncoding.EncodeToString([]byte(s))
}

// BuildSyncHelperScript creates /usr/local/bin/colab-runner-sync on the VM.
// It enforces flock locking, refuses to sync unless .colab-runner/restored.ok exists,
// preserves remote .colab-runner/code.tar.gz, and skips unchanged files that came from code.tar.gz.
func BuildSyncHelperScript(cfg *config.RunConfig) string {
	return fmt.Sprintf(`#!/usr/bin/env bash
set -euo pipefail
WORKDIR=%q
REMOTE=%q
META="$WORKDIR/.colab-runner"
GUARD="$META/restored.ok"
EXCLUDES="$META/excludes"
BASELINE="/tmp/colab_code_baseline.json"
DYN_EXCLUDES="/tmp/colab_unchanged_code.excludes"
LOCK="/tmp/colab-runner-sync.lock"

if [ ! -f "$GUARD" ]; then
  echo "[colab-runner-sync] REFUSING sync: guard $GUARD missing (restore not confirmed)" >&2
  exit 2
fi

(
  flock -w 300 9
  EXTRA_ARGS=(--exclude "/.colab-runner/code.tar.gz")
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
workdir, base_path, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
base = json.loads(base_path.read_text(encoding="utf-8"))
unchanged = []
for rel, meta in base.items():
    p = workdir / rel
    try:
        st = p.lstat()
        if st.st_size == meta[0] and st.st_mtime_ns == meta[1]:
            unchanged.append("/" + rel)
    except OSError:
        pass
out_path.write_text("\n".join(unchanged) + ("\n" if unchanged else ""), encoding="utf-8")
PY
    if [ -s "$DYN_EXCLUDES" ]; then
      EXTRA_ARGS+=(--exclude-from "$DYN_EXCLUDES")
    fi
  fi
  rclone sync "$WORKDIR" "$REMOTE" \
    --drive-chunk-size 128M \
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

// BuildJobWrapperScript creates <workdir>/.colab-runner/run_job.sh executed inside tmux session "job".
// The user command itself is written verbatim to <workdir>/.colab-runner/user_cmd.sh to avoid any shell-quoting bugs.
func BuildJobWrapperScript(cfg *config.RunConfig) string {
	syncLine := "/usr/local/bin/colab-runner-sync >> /tmp/colab-runner-sync.log 2>&1 || true"
	if cfg.NoDriveSync {
		syncLine = "true"
	}
	return fmt.Sprintf(`#!/usr/bin/env bash
set -u
WORKDIR=%q
META="$WORKDIR/.colab-runner"
LOG="$META/job.log"
STATUS="$META/status.json"
USER_CMD="$META/user_cmd.sh"
RUN_ID=%q
mkdir -p "$META"

CHILD_PID=""
cleanup_trap() {
  echo "[colab-runner] $(date -u +%%Y-%%m-%%dT%%H:%%M:%%SZ) signal received, forwarding to job..." | tee -a "$LOG"
  if [ -n "$CHILD_PID" ] && kill -0 "$CHILD_PID" 2>/dev/null; then
    kill -TERM -- -"$CHILD_PID" 2>/dev/null || kill -TERM "$CHILD_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$CHILD_PID" 2>/dev/null || break
      sleep 1
    done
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
wait "$CHILD_PID"
RC=$?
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
`, cfg.Workdir, cfg.RunID, syncLine, syncLine)
}

// BuildSyncLoopScript creates <workdir>/.colab-runner/run_sync_loop.sh inside tmux session "sync".
// Writes its own log to /tmp/colab-runner-sync.log (outside workdir) so rclone never races on its own log.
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

// BuildBootstrapPython returns Python code run via `colab exec` to install rclone,
// restore the workdir from Drive (if enabled), write the restored.ok guard, and install helper scripts.
func BuildBootstrapPython(cfg *config.RunConfig, rcloneConfUploaded bool) string {
	syncHelperB64 := b64(BuildSyncHelperScript(cfg))
	jobScriptB64 := b64(BuildJobWrapperScript(cfg))
	userCmdB64 := b64("#!/usr/bin/env bash\n" + cfg.Cmd + "\n")
	syncLoopB64 := b64(BuildSyncLoopScript(cfg))
	excludesB64 := b64(strings.Join(cfg.Excludes, "\n") + "\n")

	paramsJSON, _ := json.Marshal(map[string]any{
		"workdir":        cfg.Workdir,
		"remote":         cfg.Remote,
		"no_drive_sync":  cfg.NoDriveSync,
		"rclone_conf_up": rcloneConfUploaded,
		"setup":          cfg.Setup,
		"run_id":         cfg.RunID,
		"sync_helper":    syncHelperB64,
		"job_script":     jobScriptB64,
		"user_cmd":       userCmdB64,
		"sync_loop":      syncLoopB64,
		"excludes":       excludesB64,
	})

	return fmt.Sprintf(`import base64, json, os, shutil, subprocess, sys
from pathlib import Path

P = json.loads(%q)
workdir = Path(P["workdir"])
meta = workdir / ".colab-runner"
workdir.mkdir(parents=True, exist_ok=True)
meta.mkdir(parents=True, exist_ok=True)

def sh(cmd, check=True):
    r = subprocess.run(["bash", "-lc", cmd], text=True, capture_output=True)
    if r.stdout:
        print(r.stdout, end="")
    if r.stderr:
        print(r.stderr, end="", file=sys.stderr)
    if check and r.returncode != 0:
        raise RuntimeError(f"cmd failed (rc={r.returncode}): {cmd}")
    return r

if not P["no_drive_sync"]:
    if P["rclone_conf_up"]:
        src = Path("/content/.colab_runner_rclone.conf")
        dst_dir = Path("/root/.config/rclone")
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / "rclone.conf"
        shutil.move(str(src), str(dst))
        os.chmod(dst, 0o600)

    if not shutil.which("rclone"):
        print("[bootstrap] installing static rclone...", flush=True)
        sh(
            "curl -fsSL https://downloads.rclone.org/rclone-current-linux-amd64.zip -o /tmp/rclone.zip && "
            "unzip -q -j /tmp/rclone.zip '*/rclone' -d /usr/local/bin && "
            "chmod +x /usr/local/bin/rclone && rm -f /tmp/rclone.zip"
        )

    remote = P["remote"]
    # 1. If a code archive exists on Drive, unpack it first and record baseline so unchanged
    #    repo files aren't re-uploaded individually during periodic rclone sync.
    code_remote = remote.rstrip("/") + "/.colab-runner/code.tar.gz"
    code_tmp = Path("/tmp/colab_code.tar.gz")
    if subprocess.run(["rclone", "lsf", code_remote], capture_output=True, text=True).returncode == 0:
        print(f"[bootstrap] downloading & unpacking code archive {code_remote}...", flush=True)
        sh(f"rclone copyto {json.dumps(code_remote)} {json.dumps(str(code_tmp))}")
        import tarfile
        baseline = {}
        with tarfile.open(code_tmp, "r:gz") as tf:
            members = tf.getmembers()
            tf.extractall(workdir, filter="data")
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
        code_tmp.unlink(missing_ok=True)
        print(f"[bootstrap] unpacked {len(baseline)} archived files into {workdir}.", flush=True)

    # 2. Restore saved outputs & any modified files from Drive ON TOP of unpacked code.
    probe = subprocess.run(["rclone", "lsf", "--max-depth", "1", remote], capture_output=True, text=True)
    if probe.returncode == 0:
        print(f"[bootstrap] restoring {remote} -> {workdir}...", flush=True)
        sh(
            f"rclone copy {json.dumps(remote)} {json.dumps(str(workdir))} "
            "--exclude '/.colab-runner/code.tar.gz' "
            "--transfers 16 --checkers 16 --fast-list --multi-thread-streams 4 --buffer-size 64M"
        )
    else:
        print(f"[bootstrap] remote {remote} does not exist yet (starting fresh workdir).", flush=True)
else:
    # Even with --no-drive-sync, unpack directly uploaded code archive if present.
    direct_code = Path("/content/.colab_runner_code.tar.gz")
    if direct_code.exists():
        import tarfile
        with tarfile.open(direct_code, "r:gz") as tf:
            tf.extractall(workdir, filter="data")
        direct_code.unlink(missing_ok=True)
        print(f"[bootstrap] unpacked uploaded code archive into {workdir}.", flush=True)

# Mark restore verified BEFORE allowing any outbound rclone sync.
(meta / "restored.ok").write_text(P["run_id"] + "\n", encoding="utf-8")

# Write excludes & helper scripts atomically.
(meta / "excludes").write_bytes(base64.b64decode(P["excludes"]))

sync_bin = Path("/usr/local/bin/colab-runner-sync")
sync_bin.write_bytes(base64.b64decode(P["sync_helper"]))
os.chmod(sync_bin, 0o755)

job_sh = meta / "run_job.sh"
job_sh.write_bytes(base64.b64decode(P["job_script"]))
os.chmod(job_sh, 0o755)

user_cmd_sh = meta / "user_cmd.sh"
user_cmd_sh.write_bytes(base64.b64decode(P["user_cmd"]))
os.chmod(user_cmd_sh, 0o755)

sync_sh = meta / "run_sync_loop.sh"
sync_sh.write_bytes(base64.b64decode(P["sync_loop"]))
os.chmod(sync_sh, 0o755)

# Optional user setup command (idempotent bootstrap for deps/env on every fresh VM).
if P["setup"]:
    print("[bootstrap] running --setup command...", flush=True)
    sh(f"cd {json.dumps(str(workdir))} && {P['setup']}")

# Ensure tmux exists (preinstalled on Colab, fallback install if ever absent).
if not shutil.which("tmux"):
    sh("apt-get update -qq && apt-get install -y -qq tmux")

# Start/restart background sync loop in tmux session 'sync' (if Drive sync enabled).
if not P["no_drive_sync"]:
    subprocess.run(["tmux", "kill-session", "-t", "sync"], capture_output=True)
    sh(f"tmux new-session -d -s sync {json.dumps(str(sync_sh))}")

# Start job in tmux session 'job' (unless already running for this run).
chk = subprocess.run(["tmux", "has-session", "-t", "job"], capture_output=True)
if chk.returncode != 0:
    sh(f"tmux new-session -d -s job {json.dumps(str(job_sh))}")
    print("[bootstrap] started tmux session 'job'.", flush=True)
else:
    print("[bootstrap] tmux session 'job' already running.", flush=True)

print("BOOTSTRAP_OK")
`, string(paramsJSON))
}

// BuildProbePython returns lightweight Python run via `colab exec` on every poll/heartbeat.
// Simultaneously keeps the Jupyter kernel alive (preventing Colab idle timeout) AND reports state.
func BuildProbePython(workdir string, tailLines int) string {
	if tailLines <= 0 {
		tailLines = 20
	}
	return fmt.Sprintf(`import json, subprocess
from pathlib import Path

workdir = Path(%q)
meta = workdir / ".colab-runner"

def tmux_alive(name):
    return subprocess.run(["tmux", "has-session", "-t", name], capture_output=True).returncode == 0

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

log_tail = ""
lp = meta / "job.log"
if lp.exists():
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
    "status_run_id": status.get("run_id", ""),
    "exit_code": status.get("exit_code"),
    "finished_at": status.get("finished_at", ""),
    "last_sync": last_sync,
    "log_tail": log_tail,
}))
`, workdir, tailLines)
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
func BuildGracefulShutdownPython(doSync bool) string {
	return fmt.Sprintf(`import subprocess, sys, time

# Stop periodic sync loop first so it won't race with final sync.
subprocess.run(["tmux", "kill-session", "-t", "sync"], capture_output=True)

# Ask running job to terminate gracefully via SIGTERM (run_job.sh traps TERM).
if subprocess.run(["tmux", "has-session", "-t", "job"], capture_output=True).returncode == 0:
    subprocess.run(["tmux", "send-keys", "-t", "job", "C-c"], capture_output=True)
    # Also signal the tmux pane's process group cleanly.
    pane = subprocess.run(["tmux", "list-panes", "-t", "job", "-F", "#{pane_pid}"], capture_output=True, text=True)
    for pid in pane.stdout.split():
        subprocess.run(["kill", "-TERM", pid], capture_output=True)
    for _ in range(15):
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

func pyBool(b bool) string {
	if b {
		return "True"
	}
	return "False"
}

// GPUInfo is returned by BuildGPUCheckPython right after `colab new` to verify
// Colab actually gave us the requested GPU / minimum VRAM (e.g. 80GB vs 40GB A100).
type GPUInfo struct {
	HasGPU  bool    `json:"has_gpu"`
	Name    string  `json:"name"`
	VRAMMiB float64 `json:"vram_mib"`
}

// BuildGPUCheckPython queries nvidia-smi on the newly allocated VM.
func BuildGPUCheckPython() string {
	return `import json, subprocess
try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
        text=True, stderr=subprocess.DEVNULL
    ).strip().splitlines()
    if out:
        parts = [p.strip() for p in out[0].split(",")]
        print("COLAB_RUNNER_GPU=" + json.dumps({"has_gpu": True, "name": parts[0], "vram_mib": float(parts[1])}))
    else:
        print("COLAB_RUNNER_GPU=" + json.dumps({"has_gpu": False, "name": "", "vram_mib": 0}))
except Exception:
    print("COLAB_RUNNER_GPU=" + json.dumps({"has_gpu": False, "name": "", "vram_mib": 0}))
`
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
