# `colab-runner` Operator & Project Integration Manual

`colab-runner` is a standalone Go CLI that turns ephemeral Google Colab VMs into a reliable, unattended compute runner for **12–24h+ workloads** across any of your projects.

It handles the operational plumbing once—so your individual project repos don't have to:
- **GPU acquisition loop** with fallback ordering (`--gpu A100,L4,T4`) and post-boot `nvidia-smi` hardware/VRAM verification (`--min-vram-gb`).
- **Single-archive code shipping** via `git archive` (`--git-repo` / `--git-ref`) or tar-packed `--local-dir`.
- **Kernel heartbeat keep-alive** via `colab exec` (proven 13.5h+ uninterrupted on a single T4 with zero disconnects).
- **Unattended whole-workdir save/restore** via `rclone` (`gdrive:`, `gcs:`, `r2:`, `b2:`), with anti-wipe guards, `flock` locking, and unchanged-code exclusion.
- **Auto-resume watchdog** on unexpected VM termination/preemption + **macOS & Slack/webhook notifications**.
- **Automatic billing protection** (`colab stop` + `0.00/hr` verification on completion, failure, or manual early stop) and **macOS sleep prevention** (`caffeinate -i`).

---

## 1. Architecture & Mental Model

```text
Your Mac (Local)                               Google Colab VM (Ephemeral)              Google Drive / Object Store
────────────────                               ───────────────────────────              ───────────────────────────
colab-runner start --detach                    tmux session "job"                       gdrive:colab-work/<session>/
  ├─ caffeinate -i (prevents Mac idle sleep)     └─ run_job.sh -> user_cmd.sh             ├─ .colab-runner/code.tar.gz
  ├─ Exports 1 code.tar.gz ─────────────────────────► unpacked to /content/work           ├─ checkpoints/...
  ├─ Acquires GPU & checks nvidia-smi          tmux session "sync"                        ├─ outputs/...
  ├─ Polls & sends kernel heartbeat (colab exec) └─ colab-runner-sync (flock, every Ns) ──► synced periodically + on exit
  ├─ Never holds colab ssh (avoids HTTP 429)   /tmp/ (ephemeral, NOT synced)
  ├─ Auto-reprovisions & restores on VM death    └─ HF_HOME, public datasets, sync.log
  ├─ Sends macOS + Slack/webhook alerts
  └─ Auto-stops VM on exit (0.00/hr verified)  colab-runner pull -s <name> ./out ◄──────── works anytime (even stopped)
```

### Division of Responsibilities
| Owned by `colab-runner` | Owned by your project script |
|---|---|
| Provisioning & verifying GPU/VRAM | Saving checkpoints/outputs inside `/content/work` |
| Unpacking repo code & restoring `/content/work` | Detecting & resuming from your latest checkpoint on startup |
| Running `--setup` on every fresh/recovered VM | Putting large public caches/datasets in `/tmp` |
| Keeping the Jupyter kernel alive (12–24h+) | Writing checkpoints atomically (`.tmp` → `os.replace`) |
| Periodic + `SIGTERM` + final Drive sync | Exiting `0` on success, non-zero on real failure |
| Detecting disconnects, reprovisioning, notifying | — |
| Stopping the VM when done or on `colab-runner stop` | — |

---

## 2. Prerequisites & One-Time Host Setup

1. **Install `colab-runner` binary** (installs to `~/.local/bin/colab-runner`):
   ```bash
   # Prebuilt binary (macOS & Linux, verifies SHA-256 against GitHub Releases)
   curl -fsSL https://milesuai.github.io/colab-runner/install.sh | sh
   colab-runner version
   ```
   *(Or install via Go: `go install github.com/milesuai/colab-runner/cmd/colab-runner@latest`, download an archive from [GitHub Releases](https://github.com/milesuai/colab-runner/releases), or build from source with `git clone https://github.com/milesuai/colab-runner.git && cd colab-runner && make install`.)*
2. **Google Colab CLI (`colab`)** authenticated (`colab sessions` / `colab usage` should succeed).
3. **`rclone` configured** at `~/.config/rclone/rclone.conf` with a remote (default `gdrive:`):
   - **Important for Google Drive:** Always use your **own personal Google Cloud OAuth `client_id`**, never `rclone`'s shared default `client_id` (which is throttled to `<1 MiB/s` and being retired).
   - **7-day token expiry note:** If your GCP OAuth app is in *Testing* mode, Google expires the refresh token every 7 days. To make it permanent, set **Google Auth Platform → Audience → Publishing status** to **In production** (no verification needed for personal use) and run `rclone config reconnect gdrive:`.
   - **Need `>750 GB/24h` of new writes?** Configure a `gcs:`, `r2:`, or `b2:` remote in `rclone` and pass `--remote gcs:my-bucket/job1`.
4. **Dedicated SSH key** (`~/.ssh/colab_ed25519`): Created automatically when you run `colab-runner ssh`. `colab-runner` never inspects or uses your other SSH keys.
5. **Notifications (optional Slack / webhook):**
   Add to `~/.zshrc` (keep private, never commit):
   ```bash
   export COLAB_SLACK_WEBHOOK_URL="https://hooks.slack.com/services/T.../B.../..."
   # Optional: Discord, ntfy.sh, or custom HTTP JSON endpoint
   # export COLAB_WEBHOOK_URL="https://ntfy.sh/my-topic"
   ```
   Verify immediately:
   ```bash
   source ~/.zshrc && colab-runner notify-test
   ```

---

## 3. Making Any Project Ready for `colab-runner` (5 Rules)

Follow these 5 conventions in any project repo so it runs unattended across restarts:

### Rule 1: Separate Durable Work (`/content/work`) from Ephemeral Caches (`/tmp`)
Your `--cmd` and `--setup` always run with `cwd = /content/work`. Everything under `/content/work` (except unchanged source files from `code.tar.gz` and excluded patterns) is synced to Google Drive.
- **Put in `/content/work` (relative paths `./checkpoints`, `./outputs`):** checkpoints, metrics, logs, final weights, sample outputs.
- **Put in `/tmp`:** Hugging Face model caches (`HF_HOME=/tmp/hf_cache`), public datasets (`/tmp/data`), temporary unzip scratch. Never waste Drive sync bandwidth or the 750 GB/day cap on re-downloadable public data.

### Rule 2: Write Resumable, Atomic Checkpoints
Treat every Colab VM as preemptible. On startup, check for your checkpoint; on save, write to `.tmp` then atomically `os.replace()`:

```python
import os, signal
from pathlib import Path
import torch

os.environ.setdefault("HF_HOME", "/tmp/hf_cache")

STOP_REQUESTED = False
def _on_sig(signum, _frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True

signal.signal(signal.SIGTERM, _on_sig)
signal.signal(signal.SIGINT, _on_sig)

def atomic_save(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)

ckpt_path = Path("checkpoints/latest.pt")
start_step = 0
if ckpt_path.exists():
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    optimizer.load_state_dict(ck["optimizer"])
    start_step = ck["step"] + 1

for step in range(start_step, total_steps):
    train_one_step()
    if STOP_REQUESTED:
        atomic_save({"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, ckpt_path)
        raise SystemExit(143)
    if step % save_every == 0:
        atomic_save({"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, ckpt_path)
```

*(For non-ML batch/data jobs: append completed item IDs to `outputs/done.jsonl` and skip already-present IDs on startup.)*

### Rule 3: Keep `--setup` Idempotent & Fast
When a VM restarts on a fresh host, `/content/work` is restored from Drive, **but** system Python packages (`/usr/local/lib/...`) are fresh.
- Always install project dependencies in `--setup` using Colab's preinstalled `uv`:
  ```bash
  --setup "uv pip install --system -q -r requirements.txt"
  ```
- **Colab + `peft`/`diffusers` gotcha:** Colab images preinstall an older `torchao` (`0.10.0`) that conflicts with newer `peft`. Prefix `--setup` with:
  ```bash
  --setup "uv pip uninstall --system -q torchao || true; uv pip install --system -q diffusers transformers accelerate peft datasets safetensors"
  ```

### Rule 4: Flush Output (`python3 -u`)
Always pass `-u` (or `flush=True`) so `colab-runner status` and `colab-runner logs` display real-time progress instead of buffered lines.

### Rule 5: Exclude Heavy Local Junk (`.colabignore`)
`colab-runner` already excludes `.venv/**`, `venv/**`, `__pycache__/**`, `*.pyc`, `.pytest_cache/**`, `.mypy_cache/**`, `.ruff_cache/**`, `node_modules/**`, `.git/objects/**`, `*.tmp`, and `*.partial`.

If your job writes scratch folders inside `/content/work`, either add a `.colabignore` file at the root of your repo (standard `rclone` exclude syntax, one pattern per line) or pass repeatable `--exclude` flags.

---

## 4. Shipping Code to the VM

Choose one of four modes depending on your workflow:

| Mode | Flags | Best For |
|---|---|---|
| **Git archive (Recommended)** | `--git-repo /path/to/repo --git-ref HEAD` (or a commit SHA / tag / branch) | Clean, reproducible runs. Uses `git archive` → zero untracked/gitignored junk, pins exact commit SHA, uploads **1 `.tar.gz`** in ~1–5 s. *(Omitting `--git-repo` when `--git-ref` is set defaults `--git-repo` to `.`.)* |
| **Local directory tar-pack** | `--local-dir /path/to/dir` | Fast iteration with **uncommitted edits** or non-git folders. Respects `.gitignore` (when inside a git repo) + excludes, packs into **1 `.tar.gz`**. |
| **Resume existing Drive workdir** | `--remote gdrive:colab-work/<existing>` *(omit `--git-repo` & `--local-dir`)* | Continuing a previously stopped/interrupted job without overwriting its saved `code.tar.gz` or checkpoints. |
| **Clone inside `--setup`** | `--setup "[ -d app ] \|\| git clone <url> app; ..."` | Public remote repos not checked out locally. |

> **Why single-archive upload matters:** Google Drive caps individual file creation at ~`6 files/s`. `colab-runner` uploads your repo as **one** `.colab-runner/code.tar.gz`, unpacks it on every fresh VM, records a `(size, mtime_ns)` baseline, and automatically excludes unchanged source files from periodic `rclone sync`. Only new outputs and modified files are synced back to Drive.

---

## 5. Complete CLI Reference

### `colab-runner start`
Provision (or attach to) a Colab VM, upload code, restore workdir from Drive, run `--setup` and `--cmd` inside `tmux`, maintain kernel heartbeats, auto-recover on failure, and auto-stop on completion.

| Flag | Default | Description |
|---|---|---|
| `-s`, `--session` | *(required)* | Unique Colab session name (also names default Drive folder & local state dir) |
| `--cmd` | *(required)* | Shell command executed inside `--workdir` (written verbatim to `.colab-runner/user_cmd.sh`, safe with `$VAR`, quotes, pipes, subshells) |
| `--git-repo` | `""` | Local git repo path to export via `git archive` (mutually exclusive with `--local-dir`) |
| `--git-ref` | `HEAD` *(if `--git-repo` set)* | Commit SHA, branch, or tag to archive (if set without `--git-repo`, uses `.`) |
| `--local-dir` | `""` | Local directory to tar-pack (mutually exclusive with `--git-repo`/`--git-ref`) |
| `--name` | `""` | Optional human label for this job (shown in `status` and job history) |
| `--setup` | `""` | Idempotent shell command run in `--workdir` on fresh/recovered VMs before `--cmd` (auto-skipped on warm VMs when setup command & dependency manifests are unchanged) |
| `--rerun-setup` | `false` | Force re-running `--setup` even when reusing a warm VM with unchanged manifests |
| `--remote` | `gdrive:colab-work/<session>` | Any `rclone` remote path (`gdrive:`, `gcs:`, `r2:`, `b2:`, `s3:`) |
| `--workdir` | `/content/work` | Remote working directory on VM NVMe |
| `--gpu` | `""` *(CPU)* | GPU, `auto` (cost order: `G4,A100:high-mem,H100`), or comma-separated fallback list: `T4`, `L4`, `G4`, `A100`, `H100` (e.g. `G4,A100:high-mem,H100`; append `:high-mem`/`:hm` for per-GPU High-RAM) |
| `--gpu-order` | `explicit` | GPU ordering: `explicit` (keep `--gpu` list order) or `cost` (sort by cost-efficiency: `G4 → A100 → H100 → L4 → T4`; enabled automatically for `--gpu auto`) |
| `--tpu` | `""` | TPU accelerator: `v5e1`, `v6e1` |
| `--high-mem` | `false` | Request High-RAM shape for all candidates (or use per-GPU `A100:high-mem` in `--gpu`) |
| `--min-vram-gb` | `0` | Reject & retry VM if `nvidia-smi` reports `< N` GiB VRAM (e.g. `75` to reject 40 GB A100); repeatedly mismatched fallback GPUs auto-cool down (2→4→8 skipped rounds); when attaching to an existing VM, fails fast without tearing it down unless `--reprovision` is passed |
| `--account` | `""` *(or `$COLAB_RUNNER_ACCOUNT`)* | Pin session to a specific Colab account profile (default: `default` single-account, or all enabled accounts when `--accounts auto` is passed) |
| `--accounts` | `""` *(or `$COLAB_RUNNER_ACCOUNTS`)* | Comma-separated Colab account profiles to consider (e.g. `default,acct2`), or `auto` for all enabled accounts with credentials; skips accounts at GPU quota or below CU budget floor |
| `--min-balance-cu` | `0` | Minimum CU balance floor per account (skip acquiring on accounts with balance `<= floor`; combines with per-account `min_balance_cu` in `accounts.json`) |
| `--reprovision` | `false` | Explicitly allow tearing down and reprovisioning an existing live VM if it fails `--gpu` / `--min-vram-gb` |
| `--acquire-retries` | `20` | Max GPU acquisition retry rounds (`0` = retry indefinitely until `Ctrl-C` / `stop`) |
| `--acquire-interval` | `30` | Base wait seconds between acquisition retries (elapsed-aware: short 10–15 s breather after slow 30 s+ server-paced rounds; backs off up to `120 s` on fast rejections) |
| `--acquire-parallel` | `false` | Race eligible `(account, GPU)` candidates concurrently (staggered 2 s, isolated session names per account), keeping the highest-priority valid VM and immediately releasing extras |
| `--no-account-lock` | `false` | Disable cross-session per-account assign serialization lock (`~/.local/state/colab-runner/_account_locks/<account>.assign.lock`) |
| `--bootstrap-timeout` | `600` | Max overall seconds for detached remote bootstrap/setup before timing out |
| `--bootstrap-stall-timeout` | `5m` | Max time with no bootstrap phase, log, or process-group CPU/IO progress before killing the stalled worker and retrying cleanly on the same VM (min `60s`, or `0` to disable) |
| `--heartbeat-interval` | `300` | Max seconds between Jupyter kernel heartbeats |
| `--sync-interval` | `300` | Seconds between VM-side periodic `rclone sync` runs |
| `--poll-interval` | `30` | Seconds between health probes (effective heartbeat tick is `min(poll, heartbeat)`) |
| `--failure-threshold` | `3` | Consecutive failed probes before checking backend & triggering recovery |
| `--max-restarts` | `10` | Max automatic VM reprovisions/restarts before alerting & failing |
| `--retry-nonzero` | `false` | Also retry if `--cmd` exits with a non-zero exit code (default: stop & alert immediately to avoid burning CUs on code bugs) |
| `--continue-on-error` | `false` | Continue running subsequent queued jobs even if a job exits non-zero (default: fail-stop & pause queue) |
| `--idle-timeout` | `0` *(or `$COLAB_IDLE_TIMEOUT`)* | Keep VM warm with active heartbeats after job exits (zero or non-zero) until TTL (e.g. `20m`, `30m`, `1h`), then auto-stop to `0.00/hr`. Values `> 60m` require `--allow-long-idle`. |
| `--allow-long-idle` | `false` | Confirm allowing `--idle-timeout > 60m` |
| `--pre-acquire-after` | `0` *(disabled)* | Start non-disruptive background standby VM acquisition once primary `vm_acquired_at` age reaches this duration (e.g. `22h`, `23h`). Disabled by default (`0`); no hardcoded VM lifetime. |
| `--pre-acquire-cutover` | `immediate` | Cutover policy once standby is pre-bootstrapped: `immediate` (graceful `SIGTERM` + final Drive sync + stop old primary + delta restore & resume on standby to end double-CU overlap immediately) or `on-job-end` (keep standby warm with dual heartbeats until current job exits or primary disconnects). |
| `--rotate-grace` | `60s` | Graceful `SIGTERM` checkpoint wait on the old primary VM before `SIGKILL` during proactive cutover (e.g. `60s`, `2m`). |
| `--replace` | `false` | If a job is already running on this session, gracefully stop & replace it on the same VM |
| `--attach-if-running` | `false` | If no local watchdog is running but remote `tmux job` is alive, attach seamlessly without interrupting it |
| `--enqueue` | `false` | If a job is already running on this session, append this job to the sequential queue |
| `--keep` | `false` | Legacy: leave VM running after `--cmd` finishes without watchdog heartbeats (prefer `--idle-timeout`) |
| `--no-drive-sync` | `false` | Disable `rclone` Drive sync (ephemeral testing only) |
| `-d`, `--detach` | `false` | Run watchdog detached in background (logs to `~/.local/state/colab-runner/<session>/watchdog.log`; scrubs agent-harness env vars) |
| `--launchd`, `--supervised` | `false` | macOS: register session with the single persistent `launchd` supervisor daemon (`io.github.milesuai.colab-runner.supervisor`, installed once -> zero repeated "Background Items Added" notifications) using lossless `0600` JSON unit files (preserves multi-line `--cmd`), auto-reattaching on crash/offline wake and ending supervision cleanly on completion, failed job, or `--max-restarts` (or set `COLAB_RUNNER_LAUNCHD=1` to auto-upgrade `-d`) |
| `--no-prevent-sleep` | `false` | Disable macOS `caffeinate -i` sleep prevention |
| `--exclude` | *(repeatable)* | Extra `rclone` exclude patterns (appended to defaults) |
| `--ssh-key` | `~/.ssh/colab_ed25519` | Dedicated SSH key path for `colab-runner ssh` |
| `--rclone-config` | `~/.config/rclone/rclone.conf` | Path to local `rclone.conf` |
| `--no-macos-notify` | `false` | Disable macOS Notification Center alerts |
| `--slack-webhook` | `$COLAB_SLACK_WEBHOOK_URL` | Slack Incoming Webhook URL |
| `--webhook` | `$COLAB_WEBHOOK_URL` | Discord / ntfy.sh / Slack / generic JSON webhook URL |

### `colab-runner attach -s <session> [--detach | --launchd] [--idle-timeout ...] [flags]`
Attaches a fresh watchdog to an already-running Colab VM (e.g., after upgrading `colab-runner`, restarting a detached watchdog, or rebooting your Mac) **without** seeding code, calling `colab new`, or interrupting an active remote `tmux job`:
- Inherits saved `config.json`, `job_seq`, `current_job`, `job_history`, and `queue.json` automatically.
- **Orphaned race-VM adoption:** Scans all enabled accounts for `<session>` or parallel-race variants (`<session>-a100`, `<session>-g4`, `<session>-h100`, etc.) and adopts them automatically (`start`, `attach`, and `stop` all support this), persisting the discovered `account` and `colab_session`.
- If `tmux job` is running, resumes heartbeat supervision immediately; if the job already exited while detached, processes `status.json` and advances `queue.json` right away; if the VM is idle, resumes warm-idle heartbeats (or launches the next queued job).
- **Local network outage resilience & early preemption capacity backoff:** While your Mac is offline (local DNS/network errors or unreachable Colab API), the watchdog pauses in `status=network_offline` (preserving `vm_state` and leaving the remote VM intact) instead of counting offline probes toward VM death or triggering reprovision; supervised sessions waking up offline exit with retryable `EX_TEMPFAIL` (`75`) and keep retrying until Wi-Fi connects. If Colab reclaims a newly assigned VM before job start (during bootstrap) or within `<5m`, `colab-runner` records a cross-session per-account capacity streak (`_account_locks/<account>.preempt.json`), backs off `2m → 4m → 6m`, and switches that account to rotating single-racer mode for `20m` (automatically cleared once a VM runs healthy `>=5m`).

### `colab-runner supervise -s <session> [--unload] [--uninstall-daemon] [--idle-timeout ...] [--account ...]`
*(macOS)* Registers or promotes a session into the **single persistent** `launchd` supervisor daemon (`~/Library/LaunchAgents/io.github.milesuai.colab-runner.supervisor.plist`, installed once so macOS never spams "Background Items Added" notifications) without touching the remote Colab VM or `tmux job`:
- Stores full lossless session args (including multi-line `--cmd` and `--setup`) in `0600` JSON unit files under `~/.local/state/colab-runner/_supervisor/units/`, verifies liveness via kernel `flock` (immune to PID reuse after reboot), and auto-reattaches within 15 s after `SIGKILL`/crash (with a 5-crash/10m circuit breaker).
- Cleanly ends supervision on any intentional terminal exit (`rc=0`, failed job, `FATAL: max restarts exceeded`, flag errors, or `colab-runner stop -s <session>`), while preserving the unit and retrying on temporary offline/lock errors (`exit 75`).
- Pass `--unload` to stop supervising a single session (leaving live VM intact), or `--uninstall-daemon` to remove the persistent `launchd` supervisor plist itself.

### `colab-runner replace -s <session> --cmd <cmd> [flags]`
Hot-swap the running job on an already-acquired VM without releasing the GPU or losing `/tmp` caches:
1. Pre-validates optional `--gpu` / `--min-vram-gb` against the live VM (fails fast without touching the running job if VRAM is insufficient).
2. Persists `pending_transition` state **before** sending `SIGTERM`, and runs the remote stop + optional Drive sync inside a **non-blocking detached worker** outside the Jupyter kernel (polling with short heartbeats so multi-GB `rclone` uploads never stall the kernel or trigger false crash alerts).
3. Supports fast hot-swaps via `--no-sync` (alias `--skip-final-sync`, preserving local `/content/work` without waiting on Drive) and `--force` (alias `--kill-now`, immediately `SIGKILL`ing the old process group without waiting for graceful checkpoint save). Passing a new `replace --no-sync --force` while a slow sync is in flight supersedes and aborts the slow sync immediately.
4. Streams live watchdog transition progress (`stopping_job` → `syncing` with `rclone` stats → `launching`) up to `--timeout` (default `15m`, `0` = wait indefinitely; `Ctrl-C` detaches locally while the watchdog completes the swap).
5. Uploads & unpacks optional fresh code (`--local-dir` or `--git-repo`/`--git-ref`), applies per-job `--exclude` patterns to both archive packing and remote `rclone sync` (e.g. `--exclude '**/optimizer.pt'`), supports per-job `--no-drive-sync` for scratch runs, skips unchanged `--setup` on the warm VM (unless `--rerun-setup` or dependency manifests changed), and launches with a fresh per-job log (`logs/job-002.log`).
6. Optional flags: `--name`, `--setup`, `--no-setup`, `--rerun-setup`, `--idle-timeout`, `--allow-long-idle`, `--clear-queue`, `--no-sync` / `--skip-final-sync`, `--force` / `--kill-now`, `--grace-timeout` (default `60s`), `--timeout` (default `15m`), `--exclude` (repeatable), `--no-drive-sync`.

### `colab-runner cancel -s <session> [--idle-timeout 15m] [--next] [--clear-queue] [--no-sync] [--force] [--grace-timeout 60s] [--timeout 15m]`
*(Alias: `stop-job`)* Non-blockingly stops **only** the active remote `tmux job` (`SIGTERM` or immediate `--force` / `--kill-now`, plus optional locked Drive sync unless `--no-sync` / `--skip-final-sync`) while keeping the VM, `/tmp` caches, and watchdog heartbeats alive in `idle` state (defaults to `15m` hold if session `idle_timeout` was `0`, pauses pending queued jobs unless `--next` is passed).

### `colab-runner queue <add|ls|rm|clear|resume> -s <session>`
Run multi-stage pipelines sequentially on the exact same acquired GPU VM:
- `queue add -s <session> --cmd <cmd> [--name ...] [--local-dir ... | --git-repo ... --git-ref ...] [--setup ...] [--rerun-setup] [--exclude ...] [--no-drive-sync] [--continue-on-error] [--idle-timeout ...] [--resume]` — freezes any code snapshot immediately and appends to `queue.json` (starts right away if VM is `idle`). Per-job `--exclude` and `--no-drive-sync` apply only to that job and revert cleanly to the session baseline for subsequent jobs.
- `queue ls -s <session>` — shows active job, pause status, and pending queue.
- `queue rm -s <session> <job-id>` — removes one pending job and its staged snapshot.
- `queue clear -s <session>` — removes all pending jobs.
- `queue resume -s <session>` — unpauses a fail-stopped queue and immediately launches the next job if idle.
- **Fail-stop safety:** If a job exits non-zero, the queue pauses automatically (unless `--continue-on-error`) and holds the VM warm for the full configured `--idle-timeout` so you can inspect or hot-replace on the same GPU (or stops immediately if `--idle-timeout 0`).

### `colab-runner hold -s <session> [--idle-timeout <dur> | --release] [--pre-acquire-after <dur>] [--pre-acquire-cutover immediate|on-job-end] [--rotate-grace <dur>]`
Live-update warm-idle hold and/or proactive VM pre-acquisition settings on a running session without interrupting training:
- `colab-runner hold -s exp --idle-timeout 30m` — set or extend warm-idle hold (`--release` sets `0` and stops immediately if idle).
- `colab-runner hold -s exp --pre-acquire-after 22h --pre-acquire-cutover immediate --rotate-grace 90s` — enable or tune proactive standby VM rotation live (`--pre-acquire-after 0` disables rotation and immediately stops any active standby VM).

### `colab-runner status -s <session> [--cached]`
Shows local watchdog PID, `vm_state` (`running` / `idle` / `replacing` / `cancelling` / `rotating` / `stopping` / `stopped`), `VM Age` (`vm_acquired_at` + completed rotations), proactive `Pre-Acquire` config & countdown, `Standby VM` status (state, GPU/VRAM, age, heartbeat, double-CU overlap notice), active transition progress, GPU/VRAM, remote `/content` NVMe disk usage/free space (with low-disk warnings), live CU burn rate, current/last job, idle TTL countdown, pending queue count/pause state, heartbeat/last sync, Colab backend assignment, remote `tmux` health, and the last 10 lines of the active per-job log. Coordinates locally via per-session `exec.lock` and falls back to the watchdog's cached probe snapshot if the kernel is busy (or pass `--cached` / `--local` for instant offline output).

### `colab-runner logs -s <session> [-n 50] [-f] [--cached] [--job <id|file>] [--list-jobs] [--watchdog] [--last-error]`
- Default: fetches the active per-job log (`.colab-runner/current.log`, falling back to legacy `.colab-runner/job.log`) with per-session `exec.lock` coordination, transient websocket retry, and automatic fallback to the watchdog's cached log tail if the kernel is busy. Pass `-f` to poll every 5 s (resilient to transient blips).
- `--cached`: reads the watchdog's latest cached remote log tail locally with zero kernel contention.
- `--job <id|file>`: reads a specific historical per-job log (e.g. `--job 001` or `--job job-001.log`).
- `--list-jobs`: lists local job history and remote `.colab-runner/logs/*.log` files.
- `--watchdog`: reads or tails (`-f`) the local watchdog log at `~/.local/state/colab-runner/<session>/watchdog.log`.
- `--last-error` (alias `--error`): prints the full untruncated stdout/stderr of the most recent failed `colab`/`rclone` command from `~/.local/state/colab-runner/<session>/last_error.log`.

### `colab-runner ssh -s <session> [--attach] [--ssh-key PATH]`
Opens an interactive SSH session into the VM using `~/.ssh/colab_ed25519` (auto-generated if missing).
- Pass `--attach` to jump straight into `tmux attach -t job` (detach safely with `Ctrl-B` then `D`).
- **Note:** Colab allows only **1** concurrent `colab ssh` connection per VM (`HTTP 429` if a second SSH opens). Because `colab-runner` uses `colab exec` for all watchdog operations, your interactive SSH slot stays free.

### `colab-runner sync -s <session> [--timeout 30m]`
Triggers an immediate non-blocking `flock`-locked `rclone sync` from `/content/work` to Google Drive via a detached remote worker (streaming transfer progress without blocking the Jupyter kernel).

### `colab-runner ls -s <session> [--path SUBPATH] [--remote REMOTE]`
Lists files saved on Google Drive (works while running **and** after the VM stops).

### `colab-runner pull -s <session> [DEST_DIR] [--path SUBPATH] [--include-meta] [--remote REMOTE]`
Downloads outputs from Google Drive back to your Mac using multi-stream `rclone copy` (defaults to `./<session>-out`, excludes `.colab-runner/` metadata unless `--include-meta` is passed). Works anytime, even after the VM has stopped.

### `colab-runner stop -s <session> [--no-sync] [--force] [--grace-timeout 60s] [--timeout 30m]`
Safely closes a job early before completion:
1. Stops the local detached watchdog (`SIGTERM`).
2. Stops the remote `tmux` `job` via a detached worker (`SIGTERM` + `--grace-timeout` wait for checkpoint save, or immediate `SIGKILL` with `--force` / `--kill-now`).
3. Runs a final `flock`-locked `rclone sync` to Google Drive without blocking the Jupyter kernel (unless `--no-sync` / `--skip-final-sync`).
4. Calls `colab stop -s <session>`, prints `colab usage` (`Usage rate: 0.00/hr`, `Active assignments: 0`), and sends a **Stopped Manually** notification.

### `colab-runner account <login|add|ls|set|rm>`
Manage multiple Google Colab account profiles (`~/.config/colab-runner/accounts.json`, override root with `COLAB_RUNNER_CONFIG_DIR`):
- The built-in `default` account uses your existing `colab` OS-keyring OAuth login and `~/.config/colab-cli/sessions.json` (100% backward compatible with all existing single-account sessions).
- `account login <name> [--min-balance-cu N] [--cap G4=2] [--priority N] [--remote-prefix gdrive2:colab-work] [--rclone-config PATH]` — runs Google OAuth2 sign-in interactively using `colab`'s own Python environment (no `gcloud` required), saves mode-`0600` credentials under `~/.config/colab-runner/accounts/<name>/credentials.json` + isolated `sessions.json`, and authenticates via official `colab --auth adc --config <sessions.json>`. Tokens are never placed in job commands or logs.
- `account add <name> [--credentials-file PATH] [--min-balance-cu N] [--cap G4=2] [--remote-prefix ...]` — registers or imports an existing ADC `authorized_user` credentials file.
- `account ls` — lists all configured accounts, credential status, Drive overrides, budget floors, and effective GPU caps (`default`, `learned`, `override`).
- `account set <name> [--min-balance-cu N] [--cap GPU=N] [--clear-learned-caps] [--priority N] [--remote-prefix ...] [--rclone-config ...] [--enable|--disable]` — updates per-account caps, budget floors, priority, or Drive remote overrides (`--cap G4=0` disables the default cap).
- `account rm <name>` — removes a non-default profile from `accounts.json` (leaves credential files on disk for safety).

### `colab-runner limits [--account NAME | --accounts auto|a,b] [--min-balance-cu N] [--json]`
*(Alias: `quotas`)* Inspects every selected account concurrently via `colab sessions` (`/tun/m/assignments`) and `colab usage` (`/tun/m/ccu-info`), displaying:
- CU balance, budget floor & headroom, live hourly burn rate, and active assignments grouped by GPU type.
- Per-GPU concurrent usage vs known/learned/default caps (`G4=2`, `H100=1` by default; HTTP `412` quota refusals learn temporary caps with a 2 h TTL so transient capacity crunches self-heal automatically, while explicit `--cap` overrides never expire).
- Which GPUs are immediately acquirable on each account, plus a combined fleet summary and cost-preferred next `(account, GPU)` recommendation.

### `colab-runner notify-test [-s label]`
Sends a test alert to macOS Notification Center, Slack (`$COLAB_SLACK_WEBHOOK_URL`), and/or generic webhook (`$COLAB_WEBHOOK_URL`).

---

## 6. GPU Strategy & Cost Control

| Accelerator | Approx. Burn Rate | VRAM | Default Cap/Acct | Practical Notes |
|---|---|---|---|---|
| `CPU` (omit `--gpu`) | `~0.08 CCU/hr` | — | — | Not free (`0.08/hr`); still auto-stopped cleanly |
| `T4` | `~1.3 CCU/hr` | 15 GiB | — | Best value for small 12–24h runs; no hard 3-session total cap |
| `L4` | `~2.7 CCU/hr` | 24 GiB | — | Fast Ada GPU, FP8-capable, high availability — great fallback (`--gpu T4,L4`) |
| `G4` (RTX PRO 6000) | `~12.35 CCU/hr` | 96 GiB | `2` | Best work per CU for large models (FP8/FP4, 96 GiB); #1 in `--gpu auto` / `--gpu-order cost` |
| `A100` | `~13.1 CCU/hr` *(80 GB high-mem)* | 40 or 80 GiB | *(learned on 412)* | Pass `A100:high-mem --min-vram-gb 75` to guarantee 80 GB; #2 in cost order |
| `H100` | `~29.4 CCU/hr` | 80 GiB | `1` | Highest burn rate; #3 in cost order; pair with `--acquire-retries 0` |

**Tips:**
- Use comma-separated fallbacks when flexible: `--gpu A100,L4` or `--gpu T4,L4`.
- For unattended overnight queuing when pools are busy, set `--acquire-retries 0 --acquire-interval 30` (backs off gently to 120 s so Colab won't rate-limit you).
- Avoid `--high-mem` unless you actually exceed standard host RAM—it narrows the available host pool.
- Always check `colab usage` if you ever kill a foreground `colab-runner` with `Ctrl-C` (local `Ctrl-C` intentionally leaves the remote VM intact; run `colab-runner stop -s <name>` to terminate and stop billing).

---

## 7. Storage & Throughput Characteristics

Empirically measured on Colab VMs with a personal GCP OAuth `client_id` (`rclone v1.76.0`, incompressible AES-256-CTR data):
- **Large shard upload:** `~98 MiB/s` sustained (~`350 GiB/hr`).
- **Fresh-VM restore:** `~124 MiB/s` sustained (peak `198 MiB/s`; ~`13.5 min` per `100 GiB`).
- **No-op periodic sync (`--fast-list`):** `< 1 s`.
- **Small files:** ~`6 files/s` individually vs ~`19×` faster when packed as a `.tar` (avoid writing tens of thousands of tiny loose files inside `/content/work`; bundle them into `.tar`/Parquet/SQLite/JSONL).
- **Google Drive hard cap:** **750 GB / rolling 24h** of *new uploads* per account (downloads are ~10–13 TB/day).
  - If a project writes **>750 GB/day**, configure a GCS (`gcs:`), Cloudflare R2 (`r2:`), or Backblaze B2 (`b2:`) remote in `rclone` and pass `--remote gcs:my-bucket/myjob`. Everything else in `colab-runner` works identically.

---

## 8. Common Copy-Paste Recipes

### A. Quick Foreground Dev Run (Fast Feedback)
```bash
colab-runner start -s dev-test --gpu T4,L4 \
  --local-dir . \
  --setup "uv pip install --system -q -r requirements.txt" \
  --cmd "python3 -u train.py --epochs 3"
```

### B. Overnight 12–24h Unattended Production Run
```bash
colab-runner start -s exp-01 \
  --gpu A100,L4 \
  --min-vram-gb 20 \
  --acquire-retries 0 \
  --acquire-interval 30 \
  --max-restarts 25 \
  --heartbeat-interval 300 \
  --sync-interval 600 \
  --poll-interval 45 \
  --failure-threshold 3 \
  --git-repo . --git-ref HEAD \
  --setup "uv pip install --system -q -r requirements.txt" \
  --cmd "python3 -u train.py" \
  --detach
```

### C. Resuming a Previously Stopped Run Later
Omit `--git-repo` / `--local-dir` and point to the same `-s` (or `--remote`) so existing checkpoints & `code.tar.gz` on Drive are restored untouched:
```bash
colab-runner start -s exp-01 --gpu T4,L4 --detach \
  --setup "uv pip install --system -q -r requirements.txt" \
  --cmd "python3 -u train.py"
```

### D. Retrieving Results & Cleaning Up
```bash
colab-runner ls -s exp-01
colab-runner pull -s exp-01 ./results
# Optional: pull only one subfolder or checkpoint
colab-runner pull -s exp-01 ./best-ckpt --path checkpoints/best.pt
# When finished with Drive storage:
rclone purge gdrive:colab-work/exp-01
```

### E. Drop-In Snippet for Other Projects' `Makefile` or `AGENTS.md` / `CLAUDE.md`
You can paste this block into any other repo's `AGENTS.md` / `CLAUDE.md` so coding agents use `colab-runner` properly:

```markdown
## Running GPU Jobs on Google Colab
Use the globally installed `colab-runner` CLI (`~/.local/bin/colab-runner`) instead of raw `colab` commands:
- Always ship clean tracked code with `--git-repo . --git-ref HEAD` (or `--local-dir .` for uncommitted tests).
- Put checkpoints & outputs under relative paths (`./checkpoints`, `./outputs`) and large public caches in `/tmp` (`HF_HOME=/tmp/hf_cache`).
- Make training/batch scripts resumable (atomic `.tmp` + `os.replace`, auto-load `checkpoints/latest.pt` on startup) and pass `python3 -u`.
- Use `--gpu T4,L4` (or `--gpu A100 --min-vram-gb 70` for 80 GB A100), `--acquire-retries 0`, `--detach`, and `--setup "uv pip install --system -q ..."`.
- Monitor with `colab-runner status -s <name>` / `colab-runner logs -s <name>`, retrieve results with `colab-runner pull -s <name> ./out`, and stop early with `colab-runner stop -s <name>`.
```

---

## 9. State Files & Troubleshooting

### Local State (`~/.local/state/colab-runner/<session>/`)
- `config.json` — full resolved `RunConfig` (including pinned `git_commit`, `remote`, `run_id`)
- `state.json` — current status (`starting`, `running`, `recovering`, `completed`, `failed`, `stopped`, `detached`, `cancelled`), restart count, last heartbeat, last sync, last exit code
- `watchdog.pid` — PID of active local watchdog
- `watchdog.log` — full timestamped local watchdog timeline
- `last_error.log` — full untruncated stdout/stderr dump of the latest failed `colab`/`rclone` command (inspect via `colab-runner logs -s <session> --last-error`)
- `code.tar.gz` — cached copy of the last exported code archive

### Remote State (`/content/work/.colab-runner/` & `/tmp/`)
- `/content/work/.colab-runner/restored.ok` — safety sentinel (prevents an empty VM from wiping Drive)
- `/content/work/.colab-runner/job.log` — combined stdout+stderr of your command
- `/content/work/.colab-runner/status.json` — atomic `{run_id, exit_code, finished_at}`
- `/content/work/.colab-runner/last_sync.txt` — UTC timestamp of last successful Drive sync
- `/tmp/colab-runner-sync.log` — `rclone sync` log (stored in `/tmp` so sync never races on its own log)

### Troubleshooting

| Symptom | Cause & Fix |
|---|---|
| `rclone` returns `invalid_grant` / `token expired` after 7 days | Your GCP OAuth app is still in *Testing* mode. Switch it to **In production** in Google Cloud Console → Google Auth Platform → Audience, then run `rclone config reconnect gdrive:`. |
| `rclone` slow (`<1 MiB/s`) or `403 Quota exceeded (project_number:202264815644)` | Using `rclone`'s retiring shared `client_id`. Configure your own free personal GCP Desktop `client_id` via `rclone config update gdrive client_id ... client_secret ...`. |
| `HTTP 429: Already-active SSH session` | Another `colab ssh` terminal is open to that VM. Close the other SSH session and retry (watchdog probes use `colab exec` and never cause this). |
| `ImportError: Found an incompatible version of torchao` | Colab's preinstalled `torchao==0.10.0` clashes with latest `peft`. Add `uv pip uninstall --system -q torchao \|\| true` to `--setup`. |
| `colab-runner start` stuck on `acquiring VM` | Colab's requested GPU pool is temporarily out of capacity. Pass a fallback list (`--gpu A100,L4,T4`), drop `--high-mem`, or let `--acquire-retries 0` wait for off-peak capacity. |
| Want to verify zero active billing | Run `colab usage` and confirm `Usage rate: 0.00/hr` and `Active assignments: 0`. |
