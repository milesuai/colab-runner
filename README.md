# colab-runner

A standalone Go CLI supervisor for [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) built for long-running (12–24h+) general workloads on Google Colab.

- **Docs Site (Humans & AI Agents):** https://milesuai.github.io/colab-runner/
- **For AI Agents:** [`llms.txt`](https://milesuai.github.io/colab-runner/llms.txt) · [`llms-full.txt`](https://milesuai.github.io/colab-runner/llms-full.txt) · [`SKILL.md`](https://milesuai.github.io/colab-runner/SKILL.md)
- **Full Operator Manual:** [MANUAL.md](./MANUAL.md)
- **Prebuilt Binaries:** [GitHub Releases](https://github.com/milesuai/colab-runner/releases)

## Features

- **Kernel Heartbeat Keep-Alive (`colab exec`):** Sends lightweight Jupyter kernel probes on a schedule so Colab keeps the VM alive even while your job runs inside `tmux` — and never holds a blocking `colab ssh` connection open (avoiding Colab's 1-SSH-session `HTTP 429` limit).
- **Fast Single-Archive Code Upload (`--git-repo`/`--git-ref` or `--local-dir`):**
  - `--git-repo <path> --git-ref <HEAD|commit|tag>`: exports clean tracked files via `git archive` (zero `.gitignore` or untracked junk, pinned to exact commit SHA) into **1 `.tar.gz`**.
  - `--local-dir <path>`: packs local files (respecting `.gitignore` + excludes, including uncommitted edits) into **1 `.tar.gz`**.
  - Uploads in ~1–2s regardless of file count, unpacks into `/content/work` on every fresh/recovered VM, and automatically skips unchanged archived source files during periodic Drive syncs so only outputs & modified files consume Drive QPS.
- **Unattended Whole-Workdir Save/Restore (`rclone`):** Restores `<remote>` (default `gdrive:colab-work/<session>`, or `gcs:`, `r2:`, `b2:`) into `/content/work` on every boot, runs a locked (`flock`) periodic background sync loop, traps `SIGTERM` for emergency syncs, and guards against empty-VM overwrites via `.colab-runner/restored.ok`.
- **Warm Server Reuse, Mid-Flight Replace & Job Queue (`--idle-timeout`, `replace`, `cancel`, `queue`, `hold`):** Keep hard-to-acquire GPUs (`G4`, `H100`, `A100`) warm between jobs with active kernel heartbeats and a bounded safety idle TTL (`--idle-timeout 30m`, default `0` = immediate auto-stop; guardrail >60m requires `--allow-long-idle`). Hot-swap a running job mid-flight (`replace`), stop only the job while holding the VM (`cancel`), or chain sequential jobs (`queue add/ls/rm/clear/resume`) on the exact same VM — preserving `/tmp/hf_cache`, skipping unchanged `--setup`, preventing Drive restore from overwriting fresh code, and separating per-job logs (`logs/job-001.log`, `job-002.log`).
- **Proactive Standby Pre-Acquisition & Zero-Gap VM Rotation (`--pre-acquire-after`, `--pre-acquire-cutover`, `--rotate-grace`):** Disabled by default (`0`, zero hardcoded VM lifetime assumptions). When enabled (e.g. `--pre-acquire-after 22h` at `start`, `replace`, `attach`, or live via `hold`), persists exact `vm_acquired_at` across watchdog restarts/`replace`, acquires a GPU-verified standby VM in the background without disturbing the live primary (respecting `--accounts`, caps, and `HTTP 412`), pre-bootstraps Drive files and `--setup` on the standby without starting tmux `job`/`sync`, maintains dual heartbeats, and executes clean cutover (`immediate` default: graceful `SIGTERM` checkpointing + final Drive sync + `colab stop` on old primary + fast delta pull & resume on standby; or `on-job-end`). `colab-runner stop` and idle expiry always tear down both primary and standby VMs.
- **Multi-Account & Quota-Aware Acquisition (`account`, `limits`, `--accounts auto`, `--gpu auto`, `--min-balance-cu`):** Configure multiple Google Colab accounts (`colab-runner account login acct2`) with isolated `0600` OAuth credentials (`--auth adc`) and optional per-account Drive remotes. `colab-runner limits` shows per-account CU balance, burn rate, active assignments by GPU type, known/learned caps (defaults `G4=2`, `H100=1`; learned HTTP `412` caps expire automatically after 2h), and acquirable GPUs. Acquisition serializes concurrent `POST /tun/m/assign` calls per account across local sessions (preventing colliding 412s), races `(account, GPU)` pairs across accounts, detects early VM preemption (`<5m`), adopts orphaned `<session>-<gpu>` VMs across accounts, prefers cost-efficient GPUs (`G4 → A100 → H100`), and remembers each session's account for `status`, `attach`, `queue`, `logs`, `ssh`, `sync`, `pull`, and `stop`.
- **macOS `launchd` Supervision (`--launchd` / `supervise`):** Pass `--launchd` (alias `--supervised`, or export `COLAB_RUNNER_LAUNCHD=1`) to `start`/`attach`, or promote any existing session with `colab-runner supervise -s <session>`. Runs ONE persistent `launchd` supervisor daemon (`io.github.milesuai.colab-runner.supervisor`, installed once so macOS never spams "Background Items Added" notifications) backed by lossless `0600` per-session JSON unit files (preserving arbitrary multi-line `--cmd` scripts), automatically re-attaching after `SIGKILL`/crash or offline wake while cleanly ending supervision on completion, non-zero job exit, `--max-restarts`, or `stop`.
- **GPU Acquisition Retry & Fallback Loop:** Supports comma-separated GPU fallback lists (e.g. `--gpu G4,A100:high-mem,H100` or `--gpu auto`), parallel racing (`--acquire-parallel`), VRAM verification (`--min-vram-gb`), adaptive mismatch cooldown, and automatic backoff retries (`--acquire-retries`, `--acquire-interval`, `0` = retry indefinitely) when Colab GPUs are temporarily out of capacity, sending a single throttled alert while waiting.
- **Non-Blocking Detached Bootstrap & Stall Recovery (`--bootstrap-stall-timeout`):** Runs `rclone` install (`curl --connect-timeout 20 --max-time 120 --retry 3`), Drive restore (`--timeout 2m --stats 10s`), code unpack, `--setup`, and `tmux` launch inside a detached VM worker polled every 10s via short non-blocking RPCs — keeping Colab's single Jupyter kernel free for heartbeats, `status`, and `logs`, recovering fast from upstream `colab exec` prelude hangs (with automatic `colab restart-kernel` on wedged kernels), detecting stalled bootstrap steps (tracking phase, log growth, and `/proc` CPU/IO activity while ignoring hung `0 B/s` rclone ticks) to kill & retry on the same VM, and verifying `/tmp/colab_runner_setup.sha256` and `.colab-runner/restored.ok` on warm VM adoption.
- **Exception Handling & Auto-Resume Watchdog:** Tolerates transient network blips (cross-checking Colab's backend session list), then automatically reprovisions a fresh VM, restores code + workdir outputs, re-runs optional `--setup`, and resumes your command.
- **Easy Output Retrieval (`pull` / `ls`):** Download results from Drive to your Mac anytime (even after the VM stops) via `colab-runner pull` and inspect remote outputs via `colab-runner ls`.
- **Safe Manual & Automatic Shutdown:** `colab-runner stop -s <name>` stops the local watchdog, gracefully stops the remote job, flushes a final locked Drive sync, terminates the VM, and prints `colab usage` (`0.00/hr`).
- **Notifications:** macOS Notification Center + Slack (`COLAB_SLACK_WEBHOOK_URL`) + Discord / ntfy.sh / generic JSON webhooks (`COLAB_WEBHOOK_URL`).
- **macOS Overnight Sleep Prevention:** Automatically runs `caffeinate -i -w <pid>` on macOS (disable with `--no-prevent-sleep`) so idle sleep won't pause heartbeats during 12–24h runs while still allowing your display to sleep.
- **Dedicated SSH Key Isolation:** `colab-runner ssh` uses `~/.ssh/colab_ed25519` exclusively and never touches your other SSH keys.

## Install & Download

```bash
# 1. Prebuilt binary installer (macOS & Linux, verifies SHA-256)
curl -fsSL https://milesuai.github.io/colab-runner/install.sh | sh

# 2. Or install directly with Go (1.24+)
go install github.com/milesuai/colab-runner/cmd/colab-runner@latest

# 3. Or build from source into ~/.local/bin/colab-runner
make install
colab-runner version
```

Prebuilt archives for `darwin/arm64`, `darwin/amd64`, `linux/amd64`, `linux/arm64`, `windows/amd64`, and `checksums.txt` are published automatically on [GitHub Releases](https://github.com/milesuai/colab-runner/releases).

## Cutting a New Release

Push a SemVer tag (or trigger **Actions → Release → Run workflow** in GitHub):

```bash
git tag v0.1.0
git push origin v0.1.0
```

## Quick Start

```bash
# 1a. Export a git repo at HEAD (or any commit/tag) and run on Colab GPU
colab-runner start -s myjob --gpu A100 --detach \
  --git-repo ~/projects/my-repo --git-ref HEAD \
  --setup "uv pip install -r requirements.txt" \
  --cmd "python -u train.py"

# 1b. Or tar-pack a local directory (includes uncommitted edits, respects .gitignore)
colab-runner start -s myjob --gpu L4 --detach \
  --local-dir ~/projects/my-repo \
  --cmd "python -u run.py"

# 2. Check status, stream logs, or attach to remote tmux
colab-runner status -s myjob
colab-runner logs -s myjob -f
colab-runner ssh -s myjob --attach

# 3. Reuse a scarce GPU (G4/H100/A100) without releasing it between jobs
colab-runner start -s myjob --gpu G4 --min-vram-gb 70 --idle-timeout 30m --detach \
  --local-dir . --setup "uv pip install --system -q -r requirements.txt" \
  --cmd "python -u stage1.py"
colab-runner queue add -s myjob --local-dir . --cmd "python -u stage2.py"   # run next on same VM
colab-runner replace -s myjob --local-dir . --cmd "python -u stage1_v2.py"  # hot-swap mid-flight
colab-runner cancel -s myjob                                                # stop job only, hold VM warm
colab-runner hold -s myjob --idle-timeout 45m                               # extend hold (or --release)
colab-runner hold -s myjob --pre-acquire-after 22h                          # enable proactive standby rotation live (0 = disable)

# 4. Close early anytime (full teardown: stops job, clears queue, syncs Drive, stops VM, confirms 0.00/hr)
colab-runner stop -s myjob

# 5. List & pull outputs from Drive back to your Mac (works after VM is stopped!)
colab-runner ls -s myjob
colab-runner pull -s myjob ./outputs
colab-runner pull -s myjob ./outputs --path checkpoints/best.pt

# 6. Multi-account fleet & quota-aware acquisition (double concurrent GPU caps!)
colab-runner account login acct2                    # interactive OAuth2 login (no gcloud needed)
colab-runner account set acct2 --min-balance-cu 100 # protect CU floor (optional --remote-prefix gdrive2:colab-work)
colab-runner limits                                 # per-account CU balance, burn rate, active VMs & caps
colab-runner start -s myjob --gpu auto --min-vram-gb 75 --accounts auto --acquire-parallel --acquire-retries 0 --detach \
  --local-dir . --cmd "python -u train.py"
```

## Notifications

- **macOS Desktop:** Enabled by default (disable with `--no-macos-notify`).
- **Slack:** Export `COLAB_SLACK_WEBHOOK_URL="https://hooks.slack.com/services/..."` (or pass `--slack-webhook`).
- **Discord / ntfy / Generic HTTP:** Export `COLAB_WEBHOOK_URL=...` (or pass `--webhook`).
- **Verify anytime:** `colab-runner notify-test`
