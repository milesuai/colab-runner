---
name: colab-runner
description: Run long-running (12-24h+) unattended GPU/TPU workloads on Google Colab using the colab-runner CLI with kernel heartbeats, automatic rclone Drive/object-store workdir sync, GPU fallback retries, auto-resume on disconnects, and guaranteed auto-stop billing protection. Use whenever a task requires offloading training, evaluation, batch inference, or image generation to Google Colab.
---

# `colab-runner` Agent Skill

Use `colab-runner` instead of raw `colab` CLI commands for all non-trivial or long-running Google Colab workloads.

## 1. Check Installation & Prerequisites

```bash
command -v colab-runner || curl -fsSL https://milesuai.github.io/colab-runner/install.sh | sh
colab-runner version
colab usage
```

Prerequisites on the host machine:
- `colab` (`google-colab-cli`) authenticated (`colab usage` succeeds).
- `rclone` configured at `~/.config/rclone/rclone.conf` with a remote (default `gdrive:`, or `gcs:` / `r2:` / `b2:` for >750 GB/24h writes).
- Optional notifications: `COLAB_SLACK_WEBHOOK_URL` or `COLAB_WEBHOOK_URL` in environment.

## 2. Mandatory Conventions for Project Scripts

Before launching a job on Colab, ensure the target project script follows these 5 rules:

1. **Durable vs. Ephemeral Paths**
   - `colab-runner` runs `--setup` and `--cmd` with `cwd=/content/work`.
   - Write checkpoints, logs, metrics, and final outputs to **relative paths** inside `/content/work` (e.g. `./checkpoints`, `./outputs`).
   - Put public model caches and re-downloadable datasets in **`/tmp`** (`HF_HOME=/tmp/hf_cache`, `/tmp/data`) so they never consume Drive sync bandwidth or the 750 GB/24h upload cap.
2. **Atomic, Resumable Checkpoints**
   - Always check for an existing checkpoint (e.g. `checkpoints/latest.pt` or `outputs/done.jsonl`) on startup and resume from it.
   - Always write to `<file>.tmp` and `os.replace(tmp, final)` so periodic `rclone sync` never captures a half-written file.
   - Trap `SIGTERM` to checkpoint and exit cleanly on graceful stop or preemption.
3. **Unbuffered Output**
   - Always invoke Python with `python3 -u` (or `flush=True`) so `colab-runner status` and `colab-runner logs` stream real-time progress.
4. **Idempotent `--setup`**
   - Fresh/recovered VMs restore `/content/work` from Drive, but system Python packages reset. Install dependencies in `--setup` using Colab's preinstalled `uv`:
     ```bash
     --setup "uv pip install --system -q -r requirements.txt"
     ```
   - **Diffusers / PEFT gotcha:** Colab preinstalls `torchao==0.10.0` which clashes with newer `peft`. Prefix `--setup` with:
     ```bash
     uv pip uninstall --system -q torchao || true; uv pip install --system -q ...
     ```
5. **Avoid Tens of Thousands of Tiny Loose Files in `/content/work`**
   - Google Drive creates individual files at ~6 files/s. Bundle large collections of small outputs into `.tar`, Parquet, SQLite, or JSONL, or add scratch globs to `.colabignore` / `--exclude`.

## 3. Launching a Job

### Clean Reproducible Run (Git Archive — Preferred)
```bash
colab-runner start -s <session> \
  --gpu T4,L4 \
  --acquire-retries 0 \
  --max-restarts 20 \
  --git-repo . --git-ref HEAD \
  --setup "uv pip install --system -q -r requirements.txt" \
  --cmd "python3 -u train.py" \
  --detach
```

### Fast Dev Run (Includes Uncommitted Edits)
```bash
colab-runner start -s <session> \
  --gpu T4,L4 \
  --local-dir . \
  --setup "uv pip install --system -q -r requirements.txt" \
  --cmd "python3 -u train.py --epochs 3"
```

### Guaranteeing an 80 GB+ GPU (Fast Parallel Multi-Account & Quota-Aware Acquisition)
Colab assigns 40 GB Standard A100s unless High-RAM is requested (`A100:high-mem`), and enforces per-account concurrent GPU caps (e.g. `G4=2`, `H100=1`, returning HTTP `412` when reached). Enforce 75+ GiB VRAM with `--min-vram-gb 75`, use `--gpu auto` (cost-efficient order: `G4 → A100:high-mem → H100`), and race across all enabled accounts with `--accounts auto --acquire-parallel`:
```bash
# Inspect per-account CU balances, burn rates, active assignments, known/learned caps, and acquirable GPUs:
colab-runner limits
colab-runner limits --json

# Acquire across all enabled accounts, skipping at-quota or below-floor accounts automatically:
colab-runner start -s <session> \
  --gpu auto --min-vram-gb 75 --accounts auto --min-balance-cu 100 \
  --acquire-parallel --acquire-retries 0 --detach \
  --git-repo . --git-ref HEAD \
  --cmd "python3 -u train.py"

# Manage additional Google Colab accounts (interactive OAuth login done by the user):
colab-runner account login acct2
colab-runner account set acct2 --min-balance-cu 100 --cap G4=2 --cap H100=1
colab-runner account ls
```

### Resuming a Previously Stopped Run
Omit `--git-repo` and `--local-dir` and reuse `-s <session>` (or `--remote`) to restore saved `code.tar.gz` and checkpoints untouched:
```bash
colab-runner start -s <session> --gpu T4,L4 --detach \
  --setup "uv pip install --system -q -r requirements.txt" \
  --cmd "python3 -u train.py"
```

### Reusing Scarce GPUs (G4 / H100 / A100) Without Releasing the VM
Keep the VM warm with active kernel heartbeats between interactive iterations (`--idle-timeout` defaults to `0` for billing safety; values `> 60m` require `--allow-long-idle`):
```bash
# Start with a 30m heartbeat-protected idle window (or export COLAB_IDLE_TIMEOUT=30m)
colab-runner start -s <session> --gpu G4 --min-vram-gb 70 --idle-timeout 30m --detach \
  --local-dir . --setup "uv pip install --system -q -r requirements.txt" \
  --cmd "python3 -u stage1.py"

# While idle, calling `colab-runner start -s <session> ...` again seamlessly reuses the warm VM!
# Hot-swap a running job mid-flight (non-blocking detached stop/sync; add --no-sync --force for instant warm swap):
colab-runner replace -s <session> --local-dir . --exclude "**/optimizer.pt" --cmd "python3 -u stage1_fast.py"
colab-runner replace -s <session> --no-sync --force --local-dir . --cmd "python3 -u stage1_fix.py"

# Stop ONLY the running job while keeping the GPU & /tmp caches alive in idle hold:
colab-runner cancel -s <session> --idle-timeout 20m

# Queue approved sequential stages on the same VM (fail-stop by default; --continue-on-error opt-in):
colab-runner queue add -s <session> --name train --local-dir . --exclude "**/optimizer.pt" --cmd "python3 -u train.py"
colab-runner queue add -s <session> --name eval --cmd "python3 -u eval.py"
colab-runner queue ls -s <session>
colab-runner queue resume -s <session>

# Adjust warm-idle hold or proactive VM rotation live (disabled by default; zero hardcoded VM lifetime):
colab-runner hold -s <session> --idle-timeout 45m
colab-runner hold -s <session> --release
colab-runner hold -s <session> --pre-acquire-after 22h --pre-acquire-cutover immediate --rotate-grace 60s
colab-runner hold -s <session> --pre-acquire-after 0   # disable rotation & stop any active standby VM

# Reattach a fresh watchdog (e.g. after CLI upgrade or local detach) without interrupting the live tmux job
# (automatically discovers & adopts orphaned "<session>-a100" / "<session>-g4" race VMs across all enabled accounts):
colab-runner attach -s <session> --launchd   # macOS: launchd-supervised (recommended inside coding-agent harnesses)
colab-runner supervise -s <session>          # macOS: promote an existing/dead watchdog into launchd without touching the VM
```

## 4. Monitoring, Retrieving Outputs, and Stopping

```bash
colab-runner status -s <session>               # watchdog + vm_state + GPU/VRAM + /content disk free + idle TTL + queue + log tail
colab-runner status -s <session> --cached      # instant local status + last cached remote probe (zero kernel contention)
colab-runner logs -s <session> -n 100          # current per-job log (locked against watchdog collisions, auto-falls back to cache)
colab-runner logs -s <session> --cached -n 80  # instant cached log tail without touching the Jupyter kernel
colab-runner logs -s <session> --list-jobs     # list all per-job logs (job-001.log, job-002.log, ...)
colab-runner logs -s <session> --job 001       # inspect a specific prior job's log
colab-runner logs -s <session> --watchdog -f   # local watchdog event stream
colab-runner logs -s <session> --last-error    # full untruncated output of the latest failed colab/rclone command
colab-runner sync -s <session>                 # force immediate non-blocking locked Drive sync
colab-runner ls -s <session>                   # list Drive outputs (works while stopped)
colab-runner pull -s <session> ./results       # download outputs from Drive (works while stopped)
colab-runner stop -s <session>                 # FULL teardown: stop job, clear queue, sync Drive, terminate VM, verify 0.00/hr
```

## 5. Key Operational Guardrails

- **Never open two `colab ssh` sessions** to the same VM (Colab enforces 1 concurrent SSH session and returns `HTTP 429`). Use `colab-runner status` / `logs` (which use `colab exec`) for monitoring.
- **Verify zero billing when finished:** `colab usage` should show `Usage rate: 0.00/hr` and `Active assignments: 0`.
- **Full reference:** https://milesuai.github.io/colab-runner/llms-full.txt
