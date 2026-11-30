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

### Guaranteeing an 80 GB A100
Colab assigns 40 GB or 80 GB A100s randomly. Enforce 80 GB with `--min-vram-gb 70`:
```bash
colab-runner start -s <session> \
  --gpu A100 --min-vram-gb 70 --acquire-retries 0 --detach \
  --git-repo . --git-ref HEAD \
  --cmd "python3 -u train.py"
```

### Resuming a Previously Stopped Run
Omit `--git-repo` and `--local-dir` and reuse `-s <session>` (or `--remote`) to restore saved `code.tar.gz` and checkpoints untouched:
```bash
colab-runner start -s <session> --gpu T4,L4 --detach \
  --setup "uv pip install --system -q -r requirements.txt" \
  --cmd "python3 -u train.py"
```

## 4. Monitoring, Retrieving Outputs, and Stopping

```bash
colab-runner status -s <session>               # local watchdog + Colab VM + CU rate + tail of job.log
colab-runner logs -s <session> -n 100          # remote job log (uses colab exec, never collides with SSH)
colab-runner logs -s <session> --watchdog -f   # local watchdog event stream
colab-runner sync -s <session>                 # force immediate locked Drive sync
colab-runner ls -s <session>                   # list Drive outputs (works while stopped)
colab-runner pull -s <session> ./results       # download outputs from Drive (works while stopped)
colab-runner stop -s <session>                 # graceful stop + final Drive sync + terminate VM + verify 0.00/hr
```

## 5. Key Operational Guardrails

- **Never open two `colab ssh` sessions** to the same VM (Colab enforces 1 concurrent SSH session and returns `HTTP 429`). Use `colab-runner status` / `logs` (which use `colab exec`) for monitoring.
- **Verify zero billing when finished:** `colab usage` should show `Usage rate: 0.00/hr` and `Active assignments: 0`.
- **Full reference:** https://milesuai.github.io/colab-runner/llms-full.txt
