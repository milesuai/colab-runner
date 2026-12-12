#!/usr/bin/env python3
"""colab-runner-drive: Pure-Python Google Drive REST API v3 sync & CLI engine.

Zero external dependencies (Python 3.9+ stdlib only) and zero rclone binary usage.
Supports OAuth2 config from rclone.conf INI or plain JSON, parallel multi-connection
HTTP Range downloads for multi-GB artifacts, streaming resumable chunked uploads,
rclone-compatible filtering (--include/--exclude/--exclude-from), and drop-in
subcommands: lsf, cat, rcat, copyto, copy, sync, move, version.
"""

from __future__ import annotations

import concurrent.futures
import configparser
import datetime
import errno
import fcntl
import hashlib
import http.client
import json
import os
import queue
import random
import re
import shutil
import socket
import ssl
import sys
import tempfile
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

VERSION = "0.5.0"

FOLDER_MIME = "application/vnd.google-apps.folder"
GOOGLE_APPS_PREFIX = "application/vnd.google-apps."
DEFAULT_API_BASE = os.environ.get("COLAB_RUNNER_DRIVE_API_BASE", "https://www.googleapis.com/drive/v3").rstrip("/")
DEFAULT_UPLOAD_BASE = os.environ.get("COLAB_RUNNER_DRIVE_UPLOAD_BASE", "https://www.googleapis.com/upload/drive/v3").rstrip("/")
DEFAULT_TOKEN_URL = os.environ.get("COLAB_RUNNER_DRIVE_TOKEN_URL", "https://oauth2.googleapis.com/token")

CHUNK_ALIGN = 256 * 1024  # Google Drive resumable upload requires multiples of 256 KiB
STREAM_BUF = 1024 * 1024  # 1 MiB I/O buffer (keeps per-thread RAM constant even on 30 GB files)
MULTIPART_CUTOFF = 5 * 1024 * 1024  # <= 5 MiB uses single-request multipart/related upload
DOWNLOAD_SLICE_SIZE = 32 * 1024 * 1024  # 32 MiB work-stealing slices for multi-stream downloads
MTIME_TOLERANCE_SEC = 1.5
MD5_VERIFY_CUTOFF = 64 * 1024 * 1024  # hash local files <= 64 MiB when mtime differs & size matches

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_NOT_FOUND = 3


def _detect_default_file_mode() -> int:
    # Read process umask once at import time (single-threaded) so downloaded files get
    # normal 0666&~umask permissions instead of mkstemp's 0600.
    u = os.umask(0o022)
    os.umask(u)
    return 0o666 & ~u


DEFAULT_FILE_MODE = _detect_default_file_mode()


_PRINT_LOCK = threading.Lock()


def log_info(msg: str) -> None:
    with _PRINT_LOCK:
        print(f"{time.strftime('%Y/%m/%d %H:%M:%S', time.gmtime())} INFO  : {msg}", flush=True)


def log_err(msg: str) -> None:
    with _PRINT_LOCK:
        print(msg, file=sys.stderr, flush=True)


class DriveError(RuntimeError):
    def __init__(self, msg: str, status: int = 0, reason: str = "", retryable: bool = False):
        super().__init__(msg)
        self.status = status
        self.reason = reason
        self.retryable = retryable


class PathNotFoundError(DriveError):
    """Raised ONLY when a target path genuinely does not exist (maps to CLI exit 3)."""
    pass


# ---------------------------------------------------------------------------
# Unit & duration parsing
# ---------------------------------------------------------------------------

def parse_size(raw: str, default: int) -> int:
    if not raw:
        return default
    s = raw.strip().lower()
    m = re.match(r"^([0-9]+(?:\.[0-9]+)?)\s*(b|k|kb|ki|kib|m|mb|mi|mib|g|gb|gi|gib|t|tb|ti|tib)?$", s)
    if not m:
        return default
    val = float(m.group(1))
    unit = m.group(2) or "b"
    mult = {
        "b": 1,
        "k": 1024, "kb": 1024, "ki": 1024, "kib": 1024,
        "m": 1024 ** 2, "mb": 1024 ** 2, "mi": 1024 ** 2, "mib": 1024 ** 2,
        "g": 1024 ** 3, "gb": 1024 ** 3, "gi": 1024 ** 3, "gib": 1024 ** 3,
        "t": 1024 ** 4, "tb": 1024 ** 4, "ti": 1024 ** 4, "tib": 1024 ** 4,
    }[unit]
    return max(1, int(val * mult))


def parse_duration(raw: str, default: float) -> float:
    if not raw:
        return default
    s = raw.strip().lower()
    if s in ("0", "0s", "off", "none"):
        return 0.0
    total = 0.0
    pos = 0
    for m in re.finditer(r"([0-9]+(?:\.[0-9]+)?)(ms|s|m|h)", s):
        if m.start() != pos:
            return default
        pos = m.end()
        v = float(m.group(1))
        u = m.group(2)
        if u == "ms":
            total += v / 1000.0
        elif u == "s":
            total += v
        elif u == "m":
            total += v * 60.0
        elif u == "h":
            total += v * 3600.0
    if pos == len(s) and pos > 0:
        return total
    try:
        return float(s)
    except ValueError:
        return default


def format_bytes(n: float) -> str:
    if n < 0:
        n = 0
    for unit, div in (("TiB", 1024 ** 4), ("GiB", 1024 ** 3), ("MiB", 1024 ** 2), ("KiB", 1024)):
        if n >= div:
            return f"{n / div:.3f} {unit}"
    return f"{int(n)} B"


def format_rate(bps: float) -> str:
    if bps <= 0:
        return "0 B/s"
    return f"{format_bytes(bps)}/s"


def parse_rfc3339(ts: Optional[str]) -> float:
    if not ts:
        return 0.0
    s = ts.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    # Truncate >6 fractional second digits (Go/rclone writes nanoseconds) for Python <3.11 compatibility.
    s = re.sub(r"(\.\d{6})\d+", r"\1", s)
    try:
        dt = datetime.datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.timestamp()
    except Exception:
        return 0.0


def format_rfc3339(epoch: float) -> str:
    dt = datetime.datetime.fromtimestamp(epoch, tz=datetime.timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def escape_q(val: str) -> str:
    return val.replace("\\", "\\\\").replace("'", "\\'")


def md5_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            buf = f.read(STREAM_BUF)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Remote path parsing
# ---------------------------------------------------------------------------

def is_remote_path(spec: str) -> bool:
    if not spec:
        return False
    colon = spec.find(":")
    if colon < 2:
        return False
    slash = spec.find("/")
    if slash != -1 and slash < colon:
        return False
    if os.path.exists(spec):
        return False
    prefix = spec[:colon]
    # Avoid treating ISO-8601 timestamp filenames (e.g. 2024-01-01T00:00.log) as remote specs.
    if re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}$", prefix):
        return False
    # Allow rclone-valid remote names (including leading digits, spaces, +, -, ., _).
    return bool(re.match(r"^[A-Za-z0-9_.+][A-Za-z0-9_.+ -]*$", prefix))


def split_remote(spec: str) -> Tuple[str, str]:
    colon = spec.find(":")
    name = spec[:colon]
    rel = spec[colon + 1 :].strip("/")
    parts = [p for p in rel.split("/") if p and p != "."]
    if any(p == ".." or "\x00" in p for p in parts):
        raise DriveError(f"invalid remote path: {spec!r}")
    return name, "/".join(parts)


def _safe_local_join(base_dir: str, rel_path: str) -> str:
    """Safely join a remote relative POSIX path under base_dir, rejecting path traversal."""
    parts = [p for p in rel_path.split("/") if p]
    if not parts:
        raise DriveError(f"empty remote relative path: {rel_path!r}")
    for p in parts:
        if p in (".", "..") or "\x00" in p or "\\" in p or "/" in p:
            raise DriveError(f"unsafe remote path segment rejected: {rel_path!r}")
    base_abs = os.path.abspath(base_dir)
    target_abs = os.path.abspath(os.path.join(base_abs, *parts))
    try:
        common = os.path.commonpath([base_abs, target_abs])
    except ValueError as e:
        raise DriveError(f"unsafe local target path rejected: {rel_path!r}") from e
    if common != base_abs or target_abs == base_abs:
        raise DriveError(f"remote path escapes destination directory: {rel_path!r}")
    return target_abs


# ---------------------------------------------------------------------------
# Filter engine (rclone-compatible --include / --exclude / --exclude-from)
# ---------------------------------------------------------------------------

def _glob_body_to_regex(raw: str, i: int, stop_chars: str = "") -> Tuple[str, int]:
    """Translate glob syntax (including **, *, ?, [...], {a,b}, and \\ escapes) into regex."""
    out: List[str] = []
    n = len(raw)
    while i < n:
        c = raw[i]
        if stop_chars and c in stop_chars:
            break
        if c == "\\" and i + 1 < n:
            out.append(re.escape(raw[i + 1]))
            i += 2
        elif c == "*":
            if i + 1 < n and raw[i + 1] == "*":
                if i + 2 < n and raw[i + 2] == "/":
                    out.append("(?:.+/)?")
                    i += 3
                    continue
                out.append(".*")
                i += 2
                continue
            out.append("[^/]*")
            i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "[":
            j = i + 1
            if j < n and raw[j] in ("!", "^"):
                j += 1
            if j < n and raw[j] == "]":
                j += 1
            while j < n and raw[j] != "]":
                if raw[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                j += 1
            if j >= n:
                out.append(re.escape(c))
                i += 1
            else:
                inner = raw[i + 1 : j]
                if inner.startswith("!"):
                    inner = "^" + inner[1:]
                out.append("[" + inner + "]")
                i = j + 1
        elif c == "{":
            alts: List[str] = []
            j = i + 1
            closed = False
            while j < n:
                sub, j = _glob_body_to_regex(raw, j, stop_chars=",}")
                alts.append(sub)
                if j < n and raw[j] == ",":
                    j += 1
                    continue
                if j < n and raw[j] == "}":
                    j += 1
                    closed = True
                break
            if closed and alts:
                out.append("(?:" + "|".join(alts) + ")")
                i = j
            else:
                out.append(re.escape(c))
                i += 1
        else:
            out.append(re.escape(c))
            i += 1
    return "".join(out), i


def _glob_to_regex(pat: str) -> Tuple[re.Pattern, bool]:
    """Compile an rclone-style glob pattern into a regex matching POSIX relative paths.

    Returns (compiled_regex, is_dir_only_pattern).
    """
    raw = pat.strip()
    anchored = raw.startswith("/")
    if anchored:
        raw = raw.lstrip("/")
    dir_only = raw.endswith("/")
    if dir_only:
        raw = raw.rstrip("/")

    body, _ = _glob_body_to_regex(raw, 0)
    prefix = "^" if anchored else "(?:^|/)"
    if dir_only:
        # Matches the directory itself OR anything beneath it
        expr = f"{prefix}{body}(?:/.*)?$"
    else:
        expr = f"{prefix}{body}$"
    return re.compile(expr), dir_only


class FilterMatcher:
    def __init__(
        self,
        includes: Sequence[str] = (),
        excludes: Sequence[str] = (),
        exclude_files: Sequence[str] = (),
    ):
        self.include_rules: List[Tuple[re.Pattern, bool]] = []
        self.exclude_rules: List[Tuple[re.Pattern, bool]] = []
        for pat in includes:
            p = pat.strip()
            if p and not p.startswith("#"):
                self.include_rules.append(_glob_to_regex(p))
        for pat in excludes:
            p = pat.strip()
            if p and not p.startswith("#"):
                self.exclude_rules.append(_glob_to_regex(p))
        for ef in exclude_files:
            if ef and os.path.isfile(ef):
                with open(ef, "r", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        p = line.strip()
                        if p and not p.startswith("#"):
                            self.exclude_rules.append(_glob_to_regex(p))

    def is_excluded(self, rel_path: str) -> bool:
        norm = rel_path.strip("/")
        for rx, _ in self.exclude_rules:
            if rx.search(norm):
                return True
        return False

    def is_dir_excluded(self, rel_dir: str) -> bool:
        norm = rel_dir.strip("/")
        if not norm:
            return False
        for rx, dir_only in self.exclude_rules:
            if dir_only and rx.search(norm):
                return True
            if rx.search(norm + "/"):
                return True
        return False

    def match_file(self, rel_path: str) -> bool:
        norm = rel_path.strip("/")
        if self.is_excluded(norm):
            return False
        if not self.include_rules:
            return True
        for rx, _ in self.include_rules:
            if rx.search(norm):
                return True
        return False


# ---------------------------------------------------------------------------
# Thread-safe progress stats tracker (compatible with colab-runner stall check)
# ---------------------------------------------------------------------------

class StatsTracker:
    def __init__(self, interval_sec: float = 0.0, verbose: bool = False, one_line: bool = False):
        self.interval_sec = interval_sec
        self.verbose = verbose
        self.one_line = one_line
        self._lock = threading.Lock()
        self._bytes_done = 0
        self._bytes_total = 0
        self._files_done = 0
        self._files_total = 0
        self._start = time.monotonic()
        self._last_bytes = 0
        self._last_time = self._start
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def set_totals(self, total_bytes: int, total_files: int) -> None:
        with self._lock:
            self._bytes_total = max(self._bytes_total, total_bytes)
            self._files_total = max(self._files_total, total_files)

    def add_bytes(self, n: int) -> None:
        if n <= 0:
            return
        with self._lock:
            self._bytes_done += n

    def inc_files(self) -> None:
        with self._lock:
            self._files_done += 1

    def start(self) -> None:
        if self.interval_sec <= 0:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop_ev.wait(self.interval_sec):
            self.emit_line()

    def emit_line(self, final: bool = False) -> None:
        now = time.monotonic()
        with self._lock:
            done = self._bytes_done
            total = max(self._bytes_total, done)
            files_done = self._files_done
            files_total = max(self._files_total, files_done)
            dt = max(now - self._last_time, 1e-6)
            delta = done - self._last_bytes
            elapsed = max(now - self._start, 1e-6)
            self._last_bytes = done
            self._last_time = now
        rate = (done / elapsed) if final else (delta / dt)
        pct = int((done * 100) / total) if total > 0 else (100 if final else 0)
        if rate > 0 and total > done:
            eta_s = int((total - done) / rate)
            eta = f"{eta_s}s" if eta_s < 60 else f"{eta_s // 60}m{eta_s % 60}s"
        elif done >= total and total > 0:
            eta = "0s"
        else:
            eta = "-"
        ts = time.strftime("%Y/%m/%d %H:%M:%S", time.gmtime())
        line = (
            f"{ts} INFO  : Transferred:   {format_bytes(done)} / {format_bytes(total)}, "
            f"{pct}%, {format_rate(rate)}, ETA {eta} ({files_done}/{files_total} files)"
        )
        with _PRINT_LOCK:
            print(line, flush=True)


# ---------------------------------------------------------------------------
# Thread-local pooled HTTP/1.1 Keep-Alive client
# ---------------------------------------------------------------------------

class _PooledHTTP:
    def __init__(self, connect_timeout: float = 30.0, read_timeout: float = 120.0):
        self.connect_timeout = connect_timeout
        self.read_timeout = read_timeout
        self._local = threading.local()
        self._ssl_ctx = ssl.create_default_context()

    def _get_map(self) -> Dict[Tuple[str, str, int], http.client.HTTPConnection]:
        m = getattr(self._local, "conns", None)
        if m is None:
            m = {}
            self._local.conns = m
        return m

    def _connect(self, scheme: str, host: str, port: int, read_timeout: float) -> http.client.HTTPConnection:
        if scheme == "https":
            conn = http.client.HTTPSConnection(host, port, timeout=self.connect_timeout, context=self._ssl_ctx)
        else:
            conn = http.client.HTTPConnection(host, port, timeout=self.connect_timeout)
        conn.connect()
        if conn.sock is not None:
            try:
                conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            conn.sock.settimeout(read_timeout)
        return conn

    def acquire(self, url: str, timeout: Optional[float] = None) -> Tuple[http.client.HTTPConnection, str, Tuple[str, str, int]]:
        parsed = urllib.parse.urlsplit(url)
        scheme = parsed.scheme.lower()
        host = parsed.hostname or ""
        port = parsed.port or (443 if scheme == "https" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        key = (scheme, host, port)
        t = timeout if timeout is not None else self.read_timeout
        cmap = self._get_map()
        conn = cmap.get(key)
        if conn is not None:
            if conn.sock is None:
                self.discard(key)
                conn = None
            else:
                try:
                    conn.sock.settimeout(t)
                except OSError:
                    self.discard(key)
                    conn = None
        if conn is None:
            conn = self._connect(scheme, host, port, t)
            cmap[key] = conn
        return conn, path, key

    def discard(self, key: Tuple[str, str, int]) -> None:
        cmap = self._get_map()
        conn = cmap.pop(key, None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def request(
        self,
        method: str,
        url: str,
        headers: Optional[Dict[str, str]] = None,
        body: Optional[bytes] = None,
        timeout: Optional[float] = None,
    ) -> Tuple[int, Dict[str, str], bytes]:
        hdrs = dict(headers or {})
        hdrs.setdefault("Connection", "keep-alive")
        hdrs.setdefault("User-Agent", f"colab-runner-drive/{VERSION} Python/{sys.version_info.major}.{sys.version_info.minor}")
        # Allow one transparent reconnect if a pooled keep-alive socket was closed by peer.
        for attempt in range(2):
            conn, path, key = self.acquire(url, timeout=timeout)
            try:
                conn.request(method, path, body=body, headers=hdrs)
                resp = conn.getresponse()
                data = resp.read()
                resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
                if resp.will_close or resp_hdrs.get("connection", "").lower() == "close":
                    self.discard(key)
                return resp.status, resp_hdrs, data
            except (http.client.RemoteDisconnected, http.client.CannotSendRequest, http.client.BadStatusLine, BrokenPipeError, ConnectionResetError):
                self.discard(key)
                if attempt == 0:
                    continue
                raise
            except Exception:
                self.discard(key)
                raise
        raise RuntimeError("unreachable")

    def open_stream(
        self,
        method: str,
        url: str,
        headers: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
    ) -> Tuple[http.client.HTTPResponse, Tuple[str, str, int]]:
        hdrs = dict(headers or {})
        hdrs.setdefault("Connection", "keep-alive")
        hdrs.setdefault("User-Agent", f"colab-runner-drive/{VERSION} Python/{sys.version_info.major}.{sys.version_info.minor}")
        for attempt in range(2):
            conn, path, key = self.acquire(url, timeout=timeout)
            try:
                conn.request(method, path, headers=hdrs)
                resp = conn.getresponse()
                return resp, key
            except (http.client.RemoteDisconnected, http.client.CannotSendRequest, http.client.BadStatusLine, BrokenPipeError, ConnectionResetError):
                self.discard(key)
                if attempt == 0:
                    continue
                raise
            except Exception:
                self.discard(key)
                raise
        raise RuntimeError("unreachable")


# ---------------------------------------------------------------------------
# OAuth2 credential loader & cross-process-safe refresher
# ---------------------------------------------------------------------------

def resolve_default_config_path(explicit: Optional[str] = None) -> str:
    if explicit:
        return os.path.expanduser(explicit)
    env_p = os.environ.get("COLAB_RUNNER_DRIVE_CONFIG", "").strip()
    if env_p:
        return os.path.expanduser(env_p)
    candidates = [
        "/root/.config/colab-runner/drive.conf",
        "/content/.colab_runner_drive.conf",
        "/content/.colab_runner_rclone.conf",
        "/root/.config/rclone/rclone.conf",
        os.path.expanduser("~/.config/colab-runner/drive.conf"),
        os.path.expanduser("~/.config/rclone/rclone.conf"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    raise DriveError(
        "drive config missing (checked /root/.config/colab-runner/drive.conf, "
        "/content/.colab_runner_drive.conf, ~/.config/rclone/rclone.conf; pass --config)"
    )


class DriveAuth:
    def __init__(self, config_path: str, remote_name: str, http_pool: _PooledHTTP):
        self.config_path = config_path
        self.remote_name = remote_name
        self.http_pool = http_pool
        self._lock = threading.Lock()
        self.is_json = False
        self.client_id = ""
        self.client_secret = ""
        self.refresh_token = ""
        self.access_token = ""
        self.expiry_ts = 0.0
        self.root_folder_id = "root"
        self.team_drive = ""
        self._load_unlocked()

    def _load_unlocked(self) -> None:
        if not os.path.isfile(self.config_path):
            raise DriveError(f"drive config missing at {self.config_path}")
        raw = Path(self.config_path).read_text(encoding="utf-8")
        stripped = raw.lstrip()
        if stripped.startswith("{"):
            self.is_json = True
            data = json.loads(raw)
            self.client_id = str(data.get("client_id", "")).strip()
            self.client_secret = str(data.get("client_secret", "")).strip()
            self.refresh_token = str(data.get("refresh_token", "")).strip()
            self.access_token = str(data.get("access_token", "")).strip()
            self.expiry_ts = parse_rfc3339(data.get("expiry"))
            self.team_drive = str(data.get("team_drive", "") or data.get("shared_drive_id", "")).strip()
            explicit_root = str(data.get("root_folder_id", "") or "").strip()
            self.root_folder_id = explicit_root or self.team_drive or "root"
            if not self.access_token and not self.refresh_token:
                raise DriveError(f"no OAuth access_token or refresh_token found in {self.config_path}")
            if self.refresh_token and (not self.client_id or not self.client_secret):
                raise DriveError(
                    f"drive config {self.config_path} (remote [{self.remote_name}]) has a refresh_token but is "
                    f"missing client_id and/or client_secret; pure-Python Drive v3 cannot refresh rclone's "
                    f"built-in OAuth client — run `rclone config update {self.remote_name} "
                    f"client_id <YOUR_CLIENT_ID> client_secret <YOUR_CLIENT_SECRET>` or pass --no-drive-sync"
                )
            return

        cp = configparser.ConfigParser(interpolation=None)
        cp.read_string(raw)
        sec_name = self.remote_name
        if sec_name not in cp:
            # Fallback to first drive section if remote name differs
            drive_secs = [s for s in cp.sections() if cp[s].get("type", "").strip().lower() == "drive"]
            if len(drive_secs) == 1:
                sec_name = drive_secs[0]
            else:
                raise DriveError(f"remote section [{self.remote_name}] not found in {self.config_path}")
        sec = cp[sec_name]
        self.remote_name = sec_name
        self.client_id = sec.get("client_id", "").strip()
        self.client_secret = sec.get("client_secret", "").strip()
        self.team_drive = sec.get("team_drive", "").strip()
        explicit_root = sec.get("root_folder_id", "").strip()
        self.root_folder_id = explicit_root or self.team_drive or "root"
        tok_raw = sec.get("token", "").strip()
        if tok_raw:
            tok = json.loads(tok_raw)
            self.access_token = str(tok.get("access_token", "")).strip()
            self.refresh_token = str(tok.get("refresh_token", "")).strip()
            self.expiry_ts = parse_rfc3339(tok.get("expiry"))
        if not self.access_token and not self.refresh_token:
            raise DriveError(f"no OAuth access_token or refresh_token found for [{sec_name}] in {self.config_path}")
        if self.refresh_token and (not self.client_id or not self.client_secret):
            raise DriveError(
                f"drive config {self.config_path} (remote [{sec_name}]) has a refresh_token but is "
                f"missing client_id and/or client_secret; pure-Python Drive v3 cannot refresh rclone's "
                f"built-in OAuth client — run `rclone config update {sec_name} "
                f"client_id <YOUR_CLIENT_ID> client_secret <YOUR_CLIENT_SECRET>` or pass --no-drive-sync"
            )

    def _persist_unlocked(self, new_access: str, new_expiry_ts: float, expires_in: int) -> None:
        exp_str = format_rfc3339(new_expiry_ts)
        try:
            raw = Path(self.config_path).read_text(encoding="utf-8")
            if self.is_json:
                data = json.loads(raw)
                data["access_token"] = new_access
                data["expiry"] = exp_str
                if self.refresh_token:
                    data["refresh_token"] = self.refresh_token
                out_text = json.dumps(data, indent=2) + "\n"
            else:
                cp = configparser.ConfigParser(interpolation=None)
                cp.read_string(raw)
                if self.remote_name in cp:
                    tok = {}
                    if cp[self.remote_name].get("token"):
                        try:
                            tok = json.loads(cp[self.remote_name]["token"])
                        except Exception:
                            tok = {}
                    tok["access_token"] = new_access
                    tok.setdefault("token_type", "Bearer")
                    if self.refresh_token:
                        tok["refresh_token"] = self.refresh_token
                    tok["expiry"] = exp_str
                    tok["expires_in"] = expires_in
                    cp[self.remote_name]["token"] = json.dumps(tok, separators=(",", ":"))
                from io import StringIO
                buf = StringIO()
                cp.write(buf)
                out_text = buf.getvalue()
            parent = os.path.dirname(os.path.abspath(self.config_path))
            fd, tmp_path = tempfile.mkstemp(prefix=".drive_conf_", dir=parent)
            try:
                os.chmod(tmp_path, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(out_text)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_path, self.config_path)
            except Exception:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise
        except OSError:
            # Non-fatal if config file resides on a read-only mount; keep token in memory.
            pass

    def get_token(self, force_refresh_from: Optional[str] = None) -> str:
        now = time.time()
        with self._lock:
            if (
                self.access_token
                and self.access_token != force_refresh_from
                and (self.expiry_ts == 0.0 or self.expiry_ts > now + 60.0)
            ):
                return self.access_token

            lock_path = self.config_path + ".lock"
            lock_f = None
            try:
                lock_f = open(lock_path, "a+")
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            except OSError:
                lock_f = None

            try:
                # Re-read in case another process/thread already refreshed the token.
                try:
                    self._load_unlocked()
                except Exception:
                    pass
                now = time.time()
                if (
                    self.access_token
                    and self.access_token != force_refresh_from
                    and (self.expiry_ts == 0.0 or self.expiry_ts > now + 60.0)
                ):
                    return self.access_token

                if not self.refresh_token:
                    if self.access_token and self.access_token != force_refresh_from:
                        return self.access_token
                    raise DriveError("OAuth access token expired and no refresh_token available")

                form: Dict[str, str] = {
                    "refresh_token": self.refresh_token,
                    "grant_type": "refresh_token",
                }
                if self.client_id:
                    form["client_id"] = self.client_id
                if self.client_secret:
                    form["client_secret"] = self.client_secret
                body = urllib.parse.urlencode(form).encode("utf-8")
                last_err: Optional[Exception] = None
                for attempt in range(4):
                    try:
                        status, _, data = self.http_pool.request(
                            "POST",
                            DEFAULT_TOKEN_URL,
                            headers={"Content-Type": "application/x-www-form-urlencoded"},
                            body=body,
                            timeout=30.0,
                        )
                        if status == 200:
                            resp = json.loads(data.decode("utf-8"))
                            new_access = resp.get("access_token", "")
                            if not new_access:
                                raise DriveError(f"OAuth token response missing access_token: {data[:200]!r}")
                            expires_in = int(resp.get("expires_in", 3599))
                            new_exp = time.time() + expires_in
                            if resp.get("refresh_token"):
                                self.refresh_token = resp["refresh_token"]
                            self.access_token = new_access
                            self.expiry_ts = new_exp
                            self._persist_unlocked(new_access, new_exp, expires_in)
                            return new_access
                        if status in (429, 500, 502, 503, 504):
                            last_err = DriveError(f"OAuth refresh HTTP {status}: {data.decode('utf-8', 'replace')[:200]}", status=status, retryable=True)
                            time.sleep(min(10.0, (2 ** attempt) * 0.5 + random.uniform(0, 0.3)))
                            continue
                        raise DriveError(f"OAuth refresh failed (HTTP {status}): {data.decode('utf-8', 'replace')[:300]}", status=status)
                    except (OSError, http.client.HTTPException, socket.timeout) as e:
                        last_err = e
                        time.sleep(min(10.0, (2 ** attempt) * 0.5 + random.uniform(0, 0.3)))
                raise DriveError(f"OAuth token refresh failed after retries: {last_err}", retryable=True)
            finally:
                if lock_f is not None:
                    try:
                        fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
                        lock_f.close()
                    except OSError:
                        pass


# ---------------------------------------------------------------------------
# Google Drive REST API v3 client
# ---------------------------------------------------------------------------

@dataclass
class DriveEntry:
    id: str
    name: str
    mime_type: str
    size: int = 0
    mtime: float = 0.0
    md5: str = ""
    rel_path: str = ""
    parents: List[str] = field(default_factory=list)

    @property
    def is_dir(self) -> bool:
        return self.mime_type == FOLDER_MIME


def _parse_api_error(status: int, data: bytes) -> Tuple[str, str, bool]:
    txt = data.decode("utf-8", "replace")
    reason = ""
    msg = txt[:300].strip()
    try:
        j = json.loads(txt)
        err = j.get("error")
        if isinstance(err, dict):
            msg = str(err.get("message", msg))
            errs = err.get("errors")
            if isinstance(errs, list) and errs and isinstance(errs[0], dict):
                reason = str(errs[0].get("reason", ""))
    except Exception:
        pass
    retryable = status in (408, 429, 500, 502, 503, 504) or (
        status == 403 and reason in (
            "rateLimitExceeded",
            "userRateLimitExceeded",
            "sharingRateLimitExceeded",
            "backendError",
            "internalError",
            "quotaExceeded",
        )
    )
    return msg, reason, retryable


class DriveClient:
    def __init__(
        self,
        auth: DriveAuth,
        http_pool: _PooledHTTP,
        retries: int = 5,
        chunk_size: int = 64 * 1024 * 1024,
        multi_thread_streams: int = 8,
        multi_thread_cutoff: int = 32 * 1024 * 1024,
        timeout: float = 120.0,
        stats: Optional[StatsTracker] = None,
    ):
        self.auth = auth
        self.http_pool = http_pool
        self.retries = max(1, retries)
        self.chunk_size = max(CHUNK_ALIGN, (chunk_size // CHUNK_ALIGN) * CHUNK_ALIGN)
        self.multi_thread_streams = max(1, multi_thread_streams)
        self.multi_thread_cutoff = max(1, multi_thread_cutoff)
        self.timeout = timeout
        self.stats = stats or StatsTracker()
        self._dir_lock = threading.Lock()
        self._dir_cache: Dict[Tuple[str, str], str] = {}
        self._large_dl_sem = threading.Semaphore(2)

    def _base_query_params(self) -> Dict[str, str]:
        p: Dict[str, str] = {"supportsAllDrives": "true"}
        if self.auth.team_drive:
            p["includeItemsFromAllDrives"] = "true"
        return p

    def _list_query_params(self) -> Dict[str, str]:
        p: Dict[str, str] = {
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
        }
        if self.auth.team_drive:
            p["corpora"] = "drive"
            p["driveId"] = self.auth.team_drive
        return p

    def _api_call(
        self,
        method: str,
        url: str,
        headers: Optional[Dict[str, str]] = None,
        body: Optional[bytes] = None,
        timeout: Optional[float] = None,
    ) -> Tuple[int, Dict[str, str], bytes]:
        last_err: Optional[Exception] = None
        refreshed_on_401 = False
        tok = self.auth.get_token()
        attempt = 0
        while attempt < self.retries:
            req_hdrs = dict(headers or {})
            req_hdrs["Authorization"] = f"Bearer {tok}"
            try:
                status, resp_hdrs, data = self.http_pool.request(
                    method, url, headers=req_hdrs, body=body, timeout=timeout or self.timeout
                )
                if status == 401 and not refreshed_on_401:
                    refreshed_on_401 = True
                    tok = self.auth.get_token(force_refresh_from=tok)
                    continue
                if 200 <= status < 300:
                    return status, resp_hdrs, data
                msg, reason, retryable = _parse_api_error(status, data)
                if status == 404:
                    raise DriveError(f"Drive API {method} HTTP 404 ({reason}): {msg}", status=404, reason=reason, retryable=False)
                if retryable and attempt + 1 < self.retries:
                    delay = min(30.0, (2 ** attempt) * 0.5 + random.uniform(0, 0.5))
                    ra = resp_hdrs.get("retry-after")
                    if ra and ra.isdigit():
                        delay = max(delay, min(60.0, float(ra)))
                    attempt += 1
                    time.sleep(delay)
                    continue
                raise DriveError(f"Drive API {method} HTTP {status} ({reason}): {msg}", status=status, reason=reason, retryable=retryable)
            except DriveError as e:
                if not e.retryable:
                    raise
                last_err = e
                attempt += 1
                if attempt < self.retries:
                    time.sleep(min(30.0, (2 ** (attempt - 1)) * 0.5 + random.uniform(0, 0.5)))
                    continue
                raise
            except (OSError, http.client.HTTPException, socket.timeout) as e:
                last_err = e
                attempt += 1
                if attempt < self.retries:
                    time.sleep(min(30.0, (2 ** (attempt - 1)) * 0.5 + random.uniform(0, 0.5)))
                    continue
                raise DriveError(f"Drive API {method} connection error: {e}", retryable=True) from e
        raise DriveError(f"Drive API {method} failed after retries: {last_err}", retryable=True)

    def _entry_from_json(self, item: dict, rel_path: str = "") -> DriveEntry:
        return DriveEntry(
            id=item["id"],
            name=item["name"],
            mime_type=item.get("mimeType", ""),
            size=int(item.get("size", 0) or 0),
            mtime=parse_rfc3339(item.get("modifiedTime")),
            md5=str(item.get("md5Checksum", "") or ""),
            rel_path=rel_path,
            parents=list(item.get("parents") or []),
        )

    def list_children(self, folder_id: str) -> List[DriveEntry]:
        q = f"'{escape_q(folder_id)}' in parents and trashed = false"
        entries_by_name: Dict[str, DriveEntry] = {}
        page_token: Optional[str] = None
        while True:
            params = self._list_query_params()
            params.update({
                "q": q,
                "pageSize": "1000",
                "fields": "nextPageToken,files(id,name,mimeType,size,modifiedTime,md5Checksum,parents)",
            })
            if page_token:
                params["pageToken"] = page_token
            url = f"{DEFAULT_API_BASE}/files?{urllib.parse.urlencode(params)}"
            _, _, data = self._api_call("GET", url)
            payload = json.loads(data.decode("utf-8"))
            for item in (payload.get("files") or []):
                e = self._entry_from_json(item)
                prev = entries_by_name.get(e.name)
                if prev is None:
                    entries_by_name[e.name] = e
                else:
                    # Prefer folder over file if mixed; otherwise prefer newest modifiedTime.
                    if (e.is_dir and not prev.is_dir) or (e.is_dir == prev.is_dir and e.mtime >= prev.mtime):
                        entries_by_name[e.name] = e
            page_token = payload.get("nextPageToken")
            if not page_token:
                break
        return list(entries_by_name.values())

    def find_child(self, parent_id: str, name: str, prefer_folder: bool = False) -> Optional[DriveEntry]:
        if prefer_folder:
            with self._dir_lock:
                cached = self._dir_cache.get((parent_id, name))
            if cached:
                return DriveEntry(id=cached, name=name, mime_type=FOLDER_MIME, parents=[parent_id])
        q = f"'{escape_q(parent_id)}' in parents and name = '{escape_q(name)}' and trashed = false"
        params = self._list_query_params()
        params.update({
            "q": q,
            "pageSize": "20",
            "fields": "files(id,name,mimeType,size,modifiedTime,md5Checksum,parents)",
        })
        url = f"{DEFAULT_API_BASE}/files?{urllib.parse.urlencode(params)}"
        _, _, data = self._api_call("GET", url)
        files = json.loads(data.decode("utf-8")).get("files") or []
        if not files:
            return None
        entries = [self._entry_from_json(it) for it in files]
        if prefer_folder:
            dirs = [e for e in entries if e.is_dir]
            if dirs:
                dirs.sort(key=lambda e: e.mtime, reverse=True)
                best = dirs[0]
                with self._dir_lock:
                    self._dir_cache[(parent_id, name)] = best.id
                return best
        entries.sort(key=lambda e: (1 if e.is_dir else 0, e.mtime), reverse=True)
        best = entries[0]
        if best.is_dir:
            with self._dir_lock:
                self._dir_cache[(parent_id, name)] = best.id
        return best

    def resolve_path(self, rel_path: str) -> Optional[DriveEntry]:
        parts = [p for p in rel_path.strip("/").split("/") if p]
        cur = DriveEntry(id=self.auth.root_folder_id, name="", mime_type=FOLDER_MIME)
        for idx, part in enumerate(parts):
            want_dir = idx < len(parts) - 1
            nxt = self.find_child(cur.id, part, prefer_folder=want_dir)
            if nxt is None:
                return None
            if want_dir and not nxt.is_dir:
                return None
            cur = nxt
        cur.rel_path = "/".join(parts)
        return cur

    def ensure_dir(self, rel_dir: str) -> str:
        parts = [p for p in rel_dir.strip("/").split("/") if p]
        parent_id = self.auth.root_folder_id
        for part in parts:
            with self._dir_lock:
                cached = self._dir_cache.get((parent_id, part))
                if cached:
                    parent_id = cached
                    continue
                # Perform find-or-create while holding _dir_lock so concurrent workers never create duplicate folders.
                existing = self._find_child_folder_unlocked(parent_id, part)
                if existing:
                    self._dir_cache[(parent_id, part)] = existing
                    parent_id = existing
                    continue
                meta = {"name": part, "mimeType": FOLDER_MIME, "parents": [parent_id]}
                params = self._base_query_params()
                params["fields"] = "id"
                url = f"{DEFAULT_API_BASE}/files?{urllib.parse.urlencode(params)}"
                _, _, data = self._api_call(
                    "POST", url, headers={"Content-Type": "application/json"}, body=json.dumps(meta).encode("utf-8")
                )
                fid = json.loads(data.decode("utf-8"))["id"]
                self._dir_cache[(parent_id, part)] = fid
                parent_id = fid
        return parent_id

    def _find_child_folder_unlocked(self, parent_id: str, name: str) -> Optional[str]:
        q = (
            f"'{escape_q(parent_id)}' in parents and name = '{escape_q(name)}' "
            f"and mimeType = '{FOLDER_MIME}' and trashed = false"
        )
        params = self._list_query_params()
        params.update({"q": q, "pageSize": "10", "fields": "files(id,modifiedTime)"})
        url = f"{DEFAULT_API_BASE}/files?{urllib.parse.urlencode(params)}"
        _, _, data = self._api_call("GET", url)
        files = json.loads(data.decode("utf-8")).get("files") or []
        if not files:
            return None
        files.sort(key=lambda x: parse_rfc3339(x.get("modifiedTime")), reverse=True)
        return files[0]["id"]

    def walk_remote_tree(
        self,
        root_folder_id: str,
        checkers: int = 16,
        matcher: Optional[FilterMatcher] = None,
        max_depth: Optional[int] = None,
    ) -> Tuple[Dict[str, DriveEntry], Dict[str, DriveEntry]]:
        """Parallel BFS traversal of a Drive folder.

        Returns (files_by_rel_path, dirs_by_rel_path).
        """
        files_map: Dict[str, DriveEntry] = {}
        dirs_map: Dict[str, DriveEntry] = {}
        frontier: List[Tuple[str, str, int]] = [(root_folder_id, "", 0)]
        workers = max(1, checkers)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            while frontier:
                futs = {ex.submit(self.list_children, fid): (fid, prefix, depth) for fid, prefix, depth in frontier}
                next_frontier: List[Tuple[str, str, int]] = []
                for fut in concurrent.futures.as_completed(futs):
                    _, prefix, depth = futs[fut]
                    children = fut.result()
                    for child in children:
                        if child.name in (".", "..") or "/" in child.name or "\\" in child.name or "\x00" in child.name:
                            log_err(f"WARNING : skipping Drive entry with unsafe name: {child.name!r}")
                            continue
                        rel = f"{prefix}/{child.name}" if prefix else child.name
                        child.rel_path = rel
                        if child.is_dir:
                            if matcher and matcher.is_dir_excluded(rel):
                                continue
                            dirs_map[rel] = child
                            if max_depth is None or depth + 1 < max_depth:
                                next_frontier.append((child.id, rel, depth + 1))
                        else:
                            # Skip virtual Google Docs/Sheets/Slides items that cannot be downloaded with alt=media.
                            if child.mime_type.startswith(GOOGLE_APPS_PREFIX):
                                continue
                            if matcher and not matcher.match_file(rel):
                                continue
                            files_map[rel] = child
                frontier = next_frontier
        return files_map, dirs_map

    def trash_file(self, file_id: str) -> None:
        params = self._base_query_params()
        url = f"{DEFAULT_API_BASE}/files/{urllib.parse.quote(file_id, safe='')}?{urllib.parse.urlencode(params)}"
        self._api_call(
            "PATCH",
            url,
            headers={"Content-Type": "application/json"},
            body=json.dumps({"trashed": True}).encode("utf-8"),
        )

    def copy_remote_file(self, file_id: str, dst_parent_id: str, dst_name: str) -> DriveEntry:
        params = self._base_query_params()
        params["fields"] = "id,name,mimeType,size,modifiedTime,md5Checksum,parents"
        url = f"{DEFAULT_API_BASE}/files/{urllib.parse.quote(file_id, safe='')}/copy?{urllib.parse.urlencode(params)}"
        body = json.dumps({"name": dst_name, "parents": [dst_parent_id]}).encode("utf-8")
        _, _, data = self._api_call("POST", url, headers={"Content-Type": "application/json"}, body=body)
        return self._entry_from_json(json.loads(data.decode("utf-8")))

    def move_remote_entry(self, entry: DriveEntry, dst_parent_id: str, dst_name: str) -> DriveEntry:
        params = self._base_query_params()
        params["fields"] = "id,name,mimeType,size,modifiedTime,md5Checksum,parents"
        old_parents = [p for p in entry.parents if p != dst_parent_id]
        if dst_parent_id not in entry.parents:
            params["addParents"] = dst_parent_id
        if old_parents:
            params["removeParents"] = ",".join(old_parents)
        url = f"{DEFAULT_API_BASE}/files/{urllib.parse.quote(entry.id, safe='')}?{urllib.parse.urlencode(params)}"
        body = json.dumps({"name": dst_name}).encode("utf-8")
        _, _, data = self._api_call("PATCH", url, headers={"Content-Type": "application/json"}, body=body)
        return self._entry_from_json(json.loads(data.decode("utf-8")))

    # --- Downloads ---

    def _download_url(self, file_id: str) -> str:
        params = self._base_query_params()
        params["alt"] = "media"
        return f"{DEFAULT_API_BASE}/files/{urllib.parse.quote(file_id, safe='')}?{urllib.parse.urlencode(params)}"

    def stream_to_stdout(self, entry: DriveEntry) -> None:
        url = self._download_url(entry.id)
        offset = 0
        out = sys.stdout.buffer
        refreshed_on_401 = False
        tok = self.auth.get_token()
        last_err: Optional[Exception] = None
        attempt = 0
        while attempt < self.retries:
            hdrs = {"Authorization": f"Bearer {tok}"}
            if offset > 0:
                hdrs["Range"] = f"bytes={offset}-"
            resp = None
            key = None
            try:
                resp, key = self.http_pool.open_stream("GET", url, headers=hdrs, timeout=self.timeout)
                if resp.status == 401 and not refreshed_on_401:
                    resp.read(4096)
                    self.http_pool.discard(key)
                    refreshed_on_401 = True
                    tok = self.auth.get_token(force_refresh_from=tok)
                    continue
                if offset > 0 and resp.status == 200:
                    resp.read(4096)
                    self.http_pool.discard(key)
                    raise DriveError(f"stream download {entry.name}: server ignored Range header on resume (HTTP 200)", status=200)
                if resp.status not in (200, 206):
                    err_data = resp.read(4096)
                    self.http_pool.discard(key)
                    msg, reason, retryable = _parse_api_error(resp.status, err_data)
                    if retryable and attempt + 1 < self.retries:
                        attempt += 1
                        time.sleep(min(30.0, (2 ** (attempt - 1)) * 0.5 + random.uniform(0, 0.5)))
                        continue
                    raise DriveError(f"download failed HTTP {resp.status}: {msg}", status=resp.status, reason=reason)
                while True:
                    chunk = resp.read(STREAM_BUF)
                    if not chunk:
                        break
                    out.write(chunk)
                    offset += len(chunk)
                out.flush()
                if resp.will_close or not resp.isclosed():
                    self.http_pool.discard(key)
                if entry.size > 0 and offset < entry.size:
                    raise DriveError(f"short stream read for {entry.name}: got {offset}/{entry.size}", retryable=True)
                return
            except DriveError as e:
                if key is not None:
                    self.http_pool.discard(key)
                if not e.retryable:
                    raise
                last_err = e
                attempt += 1
                if attempt < self.retries:
                    time.sleep(min(30.0, (2 ** (attempt - 1)) * 0.5 + random.uniform(0, 0.5)))
                    continue
                raise
            except (OSError, http.client.HTTPException, socket.timeout) as e:
                if key is not None:
                    self.http_pool.discard(key)
                last_err = e
                attempt += 1
                if attempt < self.retries:
                    time.sleep(min(30.0, (2 ** (attempt - 1)) * 0.5 + random.uniform(0, 0.5)))
                    continue
                raise DriveError(f"stream download failed: {e}", retryable=True) from e
        raise DriveError(f"stream download {entry.name} failed after retries: {last_err}", retryable=True)

    def download_file(self, entry: DriveEntry, dst_path: str) -> None:
        parent = os.path.dirname(os.path.abspath(dst_path))
        os.makedirs(parent, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".colab_dl_", suffix=".partial", dir=parent)
        try:
            if entry.size >= self.multi_thread_cutoff and self.multi_thread_streams > 1:
                with self._large_dl_sem:
                    self._download_multistream(entry, fd)
                os.close(fd)
                fd = -1
                actual_size = os.path.getsize(tmp_path)
                if actual_size != entry.size:
                    raise DriveError(
                        f"multi-stream download size mismatch for {entry.name}: got {actual_size}, expected {entry.size}",
                        retryable=True,
                    )
                if entry.md5:
                    got_md5 = md5_file(tmp_path)
                    if got_md5.lower() != entry.md5.lower():
                        raise DriveError(
                            f"MD5 mismatch after multi-stream download for {entry.name}: got {got_md5}, want {entry.md5}",
                            retryable=True,
                        )
            else:
                os.close(fd)
                fd = -1
                self._download_single(entry, tmp_path)

            if entry.mtime > 0:
                try:
                    os.utime(tmp_path, (entry.mtime, entry.mtime))
                except OSError:
                    pass
            try:
                os.chmod(tmp_path, DEFAULT_FILE_MODE)
            except OSError:
                pass
            os.replace(tmp_path, dst_path)
            self.stats.inc_files()
        except Exception:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def _download_single(self, entry: DriveEntry, tmp_path: str) -> None:
        url = self._download_url(entry.id)
        refreshed_on_401 = False
        tok = self.auth.get_token()
        last_err: Optional[Exception] = None
        attempt = 0
        while attempt < self.retries:
            hdrs = {"Authorization": f"Bearer {tok}"}
            key = None
            bytes_this_try = 0
            try:
                resp, key = self.http_pool.open_stream("GET", url, headers=hdrs, timeout=self.timeout)
                if resp.status == 401 and not refreshed_on_401:
                    resp.read(4096)
                    self.http_pool.discard(key)
                    refreshed_on_401 = True
                    tok = self.auth.get_token(force_refresh_from=tok)
                    continue
                if resp.status != 200:
                    err_data = resp.read(4096)
                    self.http_pool.discard(key)
                    msg, reason, retryable = _parse_api_error(resp.status, err_data)
                    if retryable and attempt + 1 < self.retries:
                        attempt += 1
                        time.sleep(min(30.0, (2 ** (attempt - 1)) * 0.5 + random.uniform(0, 0.5)))
                        continue
                    raise DriveError(f"download {entry.name} HTTP {resp.status}: {msg}", status=resp.status, reason=reason)
                h = hashlib.md5()
                with open(tmp_path, "wb") as f:
                    while True:
                        buf = resp.read(STREAM_BUF)
                        if not buf:
                            break
                        f.write(buf)
                        h.update(buf)
                        bytes_this_try += len(buf)
                        self.stats.add_bytes(len(buf))
                if resp.will_close or not resp.isclosed():
                    self.http_pool.discard(key)
                if entry.size > 0 and bytes_this_try != entry.size:
                    raise DriveError(f"short read for {entry.name}: got {bytes_this_try}, expected {entry.size}", retryable=True)
                if entry.md5 and h.hexdigest().lower() != entry.md5.lower():
                    raise DriveError(f"MD5 mismatch for {entry.name}: got {h.hexdigest()}, want {entry.md5}", retryable=True)
                return
            except DriveError as e:
                if key is not None:
                    self.http_pool.discard(key)
                if not e.retryable:
                    raise
                last_err = e
                attempt += 1
                if attempt < self.retries:
                    time.sleep(min(30.0, (2 ** (attempt - 1)) * 0.5 + random.uniform(0, 0.5)))
                    continue
                raise
            except (OSError, http.client.HTTPException, socket.timeout) as e:
                if key is not None:
                    self.http_pool.discard(key)
                last_err = e
                attempt += 1
                if attempt < self.retries:
                    time.sleep(min(30.0, (2 ** (attempt - 1)) * 0.5 + random.uniform(0, 0.5)))
                    continue
                raise DriveError(f"download {entry.name} failed: {e}", retryable=True) from e
        raise DriveError(f"download {entry.name} failed after retries: {last_err}", retryable=True)

    def _download_multistream(self, entry: DriveEntry, fd: int) -> None:
        size = entry.size
        os.ftruncate(fd, size)
        url = self._download_url(entry.id)
        slice_sz = DOWNLOAD_SLICE_SIZE
        # Ensure at least multi_thread_streams slices when size allows, while keeping slices >= 4 MiB.
        if size // slice_sz < self.multi_thread_streams:
            slice_sz = max(4 * 1024 * 1024, (size + self.multi_thread_streams - 1) // self.multi_thread_streams)
        q: queue.Queue[Tuple[int, int]] = queue.Queue()
        pos = 0
        while pos < size:
            end = min(size - 1, pos + slice_sz - 1)
            q.put((pos, end))
            pos = end + 1

        err_box: List[Exception] = []
        err_lock = threading.Lock()
        cancel_ev = threading.Event()
        written_total = 0
        written_lock = threading.Lock()

        def worker() -> None:
            nonlocal written_total
            while not cancel_ev.is_set():
                try:
                    start, end = q.get_nowait()
                except queue.Empty:
                    return
                expected = end - start + 1
                try:
                    completed = self._download_range(url, entry.name, fd, start, end, cancel_ev)
                    if completed:
                        with written_lock:
                            written_total += expected
                except Exception as e:
                    with err_lock:
                        err_box.append(e)
                    cancel_ev.set()
                    return

        workers = min(self.multi_thread_streams, q.qsize())
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(worker) for _ in range(workers)]
            for fut in futs:
                fut.result()

        if err_box:
            raise err_box[0]
        if written_total != size:
            raise DriveError(f"incomplete multi-stream download for {entry.name}: {written_total}/{size} bytes", retryable=True)

    def _download_range(self, url: str, name: str, fd: int, start: int, end: int, cancel_ev: threading.Event) -> bool:
        expected = end - start + 1
        refreshed_on_401 = False
        tok = self.auth.get_token()
        last_err: Optional[Exception] = None
        attempt = 0
        while attempt < self.retries:
            if cancel_ev.is_set():
                return False
            hdrs = {"Authorization": f"Bearer {tok}", "Range": f"bytes={start}-{end}"}
            key = None
            try:
                resp, key = self.http_pool.open_stream("GET", url, headers=hdrs, timeout=self.timeout)
                if resp.status == 401 and not refreshed_on_401:
                    resp.read(4096)
                    self.http_pool.discard(key)
                    refreshed_on_401 = True
                    tok = self.auth.get_token(force_refresh_from=tok)
                    continue
                valid_full_200 = False
                if resp.status == 200 and start == 0:
                    cl_hdr = resp.getheader("Content-Length")
                    try:
                        if cl_hdr is not None and int(cl_hdr) == expected:
                            valid_full_200 = True
                    except ValueError:
                        valid_full_200 = False
                if resp.status != 206 and not valid_full_200:
                    err_data = resp.read(4096)
                    self.http_pool.discard(key)
                    if resp.status == 200:
                        raise DriveError(
                            f"range download {name} [{start}-{end}] server ignored Range header "
                            f"(HTTP 200, Content-Length={resp.getheader('Content-Length')!r}, expected {expected})",
                            status=200,
                        )
                    msg, reason, retryable = _parse_api_error(resp.status, err_data)
                    if retryable and attempt + 1 < self.retries:
                        attempt += 1
                        time.sleep(min(30.0, (2 ** (attempt - 1)) * 0.5 + random.uniform(0, 0.5)))
                        continue
                    raise DriveError(f"range download {name} [{start}-{end}] HTTP {resp.status}: {msg}", status=resp.status, reason=reason)
                cur = start
                got = 0
                while got < expected:
                    if cancel_ev.is_set():
                        self.http_pool.discard(key)
                        return False
                    buf = resp.read(min(STREAM_BUF, expected - got))
                    if not buf:
                        break
                    # Handle partial pwrite on Linux/macOS cleanly
                    view = memoryview(buf)
                    off = 0
                    while off < len(view):
                        n = os.pwrite(fd, view[off:], cur + off)
                        off += n
                    cur += len(buf)
                    got += len(buf)
                    self.stats.add_bytes(len(buf))
                if resp.will_close or not resp.isclosed() or got != expected:
                    self.http_pool.discard(key)
                if got != expected:
                    raise DriveError(f"short range read for {name} [{start}-{end}]: got {got}/{expected}", retryable=True)
                return True
            except DriveError as e:
                if key is not None:
                    self.http_pool.discard(key)
                if not e.retryable:
                    raise
                last_err = e
                attempt += 1
                if attempt < self.retries:
                    time.sleep(min(30.0, (2 ** (attempt - 1)) * 0.5 + random.uniform(0, 0.5)))
                    continue
                raise
            except (OSError, http.client.HTTPException, socket.timeout) as e:
                if key is not None:
                    self.http_pool.discard(key)
                last_err = e
                attempt += 1
                if attempt < self.retries:
                    time.sleep(min(30.0, (2 ** (attempt - 1)) * 0.5 + random.uniform(0, 0.5)))
                    continue
                raise DriveError(f"range download {name} [{start}-{end}] failed: {e}", retryable=True) from e
        raise DriveError(f"range download {name} [{start}-{end}] failed after retries: {last_err}", retryable=True)

    # --- Uploads ---

    def upload_file(
        self,
        local_path: str,
        parent_id: str,
        remote_name: str,
        existing_id: Optional[str] = None,
    ) -> DriveEntry:
        st = os.stat(local_path)
        size = st.st_size
        mtime = st.st_mtime
        if size <= MULTIPART_CUTOFF:
            with open(local_path, "rb") as f:
                data = f.read()
            entry = self._upload_small_bytes(data, parent_id, remote_name, mtime=mtime, existing_id=existing_id)
            self.stats.add_bytes(len(data))
            self.stats.inc_files()
            return entry
        entry = self._upload_resumable(local_path, size, mtime, parent_id, remote_name, existing_id=existing_id)
        self.stats.inc_files()
        return entry

    def upload_stream(
        self,
        stream,
        parent_id: str,
        remote_name: str,
        existing_id: Optional[str] = None,
    ) -> DriveEntry:
        """Stream from an arbitrary binary file-like object without buffering multi-GB payloads in RAM."""
        chunks: List[bytes] = []
        buffered = 0
        spilled = False
        tmp_path: Optional[str] = None
        tmp_f = None
        try:
            while True:
                buf = stream.read(STREAM_BUF)
                if not buf:
                    break
                if not spilled:
                    if buffered + len(buf) <= MULTIPART_CUTOFF:
                        chunks.append(buf)
                        buffered += len(buf)
                        continue
                    fd, tmp_path = tempfile.mkstemp(prefix=".colab_rcat_", suffix=".partial")
                    tmp_f = os.fdopen(fd, "wb")
                    for c in chunks:
                        tmp_f.write(c)
                    chunks.clear()
                    spilled = True
                assert tmp_f is not None
                tmp_f.write(buf)
            if not spilled:
                data = b"".join(chunks)
                entry = self._upload_small_bytes(data, parent_id, remote_name, mtime=time.time(), existing_id=existing_id)
                self.stats.add_bytes(len(data))
                self.stats.inc_files()
                return entry
            assert tmp_f is not None and tmp_path is not None
            tmp_f.close()
            tmp_f = None
            return self.upload_file(tmp_path, parent_id, remote_name, existing_id=existing_id)
        finally:
            if tmp_f is not None:
                try:
                    tmp_f.close()
                except OSError:
                    pass
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def _upload_small_bytes(
        self,
        data: bytes,
        parent_id: str,
        remote_name: str,
        mtime: float,
        existing_id: Optional[str] = None,
    ) -> DriveEntry:
        meta: Dict[str, object] = {"name": remote_name, "modifiedTime": format_rfc3339(mtime)}
        if not existing_id:
            meta["parents"] = [parent_id]
        boundary = f"colabrunner_{random.getrandbits(64):016x}"
        parts = [
            f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n".encode("utf-8"),
            json.dumps(meta).encode("utf-8"),
            f"\r\n--{boundary}\r\nContent-Type: application/octet-stream\r\n\r\n".encode("utf-8"),
            data,
            f"\r\n--{boundary}--\r\n".encode("utf-8"),
        ]
        body = b"".join(parts)
        params = self._base_query_params()
        params["uploadType"] = "multipart"
        params["fields"] = "id,name,mimeType,size,modifiedTime,md5Checksum,parents"
        if existing_id:
            method = "PATCH"
            url = f"{DEFAULT_UPLOAD_BASE}/files/{urllib.parse.quote(existing_id, safe='')}?{urllib.parse.urlencode(params)}"
        else:
            method = "POST"
            url = f"{DEFAULT_UPLOAD_BASE}/files?{urllib.parse.urlencode(params)}"
        _, _, resp_data = self._api_call(
            method,
            url,
            headers={
                "Content-Type": f"multipart/related; boundary={boundary}",
                "Content-Length": str(len(body)),
            },
            body=body,
        )
        entry = self._entry_from_json(json.loads(resp_data.decode("utf-8")))
        if entry.size and entry.size != len(data):
            raise DriveError(
                f"upload size mismatch for {remote_name}: remote={entry.size}, local={len(data)}",
                retryable=True,
            )
        if entry.md5:
            want_md5 = hashlib.md5(data).hexdigest()
            if entry.md5.lower() != want_md5.lower():
                raise DriveError(
                    f"upload MD5 mismatch for {remote_name}: remote={entry.md5}, local={want_md5}",
                    retryable=True,
                )
        return entry

    def _init_resumable_session(
        self,
        parent_id: str,
        remote_name: str,
        size: int,
        mtime: float,
        existing_id: Optional[str],
    ) -> str:
        meta: Dict[str, object] = {"name": remote_name, "modifiedTime": format_rfc3339(mtime)}
        if not existing_id:
            meta["parents"] = [parent_id]
        params = self._base_query_params()
        params["uploadType"] = "resumable"
        params["fields"] = "id,name,mimeType,size,modifiedTime,md5Checksum,parents"
        if existing_id:
            method = "PATCH"
            url = f"{DEFAULT_UPLOAD_BASE}/files/{urllib.parse.quote(existing_id, safe='')}?{urllib.parse.urlencode(params)}"
        else:
            method = "POST"
            url = f"{DEFAULT_UPLOAD_BASE}/files?{urllib.parse.urlencode(params)}"
        body = json.dumps(meta).encode("utf-8")
        _, resp_hdrs, _ = self._api_call(
            method,
            url,
            headers={
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Type": "application/octet-stream",
                "X-Upload-Content-Length": str(size),
            },
            body=body,
        )
        loc = resp_hdrs.get("location")
        if not loc:
            raise DriveError(f"resumable upload init for {remote_name} did not return Location header")
        return loc

    def _query_resumable_offset(
        self, session_uri: str, total_size: int, tok: str
    ) -> Tuple[Optional[int], Optional[DriveEntry], str]:
        """Query server for committed byte offset on a resumable upload URI.

        Returns (next_offset, None, tok) on 308, (None, DriveEntry, tok) if already completed (200/201),
        or (None, None, tok) if session expired (404/410). Automatically refreshes token once on 401.
        """
        refreshed = False
        while True:
            status, resp_hdrs, data = self.http_pool.request(
                "PUT",
                session_uri,
                headers={
                    "Authorization": f"Bearer {tok}",
                    "Content-Length": "0",
                    "Content-Range": f"bytes */{total_size}",
                },
                body=b"",
                timeout=30.0,
            )
            if status == 401 and not refreshed:
                refreshed = True
                tok = self.auth.get_token(force_refresh_from=tok)
                continue
            if status in (200, 201):
                entry = self._entry_from_json(json.loads(data.decode("utf-8")))
                return None, entry, tok
            if status == 308:
                rng = resp_hdrs.get("range", "")
                m = re.match(r"bytes=0-(\d+)", rng.strip())
                return (int(m.group(1)) + 1) if m else 0, None, tok
            if status in (404, 410):
                return None, None, tok
            raise DriveError(
                f"resumable status check HTTP {status}",
                status=status,
                retryable=(status in (429, 500, 502, 503, 504)),
            )

    def _verify_uploaded_entry(self, entry: DriveEntry, expected_size: int, remote_name: str) -> DriveEntry:
        if entry.size and entry.size != expected_size:
            raise DriveError(
                f"resumable upload size mismatch for {remote_name}: remote={entry.size}, local={expected_size}",
                retryable=True,
            )
        return entry

    def _upload_resumable(
        self,
        local_path: str,
        size: int,
        mtime: float,
        parent_id: str,
        remote_name: str,
        existing_id: Optional[str] = None,
    ) -> DriveEntry:
        for session_restart in range(3):
            if size <= MULTIPART_CUTOFF:
                with open(local_path, "rb") as sf:
                    data = sf.read()
                entry = self._upload_small_bytes(data, parent_id, remote_name, mtime=mtime, existing_id=existing_id)
                self.stats.add_bytes(len(data))
                return entry
            session_uri = self._init_resumable_session(parent_id, remote_name, size, mtime, existing_id)
            offset = 0
            max_reported = 0
            rollbacks = 0
            tok = self.auth.get_token()
            need_restart = False
            with open(local_path, "rb") as f:
                while offset < size:
                    chunk_done = False
                    refreshed_on_401 = False
                    attempt = 0
                    while attempt < self.retries:
                        chunk_len = min(self.chunk_size, size - offset)
                        # Non-final chunks MUST be a multiple of 256 KiB per Google Drive API spec.
                        if offset + chunk_len < size:
                            chunk_len = max(CHUNK_ALIGN, (chunk_len // CHUNK_ALIGN) * CHUNK_ALIGN)
                        end = offset + chunk_len - 1
                        key = None
                        try:
                            f.seek(offset)
                            conn, path, key = self.http_pool.acquire(session_uri, timeout=self.timeout)
                            conn.putrequest("PUT", path)
                            conn.putheader("Authorization", f"Bearer {tok}")
                            conn.putheader("Content-Type", "application/octet-stream")
                            conn.putheader("Content-Length", str(chunk_len))
                            conn.putheader("Content-Range", f"bytes {offset}-{end}/{size}")
                            conn.putheader("Connection", "keep-alive")
                            conn.endheaders()

                            remaining = chunk_len
                            while remaining > 0:
                                buf = f.read(min(STREAM_BUF, remaining))
                                if not buf:
                                    # File shrank concurrently while uploading; re-stat & restart
                                    self.http_pool.discard(key)
                                    st = os.stat(local_path)
                                    size = st.st_size
                                    mtime = st.st_mtime
                                    need_restart = True
                                    break
                                conn.send(buf)
                                remaining -= len(buf)
                                new_end = offset + (chunk_len - remaining)
                                if new_end > max_reported:
                                    self.stats.add_bytes(new_end - max_reported)
                                    max_reported = new_end
                            if need_restart:
                                break

                            resp = conn.getresponse()
                            resp_data = resp.read(65536)
                            resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
                            if (
                                resp.will_close
                                or not resp.isclosed()
                                or resp_hdrs.get("connection", "").lower() == "close"
                                or resp.status not in (200, 201, 308)
                            ):
                                self.http_pool.discard(key)

                            if resp.status in (200, 201):
                                entry = self._entry_from_json(json.loads(resp_data.decode("utf-8")))
                                return self._verify_uploaded_entry(entry, size, remote_name)
                            if resp.status == 308:
                                rng = resp_hdrs.get("range", "")
                                m = re.match(r"bytes=0-(\d+)", rng.strip())
                                # Per Drive resumable spec, 308 without Range header means 0 bytes committed.
                                new_offset = (int(m.group(1)) + 1) if m else 0
                                if new_offset > offset:
                                    offset = new_offset
                                    chunk_done = True
                                    break
                                # Server did not advance past current offset (e.g. missing Range or rollback).
                                offset = new_offset
                                rollbacks += 1
                                attempt += 1
                                if rollbacks > self.retries * 2 or attempt >= self.retries:
                                    raise DriveError(
                                        f"resumable upload {remote_name} made no progress at offset {offset} (HTTP 308)",
                                        status=308,
                                        retryable=True,
                                    )
                                time.sleep(min(30.0, (2 ** (attempt - 1)) * 0.5 + random.uniform(0, 0.5)))
                                continue
                            if resp.status == 401 and not refreshed_on_401:
                                refreshed_on_401 = True
                                tok = self.auth.get_token(force_refresh_from=tok)
                                continue
                            if resp.status in (404, 410):
                                need_restart = True
                                break
                            msg, reason, retryable = _parse_api_error(resp.status, resp_data)
                            if retryable and attempt + 1 < self.retries:
                                attempt += 1
                                time.sleep(min(30.0, (2 ** (attempt - 1)) * 0.5 + random.uniform(0, 0.5)))
                                try:
                                    q_off, done_entry, tok = self._query_resumable_offset(session_uri, size, tok)
                                except Exception:
                                    continue
                                if done_entry is not None:
                                    return self._verify_uploaded_entry(done_entry, size, remote_name)
                                if q_off is None:
                                    need_restart = True
                                    break
                                if q_off > offset:
                                    offset = q_off
                                    chunk_done = True
                                    break
                                offset = q_off
                                continue
                            raise DriveError(f"resumable upload {remote_name} HTTP {resp.status}: {msg}", status=resp.status, reason=reason)
                        except (OSError, http.client.HTTPException, socket.timeout) as e:
                            if key is not None:
                                self.http_pool.discard(key)
                            if attempt + 1 < self.retries:
                                attempt += 1
                                time.sleep(min(30.0, (2 ** (attempt - 1)) * 0.5 + random.uniform(0, 0.5)))
                                try:
                                    q_off, done_entry, tok = self._query_resumable_offset(session_uri, size, tok)
                                except Exception:
                                    continue
                                if done_entry is not None:
                                    return self._verify_uploaded_entry(done_entry, size, remote_name)
                                if q_off is None:
                                    need_restart = True
                                    break
                                if q_off > offset:
                                    offset = q_off
                                    chunk_done = True
                                    break
                                offset = q_off
                                continue
                            raise DriveError(f"resumable upload {remote_name} failed: {e}", retryable=True) from e
                    if need_restart:
                        break
                    if not chunk_done:
                        raise DriveError(f"resumable upload {remote_name} did not advance past offset {offset}")
                if not need_restart and offset >= size:
                    # Handle servers that returned 308 up to final byte instead of 200/201.
                    try:
                        _, done_entry, tok = self._query_resumable_offset(session_uri, size, tok)
                        if done_entry is not None:
                            return self._verify_uploaded_entry(done_entry, size, remote_name)
                    except Exception:
                        pass
                    need_restart = True
            if need_restart and session_restart < 2:
                st = os.stat(local_path)
                size = st.st_size
                mtime = st.st_mtime
                continue
        raise DriveError(f"resumable upload {remote_name} exceeded restart attempts")


# ---------------------------------------------------------------------------
# High-level operations (lsf, cat, rcat, copyto, copy, sync, move)
# ---------------------------------------------------------------------------

def _needs_download(remote_entry: DriveEntry, local_path: str, opts: dict) -> bool:
    if opts["ignore_times"] or not os.path.isfile(local_path):
        return True
    st = os.stat(local_path)
    if st.st_size != remote_entry.size:
        return True
    if opts["size_only"]:
        return False
    if opts["checksum"] and remote_entry.md5:
        return md5_file(local_path).lower() != remote_entry.md5.lower()
    if remote_entry.mtime > 0 and abs(st.st_mtime - remote_entry.mtime) <= MTIME_TOLERANCE_SEC:
        return False
    if remote_entry.md5 and remote_entry.size <= MD5_VERIFY_CUTOFF:
        return md5_file(local_path).lower() != remote_entry.md5.lower()
    return True


def _needs_upload(local_path: str, remote_entry: Optional[DriveEntry], opts: dict) -> bool:
    if remote_entry is None or opts["ignore_times"]:
        return True
    st = os.stat(local_path)
    if st.st_size != remote_entry.size:
        return True
    if opts["size_only"]:
        return False
    if opts["checksum"] and remote_entry.md5:
        return md5_file(local_path).lower() != remote_entry.md5.lower()
    if remote_entry.mtime > 0 and abs(st.st_mtime - remote_entry.mtime) <= MTIME_TOLERANCE_SEC:
        return False
    if remote_entry.md5 and st.st_size <= MD5_VERIFY_CUTOFF:
        return md5_file(local_path).lower() != remote_entry.md5.lower()
    return True


def _walk_local_files(
    src_dir: str,
    matcher: FilterMatcher,
    copy_links: bool = False,
) -> Tuple[Dict[str, str], List[str]]:
    """Walk a local directory returning (files_by_rel_path, walk_errors).

    Skips symlinks by default (matching rclone's default) unless copy_links=True (-L/--copy-links).
    Records any os.walk OSErrors in walk_errors so sync can refuse deletions on partial reads.
    """
    files: Dict[str, str] = {}
    walk_errors: List[str] = []
    root = os.path.abspath(src_dir)
    visited_dirs: set = set()
    if copy_links:
        try:
            st = os.stat(root)
            visited_dirs.add((st.st_dev, st.st_ino))
        except OSError as e:
            walk_errors.append(f"{root}: {e}")

    def on_err(e: OSError) -> None:
        fname = getattr(e, "filename", None) or src_dir
        walk_errors.append(f"{fname}: {e}")

    for cur_root, dirnames, filenames in os.walk(root, followlinks=copy_links, onerror=on_err):
        rel_dir = os.path.relpath(cur_root, root)
        if rel_dir == ".":
            rel_dir = ""
        else:
            rel_dir = rel_dir.replace(os.sep, "/")
        # Prune excluded subdirectories (and symlinked dirs unless copy_links=True) in-place
        kept_dirs = []
        for d in dirnames:
            sub_full = os.path.join(cur_root, d)
            sub_rel = f"{rel_dir}/{d}" if rel_dir else d
            if matcher.is_dir_excluded(sub_rel):
                continue
            if os.path.islink(sub_full):
                if not copy_links:
                    continue
                try:
                    st = os.stat(sub_full)
                except OSError:
                    continue
                key = (st.st_dev, st.st_ino)
                if key in visited_dirs:
                    continue
                visited_dirs.add(key)
            kept_dirs.append(d)
        dirnames[:] = kept_dirs
        for fn in filenames:
            full = os.path.join(cur_root, fn)
            if os.path.islink(full):
                if not copy_links:
                    continue
                if not os.path.exists(full):
                    continue
            if not os.path.isfile(full):
                continue
            rel = f"{rel_dir}/{fn}" if rel_dir else fn
            if matcher.match_file(rel):
                files[rel] = full
    return files, walk_errors


def _make_client(remote_name: str, opts: dict, stats: StatsTracker) -> DriveClient:
    cfg_path = resolve_default_config_path(opts["config"])
    pool = _PooledHTTP(connect_timeout=opts["contimeout"], read_timeout=opts["timeout"])
    auth = DriveAuth(cfg_path, remote_name, pool)
    retries = max(1, opts["retries"] + opts["low_level_retries"])
    return DriveClient(
        auth=auth,
        http_pool=pool,
        retries=retries,
        chunk_size=opts["drive_chunk_size"],
        multi_thread_streams=opts["multi_thread_streams"],
        multi_thread_cutoff=opts["multi_thread_cutoff"],
        timeout=opts["timeout"],
        stats=stats,
    )


def cmd_lsf(args: List[str], opts: dict, matcher: FilterMatcher) -> int:
    if len(args) != 1:
        print("usage: colab-runner-drive lsf <remote:path>", file=sys.stderr)
        return EXIT_ERROR
    target = args[0]
    if not is_remote_path(target):
        # Local path fallback
        p = Path(target)
        if not p.exists():
            return EXIT_NOT_FOUND
        if p.is_file():
            print(p.name)
            return EXIT_OK
        for item in sorted(p.iterdir()):
            if item.is_dir():
                if not opts["files_only"]:
                    print(item.name + "/")
            else:
                if not opts["dirs_only"]:
                    print(item.name)
        return EXIT_OK

    rname, rpath = split_remote(target)
    client = _make_client(rname, opts, StatsTracker())
    entry = client.resolve_path(rpath)
    if entry is None:
        return EXIT_NOT_FOUND
    if not entry.is_dir:
        if not opts["dirs_only"]:
            print(entry.name)
        return EXIT_OK

    max_depth = None if opts["recursive"] else opts["max_depth"]
    if max_depth is None or max_depth > 1:
        files_map, dirs_map = client.walk_remote_tree(entry.id, checkers=opts["checkers"], matcher=matcher, max_depth=max_depth)
        lines: List[str] = []
        if not opts["files_only"]:
            lines.extend(d + "/" for d in dirs_map.keys())
        if not opts["dirs_only"]:
            lines.extend(files_map.keys())
        for ln in sorted(lines):
            print(ln)
    else:
        children = client.list_children(entry.id)
        lines = []
        for c in children:
            if c.is_dir:
                if not opts["files_only"] and not matcher.is_dir_excluded(c.name):
                    lines.append(c.name + "/")
            else:
                if c.mime_type.startswith(GOOGLE_APPS_PREFIX):
                    continue
                if not opts["dirs_only"] and matcher.match_file(c.name):
                    lines.append(c.name)
        for ln in sorted(lines):
            print(ln)
    return EXIT_OK


def cmd_cat(args: List[str], opts: dict) -> int:
    if len(args) != 1:
        print("usage: colab-runner-drive cat <remote:path>", file=sys.stderr)
        return EXIT_ERROR
    target = args[0]
    if not is_remote_path(target):
        if not os.path.isfile(target):
            return EXIT_NOT_FOUND
        with open(target, "rb") as f:
            shutil.copyfileobj(f, sys.stdout.buffer)
        return EXIT_OK
    rname, rpath = split_remote(target)
    client = _make_client(rname, opts, StatsTracker())
    entry = client.resolve_path(rpath)
    if entry is None:
        print(f"error: remote file not found: {target}", file=sys.stderr)
        return EXIT_NOT_FOUND
    if entry.is_dir:
        print(f"error: remote path is a directory: {target}", file=sys.stderr)
        return EXIT_ERROR
    client.stream_to_stdout(entry)
    return EXIT_OK


def cmd_rcat(args: List[str], opts: dict) -> int:
    if len(args) != 1:
        print("usage: colab-runner-drive rcat <remote:path>", file=sys.stderr)
        return EXIT_ERROR
    target = args[0]
    if not is_remote_path(target):
        parent = os.path.dirname(os.path.abspath(target))
        if parent:
            os.makedirs(parent, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".colab_rcat_", suffix=".partial", dir=parent or ".")
        try:
            with os.fdopen(fd, "wb") as f:
                shutil.copyfileobj(sys.stdin.buffer, f, STREAM_BUF)
            try:
                os.chmod(tmp, DEFAULT_FILE_MODE)
            except OSError:
                pass
            os.replace(tmp, target)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        return EXIT_OK
    rname, rpath = split_remote(target)
    if not rpath:
        print("error: rcat requires a file path on the remote", file=sys.stderr)
        return EXIT_ERROR
    client = _make_client(rname, opts, StatsTracker())
    parts = rpath.split("/")
    parent_rel = "/".join(parts[:-1])
    fname = parts[-1]
    parent_id = client.ensure_dir(parent_rel)
    existing = client.find_child(parent_id, fname, prefer_folder=False)
    existing_id = existing.id if (existing and not existing.is_dir) else None
    client.upload_stream(sys.stdin.buffer, parent_id, fname, existing_id=existing_id)
    return EXIT_OK


def cmd_copyto(args: List[str], opts: dict, move: bool = False) -> int:
    if len(args) != 2:
        print("usage: colab-runner-drive copyto <src> <dst>", file=sys.stderr)
        return EXIT_ERROR
    src, dst = args[0], args[1]
    src_rem = is_remote_path(src)
    dst_rem = is_remote_path(dst)
    stats = StatsTracker(interval_sec=opts["stats_sec"], verbose=opts["verbose"], one_line=opts["stats_one_line"])
    stats.start()
    try:
        if src_rem and not dst_rem:
            rname, rpath = split_remote(src)
            client = _make_client(rname, opts, stats)
            entry = client.resolve_path(rpath)
            if entry is None:
                print(f"error: source not found: {src}", file=sys.stderr)
                return EXIT_NOT_FOUND
            if entry.is_dir:
                print(f"error: copyto source is a directory (use copy): {src}", file=sys.stderr)
                return EXIT_ERROR
            stats.set_totals(entry.size, 1)
            if _needs_download(entry, dst, opts):
                client.download_file(entry, dst)
                if opts["verbose"]:
                    log_info(f"{entry.name}: Copied (new)")
            if move:
                client.trash_file(entry.id)
        elif not src_rem and dst_rem:
            if not os.path.isfile(src):
                print(f"error: local file not found: {src}", file=sys.stderr)
                return EXIT_NOT_FOUND
            rname, rpath = split_remote(dst)
            if not rpath:
                print("error: copyto destination requires a filename", file=sys.stderr)
                return EXIT_ERROR
            client = _make_client(rname, opts, stats)
            parts = rpath.split("/")
            parent_id = client.ensure_dir("/".join(parts[:-1]))
            fname = parts[-1]
            existing = client.find_child(parent_id, fname, prefer_folder=False)
            if existing and existing.is_dir:
                print(f"error: destination is a directory: {dst}", file=sys.stderr)
                return EXIT_ERROR
            fsize = os.path.getsize(src)
            stats.set_totals(fsize, 1)
            if _needs_upload(src, existing, opts):
                client.upload_file(src, parent_id, fname, existing_id=existing.id if existing else None)
                if opts["verbose"]:
                    log_info(f"{fname}: Copied (new)")
            if move:
                os.unlink(src)
        elif src_rem and dst_rem:
            sr_name, sr_path = split_remote(src)
            dr_name, dr_path = split_remote(dst)
            if not dr_path:
                print("error: destination requires a filename", file=sys.stderr)
                return EXIT_ERROR
            s_client = _make_client(sr_name, opts, stats)
            src_entry = s_client.resolve_path(sr_path)
            if src_entry is None:
                print(f"error: source not found: {src}", file=sys.stderr)
                return EXIT_NOT_FOUND
            if src_entry.is_dir:
                print(f"error: copyto source is a directory: {src}", file=sys.stderr)
                return EXIT_ERROR
            d_parts = dr_path.split("/")
            d_parent_rel = "/".join(d_parts[:-1])
            d_name = d_parts[-1]
            if sr_name == dr_name:
                d_parent_id = s_client.ensure_dir(d_parent_rel)
                existing = s_client.find_child(d_parent_id, d_name, prefer_folder=False)
                if move:
                    if existing and existing.id == src_entry.id:
                        pass
                    else:
                        moved = s_client.move_remote_entry(src_entry, d_parent_id, d_name)
                        if existing and not existing.is_dir and existing.id != moved.id:
                            s_client.trash_file(existing.id)
                else:
                    if existing and existing.id == src_entry.id:
                        pass
                    else:
                        new_entry = s_client.copy_remote_file(src_entry.id, d_parent_id, d_name)
                        if existing and not existing.is_dir and existing.id != new_entry.id:
                            s_client.trash_file(existing.id)
            else:
                d_client = _make_client(dr_name, opts, stats)
                with tempfile.NamedTemporaryFile(prefix=".colab_xrem_", delete=False) as tf:
                    tmp_path = tf.name
                try:
                    s_client.download_file(src_entry, tmp_path)
                    d_parent_id = d_client.ensure_dir(d_parent_rel)
                    existing = d_client.find_child(d_parent_id, d_name, prefer_folder=False)
                    d_client.upload_file(tmp_path, d_parent_id, d_name, existing_id=existing.id if (existing and not existing.is_dir) else None)
                    if move:
                        s_client.trash_file(src_entry.id)
                finally:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
        else:
            if not os.path.isfile(src):
                return EXIT_NOT_FOUND
            parent = os.path.dirname(os.path.abspath(dst))
            if parent:
                os.makedirs(parent, exist_ok=True)
            if move:
                shutil.move(src, dst)
            else:
                shutil.copy2(src, dst)
        if opts["stats_sec"] > 0 or opts["verbose"]:
            stats.emit_line(final=True)
        return EXIT_OK
    finally:
        stats.stop()


def cmd_copy_or_sync(args: List[str], opts: dict, matcher: FilterMatcher, is_sync: bool = False, is_move: bool = False) -> int:
    if len(args) != 2:
        verb = "sync" if is_sync else ("move" if is_move else "copy")
        print(f"usage: colab-runner-drive {verb} <src> <dst>", file=sys.stderr)
        return EXIT_ERROR
    src, dst = args[0], args[1]
    src_rem = is_remote_path(src)
    dst_rem = is_remote_path(dst)
    stats = StatsTracker(interval_sec=opts["stats_sec"], verbose=opts["verbose"], one_line=opts["stats_one_line"])
    stats.start()
    errors: List[str] = []
    err_lock = threading.Lock()

    try:
        if src_rem and not dst_rem:
            rname, rpath = split_remote(src)
            client = _make_client(rname, opts, stats)
            entry = client.resolve_path(rpath)
            if entry is None:
                print(f"error: source not found: {src}", file=sys.stderr)
                return EXIT_NOT_FOUND
            os.makedirs(dst, exist_ok=True)
            if not entry.is_dir:
                # Single file copy into dst directory
                out_file = _safe_local_join(dst, entry.name)
                stats.set_totals(entry.size, 1)
                if _needs_download(entry, out_file, opts):
                    client.download_file(entry, out_file)
                if is_move:
                    client.trash_file(entry.id)
                if opts["stats_sec"] > 0 or opts["verbose"]:
                    stats.emit_line(final=True)
                return EXIT_OK

            remote_files, _ = client.walk_remote_tree(entry.id, checkers=opts["checkers"], matcher=matcher)
            todo: List[Tuple[str, DriveEntry, str]] = []
            total_bytes = 0
            for rel, rentry in sorted(remote_files.items()):
                local_dst = _safe_local_join(dst, rel)
                if _needs_download(rentry, local_dst, opts):
                    todo.append((rel, rentry, local_dst))
                    total_bytes += rentry.size
            stats.set_totals(total_bytes, len(todo))

            def dl_task(item: Tuple[str, DriveEntry, str]) -> None:
                rel, rentry, local_dst = item
                try:
                    client.download_file(rentry, local_dst)
                    if opts["verbose"]:
                        log_info(f"{rel}: Copied (new)")
                    if is_move:
                        client.trash_file(rentry.id)
                except Exception as e:
                    with err_lock:
                        errors.append(f"{rel}: {e}")
                    log_err(f"ERROR : {rel}: {e}")

            if todo:
                with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, opts["transfers"])) as ex:
                    list(ex.map(dl_task, todo))

            if is_sync and not errors:
                # Delete extraneous non-excluded local files
                local_files, walk_errs = _walk_local_files(dst, matcher, copy_links=opts["copy_links"])
                for we in walk_errs:
                    errors.append(we)
                    log_err(f"ERROR : {we}")
                if not walk_errs:
                    for rel, full in local_files.items():
                        if rel not in remote_files:
                            try:
                                os.unlink(full)
                            except OSError as e:
                                errors.append(f"delete {rel}: {e}")

        elif not src_rem and dst_rem:
            if not os.path.exists(src):
                print(f"error: local source not found: {src}", file=sys.stderr)
                return EXIT_NOT_FOUND
            rname, rpath = split_remote(dst)
            client = _make_client(rname, opts, stats)
            if os.path.isfile(src):
                dst_dir_id = client.ensure_dir(rpath)
                fname = os.path.basename(src)
                existing = client.find_child(dst_dir_id, fname, prefer_folder=False)
                stats.set_totals(os.path.getsize(src), 1)
                if _needs_upload(src, existing if (existing and not existing.is_dir) else None, opts):
                    client.upload_file(src, dst_dir_id, fname, existing_id=existing.id if (existing and not existing.is_dir) else None)
                if is_move:
                    os.unlink(src)
                if opts["stats_sec"] > 0 or opts["verbose"]:
                    stats.emit_line(final=True)
                return EXIT_OK

            local_files, walk_errs = _walk_local_files(src, matcher, copy_links=opts["copy_links"])
            for we in walk_errs:
                errors.append(we)
                log_err(f"ERROR : {we}")
            dst_root_id = client.ensure_dir(rpath)
            remote_files, remote_dirs = client.walk_remote_tree(dst_root_id, checkers=opts["checkers"], matcher=matcher)

            # Pre-populate dir cache from remote walk to avoid redundant folder lookups!
            with client._dir_lock:
                for rel_d, dentry in remote_dirs.items():
                    parts = rel_d.split("/")
                    if len(parts) == 1:
                        client._dir_cache[(dst_root_id, parts[0])] = dentry.id
                    else:
                        parent_rel = "/".join(parts[:-1])
                        parent_e = remote_dirs.get(parent_rel)
                        if parent_e is not None:
                            client._dir_cache[(parent_e.id, parts[-1])] = dentry.id

            todo_up: List[Tuple[str, str, Optional[DriveEntry]]] = []
            total_bytes = 0
            for rel, local_full in sorted(list(local_files.items())):
                rem_existing = remote_files.get(rel)
                try:
                    if _needs_upload(local_full, rem_existing, opts):
                        fsize = os.path.getsize(local_full)
                        todo_up.append((rel, local_full, rem_existing))
                        total_bytes += fsize
                except FileNotFoundError:
                    if opts["verbose"]:
                        log_info(f"{rel}: skipped (vanished before upload)")
                except OSError as e:
                    errors.append(f"{rel}: {e}")
                    log_err(f"ERROR : {rel}: {e}")
            stats.set_totals(total_bytes, len(todo_up))

            # Pre-create any missing remote parent directories deterministically
            needed_dirs = sorted({"/".join(rel.split("/")[:-1]) for rel, _, _ in todo_up if "/" in rel})
            for d_rel in needed_dirs:
                full_remote_dir = f"{rpath}/{d_rel}" if rpath else d_rel
                client.ensure_dir(full_remote_dir)

            def up_task(item: Tuple[str, str, Optional[DriveEntry]]) -> None:
                rel, local_full, rem_existing = item
                try:
                    parts = rel.split("/")
                    sub_dir = "/".join(parts[:-1])
                    fname = parts[-1]
                    full_dir = f"{rpath}/{sub_dir}" if (rpath and sub_dir) else (rpath or sub_dir)
                    parent_id = client.ensure_dir(full_dir) if full_dir else client.auth.root_folder_id
                    client.upload_file(local_full, parent_id, fname, existing_id=rem_existing.id if rem_existing else None)
                    if opts["verbose"]:
                        label = "Copied (replaced existing)" if rem_existing else "Copied (new)"
                        log_info(f"{rel}: {label}")
                    if is_move:
                        os.unlink(local_full)
                except FileNotFoundError:
                    if opts["verbose"]:
                        log_info(f"{rel}: skipped (vanished during upload)")
                except Exception as e:
                    with err_lock:
                        errors.append(f"{rel}: {e}")
                    log_err(f"ERROR : {rel}: {e}")

            if todo_up:
                with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, opts["transfers"])) as ex:
                    list(ex.map(up_task, todo_up))

            # Only delete extraneous destination files on sync when ALL walks & uploads succeeded!
            # Notice remote_files was filtered with the exact same `matcher`, so excluded files
            # (like /.colab-runner/code.tar.gz and unchanged files in DYN_EXCLUDES) are NEVER deleted.
            if is_sync and not errors:
                to_delete = [rentry for rel, rentry in remote_files.items() if rel not in local_files]
                if opts["delete_excluded"]:
                    all_remote, _ = client.walk_remote_tree(dst_root_id, checkers=opts["checkers"], matcher=None)
                    seen_ids = {e.id for e in to_delete}
                    for rel, rentry in all_remote.items():
                        if rel not in local_files and rentry.id not in seen_ids:
                            to_delete.append(rentry)

                def del_task(rentry: DriveEntry) -> None:
                    try:
                        client.trash_file(rentry.id)
                        if opts["verbose"]:
                            log_info(f"{rentry.rel_path}: Deleted")
                    except Exception as e:
                        with err_lock:
                            errors.append(f"delete {rentry.rel_path}: {e}")

                if to_delete:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(8, opts["checkers"]))) as ex:
                        list(ex.map(del_task, to_delete))

        elif src_rem and dst_rem:
            sr_name, sr_path = split_remote(src)
            dr_name, dr_path = split_remote(dst)
            s_client = _make_client(sr_name, opts, stats)
            src_entry = s_client.resolve_path(sr_path)
            if src_entry is None:
                print(f"error: source not found: {src}", file=sys.stderr)
                return EXIT_NOT_FOUND
            if not src_entry.is_dir:
                d_target = f"{dr_name}:{dr_path}/{src_entry.name}" if dr_path else f"{dr_name}:{src_entry.name}"
                return cmd_copyto([src, d_target], opts, move=is_move)
            if sr_name == dr_name:
                src_files, _ = s_client.walk_remote_tree(src_entry.id, checkers=opts["checkers"], matcher=matcher)
                dst_root_id = s_client.ensure_dir(dr_path)
                dst_files, _ = s_client.walk_remote_tree(dst_root_id, checkers=opts["checkers"], matcher=matcher)
                for rel, se in sorted(src_files.items()):
                    parts = rel.split("/")
                    sub_dir = "/".join(parts[:-1])
                    fname = parts[-1]
                    full_dir = f"{dr_path}/{sub_dir}" if (dr_path and sub_dir) else (dr_path or sub_dir)
                    pid = s_client.ensure_dir(full_dir)
                    existing = dst_files.get(rel)
                    try:
                        if is_move:
                            if existing and existing.id == se.id:
                                continue
                            moved = s_client.move_remote_entry(se, pid, fname)
                            if existing and existing.id != moved.id:
                                s_client.trash_file(existing.id)
                        else:
                            if existing and existing.id == se.id:
                                continue
                            if existing and existing.size == se.size and existing.md5 and existing.md5 == se.md5:
                                continue
                            new_entry = s_client.copy_remote_file(se.id, pid, fname)
                            if existing and existing.id != new_entry.id:
                                s_client.trash_file(existing.id)
                    except Exception as e:
                        errors.append(f"{rel}: {e}")
                        log_err(f"ERROR : {rel}: {e}")
                if is_sync and not errors:
                    for rel, de in dst_files.items():
                        if rel not in src_files:
                            try:
                                s_client.trash_file(de.id)
                                if opts["verbose"]:
                                    log_info(f"{rel}: Deleted")
                            except Exception as e:
                                errors.append(f"delete {rel}: {e}")
            else:
                # Cross-remote via temporary directory
                with tempfile.TemporaryDirectory(prefix=".colab_xrem_") as td:
                    rc1 = cmd_copy_or_sync([src, td], opts, matcher, is_sync=False, is_move=False)
                    if rc1 != 0:
                        return rc1
                    copied_local, _ = _walk_local_files(td, matcher)
                    rc2 = cmd_copy_or_sync([td, dst], opts, matcher, is_sync=is_sync, is_move=False)
                    if rc2 != 0:
                        return rc2
                    if is_move and copied_local:
                        src_files, _ = s_client.walk_remote_tree(src_entry.id, checkers=opts["checkers"], matcher=matcher)
                        for rel in sorted(copied_local.keys()):
                            se = src_files.get(rel)
                            if se is not None:
                                try:
                                    s_client.trash_file(se.id)
                                except Exception as e:
                                    errors.append(f"delete source {rel}: {e}")
        else:
            if not os.path.exists(src):
                return EXIT_NOT_FOUND
            if os.path.isfile(src):
                os.makedirs(dst, exist_ok=True)
                target = os.path.join(dst, os.path.basename(src))
                if is_move:
                    shutil.move(src, target)
                else:
                    shutil.copy2(src, target)
            else:
                local_files, walk_errs = _walk_local_files(src, matcher, copy_links=opts["copy_links"])
                for we in walk_errs:
                    errors.append(we)
                    log_err(f"ERROR : {we}")
                for rel, full in local_files.items():
                    out_p = _safe_local_join(dst, rel)
                    os.makedirs(os.path.dirname(out_p), exist_ok=True)
                    if is_move:
                        shutil.move(full, out_p)
                    else:
                        shutil.copy2(full, out_p)

        if opts["stats_sec"] > 0 or opts["verbose"]:
            stats.emit_line(final=True)
        if errors:
            print(f"error: {len(errors)} transfer error(s) occurred (first: {errors[0]})", file=sys.stderr)
            return EXIT_ERROR
        return EXIT_OK
    finally:
        stats.stop()


# ---------------------------------------------------------------------------
# Flexible rclone-compatible argument parser (flags allowed before OR after subcmd)
# ---------------------------------------------------------------------------

VALUE_FLAGS = {
    "--config",
    "--include",
    "--exclude",
    "--exclude-from",
    "--transfers",
    "--checkers",
    "--multi-thread-streams",
    "--multi-thread-cutoff",
    "--drive-chunk-size",
    "--buffer-size",
    "--max-depth",
    "--contimeout",
    "--timeout",
    "--retries",
    "--low-level-retries",
    "--stats",
    "--format",
    "--bwlimit",
    "--user-agent",
    "--tpslimit",
    "--tpslimit-burst",
}

BOOL_FLAGS = {
    "--fast-list",
    "--local-no-check-updated",
    "--ignore-times",
    "--checksum",
    "-c",
    "--size-only",
    "-R",
    "--recursive",
    "--files-only",
    "--dirs-only",
    "--stats-one-line",
    "-v",
    "-vv",
    "--verbose",
    "-q",
    "--quiet",
    "-P",
    "--progress",
    "--delete-excluded",
    "--no-traverse",
    "--update",
    "-u",
    "-L",
    "--copy-links",
    "--version",
    "-h",
    "--help",
}


def parse_cli_args(argv: List[str]) -> Tuple[Optional[str], List[str], dict]:
    opts: dict = {
        "config": None,
        "includes": [],
        "excludes": [],
        "exclude_files": [],
        "transfers": 8,
        "checkers": 16,
        "multi_thread_streams": 8,
        "multi_thread_cutoff": 32 * 1024 * 1024,
        "drive_chunk_size": 64 * 1024 * 1024,
        "max_depth": 1,
        "recursive": False,
        "files_only": False,
        "dirs_only": False,
        "contimeout": 30.0,
        "timeout": 120.0,
        "retries": 3,
        "low_level_retries": 5,
        "stats_sec": 0.0,
        "stats_one_line": False,
        "verbose": False,
        "quiet": False,
        "ignore_times": False,
        "checksum": False,
        "size_only": False,
        "delete_excluded": False,
        "copy_links": False,
        "help": False,
        "version": False,
    }
    positionals: List[str] = []
    i = 0
    n = len(argv)
    end_of_flags = False
    while i < n:
        a = argv[i]
        if end_of_flags:
            positionals.append(a)
            i += 1
            continue
        if a == "--":
            end_of_flags = True
            i += 1
            continue
        # Handle --flag=value syntax
        flag = a
        val: Optional[str] = None
        if a.startswith("--") and "=" in a:
            flag, val = a.split("=", 1)
        if flag in VALUE_FLAGS:
            if val is None:
                if i + 1 >= n:
                    raise DriveError(f"flag {flag} requires a value")
                val = argv[i + 1]
                i += 2
            else:
                i += 1
            if flag == "--config":
                opts["config"] = val
            elif flag == "--include":
                opts["includes"].append(val)
            elif flag == "--exclude":
                opts["excludes"].append(val)
            elif flag == "--exclude-from":
                opts["exclude_files"].append(val)
            elif flag == "--transfers":
                opts["transfers"] = max(1, int(val))
            elif flag == "--checkers":
                opts["checkers"] = max(1, int(val))
            elif flag == "--multi-thread-streams":
                opts["multi_thread_streams"] = max(1, int(val))
            elif flag == "--multi-thread-cutoff":
                opts["multi_thread_cutoff"] = parse_size(val, 32 * 1024 * 1024)
            elif flag == "--drive-chunk-size":
                opts["drive_chunk_size"] = parse_size(val, 64 * 1024 * 1024)
            elif flag == "--max-depth":
                opts["max_depth"] = max(1, int(val))
            elif flag == "--contimeout":
                opts["contimeout"] = max(5.0, parse_duration(val, 30.0))
            elif flag == "--timeout":
                opts["timeout"] = max(10.0, parse_duration(val, 120.0))
            elif flag == "--retries":
                opts["retries"] = max(1, int(val))
            elif flag == "--low-level-retries":
                opts["low_level_retries"] = max(0, int(val))
            elif flag == "--stats":
                opts["stats_sec"] = parse_duration(val, 0.0)
            continue
        if flag in BOOL_FLAGS:
            i += 1
            if flag in ("-R", "--recursive"):
                opts["recursive"] = True
            elif flag == "--files-only":
                opts["files_only"] = True
            elif flag == "--dirs-only":
                opts["dirs_only"] = True
            elif flag == "--stats-one-line":
                opts["stats_one_line"] = True
            elif flag in ("-v", "-vv", "--verbose"):
                opts["verbose"] = True
            elif flag in ("-q", "--quiet"):
                opts["quiet"] = True
            elif flag == "--ignore-times":
                opts["ignore_times"] = True
            elif flag in ("-c", "--checksum"):
                opts["checksum"] = True
            elif flag == "--size-only":
                opts["size_only"] = True
            elif flag == "--delete-excluded":
                opts["delete_excluded"] = True
            elif flag in ("-L", "--copy-links"):
                opts["copy_links"] = True
            elif flag == "--version":
                opts["version"] = True
            elif flag in ("-h", "--help"):
                opts["help"] = True
            continue
        if a.startswith("-") and a != "-":
            raise DriveError(f"unknown flag: {a}")
        positionals.append(a)
        i += 1

    if opts["quiet"]:
        opts["verbose"] = False
        opts["stats_sec"] = 0.0

    cmd = positionals[0] if positionals else None
    rest = positionals[1:] if len(positionals) > 1 else []
    return cmd, rest, opts


def print_usage() -> None:
    print(
        f"colab-runner-drive v{VERSION} (Pure-Python Google Drive API v3 CLI)\n"
        "Usage: colab-runner-drive <command> [args...] [flags...]\n\n"
        "Commands:\n"
        "  lsf <remote:path>             List files/dirs (exit 0 if exists, 3 if missing)\n"
        "  cat <remote:path>             Stream remote file contents to stdout\n"
        "  rcat <remote:path>            Upload stdin stream to remote file\n"
        "  copyto <src> <dst>            Copy single file (remote<->local, remote<->remote)\n"
        "  copy <src> <dst>              Copy directory/files (--include/--exclude/--exclude-from)\n"
        "  sync <src> <dst>              Mirror directory (never deletes excluded files)\n"
        "  move <src> <dst>              Move file or directory (O(1) server-side for same remote)\n"
        "  version                       Print version\n"
    )


def main(argv: Optional[List[str]] = None) -> int:
    try:
        cmd, rest, opts = parse_cli_args(sys.argv[1:] if argv is None else argv)
        if opts["version"] or cmd == "version":
            print(f"colab-runner-drive v{VERSION}")
            return EXIT_OK
        if opts["help"] or not cmd:
            print_usage()
            return EXIT_OK if (opts["help"] or cmd == "help") else EXIT_ERROR

        matcher = FilterMatcher(
            includes=opts["includes"],
            excludes=opts["excludes"],
            exclude_files=opts["exclude_files"],
        )

        if cmd == "lsf":
            return cmd_lsf(rest, opts, matcher)
        if cmd == "cat":
            return cmd_cat(rest, opts)
        if cmd == "rcat":
            return cmd_rcat(rest, opts)
        if cmd == "copyto":
            return cmd_copyto(rest, opts, move=False)
        if cmd == "moveto":
            return cmd_copyto(rest, opts, move=True)
        if cmd == "copy":
            return cmd_copy_or_sync(rest, opts, matcher, is_sync=False, is_move=False)
        if cmd == "sync":
            return cmd_copy_or_sync(rest, opts, matcher, is_sync=True, is_move=False)
        if cmd == "move":
            return cmd_copy_or_sync(rest, opts, matcher, is_sync=False, is_move=True)
        print(f"error: unknown command {cmd!r}", file=sys.stderr)
        return EXIT_ERROR
    except PathNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_NOT_FOUND
    except KeyboardInterrupt:
        return 130
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
