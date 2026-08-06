#!/usr/bin/env python3
"""Run provenance: git SHA, data version, config hash, SLURM metadata."""
from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


def git_sha(repo: Path | str) -> str:
    """Return HEAD SHA, appending ``-dirty`` when the worktree has local changes."""
    repo = Path(repo)
    try:
        sha = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=repo,
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"
    try:
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=repo,
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        dirty = ""
    if dirty:
        return f"{sha}-dirty"
    return sha


def data_version(path: Path | str) -> str:
    """Return a 16-hex fingerprint of a file or directory tree."""
    path = Path(path)
    if not path.exists():
        return "missing"
    if path.is_file():
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()[:16]
    entries: list[str] = []
    for file_path in sorted(path.rglob("*")):
        if not file_path.is_file():
            continue
        stat = file_path.stat()
        rel = file_path.relative_to(path).as_posix()
        entries.append(f"{rel}\t{stat.st_size}\t{stat.st_mtime_ns}")
    payload = "\n".join(entries)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def config_hash(config: dict) -> str:
    """Return the first 16 hex chars of the canonical JSON config hash."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def run_id() -> str:
    """SLURM job ID when present, otherwise a random hex id."""
    return os.environ.get("SLURM_JOB_ID") or uuid.uuid4().hex


def collect_provenance(
    *,
    repo: Path | str,
    manifest_path: Optional[Path | str] = None,
    config: dict,
) -> Dict[str, Any]:
    """Assemble provenance fields for a run."""
    data_path = manifest_path
    if data_path is None:
        for key in ("dataset_dir", "data_path", "manifest_path"):
            if key in config and config[key]:
                data_path = config[key]
                break
    prov: Dict[str, Any] = {
        "git_sha": git_sha(repo),
        "data_version": data_version(data_path) if data_path else "missing",
        "config_hash": config_hash(config),
        "run_id": run_id(),
    }
    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    if slurm_job_id:
        prov["slurm_job_id"] = slurm_job_id
    node = os.environ.get("SLURMD_NODENAME") or os.environ.get("SLURM_NODELIST")
    if node:
        prov["node"] = node
    hostname = socket.gethostname()
    if hostname:
        prov["hostname"] = hostname
    return prov


def write_run_sidecar(
    path: Path,
    *,
    config: dict,
    provenance: dict,
    extra: Optional[dict] = None,
    end_time: Optional[str] = None,
) -> Path:
    """Write a JSON sidecar that fully reconstructs a run."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "config": config,
        "run_id": provenance.get("run_id"),
        "git_sha": provenance.get("git_sha"),
        "data_version": provenance.get("data_version"),
        "config_hash": provenance.get("config_hash"),
        "slurm_job_id": provenance.get("slurm_job_id") or os.environ.get("SLURM_JOB_ID"),
        "node": provenance.get("node") or os.environ.get("SLURMD_NODENAME"),
        "hostname": provenance.get("hostname") or socket.gethostname(),
        "start_time": provenance.get("start_time")
        or datetime.now(timezone.utc).isoformat(),
    }
    if end_time is not None:
        payload["end_time"] = end_time
    elif provenance.get("end_time"):
        payload["end_time"] = provenance["end_time"]
    if extra:
        payload.update(extra)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return path
