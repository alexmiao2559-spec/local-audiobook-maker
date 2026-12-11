from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def job_dir(workspace: Path, job_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", job_id):
        raise FileNotFoundError("Invalid job ID")
    return workspace / "jobs" / job_id


def job_file(workspace: Path, job_id: str) -> Path:
    return job_dir(workspace, job_id) / "job.json"


def load_job(workspace: Path, job_id: str) -> dict[str, Any]:
    path = job_file(workspace, job_id)
    last_error: json.JSONDecodeError | None = None
    for _ in range(3):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            last_error = exc
            time.sleep(0.05)
    raise last_error or json.JSONDecodeError("Invalid JSON", "", 0)


def save_job(workspace: Path, job: dict[str, Any]) -> None:
    path = job_file(workspace, job["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    job["updated_at"] = utc_now()
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def update_job(workspace: Path, job_id: str, **changes: Any) -> dict[str, Any]:
    job = load_job(workspace, job_id)
    job.update(changes)
    save_job(workspace, job)
    return job


def list_jobs(workspace: Path) -> list[dict[str, Any]]:
    jobs_root = workspace / "jobs"
    if not jobs_root.exists():
        return []
    jobs: list[dict[str, Any]] = []
    for path in jobs_root.glob("*/job.json"):
        try:
            jobs.append(json.loads(path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            continue
    jobs.sort(key=lambda item: item.get("created_at", ""), reverse=True)
    return jobs
