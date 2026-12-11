from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from app.jobs import utc_now


PROFILE_NAME = "default"


def voices_dir(workspace: Path) -> Path:
    path = workspace / "voices"
    path.mkdir(parents=True, exist_ok=True)
    return path


def profile_file(workspace: Path) -> Path:
    return voices_dir(workspace) / f"{PROFILE_NAME}.json"


def load_default_voice(workspace: Path) -> dict[str, Any] | None:
    path = profile_file(workspace)
    if not path.exists():
        return None
    try:
        profile = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    audio_path = Path(profile.get("audio_path", ""))
    if not audio_path.exists():
        return None
    return profile


def default_voice_path(workspace: Path) -> str:
    profile = load_default_voice(workspace)
    return str(profile["audio_path"]) if profile else ""


def save_default_voice(
    workspace: Path,
    source_path: Path,
    display_name: str = "我的声音",
    reference_text: str = "",
) -> dict[str, Any]:
    if not source_path.exists():
        raise FileNotFoundError(source_path)

    target_dir = voices_dir(workspace)
    suffix = source_path.suffix.lower() or ".wav"
    target_path = target_dir / f"default_reference{suffix}"
    if source_path.resolve() != target_path.resolve():
        shutil.copy2(source_path, target_path)

    profile = {
        "name": display_name.strip() or "我的声音",
        "audio_path": str(target_path),
        "source_filename": source_path.name,
        "reference_text": reference_text.strip(),
        "updated_at": utc_now(),
    }
    profile_file(workspace).write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    return profile
