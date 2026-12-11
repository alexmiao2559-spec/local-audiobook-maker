from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Annotated
from urllib.parse import urlparse

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.audio import apply_prosody_filter, combine_audio_files, write_silence_like
from app.book_import import SUPPORTED_EXTENSIONS, extract_text
from app.config import ROOT_DIR, get_settings
from app.director import apply_pingshu_performance, build_director_cue, emotion_prompt_for_cue
from app.emotion import get_style, style_with_overrides
from app.jobs import job_dir, list_jobs, load_job, save_job, update_job, utc_now
from app.pingshu import PingshuOptions, adapt_chunks_to_pingshu, normalize_mode, segments_to_tts_text
from app.text_processing import Chunk, chunk_chapters, clean_text, split_chapters
from app.tts import (
    REFERENCE_AUDIO_SUFFIXES,
    DemoSilentClient,
    ElevenLabsClient,
    IndexTTS2Client,
    VoxCPMClient,
)
from app.voices import default_voice_path, load_default_voice, save_default_voice


app = FastAPI(title="Local Audiobook Maker")
templates = Jinja2Templates(directory=str(ROOT_DIR / "app" / "templates"))
app.mount("/static", StaticFiles(directory=str(ROOT_DIR / "app" / "static")), name="static")

RUNNING_STATUSES = {"queued", "extracting", "adapting", "preparing_voice", "generating", "combining"}


@app.on_event("startup")
def mark_interrupted_jobs() -> None:
    settings = get_settings()
    for job in list_jobs(settings.workspace_path):
        if job.get("status") in RUNNING_STATUSES:
            update_job(
                settings.workspace_path,
                job["id"],
                status="error",
                message="任务中断，请点重试生成",
                model_id="" if job.get("provider") != "elevenlabs" else job.get("model_id", ""),
            )


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    settings = get_settings()
    voice_profile = load_default_voice(settings.workspace_path)
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "jobs": list_jobs(settings.workspace_path)[:8],
            "supported": ", ".join(sorted(SUPPORTED_EXTENSIONS)),
            "elevenlabs_configured": bool(settings.elevenlabs_api_key),
            "indextts2_configured": bool(settings.indextts2_server_url),
            "voxcpm_configured": bool(settings.voxcpm_server_url),
            "voice_profile": voice_profile,
        },
    )


@app.post("/jobs")
async def create_job(
    background_tasks: BackgroundTasks,
    title: Annotated[str, Form()] = "",
    provider: Annotated[str, Form()] = "demo",
    style_key: Annotated[str, Form()] = "pingshu",
    voice_id: Annotated[str, Form()] = "",
    voice_name: Annotated[str, Form()] = "My audiobook voice",
    voice_reference_text: Annotated[str, Form()] = "",
    model_id: Annotated[str, Form()] = "",
    direction_mode: Annotated[str, Form()] = "ssml",
    pingshu_mode: Annotated[str, Form()] = "none",
    pingshu_performance: Annotated[str | None, Form()] = "on",
    pingshu_audience: Annotated[str, Form()] = "亲子启蒙",
    pingshu_duration_minutes: Annotated[int, Form()] = 8,
    pingshu_language_style: Annotated[str, Form()] = "短句、聊天腔、评点、钩子、快慢快",
    remember_voice: Annotated[str | None, Form()] = None,
    preview_chunks: Annotated[int, Form()] = 3,
    custom_voice_settings: Annotated[str | None, Form()] = None,
    stability: Annotated[float, Form()] = 0.72,
    similarity_boost: Annotated[float, Form()] = 0.88,
    style_exaggeration: Annotated[float, Form()] = 0.34,
    speed: Annotated[float, Form()] = 0.94,
    use_speaker_boost: Annotated[str | None, Form()] = None,
    max_chars: Annotated[int, Form()] = 2200,
    book: UploadFile = File(...),
    voice_samples: Annotated[list[UploadFile] | None, File()] = None,
) -> RedirectResponse:
    settings = get_settings()
    ext = Path(book.filename or "").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported book type: {ext}")

    configured = {
        "demo": True,
        "elevenlabs": bool(settings.elevenlabs_api_key),
        "indextts2": bool(settings.indextts2_server_url),
        "voxcpm": bool(settings.voxcpm_server_url),
    }
    if not configured.get(provider):
        raise HTTPException(status_code=400, detail="所选的语音服务尚未配置。")
    voice_id = voice_id.strip() if provider == "elevenlabs" else ""

    voice_samples = [sample for sample in voice_samples or [] if sample.filename]
    if any(Path(sample.filename or "").suffix.lower() not in REFERENCE_AUDIO_SUFFIXES for sample in voice_samples):
        raise HTTPException(status_code=400, detail="声音样本须为受支持的音频文件，例如 WAV、MP3、M4A 或 FLAC。")

    pingshu_mode = normalize_mode(pingshu_mode)
    if pingshu_mode == "llm" and not (settings.pingshu_llm_api_key and settings.pingshu_llm_model):
        raise HTTPException(
            status_code=400,
            detail="AI 精修改写需要在 .env 配置 PINGSHU_LLM_API_KEY 和 PINGSHU_LLM_MODEL。",
        )

    job_id = uuid.uuid4().hex[:12]
    root = job_dir(settings.workspace_path, job_id)
    uploads = root / "uploads"
    chunks_dir = root / "chunks"
    output_dir = root / "output"
    uploads.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    safe_book_name = _safe_filename(book.filename or f"book{ext}")
    book_path = uploads / safe_book_name
    await _save_upload(book, book_path)

    sample_paths: list[str] = []
    for index, sample in enumerate(voice_samples, start=1):
        filename = Path(sample.filename or "")
        safe_name = _safe_filename(filename.stem)
        sample_path = uploads / f"voice-{index}-{safe_name}{filename.suffix.lower()}"
        await _save_upload(sample, sample_path)
        sample_paths.append(str(sample_path))

    default_voice = default_voice_path(settings.workspace_path)
    voice_profile = load_default_voice(settings.workspace_path)
    reference_text = voice_reference_text.strip()

    if provider in {"indextts2", "voxcpm"} and sample_paths and remember_voice:
        profile = save_default_voice(
            settings.workspace_path,
            Path(sample_paths[0]),
            voice_name.strip() or "我的声音",
            reference_text,
        )
        default_voice = str(profile["audio_path"])
        reference_text = str(profile.get("reference_text") or "")
        sample_paths = [default_voice]
    elif not reference_text and voice_profile:
        reference_text = str(voice_profile.get("reference_text") or "")

    if provider in {"indextts2", "voxcpm"} and not voice_id.strip() and not sample_paths and default_voice:
        voice_id = default_voice

    if provider == "elevenlabs" and not voice_id.strip() and not sample_paths:
        raise HTTPException(
            status_code=400,
            detail="请填写已有 voice_id，或者上传至少一段你的声音样本。",
        )
    if provider in {"indextts2", "voxcpm"} and not voice_id.strip() and not sample_paths:
        raise HTTPException(
            status_code=400,
            detail="请上传一段声音样本。可勾选记住声音样本，供下次使用。",
        )

    use_pingshu_performance = bool(pingshu_performance) or pingshu_mode != "none"
    job = {
        "id": job_id,
        "title": title.strip() or Path(safe_book_name).stem,
        "status": "queued",
        "message": "等待后台任务开始",
        "progress": 0,
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "provider": provider,
        "style_key": style_key,
        "style_label": get_style(style_key).label,
        "model_id": model_id.strip() if provider == "elevenlabs" else "",
        "direction_mode": direction_mode if direction_mode in {"none", "ssml", "v3_tags"} else "ssml",
        "pingshu_performance": use_pingshu_performance,
        "pingshu_mode": pingshu_mode,
        "pingshu_audience": pingshu_audience.strip() or "亲子启蒙",
        "pingshu_duration_minutes": max(1, min(int(pingshu_duration_minutes or 8), 60)),
        "pingshu_language_style": pingshu_language_style.strip() or "短句、聊天腔、评点、钩子、快慢快",
        "preview_chunks": max(0, min(int(preview_chunks or 0), 20)),
        "custom_voice_settings": bool(custom_voice_settings),
        "voice_settings": (
            {
                "stability": stability,
                "similarity_boost": similarity_boost,
                "style": style_exaggeration,
                "speed": speed,
                "use_speaker_boost": bool(use_speaker_boost),
            }
            if custom_voice_settings
            else {}
        ),
        "voice_id": voice_id.strip(),
        "voice_name": voice_name.strip(),
        "voice_reference_text": reference_text,
        "book_path": str(book_path),
        "sample_paths": sample_paths,
        "max_chars": max_chars,
        "chunks_total": 0,
        "chunks_done": 0,
        "output_file": "",
        "share_url": "",
        "combine_method": "",
        "force_regenerate_audio": False,
    }
    save_job(settings.workspace_path, job)
    background_tasks.add_task(process_job, job_id)
    return RedirectResponse(url=f"/jobs/{job_id}", status_code=303)


@app.get("/jobs/{job_id}", response_class=HTMLResponse)
def job_page(request: Request, job_id: str) -> HTMLResponse:
    settings = get_settings()
    job = _load_or_404(job_id)
    return templates.TemplateResponse(
        request=request,
        name="job.html",
        context={
            "job": _job_for_display(job),
            "workspace": settings.workspace_path,
        },
    )


@app.post("/jobs/{job_id}/continue")
def continue_job(background_tasks: BackgroundTasks, job_id: str) -> RedirectResponse:
    settings = get_settings()
    job = _load_or_404(job_id)
    if job.get("status") not in {"done", "error"}:
        raise HTTPException(status_code=400, detail="任务还在运行中，不能续作。")
    if job.get("status") == "done" and not int(job.get("preview_chunks") or 0):
        raise HTTPException(status_code=400, detail="这个任务已经是整本音频，不需要续作。")

    total = int(job.get("chunks_available") or job.get("chunks_total") or 0)
    update_job(
        settings.workspace_path,
        job_id,
        status="queued",
        message="已加入续作队列，准备继续生成整本",
        progress=0,
        preview_chunks=0,
        chunks_total=total,
        chunks_done=0,
        output_file="",
        share_url="",
        combine_method="",
        force_regenerate_audio=False,
    )
    background_tasks.add_task(process_job, job_id)
    return RedirectResponse(url=f"/jobs/{job_id}", status_code=303)


@app.post("/jobs/{job_id}/retry")
def retry_job(background_tasks: BackgroundTasks, job_id: str) -> RedirectResponse:
    settings = get_settings()
    job = _load_or_404(job_id)
    if job.get("status") not in {"error", "done"}:
        raise HTTPException(status_code=400, detail="任务还在运行中，不能重试。")

    changes = dict(
        status="queued",
        message="已加入重试队列",
        progress=0,
        chunks_done=0,
        output_file="",
        share_url="",
        combine_method="",
        force_regenerate_audio=True,
    )
    update_job(settings.workspace_path, job_id, **changes)
    background_tasks.add_task(process_job, job_id)
    return RedirectResponse(url=f"/jobs/{job_id}", status_code=303)


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> dict:
    job = _load_or_404(job_id)
    return {
        "status": job["status"],
        "progress": job.get("progress", 0),
        "message": _job_message(job),
        "chunks_done": job.get("chunks_done", 0),
        "chunks_total": job.get("chunks_total", 0),
    }


@app.get("/jobs/{job_id}/download/{name}")
def download(job_id: str, name: str) -> FileResponse:
    settings = get_settings()
    _load_or_404(job_id)
    output = (job_dir(settings.workspace_path, job_id) / "output").resolve()
    path = (output / name).resolve()
    if path.parent != output or not path.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(
        path,
        filename=name,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )


@app.get("/jobs/{job_id}/share", response_class=HTMLResponse)
def share_page(request: Request, job_id: str) -> HTMLResponse:
    job = _load_or_404(job_id)
    if job.get("status") != "done":
        raise HTTPException(status_code=404, detail="Audiobook is not ready")
    return templates.TemplateResponse(
        request=request, name="job.html", context={"job": _job_for_display(job), "share_mode": True}
    )


def process_job(job_id: str) -> None:
    settings = get_settings()
    try:
        update_job(settings.workspace_path, job_id, status="extracting", message="正在提取书籍文字", progress=5)
        job = load_job(settings.workspace_path, job_id)
        root = job_dir(settings.workspace_path, job_id)
        (root / "chunks").mkdir(parents=True, exist_ok=True)
        (root / "output").mkdir(parents=True, exist_ok=True)
        book_path = Path(job["book_path"])

        raw_text = extract_text(book_path)
        text = _strip_embedded_style_prompts(clean_text(raw_text))
        if not text:
            raise RuntimeError("没有提取到可朗读文字。如果这是扫描版 PDF，请先 OCR。")

        (root / "output" / "clean_text.txt").write_text(text, encoding="utf-8")
        source_chapters = split_chapters(text)
        source_chunks = chunk_chapters(source_chapters, _source_chunk_limit(job, settings.default_max_chars))
        if not source_chunks:
            raise RuntimeError("没有生成可朗读分段。")

        source_chunks_payload = [chunk.to_dict() for chunk in source_chunks]
        (root / "output" / "source_script_chunks.json").write_text(
            json.dumps(source_chunks_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        pingshu_mode = normalize_mode(job.get("pingshu_mode", "none"))
        pingshu_segments = []
        if pingshu_mode != "none":
            pingshu_plain_path = root / "output" / "pingshu_plain.txt"
            pingshu_segments_path = root / "output" / "pingshu_segments.json"
            if pingshu_plain_path.exists() and pingshu_segments_path.exists():
                update_job(
                    settings.workspace_path,
                    job_id,
                    status="adapting",
                    message="正在复用已有评书改写稿",
                    progress=30,
                    chunks_total=len(source_chunks),
                    chunks_done=len(source_chunks),
                )
                pingshu_plain = pingshu_plain_path.read_text(encoding="utf-8")
                try:
                    pingshu_segments = json.loads(pingshu_segments_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    pingshu_segments = []
            else:
                update_job(
                    settings.workspace_path,
                    job_id,
                    status="adapting",
                    message="正在按评书逻辑改写原文",
                    progress=12,
                    chunks_total=len(source_chunks),
                    chunks_done=0,
                )
                options = PingshuOptions(
                    mode=pingshu_mode,
                    audience=job.get("pingshu_audience", "亲子启蒙"),
                    duration_minutes=int(job.get("pingshu_duration_minutes") or 8),
                    language_style=job.get("pingshu_language_style", "短句、聊天腔、评点、钩子、快慢快"),
                    llm_base_url=settings.pingshu_llm_base_url,
                    llm_api_key=settings.pingshu_llm_api_key,
                    llm_model=settings.pingshu_llm_model,
                    llm_timeout=settings.pingshu_llm_timeout,
                )

                def report_pingshu_progress(current: int, total: int, message: str) -> None:
                    update_job(
                        settings.workspace_path,
                        job_id,
                        message=message,
                        progress=12 + int(current / max(total, 1) * 18),
                        chunks_total=total,
                        chunks_done=max(0, current - 1),
                    )

                pingshu_text, pingshu_segments = adapt_chunks_to_pingshu(
                    source_chunks,
                    options,
                    progress=report_pingshu_progress,
                )
                (root / "output" / "pingshu_script.md").write_text(pingshu_text, encoding="utf-8")
                pingshu_plain = segments_to_tts_text(pingshu_segments)
                pingshu_plain_path.write_text(pingshu_plain, encoding="utf-8")
                pingshu_segments_path.write_text(
                    json.dumps([segment.to_dict() for segment in pingshu_segments], ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            chapters = split_chapters(pingshu_plain)
            chunks = chunk_chapters(chapters, _chunk_limit(job, settings.default_max_chars))
        else:
            chapters = source_chapters
            chunks = source_chunks

        chunks_payload = [chunk.to_dict() for chunk in chunks]
        (root / "output" / "script_chunks.json").write_text(
            json.dumps(chunks_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        update_job(
            settings.workspace_path,
            job_id,
            status="preparing_voice",
            message=(
                f"已提取 {len(source_chapters)} 个原文章节，并改写为 {len(chunks)} 个评书音频片段"
                if pingshu_mode != "none"
                else f"已提取 {len(chapters)} 个章节，{len(chunks)} 个音频片段"
            ),
            progress=32 if pingshu_mode != "none" else 12,
            chunks_total=len(chunks),
            chunks_done=0,
            chapters=[{"title": chapter.title, "chars": len(chapter.text)} for chapter in chapters],
            pingshu_segments=len(pingshu_segments),
        )

        voice_settings = job.get("voice_settings") or {}
        base_style = style_with_overrides(
            job.get("style_key", "bedtime"),
            stability=_optional_float(voice_settings.get("stability")),
            similarity_boost=_optional_float(voice_settings.get("similarity_boost")),
            style=_optional_float(voice_settings.get("style")),
            speed=_optional_float(voice_settings.get("speed")),
            use_speaker_boost=voice_settings.get("use_speaker_boost"),
        )
        direction_mode = job.get("direction_mode", "ssml")
        cues = [build_director_cue(chunk, base_style, direction_mode) for chunk in chunks]
        if job.get("pingshu_performance", True):
            cues = [apply_pingshu_performance(cue, chunk.text, direction_mode) for cue, chunk in zip(cues, chunks)]
        (root / "output" / "director_script.json").write_text(
            json.dumps([cue.to_dict() for cue in cues], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        preview_chunks = int(job.get("preview_chunks") or 0)
        chunks_to_generate = chunks[:preview_chunks] if preview_chunks > 0 else chunks
        cues_to_generate = cues[: len(chunks_to_generate)]
        if not chunks_to_generate:
            raise RuntimeError("没有选中要生成的音频分段。")

        update_job(
            settings.workspace_path,
            job_id,
            chunks_total=len(chunks_to_generate),
            chunks_available=len(chunks),
            message=(
                f"正在准备生成试听 {len(chunks_to_generate)}/{len(chunks)} 段"
                if preview_chunks > 0
                else f"正在准备生成整本 {len(chunks)} 段"
            ),
        )

        provider = job.get("provider", "indextts2")
        if provider == "demo":
            tts_client = DemoSilentClient()
        elif provider == "elevenlabs":
            tts_client = ElevenLabsClient(settings.elevenlabs_api_key, job.get("model_id") or settings.elevenlabs_model_id)
        elif provider == "indextts2":
            tts_client = IndexTTS2Client(settings.indextts2_server_url)
        elif provider == "voxcpm":
            tts_client = VoxCPMClient(settings.voxcpm_server_url)
            tts_client.set_reference_text(str(job.get("voice_reference_text") or ""))
        else:
            raise RuntimeError(f"Unknown provider: {provider}")

        voice_id = job.get("voice_id", "").strip()
        sample_paths = [Path(path) for path in job.get("sample_paths", [])]
        if not voice_id:
            update_job(settings.workspace_path, job_id, message="正在创建你的声音模型", progress=18)
            voice_id = tts_client.clone_voice(job.get("voice_name", "My audiobook voice"), sample_paths)
            update_job(settings.workspace_path, job_id, voice_id=voice_id)

        audio_files: list[Path] = []
        chunks_dir = root / "chunks"
        audio_ext = ".wav" if provider in {"demo", "indextts2", "voxcpm"} else ".mp3"
        force_regenerate_audio = bool(job.get("force_regenerate_audio"))
        for index, (chunk, cue) in enumerate(zip(chunks_to_generate, cues_to_generate), start=1):
            output_path = chunks_dir / f"{index:04d}{audio_ext}"
            update_job(
                settings.workspace_path,
                job_id,
                status="generating",
                message=f"正在生成第 {index}/{len(chunks_to_generate)} 段",
                progress=20 + int((index - 1) / len(chunks_to_generate) * 68),
                chunks_done=index - 1,
            )
            if force_regenerate_audio or not output_path.exists() or output_path.stat().st_size == 0:
                _synthesize_chunk_audio(
                    tts_client=tts_client,
                    provider=provider,
                    voice_id=voice_id,
                    chunk=chunk,
                    cue=cue,
                    output_path=output_path,
                    base_style=base_style,
                    job=job,
                    job_id=job_id,
                    chunk_index=index,
                    chunks_total=len(chunks_to_generate),
                )
            audio_files.append(output_path)
            update_job(
                settings.workspace_path,
                job_id,
                progress=20 + int(index / len(chunks_to_generate) * 68),
                chunks_done=index,
            )

        update_job(settings.workspace_path, job_id, status="combining", message="正在合并音频", progress=92)
        suffix = "-preview" if preview_chunks > 0 else ""
        output_name = f"{_safe_filename(job['title']) or 'audiobook'}{suffix}{audio_ext}"
        output_path = root / "output" / output_name
        combine_method = combine_audio_files(audio_files, output_path)

        update_job(
            settings.workspace_path,
            job_id,
            status="done",
            message="完成",
            progress=100,
            output_file=output_name,
            share_url=f"/jobs/{job_id}/share",
            combine_method=combine_method,
            force_regenerate_audio=False,
        )
    except Exception as exc:
        update_job(
            settings.workspace_path,
            job_id,
            status="error",
            message=str(exc),
        )


async def _save_upload(upload: UploadFile, destination: Path) -> None:
    with destination.open("wb") as out:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)


def _safe_filename(name: str) -> str:
    name = name.strip().replace("\\", "_").replace("/", "_")
    name = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff._ -]+", "_", name)
    return name[:120].strip(" ._") or "file"


def _optional_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _synthesize_chunk_audio(
    tts_client: object,
    provider: str,
    voice_id: str,
    chunk: Chunk,
    cue,
    output_path: Path,
    base_style,
    job: dict,
    job_id: str = "",
    chunk_index: int = 0,
    chunks_total: int = 0,
) -> None:
    if provider in {"indextts2", "voxcpm"} and job.get("pingshu_performance", True):
        units = _performance_units(chunk.text)
        speech_count = sum(1 for unit in units if unit["type"] == "speech")
        if speech_count > 1 or any(unit["type"] == "pause" for unit in units):
            _synthesize_performance_units(
                tts_client,
                voice_id,
                chunk,
                units,
                output_path,
                base_style,
                job,
                job_id=job_id,
                chunk_index=chunk_index,
                chunks_total=chunks_total,
            )
            return

    chunk_style = style_with_overrides(
        job.get("style_key", "bedtime"),
        stability=cue.stability,
        similarity_boost=cue.similarity_boost,
        style=cue.style,
        speed=cue.speed,
        use_speaker_boost=base_style.use_speaker_boost,
    )
    tts_client.synthesize(
        voice_id,
        cue.directed_text if provider not in {"indextts2", "voxcpm"} else _plain_tts_text(cue.directed_text),
        output_path,
        chunk_style,
        emotion_text=emotion_prompt_for_cue(cue),
    )
    if provider == "indextts2":
        apply_prosody_filter(output_path, cue.pace, cue.delivery)


def _synthesize_performance_units(
    tts_client: object,
    voice_id: str,
    chunk: Chunk,
    units: list[dict[str, object]],
    output_path: Path,
    base_style,
    job: dict,
    job_id: str = "",
    chunk_index: int = 0,
    chunks_total: int = 0,
) -> None:
    parts_dir = output_path.parent / f"{output_path.stem}_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    part_files: list[Path] = []
    first_speech: Path | None = None
    pending_leading_pauses: list[float] = []
    speech_index = 0
    speech_total = sum(1 for unit in units if unit["type"] == "speech")
    pause_index = 0

    for unit in units:
        if unit["type"] == "pause":
            duration = float(unit["duration"])
            if first_speech is None:
                pending_leading_pauses.append(duration)
                continue
            pause_index += 1
            pause_path = parts_dir / f"pause_{pause_index:04d}.wav"
            write_silence_like(first_speech, pause_path, duration)
            part_files.append(pause_path)
            continue

        text = str(unit["text"]).strip()
        if not text:
            continue
        speech_index += 1
        _update_performance_progress(job_id, chunk_index, chunks_total, speech_index, speech_total)
        part_chunk = Chunk(
            index=chunk.index * 1000 + speech_index,
            chapter_index=chunk.chapter_index,
            chapter_title=chunk.chapter_title,
            text=text,
            char_count=len(text),
        )
        part_cue = build_director_cue(part_chunk, base_style, job.get("direction_mode", "none"))
        part_cue = apply_pingshu_performance(part_cue, text, job.get("direction_mode", "none"))
        part_style = style_with_overrides(
            job.get("style_key", "pingshu"),
            stability=part_cue.stability,
            similarity_boost=part_cue.similarity_boost,
            style=part_cue.style,
            speed=part_cue.speed,
            use_speaker_boost=base_style.use_speaker_boost,
        )
        part_path = parts_dir / f"speech_{speech_index:04d}{output_path.suffix}"
        tts_client.synthesize(
            voice_id,
            _plain_tts_text(part_cue.directed_text),
            part_path,
            part_style,
            emotion_text=emotion_prompt_for_cue(part_cue),
        )
        apply_prosody_filter(part_path, part_cue.pace, part_cue.delivery)
        if first_speech is None:
            first_speech = part_path
            for duration in pending_leading_pauses:
                pause_index += 1
                pause_path = parts_dir / f"pause_{pause_index:04d}.wav"
                write_silence_like(first_speech, pause_path, duration)
                part_files.append(pause_path)
            pending_leading_pauses.clear()
        part_files.append(part_path)

    if not part_files:
        raise RuntimeError("没有可生成的评书片段。")
    combine_audio_files(part_files, output_path)


def _update_performance_progress(
    job_id: str,
    chunk_index: int,
    chunks_total: int,
    speech_index: int,
    speech_total: int,
) -> None:
    if not job_id or chunk_index <= 0 or chunks_total <= 0 or speech_total <= 1:
        return
    settings = get_settings()
    progress = 20 + int(((chunk_index - 1) + speech_index / speech_total) / chunks_total * 68)
    update_job(
        settings.workspace_path,
        job_id,
        status="generating",
        message=f"正在生成第 {chunk_index}/{chunks_total} 段的小句 {speech_index}/{speech_total}",
        progress=min(88, progress),
        chunks_done=max(0, chunk_index - 1),
    )


def _performance_units(text: str) -> list[dict[str, object]]:
    units: list[dict[str, object]] = []
    active_marker = ""
    token_re = re.compile(r"(\[[^\]\n]{1,16}\]|【[^】\n]{1,16}】|（[^）\n]{1,16}）|/[ \t]*|——|……+)")
    for token in token_re.split(text):
        if not token:
            continue
        marker = _classify_performance_token(token)
        if marker:
            if marker["type"] == "marker":
                active_marker = str(marker["marker"])
            else:
                units.append(marker)
            continue
        _append_speech_units(units, active_marker, token)
    return _merge_short_speech_units(units)


def _classify_performance_token(token: str) -> dict[str, object] | None:
    stripped = token.strip()
    if not stripped:
        return None
    if stripped.startswith("/"):
        return {"type": "pause", "duration": 0.45}
    if stripped == "——":
        return {"type": "pause", "duration": 0.8}
    if set(stripped) == {"…"}:
        return {"type": "pause", "duration": 1.15}

    if stripped[0] in "[【（(" and stripped[-1] in "]】）)":
        inner = stripped[1:-1].strip(" \t。．.，,、！!？?：:；;…—-")
        if inner in {"慢", "慢一点", "悬念"}:
            return {"type": "marker", "marker": "[慢]"}
        if inner in {"快", "快一点", "加快"}:
            return {"type": "marker", "marker": "[快]"}
        if inner in {"低声", "小声", "轻声", "压低", "轻一点"}:
            return {"type": "marker", "marker": "[低声]"}
        if inner in {"停", "停顿", "停一下"}:
            return {"type": "pause", "duration": 1.25}
    return None


def _append_speech_units(units: list[dict[str, object]], marker: str, text: str) -> None:
    normalized = re.sub(r"[ \t]*\n[ \t]*", "\n", text).strip()
    if not normalized:
        return
    for piece in _split_performance_text(normalized):
        marked_piece = f"{marker}\n{piece}" if marker else piece
        units.append({"type": "speech", "text": marked_piece})


def _split_performance_text(text: str, max_chars: int = 80) -> list[str]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    pieces: list[str] = []
    current = ""
    for line in lines:
        for sentence in [part.strip() for part in re.split(r"(?<=[。！？!?；;])", line) if part.strip()]:
            candidate = f"{current}\n{sentence}" if current else sentence
            if len(candidate) <= max_chars:
                current = candidate
                continue
            if current:
                pieces.append(current)
            if len(sentence) <= max_chars:
                current = sentence
            else:
                pieces.extend(sentence[i : i + max_chars] for i in range(0, len(sentence), max_chars))
                current = ""
    if current:
        pieces.append(current)
    return pieces


def _merge_short_speech_units(units: list[dict[str, object]], min_chars: int = 12) -> list[dict[str, object]]:
    merged: list[dict[str, object]] = []
    pending_speech: dict[str, object] | None = None
    pending_pauses: list[dict[str, object]] = []

    for unit in units:
        if unit["type"] == "pause":
            if pending_speech is not None and len(str(pending_speech["text"]).strip()) < min_chars:
                pending_pauses.append(unit)
            else:
                if pending_speech is not None:
                    merged.append(pending_speech)
                    pending_speech = None
                merged.append(unit)
            continue

        if pending_speech is None:
            pending_speech = dict(unit)
            continue

        if len(str(pending_speech["text"]).strip()) < min_chars:
            pause_hint = " …… " if pending_pauses else "\n"
            pending_speech["text"] = f"{pending_speech['text']}{pause_hint}{unit['text']}"
            pending_pauses.clear()
        else:
            merged.append(pending_speech)
            merged.extend(pending_pauses)
            pending_pauses.clear()
            pending_speech = dict(unit)

    if pending_speech is not None:
        merged.append(pending_speech)
    merged.extend(pending_pauses)
    return merged


def _plain_tts_text(text: str) -> str:
    text = re.sub(r"<break\s+time=\"[^\"]+\"\s*/>", "，", text)
    text = re.sub(r"\[(?:short\s+pause|long\s+pause|pause)\]", "，", text, flags=re.IGNORECASE)
    text = re.sub(r"\[[^\]]+\]", "", text)
    text = text.replace(" / ", "，").replace("/", "，")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _strip_embedded_style_prompts(text: str) -> str:
    cue_words = "评书|说书|有声书|聊天腔|语速|节奏|停顿|悬念|低声|轻声|正常|慢|快|紧张|惊讶|声调|声音|情绪"
    pattern = re.compile(rf"^[ \t]*[\(（][^\n\)）]{{0,260}}(?:{cue_words})[^\n\)）]{{0,260}}[\)）][ \t]*", re.MULTILINE)
    previous = None
    cleaned = text
    while previous != cleaned:
        previous = cleaned
        cleaned = pattern.sub("", cleaned)
    return cleaned.strip()


def _chunk_limit(job: dict, default_max_chars: int) -> int:
    limit = int(job.get("max_chars") or default_max_chars)
    if job.get("provider") == "voxcpm":
        return min(limit, 180)
    if job.get("provider") == "indextts2":
        if _is_remote_indextts2():
            return min(limit, 180)
        return min(limit, 60)
    if job.get("pingshu_performance") or normalize_mode(job.get("pingshu_mode", "none")) != "none":
        return min(limit, 500)
    return limit


def _source_chunk_limit(job: dict, default_max_chars: int) -> int:
    limit = int(job.get("max_chars") or default_max_chars)
    if normalize_mode(job.get("pingshu_mode", "none")) != "none":
        return min(limit, 800)
    return _chunk_limit(job, default_max_chars)


def _is_remote_indextts2() -> bool:
    return _is_remote_url(get_settings().indextts2_server_url)


def _is_remote_url(server_url: str) -> bool:
    host = (urlparse(server_url).hostname or "").lower()
    return host not in {"", "127.0.0.1", "localhost", "::1"}


def _job_for_display(job: dict) -> dict:
    view = dict(job)
    view["message"] = _job_message(job)
    provider = str(view.get("provider") or "")
    if provider == "voxcpm":
        view["provider_label"] = "VoxCPM2 表演引擎"
    elif provider == "indextts2":
        view["provider_label"] = "远程 IndexTTS2" if _is_remote_indextts2() else "本地 IndexTTS2"
    elif provider == "demo":
        view["provider_label"] = "静音测试"
    elif provider == "elevenlabs":
        view["provider_label"] = "云端生成"
    else:
        view["provider_label"] = "生成任务"
    return view


def _job_message(job: dict) -> str:
    if job["status"] == "error":
        return "音频未生成。错误详情保存在本机的任务记录中。"
    text = str(job.get("message") or "")
    separator = text.find("：")
    prefix = text[:separator] if separator >= 0 else ""
    if separator >= 0 and "第" in prefix and "段" in prefix:
        return prefix
    return text


def _load_or_404(job_id: str) -> dict:
    settings = get_settings()
    try:
        return load_job(settings.workspace_path, job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Job not found") from exc
