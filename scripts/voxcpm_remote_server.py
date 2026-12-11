from __future__ import annotations

import os
import tempfile
import threading
from io import BytesIO
from pathlib import Path
from inspect import signature

import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response


MODEL_NAME = os.environ.get("VOXCPM_MODEL", "openbmb/VoxCPM2")

app = FastAPI(title="Remote VoxCPM2 Server")
_model = None
_lock = threading.Lock()


def get_model():
    global _model
    if _model is None:
        from voxcpm import VoxCPM

        _model = VoxCPM.from_pretrained(MODEL_NAME, load_denoiser=False)
    return _model


@app.get("/health")
def health() -> dict:
    try:
        import torch

        cuda_available = torch.cuda.is_available()
        cuda_device = torch.cuda.get_device_name(0) if cuda_available else ""
    except Exception:
        cuda_available = False
        cuda_device = ""
    return {
        "ok": True,
        "engine": "voxcpm2",
        "model": MODEL_NAME,
        "cuda_available": cuda_available,
        "cuda_device": cuda_device,
    }


@app.post("/synthesize-file")
async def synthesize_file(
    text: str = Form(...),
    style_prompt: str = Form(""),
    reference_text: str = Form(""),
    cfg_value: float = Form(2.2),
    inference_timesteps: int = Form(12),
    speaker_audio: UploadFile = File(...),
):
    prompt = style_prompt.strip()
    synthesis_text = f"({prompt}){text.strip()}" if prompt else text.strip()
    if not text.strip():
        raise HTTPException(status_code=400, detail="Text is required")

    with tempfile.TemporaryDirectory(prefix="voxcpm_") as temporary:
        reference_path = Path(temporary) / "reference.wav"
        reference_path.write_bytes(await speaker_audio.read())
        with _lock:
            model = get_model()
            kwargs = {
                "text": synthesis_text,
                "reference_wav_path": str(reference_path),
                "cfg_value": float(cfg_value),
                "inference_timesteps": int(inference_timesteps),
            }
            parameters = signature(model.generate).parameters
            if reference_text.strip() and "prompt_text" in parameters:
                kwargs["prompt_text"] = reference_text.strip()
                if "prompt_wav_path" in parameters:
                    kwargs["prompt_wav_path"] = str(reference_path)
            wav = model.generate(**kwargs)
        audio = BytesIO()
        sf.write(audio, wav, model.tts_model.sample_rate, format="WAV")
    return Response(
        audio.getvalue(),
        media_type="audio/wav",
        headers={"Cache-Control": "no-store"},
    )
