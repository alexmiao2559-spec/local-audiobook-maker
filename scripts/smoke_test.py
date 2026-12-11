"""Build, continue, retry, and download a demo audiobook through the web app."""

import io
import os
import subprocess
import sys
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
STATUS_FIELDS = {"status", "progress", "message", "chunks_done", "chunks_total"}


def job_status(client: TestClient, job_url: str) -> dict:
    response = client.get(f"/api{job_url}")
    response.raise_for_status()
    job = response.json()
    assert job["status"] == "done", job["message"]
    assert job.keys() == STATUS_FIELDS
    return job


def check_reference_audio(workspace: Path) -> bytes:
    from app.tts import TtsError, _prepare_indextts2_reference, _reference_ffmpeg

    version_result = subprocess.CompletedProcess(["ffmpeg", "-version"], 0, "ffmpeg version 8.0.1\n", "")
    with patch("app.tts.imageio_ffmpeg.get_ffmpeg_exe", return_value="ffmpeg"), \
         patch("app.tts.subprocess.run", return_value=version_result):
        try:
            _reference_ffmpeg()
        except TtsError:
            pass
        else:
            raise AssertionError("An outdated FFmpeg version was accepted")

    original = workspace / "reference.wav"
    with wave.open(str(original), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\x00\x00" * 320)
    with patch("app.tts.subprocess.run", wraps=subprocess.run) as command_runner:
        converted = _prepare_indextts2_reference(original)
        command = command_runner.call_args.args[0]
        assert command[command.index("-protocol_whitelist") + 1] == "file"
        demuxers = command[command.index("-format_whitelist") + 1].split(",")
        assert "wav" in demuxers and "hls" not in demuxers and "concat" not in demuxers
    with wave.open(str(converted), "rb") as recording:
        assert recording.getframerate() == 24000
        assert recording.getnframes() > 0
    assert _prepare_indextts2_reference(converted) == converted
    return original.read_bytes()


def main() -> None:
    from app.main import app
    from scripts.voxcpm_remote_server import app as model_server

    sample = ROOT / "samples" / "wooden-seed.txt"
    with TemporaryDirectory(prefix="audiobook-smoke-") as workspace:
        os.environ["WORKSPACE_DIR"] = workspace
        reference = check_reference_audio(Path(workspace))
        with TestClient(app) as client:
            home = client.get("/")
            home.raise_for_status()
            assert "静音示例" in home.text
            assert client.get("/static/style.css").headers["content-type"].startswith("text/css")

            response = client.post(
                "/jobs",
                data={"provider": "demo", "preview_chunks": "1", "voice_reference_text": "Synthetic reference"},
                files={
                    "book": (sample.name, sample.read_bytes(), "text/plain"),
                    "voice_samples": ("reference.wav", reference, "audio/wav"),
                },
                follow_redirects=False,
            )
            assert response.status_code == 303, response.text
            job_url = response.headers["location"]
            assert job_status(client, job_url)["chunks_total"] == 1

            for operation in ("continue", "retry"):
                response = client.post(f"{job_url}/{operation}", follow_redirects=False)
                assert response.status_code == 303, response.text
                job = job_status(client, job_url)
                assert job["chunks_done"] >= 2

            page = client.get(job_url)
            page.raise_for_status()
            assert "静音测试" in page.text and "Synthetic reference" not in page.text
            output = client.get(f"{job_url}/download/{sample.stem}.wav")
            output.raise_for_status()
            with wave.open(io.BytesIO(output.content), "rb") as recording:
                assert recording.getnframes() > 0
                assert set(recording.readframes(recording.getnframes())) == {0}
            assert client.get(f"{job_url}/download/missing.wav").status_code == 404
            unsupported = client.post(
                "/jobs",
                files={
                    "book": (sample.name, sample.read_bytes(), "text/plain"),
                    "voice_samples": ("reference.txt", b"plain text", "text/plain"),
                },
            )
            assert unsupported.status_code == 400

        with TestClient(model_server) as client:
            health = client.get("/health")
            health.raise_for_status()
            assert health.json().keys() == {"ok", "engine", "model", "cuda_available"}
    print("OK – sample upload, preview, continuation, retry, and silent WAV download")


if __name__ == "__main__":
    main()
