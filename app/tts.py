from __future__ import annotations

import mimetypes
import re
import subprocess
import wave
from pathlib import Path
from urllib.parse import urlparse

import httpx
import imageio_ffmpeg

from app.emotion import NarrationStyle


class TtsError(RuntimeError):
    pass


class ElevenLabsClient:
    def __init__(self, api_key: str, model_id: str) -> None:
        if not api_key:
            raise TtsError("当前选择的是 ElevenLabs，但没有配置 ELEVENLABS_API_KEY。请选择“本地 IndexTTS2”即可免费本地生成。")
        self.api_key = api_key
        self.model_id = model_id
        self.base_url = "https://api.elevenlabs.io"

    def clone_voice(self, name: str, sample_paths: list[Path]) -> str:
        if not sample_paths:
            raise TtsError("Upload at least one clean voice sample or provide an existing voice_id.")

        handles = []
        files = []
        try:
            for sample_path in sample_paths:
                handle = sample_path.open("rb")
                handles.append(handle)
                content_type = mimetypes.guess_type(sample_path.name)[0] or "application/octet-stream"
                files.append(("files", (sample_path.name, handle, content_type)))

            data = {
                "name": name or "My audiobook voice",
                "description": "Personal authorized voice for private family audiobook generation.",
                "remove_background_noise": "true",
            }
            with httpx.Client(timeout=120) as client:
                response = client.post(
                    f"{self.base_url}/v1/voices/add",
                    headers={"xi-api-key": self.api_key},
                    data=data,
                    files=files,
                )
            if response.status_code >= 400:
                raise TtsError(f"Voice cloning failed: {response.status_code} {response.text}")
            payload = response.json()
            voice_id = payload.get("voice_id")
            if not voice_id:
                raise TtsError(f"Voice cloning response did not include voice_id: {payload}")
            return voice_id
        finally:
            for handle in handles:
                handle.close()

    def synthesize(
        self,
        voice_id: str,
        text: str,
        output_path: Path,
        style: NarrationStyle,
        emotion_text: str = "",
    ) -> None:
        payload = {
            "text": text,
            "model_id": self.model_id,
            "voice_settings": {
                "stability": style.stability,
                "similarity_boost": style.similarity_boost,
                "style": style.style,
                "speed": style.speed,
                "use_speaker_boost": style.use_speaker_boost,
            },
        }
        with httpx.Client(timeout=180) as client:
            response = client.post(
                f"{self.base_url}/v1/text-to-speech/{voice_id}",
                headers={
                    "xi-api-key": self.api_key,
                    "accept": "audio/mpeg",
                    "content-type": "application/json",
                },
                json=payload,
            )
        if response.status_code >= 400:
            raise TtsError(f"TTS failed: {response.status_code} {response.text}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(response.content)


class DemoSilentClient:
    """No-key provider used to test the book pipeline without spending TTS credits."""

    def clone_voice(self, name: str, sample_paths: list[Path]) -> str:
        return "demo-silent-voice"

    def synthesize(
        self,
        voice_id: str,
        text: str,
        output_path: Path,
        style: NarrationStyle,
        emotion_text: str = "",
    ) -> None:
        duration_seconds = max(1.0, min(20.0, len(text) / 180.0 / max(0.7, style.speed)))
        sample_rate = 22050
        frames = int(duration_seconds * sample_rate)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(output_path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            wav.writeframes(b"\x00\x00" * frames)


class IndexTTS2Client:
    def __init__(self, server_url: str) -> None:
        self.server_url = server_url.rstrip("/")
        self.remote_file_api = _is_remote_url(self.server_url)

    def clone_voice(self, name: str, sample_paths: list[Path]) -> str:
        if not sample_paths:
            raise TtsError("IndexTTS2 needs one clean local reference audio file.")
        return str(_prepare_indextts2_reference(sample_paths[0]))

    def synthesize(
        self,
        voice_id: str,
        text: str,
        output_path: Path,
        style: NarrationStyle,
        emotion_text: str = "",
    ) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        speaker_audio = _prepare_indextts2_reference(Path(voice_id))
        if self.remote_file_api:
            self._synthesize_remote_file(speaker_audio, text, output_path, style, emotion_text)
            return

        payload = {
            "text": text,
            "speaker_audio": str(speaker_audio),
            "output_path": str(output_path),
            "emo_text": emotion_text,
            "emo_alpha": max(0.25, min(0.9, style.style)),
            "use_random": False,
        }
        with httpx.Client(timeout=1800) as client:
            response = client.post(f"{self.server_url}/synthesize", json=payload)
        if response.status_code >= 400:
            raise TtsError(f"IndexTTS2 failed: {response.status_code} {response.text}")

    def _synthesize_remote_file(
        self,
        speaker_audio: Path,
        text: str,
        output_path: Path,
        style: NarrationStyle,
        emotion_text: str,
    ) -> None:
        with speaker_audio.open("rb") as handle:
            files = {
                "speaker_audio": (
                    speaker_audio.name,
                    handle,
                    mimetypes.guess_type(speaker_audio.name)[0] or "audio/wav",
                )
            }
            data = {
                "text": text,
                "emo_text": emotion_text,
                "emo_alpha": str(max(0.25, min(0.9, style.style))),
                "use_random": "false",
            }
            with httpx.Client(timeout=1800) as client:
                response = client.post(f"{self.server_url}/synthesize-file", data=data, files=files)

        if response.status_code >= 400:
            raise TtsError(f"Remote IndexTTS2 failed: {response.status_code} {response.text}")
        output_path.write_bytes(response.content)
        if not output_path.exists() or output_path.stat().st_size == 0:
            raise TtsError("Remote IndexTTS2 returned an empty audio file.")


def _prepare_indextts2_reference(path: Path) -> Path:
    if not path.exists():
        raise TtsError(f"IndexTTS2 reference audio not found: {path}")

    if path.suffix.lower() == ".wav":
        return path

    cache_dir = path.parent / "_indextts2_refs"
    cache_dir.mkdir(parents=True, exist_ok=True)
    wav_path = cache_dir / f"{path.stem}.wav"
    if wav_path.exists() and wav_path.stat().st_size > 0 and wav_path.stat().st_mtime >= path.stat().st_mtime:
        return wav_path

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-ac",
        "1",
        "-ar",
        "24000",
        "-sample_fmt",
        "s16",
        str(wav_path),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        raise TtsError(f"无法把参考音频转换为 IndexTTS2 可用的 WAV：{detail}") from exc

    if not wav_path.exists() or wav_path.stat().st_size == 0:
        raise TtsError("参考音频转换失败：没有生成 WAV 文件。")
    return wav_path


class VoxCPMClient:
    def __init__(self, server_url: str) -> None:
        self.server_url = server_url.rstrip("/")
        self.reference_text = ""

    def set_reference_text(self, text: str) -> None:
        self.reference_text = _clean_reference_text(text)

    def clone_voice(self, name: str, sample_paths: list[Path]) -> str:
        if not sample_paths:
            raise TtsError("VoxCPM2 needs one clean local reference audio file.")
        return str(_prepare_indextts2_reference(sample_paths[0]))

    def synthesize(
        self,
        voice_id: str,
        text: str,
        output_path: Path,
        style: NarrationStyle,
        emotion_text: str = "",
    ) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        speaker_audio = _prepare_indextts2_reference(Path(voice_id))
        style_prompt = _voxcpm_style_prompt(emotion_text, style)
        with speaker_audio.open("rb") as handle:
            files = {
                "speaker_audio": (
                    speaker_audio.name,
                    handle,
                    mimetypes.guess_type(speaker_audio.name)[0] or "audio/wav",
                )
            }
            data = {
                "text": text,
                "style_prompt": style_prompt,
                "reference_text": self.reference_text,
                "cfg_value": "2.2",
                "inference_timesteps": "12",
            }
            with httpx.Client(timeout=1800) as client:
                response = client.post(f"{self.server_url}/synthesize-file", data=data, files=files)
                if response.status_code >= 500 and self.reference_text:
                    handle.seek(0)
                    files = {
                        "speaker_audio": (
                            speaker_audio.name,
                            handle,
                            mimetypes.guess_type(speaker_audio.name)[0] or "audio/wav",
                        )
                    }
                    fallback_data = dict(data)
                    fallback_data["reference_text"] = ""
                    response = client.post(f"{self.server_url}/synthesize-file", data=fallback_data, files=files)

        if response.status_code >= 400:
            raise TtsError(f"Remote VoxCPM2 failed: {response.status_code} {response.text}")
        output_path.write_bytes(response.content)
        if not output_path.exists() or output_path.stat().st_size == 0:
            raise TtsError("Remote VoxCPM2 returned an empty audio file.")


def _voxcpm_style_prompt(emotion_text: str, style: NarrationStyle) -> str:
    prompt = emotion_text.strip()
    if not prompt:
        prompt = "中文说书式有声书，聊天腔，情绪自然，有停顿和起伏。"
    if style.speed < 0.92:
        prompt += " 语速偏慢，停顿明显。"
    elif style.speed > 1.04:
        prompt += " 语速偏快，动作感强。"
    if style.style >= 0.8:
        prompt += " 表演感更强，重音清楚。"
    return prompt


def _clean_reference_text(text: str) -> str:
    cleaned = re.sub(r"[\[【（(]\s*(正常|慢|快|低声|轻声|紧张|惊讶|停顿)\s*[\]】）)]", "", text)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _is_remote_url(server_url: str) -> bool:
    host = (urlparse(server_url).hostname or "").lower()
    return host not in {"", "127.0.0.1", "localhost", "::1"}
