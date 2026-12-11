from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import imageio_ffmpeg


def combine_audio_files(input_files: list[Path], output_path: Path) -> str:
    if not input_files:
        raise RuntimeError("No audio chunks were generated.")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if len(input_files) == 1:
        shutil.copyfile(input_files[0], output_path)
        return "single-file"

    if output_path.suffix.lower() == ".wav":
        _combine_wav_files(input_files, output_path)
        return "python-wave"

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        concat_file = output_path.parent / "concat_list.txt"
        concat_file.write_text(
            "\n".join(f"file '{path.as_posix()}'" for path in input_files),
            encoding="utf-8",
        )
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_file),
                "-c",
                "copy",
                str(output_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return "ffmpeg"

    # MP3 frame concatenation works in many players and keeps the app usable when ffmpeg is absent.
    # Install ffmpeg for cleaner metadata and stricter player compatibility.
    with output_path.open("wb") as out:
        for path in input_files:
            out.write(path.read_bytes())
    return "binary-fallback"


def write_silence_like(reference_file: Path, output_path: Path, duration_seconds: float) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(reference_file), "rb") as reference:
        params = reference.getparams()
        frame_rate = reference.getframerate()
        channels = reference.getnchannels()
        sample_width = reference.getsampwidth()

    frame_count = max(1, int(frame_rate * max(0.05, duration_seconds)))
    silent_frame = b"\x00" * channels * sample_width
    with wave.open(str(output_path), "wb") as out:
        out.setparams(params)
        out.writeframes(silent_frame * frame_count)


def apply_prosody_filter(audio_path: Path, pace: str, delivery: str) -> None:
    filters = _prosody_filters(audio_path, pace, delivery)
    if not filters:
        return

    with wave.open(str(audio_path), "rb") as wav:
        sample_rate = wav.getframerate()
        channels = wav.getnchannels()

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    temp_path = audio_path.with_name(f"{audio_path.stem}.prosody{audio_path.suffix}")
    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
        "-af",
        ",".join(filters),
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "-sample_fmt",
        "s16",
        str(temp_path),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    temp_path.replace(audio_path)


def _prosody_filters(audio_path: Path, pace: str, delivery: str) -> list[str]:
    with wave.open(str(audio_path), "rb") as wav:
        sample_rate = wav.getframerate()

    filters: list[str] = []
    if delivery == "whisper":
        lower_rate = max(8000, int(sample_rate * 0.93))
        filters.extend([f"asetrate={lower_rate}", f"aresample={sample_rate}", "volume=0.68"])

    if pace == "quick":
        filters.extend(["atempo=1.18", "volume=1.06"])
    elif pace == "slow":
        filters.append("atempo=0.86")
    return filters


def _combine_wav_files(input_files: list[Path], output_path: Path) -> None:
    with wave.open(str(input_files[0]), "rb") as first:
        params = first.getparams()
        frames = [first.readframes(first.getnframes())]

    for path in input_files[1:]:
        with wave.open(str(path), "rb") as wav:
            if wav.getparams()[:3] != params[:3]:
                raise RuntimeError("WAV chunks use different audio parameters.")
            frames.append(wav.readframes(wav.getnframes()))

    with wave.open(str(output_path), "wb") as out:
        out.setparams(params)
        for frame_bytes in frames:
            out.writeframes(frame_bytes)
