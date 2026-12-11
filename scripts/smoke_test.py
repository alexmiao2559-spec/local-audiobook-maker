"""Build, continue, retry, and download a demo audiobook through the web app."""

import io
import os
import sys
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def job_status(client: TestClient, job_url: str) -> dict:
    response = client.get(f"/api{job_url}")
    response.raise_for_status()
    job = response.json()
    assert job["status"] == "done", job["message"]
    assert job["provider"] == "demo"
    return job


def main() -> None:
    from app.main import app

    sample = ROOT / "samples" / "wooden-seed.txt"
    with TemporaryDirectory(prefix="audiobook-smoke-") as workspace:
        os.environ["WORKSPACE_DIR"] = workspace
        with TestClient(app) as client:
            home = client.get("/")
            home.raise_for_status()
            assert "静音示例" in home.text

            response = client.post(
                "/jobs",
                data={"provider": "demo", "preview_chunks": "1"},
                files={"book": (sample.name, sample.read_bytes(), "text/plain")},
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

            assert client.get(job_url).is_success
            output = client.get(f"{job_url}/download/{job['output_file']}")
            output.raise_for_status()
            with wave.open(io.BytesIO(output.content), "rb") as recording:
                assert recording.getnframes() > 0
                assert set(recording.readframes(recording.getnframes())) == {0}
            assert client.get(f"{job_url}/download/missing.wav").status_code == 404
    print("OK – sample upload, preview, continuation, retry, and silent WAV download")


if __name__ == "__main__":
    main()
