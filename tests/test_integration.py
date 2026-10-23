"""End-to-end integration test using a real synthetic video generated via ffmpeg."""

import json
import subprocess
from pathlib import Path

import httpx
import pytest
from screencast_digest.cli import parse_args, run_pipeline


@pytest.fixture(scope="module")
def sample_video(tmp_path_factory) -> Path:
    """Generate a 4-second synthetic mp4 video with 2 scenes and audio using ffmpeg."""
    tmp_dir = tmp_path_factory.mktemp("media")
    video_path = tmp_dir / "sample_screencast.mp4"

    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=4:size=320x240:rate=10",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=1000:duration=4",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(video_path),
    ]

    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0 or not video_path.is_file():
        pytest.skip(f"ffmpeg could not generate synthetic video: {res.stderr.decode()}")

    return video_path


def test_full_pipeline_with_mocked_mistral(sample_video, tmp_path, monkeypatch):
    """Test full pipeline end-to-end with real video and mocked Mistral responses."""
    output_md = tmp_path / "result_digest.md"
    output_json = tmp_path / "result_digest.json"

    def mock_post(self, url, *args, **kwargs):
        url_str = str(url)
        if "/v1/audio/transcriptions" in url_str:
            return httpx.Response(
                status_code=200,
                json={
                    "text": "Тестовая речь скринкаста.",
                    "segments": [
                        {"start": 0.5, "end": 3.0, "text": "Тестовая речь скринкаста."}
                    ],
                },
            )
        elif "/v1/chat/completions" in url_str:
            body = kwargs.get("json", {})
            model = body.get("model", "")
            if "pixtral" in model:
                return httpx.Response(
                    status_code=200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "content": "На экране отображается тестовая таблица цветов."
                                }
                            }
                        ]
                    },
                )
            else:
                return httpx.Response(
                    status_code=200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "content": "- Продемонстрирован тестовый экран.\n- Озвучены комментарии."
                                }
                            }
                        ]
                    },
                )
        return httpx.Response(status_code=404)

    monkeypatch.setattr(httpx.Client, "post", mock_post)

    args = parse_args(
        [
            str(sample_video),
            "-o",
            str(output_md),
            "--json",
            "--keep-temp",
            "--api-key",
            "fake_mistral_api_key",
        ]
    )

    exit_code = run_pipeline(args)
    assert exit_code == 0

    # Verify Markdown file was written
    assert output_md.is_file()
    content = output_md.read_text(encoding="utf-8")
    assert "# 🎬 Дайджест скринкаста: sample_screencast.mp4" in content
    assert "## 📌 Резюме скринкаста (TL;DR)" in content
    assert "## ⏱ Детальная хронология действий" in content
    assert "На экране отображается тестовая таблица цветов." in content
    assert "Тестовая речь скринкаста." in content

    # Verify JSON file was written
    assert output_json.is_file()
    data = json.loads(output_json.read_text(encoding="utf-8"))
    assert data["video"] == "sample_screencast.mp4"
    assert data["duration"] >= 3.5
    assert len(data["scenes"]) >= 1

    # Verify artifacts directory was kept
    artifacts_dir = sample_video.parent / f"{sample_video.stem}_artifacts"
    assert artifacts_dir.is_dir()
    mp3_file = artifacts_dir / f"{sample_video.stem}.mp3"
    assert mp3_file.is_file()
    frames_dir = artifacts_dir / "frames"
    assert frames_dir.is_dir()
    frames = list(frames_dir.glob("*.jpg"))
    assert len(frames) >= 1
