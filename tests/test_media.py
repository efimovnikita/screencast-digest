"""Unit tests for media inspection and audio extraction."""

import json
import subprocess
from pathlib import Path

import pytest
from screencast_digest.media import extract_audio, format_timestamp, get_video_info


def test_format_timestamp():
    """Test timestamp formatting."""
    assert format_timestamp(0) == "00:00"
    assert format_timestamp(59) == "00:59"
    assert format_timestamp(65) == "01:05"
    assert format_timestamp(3600) == "01:00:00"
    assert format_timestamp(3665) == "01:01:05"


def test_get_video_info_with_audio(monkeypatch, tmp_path):
    """Test parsing ffprobe metadata when audio stream is present."""
    test_video = tmp_path / "video_with_audio.mp4"
    test_video.write_text("dummy")

    mock_json = {
        "format": {"duration": "72.45"},
        "streams": [
            {"codec_type": "video", "duration": "72.45"},
            {"codec_type": "audio", "duration": "72.40"},
        ],
    }

    def mock_run(cmd, *args, **kwargs):
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=json.dumps(mock_json),
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", mock_run)

    info = get_video_info(test_video)
    assert info["duration"] == 72.45
    assert info["has_audio"] is True
    assert info["has_video"] is True


def test_get_video_info_no_audio(monkeypatch, tmp_path):
    """Test parsing ffprobe metadata when video has no audio stream."""
    test_video = tmp_path / "video_silent.mp4"
    test_video.write_text("dummy")

    mock_json = {
        "format": {"duration": "45.0"},
        "streams": [
            {"codec_type": "video", "duration": "45.0"},
        ],
    }

    def mock_run(cmd, *args, **kwargs):
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=json.dumps(mock_json),
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", mock_run)

    info = get_video_info(test_video)
    assert info["duration"] == 45.0
    assert info["has_audio"] is False
    assert info["has_video"] is True


def test_extract_audio_returns_none_if_no_audio(monkeypatch, tmp_path):
    """Test that extract_audio returns None directly if video has no audio track."""
    test_video = tmp_path / "silent.mp4"
    test_video.write_text("dummy")

    mock_json = {
        "format": {"duration": "10.0"},
        "streams": [{"codec_type": "video"}],
    }

    def mock_run(cmd, *args, **kwargs):
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=json.dumps(mock_json),
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", mock_run)

    result = extract_audio(test_video, tmp_path / "out.mp3")
    assert result is None


def test_extract_audio_success(monkeypatch, tmp_path):
    """Test successful audio extraction."""
    test_video = tmp_path / "sound.mp4"
    test_video.write_text("dummy")
    out_audio = tmp_path / "sound.mp3"

    mock_json = {
        "format": {"duration": "10.0"},
        "streams": [{"codec_type": "video"}, {"codec_type": "audio"}],
    }

    def mock_run(cmd, *args, **kwargs):
        # Create output file if ffmpeg is called
        if "ffmpeg" in cmd[0]:
            out_audio.write_bytes(b"fake_mp3_data")
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=json.dumps(mock_json) if "ffprobe" in cmd[0] else "",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", mock_run)

    result = extract_audio(test_video, out_audio)
    assert result == out_audio
    assert out_audio.is_file()
