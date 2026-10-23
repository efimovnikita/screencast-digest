"""Unit tests for CLI argument parsing and pipeline invocation."""

import pytest
from screencast_digest.cli import parse_args, run_pipeline


def test_parse_args_defaults():
    """Test default arguments for CLI."""
    args = parse_args(["video.mp4"])
    assert args.video_path == "video.mp4"
    assert args.output is None
    assert args.max_frames == 35
    assert args.min_interval == 2.0
    assert args.keep_temp is False
    assert args.save_json is False
    assert args.verbose is False
    assert args.api_key is None


def test_parse_args_custom():
    """Test custom flags for CLI."""
    args = parse_args(
        [
            "input.mkv",
            "-o",
            "custom.md",
            "--max-frames",
            "10",
            "--min-interval",
            "5.0",
            "--keep-temp",
            "--json",
            "-v",
            "--api-key",
            "custom_key",
        ]
    )
    assert args.video_path == "input.mkv"
    assert args.output == "custom.md"
    assert args.max_frames == 10
    assert args.min_interval == 5.0
    assert args.keep_temp is True
    assert args.save_json is True
    assert args.verbose is True
    assert args.api_key == "custom_key"


def test_run_pipeline_missing_file():
    """Test run_pipeline returns 1 when video file does not exist."""
    args = parse_args(["non_existent_file.mp4"])
    code = run_pipeline(args)
    assert code == 1


def test_run_pipeline_missing_api_key(tmp_path, monkeypatch):
    """Test run_pipeline returns 1 when API key is missing."""
    video = tmp_path / "test.mp4"
    video.write_text("fake video")
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)

    args = parse_args([str(video)])
    code = run_pipeline(args)
    assert code == 1
