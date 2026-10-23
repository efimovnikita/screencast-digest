"""Media utilities for probing video/audio and extracting audio tracks using ffprobe and ffmpeg."""

import json
import logging
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def format_timestamp(seconds: float) -> str:
    """Format seconds into MM:SS or HH:MM:SS format."""
    total_sec = max(0, int(seconds))
    hours = total_sec // 3600
    minutes = (total_sec % 3600) // 60
    secs = total_sec % 60
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def get_video_info(video_path: str | Path) -> Dict[str, Any]:
    """Inspect video using ffprobe to detect duration and audio presence.

    Returns:
        dict with keys:
            - duration (float): duration in seconds
            - has_audio (bool): True if at least one audio stream is present
            - has_video (bool): True if at least one video stream is present
            - streams (list): raw stream details
    """
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type,duration",
        "-of",
        "json",
        str(path),
    ]

    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
    except FileNotFoundError as err:
        raise RuntimeError("ffprobe is not installed or not in PATH") from err
    except subprocess.CalledProcessError as err:
        raise RuntimeError(
            f"ffprobe failed to inspect {path}: {err.stderr.strip()}"
        ) from err

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as err:
        raise RuntimeError(f"Failed to parse ffprobe JSON output: {err}") from err

    streams = data.get("streams", [])
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    has_video = any(s.get("codec_type") == "video" for s in streams)

    duration_str = data.get("format", {}).get("duration")
    duration: float = 0.0

    if duration_str is not None:
        try:
            duration = float(duration_str)
        except (ValueError, TypeError):
            duration = 0.0

    if duration <= 0.0:
        for s in streams:
            s_dur = s.get("duration")
            if s_dur:
                try:
                    duration = max(duration, float(s_dur))
                except (ValueError, TypeError):
                    pass

    return {
        "duration": duration,
        "has_audio": has_audio,
        "has_video": has_video,
        "streams": streams,
    }


def extract_audio(
    video_path: str | Path,
    output_audio_path: Optional[str | Path] = None,
) -> Optional[Path]:
    """Extract audio track from video to MP3 using ffmpeg.

    Returns:
        Path to output MP3 file if audio is present and successfully extracted,
        or None if no audio track is found or extraction fails.
    """
    path = Path(video_path)
    info = get_video_info(path)
    if not info["has_audio"]:
        logger.info("Video %s has no audio stream.", path.name)
        return None

    if output_audio_path is None:
        out_path = path.with_suffix(".mp3")
    else:
        out_path = Path(output_audio_path)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-vn",
        "-acodec",
        "libmp3lame",
        "-q:a",
        "4",
        str(out_path),
    ]

    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
    except FileNotFoundError as err:
        raise RuntimeError("ffmpeg is not installed or not in PATH") from err
    except subprocess.CalledProcessError as err:
        logger.warning("ffmpeg audio extraction failed: %s", err.stderr.strip())
        return None

    if out_path.is_file() and out_path.stat().st_size > 0:
        return out_path

    logger.warning("Audio extraction produced missing or empty file: %s", out_path)
    return None


def check_audio_has_sound(audio_path: str | Path, threshold_db: float = -60.0) -> bool:
    """Check if audio contains actual audible sound above threshold_db using ffmpeg volumedetect.

    Returns False if audio is complete silence (e.g. -91.0 dB digital zero), True otherwise.
    """
    import re

    path = Path(audio_path)
    if not path.is_file():
        return False

    cmd = [
        "ffmpeg",
        "-i",
        str(path),
        "-af",
        "volumedetect",
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        match = re.search(r"max_volume:\s*(-?[\d\.]+)\s*dB", proc.stderr)
        if match:
            max_vol = float(match.group(1))
            return max_vol > threshold_db
    except Exception as err:
        logger.warning("Could not detect audio volume: %s", err)

    return True
