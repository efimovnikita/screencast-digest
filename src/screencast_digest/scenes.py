"""Scene detection and frame extraction using PySceneDetect and OpenCV."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
from scenedetect import SceneManager, open_video
from scenedetect.detectors import ContentDetector

logger = logging.getLogger(__name__)


@dataclass
class SceneInfo:
    """Metadata for a detected scene and its representative keyframe."""

    index: int
    start_time: float
    end_time: float
    midpoint_time: float
    image_path: Optional[Path] = None
    screen_description: Optional[str] = None


def calculate_midpoint(start: float, end: float) -> float:
    """Calculate the middle timestamp of a time interval."""
    return round((start + end) / 2.0, 3)


def filter_scenes_by_interval(
    scenes: List[Tuple[float, float]],
    min_interval: float = 2.0,
) -> List[Tuple[float, float]]:
    """Filter and merge scenes closer than min_interval seconds.

    Adjacent scenes whose start times or durations are within min_interval are merged
    to ensure each keyframe represents a distinct, sufficiently spaced interval.
    """
    if not scenes:
        return []

    filtered: List[Tuple[float, float]] = []
    for start, end in scenes:
        if not filtered:
            filtered.append((round(start, 3), round(end, 3)))
            continue

        prev_start, prev_end = filtered[-1]
        # Merge if interval between scene starts is less than min_interval
        # or previous scene duration was less than min_interval.
        if (start - prev_start) < min_interval or (prev_end - prev_start) < min_interval:
            filtered[-1] = (prev_start, max(prev_end, round(end, 3)))
        else:
            filtered.append((round(start, 3), round(end, 3)))

    # If the last scene ended up too short and there are earlier scenes, merge into the previous
    if len(filtered) > 1:
        last_start, last_end = filtered[-1]
        if (last_end - last_start) < min_interval:
            prev_start, _ = filtered[-2]
            filtered[-2] = (prev_start, last_end)
            filtered.pop()

    return filtered


def downsample_scenes(
    scenes: List[Tuple[float, float]],
    max_frames: int = 35,
) -> List[Tuple[float, float]]:
    """Uniformly downsample scenes to at most max_frames while preserving first and last scenes."""
    if len(scenes) <= max_frames or max_frames <= 0:
        return list(scenes)
    if max_frames == 1:
        return [scenes[0]]

    total = len(scenes)
    step = (total - 1) / (max_frames - 1)
    indices = [round(i * step) for i in range(max_frames)]
    indices[0] = 0
    indices[-1] = total - 1

    # Keep unique in strictly increasing order
    unique_indices: List[int] = []
    for idx in indices:
        if not unique_indices or idx > unique_indices[-1]:
            unique_indices.append(idx)

    return [scenes[i] for i in unique_indices]


def _tc_seconds(tc) -> float:
    """Safely extract seconds from a FrameTimecode object without deprecation warnings."""
    if hasattr(tc, "seconds"):
        return float(tc.seconds)
    if hasattr(tc, "get_seconds"):
        return float(tc.get_seconds())
    return float(tc)


def detect_raw_scenes(
    video_path: str | Path,
    threshold: float = 28.0,
) -> List[Tuple[float, float]]:
    """Detect raw scene change boundaries using PySceneDetect ContentDetector."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    video = open_video(str(path))
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=threshold))

    logger.info("Detecting scenes in %s (threshold=%.1f)...", path.name, threshold)
    scene_manager.detect_scenes(video)
    scene_list = scene_manager.get_scene_list()

    if not scene_list:
        total_sec = _tc_seconds(video.duration) if video.duration else 0.0
        return [(0.0, round(total_sec, 3))]

    result: List[Tuple[float, float]] = []
    for start_time, end_time in scene_list:
        result.append((round(_tc_seconds(start_time), 3), round(_tc_seconds(end_time), 3)))
    return result


def extract_scene_frames(
    video_path: str | Path,
    scenes: List[Tuple[float, float]],
    output_dir: Path,
) -> List[SceneInfo]:
    """Extract a representative keyframe (midpoint of scene) for each scene interval."""
    path = Path(video_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {path}")

    scene_infos: List[SceneInfo] = []

    try:
        for idx, (start, end) in enumerate(scenes, start=1):
            midpoint = calculate_midpoint(start, end)
            cap.set(cv2.CAP_PROP_POS_MSEC, midpoint * 1000.0)
            ret, frame = cap.read()

            if not ret:
                # Fallback to start timestamp
                cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
                ret, frame = cap.read()

            image_path: Optional[Path] = None
            if ret and frame is not None:
                image_path = output_dir / f"frame_{idx:03d}_{midpoint:06.1f}s.jpg"
                cv2.imwrite(str(image_path), frame)
            else:
                logger.warning("Could not extract frame for scene %d at %.2fs", idx, midpoint)

            scene_infos.append(
                SceneInfo(
                    index=idx,
                    start_time=start,
                    end_time=end,
                    midpoint_time=midpoint,
                    image_path=image_path,
                )
            )
    finally:
        cap.release()

    return scene_infos
