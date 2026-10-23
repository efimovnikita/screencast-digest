"""Unit tests for scene detection, filtering, and downsampling logic."""

import pytest
from screencast_digest.scenes import (
    calculate_midpoint,
    downsample_scenes,
    filter_scenes_by_interval,
)


def test_calculate_midpoint():
    """Test midpoint calculation for various intervals."""
    assert calculate_midpoint(0.0, 10.0) == 5.0
    assert calculate_midpoint(2.5, 7.5) == 5.0
    assert calculate_midpoint(1.234, 5.678) == 3.456


def test_filter_scenes_by_min_interval_merges_close_scenes():
    """Test that scenes closer than min_interval (2.0s) are merged."""
    # Scenes at 0-1s, 1-2.5s, 2.5-6s.
    # 0 to 1 is 1s (<2s) -> merged with 1-2.5s into 0-2.5s.
    # 2.5 is >= 2.0s away from 0.0s -> 2.5-6s forms next scene.
    raw_scenes = [
        (0.0, 1.0),
        (1.0, 2.5),
        (2.5, 6.0),
    ]
    filtered = filter_scenes_by_interval(raw_scenes, min_interval=2.0)
    assert len(filtered) == 2
    assert filtered[0] == (0.0, 2.5)
    assert filtered[1] == (2.5, 6.0)


def test_filter_scenes_trailing_short_scene_merged():
    """Test that a trailing scene with duration < min_interval is merged back."""
    raw_scenes = [
        (0.0, 3.0),
        (3.0, 3.5),  # only 0.5s long
    ]
    filtered = filter_scenes_by_interval(raw_scenes, min_interval=2.0)
    assert len(filtered) == 1
    assert filtered[0] == (0.0, 3.5)


def test_filter_scenes_empty_or_single():
    """Test filter with empty or single scene list."""
    assert filter_scenes_by_interval([]) == []
    assert filter_scenes_by_interval([(0.0, 1.0)], min_interval=2.0) == [(0.0, 1.0)]


def test_downsample_scenes_respects_max_frames():
    """Test downsampling 50 scenes down to at most 35 scenes, preserving edges."""
    # 50 contiguous 2-second scenes
    scenes = [(float(i * 2), float((i + 1) * 2)) for i in range(50)]
    assert len(scenes) == 50

    sampled = downsample_scenes(scenes, max_frames=35)
    assert len(sampled) <= 35
    assert len(sampled) == 35

    # First and last scenes must strictly be preserved
    assert sampled[0] == scenes[0]
    assert sampled[-1] == scenes[-1]

    # Monotonically increasing start timestamps
    starts = [s[0] for s in sampled]
    assert starts == sorted(starts)
    assert len(set(starts)) == len(starts)


def test_downsample_scenes_smaller_than_max():
    """Test that downsampling does not modify lists smaller than max_frames."""
    scenes = [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0)]
    sampled = downsample_scenes(scenes, max_frames=35)
    assert sampled == scenes


def test_downsample_scenes_edge_cases():
    """Test edge cases for max_frames: 1 or 0."""
    scenes = [(0.0, 2.0), (2.0, 4.0)]
    assert downsample_scenes(scenes, max_frames=1) == [(0.0, 2.0)]
    assert downsample_scenes(scenes, max_frames=0) == scenes
