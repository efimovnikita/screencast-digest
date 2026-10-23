"""Synthesizer for correlating visual scene keyframes with audio transcripts into structured Markdown."""

from typing import Any, Dict, List, Optional

from screencast_digest.media import format_timestamp
from screencast_digest.scenes import SceneInfo


def match_audio_to_scenes(
    scenes: List[SceneInfo],
    segments: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Match transcribed audio segments to each scene interval based on time overlap.

    Returns a list of scene card dictionaries containing timestamps, screen descriptions,
    and correlated speech text.
    """
    cards: List[Dict[str, Any]] = []

    for scene in scenes:
        s_start = scene.start_time
        s_end = scene.end_time

        matching_texts: List[str] = []
        for seg in segments:
            seg_start = float(seg.get("start", 0.0))
            seg_end = float(seg.get("end", 0.0))
            text = str(seg.get("text", "")).strip()

            if not text:
                continue

            # Check overlap between [s_start, s_end] and [seg_start, seg_end]
            overlaps = (seg_start < s_end and seg_end > s_start) or (
                seg_start == seg_end and s_start <= seg_start <= s_end
            )
            if overlaps:
                matching_texts.append(text)

        voice_text = " ".join(matching_texts) if matching_texts else None

        cards.append(
            {
                "index": scene.index,
                "start_time": s_start,
                "end_time": s_end,
                "midpoint_time": scene.midpoint_time,
                "image_path": str(scene.image_path) if scene.image_path else None,
                "screen_description": scene.screen_description,
                "voice_text": voice_text,
            }
        )

    return cards


def build_timeline_text(scene_cards: List[Dict[str, Any]]) -> str:
    """Format scene cards into a plain-text chronological log suitable for LLM summarization."""
    lines: List[str] = []
    for card in scene_cards:
        t_start = format_timestamp(card["start_time"])
        t_end = format_timestamp(card["end_time"])
        screen = card.get("screen_description") or "(нет описания)"
        voice = card.get("voice_text") or "(голос отсутствует)"
        lines.append(f"[{t_start} - {t_end}]\nЭкран: {screen}\nГолос: {voice}\n")
    return "\n".join(lines)


def format_markdown(
    video_filename: str,
    duration_seconds: float,
    summary: str,
    scene_cards: List[Dict[str, Any]],
) -> str:
    """Format the complete digest as structured GitHub Flavored Markdown."""
    dur_str = format_timestamp(duration_seconds)
    total_scenes = len(scene_cards)

    sections: List[str] = [
        f"# 🎬 Дайджест скринкаста: {video_filename}\n",
        f"- **Файл:** `{video_filename}`",
        f"- **Длительность:** {dur_str}",
        f"- **Ключевых сцен:** {total_scenes}\n",
        "## 📌 Резюме скринкаста (TL;DR)\n",
        f"{summary.strip()}\n",
        "## ⏱ Детальная хронология действий\n",
    ]

    for card in scene_cards:
        t_start = format_timestamp(card["start_time"])
        t_end = format_timestamp(card["end_time"])
        screen_desc = card.get("screen_description") or "*(нет визуального описания)*"
        voice_desc = (
            f'"{card["voice_text"]}"'
            if card.get("voice_text")
            else "*(голос отсутствует)*"
        )

        card_md = [
            f"### [{t_start} - {t_end}]",
            f"👁 **Экран:** {screen_desc}",
            f"🎙 **Голос:** {voice_desc}\n",
        ]
        sections.append("\n".join(card_md))

    return "\n".join(sections)
