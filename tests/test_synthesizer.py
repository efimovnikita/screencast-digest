"""Unit tests for synthesizer and markdown formatting."""

from screencast_digest.scenes import SceneInfo
from screencast_digest.synthesizer import (
    build_timeline_text,
    format_markdown,
    match_audio_to_scenes,
)


def test_match_audio_to_scenes_point_and_overlap():
    """Test matching speech segments: point hits, overlapping boundaries, and silent scenes."""
    scenes = [
        SceneInfo(index=1, start_time=0.0, end_time=10.0, midpoint_time=5.0),
        SceneInfo(index=2, start_time=10.0, end_time=20.0, midpoint_time=15.0),
        SceneInfo(index=3, start_time=20.0, end_time=30.0, midpoint_time=25.0),
    ]

    segments = [
        # Exactly inside Scene 1
        {"start": 1.0, "end": 4.0, "text": "Добро пожаловать."},
        # Overlaps Scene 1 and Scene 2 boundary [8.0, 12.0]
        {"start": 8.0, "end": 12.0, "text": "Мы начинаем демонстрацию."},
        # Exactly inside Scene 2
        {"start": 13.0, "end": 18.0, "text": "Вот открыт терминал."},
        # Scene 3 has no audio
    ]

    cards = match_audio_to_scenes(scenes, segments)
    assert len(cards) == 3

    # Scene 1 gets speech from 1-4s and 8-12s
    assert cards[0]["index"] == 1
    assert "Добро пожаловать." in cards[0]["voice_text"]
    assert "Мы начинаем демонстрацию." in cards[0]["voice_text"]

    # Scene 2 gets speech from 8-12s and 13-18s
    assert cards[1]["index"] == 2
    assert "Мы начинаем демонстрацию." in cards[1]["voice_text"]
    assert "Вот открыт терминал." in cards[1]["voice_text"]

    # Scene 3 has no voice
    assert cards[2]["index"] == 3
    assert cards[2]["voice_text"] is None


def test_match_audio_exact_boundary():
    """Test that segment strictly ending at scene start does not falsely bleed into next scene."""
    scenes = [
        SceneInfo(index=1, start_time=0.0, end_time=5.0, midpoint_time=2.5),
        SceneInfo(index=2, start_time=5.0, end_time=10.0, midpoint_time=7.5),
    ]
    segments = [
        {"start": 0.0, "end": 5.0, "text": "Первая часть."},
    ]
    cards = match_audio_to_scenes(scenes, segments)
    assert cards[0]["voice_text"] == "Первая часть."
    assert cards[1]["voice_text"] is None


def test_build_timeline_text():
    """Test building plain text timeline."""
    cards = [
        {
            "start_time": 0.0,
            "end_time": 5.0,
            "screen_description": "Открыта IDE с кодом",
            "voice_text": "Привет всем",
        },
        {
            "start_time": 5.0,
            "end_time": 10.0,
            "screen_description": "Терминал",
            "voice_text": None,
        },
    ]
    timeline = build_timeline_text(cards)
    assert "[00:00 - 00:05]" in timeline
    assert "Экран: Открыта IDE с кодом" in timeline
    assert "Голос: Привет всем" in timeline
    assert "[00:05 - 00:10]" in timeline
    assert "(голос отсутствует)" in timeline


def test_format_markdown_structure():
    """Test complete Markdown structure including headers and card sections."""
    scene_cards = [
        {
            "index": 1,
            "start_time": 0.0,
            "end_time": 15.0,
            "screen_description": "Открыт VS Code с файлом main.py",
            "voice_text": "Запускаем проект",
        },
        {
            "index": 2,
            "start_time": 15.0,
            "end_time": 35.0,
            "screen_description": "Браузер с документацией",
            "voice_text": None,
        },
    ]

    summary = "- Запуск и настройка окружения.\n- Проверка документации API."
    md = format_markdown(
        video_filename="demo.mp4",
        duration_seconds=35.0,
        summary=summary,
        scene_cards=scene_cards,
    )

    # Check required headings and sections
    assert "# 🎬 Дайджест скринкаста: demo.mp4" in md
    assert "## 📌 Резюме скринкаста (TL;DR)" in md
    assert "## ⏱ Детальная хронология действий" in md
    assert summary in md

    # Check card contents
    assert "### [00:00 - 00:15]" in md
    assert "👁 **Экран:** Открыт VS Code с файлом main.py" in md
    assert '🎙 **Голос:** "Запускаем проект"' in md

    assert "### [00:15 - 00:35]" in md
    assert "👁 **Экран:** Браузер с документацией" in md
    assert "🎙 **Голос:** *(голос отсутствует)*" in md
