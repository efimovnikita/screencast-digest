"""Command-line interface for screencast-digest."""

import argparse
import json
import logging
import shutil
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

from screencast_digest import __version__
from screencast_digest.media import (
    check_audio_has_sound,
    extract_audio,
    format_timestamp,
    get_video_info,
)
from screencast_digest.mistral_client import (
    describe_frame,
    generate_summary,
    resolve_api_key,
    transcribe_audio,
)
from screencast_digest.scenes import (
    detect_raw_scenes,
    downsample_scenes,
    extract_scene_frames,
    filter_scenes_by_interval,
)
from screencast_digest.synthesizer import (
    build_timeline_text,
    format_markdown,
    match_audio_to_scenes,
)

logger = logging.getLogger("screencast_digest")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="screencast-digest",
        description="Automatic visual and audio digest generator for screencasts using Mistral AI.",
    )
    parser.add_argument(
        "video_path",
        type=str,
        help="Path to input video file (e.g. .mp4, .mkv, .mov).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Path to output markdown file (default: beside video as <video_stem>_digest.md).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=35,
        help="Maximum number of keyframes/scenes to analyze (default: 35).",
    )
    parser.add_argument(
        "--min-interval",
        type=float,
        default=2.0,
        help="Minimum seconds between adjacent keyframes (default: 2.0).",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep extracted audio, frames, and artifacts in <video_stem>_artifacts/ folder.",
    )
    parser.add_argument(
        "--json",
        dest="save_json",
        action="store_true",
        help="Also export raw JSON metadata with timestamps and descriptions.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable detailed debug logging.",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Mistral API key (can also be set via MISTRAL_API_KEY environment variable).",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser.parse_args(argv)


def run_pipeline(args: argparse.Namespace) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    video_path = Path(args.video_path).resolve()
    if not video_path.is_file():
        print(f"[!] Ошибка: видеофайл не найден: {video_path}", file=sys.stderr)
        return 1

    try:
        api_key = resolve_api_key(args.api_key)
    except ValueError as err:
        print(f"[!] Ошибка авторизации: {err}", file=sys.stderr)
        return 1

    # Output paths
    if args.output:
        output_md_path = Path(args.output).resolve()
    else:
        output_md_path = video_path.parent / f"{video_path.stem}_digest.md"

    output_json_path = output_md_path.with_suffix(".json")

    # Directory for artifacts
    temp_dir_obj = None
    if args.keep_temp:
        artifacts_dir = video_path.parent / f"{video_path.stem}_artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_dir_obj = tempfile.TemporaryDirectory(prefix=f"scdigest_{video_path.stem}_")
        artifacts_dir = Path(temp_dir_obj.name)

    try:
        print(f"[-] Анализ медиафайла {video_path.name}...")
        media_info = get_video_info(video_path)
        duration = media_info["duration"]
        print(
            f"[+] Длительность: {format_timestamp(duration)} | "
            f"Аудио: {'да' if media_info['has_audio'] else 'нет'}"
        )

        # 1. Audio extraction & transcription
        audio_segments: List[dict] = []
        if media_info["has_audio"]:
            print("[-] Извлечение аудио...")
            audio_path = artifacts_dir / f"{video_path.stem}.mp3"
            extracted_audio = extract_audio(video_path, audio_path)
            if extracted_audio:
                if not check_audio_has_sound(extracted_audio):
                    print("[i] Аудиодорожка содержит только тишину, транскрибация речи пропущена.")
                else:
                    print("[-] Транскрибация аудио через Mistral Voxtral...")
                    try:
                        audio_segments = transcribe_audio(extracted_audio, api_key=api_key)
                        print(f"[+] Распознано {len(audio_segments)} сегментов речи.")
                    except Exception as err:
                        print(f"[!] Предупреждение: ошибка транскрибации речи: {err}")
                        print("[i] Продолжаем построение дайджеста на основе визуального ряда.")
            else:
                print("[!] Не удалось извлечь аудиодорожку.")
        else:
            print("[i] Аудиодорожка не обнаружена в файле, транскрибация пропущена.")

        # 2. Scene detection
        print("[-] Детекция сцен...")
        raw_scenes = detect_raw_scenes(video_path)
        filtered_scenes = filter_scenes_by_interval(raw_scenes, min_interval=args.min_interval)
        final_scenes = downsample_scenes(filtered_scenes, max_frames=args.max_frames)
        print(
            f"[+] Отобрано {len(final_scenes)} ключевых сцен "
            f"(из {len(raw_scenes)} обнаруженных изменений экрана)."
        )

        # 3. Extract keyframes
        print("[-] Извлечение репрезентативных кадров...")
        frames_dir = artifacts_dir / "frames"
        scene_infos = extract_scene_frames(video_path, final_scenes, frames_dir)

        # 4. Vision analysis via Pixtral
        print(f"[-] Анализ кадров через Mistral Pixtral ({len(scene_infos)} кадров)...")
        for idx, s in enumerate(scene_infos, start=1):
            if s.image_path and s.image_path.is_file():
                if args.verbose:
                    print(
                        f"    Кадр {idx}/{len(scene_infos)}: "
                        f"[{format_timestamp(s.midpoint_time)}] {s.image_path.name}"
                    )
                s.screen_description = describe_frame(s.image_path, api_key=api_key)
            else:
                s.screen_description = "Кадр не удалось получить."

        # 5. Synthesize voice with visual scenes
        scene_cards = match_audio_to_scenes(scene_infos, audio_segments)

        # 6. Generate summary
        print("[-] Генерация резюме...")
        timeline_text = build_timeline_text(scene_cards)
        summary = generate_summary(timeline_text, api_key=api_key)

        # 7. Render & save Markdown
        markdown_content = format_markdown(
            video_filename=video_path.name,
            duration_seconds=duration,
            summary=summary,
            scene_cards=scene_cards,
        )

        output_md_path.parent.mkdir(parents=True, exist_ok=True)
        output_md_path.write_text(markdown_content, encoding="utf-8")
        print(f"[✓] Дайджест успешно сохранен в: {output_md_path}")

        # 8. Optionally save JSON
        if args.save_json:
            export_data = {
                "video": video_path.name,
                "duration": duration,
                "summary": summary,
                "scenes": scene_cards,
            }
            output_json_path.write_text(
                json.dumps(export_data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"[✓] Метаданные JSON сохранены в: {output_json_path}")

        if args.keep_temp:
            print(f"[i] Артефакты сохранены в: {artifacts_dir}")

        return 0

    except Exception as err:
        logger.exception("Execution error: %s", err)
        print(f"[!] Ошибка во время выполнения: {err}", file=sys.stderr)
        return 1

    finally:
        if temp_dir_obj is not None:
            try:
                temp_dir_obj.cleanup()
            except Exception:
                pass


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    sys.exit(run_pipeline(args))


if __name__ == "__main__":
    main()
