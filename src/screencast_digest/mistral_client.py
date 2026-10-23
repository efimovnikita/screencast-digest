"""Mistral AI API client for audio transcription (Voxtral), vision description (Pixtral), and summary."""

import base64
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)

MISTRAL_API_BASE = "https://api.mistral.ai"
DEFAULT_VOXTRAL_MODEL = "voxtral-mini-2602"
DEFAULT_PIXTRAL_MODEL = "pixtral-12b-2409"
DEFAULT_SUMMARY_MODEL = "mistral-small-latest"


def resolve_api_key(api_key: Optional[str] = None) -> str:
    """Resolve Mistral API key from parameter or MISTRAL_API_KEY environment variable."""
    key = api_key or os.environ.get("MISTRAL_API_KEY")
    if not key or not key.strip():
        raise ValueError(
            "Mistral API key is required. Set MISTRAL_API_KEY environment variable or pass --api-key."
        )
    return key.strip()


def resolve_proxy() -> Optional[str]:
    """Resolve proxy URL from environment variables or Windows User registry."""
    proxy = (
        os.environ.get("HTTPS_PROXY")
        or os.environ.get("HTTP_PROXY")
        or os.environ.get("https_proxy")
        or os.environ.get("http_proxy")
        or os.environ.get("ALL_PROXY")
        or os.environ.get("all_proxy")
    )
    if proxy and proxy.strip():
        return proxy.strip()

    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                for var_name in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY"):
                    try:
                        val, _ = winreg.QueryValueEx(key, var_name)
                        if val and str(val).strip():
                            return str(val).strip()
                    except FileNotFoundError:
                        pass
        except Exception:
            pass

    return None


def get_http_client(timeout: float = 60.0) -> httpx.Client:
    """Create an httpx.Client configured with environment/registry proxy if present."""
    proxy = resolve_proxy()
    if proxy:
        return httpx.Client(proxy=proxy, timeout=timeout)
    return httpx.Client(timeout=timeout)


def transcribe_audio(
    audio_path: str | Path,
    api_key: Optional[str] = None,
    model: str = DEFAULT_VOXTRAL_MODEL,
    client: Optional[httpx.Client] = None,
) -> List[Dict[str, Any]]:
    """Transcribe an audio file using Mistral Voxtral API with segment timestamps.

    Returns:
        List of dicts: [{"start": float, "end": float, "text": str}]
    """
    key = resolve_api_key(api_key)
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    url = f"{MISTRAL_API_BASE}/v1/audio/transcriptions"
    headers = {"Authorization": f"Bearer {key}"}

    with open(path, "rb") as f:
        file_bytes = f.read()

    files = {"file": (path.name, file_bytes, "audio/mpeg")}
    data = {
        "model": model,
        "timestamp_granularities": "segment",
    }

    close_client = False
    if client is None:
        client = get_http_client(timeout=300.0)
        close_client = True

    try:
        resp = client.post(url, headers=headers, files=files, data=data)
        if resp.status_code != 200:
            raise RuntimeError(
                f"Mistral Transcription API error [{resp.status_code}]: {resp.text}"
            )
        result = resp.json()
    except httpx.HTTPError as err:
        raise RuntimeError(f"Mistral Transcription HTTP request failed: {err}") from err
    finally:
        if close_client:
            client.close()

    raw_segments = result.get("segments") or []
    segments: List[Dict[str, Any]] = []

    for seg in raw_segments:
        text = str(seg.get("text", "")).strip()
        if text:
            segments.append(
                {
                    "start": float(seg.get("start", 0.0)),
                    "end": float(seg.get("end", 0.0)),
                    "text": text,
                }
            )

    # If segments were empty but full text was returned
    if not segments:
        full_text = str(result.get("text", "")).strip()
        if full_text:
            segments.append({"start": 0.0, "end": 0.0, "text": full_text})

    return segments


def describe_frame(
    image_path: str | Path,
    api_key: Optional[str] = None,
    model: str = DEFAULT_PIXTRAL_MODEL,
    client: Optional[httpx.Client] = None,
) -> str:
    """Analyze a screencast frame screenshot using Mistral Pixtral multimodal model."""
    key = resolve_api_key(api_key)
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Frame image not found: {path}")

    with open(path, "rb") as f:
        encoded_image = base64.b64encode(f.read()).decode("utf-8")

    prompt = (
        "Ты — эксперт по анализу видеозаписей экранов (скринкастов). "
        "Проанализируй скриншот экрана. Кратко, четко и структурированно опиши:\n"
        "1. Какое приложение или окно активно (IDE, браузер, терминал, настройки и т.д.).\n"
        "2. Ключевые действия пользователя, открытые вкладки, нажатые кнопки или элементы UI.\n"
        "3. Если виден код, терминал или логи/ошибки — приведи их точный ключевой текст.\n"
        "Отвечай на русском языке без лишних вводных фраз (1-3 тезисных предложения)."
    )

    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": f"data:image/jpeg;base64,{encoded_image}",
                    },
                ],
            }
        ],
        "max_tokens": 400,
        "temperature": 0.2,
    }

    url = f"{MISTRAL_API_BASE}/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }

    close_client = False
    if client is None:
        client = get_http_client(timeout=60.0)
        close_client = True

    try:
        resp = client.post(url, headers=headers, json=payload)
        if resp.status_code != 200:
            raise RuntimeError(
                f"Mistral Vision API error [{resp.status_code}]: {resp.text}"
            )
        result = resp.json()
        choices = result.get("choices", [])
        if not choices:
            return "Описание кадра недоступно."
        return str(choices[0].get("message", {}).get("content", "")).strip()
    except httpx.HTTPError as err:
        raise RuntimeError(f"Mistral Vision HTTP request failed: {err}") from err
    finally:
        if close_client:
            client.close()


def generate_summary(
    timeline_text: str,
    api_key: Optional[str] = None,
    model: str = DEFAULT_SUMMARY_MODEL,
    client: Optional[httpx.Client] = None,
) -> str:
    """Generate high-level summary (TL;DR) for the whole screencast based on timeline."""
    key = resolve_api_key(api_key)

    system_prompt = (
        "Ты — ассистент, создающий лаконичные, информативные саммари технических скринкастов. "
        "Тебе предоставлена хронология событий видео (действия на экране и сказанные фразы). "
        "Сформулируй краткое резюме (TL;DR) скринкаста на русском языке:\n"
        "- О чем данное видео (цель/задача).\n"
        "- Ключевые шаги или решения, продемонстрированные автором.\n"
        "- Итоговый результат или статус.\n"
        "Используй маркированный список (3-5 пунктов) и жирный шрифт для ключевых понятий."
    )

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Вот хронология событий скринкаста:\n\n{timeline_text}",
            },
        ],
        "max_tokens": 800,
        "temperature": 0.3,
    }

    url = f"{MISTRAL_API_BASE}/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }

    close_client = False
    if client is None:
        client = get_http_client(timeout=60.0)
        close_client = True

    try:
        resp = client.post(url, headers=headers, json=payload)
        if resp.status_code != 200:
            raise RuntimeError(
                f"Mistral Summary API error [{resp.status_code}]: {resp.text}"
            )
        result = resp.json()
        choices = result.get("choices", [])
        if not choices:
            return "Резюме недоступно."
        return str(choices[0].get("message", {}).get("content", "")).strip()
    except httpx.HTTPError as err:
        raise RuntimeError(f"Mistral Summary HTTP request failed: {err}") from err
    finally:
        if close_client:
            client.close()
