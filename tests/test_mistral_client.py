"""Unit tests for Mistral API client with mocked HTTP interactions."""

import json
from pathlib import Path

import httpx
import pytest
from screencast_digest.mistral_client import (
    describe_frame,
    generate_summary,
    resolve_api_key,
    transcribe_audio,
)


def test_resolve_api_key(monkeypatch):
    """Test API key resolution and error handling when key is missing."""
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)

    # 1. Direct argument
    assert resolve_api_key("test_key_direct") == "test_key_direct"

    # 2. From environment
    monkeypatch.setenv("MISTRAL_API_KEY", "env_key_123")
    assert resolve_api_key() == "env_key_123"

    # 3. Missing key raises ValueError
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    with pytest.raises(ValueError, match="Mistral API key is required"):
        resolve_api_key(None)

    with pytest.raises(ValueError, match="Mistral API key is required"):
        resolve_api_key("   ")


def test_transcribe_audio_payload_and_response(tmp_path):
    """Test Voxtral audio transcription request headers, payload and response parsing."""
    audio_file = tmp_path / "sample.mp3"
    audio_file.write_bytes(b"dummy_mp3_content")

    captured_requests = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        content_body = request.read().decode("utf-8", errors="ignore")
        assert "voxtral-mini-2602" in content_body
        assert "timestamp_granularities[]" in content_body
        assert "segment" in content_body

        return httpx.Response(
            status_code=200,
            json={
                "text": "Тестируем микрофон один два.",
                "segments": [
                    {"start": 0.0, "end": 2.5, "text": "Тестируем микрофон"},
                    {"start": 2.5, "end": 4.0, "text": "один два."},
                ],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(mock_handler))
    segments = transcribe_audio(audio_file, api_key="secret_token", client=client)

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req.url.path == "/v1/audio/transcriptions"
    assert req.headers["Authorization"] == "Bearer secret_token"

    assert len(segments) == 2
    assert segments[0] == {"start": 0.0, "end": 2.5, "text": "Тестируем микрофон"}
    assert segments[1] == {"start": 2.5, "end": 4.0, "text": "один два."}


def test_describe_frame_payload_and_response(tmp_path):
    """Test Pixtral vision frame description request formatting and base64 embedding."""
    image_file = tmp_path / "frame.jpg"
    image_file.write_bytes(b"\xff\xd8\xff\xe0dummy_jpeg")

    captured_requests = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        payload = json.loads(request.read())
        assert payload["model"] == "pixtral-12b-2409"
        messages = payload["messages"]
        assert len(messages) == 1
        content = messages[0]["content"]

        # Check vision content
        assert any(c["type"] == "text" for c in content)
        img_item = next(c for c in content if c["type"] == "image_url")
        assert img_item["image_url"].startswith("data:image/jpeg;base64,")

        return httpx.Response(
            status_code=200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "В окне VS Code открыт терминал с выводом тестов.",
                        }
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(mock_handler))
    desc = describe_frame(image_file, api_key="secret_token", client=client)

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req.url.path == "/v1/chat/completions"
    assert req.headers["Authorization"] == "Bearer secret_token"
    assert desc == "В окне VS Code открыт терминал с выводом тестов."


def test_generate_summary(monkeypatch):
    """Test summary generation with Mistral model."""
    captured_requests = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        payload = json.loads(request.read())
        assert payload["model"] == "mistral-small-latest"
        assert len(payload["messages"]) == 2
        assert "Вот хронология" in payload["messages"][1]["content"]

        return httpx.Response(
            status_code=200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "- Автор запустил тесты.\n- Все тесты прошли успешно.",
                        }
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(mock_handler))
    summary = generate_summary(
        "00:00 - Экран: тест\nГолос: запуск",
        api_key="secret_token",
        client=client,
    )

    assert "- Автор запустил тесты." in summary
    assert len(captured_requests) == 1


def test_api_http_error(tmp_path):
    """Test that HTTP errors from Mistral API raise RuntimeError."""
    image_file = tmp_path / "frame.jpg"
    image_file.write_bytes(b"dummy")

    def mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=401,
            json={"message": "Unauthorized: invalid api key"},
        )

    client = httpx.Client(transport=httpx.MockTransport(mock_handler))
    with pytest.raises(RuntimeError, match="Mistral Vision API error \\[401\\]"):
        describe_frame(image_file, api_key="bad_key", client=client)
