# 🎬 screencast-digest

[![Powered by Mistral AI](https://img.shields.io/badge/Powered%20by-Mistral%20AI%20(Voxtral%20%C2%B7%20Pixtral%20%C2%B7%20Small)-fa520f.svg)](https://mistral.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](https://www.python.org/)

**screencast-digest** is a command-line utility that automatically generates detailed visual-and-audio digests of technical screencasts, video walkthroughs, code reviews, and demos using **Mistral AI** multimodal models.

It aligns what happens on screen with what the speaker says, producing a structured GitHub Flavored Markdown report with a concise TL;DR summary and a timestamped timeline of every key step.

---

## Features

- **Scene Change Detection (PySceneDetect & OpenCV):** Automatically detects window, tab, and UI transitions while filtering micro-jitter (`--min-interval`) and capping total frames (`--max-frames`).
- **Audio Transcription (Mistral Voxtral):** Extracts audio via `ffmpeg` and transcribes speech with segment-level timestamps using `voxtral-mini-2602`.
- **Screen Understanding (Mistral Pixtral):** Analyzes key frames using `pixtral-12b-2409`, tuned for developer UIs (active windows, IDEs, terminals, tabs, error logs, and code).
- **Executive Summary (Mistral Small):** Generates a concise TL;DR digest of the full video from the combined timeline.
- **Flexible Export:** Outputs structured Markdown (`.md`) and optional raw JSON metadata (`--json`).

---

## Prerequisites

1. **Python 3.10+**
2. **ffmpeg** and **ffprobe** available in `PATH`.
3. A **Mistral API key** (via `MISTRAL_API_KEY` or `--api-key`).

---

## Installation

### Using `uv` (recommended)

```powershell
git clone https://github.com/efimovnikita/screencast-digest.git
cd screencast-digest

uv sync
```

### Editable install with `pip`

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

---

## API Key Setup

Create an API key in the [Mistral AI Console](https://console.mistral.ai/) and export it:

```powershell
$env:MISTRAL_API_KEY = "your_api_key_here"
```

Or pass it directly via `--api-key <key>`.

---

## Usage

### Basic run

```powershell
uv run screencast-digest path\to\screencast.mp4
```

By default, writes `path\to\screencast_digest.md` next to the input video.

### Advanced options

```powershell
uv run screencast-digest path\to\screencast.mp4 `
  -o output\digest.md `
  --max-frames 20 `
  --min-interval 3.0 `
  --keep-temp `
  --json `
  -v
```

### CLI Flags

| Flag | Default | Description |
| --- | --- | --- |
| `video_path` | *(required)* | Input video file (`.mp4`, `.mkv`, `.mov`, `.avi`, `.webm`). |
| `-o`, `--output` | `<name>_digest.md` | Output Markdown report path. |
| `--max-frames` | `35` | Maximum key scenes analyzed (preserving start and end). |
| `--min-interval` | `2.0` | Minimum interval in seconds between neighboring frames. |
| `--keep-temp` | `false` | Keep extracted audio and frame PNGs in `<name>_artifacts/`. |
| `--json` | `false` | Export structured metadata and timeline as JSON. |
| `-v`, `--verbose` | `false` | Enable verbose logging. |
| `--api-key` | `$MISTRAL_API_KEY` | Pass the Mistral API key directly on the CLI. |
| `--version` | | Print version and exit. |

---

## Example Output

```markdown
# 🎬 Screencast Digest: deploy_demo.mp4

- **File:** `deploy_demo.mp4`
- **Duration:** 03:45
- **Key Scenes:** 6

## 📌 TL;DR

- **Goal:** Build and deploy a container update to Kubernetes.
- **Actions:** Updates the Dockerfile, runs pytest locally, and applies Kubernetes manifests via kubectl.
- **Result:** Service rolled out to v1.2; pods report Running.

## ⏱ Timeline

### [00:00 - 00:40]
👁 **Screen:** VS Code terminal is open; user runs `git pull origin main`.
🎙 **Voice:** "Hi! Today we'll update the production service and verify the rollout."

### [00:40 - 01:25]
👁 **Screen:** `deploy.yaml` is open; image tag changes from `v1.1` to `v1.2`.
🎙 **Voice:** "Let's bump the image version in the manifest and save."

### [01:25 - 02:10]
👁 **Screen:** Terminal shows `kubectl apply -f deploy.yaml` returning `deployment.apps/api configured`.
🎙 **Voice:** "Applying the updated configuration to the cluster."
```

---

## Testing

The project includes unit and integration tests powered by `pytest` with mocked Mistral API responses and synthetic `ffmpeg` media:

```powershell
uv run pytest -v
```

---

## License

This project is licensed under the [MIT License](LICENSE).

Copyright (c) 2026 Nikita Efimov
