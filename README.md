# ClipLab

A local AI video clipper. Turn long videos into vertical, captioned clips on your own PC.
Runs locally without a ClipLab subscription or per-minute credits. See the privacy notes below.

## What it does

1. **Transcribes** the video with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (word-level timestamps, NVIDIA GPU if available, CPU fallback).
2. **Finds the best moments** with a local LLM through [Ollama](https://ollama.com), or cuts fixed-length consecutive parts.
3. **Cuts and reframes** with FFmpeg to 9:16, 4:5, 1:1 or 16:9, using NVENC on NVIDIA GPUs (CPU fallback).
4. **Burns in captions** in three styles, including word-by-word highlighting.

Results go to `<output>/<video name>/`, with a `clips.json` listing every clip and a saved transcript so re-runs are fast.

## Requirements

- Python 3.9 or newer (the GUI uses `tkinter`, included with the standard Windows installer)
- [FFmpeg](https://ffmpeg.org) and `ffprobe` available in your PATH
- For AI highlights: [Ollama](https://ollama.com) running, plus a model, for example `ollama pull llama3.1:8b`
- Optional: an NVIDIA GPU for faster transcription and encoding

## Install

```bash
pip install -r requirements.txt
```

The Whisper model downloads automatically on the first run, so that run needs internet.

## Use

**GUI:** run `python clipper.py` (or double-click `run.bat` on Windows), add your videos, pick the options and press **Create clips**.

**Command line:**

```bash
# AI highlights, vertical 9:16, up to 60 seconds each, highlighted captions
python clipper.py talk.mp4 --mode ai --length 60

# Consecutive 60 second parts, no AI and no transcription needed
python clipper.py gameplay.mp4 --mode fixed --no-captions

# A whole folder, square format, blurred background, CPU only
python clipper.py ./videos --aspect 1:1 --reframe blur --cpu
```

Run `python clipper.py --help` for every option.

## Options

| Option | Values |
| --- | --- |
| Mode | `ai` (LLM picks highlights) or `fixed` (consecutive parts) |
| Max clip length | 30, 45, 60 or 90 seconds (any value from 10 to 600 on the command line) |
| Format | 9:16, 4:5, 1:1, 16:9 |
| Quality | 720p, 1080p, 2K |
| Reframe | fill with center crop, or fit on a blurred background |
| Caption style | `highlight` (word by word), `classic`, `minimal` |
| Whisper model | tiny, base, small, medium, large-v3 (bigger is more accurate and slower) |

## Troubleshooting

- **"Cannot reach Ollama"**: start Ollama, or use the fixed mode.
- **"Ollama model ... is not installed"**: run `ollama pull <model>`.
- **GPU transcription fails**: the app falls back to CPU automatically. For GPU you need the CUDA libraries that faster-whisper requires (see its README).
- **Captions missing**: your FFmpeg build needs libass. The app retries without captions and tells you.
- **Weak speech recognition in other languages**: set the language code (for example `sq`) and try a larger Whisper model.

## How the AI selection works

The transcript is split into overlapping windows of about 8 minutes. Each window goes to the local model, which proposes moments with a title and a score. Every suggestion is snapped to sentence boundaries, forced inside your length limit, and overlapping picks are dropped. The best-scoring moments are rendered in order. If the model returns nothing usable, the tool falls back to fixed-length parts.

## Privacy and network use

Video processing and transcription run on your computer. Whisper model files are downloaded on first use. AI highlight selection sends transcript text to the configured Ollama URL, which defaults to `http://localhost:11434`. A remote Ollama URL sends that text to the remote server. Use a trusted local endpoint for private footage.

Saved transcripts, clip metadata, and rendered videos can contain private information. Keep them out of your public repository. Use footage you have permission to process and share.

## Project status

This is an initial release prepared for public review. AI highlight quality depends on the selected model and source material. Full transcription, GPU acceleration, and GUI behavior have not yet been verified as part of publication preparation.

## License and dependencies

ClipLab is distributed under the MIT license in `LICENSE`. External tools, Python dependencies, and downloaded models retain their own licenses and terms; the ClipLab license does not relicense them.
