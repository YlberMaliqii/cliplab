#!/usr/bin/env python3
"""ClipLab: a local AI video clipper.

Turns long videos into vertical, captioned clips, entirely on your own machine.

Pipeline:
  1. Transcribe with faster-whisper (word-level timestamps, GPU if available)
  2. Pick the best moments with a local LLM through Ollama (or cut fixed-length parts)
  3. Cut and reframe with FFmpeg (9:16, 4:5, 1:1 or 16:9), NVENC when available
  4. Burn in styled captions (optional word highlighting)

Run without arguments to open the GUI, or pass video files for command-line use:
    python clipper.py talk.mp4 --mode ai --length 60 --aspect 9:16
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable, Optional

__version__ = "1.0.0"

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".flv", ".ts", ".wmv"}
NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

ASPECTS = {"9:16": (1080, 1920), "4:5": (1080, 1350), "1:1": (1080, 1080), "16:9": (1920, 1080)}
QUALITIES = {"720p": Fraction(2, 3), "1080p": Fraction(1), "2K": Fraction(4, 3)}
LENGTHS = [30, 45, 60, 90]
WHISPER_MODELS = ["tiny", "base", "small", "medium", "large-v3"]
REFRAMES = {"crop": "Fill (center crop)", "blur": "Fit on blurred background"}

# size is relative to the shorter side of the output; words is the max words per caption line
CAPTION_STYLES = {
    "highlight": {"upper": True, "highlight": "&H0097DC3D", "size": 0.075, "words": 3},
    "classic": {"upper": False, "highlight": None, "size": 0.062, "words": 5},
    "minimal": {"upper": False, "highlight": None, "size": 0.050, "words": 7},
}

NVENC_ARGS = ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "21",
              "-b:v", "0", "-maxrate", "16M", "-bufsize", "32M"]
CPU_ARGS = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]


class Cancelled(Exception):
    """Raised when the user cancels a running job."""


@dataclass
class Config:
    inputs: list
    outdir: str
    mode: str = "ai"              # "ai" (LLM picks highlights) or "fixed" (consecutive parts)
    length: int = 60              # max clip length in seconds
    max_clips: int = 0            # 0 = auto (8 in ai mode, no limit in fixed mode)
    aspect: str = "9:16"
    quality: str = "1080p"
    reframe: str = "crop"         # "crop" or "blur"
    captions: bool = True
    caption_style: str = "highlight"
    whisper_model: str = "small"
    language: str = ""            # empty = auto-detect
    ollama_model: str = "llama3.1:8b"
    ollama_url: str = "http://localhost:11434"
    gpu: bool = True


class Ctx:
    """Carries logging, progress reporting and cancellation through the pipeline."""

    def __init__(self, log: Callable[[str], None] = print,
                 progress: Optional[Callable[[float], None]] = None,
                 cancel: Optional[threading.Event] = None):
        self.log = log
        self._progress = progress or (lambda f: None)
        self.cancel = cancel or threading.Event()

    def progress(self, fraction: float) -> None:
        self._progress(min(1.0, max(0.0, fraction)))

    def check(self) -> None:
        if self.cancel.is_set():
            raise Cancelled()


# --------------------------------------------------------------------------- validation

def validate(cfg: Config) -> None:
    if not cfg.inputs:
        raise ValueError("Add at least one video file.")
    if not cfg.outdir:
        raise ValueError("Choose an output folder.")
    if cfg.mode not in ("ai", "fixed"):
        raise ValueError("Mode must be 'ai' or 'fixed'.")
    if cfg.aspect not in ASPECTS:
        raise ValueError(f"Aspect must be one of: {', '.join(ASPECTS)}.")
    if cfg.quality not in QUALITIES:
        raise ValueError(f"Quality must be one of: {', '.join(QUALITIES)}.")
    if cfg.reframe not in REFRAMES:
        raise ValueError("Reframe must be 'crop' or 'blur'.")
    if cfg.caption_style not in CAPTION_STYLES:
        raise ValueError(f"Caption style must be one of: {', '.join(CAPTION_STYLES)}.")
    if not 10 <= int(cfg.length) <= 600:
        raise ValueError("Clip length must be between 10 and 600 seconds.")
    if int(cfg.max_clips) < 0:
        raise ValueError("Max clips cannot be negative.")
    for path in cfg.inputs:
        if not Path(path).is_file():
            raise ValueError(f"File not found: {path}")


def expand_inputs(paths) -> list:
    """Expands folders into the video files they contain."""
    files = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            files.extend(sorted(str(f) for f in p.iterdir() if f.suffix.lower() in VIDEO_EXTS))
        else:
            files.append(str(p))
    return files


# --------------------------------------------------------------------------- ffmpeg helpers

def find_tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise RuntimeError(f"'{name}' was not found in PATH. Install FFmpeg (https://ffmpeg.org) and try again.")
    return path


def probe(ffprobe: str, path: str) -> dict:
    result = subprocess.run(
        [ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        capture_output=True, text=True, errors="replace", creationflags=NO_WINDOW)
    if result.returncode != 0:
        raise RuntimeError(f"Cannot read '{path}': {result.stderr.strip() or 'ffprobe failed'}")
    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise RuntimeError(f"'{path}' has no video stream.")
    duration = float(data.get("format", {}).get("duration") or video.get("duration") or 0)
    if duration <= 0:
        raise RuntimeError(f"Could not determine the duration of '{path}'.")
    return {
        "duration": duration,
        "width": int(video["width"]),
        "height": int(video["height"]),
        "has_audio": any(s.get("codec_type") == "audio" for s in streams),
    }


def pick_encoder(ffmpeg: str, use_gpu: bool, ctx: Ctx):
    """Returns (ffmpeg args, label). Tests NVENC with a tiny encode before trusting it."""
    if use_gpu:
        try:
            test = subprocess.run(
                [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                 "-i", "color=c=black:s=640x360:d=0.2", "-pix_fmt", "yuv420p", *NVENC_ARGS, "-f", "null", "-"],
                capture_output=True, timeout=30, creationflags=NO_WINDOW)
            if test.returncode == 0:
                return NVENC_ARGS, "NVENC (GPU)"
        except (subprocess.TimeoutExpired, OSError):
            pass
        ctx.log("NVENC is not available here, using the CPU encoder instead.")
    return CPU_ARGS, "libx264 (CPU)"


def run_ffmpeg(cmd: list, cwd: str, ctx: Ctx) -> None:
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                            text=True, errors="replace", creationflags=NO_WINDOW)
    while True:
        try:
            _, err = proc.communicate(timeout=0.4)
            break
        except subprocess.TimeoutExpired:
            if ctx.cancel.is_set():
                proc.kill()
                proc.communicate()
                raise Cancelled()
    if proc.returncode != 0:
        lines = [ln for ln in (err or "").strip().splitlines() if ln.strip()]
        raise RuntimeError("FFmpeg failed: " + (" | ".join(lines[-3:]) if lines else f"exit code {proc.returncode}"))


def output_size(aspect: str, quality: str) -> tuple:
    base_w, base_h = ASPECTS[aspect]
    factor = QUALITIES[quality]
    width, height = int(base_w * factor), int(base_h * factor)
    return width - width % 2, height - height % 2


def build_vf(width: int, height: int, reframe: str, ass_name: Optional[str]) -> str:
    if reframe == "blur":
        vf = (f"split=2[a][b];"
              f"[a]scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},boxblur=25:4[bg];"
              f"[b]scale={width}:{height}:force_original_aspect_ratio=decrease[fg];"
              f"[bg][fg]overlay=(W-w)/2:(H-h)/2")
    else:
        vf = f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}"
    vf += ",setsar=1"
    if ass_name:
        vf += f",ass={ass_name}"
    return vf


# --------------------------------------------------------------------------- captions

def ass_time(seconds: float) -> str:
    cs = int(round(max(seconds, 0.0) * 100))
    hours, cs = divmod(cs, 360000)
    minutes, cs = divmod(cs, 6000)
    secs, cs = divmod(cs, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def build_ass(words: list, width: int, height: int, style_name: str) -> str:
    """Builds an ASS subtitle file. `words` carry times relative to the clip start."""
    style = CAPTION_STYLES[style_name]
    size = int(min(width, height) * style["size"])
    outline = max(2, round(size * 0.09))
    margin_v = int(height * (0.16 if height > width else 0.07))
    margin_h = int(width * 0.06)
    header = (
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {width}\nPlayResY: {height}\nWrapStyle: 0\nScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,Arial,{size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,"
        f"{outline},1,2,{margin_h},{margin_h},{margin_v},1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    def clean(word: str) -> str:
        word = word.replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ").strip()
        return word.upper() if style["upper"] else word

    groups, current = [], []
    for w in words:
        if current and (len(current) >= style["words"]
                        or w["start"] - current[-1]["end"] > 0.7
                        or current[-1]["word"].endswith((".", "?", "!"))):
            groups.append(current)
            current = []
        current.append(w)
    if current:
        groups.append(current)

    events = []
    for group in groups:
        if style["highlight"]:
            for i, w in enumerate(group):
                t0 = w["start"]
                t1 = group[i + 1]["start"] if i + 1 < len(group) else w["end"]
                t1 = max(t1, t0 + 0.08)
                parts = []
                for j, other in enumerate(group):
                    text = clean(other["word"])
                    if j == i:
                        text = "{\\c" + style["highlight"] + "&}" + text + "{\\c&H00FFFFFF&}"
                    parts.append(text)
                events.append(f"Dialogue: 0,{ass_time(t0)},{ass_time(t1)},Default,,0,0,0,,{' '.join(parts)}")
        else:
            t0, t1 = group[0]["start"], max(group[-1]["end"], group[0]["start"] + 0.2)
            text = " ".join(clean(w["word"]) for w in group)
            events.append(f"Dialogue: 0,{ass_time(t0)},{ass_time(t1)},Default,,0,0,0,,{text}")
    return header + "\n".join(events) + "\n"


def clip_words(segments: list, start: float, end: float) -> list:
    """Words that fall inside [start, end], with times shifted to the clip start."""
    out = []
    for seg in segments:
        if seg["end"] < start or seg["start"] > end:
            continue
        for w in seg.get("words", []):
            if w["end"] <= start or w["start"] >= end or not w["word"].strip():
                continue
            out.append({"start": max(w["start"] - start, 0.0),
                        "end": min(w["end"] - start, end - start),
                        "word": w["word"].strip()})
    return out


# --------------------------------------------------------------------------- transcription

def _cuda_available() -> bool:
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def _run_whisper(path, model_size, device, compute, language, duration, ctx, on_progress):
    from faster_whisper import WhisperModel
    model = WhisperModel(model_size, device=device, compute_type=compute)
    segments, info = model.transcribe(str(path), language=language or None, word_timestamps=True,
                                      vad_filter=True, beam_size=5)
    out = []
    for seg in segments:
        ctx.check()
        words = [{"start": float(w.start), "end": float(w.end), "word": w.word.strip()}
                 for w in (seg.words or []) if w.word.strip()]
        out.append({"start": float(seg.start), "end": float(seg.end), "text": seg.text.strip(), "words": words})
        on_progress(float(seg.end) / duration)
    return out


def transcribe(path: str, cfg: Config, duration: float, cache: Path, ctx: Ctx, on_progress) -> list:
    size = Path(path).stat().st_size
    try:
        data = json.loads(cache.read_text(encoding="utf-8"))
        if (data.get("source_size") == size and data.get("model") == cfg.whisper_model
                and data.get("language_req", "") == cfg.language):
            ctx.log("Using the saved transcript from a previous run.")
            return data["segments"]
    except (OSError, ValueError, KeyError):
        pass

    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        raise RuntimeError("faster-whisper is not installed. Run: pip install faster-whisper")

    attempts = []
    if cfg.gpu and _cuda_available():
        attempts.append(("cuda", "float16"))
    attempts.append(("cpu", "int8"))

    last_error = None
    for device, compute in attempts:
        ctx.log(f"Transcribing with Whisper '{cfg.whisper_model}' on {device.upper()} "
                f"(the first run downloads the model)...")
        try:
            segments = _run_whisper(path, cfg.whisper_model, device, compute, cfg.language, duration, ctx, on_progress)
            break
        except Cancelled:
            raise
        except Exception as exc:  # GPU libraries missing, out of memory, etc.
            last_error = exc
            ctx.log(f"Whisper on {device.upper()} failed: {exc}")
    else:
        raise RuntimeError(f"Transcription failed: {last_error}")

    if not segments:
        raise RuntimeError("No speech was found in this video.")
    cache.write_text(json.dumps({"source_size": size, "model": cfg.whisper_model, "language_req": cfg.language,
                                 "segments": segments}, ensure_ascii=False), encoding="utf-8")
    return segments


# --------------------------------------------------------------------------- highlight selection

def ollama_request(base_url: str, path: str, payload: Optional[dict] = None, timeout: float = 600) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(base_url.rstrip("/") + path, data=data,
                                 headers={"Content-Type": "application/json"},
                                 method="POST" if payload is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ensure_ollama_model(cfg: Config) -> None:
    try:
        tags = ollama_request(cfg.ollama_url, "/api/tags", timeout=8)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise RuntimeError(f"Cannot reach Ollama at {cfg.ollama_url} ({exc}). Start Ollama, "
                           f"or switch to the fixed-length mode.")
    names = [m.get("name", "") for m in tags.get("models", [])]
    wanted = cfg.ollama_model if ":" in cfg.ollama_model else cfg.ollama_model + ":latest"
    if wanted not in names:
        raise RuntimeError(f"Ollama model '{cfg.ollama_model}' is not installed. Run: ollama pull {cfg.ollama_model}")


def make_windows(segments: list, window: float = 480.0, overlap: float = 45.0) -> list:
    """Splits the transcript into overlapping windows so each prompt fits the model's context."""
    windows, i, n = [], 0, len(segments)
    while i < n:
        w_start = segments[i]["start"]
        j = i
        while j < n and segments[j]["end"] - w_start <= window:
            j += 1
        if j == i:
            j = i + 1
        windows.append(segments[i:j])
        if j >= n:
            break
        k = j - 1
        while k > i and segments[j - 1]["end"] - segments[k]["start"] < overlap:
            k -= 1
        i = max(k, i + 1)
    return windows


def parse_clips(content: str) -> list:
    try:
        data = json.loads(content)
    except ValueError:
        match = re.search(r"\{.*\}", content, re.S)
        if not match:
            raise ValueError("the model did not return JSON")
        data = json.loads(match.group(0))
    items = data.get("clips") if isinstance(data, dict) else data
    clips = []
    for item in items or []:
        try:
            clips.append({"start": float(item["start"]), "end": float(item["end"]),
                          "title": str(item.get("title") or "clip")[:80],
                          "score": float(item.get("score") or 5)})
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    return clips


def snap_clip(start: float, end: float, segments: list, min_len: float, max_len: float) -> Optional[tuple]:
    """Aligns a suggested clip to sentence boundaries and enforces the length limits."""
    if not segments:
        return None
    si = min(range(len(segments)), key=lambda i: abs(segments[i]["start"] - start))
    ei = max(si, min(range(len(segments)), key=lambda i: abs(segments[i]["end"] - end)))
    while ei > si and segments[ei]["end"] - segments[si]["start"] > max_len:
        ei -= 1
    while (ei + 1 < len(segments)
           and segments[ei]["end"] - segments[si]["start"] < min_len
           and segments[ei + 1]["end"] - segments[si]["start"] <= max_len):
        ei += 1
    s, e = segments[si]["start"], segments[ei]["end"]
    if e - s < min_len or e - s > max_len:
        return None
    return s, e


def pick_clips(candidates: list, limit: int) -> list:
    """Best-scoring clips first, skipping ones that overlap an already chosen clip."""
    chosen = []
    for cand in sorted(candidates, key=lambda c: (-c["score"], c["start"])):
        clash = False
        for other in chosen:
            shared = min(cand["end"], other["end"]) - max(cand["start"], other["start"])
            shorter = min(cand["end"] - cand["start"], other["end"] - other["start"])
            if shared > 0 and shared / shorter > 0.3:
                clash = True
                break
        if not clash:
            chosen.append(cand)
        if len(chosen) >= limit:
            break
    return sorted(chosen, key=lambda c: c["start"])


SYSTEM_PROMPT = (
    "You are a short-form video editor. You find the most engaging, self-contained moments in a video "
    "transcript for Reels, Shorts and TikTok. A good moment opens with a hook, makes one clear point or "
    "tells one mini-story, and ends at a natural stopping point. Reply with JSON only.")


def select_with_ollama(segments: list, cfg: Config, ctx: Ctx, on_progress) -> list:
    limit = cfg.max_clips or 8
    min_len, max_len = max(10.0, cfg.length * 0.5), float(cfg.length)
    ensure_ollama_model(cfg)
    windows = make_windows(segments)
    candidates = []
    for index, window in enumerate(windows):
        ctx.check()
        ctx.log(f"Asking {cfg.ollama_model} to find highlights (part {index + 1}/{len(windows)})...")
        lines = "\n".join(f"[{s['start']:.1f}-{s['end']:.1f}] {s['text']}" for s in window)
        user = (f"Transcript lines look like [start-end seconds] text.\n"
                f"Pick up to 3 moments. Each must last between {min_len:.0f} and {max_len:.0f} seconds, "
                f"start at the beginning of a line and end at the end of a line.\n"
                f'Return JSON: {{"clips":[{{"start":<seconds>,"end":<seconds>,"title":"<short title>",'
                f'"score":<1-10>}}]}}\n\nTranscript:\n{lines}')
        payload = {"model": cfg.ollama_model, "stream": False, "format": "json",
                   "options": {"temperature": 0.2, "num_ctx": 8192},
                   "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": user}]}
        try:
            reply = ollama_request(cfg.ollama_url, "/api/chat", payload)
            items = parse_clips(reply["message"]["content"])
        except Cancelled:
            raise
        except Exception as exc:
            ctx.log(f"  skipped this part: {exc}")
            continue
        for item in items:
            snapped = snap_clip(item["start"], item["end"], window, min_len, max_len)
            if snapped:
                candidates.append({"start": snapped[0], "end": snapped[1],
                                   "title": item["title"], "score": item["score"]})
        on_progress((index + 1) / len(windows))
    return pick_clips(candidates, limit)


def fixed_clips(duration: float, length: int, limit: int) -> list:
    clips, t = [], 0.0
    while t < duration - 0.5:
        end = min(t + length, duration)
        if end - t < 10.0 and clips:
            break
        clips.append({"start": t, "end": end, "title": f"part {len(clips) + 1}", "score": 0})
        t = end
        if limit and len(clips) >= limit:
            break
    return clips


# --------------------------------------------------------------------------- rendering

def slugify(text: str, maxlen: int = 40) -> str:
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^A-Za-z0-9]+", "-", ascii_text).strip("-").lower()[:maxlen].strip("-")
    return slug or "clip"


def render_clip(ffmpeg, src, clip, out_path, cfg, enc_args, words, width, height, has_audio, ctx) -> None:
    duration = clip["end"] - clip["start"]
    use_captions = cfg.captions and bool(words)
    for attempt_captions in ([True, False] if use_captions else [False]):
        with tempfile.TemporaryDirectory(prefix="cliplab_") as tmp:
            ass_name = None
            if attempt_captions:
                ass_name = "subs.ass"
                Path(tmp, ass_name).write_text(build_ass(words, width, height, cfg.caption_style), encoding="utf-8")
            cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                   "-ss", f"{clip['start']:.3f}", "-i", str(src), "-t", f"{duration:.3f}",
                   "-vf", build_vf(width, height, cfg.reframe, ass_name), "-map", "0:v:0"]
            if has_audio:
                cmd += ["-map", "0:a:0", "-c:a", "aac", "-b:a", "160k"]
            cmd += ["-sn", "-dn", "-pix_fmt", "yuv420p", *enc_args, "-movflags", "+faststart", str(out_path)]
            try:
                run_ffmpeg(cmd, tmp, ctx)
                return
            except RuntimeError as exc:
                if not attempt_captions:
                    raise
                ctx.log(f"  captions could not be rendered ({exc}); retrying without captions.")


def process_file(src: str, cfg: Config, ctx: Ctx, ffmpeg: str, ffprobe: str, enc_args: list,
                 prog: Callable[[float], None]) -> list:
    src_path = Path(src).resolve()
    info = probe(ffprobe, str(src_path))
    out_dir = Path(cfg.outdir).resolve() / src_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx.log(f"\n{src_path.name}: {info['duration'] / 60:.1f} min, {info['width']}x{info['height']}")

    needs_transcript = cfg.mode == "ai" or cfg.captions
    segments = []
    if needs_transcript:
        segments = transcribe(str(src_path), cfg, info["duration"], out_dir / "transcript.json", ctx,
                              lambda f: prog(0.45 * min(f, 1.0)))
    ctx.check()

    clips = []
    if cfg.mode == "ai":
        clips = select_with_ollama(segments, cfg, ctx, lambda f: prog(0.45 + 0.05 * f))
        if not clips:
            ctx.log("The AI did not return usable moments, falling back to fixed-length parts.")
    if not clips:
        clips = fixed_clips(info["duration"], cfg.length, cfg.max_clips)
    prog(0.5)

    width, height = output_size(cfg.aspect, cfg.quality)
    ctx.log(f"Rendering {len(clips)} clip(s) at {width}x{height}...")
    results = []
    for number, clip in enumerate(clips, 1):
        ctx.check()
        name = f"{src_path.stem}_{number:02d}_{slugify(clip['title'])}.mp4"
        out_path = out_dir / name
        ctx.log(f"  [{number}/{len(clips)}] {clip['start']:.1f}s to {clip['end']:.1f}s: {clip['title']}")
        words = clip_words(segments, clip["start"], clip["end"]) if cfg.captions else []
        render_clip(ffmpeg, src_path, clip, out_path, cfg, enc_args, words, width, height, info["has_audio"], ctx)
        results.append({"file": str(out_path), "start": round(clip["start"], 2), "end": round(clip["end"], 2),
                        "title": clip["title"], "score": clip["score"]})
        prog(0.5 + 0.5 * number / len(clips))
    (out_dir / "clips.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return [r["file"] for r in results]


def run_pipeline(cfg: Config, ctx: Ctx) -> list:
    cfg.inputs = expand_inputs(cfg.inputs)
    validate(cfg)
    ffmpeg, ffprobe = find_tool("ffmpeg"), find_tool("ffprobe")
    enc_args, label = pick_encoder(ffmpeg, cfg.gpu, ctx)
    ctx.log(f"Video encoder: {label}")
    Path(cfg.outdir).mkdir(parents=True, exist_ok=True)
    outputs, total = [], len(cfg.inputs)
    for index, src in enumerate(cfg.inputs):
        ctx.check()
        outputs += process_file(src, cfg, ctx, ffmpeg, ffprobe, enc_args,
                                lambda f, i=index: ctx.progress((i + f) / total))
    ctx.progress(1.0)
    ctx.log(f"\nDone. {len(outputs)} clip(s) saved in {Path(cfg.outdir).resolve()}")
    return outputs


# --------------------------------------------------------------------------- GUI

def open_folder(path: str) -> None:
    try:
        if os.name == "nt":
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except OSError:
        pass


def launch_gui(initial_files=None) -> int:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    try:
        from tkinterdnd2 import DND_FILES, TkinterDnD
        root = TkinterDnD.Tk()
        dnd = True
    except Exception:
        root = tk.Tk()
        dnd = False

    BG, PANEL, FG, MUTED, ACCENT = "#0E1116", "#161B22", "#E8ECF1", "#A7B0BC", "#3DDC97"
    root.title(f"ClipLab {__version__}")
    root.geometry("860x820")
    root.minsize(760, 700)
    root.configure(bg=BG)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=BG, foreground=FG, fieldbackground=PANEL, bordercolor="#242C37")
    style.configure("TLabel", background=BG, foreground=FG)
    style.configure("Muted.TLabel", foreground=MUTED)
    style.configure("TFrame", background=BG)
    style.configure("TLabelframe", background=BG, bordercolor="#242C37")
    style.configure("TLabelframe.Label", background=BG, foreground=ACCENT)
    style.configure("TCheckbutton", background=BG, foreground=FG)
    style.configure("TRadiobutton", background=BG, foreground=FG)
    style.configure("TButton", background=PANEL, foreground=FG, padding=6)
    style.map("TButton", background=[("active", "#242C37")])
    style.configure("Accent.TButton", background=ACCENT, foreground=BG, padding=8)
    style.map("Accent.TButton", background=[("active", "#6BE8B1"), ("disabled", "#2A6B4F")])
    style.configure("TCombobox", fieldbackground=PANEL, background=PANEL, foreground=FG, arrowcolor=FG)
    style.configure("TEntry", fieldbackground=PANEL, foreground=FG)
    style.configure("TSpinbox", fieldbackground=PANEL, foreground=FG, arrowcolor=FG)
    style.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=PANEL)

    files: list = []
    messages: "queue.Queue" = queue.Queue()
    state = {"cancel": None, "running": False, "outdir_last": ""}

    main = ttk.Frame(root, padding=16)
    main.pack(fill="both", expand=True)

    # input files
    box_in = ttk.LabelFrame(main, text="Videos", padding=10)
    box_in.pack(fill="x")
    listbox = tk.Listbox(box_in, height=4, bg=PANEL, fg=FG, selectbackground=ACCENT, selectforeground=BG,
                         highlightthickness=0, relief="flat", activestyle="none")
    listbox.grid(row=0, column=0, rowspan=3, sticky="nsew")
    box_in.columnconfigure(0, weight=1)

    def refresh_list():
        listbox.delete(0, "end")
        for f in files:
            listbox.insert("end", f)

    def add_files(paths):
        for p in expand_inputs(paths):
            if p not in files and Path(p).suffix.lower() in VIDEO_EXTS:
                files.append(p)
        refresh_list()

    def browse_files():
        chosen = filedialog.askopenfilenames(title="Choose videos", filetypes=[
            ("Video files", " ".join("*" + e for e in sorted(VIDEO_EXTS))), ("All files", "*.*")])
        add_files(chosen)

    def remove_selected():
        for index in reversed(listbox.curselection()):
            del files[index]
        refresh_list()

    ttk.Button(box_in, text="Add videos...", command=browse_files).grid(row=0, column=1, padx=(8, 0), sticky="ew")
    ttk.Button(box_in, text="Remove", command=remove_selected).grid(row=1, column=1, padx=(8, 0), pady=4, sticky="ew")
    ttk.Button(box_in, text="Clear", command=lambda: (files.clear(), refresh_list())).grid(
        row=2, column=1, padx=(8, 0), sticky="ew")
    hint = "Drag and drop video files here, or use the buttons." if dnd else \
        "Tip: pip install tkinterdnd2 to enable drag and drop."
    ttk.Label(box_in, text=hint, style="Muted.TLabel").grid(row=3, column=0, columnspan=2, sticky="w", pady=(6, 0))
    if dnd:
        for widget in (listbox, box_in):
            widget.drop_target_register(DND_FILES)
            widget.dnd_bind("<<Drop>>", lambda e: add_files(root.tk.splitlist(e.data)))

    # output folder
    box_out = ttk.LabelFrame(main, text="Output folder", padding=10)
    box_out.pack(fill="x", pady=(10, 0))
    outdir_var = tk.StringVar(value=str(Path.home() / "ClipLab"))
    ttk.Entry(box_out, textvariable=outdir_var).pack(side="left", fill="x", expand=True)
    ttk.Button(box_out, text="Browse...", command=lambda: outdir_var.set(
        filedialog.askdirectory(title="Output folder") or outdir_var.get())).pack(side="left", padx=(8, 0))

    # options
    box_opt = ttk.LabelFrame(main, text="Options", padding=10)
    box_opt.pack(fill="x", pady=(10, 0))
    mode_var = tk.StringVar(value="ai")
    length_var = tk.StringVar(value="60")
    clips_var = tk.StringVar(value="0")
    aspect_var = tk.StringVar(value="9:16")
    quality_var = tk.StringVar(value="1080p")
    reframe_var = tk.StringVar(value=REFRAMES["crop"])
    captions_var = tk.BooleanVar(value=True)
    cstyle_var = tk.StringVar(value="highlight")
    whisper_var = tk.StringVar(value="small")
    lang_var = tk.StringVar(value="")
    omodel_var = tk.StringVar(value="llama3.1:8b")
    ourl_var = tk.StringVar(value="http://localhost:11434")
    gpu_var = tk.BooleanVar(value=True)

    def row(r, c, label, widget):
        ttk.Label(box_opt, text=label).grid(row=r, column=c * 2, sticky="w", padx=(0, 8), pady=4)
        widget.grid(row=r, column=c * 2 + 1, sticky="ew", padx=(0, 16), pady=4)

    def combo(var, values, width=16):
        return ttk.Combobox(box_opt, textvariable=var, values=values, state="readonly", width=width)

    mode_frame = ttk.Frame(box_opt)
    ttk.Radiobutton(mode_frame, text="AI highlights", variable=mode_var, value="ai").pack(side="left")
    ttk.Radiobutton(mode_frame, text="Fixed length parts", variable=mode_var, value="fixed").pack(side="left", padx=10)
    row(0, 0, "Mode", mode_frame)
    row(0, 1, "Max clip length (s)", combo(length_var, [str(x) for x in LENGTHS]))
    row(1, 0, "Format", combo(aspect_var, list(ASPECTS)))
    row(1, 1, "Quality", combo(quality_var, list(QUALITIES)))
    row(2, 0, "Reframe", combo(reframe_var, list(REFRAMES.values()), 24))
    row(2, 1, "Max clips (0 = auto)", ttk.Spinbox(box_opt, from_=0, to=100, textvariable=clips_var, width=8))
    row(3, 0, "Captions", ttk.Checkbutton(box_opt, text="Burn in captions", variable=captions_var))
    row(3, 1, "Caption style", combo(cstyle_var, list(CAPTION_STYLES)))
    row(4, 0, "Whisper model", combo(whisper_var, WHISPER_MODELS))
    row(4, 1, "Speech language", ttk.Entry(box_opt, textvariable=lang_var, width=10))
    row(5, 0, "Ollama model", ttk.Entry(box_opt, textvariable=omodel_var))
    row(5, 1, "Ollama URL", ttk.Entry(box_opt, textvariable=ourl_var))
    row(6, 0, "GPU", ttk.Checkbutton(box_opt, text="Use NVIDIA GPU when available", variable=gpu_var))
    ttk.Label(box_opt, text="Speech language: leave empty to auto-detect, or use a code such as en, sq, de.",
              style="Muted.TLabel").grid(row=7, column=0, columnspan=4, sticky="w", pady=(4, 0))
    for col in (1, 3):
        box_opt.columnconfigure(col, weight=1)

    # run controls
    controls = ttk.Frame(main)
    controls.pack(fill="x", pady=(12, 0))
    start_btn = ttk.Button(controls, text="Create clips", style="Accent.TButton")
    start_btn.pack(side="left")
    cancel_btn = ttk.Button(controls, text="Cancel", state="disabled")
    cancel_btn.pack(side="left", padx=8)
    open_btn = ttk.Button(controls, text="Open output folder", command=lambda: open_folder(
        state["outdir_last"] or outdir_var.get()))
    open_btn.pack(side="right")
    progress = ttk.Progressbar(main, maximum=100)
    progress.pack(fill="x", pady=(10, 0))

    log_box = tk.Text(main, height=12, bg=PANEL, fg=FG, insertbackground=FG, relief="flat", wrap="word",
                      highlightthickness=0, state="disabled")
    log_box.pack(fill="both", expand=True, pady=(10, 0))

    def append_log(text):
        log_box.configure(state="normal")
        log_box.insert("end", text + "\n")
        log_box.see("end")
        log_box.configure(state="disabled")

    def set_running(running):
        state["running"] = running
        start_btn.configure(state="disabled" if running else "normal")
        cancel_btn.configure(state="normal" if running else "disabled")

    def worker(cfg, cancel):
        ctx = Ctx(log=lambda m: messages.put(("log", m)), progress=lambda f: messages.put(("progress", f)),
                  cancel=cancel)
        try:
            outputs = run_pipeline(cfg, ctx)
            messages.put(("done", outputs))
        except Cancelled:
            messages.put(("cancelled", None))
        except Exception as exc:  # surface any failure in the window instead of dying silently
            messages.put(("error", str(exc)))

    def start():
        if state["running"]:
            return
        reframe_key = next((k for k, v in REFRAMES.items() if v == reframe_var.get()), "crop")
        try:
            cfg = Config(inputs=list(files), outdir=outdir_var.get().strip(), mode=mode_var.get(),
                         length=int(length_var.get()), max_clips=int(clips_var.get() or 0),
                         aspect=aspect_var.get(), quality=quality_var.get(), reframe=reframe_key,
                         captions=captions_var.get(), caption_style=cstyle_var.get(),
                         whisper_model=whisper_var.get(), language=lang_var.get().strip(),
                         ollama_model=omodel_var.get().strip(), ollama_url=ourl_var.get().strip(),
                         gpu=gpu_var.get())
            cfg.inputs = expand_inputs(cfg.inputs)
            validate(cfg)
        except (ValueError, tk.TclError) as exc:
            messagebox.showerror("ClipLab", str(exc))
            return
        state["cancel"] = threading.Event()
        state["outdir_last"] = cfg.outdir
        progress["value"] = 0
        set_running(True)
        append_log("Starting...")
        threading.Thread(target=worker, args=(cfg, state["cancel"]), daemon=True).start()

    def cancel():
        if state["cancel"] is not None:
            state["cancel"].set()
            append_log("Cancelling...")

    start_btn.configure(command=start)
    cancel_btn.configure(command=cancel)

    def poll():
        try:
            while True:
                kind, value = messages.get_nowait()
                if kind == "log":
                    append_log(value)
                elif kind == "progress":
                    progress["value"] = value * 100
                elif kind == "done":
                    set_running(False)
                    messagebox.showinfo("ClipLab", f"Done. {len(value)} clip(s) created.")
                elif kind == "cancelled":
                    set_running(False)
                    append_log("Cancelled.")
                elif kind == "error":
                    set_running(False)
                    append_log(f"Error: {value}")
                    messagebox.showerror("ClipLab", value)
        except queue.Empty:
            pass
        root.after(120, poll)

    if initial_files:
        add_files(initial_files)
    poll()
    root.mainloop()
    return 0


# --------------------------------------------------------------------------- command line

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="ClipLab: local AI video clipper. Run without files to open the GUI.")
    p.add_argument("inputs", nargs="*", help="video files or folders")
    p.add_argument("-o", "--outdir", default=str(Path.home() / "ClipLab"), help="output folder")
    p.add_argument("--gui", action="store_true", help="open the graphical interface")
    p.add_argument("--mode", choices=["ai", "fixed"], default="ai")
    p.add_argument("--length", type=int, default=60, help="max clip length in seconds")
    p.add_argument("--max-clips", type=int, default=0, help="0 = auto")
    p.add_argument("--aspect", choices=list(ASPECTS), default="9:16")
    p.add_argument("--quality", choices=list(QUALITIES), default="1080p")
    p.add_argument("--reframe", choices=list(REFRAMES), default="crop")
    p.add_argument("--no-captions", action="store_true")
    p.add_argument("--caption-style", choices=list(CAPTION_STYLES), default="highlight")
    p.add_argument("--whisper-model", default="small", help=", ".join(WHISPER_MODELS))
    p.add_argument("--language", default="", help="speech language code, empty = auto-detect")
    p.add_argument("--ollama-model", default="llama3.1:8b")
    p.add_argument("--ollama-url", default="http://localhost:11434")
    p.add_argument("--cpu", action="store_true", help="do not use the NVIDIA GPU")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.gui or not args.inputs:
        return launch_gui(args.inputs)
    cfg = Config(inputs=args.inputs, outdir=args.outdir, mode=args.mode, length=args.length,
                 max_clips=args.max_clips, aspect=args.aspect, quality=args.quality, reframe=args.reframe,
                 captions=not args.no_captions, caption_style=args.caption_style,
                 whisper_model=args.whisper_model, language=args.language,
                 ollama_model=args.ollama_model, ollama_url=args.ollama_url, gpu=not args.cpu)
    ctx = Ctx(log=print)
    try:
        run_pipeline(cfg, ctx)
    except Cancelled:
        print("Cancelled.", file=sys.stderr)
        return 130
    except (RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        ctx.cancel.set()
        print("Cancelled.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
