"""Reads the footage: size and length, hard cuts, movement, silence, stills and speech.

Everything here runs on the editor's own computer with ffmpeg. Nothing is
uploaded except the small stills the footage agent sends to Claude.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Optional

from .config import Settings
from .models import Clip, Word

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm", ".mts", ".3gp"}

SCENE_CUT_SCORE = 0.40      # a jump this large between two sampled frames is a hard cut
SILENCE_DB = -32            # quieter than this counts as silence
SILENCE_MIN_SECONDS = 0.35


class MediaError(RuntimeError):
    """A problem with a video file or with ffmpeg. The message says what to do."""


# ----------------------------------------------------------------------------
# ffmpeg
# ----------------------------------------------------------------------------

@lru_cache(maxsize=1)
def ffmpeg_exe() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as error:  # pragma: no cover - depends on the machine
        raise MediaError(
            "ffmpeg was not found. Run: pip install imageio-ffmpeg  (or install ffmpeg and add it to PATH)."
        ) from error


def run_ffmpeg(args: list[str], timeout: int = 1800) -> subprocess.CompletedProcess:
    command = [ffmpeg_exe(), "-hide_banner", "-nostdin", *args]
    try:
        return subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout
        )
    except subprocess.TimeoutExpired as error:
        raise MediaError(f"ffmpeg took too long on: {' '.join(args[:6])} ...") from error


# ----------------------------------------------------------------------------
# One file
# ----------------------------------------------------------------------------

def _number(value) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def probe(path: Path) -> dict:
    """Length, size as it is displayed, frame rate and whether there is sound."""
    from pymediainfo import MediaInfo

    info = MediaInfo.parse(str(path))
    if not info.video_tracks:
        raise MediaError(f"{path.name} has no video in it.")
    video = info.video_tracks[0]
    general = info.general_tracks[0] if info.general_tracks else None

    duration_ms = _number(getattr(video, "duration", None))
    if not duration_ms and general is not None:
        duration_ms = _number(getattr(general, "duration", None))
    width = _number(getattr(video, "width", None))
    height = _number(getattr(video, "height", None))
    if not duration_ms or not width or not height:
        raise MediaError(f"Could not read the length or size of {path.name}.")

    # Phones store upright video as sideways pixels plus a rotation tag.
    rotation = _number(getattr(video, "rotation", None)) or 0.0
    rotated = int(round(abs(rotation))) % 180 == 90
    if rotated:
        width, height = height, width

    return {
        "duration": round(duration_ms / 1000.0, 3),
        "width": int(width),
        "height": int(height),
        "fps": _number(getattr(video, "frame_rate", None)) or 30.0,
        "has_audio": bool(info.audio_tracks),
        "rotated": rotated,
    }


def analyze_motion(path: Path, duration: float) -> tuple[list[float], list[float]]:
    """Returns (hard cut times, movement for each second of the clip from 0 to 1)."""
    result = run_ffmpeg([
        "-nostats", "-i", str(path), "-an",
        "-vf", "fps=8,scale=160:-2,select='gte(scene,0)',metadata=print:file=-",
        "-f", "null", "-",
    ])
    times: list[float] = []
    scores: list[float] = []
    current: Optional[float] = None
    for line in result.stdout.splitlines():
        match = re.search(r"pts_time:([0-9.]+)", line)
        if match:
            current = float(match.group(1))
            continue
        match = re.search(r"lavfi\.scene_score=([0-9.]+)", line)
        if match and current is not None:
            times.append(current)
            scores.append(float(match.group(1)))
            current = None

    cuts: list[float] = []
    for time, score in zip(times, scores):
        if score >= SCENE_CUT_SCORE and 0.3 < time < duration - 0.3:
            if not cuts or time - cuts[-1] > 0.5:
                cuts.append(round(time, 2))

    seconds = max(1, int(duration + 0.999))
    buckets: list[list[float]] = [[] for _ in range(seconds)]
    for time, score in zip(times, scores):
        if score < SCENE_CUT_SCORE:  # a hard cut is not movement
            buckets[min(seconds - 1, int(time))].append(score)
    # ffmpeg's score is small for ordinary movement, so scale it to a readable 0 to 1.
    activity = [round(min(1.0, 10.0 * sum(bucket) / len(bucket)), 3) if bucket else 0.0 for bucket in buckets]
    return cuts, activity


def detect_silence(path: Path, duration: float) -> list[list[float]]:
    """Returns the silent stretches as [start, end] pairs."""
    result = run_ffmpeg([
        "-nostats", "-i", str(path), "-vn",
        "-af", f"silencedetect=noise={SILENCE_DB}dB:d={SILENCE_MIN_SECONDS}",
        "-f", "null", "-",
    ])
    silences: list[list[float]] = []
    start: Optional[float] = None
    for line in result.stderr.splitlines():
        match = re.search(r"silence_start:\s*(-?[0-9.]+)", line)
        if match:
            start = max(0.0, float(match.group(1)))
            continue
        match = re.search(r"silence_end:\s*([0-9.]+)", line)
        if match and start is not None:
            silences.append([round(start, 2), round(min(duration, float(match.group(1))), 2)])
            start = None
    if start is not None:
        silences.append([round(start, 2), round(duration, 2)])
    return silences


def extract_frame(path: Path, time: float, out_path: Path, long_edge: int) -> bool:
    """Saves one still. Returns False when ffmpeg could not produce it."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scale = f"scale=w='if(gt(iw,ih),{long_edge},-2)':h='if(gt(iw,ih),-2,{long_edge})'"
    run_ffmpeg([
        "-y", "-ss", f"{max(0.0, time):.3f}", "-i", str(path),
        "-frames:v", "1", "-vf", scale, "-q:v", "5", str(out_path),
    ], timeout=120)
    return out_path.exists() and out_path.stat().st_size > 0


# ----------------------------------------------------------------------------
# A folder of footage
# ----------------------------------------------------------------------------

def find_videos(sources: Iterable[Path]) -> list[Path]:
    files: list[Path] = []
    for source in sources:
        source = Path(source)
        if source.is_dir():
            for path in sorted(source.rglob("*")):
                if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS and not path.name.startswith("."):
                    files.append(path)
        elif source.is_file():
            if source.suffix.lower() not in VIDEO_EXTENSIONS:
                raise MediaError(f"{source.name} is not a video file this tool reads.")
            files.append(source)
        else:
            raise MediaError(f"Footage not found: {source}")
    unique: list[Path] = []
    for path in files:
        if path.resolve() not in [other.resolve() for other in unique]:
            unique.append(path)
    return unique


def file_key(path: Path) -> str:
    """Changes when the file changes, so cached analysis is never stale."""
    stat = path.stat()
    raw = f"{path.resolve()}|{stat.st_size}|{int(stat.st_mtime)}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def scan_footage(
    sources: Iterable[Path],
    settings: Settings,
    cache_dir: Path,
    log: Callable[[str], None] = print,
) -> list[Clip]:
    """Reads every video once and remembers the result for the next run."""
    files = find_videos(sources)
    if not files:
        raise MediaError("No video files found in the footage you gave.")
    analysis_dir = cache_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    clips: list[Clip] = []
    for index, path in enumerate(files, start=1):
        clip_id = f"c{index:02d}"
        cache_file = analysis_dir / f"{file_key(path)}.json"
        data: Optional[dict] = None
        if cache_file.exists():
            try:
                data = json.loads(cache_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = None
        if data is None:
            try:
                data = probe(path)
            except MediaError as error:
                log(f"  skipped {path.name}: {error}")
                continue
            if data["duration"] < 0.5:
                log(f"  skipped {path.name}: shorter than half a second")
                continue
            log(f"  reading {path.name} ({data['duration']:.1f}s)")
            data["cuts"], data["activity"] = analyze_motion(path, data["duration"])
            data["silences"] = detect_silence(path, data["duration"]) if data["has_audio"] else []
            cache_file.write_text(json.dumps(data), encoding="utf-8")
        clips.append(Clip(id=clip_id, path=str(path.resolve()), name=path.name, **data))

    if not clips:
        raise MediaError("None of the video files could be read.")
    return clips


def frame_times(duration: float, settings: Settings) -> list[float]:
    """Evenly spaced times for the stills of one clip."""
    frames = settings.frames
    count = int(duration / max(0.1, frames.interval_seconds))
    count = max(frames.min_per_clip, min(frames.max_per_clip, count))
    step = duration / count
    return [round(min(duration - 0.05, step * (index + 0.5)), 2) for index in range(count)]


def frames_for(
    clip: Clip, times: list[float], settings: Settings, cache_dir: Path
) -> list[tuple[float, Path]]:
    """Stills of a clip at the given times. Already made stills are reused."""
    folder = cache_dir / "frames" / file_key(Path(clip.path))
    result: list[tuple[float, Path]] = []
    for time in times:
        time = max(0.0, min(clip.duration - 0.05, time))
        out_path = folder / f"{int(round(time * 1000)):08d}_{settings.frames.long_edge}.jpg"
        if out_path.exists() or extract_frame(Path(clip.path), time, out_path, settings.frames.long_edge):
            result.append((round(time, 2), out_path))
    return result


# ----------------------------------------------------------------------------
# Speech
# ----------------------------------------------------------------------------

_whisper_model = None


def transcription_available(settings: Settings) -> bool:
    mode = str(settings.transcription.enabled).lower()
    if mode in ("false", "no", "off"):
        return False
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        if mode in ("true", "yes", "on"):
            raise MediaError("Speech captions are switched on but faster-whisper is not installed. Run: pip install faster-whisper")
        return False
    return True


def transcribe(clip: Clip, settings: Settings, cache_dir: Path) -> list[Word]:
    """Word timings for the speech in a clip. Cached per file."""
    global _whisper_model
    cache_file = cache_dir / "speech" / f"{file_key(Path(clip.path))}_{settings.transcription.model}.json"
    if cache_file.exists():
        try:
            return [Word(**word) for word in json.loads(cache_file.read_text(encoding="utf-8"))]
        except (OSError, ValueError):
            pass

    from faster_whisper import WhisperModel

    if _whisper_model is None:
        _whisper_model = WhisperModel(settings.transcription.model, device="cpu", compute_type="int8")
    segments, _info = _whisper_model.transcribe(
        clip.path,
        language=settings.transcription.language or None,
        word_timestamps=True,
        vad_filter=True,
    )
    words: list[Word] = []
    for segment in segments:
        for word in segment.words or []:
            text = (word.word or "").strip()
            if text:
                words.append(Word(start=round(float(word.start), 2), end=round(float(word.end), 2), text=text))
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps([word.model_dump() for word in words], ensure_ascii=False), encoding="utf-8")
    return words


def add_speech(
    clips: list[Clip], settings: Settings, cache_dir: Path, log: Callable[[str], None] = print
) -> bool:
    """Fills in clip.words where there is sound. Returns False when speech-to-text is off."""
    if not transcription_available(settings):
        return False
    for clip in clips:
        if clip.sound_seconds < 1.0:
            continue
        try:
            clip.words = transcribe(clip, settings, cache_dir)
        except Exception as error:  # a broken model download must not stop the edit
            log(f"  speech-to-text failed on {clip.name}: {error}")
            return False
    return True
