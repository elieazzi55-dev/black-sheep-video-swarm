"""Makes small test videos with ffmpeg so the tests need no real footage."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from swarm import media  # noqa: E402


def make_clip(path: Path, source: str, seconds: float, size: str = "540x960", audio: str | None = None,
              extra_in: list[str] | None = None) -> Path:
    """One synthetic clip. `audio` is an ffmpeg audio filter chain applied to a sine tone."""
    joiner = ":" if "=" in source else "="
    args = ["-y", "-f", "lavfi", "-t", str(seconds), "-i", f"{source}{joiner}size={size}:rate=30"]
    if audio is not None:
        args += ["-f", "lavfi", "-t", str(seconds), "-i", "sine=frequency=440", "-af", audio, "-c:a", "aac"]
    args += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path)]
    result = media.run_ffmpeg(args)
    assert path.exists() and path.stat().st_size > 0, result.stderr[-500:]
    return path


@pytest.fixture(scope="session")
def footage(tmp_path_factory) -> Path:
    """A small shoot folder: three upright clips, one sideways clip, one with a hard cut."""
    folder = tmp_path_factory.mktemp("footage")

    # Talking-style clip: sound, with a silent gap from 2s to 4s.
    make_clip(folder / "01_talking.mp4", "testsrc2", 7, audio="volume=0:enable='between(t,2,4)'")
    # Busy clip with constant sound.
    make_clip(folder / "02_action.mp4", "mandelbrot", 6, audio="volume=0.5")
    # Quiet clip, no sound at all.
    make_clip(folder / "03_product.mp4", "smptebars", 5)
    # Shot sideways.
    make_clip(folder / "04_wide.mp4", "testsrc", 6, size="960x540")

    # One file with a hard cut in the middle.
    part_a = make_clip(folder / "_a.mp4", "color=c=red", 3)
    part_b = make_clip(folder / "_b.mp4", "testsrc2", 3)
    joined = folder / "05_two_shots.mp4"
    media.run_ffmpeg([
        "-y", "-i", str(part_a), "-i", str(part_b),
        "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(joined),
    ])
    part_a.unlink()
    part_b.unlink()
    assert joined.exists()
    return folder


@pytest.fixture(scope="session")
def long_video(tmp_path_factory) -> Path:
    """One longer finished video, the kind a Story is cut out of."""
    folder = tmp_path_factory.mktemp("long")
    return make_clip(folder / "full_video.mp4", "mandelbrot", 40, audio="volume=0.4")
