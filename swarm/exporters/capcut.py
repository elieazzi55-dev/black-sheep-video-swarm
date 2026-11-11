"""Writes an edit as a CapCut project (a "draft") the editor opens and finishes.

Uses the open-source pycapcut library. It writes CapCut's project files; it does
not control the CapCut app. Export is still a person pressing Export in CapCut.
CapCut can change its file format in an update. If a draft stops opening, the
edit plan and the preview video in the same folder still hold the whole edit.
"""

from __future__ import annotations

import re
from pathlib import Path

from ..models import Clip, EditPlan, TextItem

MICRO = 1_000_000
MUSIC_VOLUME = 0.30
SFX_VOLUME = 0.80
MAX_LINE_WIDTH = 0.82


class CapCutError(RuntimeError):
    """The draft could not be written. The message says why."""


def _us(seconds: float) -> int:
    return int(round(seconds * MICRO))


def _rgb(color: str) -> tuple[float, float, float]:
    value = (color or "#FFFFFF").lstrip("#")
    if len(value) != 6:
        value = "FFFFFF"
    return tuple(int(value[index:index + 2], 16) / 255.0 for index in (0, 2, 4))  # type: ignore[return-value]


def safe_name(name: str) -> str:
    """A folder name Windows accepts."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", name)
    return re.sub(r"\s+", " ", cleaned).strip(" .")[:80] or "Black Sheep edit"


class _Lanes:
    """Hands out tracks so that no two pieces on one track overlap in time."""

    def __init__(self, script, track_type, prefix: str, base_index: int = 0) -> None:
        self.script = script
        self.track_type = track_type
        self.prefix = prefix
        self.base_index = base_index
        self.ends: list[int] = []

    def place(self, start: int, end: int) -> str:
        for index, lane_end in enumerate(self.ends):
            if start >= lane_end:
                self.ends[index] = end
                return f"{self.prefix}_{index + 1}"
        self.ends.append(end)
        name = f"{self.prefix}_{len(self.ends)}"
        self.script.add_track(self.track_type, name, relative_index=self.base_index + len(self.ends))
        return name


def export_capcut(plan: EditPlan, drafts_dir: Path, draft_name: str, clips: list[Clip]) -> Path:
    """Creates the draft folder inside `drafts_dir` and returns its path."""
    try:
        import pycapcut as cc
    except ImportError as error:
        raise CapCutError("pycapcut is not installed. Run: pip install -r requirements.txt") from error

    if not plan.timeline:
        raise CapCutError("The edit has no footage, so there is nothing to put in a draft.")
    drafts_dir = Path(drafts_dir)
    drafts_dir.mkdir(parents=True, exist_ok=True)
    name = safe_name(draft_name)
    by_path = {clip.path: clip for clip in clips}

    script = cc.DraftFolder(str(drafts_dir)).create_draft(name, plan.width, plan.height, fps=plan.fps, allow_replace=True)
    script.add_track(cc.TrackType.video, "main")

    # -- footage -------------------------------------------------------------
    materials: dict[str, object] = {}

    def material(path: str):
        if path not in materials:
            try:
                item = cc.VideoMaterial(path)
            except Exception as error:
                raise CapCutError(f"CapCut's draft writer could not read {Path(path).name}: {error}") from error
            clip = by_path.get(path)
            if clip is not None and clip.rotated:
                # Phone footage: store the size as it is shown, not as it is stored.
                item.width, item.height = clip.width, clip.height
            materials[path] = item
        return materials[path]

    cursor = 0
    for item in plan.timeline:
        source = material(item.path)
        src_in = _us(item.src_in)
        length = min(_us(item.duration), source.duration - src_in)
        if length < MICRO // 10:
            continue
        scale = item.fill_scale * item.zoom
        segment = cc.VideoSegment(
            source,
            cc.Timerange(cursor, length),
            source_timerange=cc.Timerange(src_in, length),
            speed=1.0,
            volume=item.volume,
            clip_settings=cc.ClipSettings(scale_x=scale, scale_y=scale),
        )
        script.add_segment(segment, "main")
        cursor += length
    total = cursor
    if total <= 0:
        raise CapCutError("None of the pieces could be placed. Check that the footage files still exist.")

    # -- logo ----------------------------------------------------------------
    if plan.logo is not None and Path(plan.logo.path).exists():
        try:
            logo = cc.VideoMaterial(plan.logo.path)
            fit = min(plan.width / logo.width, plan.height / logo.height)
            scale = plan.logo.width_fraction * plan.width / (logo.width * fit)
            script.add_track(cc.TrackType.video, "logo", relative_index=1)
            script.add_segment(cc.VideoSegment(
                logo,
                cc.Timerange(0, total),
                clip_settings=cc.ClipSettings(scale_x=scale, scale_y=scale, transform_x=plan.logo.x, transform_y=plan.logo.y),
            ), "logo")
        except Exception:
            plan.notes.append("The logo could not be added to the draft. Add it by hand in CapCut.")

    # -- words ---------------------------------------------------------------
    lanes = _Lanes(script, cc.TrackType.text, "text")
    for text in sorted(plan.texts, key=lambda entry: (entry.role == "caption", entry.start)):
        start = max(0, min(total, _us(text.start)))
        end = max(0, min(total, _us(text.end)))
        if end - start < MICRO // 10 or not text.text.strip():
            continue
        script.add_segment(_text_segment(cc, text, start, end), lanes.place(start, end))

    # -- sound ---------------------------------------------------------------
    if plan.music_path and Path(plan.music_path).exists():
        try:
            music = cc.AudioMaterial(plan.music_path)
            script.add_track(cc.TrackType.audio, "music")
            script.add_segment(cc.AudioSegment(music, cc.Timerange(0, min(music.duration, total)), volume=MUSIC_VOLUME), "music")
        except Exception:
            plan.notes.append("The music file could not be added to the draft. Add it by hand in CapCut.")

    sfx_lanes = _Lanes(script, cc.TrackType.audio, "sfx", base_index=1)
    sounds: dict[str, object] = {}
    for marker in plan.sfx:
        if not marker.path or not Path(marker.path).exists():
            continue
        try:
            if marker.path not in sounds:
                sounds[marker.path] = cc.AudioMaterial(marker.path)
            sound = sounds[marker.path]
            start = _us(marker.at)
            length = min(sound.duration, total - start)
            if length < MICRO // 20:
                continue
            script.add_segment(
                cc.AudioSegment(sound, cc.Timerange(start, length), volume=SFX_VOLUME),
                sfx_lanes.place(start, start + length),
            )
        except Exception:
            continue

    script.save()
    return drafts_dir / name


def _text_segment(cc, text: TextItem, start: int, end: int):
    font = getattr(cc.FontType, text.font, None) if text.font else None
    style = cc.TextStyle(
        size=text.size,
        bold=text.bold,
        color=_rgb(text.color),
        align=1,
        auto_wrapping=True,
        max_line_width=MAX_LINE_WIDTH,
    )
    border = cc.TextBorder(color=_rgb(text.stroke), width=40.0) if text.stroke else None
    background = cc.TextBackground(color=text.box, alpha=1.0 if text.role == "cta" else 0.85) if text.box else None
    return cc.TextSegment(
        text.text,
        cc.Timerange(start, end - start),
        font=font,
        style=style,
        clip_settings=cc.ClipSettings(transform_y=text.y),
        border=border,
        background=background,
    )
