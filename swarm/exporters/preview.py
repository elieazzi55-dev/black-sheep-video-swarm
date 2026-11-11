"""Renders a small preview video of an edit with ffmpeg.

The preview shows the cut, the punch-ins and the words on screen, so the team
can check an edit on a phone before opening CapCut. It is a rough picture:
text size and font are approximate, and music and sound effects are left out.
The CapCut draft is the real deliverable.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

from .. import media
from ..models import Clip, EditPlan, TextItem

PIXELS_PER_SIZE_UNIT = 5.2      # rough match between CapCut's text size and pixels on a 1920-high canvas
MAX_LINE_WIDTH = 0.82
MAX_OVERLAYS = 70
FONT_CANDIDATES = [
    "arialbd.ttf", "segoeuib.ttf", "tahomabd.ttf",          # Windows
    "Arial Bold.ttf", "Helvetica.ttc",                       # macOS
    "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf",        # Linux
]


def _even(value: float) -> int:
    return max(2, int(round(value / 2.0)) * 2)


def _rgba(color: str, alpha: int = 255) -> tuple[int, int, int, int]:
    value = (color or "#FFFFFF").lstrip("#")
    if len(value) != 6:
        value = "FFFFFF"
    return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16), alpha)


ARABIC = re.compile("[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")


def _has_shaping_engine() -> bool:
    """True when this copy of Pillow can join Arabic letters and lay them out right to left itself."""
    try:
        from PIL import features

        return bool(features.check("raqm"))
    except Exception:
        return False


def _font(size: int):
    from PIL import ImageFont

    # Without the shaping engine, ask for the plain layout so the result is the same on every computer.
    options = {} if _has_shaping_engine() else {"layout_engine": ImageFont.Layout.BASIC}
    for name in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size, **options)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _for_display(line: str) -> str:
    """Arabic ready to draw.

    Pillow on Windows usually ships without its Arabic shaping engine, and then
    draws Arabic as separate letters running left to right. When that is the
    case the letters are joined and ordered here instead.
    """
    if not ARABIC.search(line) or _has_shaping_engine():
        return line
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display

        return get_display(arabic_reshaper.reshape(line))
    except Exception:
        return line


def _wrap(draw, text: str, font, max_width: float) -> list[str]:
    lines: list[str] = []
    for paragraph in text.splitlines() or [text]:
        current = ""
        for word in paragraph.split():
            candidate = f"{current} {word}".strip()
            if current and draw.textlength(_for_display(candidate), font=font) > max_width:
                lines.append(current)
                current = word
            else:
                current = candidate
        if current:
            lines.append(current)
    return lines or [text]


def draw_text(text: TextItem, width: int, height: int, path: Path) -> None:
    """One line of on-screen text as a see-through picture the size of the frame."""
    from PIL import Image, ImageDraw

    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    size = max(12, int(text.size * PIXELS_PER_SIZE_UNIT * height / 1920))
    font = _font(size)
    lines = [_for_display(line) for line in _wrap(draw, text.text, font, MAX_LINE_WIDTH * width)]
    line_height = size * 1.25
    block_height = line_height * len(lines)
    block_width = max(draw.textlength(line, font=font) for line in lines)
    center_x = width / 2
    center_y = height / 2 - text.y * height / 2
    top = center_y - block_height / 2

    if text.box:
        pad = size * 0.45
        draw.rounded_rectangle(
            [center_x - block_width / 2 - pad, top - pad * 0.5, center_x + block_width / 2 + pad, top + block_height + pad * 0.5],
            radius=pad * 0.6,
            fill=_rgba(text.box, 255 if text.role == "cta" else 217),
        )
    stroke = max(1, size // 9) if text.stroke else 0
    for index, line in enumerate(lines):
        draw.text(
            (center_x, top + line_height * (index + 0.5)),
            line,
            font=font,
            fill=_rgba(text.color),
            anchor="mm",
            stroke_width=stroke,
            stroke_fill=_rgba(text.stroke) if text.stroke else None,
        )
    image.save(path)


def draw_logo(plan: EditPlan, width: int, height: int, path: Path) -> bool:
    from PIL import Image

    try:
        logo = Image.open(plan.logo.path).convert("RGBA")
    except Exception:
        return False
    target_width = max(8, int(width * plan.logo.width_fraction))
    target_height = max(8, int(target_width * logo.height / logo.width))
    logo = logo.resize((target_width, target_height))
    frame = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    center_x = width / 2 + plan.logo.x * width / 2
    center_y = height / 2 - plan.logo.y * height / 2
    frame.alpha_composite(logo, (int(center_x - target_width / 2), int(center_y - target_height / 2)))
    frame.save(path)
    return True


def render_preview(plan: EditPlan, out_path: Path, clips: list[Clip], scale: float = 0.5) -> Path:
    """Writes the preview MP4 and returns its path. Raises MediaError when ffmpeg fails."""
    if not plan.timeline:
        raise media.MediaError("The edit has no footage, so there is nothing to preview.")
    by_path = {clip.path: clip for clip in clips}
    width, height = _even(plan.width * scale), _even(plan.height * scale)
    canvas_ratio = plan.width / plan.height

    args: list[str] = ["-y"]
    chains: list[str] = []
    pads: list[str] = []
    for index, item in enumerate(plan.timeline):
        clip = by_path.get(item.path)
        args += ["-ss", f"{item.src_in:.3f}", "-t", f"{item.duration:.3f}", "-i", item.path]
        clip_ratio = (clip.width / clip.height) if clip else canvas_ratio
        letterbox = item.fill_scale <= 1.001 and abs(clip_ratio - canvas_ratio) / canvas_ratio > 0.02
        if letterbox:
            picture = (
                f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black"
            )
        else:
            picture = (
                f"scale={_even(width * item.zoom)}:{_even(height * item.zoom)}:force_original_aspect_ratio=increase,"
                f"crop={width}:{height}"
            )
        chains.append(f"[{index}:v]setpts=PTS-STARTPTS,fps={plan.fps},{picture},setsar=1,format=yuv420p[v{index}]")
        if clip is not None and clip.has_audio and item.volume > 0:
            chains.append(
                f"[{index}:a]asetpts=PTS-STARTPTS,volume={item.volume:.2f},aresample=44100,"
                f"aformat=sample_fmts=fltp:channel_layouts=stereo,apad,atrim=duration={item.duration:.3f}[a{index}]"
            )
        else:
            chains.append(f"anullsrc=channel_layout=stereo:sample_rate=44100,atrim=duration={item.duration:.3f}[a{index}]")
        pads.append(f"[v{index}][a{index}]")
    count = len(plan.timeline)
    chains.append("".join(pads) + f"concat=n={count}:v=1:a=1[vcat][acat]")

    with tempfile.TemporaryDirectory(prefix="swarm_preview_") as folder:
        work = Path(folder)
        overlays: list[tuple[Path, float | None, float | None]] = []
        if plan.logo is not None:
            logo_path = work / "logo.png"
            if draw_logo(plan, width, height, logo_path):
                overlays.append((logo_path, None, None))
        texts = [text for text in plan.texts if text.text.strip()]
        if len(texts) + len(overlays) > MAX_OVERLAYS:
            texts = [text for text in texts if text.role != "caption"]   # too many to burn in: skip speech captions
        for index, text in enumerate(texts[:MAX_OVERLAYS]):
            text_path = work / f"text_{index:03d}.png"
            draw_text(text, width, height, text_path)
            overlays.append((text_path, text.start, text.end))

        last = "vcat"
        for index, (path, start, end) in enumerate(overlays):
            args += ["-i", str(path)]
            window = "" if start is None else f":enable='between(t,{start:.3f},{end:.3f})'"
            chains.append(f"[{last}][{count + index}:v]overlay=0:0{window}[o{index}]")
            last = f"o{index}"

        out_path.parent.mkdir(parents=True, exist_ok=True)
        args += [
            "-filter_complex", ";".join(chains),
            "-map", f"[{last}]", "-map", "[acat]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "27", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(out_path),
        ]
        result = media.run_ffmpeg(args)
    if result.returncode != 0 or not out_path.exists():
        tail = " ".join(result.stderr.strip().splitlines()[-3:])
        raise media.MediaError(f"The preview could not be rendered. ffmpeg said: {tail}")
    return out_path
