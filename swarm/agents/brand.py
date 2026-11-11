"""Brand agent: makes the edit look like the client. Plain code, no Claude.

It reads the brand block of the client file and applies the colours, the
font, the logo and the music to everything the captions agent placed.
"""

from __future__ import annotations

from ..config import resolve_path
from ..models import EditPlan, LogoItem, TextItem
from .base import Agent, has_placeholder

# Text sizes in CapCut's own units, for a 1080x1920 canvas.
CTA_LINE_CHARS = 24   # a call to action line longer than this is split or shrunk
SIZES = {"hook": 15.0, "attention": 13.0, "pop": 13.0, "label": 11.0, "cta": 12.0, "caption": 10.0, "handle": 7.0}


def capcut_font_names() -> list[str]:
    """The fonts CapCut ships that the draft writer can set by name."""
    try:
        import pycapcut

        return list(pycapcut.FontType.__members__)
    except Exception:
        return []


class BrandAgent(Agent):
    name = "brand"
    uses_claude = False

    def run(self, plan: EditPlan) -> EditPlan:
        brand = self.ctx.client.brand
        scale = brand.text_scale if brand.text_scale > 0 else 1.0
        font = brand.font if brand.font and brand.font in capcut_font_names() else None

        for text in plan.texts:
            self._style(text, scale, font)

        logo = resolve_path(brand.logo)
        if logo is not None:
            plan.logo = self._place_logo(str(logo), brand.logo_position, plan)
        elif brand.logo:
            plan.notes.append(f"The logo file was not found: {brand.logo}. Add the logo by hand, or fix the path in the client file.")

        music = resolve_path(self.ctx.client.music)
        if music is not None:
            plan.music_path = str(music)
        elif self.ctx.client.music:
            plan.notes.append(f"The music file was not found: {self.ctx.client.music}.")

        if brand.font and font is None:
            plan.notes.append(f"CapCut has no built-in font called {brand.font}. Run `python -m swarm fonts` to see the names it accepts.")
        if brand.brand_font:
            if font:
                plan.notes.append(f"Text is set in {font}. The brand font is: {brand.brand_font}. Swap it in CapCut where it matters.")
            else:
                plan.notes.append(f"Brand font: {brand.brand_font}. Apply it to the text in CapCut.")
        self.say(f"styled {len(plan.texts)} lines" + (", logo placed" if plan.logo else ""))
        return plan

    def _place_logo(self, path: str, position: str, plan: EditPlan) -> LogoItem:
        """Sits the logo just under the top safe line, clear of the app's buttons and of the hook line."""
        try:
            from PIL import Image

            with Image.open(path) as image:
                width, height = image.size
        except Exception:
            width, height = 2, 1
        fraction = 0.26 if width / max(1, height) >= 1.6 else 0.16
        logo_height = plan.width * fraction * height / max(1, width)
        height_units = logo_height / (plan.height / 2)
        top = 1.0 - 2.0 * self.ctx.fmt.safe_top
        side = 1.0 - 0.10 - fraction
        x = {"top_left": -side, "top_right": side}.get(position, 0.0)
        return LogoItem(path=path, position=position, width_fraction=fraction, x=round(x, 3), y=round(top - height_units / 2, 3))

    def _style(self, text: TextItem, scale: float, font: str | None) -> None:
        brand = self.ctx.client.brand
        text.size = round(SIZES.get(text.role, 10.0) * scale, 1)
        text.font = font
        text.bold = True
        if text.role == "cta":
            # A long call to action breaks at its separator and shrinks, so it stays a tidy two-line tag.
            if len(text.text) > CTA_LINE_CHARS and "\n" not in text.text and not has_placeholder(text.text):
                for separator in (" · ", " | ", " - ", ": "):
                    if separator in text.text:
                        head, tail = text.text.split(separator, 1)
                        keep = separator.strip() if separator == ": " else ""
                        text.text = f"{head}{keep}\n{tail}"
                        break
            longest = max(len(line) for line in text.text.split("\n"))
            if longest > CTA_LINE_CHARS:
                text.size = round(text.size * max(0.7, CTA_LINE_CHARS / longest), 1)
            # The call to action is a solid tag in the accent colour.
            text.color = brand.accent_text_color
            text.box = brand.accent_color
            text.stroke = None
        elif brand.text_box:
            text.color = brand.text_color
            text.box = brand.box_color
            text.stroke = None
        else:
            text.color = brand.text_color
            text.box = None
            text.stroke = brand.stroke_color or None
