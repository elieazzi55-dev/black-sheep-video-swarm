"""Retention agent: keeps the picture changing so a viewer does not swipe away.

Claude suggests where to punch in, pop a word or land a sound. Code then
guarantees the rule the mode sets: no shot holds still longer than it allows.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from ..config import SFX_DIR, ModeSpec
from ..models import RetentionPlan, SfxItem, TimelineItem
from .base import PROMISE_WORDS, Agent, find_banned, word_count
from .cutting import Cut, CuttingAgent

PUNCH_IN = 1.12          # how far a punch-in enlarges the picture
MIN_SIDE = 0.6           # a punch-in never leaves a piece shorter than this
SFX_KINDS = ("whoosh", "pop", "hit", "riser")
AUDIO_EXTENSIONS = (".mp3", ".wav", ".m4a", ".aac")

SYSTEM = """You are the retention agent in Black Sheep's video editing team. The cut is already built. Your job is to keep a viewer's eye moving so they do not swipe away. In this edit something on screen should change at least every {max_static:g} seconds.

You are given the timeline: every shot with its start time, its length, its role and what it shows, and the words already on screen.

Add interrupts where the picture would otherwise sit still:
- zoom: a punch-in on a held shot. Value "in". Use it on talking shots and on details worth a closer look. Never in the first or last 0.6 seconds of a shot.
- text_pop: one to three words that land on a moment, in this language: {language}. Use it for emphasis only. It must not state a new fact, a price or a number.
- sfx: a sound on a cut or on a hit. Value is one of whoosh, pop, hit, riser. A riser leads into the attention moment and a hit lands on it.

Leave alone any spot where a cut or a new line of text already changes the picture within half a second. Fewer is better: an edit that twitches is as easy to leave as one that sits still.

Never promise or guarantee anything to the viewer in a text_pop.

`music`: one line for the editor on the kind of track and where its beat should land. `notes`: anything the editor should finish by hand in CapCut, such as a transition or a colour fix you cannot do from here.
"""


@dataclass
class Retention:
    pops: list[tuple[float, str]] = field(default_factory=list)
    sfx: list[SfxItem] = field(default_factory=list)
    music: str = ""
    notes: list[str] = field(default_factory=list)


def find_sfx(kind: str, folder: Path = SFX_DIR) -> str | None:
    """A sound file the team dropped into assets/sfx, named after the kind (whoosh.mp3 ...)."""
    if not folder.is_dir():
        return None
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in AUDIO_EXTENSIONS and path.stem.lower().startswith(kind):
            return str(path.resolve())
    return None


def split_at(timeline: list[TimelineItem], time: float) -> bool:
    """Cuts the shot playing at `time` in two and punches in on the second half."""
    for index, item in enumerate(timeline):
        if item.start + MIN_SIDE <= time <= item.end - MIN_SIDE:
            offset = round(time - item.start, 3)
            second = item.model_copy(update={
                "src_in": round(item.src_in + offset, 3),
                "start": round(time, 3),
                "zoom": 1.0 if item.zoom > 1.0 else PUNCH_IN,
            })
            item.src_out = round(item.src_in + offset, 3)
            timeline.insert(index + 1, second)
            return True
    return False


class RetentionAgent(Agent):
    name = "retention"

    def run(self, cut: Cut, mode: ModeSpec) -> Retention:
        ctx = self.ctx
        result = Retention()
        if not cut.timeline:
            return result

        plan: RetentionPlan | None = None
        if not ctx.llm.offline:
            shots = "\n".join(
                f"- {item.start:.2f}s for {item.duration:.2f}s | {item.role} | sound {'on' if item.volume > 0 else 'off'} | {item.what or item.clip_id}"
                for item in cut.timeline
            )
            words = "\n".join(
                f"- {span.start:.2f}-{span.end:.2f}s | {span.role} | {span.text}" for span in cut.spans if span.text
            ) or "(none)"
            self.say("looking for places the picture sits still")
            plan = ctx.llm.ask(
                self.name,
                SYSTEM.format(max_static=mode.max_static_seconds, language=ctx.client.language),
                (
                    f"MODE: {mode.label}. Pacing: {mode.pacing}\n"
                    f"TOTAL LENGTH: {cut.duration:.2f} seconds\n\n"
                    f"TIMELINE\n{shots}\n\nWORDS ALREADY ON SCREEN\n{words}"
                ),
                RetentionPlan,
            )

        zooms = 0
        if plan is not None:
            result.music = plan.music.strip()
            result.notes = [note.strip() for note in plan.notes if note.strip()]
            banned = PROMISE_WORDS + ctx.client.never_say
            for interrupt in sorted(plan.interrupts, key=lambda entry: entry.at):
                at = round(interrupt.at, 2)
                if not 0.0 <= at < cut.duration:
                    continue
                if interrupt.kind == "zoom":
                    if split_at(cut.timeline, at):
                        zooms += 1
                elif interrupt.kind == "text_pop":
                    text = interrupt.value.strip()
                    # Emphasis only: no new facts, no numbers, no promises.
                    if text and word_count(text) <= 3 and not re.search(r"\d", text) and not find_banned(text, banned):
                        result.pops.append((at, text))
                elif interrupt.kind == "sfx":
                    kind = interrupt.value.strip().lower()
                    if kind in SFX_KINDS:
                        result.sfx.append(SfxItem(at=at, kind=kind, path=find_sfx(kind)))

        # The guarantee: no shot holds longer than the mode allows without a punch-in.
        forced = self._break_up_long_shots(cut.timeline, mode.max_static_seconds)
        CuttingAgent._lay_out(cut.timeline)

        if not result.sfx:
            result.sfx = self._default_sfx(cut)

        self.say(f"{zooms + forced} punch-ins, {len(result.pops)} text pops, {len(result.sfx)} sound markers")
        return result

    @staticmethod
    def _break_up_long_shots(timeline: list[TimelineItem], max_static: float) -> int:
        added = 0
        index = 0
        while index < len(timeline):
            item = timeline[index]
            if item.role not in ("cta", "story") and item.duration > max_static + 0.05:
                parts = math.ceil(item.duration / max_static)
                step = item.duration / parts
                if step >= MIN_SIDE and split_at(timeline, item.start + step):
                    added += 1
            index += 1
        return added

    @staticmethod
    def _default_sfx(cut: Cut) -> list[SfxItem]:
        """A whoosh out of the hook and a hit on the attention moment."""
        markers: list[SfxItem] = []
        hook = next((span for span in cut.spans if span.role == "hook"), None)
        attention = next((span for span in cut.spans if span.role == "attention"), None)
        if hook is not None and hook.end < cut.duration - 0.5 and any(span.role == "body" for span in cut.spans):
            markers.append(SfxItem(at=round(hook.end, 2), kind="whoosh", path=find_sfx("whoosh")))
        if attention is not None:
            markers.append(SfxItem(at=round(attention.start, 2), kind="hit", path=find_sfx("hit")))
        return markers
