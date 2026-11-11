"""What every agent shares: the job context and the rules for words on screen."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..config import Client, FormatSpec, Library, ModeSpec, Settings
from ..llm import LLM
from ..models import Clip

PLACEHOLDER = re.compile(r"\[(?:CONFIRM|HOOK|TEXT|PLACEHOLDER)[^\]]*\]", re.IGNORECASE)

# Words that promise a result. Blocked on screen for every client, in every mode.
PROMISE_WORDS = [
    "guarantee", "guaranteed", "guarantees", "100%", "promise", "promised", "proven results",
    "risk-free", "risk free", "no risk", "money back", "instant results",
    "مضمون", "مضمونة", "ضمان", "منضمن", "نضمن", "أكيد 100", "بدون مخاطرة",
]


@dataclass
class Context:
    """Everything an agent needs to know about the job it is part of."""

    settings: Settings
    library: Library
    client: Client
    fmt: FormatSpec
    brief: str
    llm: LLM
    cache_dir: Path
    clips: list[Clip] = field(default_factory=list)
    learnings: str = ""
    log: Callable[[str], None] = print

    def clip(self, clip_id: str) -> Clip | None:
        """Finds a clip by id. Forgives the ways an id gets written: C03, c3, "clip c03", 03."""
        wanted = (clip_id or "").strip().lower()
        for clip in self.clips:
            if clip.id == wanted:
                return clip
        match = re.fullmatch(r"(?:clip)?[\s_#-]*c?[\s_#-]*0*(\d{1,3})", wanted)
        if match:
            wanted = f"c{int(match.group(1)):02d}"
            for clip in self.clips:
                if clip.id == wanted:
                    return clip
        return None

    def mode(self, key: str) -> ModeSpec:
        return self.library.modes.get(key) or next(iter(self.library.modes.values()))


class Agent:
    """One specialist. `name` is how it shows up in the log and in settings.yaml."""

    name = "agent"
    uses_claude = True

    def __init__(self, ctx: Context) -> None:
        self.ctx = ctx

    def say(self, message: str) -> None:
        self.ctx.log(f"[{self.name}] {message}")


def screen_rules(ctx: Context) -> str:
    """The rules for any words a viewer will read. Shared by every agent that writes them."""
    never = ", ".join(ctx.client.never_say) if ctx.client.never_say else "nothing extra for this client"
    return (
        "Rules for words on screen:\n"
        f"- Language: {ctx.client.language}\n"
        "- Use only facts from the client file and the brief. Never invent a price, an offer, opening hours, "
        "a delivery detail, a review, an award or a number. If a line needs a fact you do not have, "
        "write [CONFIRM: what is missing] in its place and a person will fill it in.\n"
        "- Never promise or guarantee a result to the viewer. No \"guaranteed\", no \"100%\", no \"best in\" "
        "claims unless the client file states them.\n"
        f"- Never use these words or ideas: {never}.\n"
        "- The call to action is the client's own CTA line. You may shorten it for the screen. "
        "Keep the same action and the same contact detail, character for character."
    )


INSIDE_GOAL = (
    "The reason this video exists is to bring the client orders, bookings or messages. "
    "That goal is internal. It shapes every choice you make and it is never written on screen as a promise."
)


def learnings_block(ctx: Context) -> str:
    if not ctx.learnings.strip():
        return "PAST RESULTS FOR THIS CLIENT\nNone recorded yet."
    return f"PAST RESULTS FOR THIS CLIENT\n{ctx.learnings.strip()}"


def word_count(text: str) -> int:
    return len([word for word in re.split(r"\s+", text.strip()) if word])


def has_placeholder(text: str) -> bool:
    return bool(PLACEHOLDER.search(text or ""))


def find_banned(text: str, terms: list[str]) -> list[str]:
    """Which of `terms` appear in `text` as whole words."""
    found = []
    for term in terms:
        term = term.strip()
        if not term:
            continue
        pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w)"
        if re.search(pattern, text or "", flags=re.IGNORECASE):
            found.append(term)
    return found
