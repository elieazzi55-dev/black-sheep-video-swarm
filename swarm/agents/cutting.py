"""Cutting agent: builds the timeline from the script. Plain code, no Claude.

It trims silences out of speech, keeps every piece inside its clip, and makes
sure the edit fits the format: a story is never longer than its limit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..models import Clip, FootageReport, HookOption, Script, Shot, StoryPick, TimelineItem
from .base import Agent

PAUSE_TO_CUT = 0.45     # a silence longer than this inside speech is cut out
PAUSE_PADDING = 0.10    # breathing room kept on each side of a cut
MIN_PIECE = 0.40        # nothing shorter than this goes on the timeline
HEAVY_CROP = 1.8        # past this, sideways footage is cropped enough to warn the editor


@dataclass
class Span:
    """Where one beat sits in the finished edit."""

    role: str
    text: str
    start: float
    end: float
    spoken: bool


@dataclass
class Cut:
    timeline: list[TimelineItem] = field(default_factory=list)
    spans: list[Span] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return max((item.end for item in self.timeline), default=0.0)


def fill_scale(clip: Clip, canvas_w: int, canvas_h: int, policy: str) -> float:
    """How much CapCut must enlarge a clip so it fills the canvas. 1.0 means it already fits."""
    if policy == "fit":
        return 1.0
    fit = min(canvas_w / clip.width, canvas_h / clip.height)
    cover = max(canvas_w / clip.width, canvas_h / clip.height)
    return round(cover / fit, 4)


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


class CuttingAgent(Agent):
    name = "cutting"
    uses_claude = False

    # -- helpers -------------------------------------------------------------

    @staticmethod
    def _quiet(clip: Clip, start: float, end: float) -> list[tuple[float, float]]:
        """The stretches of a shot where nobody speaks.

        Word timings are used when the clip was transcribed, because they still
        work in a noisy kitchen. Otherwise it falls back to measured silence.
        """
        words = [word for word in clip.words if word.end > start and word.start < end]
        if words:
            quiet: list[tuple[float, float]] = []
            cursor = start
            for word in words:
                if word.start > cursor:
                    quiet.append((cursor, word.start))
                cursor = max(cursor, word.end)
            if end > cursor:
                quiet.append((cursor, end))
            return quiet
        return [(silence[0], silence[1]) for silence in clip.silences]

    def _tighten(self, clip: Clip, start: float, end: float) -> list[tuple[float, float]]:
        """Removes the silent stretches from a spoken shot. Returns the pieces to keep."""
        if not clip.has_audio:
            return [(start, end)]
        quiet = self._quiet(clip, start, end)
        if not quiet:
            return [(start, end)]
        pieces: list[tuple[float, float]] = []
        cursor = start
        for silence_start, silence_end in quiet:
            if silence_end <= start or silence_start >= end:
                continue
            if silence_end - silence_start < PAUSE_TO_CUT:
                continue
            keep_until = min(end, silence_start + PAUSE_PADDING)
            if keep_until - cursor >= MIN_PIECE:
                pieces.append((cursor, keep_until))
            cursor = max(cursor, min(end, silence_end - PAUSE_PADDING))
        if end - cursor >= MIN_PIECE:
            pieces.append((cursor, end))
        kept = sum(piece_end - piece_start for piece_start, piece_end in pieces)
        # A shot that is nearly all "silence" was kept for its sound, not for speech. Leave it alone.
        if kept < 0.6:
            return [(start, end)]
        return [(round(a, 3), round(b, 3)) for a, b in pieces]

    def _describe(self, report: FootageReport | None, clip_id: str, start: float, end: float) -> str:
        if report is None:
            return ""
        best, best_overlap = "", 0.0
        for moment in report.moments:
            if moment.clip_id != clip_id:
                continue
            shared = _overlap(start, end, moment.start, moment.end)
            if shared > best_overlap:
                best, best_overlap = moment.what, shared
        return best

    def _item(self, clip: Clip, start: float, end: float, role: str, keep_audio: bool, report: FootageReport | None) -> TimelineItem:
        canvas = self.ctx.settings.canvas
        return TimelineItem(
            clip_id=clip.id,
            path=clip.path,
            src_in=round(start, 3),
            src_out=round(end, 3),
            role=role,
            volume=1.0 if (keep_audio and clip.has_audio) else 0.0,
            fill_scale=fill_scale(clip, canvas.width, canvas.height, self.ctx.settings.landscape),
            what=self._describe(report, clip.id, start, end),
        )

    @staticmethod
    def _lay_out(items: list[TimelineItem]) -> None:
        cursor = 0.0
        for item in items:
            item.start = round(cursor, 3)
            cursor += item.duration

    def _crop_notes(self, items: list[TimelineItem]) -> list[str]:
        notes = []
        for clip_id in dict.fromkeys(item.clip_id for item in items):
            item = next(item for item in items if item.clip_id == clip_id)
            clip = self.ctx.clip(clip_id)
            if clip is not None and item.fill_scale >= HEAVY_CROP:
                notes.append(
                    f"{clip.name} was shot {clip.orientation} and is enlarged {item.fill_scale:.1f}x to fill the screen. "
                    "Check the framing and move the picture if the subject is cut off."
                )
        return notes

    # -- reels ---------------------------------------------------------------

    def reel(self, script: Script, hook: HookOption, report: FootageReport | None = None) -> Cut:
        fmt = self.ctx.fmt
        cut = Cut()

        beats: list[dict] = [{"role": "hook", "shots": [hook.shot], "text": hook.text, "keep_audio": hook.keep_audio}]
        for beat in script.beats:
            shots: list[Shot] = []
            for shot in beat.shots:
                start, end = shot.start, shot.end
                # The hook may tease the attention moment. Anything else must not repeat the hook's footage.
                if beat.role != "attention" and shot.clip_id == hook.shot.clip_id:
                    if _overlap(start, end, hook.shot.start, hook.shot.end) > 0.3:
                        before, after = hook.shot.start - start, end - hook.shot.end
                        if after >= before:
                            start = max(start, hook.shot.end)
                        else:
                            end = min(end, hook.shot.start)
                if end - start >= 0.6:
                    shots.append(Shot(clip_id=shot.clip_id, start=start, end=end))
            if shots or beat.role == "cta":
                beats.append({"role": beat.role, "shots": shots or beat.shots, "text": beat.text, "keep_audio": beat.keep_audio})

        groups: list[tuple[dict, list[TimelineItem]]] = []
        for beat in beats:
            items: list[TimelineItem] = []
            for shot in beat["shots"]:
                clip = self.ctx.clip(shot.clip_id)
                if clip is None:
                    continue
                start = max(0.0, min(clip.duration, shot.start))
                end = max(0.0, min(clip.duration, shot.end))
                if end - start < MIN_PIECE:
                    continue
                pieces = self._tighten(clip, start, end) if beat["keep_audio"] else [(start, end)]
                for piece_start, piece_end in pieces:
                    items.append(self._item(clip, piece_start, piece_end, beat["role"], beat["keep_audio"], report))
            if items:
                groups.append((beat, items))

        if not groups:
            return cut

        # The opening shot is never longer than the hard limit.
        for beat, items in groups:
            if beat["role"] == "hook":
                self._trim_group(items, fmt.hook_hard_max_seconds)

        # The call to action stays long enough to read.
        for beat, items in groups:
            if beat["role"] == "cta":
                self._extend(items[-1], fmt.cta_min_seconds - sum(item.duration for item in items))

        # The edit never runs past the format's limit. Body goes first, then attention.
        def total() -> float:
            return sum(item.duration for _beat, items in groups for item in items)

        trimmed = False
        guard = 0
        while total() > fmt.max_seconds + 0.01 and guard < 2000:
            guard += 1
            body = [item for beat, items in groups if beat["role"] == "body" for item in items]
            longest = max(body, key=lambda item: item.duration, default=None)
            if longest is not None and longest.duration > 1.2:
                longest.src_out = round(longest.src_out - 0.25, 3)
            elif longest is not None:
                for _beat, items in groups:
                    if longest in items:
                        items.remove(longest)
            else:
                attention = [item for beat, items in groups if beat["role"] == "attention" for item in items]
                longest = max(attention, key=lambda item: item.duration, default=None)
                if longest is None or longest.duration <= 1.5:
                    break
                longest.src_out = round(longest.src_out - 0.25, 3)
            trimmed = True
        groups = [(beat, items) for beat, items in groups if items]
        if trimmed:
            cut.notes.append(f"The script ran long, so body shots were shortened to fit {fmt.max_seconds:g} seconds.")

        cut.timeline = [item for _beat, items in groups for item in items]
        self._lay_out(cut.timeline)
        for beat, items in groups:
            cut.spans.append(Span(
                role=beat["role"], text=beat["text"], start=items[0].start, end=items[-1].end,
                spoken=beat["keep_audio"],
            ))
        cut.notes.extend(self._crop_notes(cut.timeline))
        if cut.duration < fmt.min_seconds:
            cut.notes.append(
                f"The edit is {cut.duration:.1f} seconds, under the {fmt.min_seconds:g} second minimum for a reel. "
                "There was not enough usable footage."
            )
        return cut

    @staticmethod
    def _trim_group(items: list[TimelineItem], limit: float) -> None:
        over = sum(item.duration for item in items) - limit
        while over > 0.001 and items:
            last = items[-1]
            if last.duration - over >= MIN_PIECE:
                last.src_out = round(last.src_out - over, 3)
                return
            over -= last.duration
            items.pop()

    def _extend(self, item: TimelineItem, missing: float) -> None:
        """Lengthens a shot, forwards first and then backwards, when the clip has room."""
        if missing <= 0.001:
            return
        clip = self.ctx.clip(item.clip_id)
        if clip is None:
            return
        forward = min(missing, max(0.0, clip.duration - item.src_out))
        item.src_out = round(item.src_out + forward, 3)
        missing -= forward
        if missing > 0.001:
            item.src_in = round(max(0.0, item.src_in - missing), 3)

    # -- stories -------------------------------------------------------------

    def story(self, pick: StoryPick, report: FootageReport | None = None) -> Cut:
        fmt = self.ctx.fmt
        cut = Cut()
        clip = self.ctx.clip(pick.clip_id)
        if clip is None:
            return cut
        start = max(0.0, min(clip.duration, pick.start))
        end = max(0.0, min(clip.duration, pick.end))
        # The hard limit. Whatever was asked for, a story never runs past it.
        if end - start > fmt.max_seconds:
            end = start + fmt.max_seconds
        if end - start < fmt.min_seconds:
            end = min(clip.duration, start + fmt.min_seconds)
            start = max(0.0, end - fmt.min_seconds)
        item = self._item(clip, start, end, "story", pick.keep_audio, report)
        cut.timeline = [item]
        self._lay_out(cut.timeline)
        cut.spans = [
            Span(role="hook", text=pick.hook_text, start=0.0, end=item.duration, spoken=False),
            Span(role="cta", text=pick.cta_text, start=0.0, end=item.duration, spoken=False),
        ]
        cut.notes.extend(self._crop_notes(cut.timeline))
        return cut
