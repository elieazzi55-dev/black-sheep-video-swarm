"""Captions agent: puts every word on screen at the right time and in the right place.

Plain code, no Claude. It places the hook line, the beat labels, the text pops,
the call to action and, when the clips were transcribed, word-by-word captions
for speech. Everything stays clear of the app's own buttons and captions.
"""

from __future__ import annotations

from ..models import TextItem, TimelineItem
from .base import Agent
from .cutting import Cut
from .retention import Retention

MIN_READ_SECONDS = 0.8      # text shown for less than this cannot be read
HOOK_READ_SECONDS = 2.2     # the hook line stays at least this long
LABEL_MAX_SECONDS = 3.5
POP_SECONDS = 0.9
CAPTION_MAX_WORDS = 3
CAPTION_MAX_CHARS = 24
CAPTION_GAP = 0.45          # a pause this long starts a new caption
SENTENCE_END = (".", "?", "!", "،", "؟", "…")


class CaptionsAgent(Agent):
    name = "captions"
    uses_claude = False

    def zones(self) -> dict[str, float]:
        """Vertical positions in CapCut's units: 0 is the middle, +1 the top edge, -1 the bottom edge."""
        fmt = self.ctx.fmt
        top = 1.0 - 2.0 * fmt.safe_top          # nothing above this
        bottom = -1.0 + 2.0 * fmt.safe_bottom   # nothing below this
        return {
            "title": round(top - 0.30, 2),
            "pop": 0.16,
            "caption": -0.20,
            "cta": round(bottom + 0.21, 2),
            "handle": round(bottom + 0.03, 2),
        }

    def run(self, cut: Cut, retention: Retention | None = None) -> list[TextItem]:
        total = cut.duration
        if total <= 0:
            return []
        fmt = self.ctx.fmt
        zones = self.zones()
        is_story = fmt.key == "story"
        titles: list[TextItem] = []
        texts: list[TextItem] = []

        for span in cut.spans:
            text = (span.text or "").strip()
            if not text:
                continue
            if span.role == "cta":
                start = 0.8 if is_story else min(span.start, max(0.0, total - fmt.cta_min_seconds))
                start = min(start, max(0.0, total - MIN_READ_SECONDS))
                texts.append(TextItem(text=text, start=round(start, 2), end=round(total, 2), role="cta", y=zones["cta"]))
                handle = self.ctx.client.handle.strip()
                if self.ctx.client.brand.show_handle and handle and handle.lower() not in text.lower():
                    texts.append(TextItem(text=handle, start=round(start, 2), end=round(total, 2), role="handle", y=zones["handle"]))
            elif span.role == "hook":
                end = total if is_story else max(span.end, min(HOOK_READ_SECONDS, total))
                titles.append(TextItem(text=text, start=0.0, end=round(end, 2), role="hook", y=zones["title"]))
            else:
                end = min(span.end, span.start + LABEL_MAX_SECONDS)
                end = max(end, min(total, span.start + 1.2))
                role = "attention" if span.role == "attention" else "label"
                titles.append(TextItem(text=text, start=round(span.start, 2), end=round(end, 2), role=role, y=zones["title"]))

        texts.extend(self._no_overlap(titles))

        if retention is not None:
            pops: list[TextItem] = []
            for at, text in sorted(retention.pops):
                end = min(total, at + POP_SECONDS)
                if end - at < 0.5 or (pops and at < pops[-1].end + 0.05):
                    continue
                pops.append(TextItem(text=text, start=round(at, 2), end=round(end, 2), role="pop", y=zones["pop"]))
            texts.extend(pops)

        captions = self.speech_captions(cut.timeline)
        for caption in captions:
            caption.y = zones["caption"]
        texts.extend(captions)

        texts.sort(key=lambda item: (item.start, item.role))
        spoken = len(captions)
        self.say(f"{len(texts) - spoken} lines on screen" + (f", {spoken} speech captions" if spoken else ""))
        return texts

    @staticmethod
    def _no_overlap(titles: list[TextItem]) -> list[TextItem]:
        """Two lines never share the title spot. The earlier one gives way if it can still be read."""
        titles = sorted(titles, key=lambda item: item.start)
        kept: list[TextItem] = []
        for item in titles:
            if kept and kept[-1].end > item.start - 0.05:
                previous = kept[-1]
                if item.start - 0.05 - previous.start >= MIN_READ_SECONDS:
                    previous.end = round(item.start - 0.05, 2)
                else:
                    item.start = round(previous.end + 0.05, 2)
            if item.end - item.start >= MIN_READ_SECONDS:
                kept.append(item)
        return kept

    def speech_captions(self, timeline: list[TimelineItem]) -> list[TextItem]:
        """Word-by-word captions for the speech that is actually heard in the edit."""
        words: list[tuple[float, float, str, float]] = []   # start, end, word, end of the shot it is heard in
        for item in timeline:
            if item.volume <= 0:
                continue
            clip = self.ctx.clip(item.clip_id)
            if clip is None or not clip.words:
                continue
            for word in clip.words:
                middle = (word.start + word.end) / 2
                if item.src_in <= middle < item.src_out:
                    start = item.start + max(0.0, word.start - item.src_in)
                    end = item.start + min(item.duration, word.end - item.src_in)
                    words.append((start, end, word.text, item.end))
        if not words:
            return []
        words.sort()

        chunks: list[list[tuple[float, float, str, float]]] = [[]]
        for word in words:
            chunk = chunks[-1]
            if chunk:
                length = sum(len(entry[2]) for entry in chunk) + len(chunk) + len(word[2])
                new_chunk = (
                    len(chunk) >= CAPTION_MAX_WORDS
                    or length > CAPTION_MAX_CHARS
                    or word[0] - chunk[-1][1] > CAPTION_GAP
                    or chunk[-1][2].endswith(SENTENCE_END)
                )
                if new_chunk:
                    chunks.append([])
            chunks[-1].append(word)

        captions: list[TextItem] = []
        for index, chunk in enumerate(chunks):
            start = chunk[0][0]
            end = max(chunk[-1][1] + 0.15, start + 0.3)
            end = min(end, chunk[-1][3])                    # a caption does not hang over into the next shot
            if index + 1 < len(chunks):
                end = min(end, chunks[index + 1][0][0])
            if end - start < 0.12:
                continue
            captions.append(TextItem(
                text=" ".join(entry[2] for entry in chunk),
                start=round(start, 2), end=round(end, 2), role="caption",
            ))
        return captions
