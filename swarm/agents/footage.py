"""Footage agent: the only agent that looks at the footage. It logs every usable moment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .. import media
from ..llm import image_block, text_block
from ..models import Clip, FootageReport, Moment, RefinedWindow
from .base import Agent

SYSTEM = """You are the footage agent in Black Sheep's video editing team. You are the only agent that sees the footage. The others build the edit from your log, so anything you leave out cannot be used and anything you get wrong ends up in the video.

Each clip is shown to you as still frames taken at known times, with the clip's length, where hard cuts were detected, and any speech with word timings.

Log every usable moment:
- A moment is one continuous window of one clip: a single action, shot or sentence. Most are 1 to 6 seconds. A sentence spoken to camera can run longer; keep it whole.
- Times are seconds from the start of that clip. You only see the sampled frames, so place the start and end at or between the frames that show the moment, and never past the clip's length.
- For speech, set the start and end from the word timings so no word is cut, and copy the words into `speech`.
- Describe only what the frames and the transcript show. If you cannot tell what something is, say so. Do not name a dish, a product or a person unless the name is visible on screen or said in the transcript.
- `quality` is about the picture: 1 unusable (blurred, dark, badly shaken, blocked), 3 fine, 5 excellent.
- `wow` is rare. Mark it only for a moment that would stop a stranger scrolling on its own: a reveal, a pull, a pour, a transformation, a real reaction, a striking picture.
- Skip dead time: the camera settling, the operator walking, takes that are clearly worse. When there are several takes of the same thing, log the best one or two.
- A window must not cross a detected hard cut.

Then list in `missing` any shot an edit will probably want that is not in this footage, for example no shot of the finished product, nobody on camera, or no shot of the place from outside.
"""

REFINE_SYSTEM = """You are the footage agent in Black Sheep's video editing team. An Instagram Story needs one exact window from one clip. You are shown frames taken every half second around a moment that was already chosen.

Choose the start and end, in seconds from the start of the clip, so that the window opens with the action already happening, holds the best part, and ends cleanly: not mid-movement and not mid-word.

The window must be between {min_len:.1f} and {max_len:.1f} seconds long, close to {want:.1f} seconds, and must stay between {low:.1f} and {high:.1f} seconds, which is the range you are shown."""


def _speech_lines(clip: Clip) -> str:
    if not clip.has_audio:
        return "Sound: none."
    if clip.words:
        parts = [f"[{word.start:.2f}-{word.end:.2f}] {word.text}" for word in clip.words]
        return "Speech with word timings in seconds:\n" + " ".join(parts)
    loud: list[str] = []
    cursor = 0.0
    for start, end in clip.silences:
        if start - cursor > 0.3:
            loud.append(f"{cursor:.1f}-{start:.1f}s")
        cursor = end
    if clip.duration - cursor > 0.3:
        loud.append(f"{cursor:.1f}-{clip.duration:.1f}s")
    if not loud:
        return "Sound: silent throughout."
    return "Sound is present at " + ", ".join(loud) + ". It was not transcribed, so it may be speech, music or background noise."


class FootageAgent(Agent):
    name = "footage"

    # -- the main log --------------------------------------------------------

    def run(self) -> FootageReport:
        ctx = self.ctx
        if ctx.llm.offline:
            report = self._offline(ctx.clips)
            self.say(f"logged {len(report.moments)} moments by movement and sound (offline, no Claude)")
            return report

        cache_file = ctx.cache_dir / "footage" / f"{self._cache_key()}.json"
        if cache_file.exists():
            try:
                report = FootageReport(**json.loads(cache_file.read_text(encoding="utf-8")))
                self.say(f"reusing the log from the last run on this footage ({len(report.moments)} moments)")
                return report
            except (OSError, ValueError):
                pass

        batches = self._batches()
        total_frames = sum(len(frames) for batch in batches for _clip, frames in batch)
        self.say(f"watching {len(ctx.clips)} clips ({total_frames} stills, {len(batches)} requests)")

        summaries: list[str] = []
        moments: list[Moment] = []
        missing: list[str] = []
        for batch in batches:
            content = [text_block(
                f"CLIENT: {ctx.client.name}. They sell: {ctx.client.sells}\n"
                f"BRIEF: {ctx.brief or '(none)'}\n"
                f"The edit will be upright, {ctx.settings.canvas.width}x{ctx.settings.canvas.height}."
            )]
            for clip, frames in batch:
                cuts = ", ".join(f"{cut:.1f}s" for cut in clip.cuts) or "none"
                content.append(text_block(
                    f"CLIP {clip.id} | file {clip.name} | {clip.duration:.1f} seconds | shot {clip.orientation}\n"
                    f"Hard cuts detected at: {cuts}\n{_speech_lines(clip)}\n"
                    f"Stills from {clip.id} follow, each labelled with its time."
                ))
                for time, path in frames:
                    content.append(text_block(f"{clip.id} at {time:.2f}s"))
                    content.append(image_block(path))
            part = ctx.llm.ask(self.name, SYSTEM, content, FootageReport)
            summaries.append(part.summary)
            moments.extend(part.moments)
            for item in part.missing:
                if item not in missing:
                    missing.append(item)

        report = FootageReport(summary=" ".join(summaries), moments=moments, missing=missing)
        report = self._clean(report)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(report.model_dump_json(), encoding="utf-8")
        wow = sum(1 for moment in report.moments if moment.wow)
        self.say(f"logged {len(report.moments)} usable moments, {wow} of them strong enough to stop a scroll")
        return report

    def _cache_key(self) -> str:
        frames = self.ctx.settings.frames
        raw = "|".join(media.file_key(Path(clip.path)) + str(bool(clip.words)) for clip in self.ctx.clips)
        raw += f"|{frames.long_edge}|{frames.interval_seconds}|{frames.max_per_clip}|{self.ctx.llm.model_for(self.name)}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]

    def _batches(self) -> list[list[tuple[Clip, list[tuple[float, Path]]]]]:
        """Groups clips so no request carries more stills than the settings allow."""
        limit = max(4, self.ctx.settings.frames.max_per_request)
        batches: list[list[tuple[Clip, list[tuple[float, Path]]]]] = [[]]
        used = 0
        for clip in self.ctx.clips:
            times = media.frame_times(clip.duration, self.ctx.settings)[:limit]
            frames = media.frames_for(clip, times, self.ctx.settings, self.ctx.cache_dir)
            if not frames:
                self.say(f"could not read stills from {clip.name}, skipping it")
                continue
            if used and used + len(frames) > limit:
                batches.append([])
                used = 0
            batches[-1].append((clip, frames))
            used += len(frames)
        return [batch for batch in batches if batch]

    # -- checking Claude's log against the real files ------------------------

    def _clean(self, report: FootageReport) -> FootageReport:
        kept: list[Moment] = []
        for moment in report.moments:
            clip = self.ctx.clip(moment.clip_id)
            if clip is None:
                continue
            start = max(0.0, min(clip.duration, moment.start))
            end = max(0.0, min(clip.duration, moment.end))
            # A window may not straddle a hard cut: keep the longer side.
            for cut in clip.cuts:
                if start + 0.2 < cut < end - 0.2:
                    if cut - start >= end - cut:
                        end = cut - 0.05
                    else:
                        start = cut + 0.05
            if end - start < 0.5:
                continue
            kept.append(moment.model_copy(update={
                "clip_id": clip.id,
                "start": round(start, 2),
                "end": round(end, 2),
                "quality": max(1, min(5, moment.quality)),
                "energy": max(1, min(5, moment.energy)),
            }))
        logged = {moment.clip_id for moment in kept}
        unlogged = [clip for clip in self.ctx.clips if clip.id not in logged]
        if not kept:
            self.say("Claude's log had no usable windows, falling back to movement and sound")
            return self._offline(self.ctx.clips)
        kept.sort(key=lambda moment: (moment.clip_id, moment.start))
        report = report.model_copy(update={"moments": kept})
        if unlogged and len(unlogged) < len(self.ctx.clips):
            names = ", ".join(clip.name for clip in unlogged[:6])
            self.say(f"nothing usable was logged in: {names}")
        return report

    # -- without Claude ------------------------------------------------------

    def _offline(self, clips: list[Clip]) -> FootageReport:
        """A rough log from movement and sound alone. Good enough to test the pipeline."""
        moments: list[Moment] = []
        for clip in clips:
            edges = [0.0, *clip.cuts, clip.duration]
            for shot_start, shot_end in zip(edges, edges[1:]):
                cursor = shot_start
                while shot_end - cursor >= 1.0:
                    end = min(shot_end, cursor + 4.0)
                    if shot_end - end < 1.0:
                        end = shot_end
                    seconds = range(int(cursor), max(int(cursor) + 1, int(end + 0.999)))
                    levels = [clip.activity[second] for second in seconds if second < len(clip.activity)]
                    level = sum(levels) / len(levels) if levels else 0.0
                    spoken = " ".join(word.text for word in clip.words if cursor <= word.start < end)
                    moments.append(Moment(
                        clip_id=clip.id,
                        start=round(cursor, 2),
                        end=round(end, 2),
                        what=f"{clip.name}, {cursor:.0f}s to {end:.0f}s (not watched: offline run)",
                        kind="talking" if spoken else "other",
                        quality=3,
                        energy=max(1, min(5, 1 + int(level * 4.99))),
                        wow=False,
                        speech=spoken,
                    ))
                    cursor = end
        if moments:
            best = max(range(len(moments)), key=lambda index: (moments[index].energy, -index))
            moments[best] = moments[best].model_copy(update={"wow": True})
        return FootageReport(
            summary="Offline log built from movement and sound. Nobody has looked at the pictures.",
            moments=moments,
            missing=[],
        )

    # -- the second look, for stories ----------------------------------------

    def refine(self, clip: Clip, start: float, end: float, want: float, min_len: float, max_len: float) -> tuple[float, float]:
        """Looks closely around a chosen moment and returns the exact window to use."""
        want = max(min_len, min(max_len, want))
        if self.ctx.llm.offline or clip.duration <= want + 0.5:
            return start, end
        pad = 2.5
        low = max(0.0, start - pad)
        high = min(clip.duration, max(end, start + want) + pad)
        times = []
        cursor = low
        while cursor < high - 0.05:
            times.append(round(cursor, 2))
            cursor += 0.5
        times = times[: self.ctx.settings.frames.max_per_request]
        frames = media.frames_for(clip, times, self.ctx.settings, self.ctx.cache_dir)
        if len(frames) < 4:
            return start, end

        content = [text_block(
            f"CLIP {clip.id} | {clip.duration:.1f} seconds long\n"
            f"The moment chosen earlier: {start:.1f}s to {end:.1f}s\n{_speech_lines(clip)}"
        )]
        for time, path in frames:
            content.append(text_block(f"{clip.id} at {time:.2f}s"))
            content.append(image_block(path))
        window = self.ctx.llm.ask(
            self.name,
            REFINE_SYSTEM.format(min_len=min_len, max_len=max_len, want=want, low=low, high=high),
            content,
            RefinedWindow,
        )
        new_start = max(low, min(high, window.start))
        new_end = max(low, min(high, window.end))
        if not (min_len - 0.05 <= new_end - new_start <= max_len + 0.05):
            return start, end
        return round(new_start, 2), round(new_end, 2)
