"""Script agent: turns the footage log into an edit on paper. Reels and stories."""

from __future__ import annotations

from ..models import Beat, FootageReport, HookOption, Issue, Moment, Offer, Script, Shot, StoryPick, StoryPicks, Strategy
from .base import INSIDE_GOAL, Agent, learnings_block, screen_rules
from .strategy import moments_table

HOOK_PLACEHOLDER = "[HOOK: write the hook line]"

REEL_SYSTEM = """You are the script agent in Black Sheep's video editing team. You turn the footage log into a finished edit on paper: which shot goes where, in what order, with what words on screen. The cutting agent builds exactly what you write, and you are the last agent who decides what the video says.

The structure, always in this order:
1. Hook. Write {n_hooks} different hooks so the team can test them, the strongest first. Each has its own opening shot and its own line. A viewer decides in the first second, so open on the strongest picture you have, already in motion, with a line that makes them need the next shot. Never open on a logo, a greeting or a slow establishing shot.
2. Body. Shots that deliver on the hook. One idea per shot.
3. Attention moment. Exactly one beat, past the halfway point, that re-catches a viewer who is about to leave: the most satisfying or surprising moment in the footage. Use a moment marked WOW if there is one.
4. Call to action. Exactly one beat, last. One action, on a shot that still looks good with words over it.

Shots:
- Use only windows from the footage log. You may use part of a window. Never go outside one and never invent footage.
- Do not use the same seconds of footage twice. The one exception: a hook may reuse the attention moment as a teaser.
- A silent shot runs {shot_min:g} to {shot_max:g} seconds. A sentence spoken to camera runs as long as the sentence.
- Set keep_audio true when the original sound matters: someone speaking, or a sound worth hearing such as a sizzle, a crunch or a pour. Otherwise false, and music carries the shot.
- Follow the beat lengths in the strategy. The whole edit must land within 2 seconds of the target length.

{screen_rules}
- The hook line is at most {hook_words} words. Every other line is at most {label_words} words.
- Leave a body beat's text empty when the picture already says it, or when someone is speaking: speech gets its own captions.

Also write:
- `caption`: the caption for the post. The first line names the topic in plain words people would search for, then the detail, then the call to action. No promises.
- `music`: one line telling the editor what kind of track fits.

{inside_goal}
"""

STORY_SYSTEM = """You are the script agent in Black Sheep's video editing team. This job is an Instagram Story, not a reel: one single clip, {seconds:g} seconds long and never more than {max_s:g}, with one short line of text and the call to action.

Pick the {count} best moments for a Story from the footage log, the strongest first. A Story gets a second or two before the next tap, so each pick must work as one picture in motion: the product at its best, a satisfying action, a face reacting. No setup and no build.

For each pick:
- One clip and one continuous window from the log, {seconds:g} seconds long where the footage allows. Choose where in the moment to start so the best part is inside the window.
- Picks must not overlap each other. Prefer different clips, so the stories do not look alike.
- hook_text: at most {hook_words} words, readable in one second.
- cta_text: the client's call to action.
- keep_audio: true only if the original sound is worth hearing.

{screen_rules}

{inside_goal}
"""


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _rank(moment: Moment) -> tuple:
    return (moment.wow, moment.energy + moment.quality, moment.quality)


class ScriptAgent(Agent):
    name = "script"

    # -- reels ---------------------------------------------------------------

    def run(
        self,
        offer: Offer,
        strategy: Strategy,
        report: FootageReport,
        n_hooks: int = 3,
        review_notes: list[Issue] | None = None,
        previous: Script | None = None,
    ) -> Script:
        ctx = self.ctx
        fmt = ctx.fmt
        if ctx.llm.offline:
            script = self._offline(offer, strategy, report, n_hooks)
        else:
            mode = ctx.mode(strategy.mode)
            beats = "\n".join(f"- {beat.role}: {beat.seconds:g}s. {beat.purpose}" for beat in strategy.beats)
            parts = [
                f"CLIENT FILE\n{ctx.client.describe()}",
                f"BRIEF FROM THE TEAM\n{ctx.brief or '(none)'}",
                (
                    f"THE OFFER\nSelling: {offer.product}\nTo: {offer.audience}\nWhy now: {offer.why_now}\n"
                    f"Main hesitation to answer: {offer.objection}\nProof: {offer.proof}\n"
                    f"Angle: {offer.selling_angle}\nCall to action: {offer.cta_text}"
                ),
                (
                    f"THE STRATEGY\nMode: {mode.label}. {mode.goal}\nHook: {mode.hook}\nBody: {mode.body}\n"
                    f"Attention moment: {mode.attention}\nCTA: {mode.cta}\nPacing: {mode.pacing}\n"
                    f"Hook type to lead with: {strategy.hook_type}\n"
                    f"Target length: {strategy.target_seconds:g} seconds\nBeats:\n{beats}"
                ),
                f"THE FOOTAGE LOG\n{report.summary}\n{moments_table(report)}",
                learnings_block(ctx),
            ]
            if review_notes and previous is not None:
                notes = "\n".join(f"- [{note.severity}] {note.where}: {note.problem} Fix: {note.fix}" for note in review_notes)
                parts.append(
                    "THE REVIEW AGENT SENT THE LAST VERSION BACK\n"
                    f"Fix every point below and keep what already worked.\n{notes}\n\n"
                    f"The last version, for reference:\n{previous.model_dump_json()}"
                )
                self.say("rewriting after review")
            else:
                self.say("writing the edit")
            system = REEL_SYSTEM.format(
                n_hooks=n_hooks,
                shot_min=fmt.shot_min_seconds,
                shot_max=fmt.shot_max_seconds,
                hook_words=fmt.hook_max_words,
                label_words=fmt.label_max_words,
                screen_rules=screen_rules(ctx),
                inside_goal=INSIDE_GOAL,
            )
            script = ctx.llm.ask(self.name, system, "\n\n".join(parts), Script)

        script = self._clean(script, offer, strategy, report, n_hooks)
        self.say(f"{len(script.hooks)} hooks, {len(script.beats)} beats after them")
        return script

    def _fit_shot(self, shot: Shot, report: FootageReport) -> Shot | None:
        """Keeps a shot inside its clip and on footage the footage agent actually logged."""
        clip = self.ctx.clip(shot.clip_id)
        if clip is None:
            return None
        start = max(0.0, min(clip.duration, shot.start))
        end = max(0.0, min(clip.duration, shot.end))
        if end - start < 0.4:
            return None
        logged = [moment for moment in report.moments if moment.clip_id == clip.id]
        if logged:
            best = max(_overlap(start, end, moment.start, moment.end) for moment in logged)
            if best < 0.5 * (end - start):
                nearest = min(logged, key=lambda moment: abs((moment.start + moment.end) / 2 - (start + end) / 2))
                length = min(end - start, nearest.end - nearest.start)
                start, end = nearest.start, nearest.start + length
        return Shot(clip_id=clip.id, start=round(start, 2), end=round(end, 2))

    def _clean(self, script: Script, offer: Offer, strategy: Strategy, report: FootageReport, n_hooks: int) -> Script:
        """Makes the script safe to build: real footage only, one attention beat, CTA last."""
        fallback = self._offline(offer, strategy, report, n_hooks)

        hooks: list[HookOption] = []
        for hook in script.hooks:
            shot = self._fit_shot(hook.shot, report)
            if shot is not None:
                hooks.append(hook.model_copy(update={"shot": shot, "text": hook.text.strip()}))
        hooks = hooks[: max(1, n_hooks)] or fallback.hooks

        used: dict[str, list[tuple[float, float]]] = {}
        beats: list[Beat] = []
        for beat in script.beats:
            shots: list[Shot] = []
            for shot in beat.shots:
                fitted = self._fit_shot(shot, report)
                if fitted is None:
                    continue
                start, end = fitted.start, fitted.end
                for used_start, used_end in used.get(fitted.clip_id, []):
                    if _overlap(start, end, used_start, used_end) > 0.3:
                        # Keep whichever unused side is longer.
                        before, after = used_start - start, end - used_end
                        if after >= before:
                            start = max(start, used_end)
                        else:
                            end = min(end, used_start)
                if end - start < 0.6:
                    continue
                used.setdefault(fitted.clip_id, []).append((start, end))
                shots.append(Shot(clip_id=fitted.clip_id, start=round(start, 2), end=round(end, 2)))
            if shots:
                beats.append(beat.model_copy(update={"shots": shots, "text": beat.text.strip()}))

        if not beats:
            return fallback.model_copy(update={"hooks": hooks})

        # Exactly one call to action, and it is last.
        cta_text = (script.cta_text or offer.cta_text or self.ctx.client.cta.text).strip()
        cta_beats = [beat for beat in beats if beat.role == "cta"]
        others = [beat for beat in beats if beat.role != "cta"]
        if cta_beats:
            cta = cta_beats[-1]
        elif len(others) >= 3:
            cta = others.pop().model_copy(update={"role": "cta"})
        else:
            last = others[-1].shots[-1]
            cta = Beat(role="cta", shots=[last], text=cta_text, keep_audio=False, note="Reuses the last shot: no separate shot was left for the call to action.")
        cta = cta.model_copy(update={"text": cta.text or cta_text})

        # Exactly one attention beat, past the halfway point when there is a choice.
        attention = [index for index, beat in enumerate(others) if beat.role == "attention"]
        if not attention and others:
            def wow_score(index: int) -> tuple:
                beat = others[index]
                wow = any(
                    moment.wow and moment.clip_id == shot.clip_id and _overlap(shot.start, shot.end, moment.start, moment.end) > 0.3
                    for shot in beat.shots for moment in report.moments
                )
                return (wow, index >= len(others) // 2, index)
            attention = [max(range(len(others)), key=wow_score)]
        keep = attention[-1] if attention else None
        others = [
            beat.model_copy(update={"role": "attention" if index == keep else "body"})
            for index, beat in enumerate(others)
        ]

        return script.model_copy(update={
            "hooks": hooks,
            "beats": [*others, cta],
            "cta_text": cta_text,
        })

    def _offline(self, offer: Offer, strategy: Strategy, report: FootageReport, n_hooks: int) -> Script:
        """A plain cut from the log, strongest moments first. For testing without Claude."""
        fmt = self.ctx.fmt
        moments = sorted(report.moments, key=_rank, reverse=True)
        if not moments:
            return Script(hooks=[], beats=[], cta_text=offer.cta_text, caption="", music="")
        hook_len = min(fmt.hook_max_seconds, 2.5)
        hooks = [
            HookOption(
                text=HOOK_PLACEHOLDER,
                type="strongest picture first",
                shot=Shot(clip_id=moment.clip_id, start=moment.start, end=min(moment.end, moment.start + hook_len)),
                keep_audio=bool(moment.speech),
                why="Highest movement in the footage (offline pick).",
            )
            for moment in moments[: max(1, n_hooks)]
        ]

        attention = moments[0]
        cta_source = moments[-1] if len(moments) > 1 else moments[0]
        budget = strategy.target_seconds - hook_len - 3.0 - fmt.cta_min_seconds
        in_order = sorted(
            [moment for moment in moments[1:] if moment is not cta_source],
            key=lambda moment: (moment.clip_id, moment.start),
        )
        body: list[Shot] = []
        for moment in in_order:
            if budget < fmt.shot_min_seconds:
                break
            length = min(moment.end - moment.start, 2.5, budget)
            body.append(Shot(clip_id=moment.clip_id, start=moment.start, end=round(moment.start + length, 2)))
            budget -= length

        half = max(1, (len(body) + 1) // 2)
        beats: list[Beat] = []
        if body[:half]:
            beats.append(Beat(role="body", shots=body[:half], text="", keep_audio=False, note=""))
        beats.append(Beat(
            role="attention",
            shots=[Shot(clip_id=attention.clip_id, start=attention.start, end=min(attention.end, attention.start + 3.0))],
            text="", keep_audio=bool(attention.speech), note="",
        ))
        if body[half:]:
            beats.append(Beat(role="body", shots=body[half:], text="", keep_audio=False, note=""))
        cta_end = min(cta_source.end, cta_source.start + max(fmt.cta_min_seconds, 3.0))
        beats.append(Beat(
            role="cta",
            shots=[Shot(clip_id=cta_source.clip_id, start=cta_source.start, end=cta_end)],
            text=offer.cta_text, keep_audio=False, note="",
        ))
        return Script(
            hooks=hooks,
            beats=beats,
            cta_text=offer.cta_text,
            caption="[TEXT: write the caption]",
            music="Offline run: no music suggestion.",
        )

    # -- stories -------------------------------------------------------------

    def stories(self, offer: Offer, strategy: Strategy, report: FootageReport, count: int, seconds: float) -> list[StoryPick]:
        ctx = self.ctx
        fmt = ctx.fmt
        if ctx.llm.offline:
            picks: list[StoryPick] = []
        else:
            mode = ctx.mode(strategy.mode)
            system = STORY_SYSTEM.format(
                seconds=seconds,
                max_s=fmt.max_seconds,
                count=count,
                hook_words=fmt.hook_max_words,
                screen_rules=screen_rules(ctx),
                inside_goal=INSIDE_GOAL,
            )
            self.say(f"picking {count} story moment{'s' if count != 1 else ''}")
            answer = ctx.llm.ask(
                self.name,
                system,
                (
                    f"CLIENT FILE\n{ctx.client.describe()}\n\n"
                    f"BRIEF FROM THE TEAM\n{ctx.brief or '(none)'}\n\n"
                    f"THE OFFER\nSelling: {offer.product}\nAngle: {offer.selling_angle}\nCall to action: {offer.cta_text}\n\n"
                    f"MODE\n{mode.label}. {mode.goal}\nHook: {mode.hook}\nCTA: {mode.cta}\n\n"
                    f"THE FOOTAGE LOG\n{report.summary}\n{moments_table(report)}\n\n"
                    f"{learnings_block(ctx)}"
                ),
                StoryPicks,
            )
            picks = answer.picks
        return self._clean_stories(picks, offer, report, count, seconds)

    def _clean_stories(self, picks: list[StoryPick], offer: Offer, report: FootageReport, count: int, seconds: float) -> list[StoryPick]:
        fmt = self.ctx.fmt
        seconds = max(fmt.min_seconds, min(fmt.max_seconds, seconds))
        cleaned: list[StoryPick] = []

        def window(clip_id: str, start: float) -> tuple[float, float] | None:
            """A window of the asked length starting near `start`, inside the clip."""
            clip = self.ctx.clip(clip_id)
            if clip is None or clip.duration < fmt.min_seconds:
                return None
            length = min(seconds, clip.duration)
            begin = max(0.0, min(start, clip.duration - length))
            # When the file has hard cuts, slide the window inside one shot if that shot can hold it.
            edges = [0.0, *clip.cuts, clip.duration]
            for shot_start, shot_end in zip(edges, edges[1:]):
                if shot_start <= begin < shot_end and shot_end - shot_start >= length:
                    begin = max(shot_start, min(begin, shot_end - length))
                    break
            return round(begin, 2), round(begin + length, 2)

        def clashes(clip_id: str, start: float, end: float) -> bool:
            return any(
                other.clip_id == clip_id and _overlap(start, end, other.start, other.end) > 1.0
                for other in cleaned
            )

        for pick in picks:
            placed = window(pick.clip_id, pick.start)
            if placed is None or clashes(pick.clip_id.strip().lower(), *placed):
                continue
            cleaned.append(pick.model_copy(update={
                "clip_id": pick.clip_id.strip().lower(),
                "start": placed[0],
                "end": placed[1],
                "hook_text": pick.hook_text.strip(),
                "cta_text": (pick.cta_text or offer.cta_text or self.ctx.client.cta.text).strip(),
            }))
            if len(cleaned) >= count:
                break

        # Top up from the log when Claude gave too few (or when running offline).
        # Clips that can hold the full length come first, and each new story comes
        # from a clip not used yet where possible, so the stories differ.
        ranked = sorted(report.moments, key=_rank, reverse=True)

        def long_enough(clip_id: str) -> bool:
            clip = self.ctx.clip(clip_id)
            return clip is not None and clip.duration >= seconds

        for need_length, need_new_clip in ((True, True), (False, True), (True, False), (False, False)):
            for moment in ranked:
                if len(cleaned) >= count:
                    break
                if need_length and not long_enough(moment.clip_id):
                    continue
                if need_new_clip and any(pick.clip_id == moment.clip_id for pick in cleaned):
                    continue
                placed = window(moment.clip_id, moment.start)
                if placed is None or clashes(moment.clip_id, *placed):
                    continue
                cleaned.append(StoryPick(
                    clip_id=moment.clip_id, start=placed[0], end=placed[1],
                    hook_text=HOOK_PLACEHOLDER,
                    cta_text=offer.cta_text or self.ctx.client.cta.text,
                    keep_audio=bool(moment.speech),
                    why="Picked from the footage log by strength (not chosen by Claude).",
                ))
        if not cleaned:
            self.say(f"no clip is long enough for a story (it needs {fmt.min_seconds:g} seconds)")
        return cleaned
