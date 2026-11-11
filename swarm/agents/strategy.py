"""Strategy agent: decides what kind of edit this footage becomes and lays out the beats."""

from __future__ import annotations

from ..models import BeatPlan, FootageReport, Offer, Strategy
from .base import INSIDE_GOAL, Agent, learnings_block

REEL_SYSTEM = """You are the strategy agent in Black Sheep's video editing team. You decide what kind of edit this footage becomes. The script agent then writes it to your plan.

{mode_line}

Choose for what will bring this client customers and for what the footage can deliver. A sales edit needs clear shots of the product. A brand story needs a person or a process worth following. If the footage cannot carry the mode you would like, pick the one it can carry and say so in `reason`.

Then lay out the beats:
- Every edit has a hook, a body, one attention moment and a call to action, in that order.
- The hook is the first {hook_max:g} seconds or less.
- The attention moment sits past the halfway point, where viewers start to leave. It is the strongest moment in the footage.
- The call to action comes last and lasts at least {cta_min:g} seconds, long enough to read.
- Give each beat a length in seconds and one line on what it must do for the viewer. The lengths must add up to the target length, which must be between {min_s:g} and {max_s:g} seconds. Shorter is better when the footage is thin: never pad.
- `path_to_sale` says how someone who watched this becomes a customer: what they do next and how the client can count it.

{inside_goal}

THE MODES
{modes}
"""

STORY_SYSTEM = """You are the strategy agent in Black Sheep's video editing team. This job is an Instagram Story: one single clip of about {seconds:g} seconds with one line of text and a call to action. There are no beats to plan, so leave `beats` empty and set `target_seconds` to {seconds:g}.

{mode_line}

A Story reaches people who already follow the client, so it can be more direct than a reel. Choose the mode for what this client should get from followers this week.

`path_to_sale` says what a follower does after seeing it and how the client can count it.

{inside_goal}

THE MODES
{modes}
"""


def moments_table(report: FootageReport, limit: int = 120) -> str:
    lines = []
    for moment in report.moments[:limit]:
        flags = " WOW" if moment.wow else ""
        speech = f' | says: "{moment.speech}"' if moment.speech else ""
        lines.append(
            f"- {moment.clip_id} {moment.start:.1f}-{moment.end:.1f}s | {moment.kind} | quality {moment.quality} "
            f"| energy {moment.energy}{flags} | {moment.what}{speech}"
        )
    return "\n".join(lines) or "(no moments logged)"


class StrategyAgent(Agent):
    name = "strategy"

    def run(self, offer: Offer, report: FootageReport, mode: str = "auto", seconds: float | None = None) -> Strategy:
        ctx = self.ctx
        fmt = ctx.fmt
        fixed = mode if mode in ctx.library.modes else None
        is_story = fmt.key == "story"
        target = seconds or fmt.default_seconds

        if ctx.llm.offline:
            strategy = self._offline(fixed or "sales", target, offer)
        else:
            if fixed:
                mode_line = f"The mode has been chosen by the team: {fixed}. Do not change it. Plan for it."
            else:
                mode_line = "Choose one mode from the library at the end of this message."
            template = STORY_SYSTEM if is_story else REEL_SYSTEM
            system = template.format(
                mode_line=mode_line,
                hook_max=fmt.hook_max_seconds,
                cta_min=fmt.cta_min_seconds,
                min_s=fmt.min_seconds,
                max_s=fmt.max_seconds,
                seconds=target,
                inside_goal=INSIDE_GOAL,
                modes=ctx.library.describe_modes(),
            )
            length_line = f"The team asked for about {seconds:g} seconds.\n\n" if seconds and not is_story else ""
            self.say("choosing the kind of edit")
            strategy = ctx.llm.ask(
                self.name,
                system,
                (
                    f"CLIENT FILE\n{ctx.client.describe()}\n\n"
                    f"BRIEF FROM THE TEAM\n{ctx.brief or '(none)'}\n\n"
                    f"{length_line}"
                    f"THE OFFER\nSelling: {offer.product}\nTo: {offer.audience}\nWhy now: {offer.why_now}\n"
                    f"Main hesitation: {offer.objection}\nAngle: {offer.selling_angle}\n\n"
                    f"THE FOOTAGE\n{report.summary}\nMissing: {'; '.join(report.missing) or 'nothing noted'}\n"
                    f"{moments_table(report)}\n\n"
                    f"{learnings_block(ctx)}"
                ),
                Strategy,
            )

        strategy = self._clean(strategy, fixed, target, is_story)
        self.say(f"mode: {strategy.mode}, about {strategy.target_seconds:.0f} seconds")
        return strategy

    def _clean(self, strategy: Strategy, fixed: str | None, target: float, is_story: bool) -> Strategy:
        fmt = self.ctx.fmt
        key = (strategy.mode or "").strip().lower()
        if fixed:
            key = fixed
        elif key not in self.ctx.library.modes:
            # Claude sometimes answers with the label instead of the key.
            by_label = {mode.label.lower(): mode.key for mode in self.ctx.library.modes.values()}
            key = by_label.get(key, next(iter(self.ctx.library.modes)))
        if is_story:
            seconds = max(fmt.min_seconds, min(fmt.max_seconds, target))
            return strategy.model_copy(update={"mode": key, "target_seconds": seconds, "beats": []})

        seconds = max(fmt.min_seconds, min(fmt.max_seconds, strategy.target_seconds or target))
        beats = [beat for beat in strategy.beats if beat.seconds > 0]
        roles = [beat.role for beat in beats]
        if not beats or roles[0] != "hook" or roles[-1] != "cta" or "attention" not in roles:
            beats = self._default_beats(seconds)
        return strategy.model_copy(update={"mode": key, "target_seconds": seconds, "beats": beats})

    def _default_beats(self, seconds: float) -> list[BeatPlan]:
        fmt = self.ctx.fmt
        hook = min(fmt.hook_max_seconds, 2.5)
        cta = fmt.cta_min_seconds
        attention = 3.0
        body = max(2.0, seconds - hook - cta - attention)
        return [
            BeatPlan(role="hook", seconds=hook, purpose="Stop the scroll with the strongest picture."),
            BeatPlan(role="body", seconds=round(body * 0.6, 1), purpose="Deliver on the hook."),
            BeatPlan(role="attention", seconds=attention, purpose="The strongest moment, to hold people who are about to leave."),
            BeatPlan(role="body", seconds=round(body * 0.4, 1), purpose="Proof and detail."),
            BeatPlan(role="cta", seconds=cta, purpose="One action, how to order."),
        ]

    def _offline(self, mode: str, target: float, offer: Offer) -> Strategy:
        return Strategy(
            mode=mode,
            reason="Offline run: the mode was not chosen by Claude.",
            target_seconds=target,
            hook_type="strongest picture first",
            beats=[] if self.ctx.fmt.key == "story" else self._default_beats(target),
            path_to_sale=f"{offer.cta_text} ({offer.countable_by})",
        )
