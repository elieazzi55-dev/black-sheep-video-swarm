"""A stand-in for Claude, so the whole swarm can be tested without an API key.

Its answers are deliberately imperfect: a clip that does not exist, a window
past the end of a clip, a number nobody confirmed. The tests check that the
code catches each of those before it reaches the edit.
"""

from __future__ import annotations

from swarm.llm import LLM
from swarm.models import (
    Beat, BeatPlan, FootageReport, HookOption, Insights, Interrupt, Issue, Judgement, Moment, Offer,
    RefinedWindow, RetentionPlan, Script, Shot, StoryPick, StoryPicks, Strategy,
)

CTA = "Order: houseofpizzalb.com · 81 386 932"


class FakeLLM(LLM):
    def __init__(self, settings, hook_scores=(8,)) -> None:
        super().__init__(settings, offline=False, client=object(), log=lambda _line: None)
        self.asked: list[tuple[str, str, str, object]] = []
        self.hook_scores = list(hook_scores)
        self.scripts_written = 0

    def ask(self, agent, system, content, schema, max_tokens=None):
        self.asked.append((agent, schema.__name__, system, content))
        self.calls += 1
        return getattr(self, f"_{schema.__name__}")(content)

    def prompts_for(self, agent: str) -> list[str]:
        """The full text Claude would have been sent by one agent."""
        texts = []
        for name, _schema, system, content in self.asked:
            if name != agent:
                continue
            if isinstance(content, str):
                body = content
            else:
                body = "\n".join(block.get("text", "<image>") for block in content)
            texts.append(system + "\n" + body)
        return texts

    # -- canned answers ------------------------------------------------------

    def _Offer(self, _content) -> Offer:
        return Offer(
            product="Sweet Potato Protein pizza", audience="People who train and still want pizza",
            why_now="New on the menu", objection="Healthy pizza usually tastes like cardboard",
            proof="47g protein, 670 kcal", selling_angle="Real pizza that fits your macros.",
            cta_text=CTA, countable_by="Website orders and calls",
        )

    def _FootageReport(self, _content) -> FootageReport:
        def moment(clip, start, end, what, kind="product", wow=False, speech="", quality=4, energy=3):
            return Moment(clip_id=clip, start=start, end=end, what=what, kind=kind, quality=quality,
                          energy=energy, wow=wow, speech=speech)
        return FootageReport(
            summary="Kitchen footage of a pizza being made, with one line to camera.",
            moments=[
                moment("c01", 0.2, 2.0, "The owner says one line to camera.", kind="Talking", speech="This one has 47 grams of protein."),
                moment("c01", 4.2, 6.8, "The owner holds up the box."),
                moment("c02", 1.0, 4.0, "Cheese pull, close up.", wow=True, energy=5, quality=5),
                moment("c03", 0.5, 9.0, "Pizza in the box, top down."),          # runs past the end of the clip
                moment("c04", 1.0, 5.0, "Wide shot of the oven."),
                moment("c05", 2.0, 4.5, "Dough being stretched."),               # crosses the hard cut at 3.0s
                moment("c05", 3.2, 5.9, "The finished pizza on the counter."),
                moment("c99", 0.0, 3.0, "A clip that does not exist."),          # must be dropped
            ],
            missing=["No shot of the shop from outside."],
        )

    def _Strategy(self, _content) -> Strategy:
        return Strategy(
            mode="Sales",   # the label, not the key: must be recognised
            reason="Clear product shots and a new item.", target_seconds=16, hook_type="visual contrast",
            beats=[
                BeatPlan(role="hook", seconds=2, purpose="Cheese pull."),
                BeatPlan(role="body", seconds=5, purpose="What it is."),
                BeatPlan(role="attention", seconds=3, purpose="The pull, in full."),
                BeatPlan(role="body", seconds=3, purpose="Proof."),
                BeatPlan(role="cta", seconds=3, purpose="Order."),
            ],
            path_to_sale="Viewer orders on the site or calls. Counted by orders and calls.",
        )

    def _Script(self, _content) -> Script:
        self.scripts_written += 1
        first_hook = "47g of protein. In a pizza." if self.scripts_written == 1 else "This pizza has 47g of protein"
        return Script(
            hooks=[
                HookOption(text=first_hook, type="bold claim", shot=Shot(clip_id="c02", start=1.0, end=3.0), keep_audio=False, why="Opens on the pull."),
                HookOption(text="Only $9 this week", type="offer", shot=Shot(clip_id="c03", start=0.5, end=2.5), keep_audio=False, why="Price first."),   # $9 is not confirmed
                HookOption(text="Pizza night, sorted", type="relatable", shot=Shot(clip_id="c01", start=4.2, end=6.2), keep_audio=False, why="Friendly."),
            ],
            beats=[
                Beat(role="body", shots=[Shot(clip_id="c01", start=0.2, end=2.0), Shot(clip_id="c03", start=0.5, end=2.5)], text="", keep_audio=True, note=""),
                Beat(role="Attention", shots=[Shot(clip_id="c02", start=1.0, end=4.0)], text="Look at that pull", keep_audio=False, note=""),
                Beat(role="body", shots=[Shot(clip_id="c04", start=1.0, end=3.0), Shot(clip_id="c99", start=0.0, end=2.0)], text="Half & half on any two", keep_audio=False, note=""),
                Beat(role="CTA", shots=[Shot(clip_id="c05", start=3.2, end=5.9)], text=CTA, keep_audio=False, note=""),
            ],
            cta_text=CTA,
            caption="Protein pizza in Dahr El Sawan. 47g of protein. Order on houseofpizzalb.com or call 81 386 932.",
            music="Warm, mid-tempo, beat lands on the pull.",
        )

    def _RetentionPlan(self, _content) -> RetentionPlan:
        return RetentionPlan(
            interrupts=[
                Interrupt(at=1.0, kind="zoom", value="in"),
                Interrupt(at=8.0, kind="text_pop", value="SO GOOD"),
                Interrupt(at=9.5, kind="text_pop", value="100% fresh"),    # a number and a promise: must be dropped
                Interrupt(at=2.0, kind="sfx", value="whoosh"),
                Interrupt(at=3.0, kind="sfx", value="explosion"),          # not a known sound: must be dropped
            ],
            music="Beat drop on the cheese pull.",
            notes=["Warm up the colour on the oven shot."],
        )

    def _Judgement(self, _content) -> Judgement:
        score = self.hook_scores.pop(0) if len(self.hook_scores) > 1 else self.hook_scores[0]
        issues = []
        if score < 6:
            issues.append(Issue(severity="fix", where="hook", problem="The line is flat.", fix="Lead with the number."))
        return Judgement(hook_score=score, sells_score=8, issues=issues, verdict="Ready once the hook lands." if score < 6 else "Ready.")

    def _StoryPicks(self, _content) -> StoryPicks:
        return StoryPicks(picks=[
            StoryPick(clip_id="C02", start=0.5, end=5.5, hook_text="Hot out of the oven", cta_text=CTA, keep_audio=True, why="The pull."),
            StoryPick(clip_id="c02", start=1.0, end=6.0, hook_text="Same moment again", cta_text=CTA, keep_audio=False, why="Overlaps the first: must be dropped."),
            StoryPick(clip_id="c01", start=4.0, end=30.0, hook_text="Tonight's order", cta_text="", keep_audio=False, why="Window far too long: must be cut to length."),
        ])

    def _RefinedWindow(self, _content) -> RefinedWindow:
        return RefinedWindow(start=0.9, end=5.9, reason="Opens as the pull starts.")

    def _Insights(self, _content) -> Insights:
        return Insights(
            what_works=["Number-first hooks"], stop_doing=["Opening on the box"], test_next=["Same hook on a story"],
            summary="Number-first hooks have brought the most messages so far. Early pattern.",
        )
