"""Review agent: nothing leaves the team until it has been checked.

The automatic checks are plain code and always run, with or without Claude.
They enforce the rules that must never break: the structure, the story limit,
no promises, no unconfirmed numbers, the client's real call to action.
Claude then judges what code cannot: is the hook strong, does it sell.
"""

from __future__ import annotations

import re
import unicodedata

from ..config import ModeSpec
from ..models import EditPlan, Issue, Judgement, Review
from .base import PROMISE_WORDS, Agent, find_banned, has_placeholder, word_count

SYSTEM = """You are the review agent in Black Sheep's video editing team. Nothing leaves the team until you have checked it. You are strict, because a weak video costs the client customers and costs Black Sheep the client.

You are given the finished edit as a timeline with the words on screen, the offer it is meant to sell, and the results of the automatic checks. You cannot see the pictures, only the footage agent's description of each shot.

Judge:
- hook_score, 1 to 10. Would a stranger who has never heard of this business stop scrolling in the first second and stay for the next shot? 5 is an ordinary opening. Score what is there, not what was intended.
- sells_score, 1 to 10. After watching, does the viewer know what is on offer and exactly what to do next? Is there one clear call to action the client can count?
- issues. Each real problem, with where it is, what is wrong and the specific change that fixes it.
  - "block": must not go out. A promise or guarantee to the viewer, a fact that is not in the client file presented as true, a missing call to action.
  - "fix": should be redone by the script agent. A weak hook, a body that drifts from the offer, words too long to read in their time, a call to action that asks for two things.
  - "note": for the editor to finish by hand in CapCut.
- Do not raise issues about things you cannot judge from the plan, such as colour, focus or sound quality. Do not repeat a problem the automatic checks already list.
- verdict: two sentences for the team lead. Say plainly whether it is ready.

The video exists to bring the client orders, bookings or messages. That goal is internal. Words on screen that promise the viewer a result are a "block".
"""

NUMBER = re.compile(r"\d[\d.,:/]*\d|\d")
ARABIC = re.compile("[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]")
SPACED_NUMBER = re.compile(r"\d[  ]+\d|\+\s?\d")   # "76 153 264" or "+961..."


def _digits(text: str) -> str:
    """Only the digits of a text, with Arabic-Indic digits turned into 0-9."""
    digits = []
    for char in text or "":
        if char.isdigit():
            try:
                digits.append(str(unicodedata.digit(char)))
            except ValueError:
                continue
    return "".join(digits)


def _numbers(text: str) -> set[str]:
    """Every separate number in a text, as plain digits."""
    return {_digits(number) for number in NUMBER.findall(text or "")} - {""}


class ReviewAgent(Agent):
    name = "review"

    def run(self, plan: EditPlan, mode: ModeSpec) -> Review:
        issues, fixable, passed_checks = self.checks(plan, mode)

        hook_score = sells_score = 0
        verdict = "Offline run: the automatic checks ran, but Claude did not judge the hook or the offer."
        if not self.ctx.llm.offline:
            self.say("judging the hook and the offer")
            judgement = self.ctx.llm.ask(self.name, SYSTEM, self._describe(plan, mode, issues), Judgement)
            hook_score = max(1, min(10, judgement.hook_score))
            sells_score = max(1, min(10, judgement.sells_score))
            verdict = judgement.verdict.strip()
            for issue in judgement.issues:
                issues.append(issue)
                if issue.severity in ("block", "fix"):
                    fixable = True
            if hook_score < self.ctx.settings.review.min_hook_score:
                fixable = True
                if not any("hook" in issue.where.lower() for issue in issues if issue.severity != "note"):
                    issues.append(Issue(
                        severity="fix", where="hook",
                        problem=f"The hook scored {hook_score} out of 10, under the team's minimum of {self.ctx.settings.review.min_hook_score}.",
                        fix="Open on a stronger picture and write a line that creates a question the next shot answers.",
                    ))

        blocked = any(issue.severity == "block" for issue in issues)
        weak_hook = (not self.ctx.llm.offline) and hook_score < self.ctx.settings.review.min_hook_score
        review = Review(
            passed=not blocked and not weak_hook,
            hook_score=hook_score,
            sells_score=sells_score,
            issues=issues,
            checks_passed=passed_checks,
            verdict=verdict,
            rewrite=fixable,
        )
        state = "passed" if review.passed else "sent back"
        scores = f", hook {hook_score}/10, sells {sells_score}/10" if hook_score else ""
        self.say(f"{state}: {len(review.blocking)} blocking, {len(review.to_fix) - len(review.blocking)} to fix{scores}")
        return review

    # -- the automatic checks ------------------------------------------------

    def checks(self, plan: EditPlan, mode: ModeSpec) -> tuple[list[Issue], bool, list[str]]:
        """Returns (issues, whether the script agent could fix any of them, checks that passed)."""
        ctx = self.ctx
        fmt = ctx.fmt
        client = ctx.client
        issues: list[Issue] = []
        passed: list[str] = []
        fixable = False

        def add(severity: str, where: str, problem: str, fix: str, script_can_fix: bool = False) -> None:
            nonlocal fixable
            issues.append(Issue(severity=severity, where=where, problem=problem, fix=fix))
            fixable = fixable or script_can_fix

        def ok(name: str) -> None:
            passed.append(name)

        duration = plan.duration
        roles = [item.role for item in plan.timeline]
        screen_texts = [text for text in plan.texts if text.role != "caption"]

        # 1. Length.
        if not plan.timeline:
            add("block", "timeline", "The edit has no footage in it.", "Check that the footage folder has usable video.")
            return issues, fixable, passed
        if duration > fmt.max_seconds + 0.05:
            add("block", "length", f"The edit is {duration:.1f}s. The limit for a {fmt.key} is {fmt.max_seconds:g}s.", "Shorten the body.", True)
        elif duration < fmt.min_seconds - 0.05:
            add("fix", "length", f"The edit is {duration:.1f}s, under the {fmt.min_seconds:g}s minimum for a {fmt.key}.", "Shoot or add more footage. The script cannot invent it.")
        else:
            ok(f"length {duration:.1f}s is inside {fmt.min_seconds:g}-{fmt.max_seconds:g}s")

        # 2. Structure.
        if fmt.key == "story":
            if len(plan.timeline) == 1:
                ok("one single clip")
            else:
                add("block", "structure", f"A story is one clip. This one has {len(plan.timeline)} pieces.", "Use a single continuous window.", True)
        else:
            missing = [role for role in ("hook", "body", "attention", "cta") if role not in roles]
            if missing:
                add("fix", "structure", "Missing: " + ", ".join(missing) + ".", "Every reel needs a hook, a body, an attention moment and a call to action.", True)
            elif roles[0] != "hook" or roles[-1] != "cta":
                add("fix", "structure", "The hook is not first or the call to action is not last.", "Open on the hook and end on the call to action.", True)
            else:
                ok("hook, body, attention moment and call to action are all there, in order")
            hook_seconds = sum(item.duration for item in plan.timeline if item.role == "hook")
            if hook_seconds > fmt.hook_max_seconds + 0.5:
                add("note", "hook", f"The opening shot runs {hook_seconds:.1f}s. The hook should land inside {fmt.hook_max_seconds:g}s.", "Trim the head of the opening shot in CapCut if it drags.")
            if "attention" in roles and duration > 0:
                first = next(item.start for item in plan.timeline if item.role == "attention")
                if first < duration * 0.3:
                    add("note", "attention moment", f"The attention moment comes at {first:.1f}s, early in a {duration:.0f}s edit.", "It holds viewers best past the halfway point.")

        # 3. The words that must be there.
        hook_lines = [text for text in plan.texts if text.role == "hook"]
        cta_lines = [text for text in plan.texts if text.role == "cta"]
        if hook_lines:
            ok("hook line on screen")
        else:
            add("fix", "hook", "There is no hook line on screen.", "Write one line for the first seconds.", True)
        if cta_lines:
            ok("call to action on screen")
        else:
            add("block", "CTA", "There is no call to action on screen.", f"End on: {client.cta.text}", True)

        # 4. Lines a person still has to write.
        pending = [text.text for text in screen_texts if has_placeholder(text.text)]
        if has_placeholder(plan.caption):
            pending.append("the post caption")
        if pending:
            cta_pending = any(has_placeholder(text.text) for text in cta_lines)
            where = "CTA" if cta_pending else "words on screen"
            fix = (
                "Fill in the call to action in the client file (config/clients), then run again."
                if has_placeholder(client.cta.text) and cta_pending
                else "Replace each [ ... ] with the real line before this goes anywhere."
            )
            add("block", where, "These still need a person: " + " | ".join(dict.fromkeys(pending)), fix)
        else:
            ok("no unfinished lines")

        # 5. Promises, and the client's own banned words.
        everything = " \n ".join([text.text for text in plan.texts] + [plan.caption])
        promised = find_banned(everything, PROMISE_WORDS)
        banned = find_banned(everything, client.never_say)
        if promised:
            add("block", "words on screen", "Promises a result to the viewer: " + ", ".join(promised) + ".", "Remove the promise. Show the product and the proof instead.", True)
        if banned:
            add("block", "words on screen", "Uses words this client never says: " + ", ".join(banned) + ".", "Rewrite the line without them.", True)
        if not promised and not banned:
            ok("no promises and no banned words")

        # 6. Numbers must come from the client file or the brief.
        allowed = _numbers(" \n ".join([*client.facts, client.cta.text, client.handle, ctx.brief]))
        unknown: list[str] = []
        for text in screen_texts:
            for number in NUMBER.findall(text.text):
                digits = _digits(number)
                if digits and digits not in allowed:
                    unknown.append(f'"{number}" in "{text.text}"')
        if unknown:
            add("block", "words on screen", "Numbers that are not in the client file or the brief: " + "; ".join(dict.fromkeys(unknown)) + ".", "Confirm them with the client and add them to the client file, or take them out.", True)
        else:
            ok("every number on screen is in the client file or the brief")

        # 7. The call to action still carries the client's contact detail.
        if cta_lines and not has_placeholder(client.cta.text):
            shown = " ".join(text.text for text in plan.texts if text.role in ("cta", "handle"))
            lost: list[str] = []
            wanted_digits = _digits(client.cta.text)
            if len(wanted_digits) >= 5 and wanted_digits not in _digits(shown):
                lost.append("the phone number")
            for token in re.findall(r"[\w.-]+\.[a-z]{2,}|@[\w.]+", client.cta.text, flags=re.IGNORECASE):
                if token.lower() not in shown.lower():
                    lost.append(token)
            if lost:
                add("fix", "CTA", "The call to action lost " + ", ".join(lost) + ".", f"Use the client's line: {client.cta.text}", True)
            else:
                ok("call to action carries the client's contact detail")

        # 8. Lines short enough to read.
        too_long = []
        for text in screen_texts:
            limit = {"hook": fmt.hook_max_words, "label": fmt.label_max_words, "attention": fmt.label_max_words, "pop": 3}.get(text.role)
            if limit and not has_placeholder(text.text) and word_count(text.text) > limit:
                too_long.append(f'"{text.text}" ({word_count(text.text)} words, limit {limit})')
        if too_long:
            add("fix", "words on screen", "Too long to read in time: " + "; ".join(too_long) + ".", "Cut each line to its limit.", True)
        else:
            ok("every line is short enough to read")

        # 8b. Arabic and a number written in groups in the same text. Right-to-left text can flip the groups,
        # even when the number sits on its own line, because the whole text box reads right to left.
        flipped = [
            text.text.replace("\n", " / ") for text in screen_texts
            if ARABIC.search(text.text) and SPACED_NUMBER.search(text.text)
        ]
        if flipped:
            add(
                "note", "words on screen",
                "Arabic and a number written in groups are in the same text: " + " | ".join(dict.fromkeys(flipped)) + ".",
                "Read the number in CapCut. Arabic text can show its groups in reverse order (264 153 76). "
                "If it does, join the groups with a dash or remove the spaces.",
            )

        # 9. Pacing.
        if fmt.key != "story":
            held = [item for item in plan.timeline if item.role != "cta" and item.duration > mode.max_static_seconds + 0.1]
            if held:
                add("note", "pacing", f"{len(held)} shot(s) hold longer than {mode.max_static_seconds:g}s without a change.", "Add a punch-in or a cutaway in CapCut.")
            else:
                ok(f"no shot holds longer than {mode.max_static_seconds:g}s")

        # 10. Every piece is real footage.
        for item in plan.timeline:
            clip = ctx.clip(item.clip_id)
            if clip is None or item.src_in < -0.01 or item.src_out > clip.duration + 0.05 or item.duration < 0.3:
                add("block", "timeline", f"A piece of {item.clip_id} points outside its clip.", "This is a bug in the cut. Run again.")
                break
        else:
            ok("every piece sits inside its clip")

        return issues, fixable, passed

    # -- what Claude is shown ------------------------------------------------

    def _describe(self, plan: EditPlan, mode: ModeSpec, issues: list[Issue]) -> str:
        shots = "\n".join(
            f"- {item.start:.2f}s for {item.duration:.2f}s | {item.role} | sound {'on' if item.volume > 0 else 'off'} | {item.what or item.clip_id}"
            for item in plan.timeline
        )
        words = "\n".join(
            f"- {text.start:.2f}-{text.end:.2f}s | {text.role} | {text.text}" for text in plan.texts if text.role != "caption"
        ) or "(none)"
        spoken = " ".join(text.text for text in plan.texts if text.role == "caption") or "(no speech captions)"
        found = "\n".join(f"- [{issue.severity}] {issue.where}: {issue.problem}" for issue in issues) or "(all passed)"
        offer = plan.offer
        offer_text = (
            f"Selling: {offer.product}\nTo: {offer.audience}\nWhy now: {offer.why_now}\n"
            f"Main hesitation: {offer.objection}\nAngle: {offer.selling_angle}\nCounted by: {offer.countable_by}"
            if offer else "(none)"
        )
        return (
            f"CLIENT FILE\n{self.ctx.client.describe()}\n\n"
            f"BRIEF FROM THE TEAM\n{self.ctx.brief or '(none)'}\n\n"
            f"THE OFFER\n{offer_text}\n\n"
            f"FORMAT AND MODE\n{self.ctx.fmt.label}, {mode.label}. {mode.goal}\nTotal length: {plan.duration:.2f} seconds\n\n"
            f"TIMELINE\n{shots}\n\n"
            f"WORDS ON SCREEN\n{words}\n\n"
            f"SPEECH HEARD (captions)\n{spoken}\n\n"
            f"POST CAPTION\n{plan.caption or '(none)'}\n\n"
            f"AUTOMATIC CHECKS FOUND\n{found}"
        )
