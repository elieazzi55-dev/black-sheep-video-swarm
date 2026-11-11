"""Writes the edit plan (JSON) and the edit sheet (a page the editor reads).

The edit sheet is internal. It names the selling angle and the review's
verdict. It is for the Black Sheep team and never goes to a client.
"""

from __future__ import annotations

from pathlib import Path

from ..config import FormatSpec, ModeSpec
from ..models import Clip, EditPlan


def write_plan(plan: EditPlan, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    return path


def _clock(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def _cell(text: str) -> str:
    return (text or "").replace("|", "/").replace("\n", " ").strip()


def write_sheet(
    plan: EditPlan,
    path: Path,
    clips: list[Clip],
    fmt: FormatSpec,
    mode: ModeSpec,
    draft_location: str = "",
    preview_name: str = "",
) -> Path:
    names = {clip.id: clip.name for clip in clips}
    review = plan.review
    lines: list[str] = []
    add = lines.append

    add(f"# {plan.client_name}: {fmt.label}, {mode.label} (version {plan.variant})")
    add("")
    add("**Internal. For the Black Sheep team only. Do not send this page to the client.**")
    add("")
    if review is None:
        status = "Not reviewed"
    elif review.passed:
        status = "Ready to finish in CapCut"
    else:
        status = "Needs a person before it goes anywhere"
    add(f"- **Status:** {status}")
    add(f"- **Length:** {plan.duration:.1f} seconds, {len(plan.timeline)} pieces")
    add(f"- **Hook:** {plan.hook_text or '(none)'}")
    add(f"- **Call to action:** {plan.cta_text or '(none)'}")
    if review is not None and review.hook_score:
        add(f"- **Review scores:** hook {review.hook_score}/10, sells {review.sells_score}/10")
    if draft_location:
        add(f"- **CapCut draft:** {draft_location}")
    if preview_name:
        add(f"- **Preview video:** {preview_name} (rough: text size is approximate, no music)")
    add("")

    if review is not None:
        add("## What the review found")
        add("")
        if review.verdict:
            add(review.verdict)
            add("")
        must = review.blocking
        should = [issue for issue in review.issues if issue.severity == "fix"]
        notes = [issue for issue in review.issues if issue.severity == "note"]
        if must:
            add("**Must be fixed before this goes out:**")
            for issue in must:
                add(f"- [ ] {issue.where}: {issue.problem} {issue.fix}")
            add("")
        if should:
            add("**Should be fixed:**")
            for issue in should:
                add(f"- [ ] {issue.where}: {issue.problem} {issue.fix}")
            add("")
        if notes:
            add("**For the editor:**")
            for issue in notes:
                add(f"- {issue.where}: {issue.problem} {issue.fix}")
            add("")
        if review.checks_passed:
            add("Automatic checks passed: " + "; ".join(review.checks_passed) + ".")
            add("")

    add("## The cut")
    add("")
    add("| # | Starts | Length | Part | Clip | From - to | Sound | What it shows |")
    add("|---|---|---|---|---|---|---|---|")
    for index, item in enumerate(plan.timeline, start=1):
        zoom = " (punch-in)" if item.zoom > 1.0 else ""
        add(
            f"| {index} | {_clock(item.start)} | {item.duration:.1f}s | {item.role}{zoom} | {_cell(names.get(item.clip_id, item.clip_id))} "
            f"| {item.src_in:.1f} - {item.src_out:.1f}s | {'on' if item.volume > 0 else 'off'} | {_cell(item.what)} |"
        )
    add("")

    screen = [text for text in plan.texts if text.role != "caption"]
    captions = [text for text in plan.texts if text.role == "caption"]
    add("## Words on screen")
    add("")
    if screen:
        add("| Time | Kind | Words |")
        add("|---|---|---|")
        for text in screen:
            add(f"| {_clock(text.start)} - {_clock(text.end)} | {text.role} | {_cell(text.text)} |")
    else:
        add("None.")
    add("")
    if captions:
        add(f"Plus {len(captions)} speech captions made from the transcript. Read them once in CapCut: speech-to-text makes mistakes, more so in Lebanese Arabic.")
        add("")

    if len(plan.hook_options) > 1:
        add("## Other hooks to test")
        add("")
        for index, hook in enumerate(plan.hook_options, start=1):
            marker = " (used in this version)" if "ABCDE"[index - 1:index] == plan.variant else ""
            clip_name = names.get(hook.shot.clip_id, hook.shot.clip_id)
            add(f"{index}. \"{hook.text}\" on {clip_name} {hook.shot.start:.1f}-{hook.shot.end:.1f}s. {hook.type}. {hook.why}{marker}")
        add("")

    add("## Sound")
    add("")
    add(f"- Music: {plan.music_note or 'pick a track in CapCut.'}" + (" A music file is already in the draft." if plan.music_path else ""))
    for marker in plan.sfx:
        placed = "in the draft" if marker.path else "add by hand (no file in assets/sfx)"
        add(f"- {_clock(marker.at)}: {marker.kind}, {placed}")
    add("")

    add("## Finish in CapCut")
    add("")
    add("- [ ] Open the draft and watch it once with sound off: does the first second stop you?")
    add("- [ ] Check the framing of every shot. Move the picture where the subject is cut off.")
    add("- [ ] Check the text size and position on a phone.")
    add("- [ ] Add the music and set its level under the speech.")
    add("- [ ] Add transitions or effects only where they help. Hard cuts are the default.")
    reasons = [note for note in plan.notes if note.startswith("Why this moment:")]
    for note in plan.notes:
        if note not in reasons:
            add(f"- [ ] {note}")
    add(f"- [ ] Export at {plan.width}x{plan.height}, {plan.fps} fps.")
    add("")

    if plan.caption:
        add("## Post caption")
        add("")
        add(plan.caption)
        add("")

    add("## Why this edit (internal)")
    add("")
    if plan.offer is not None:
        add(f"- **Selling:** {plan.offer.product}")
        add(f"- **To:** {plan.offer.audience}")
        add(f"- **Why now:** {plan.offer.why_now}")
        add(f"- **Hesitation it answers:** {plan.offer.objection}")
        add(f"- **Angle:** {plan.offer.selling_angle}")
        add(f"- **Counted by:** {plan.offer.countable_by}")
    if plan.strategy is not None:
        add(f"- **Mode:** {mode.label}. {plan.strategy.reason}")
        add(f"- **Path to sale:** {plan.strategy.path_to_sale}")
    for note in reasons:
        label, _, reason = note.partition(":")
        add(f"- **{label}:** {reason.strip()}")
    add("")
    add("After it is posted, record what it brought so the next edit learns from it:")
    add("")
    add("```")
    add(f"python -m swarm learn --client {plan.client} --run \"{path.parent}\" --views 0 --messages 0 --orders 0")
    add("```")
    add("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
