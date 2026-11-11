"""The orchestrator: runs the agents in order and hands each one's work to the next.

  offer -> footage -> strategy -> script -> cutting -> retention -> captions -> brand -> review
                                    ^                                                  |
                                    +---------- sent back once if it fails ------------+

Then every finished edit is written out as a CapCut draft, an edit sheet for
the editor, the full plan as JSON and, if asked, a preview video.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Optional

from . import learnings, media
from .agents.base import Context
from .agents.brand import BrandAgent
from .agents.captions import CaptionsAgent
from .agents.cutting import CuttingAgent
from .agents.footage import FootageAgent
from .agents.offer import OfferAgent
from .agents.performance import PerformanceAgent
from .agents.retention import RetentionAgent
from .agents.review import ReviewAgent
from .agents.script import ScriptAgent
from .agents.strategy import StrategyAgent
from .config import (
    CONFIG_DIR, LEARNINGS_DIR, OUTPUT_DIR, ConfigError, ModeSpec, find_capcut_drafts_dir,
    load_client, load_library, load_settings,
)
from .exporters.capcut import CapCutError, export_capcut
from .exporters.preview import render_preview
from .exporters.sheet import write_plan, write_sheet
from .llm import LLM
from .models import EditPlan, FootageReport, Offer, Script, Strategy

VARIANT_LETTERS = "ABCDE"


@dataclass
class Result:
    """One finished edit and where its files are."""

    plan: EditPlan
    folder: Path
    plan_path: Path
    sheet_path: Path
    draft_path: Optional[Path] = None
    in_capcut: bool = False
    preview_path: Optional[Path] = None


def make(
    client: str,
    footage: Iterable[Path | str],
    brief: str = "",
    fmt: str = "reel",
    modes: Optional[list[str]] = None,
    variants: int = 1,
    count: int = 1,
    seconds: Optional[float] = None,
    offline: bool = False,
    preview: bool = False,
    capcut: bool = True,
    output_root: Path = OUTPUT_DIR,
    drafts_dir: Optional[Path] = None,
    config_dir: Path = CONFIG_DIR,
    learnings_dir: Path = LEARNINGS_DIR,
    llm: Optional[LLM] = None,
    log: Callable[[str], None] = print,
) -> list[Result]:
    """Turns footage into finished edits. Returns one Result per edit."""
    settings = load_settings(config_dir)
    library = load_library(config_dir)
    client_file = load_client(client, config_dir)

    if fmt not in library.formats:
        raise ConfigError(f"Unknown format '{fmt}'. Known formats: {', '.join(library.formats)}.")
    fmt_spec = library.formats[fmt]
    modes = [mode.strip().lower() for mode in (modes or ["auto"]) if mode.strip()] or ["auto"]
    for mode in modes:
        if mode != "auto" and mode not in library.modes:
            raise ConfigError(f"Unknown mode '{mode}'. Known modes: auto, {', '.join(library.modes)}.")
    if seconds is not None:
        if seconds > fmt_spec.max_seconds:
            raise ConfigError(f"A {fmt} can be at most {fmt_spec.max_seconds:g} seconds. You asked for {seconds:g}.")
        if seconds < fmt_spec.min_seconds:
            raise ConfigError(f"A {fmt} must be at least {fmt_spec.min_seconds:g} seconds. You asked for {seconds:g}.")
    variants = max(1, min(len(VARIANT_LETTERS), variants))
    count = max(1, min(10, count))

    output_root = Path(output_root)
    cache_dir = output_root / ".cache"
    llm = llm or LLM(settings, offline=offline, log=log)
    if not llm.offline:
        _ = llm.client   # fail now if the API key is missing, before any work is done

    log("Reading the footage")
    clips = media.scan_footage([Path(source) for source in footage], settings, cache_dir, log)
    if media.add_speech(clips, settings, cache_dir, log):
        spoken = sum(1 for clip in clips if clip.words)
        log(f"  speech found and transcribed in {spoken} of {len(clips)} clips")
    else:
        log("  speech captions are off (install faster-whisper to turn them on)")

    ctx = Context(
        settings=settings, library=library, client=client_file, fmt=fmt_spec, brief=brief.strip(),
        llm=llm, cache_dir=cache_dir, clips=clips,
        learnings=learnings.text_for_agents(learnings.load(client, learnings_dir)), log=log,
    )

    offer = OfferAgent(ctx).run()
    report = FootageAgent(ctx).run()
    if not report.moments:
        raise media.MediaError("Nothing usable was found in the footage. Check that the clips are longer than a second.")

    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    drafts_target = drafts_dir or find_capcut_drafts_dir(settings)
    results: list[Result] = []

    for mode in modes:
        strategy = StrategyAgent(ctx).run(offer, report, mode, seconds)
        mode_spec = ctx.mode(strategy.mode)
        run_dir = output_root / client / f"{stamp}_{fmt}_{strategy.mode}"
        if fmt_spec.key == "story":
            plans = _stories(ctx, offer, strategy, mode_spec, report, count, seconds or fmt_spec.default_seconds, stamp)
        else:
            plans = _reels(ctx, offer, strategy, mode_spec, report, variants, stamp)
        for plan in plans:
            label = f"story-{plan.variant}" if fmt_spec.key == "story" else plan.variant
            results.append(_export(ctx, plan, mode_spec, run_dir / label, drafts_target, capcut, preview))

    log(llm.usage_line())
    return results


# ----------------------------------------------------------------------------
# Reels
# ----------------------------------------------------------------------------

def _build_reel(
    ctx: Context, offer: Offer, strategy: Strategy, mode: ModeSpec, report: FootageReport,
    script: Script, hook_index: int, stamp: str,
) -> EditPlan:
    hook = script.hooks[hook_index]
    variant = VARIANT_LETTERS[hook_index]
    canvas = ctx.settings.canvas
    cut = CuttingAgent(ctx).reel(script, hook, report)
    retention = RetentionAgent(ctx).run(cut, mode)
    texts = CaptionsAgent(ctx).run(cut, retention)
    plan = EditPlan(
        name=f"{ctx.client.name} {ctx.fmt.key} {strategy.mode} {stamp[-4:]} {variant}",
        client=ctx.client.slug, client_name=ctx.client.name,
        format=ctx.fmt.key, mode=strategy.mode, variant=variant,
        width=canvas.width, height=canvas.height, fps=canvas.fps,
        timeline=cut.timeline, texts=texts, sfx=retention.sfx,
        hook_text=hook.text, hook_type=hook.type, cta_text=script.cta_text,
        hook_options=script.hooks, caption=script.caption,
        music_note=retention.music or script.music,
        notes=[*cut.notes, *retention.notes],
        offer=offer, strategy=strategy,
    )
    plan = BrandAgent(ctx).run(plan)
    plan.review = ReviewAgent(ctx).run(plan, mode)
    return plan


def _reels(
    ctx: Context, offer: Offer, strategy: Strategy, mode: ModeSpec, report: FootageReport,
    variants: int, stamp: str,
) -> list[EditPlan]:
    writer = ScriptAgent(ctx)
    n_hooks = max(3, variants)
    script = writer.run(offer, strategy, report, n_hooks=n_hooks)
    if not script.hooks or not script.beats:
        raise media.MediaError("There is not enough usable footage to build a reel.")

    # Version A is reviewed first. If it fails on something the script agent can fix, it is rewritten.
    rounds = 0
    while True:
        first = _build_reel(ctx, offer, strategy, mode, report, script, 0, stamp)
        review = first.review
        done = review is None or review.passed or not review.rewrite
        if done or ctx.llm.offline or rounds >= ctx.settings.review.max_fix_rounds:
            break
        rounds += 1
        ctx.log(f"[orchestrator] review sent the edit back to the script agent (round {rounds})")
        rewritten = writer.run(offer, strategy, report, n_hooks=n_hooks, review_notes=review.to_fix, previous=script)
        if not rewritten.hooks or not rewritten.beats:
            break
        script = rewritten

    plans = [first]
    for index in range(1, min(variants, len(script.hooks))):
        plans.append(_build_reel(ctx, offer, strategy, mode, report, script, index, stamp))
    return plans


# ----------------------------------------------------------------------------
# Stories
# ----------------------------------------------------------------------------

def _stories(
    ctx: Context, offer: Offer, strategy: Strategy, mode: ModeSpec, report: FootageReport,
    count: int, seconds: float, stamp: str,
) -> list[EditPlan]:
    fmt = ctx.fmt
    canvas = ctx.settings.canvas
    picks = ScriptAgent(ctx).stories(offer, strategy, report, count, seconds)
    if not picks:
        raise media.MediaError(f"No clip is long enough for a story. It needs at least {fmt.min_seconds:g} seconds.")
    looker = FootageAgent(ctx)
    plans: list[EditPlan] = []
    for index, pick in enumerate(picks, start=1):
        clip = ctx.clip(pick.clip_id)
        if clip is None:
            continue
        start, end = looker.refine(clip, pick.start, pick.end, seconds, fmt.min_seconds, fmt.max_seconds)
        # The second look may move the window. It may not change the length the team asked for by more than a second.
        if abs((end - start) - seconds) > 1.0:
            end = min(clip.duration, start + seconds)
            start = max(0.0, end - seconds)
        pick = pick.model_copy(update={"start": round(start, 2), "end": round(end, 2)})

        cut = CuttingAgent(ctx).story(pick, report)
        if not cut.timeline:
            continue
        if cut.duration < seconds - 0.25:
            cut.notes.append(
                f"You asked for {seconds:g} seconds. {clip.name} is only {clip.duration:.1f} seconds long, "
                f"so this story runs {cut.duration:.1f} seconds."
            )
        texts = CaptionsAgent(ctx).run(cut, None)
        plan = EditPlan(
            name=f"{ctx.client.name} story {strategy.mode} {stamp[-4:]} {index}",
            client=ctx.client.slug, client_name=ctx.client.name,
            format=fmt.key, mode=strategy.mode, variant=str(index),
            width=canvas.width, height=canvas.height, fps=canvas.fps,
            timeline=cut.timeline, texts=texts,
            hook_text=pick.hook_text, hook_type="story", cta_text=pick.cta_text,
            notes=[*cut.notes, f"Why this moment: {pick.why}"],
            offer=offer, strategy=strategy,
        )
        plan = BrandAgent(ctx).run(plan)
        plan.review = ReviewAgent(ctx).run(plan, mode)
        plans.append(plan)
    if not plans:
        raise media.MediaError("The story could not be built from the moments that were picked.")
    return plans


# ----------------------------------------------------------------------------
# Writing the files
# ----------------------------------------------------------------------------

def _export(
    ctx: Context, plan: EditPlan, mode: ModeSpec, folder: Path,
    drafts_target: Optional[Path], capcut: bool, preview: bool,
) -> Result:
    folder.mkdir(parents=True, exist_ok=True)
    result = Result(plan=plan, folder=folder, plan_path=folder / "edit_plan.json", sheet_path=folder / "edit_sheet.md")
    passed = plan.review is not None and plan.review.passed
    draft_location = ""

    # The finished edit goes to disk first. Whatever happens to the draft or the preview, the work is kept.
    write_plan(plan, result.plan_path)

    if capcut:
        result.in_capcut = drafts_target is not None
        target = drafts_target or (folder / "capcut_draft")
        name = plan.name if passed else f"CHECK {plan.name}"
        try:
            result.draft_path = export_capcut(plan, target, name, ctx.clips)
            if result.in_capcut:
                draft_location = f'in CapCut as "{result.draft_path.name}" (reopen CapCut if it is not in the list)'
            else:
                draft_location = f"{result.draft_path} (copy this folder into CapCut's project folder)"
        except Exception as error:  # the draft writer is third-party: no failure in it may lose the edit
            reason = str(error) if isinstance(error, CapCutError) else f"{type(error).__name__}: {error}"
            result.in_capcut = False
            ctx.log(f"[capcut] the draft was not written: {reason}")
            plan.notes.append(f"The CapCut draft was not written: {reason}. The cut below is complete: build it by hand, or run again.")

    if preview:
        try:
            result.preview_path = render_preview(plan, folder / "preview.mp4", ctx.clips)
        except Exception as error:
            ctx.log(f"[preview] the preview was not made: {error}")

    write_plan(plan, result.plan_path)
    write_sheet(
        plan, result.sheet_path, ctx.clips, ctx.fmt, mode,
        draft_location=draft_location,
        preview_name=result.preview_path.name if result.preview_path else "",
    )
    return result


# ----------------------------------------------------------------------------
# Learning from results
# ----------------------------------------------------------------------------

def learn(
    client: str,
    metrics: dict,
    run: Optional[Path] = None,
    fmt: str = "",
    mode: str = "",
    hook: str = "",
    cta: str = "",
    note: str = "",
    offline: bool = False,
    config_dir: Path = CONFIG_DIR,
    learnings_dir: Path = LEARNINGS_DIR,
    llm: Optional[LLM] = None,
    log: Callable[[str], None] = print,
) -> Path:
    """Records what a posted video brought and refreshes the client's learning summary."""
    settings = load_settings(config_dir)
    library = load_library(config_dir)
    client_file = load_client(client, config_dir)

    hook_type = ""
    seconds: Optional[float] = None
    run_label = ""
    if run is not None:
        plan_path = Path(run)
        if plan_path.is_dir():
            plan_path = plan_path / "edit_plan.json"
        if not plan_path.exists():
            raise ConfigError(f"No edit_plan.json found at {run}. Point --run at one edit's folder, for example .../A")
        plan = EditPlan(**json.loads(plan_path.read_text(encoding="utf-8")))
        fmt, mode = fmt or plan.format, mode or plan.mode
        hook, cta = hook or plan.hook_text, cta or plan.cta_text
        hook_type, seconds = plan.hook_type, round(plan.duration, 1)
        run_label = plan.name

    if not any(value is not None for value in metrics.values()):
        raise ConfigError("Give at least one number, for example --views 12000 --messages 43.")

    data = learnings.add_video(
        client, metrics, fmt=fmt, mode=mode, hook=hook, hook_type=hook_type, cta=cta,
        seconds=seconds, run=run_label, note=note, folder=learnings_dir,
    )
    llm = llm or LLM(settings, offline=offline, log=log)
    ctx = Context(
        settings=settings, library=library, client=client_file,
        fmt=library.formats.get(fmt) or next(iter(library.formats.values())),
        brief="", llm=llm, cache_dir=OUTPUT_DIR / ".cache", log=log,
    )
    data = PerformanceAgent(ctx).run(data)
    path = learnings.save(data, learnings_dir)
    log(llm.usage_line())
    return path
