"""Checks on the rules that must never break, without touching any video file."""

from __future__ import annotations

from pathlib import Path

import pytest

from swarm.agents.base import Context, find_banned, has_placeholder
from swarm.agents.brand import BrandAgent
from swarm.agents.captions import CaptionsAgent
from swarm.agents.cutting import Cut, CuttingAgent, Span, fill_scale
from swarm.agents.retention import RetentionAgent, split_at
from swarm.agents.review import ReviewAgent
from swarm.agents.script import ScriptAgent
from swarm.config import load_client, load_library, load_settings
from swarm.llm import LLM
from swarm.models import (
    Beat, Clip, EditPlan, FootageReport, HookOption, Moment, Offer, Script, Shot, StoryPick, TextItem,
    TimelineItem, Word,
)


def make_ctx(fmt: str = "reel", client: str = "house-of-pizza", brief: str = "") -> Context:
    settings = load_settings()
    library = load_library()
    clips = [
        Clip(id="c01", path="/x/talk.mp4", name="talk.mp4", duration=20.0, width=1080, height=1920, has_audio=True,
             silences=[[2.0, 4.0]]),
        Clip(id="c02", path="/x/food.mp4", name="food.mp4", duration=30.0, width=1080, height=1920),
        Clip(id="c03", path="/x/wide.mp4", name="wide.mp4", duration=60.0, width=1920, height=1080),
    ]
    return Context(
        settings=settings, library=library, client=load_client(client), fmt=library.formats[fmt],
        brief=brief, llm=LLM(settings, offline=True, log=lambda _line: None), cache_dir=Path("."), clips=clips,
        log=lambda _line: None,
    )


def hook(clip="c02", start=0.0, end=2.0, text="Look at this", keep_audio=False) -> HookOption:
    return HookOption(text=text, type="visual", shot=Shot(clip_id=clip, start=start, end=end), keep_audio=keep_audio, why="")


def plan_from(ctx: Context, timeline: list[TimelineItem], texts: list[TextItem], caption: str = "") -> EditPlan:
    return EditPlan(name="t", client=ctx.client.slug, client_name=ctx.client.name, format=ctx.fmt.key, mode="sales",
                    timeline=timeline, texts=texts, caption=caption)


def piece(clip="c02", src_in=0.0, src_out=2.0, start=0.0, role="body") -> TimelineItem:
    return TimelineItem(clip_id=clip, path=f"/x/{clip}.mp4", src_in=src_in, src_out=src_out, start=start, role=role)


def good_reel(ctx: Context) -> tuple[list[TimelineItem], list[TextItem]]:
    timeline = [
        piece(src_in=0, src_out=2, start=0, role="hook"),
        piece(src_in=5, src_out=8, start=2, role="body"),
        piece(src_in=10, src_out=13, start=5, role="body"),
        piece(src_in=15, src_out=18, start=8, role="attention"),
        piece(src_in=20, src_out=23, start=11, role="cta"),
    ]
    texts = [
        TextItem(text="Look at this", start=0, end=2.2, role="hook"),
        TextItem(text=ctx.client.cta.text, start=11, end=14, role="cta"),
    ]
    return timeline, texts


# ---------------------------------------------------------------------------- cutting

def test_fill_scale_leaves_upright_footage_alone_and_enlarges_sideways_footage():
    ctx = make_ctx()
    assert fill_scale(ctx.clips[0], 1080, 1920, "fill") == 1.0
    assert fill_scale(ctx.clips[2], 1080, 1920, "fill") == pytest.approx(3.1605, abs=0.001)
    assert fill_scale(ctx.clips[2], 1080, 1920, "fit") == 1.0


def test_silence_is_cut_out_of_spoken_shots():
    ctx = make_ctx()
    pieces = CuttingAgent(ctx)._tighten(ctx.clips[0], 0.0, 7.0)
    assert pieces == [(0.0, 2.1), (3.9, 7.0)]


def test_word_timings_are_used_instead_of_measured_silence_when_there_is_a_transcript():
    ctx = make_ctx()
    clip = ctx.clips[0].model_copy(update={"silences": [], "words": [
        Word(start=1.0, end=1.4, text="hello"), Word(start=1.5, end=2.0, text="there"), Word(start=5.0, end=5.6, text="friends"),
    ]})
    pieces = CuttingAgent(ctx)._tighten(clip, 0.5, 6.0)
    assert pieces == [(0.9, 2.1), (4.9, 6.0)]


def test_a_story_is_never_longer_than_ten_seconds():
    ctx = make_ctx("story")
    pick = StoryPick(clip_id="c02", start=2.0, end=29.0, hook_text="x", cta_text="y", keep_audio=False, why="")
    cut = CuttingAgent(ctx).story(pick)
    assert len(cut.timeline) == 1
    assert cut.duration == pytest.approx(10.0)
    assert cut.timeline[0].role == "story"


def test_a_reel_that_runs_long_is_trimmed_to_the_limit_and_keeps_its_hook_and_cta():
    ctx = make_ctx()
    body = [Beat(role="body", shots=[Shot(clip_id="c02", start=3 + 4 * i, end=7 + 4 * i)], text="", keep_audio=False, note="") for i in range(6)]
    script = Script(
        hooks=[hook()],
        beats=[*body,
               Beat(role="attention", shots=[Shot(clip_id="c03", start=0, end=20)], text="", keep_audio=False, note=""),
               Beat(role="cta", shots=[Shot(clip_id="c03", start=30, end=33)], text="Order", keep_audio=False, note="")],
        cta_text="Order", caption="", music="",
    )
    cut = CuttingAgent(ctx).reel(script, script.hooks[0])
    roles = [item.role for item in cut.timeline]
    assert cut.duration <= ctx.fmt.max_seconds + 0.01
    assert roles[0] == "hook" and roles[-1] == "cta" and "attention" in roles
    assert any("shortened" in note for note in cut.notes)


def test_the_opening_shot_is_capped_and_a_short_cta_is_lengthened():
    ctx = make_ctx()
    script = Script(
        hooks=[hook(start=0.0, end=9.0)],
        beats=[Beat(role="body", shots=[Shot(clip_id="c02", start=12, end=15)], text="", keep_audio=False, note=""),
               Beat(role="attention", shots=[Shot(clip_id="c02", start=16, end=19)], text="", keep_audio=False, note=""),
               Beat(role="cta", shots=[Shot(clip_id="c02", start=20, end=21)], text="Order", keep_audio=False, note="")],
        cta_text="Order", caption="", music="",
    )
    cut = CuttingAgent(ctx).reel(script, script.hooks[0])
    hook_seconds = sum(item.duration for item in cut.timeline if item.role == "hook")
    cta_seconds = sum(item.duration for item in cut.timeline if item.role == "cta")
    assert hook_seconds == pytest.approx(ctx.fmt.hook_hard_max_seconds)
    assert cta_seconds == pytest.approx(ctx.fmt.cta_min_seconds)


def test_body_shots_do_not_repeat_the_hook_footage_but_the_attention_moment_may():
    ctx = make_ctx()
    script = Script(
        hooks=[hook(start=10.0, end=12.0)],
        beats=[Beat(role="body", shots=[Shot(clip_id="c02", start=10.5, end=14.0)], text="", keep_audio=False, note=""),
               Beat(role="attention", shots=[Shot(clip_id="c02", start=10.0, end=13.0)], text="", keep_audio=False, note=""),
               Beat(role="cta", shots=[Shot(clip_id="c02", start=20, end=23)], text="Order", keep_audio=False, note="")],
        cta_text="Order", caption="", music="",
    )
    cut = CuttingAgent(ctx).reel(script, script.hooks[0])
    body = next(item for item in cut.timeline if item.role == "body")
    attention = next(item for item in cut.timeline if item.role == "attention")
    assert body.src_in == pytest.approx(12.0)          # trimmed to start after the hook's footage
    assert attention.src_in == pytest.approx(10.0)     # left alone


# ---------------------------------------------------------------------------- script checks

def test_the_script_is_made_safe_one_attention_beat_cta_last_and_only_real_footage():
    ctx = make_ctx()
    report = FootageReport(summary="", missing=[], moments=[
        Moment(clip_id="c02", start=0, end=10, what="a", kind="product", quality=4, energy=3, wow=False, speech=""),
        Moment(clip_id="c02", start=12, end=20, what="b", kind="product", quality=4, energy=5, wow=True, speech=""),
    ])
    offer = Offer(product="p", audience="a", why_now="w", objection="o", proof="p", selling_angle="s", cta_text="", countable_by="")
    script = Script(
        hooks=[hook(clip="c77"), hook(start=0, end=2)],                       # the first hook points at a clip that does not exist
        beats=[
            Beat(role="cta", shots=[Shot(clip_id="c02", start=8, end=10)], text="", keep_audio=False, note=""),   # CTA in the wrong place, no text
            Beat(role="body", shots=[Shot(clip_id="c02", start=2, end=5), Shot(clip_id="c02", start=4, end=7)], text="", keep_audio=False, note=""),
            Beat(role="body", shots=[Shot(clip_id="c02", start=12, end=15)], text="", keep_audio=False, note=""),
            Beat(role="body", shots=[Shot(clip_id="c03", start=100, end=105)], text="", keep_audio=False, note=""),  # outside its clip
        ],
        cta_text="", caption="", music="",
    )
    strategy = __import__("swarm.agents.strategy", fromlist=["StrategyAgent"]).StrategyAgent(ctx)._offline("sales", 20, offer)
    cleaned = ScriptAgent(ctx)._clean(script, offer, strategy, report, n_hooks=3)

    assert [h.shot.clip_id for h in cleaned.hooks] == ["c02"]
    roles = [beat.role for beat in cleaned.beats]
    assert roles[-1] == "cta" and roles.count("cta") == 1 and roles.count("attention") == 1
    assert cleaned.beats[-1].text == ctx.client.cta.text                       # the client's CTA is filled in
    attention = next(beat for beat in cleaned.beats if beat.role == "attention")
    assert attention.shots[0].start == 12                                      # the beat on the wow moment
    first_body = cleaned.beats[0]
    assert first_body.shots[1].start >= first_body.shots[0].end                # the same seconds are not used twice
    assert all(shot.clip_id != "c03" for beat in cleaned.beats for shot in beat.shots)


# ---------------------------------------------------------------------------- retention

def test_a_punch_in_splits_a_shot_without_moving_anything_after_it():
    timeline = [piece(src_in=0, src_out=4, start=0), piece(src_in=10, src_out=12, start=4)]
    assert split_at(timeline, 2.0)
    assert [(item.start, item.duration, item.zoom) for item in timeline] == [(0.0, 2.0, 1.0), (2.0, 2.0, 1.12), (4.0, 2.0, 1.0)]
    assert timeline[1].src_in == 2.0
    assert not split_at(timeline, 0.2)     # too close to the cut


def test_no_shot_holds_longer_than_the_mode_allows():
    ctx = make_ctx()
    cut = Cut(timeline=[piece(src_in=0, src_out=10, start=0, role="body"), piece(src_in=20, src_out=28, start=10, role="cta")],
              spans=[Span("body", "", 0, 10, False), Span("cta", "Order", 10, 18, False)])
    RetentionAgent(ctx).run(cut, ctx.mode("sales"))
    body = [item for item in cut.timeline if item.role == "body"]
    assert len(body) == 4 and max(item.duration for item in body) <= 3.0 + 0.01
    assert [item.zoom for item in body] == [1.0, 1.12, 1.0, 1.12]
    assert cut.duration == pytest.approx(18.0)
    assert len([item for item in cut.timeline if item.role == "cta"]) == 1   # the call to action is left to be read


# ---------------------------------------------------------------------------- captions

def test_speech_captions_follow_the_words_through_the_cuts():
    ctx = make_ctx()
    ctx.clips[0].words = [
        Word(start=1.0, end=1.3, text="hello"), Word(start=1.35, end=1.8, text="everyone."),
        Word(start=3.0, end=3.4, text="cut"), Word(start=5.0, end=5.4, text="welcome"), Word(start=5.5, end=5.9, text="back"),
    ]
    timeline = [
        TimelineItem(clip_id="c01", path="/x/talk.mp4", src_in=0.5, src_out=2.0, start=0.0, volume=1.0),
        TimelineItem(clip_id="c02", path="/x/food.mp4", src_in=0.0, src_out=2.0, start=1.5, volume=0.0),
        TimelineItem(clip_id="c01", path="/x/talk.mp4", src_in=4.8, src_out=6.0, start=3.5, volume=1.0),
    ]
    captions = CaptionsAgent(ctx).speech_captions(timeline)
    assert [caption.text for caption in captions] == ["hello everyone.", "welcome back"]
    assert captions[0].start == pytest.approx(0.5) and captions[1].start == pytest.approx(3.7)
    assert all(caption.end <= 4.7 + 0.01 for caption in captions)


def test_the_hook_line_and_cta_are_placed_inside_the_safe_area_and_never_overlap():
    ctx = make_ctx()
    cut = Cut(
        timeline=[piece(src_in=0, src_out=1.5, start=0, role="hook"), piece(src_in=5, src_out=9, start=1.5, role="body"),
                  piece(src_in=20, src_out=23, start=5.5, role="cta")],
        spans=[Span("hook", "Stop scrolling", 0, 1.5, False), Span("body", "Made fresh", 1.5, 5.5, False), Span("cta", "Order now", 5.5, 8.5, False)],
    )
    texts = CaptionsAgent(ctx).run(cut)
    by_role = {text.role: text for text in texts}
    assert by_role["hook"].end <= by_role["label"].start
    assert by_role["cta"].end == pytest.approx(8.5)
    top, bottom = 1 - 2 * ctx.fmt.safe_top, -1 + 2 * ctx.fmt.safe_bottom
    assert all(bottom <= text.y <= top for text in texts)
    assert by_role["handle"].text == "@houseofpizza.lb"


def test_a_long_call_to_action_is_split_into_two_lines_in_the_brand_colours():
    ctx = make_ctx()
    timeline, texts = good_reel(ctx)
    plan = BrandAgent(ctx).run(plan_from(ctx, timeline, texts))
    cta = next(text for text in plan.texts if text.role == "cta")
    assert cta.text == "Order: houseofpizzalb.com\n81 386 932"
    assert cta.box == "#D42A2E" and cta.color == "#FFFFFF" and cta.stroke is None
    assert next(text for text in plan.texts if text.role == "hook").color == "#F0E8DA"


# ---------------------------------------------------------------------------- review

def test_a_sound_edit_passes_every_automatic_check():
    ctx = make_ctx()
    timeline, texts = good_reel(ctx)
    issues, _fixable, passed = ReviewAgent(ctx).checks(plan_from(ctx, timeline, texts), ctx.mode("sales"))
    assert issues == []
    assert len(passed) >= 9


@pytest.mark.parametrize("line", ["Guaranteed to fill your tables", "100% fresh every day", "طعم مضمون"])
def test_a_promise_to_the_viewer_blocks_the_edit(line):
    ctx = make_ctx()
    timeline, texts = good_reel(ctx)
    texts[0].text = line
    issues, fixable, _passed = ReviewAgent(ctx).checks(plan_from(ctx, timeline, texts), ctx.mode("sales"))
    assert any(issue.severity == "block" and "Promises" in issue.problem for issue in issues)
    assert fixable


def test_a_number_that_is_not_in_the_client_file_blocks_the_edit_and_a_confirmed_one_passes():
    ctx = make_ctx()
    timeline, texts = good_reel(ctx)
    texts[0].text = "Only $7 today"
    issues, _fixable, _passed = ReviewAgent(ctx).checks(plan_from(ctx, timeline, texts), ctx.mode("sales"))
    assert any(issue.severity == "block" and '"7"' in issue.problem for issue in issues)

    texts[0].text = "47g of protein"                     # in the client file
    issues, _fixable, _passed = ReviewAgent(ctx).checks(plan_from(ctx, timeline, texts), ctx.mode("sales"))
    assert issues == []

    ctx_with_brief = make_ctx(brief="Launch offer: any large pizza for $7 this weekend")
    texts[0].text = "Only $7 today"                      # now stated in the brief
    issues, _fixable, _passed = ReviewAgent(ctx_with_brief).checks(plan_from(ctx_with_brief, timeline, texts), ctx_with_brief.mode("sales"))
    assert issues == []


def test_the_clients_own_banned_words_block_the_edit():
    ctx = make_ctx(client="eat-smart")
    timeline, texts = good_reel(ctx)
    texts[0].text = "Lose 5 kilos by summer"
    issues, _fixable, _passed = ReviewAgent(ctx).checks(plan_from(ctx, timeline, texts), ctx.mode("sales"))
    assert any(issue.severity == "block" and "kilos" in issue.problem for issue in issues)


def test_a_call_to_action_that_lost_the_phone_number_is_sent_back():
    ctx = make_ctx()
    timeline, texts = good_reel(ctx)
    texts[1].text = "Order: houseofpizzalb.com"
    issues, fixable, _passed = ReviewAgent(ctx).checks(plan_from(ctx, timeline, texts), ctx.mode("sales"))
    assert any(issue.where == "CTA" and "phone number" in issue.problem for issue in issues)
    assert fixable


def test_an_unfinished_line_and_a_missing_cta_block_the_edit():
    ctx = make_ctx()
    timeline, texts = good_reel(ctx)
    texts[0].text = "[HOOK: write the hook line]"
    issues, _fixable, _passed = ReviewAgent(ctx).checks(plan_from(ctx, timeline, texts[:1]), ctx.mode("sales"))
    problems = " ".join(issue.problem for issue in issues if issue.severity == "block")
    assert "still need a person" in problems and "no call to action" in problems


def test_a_client_file_with_an_unconfirmed_cta_stops_every_edit_until_it_is_filled_in():
    ctx = make_ctx(client="pirate-catch")
    timeline, texts = good_reel(ctx)
    issues, fixable, _passed = ReviewAgent(ctx).checks(plan_from(ctx, timeline, texts), ctx.mode("sales"))
    blocking = [issue for issue in issues if issue.severity == "block"]
    assert len(blocking) == 1 and "client file" in blocking[0].fix
    assert not fixable        # the script agent cannot invent the ordering details


def test_a_story_with_two_pieces_or_over_ten_seconds_is_blocked():
    ctx = make_ctx("story")
    texts = [TextItem(text="Hot now", start=0, end=5, role="hook"), TextItem(text=ctx.client.cta.text, start=1, end=5, role="cta")]
    two = [piece(src_in=0, src_out=3, start=0, role="story"), piece(src_in=5, src_out=7, start=3, role="story")]
    issues, _f, _p = ReviewAgent(ctx).checks(plan_from(ctx, two, texts), ctx.mode("sales"))
    assert any("one clip" in issue.problem for issue in issues)
    long = [piece(src_in=0, src_out=11, start=0, role="story")]
    issues, _f, _p = ReviewAgent(ctx).checks(plan_from(ctx, long, texts), ctx.mode("sales"))
    assert any(issue.severity == "block" and issue.where == "length" for issue in issues)


def test_small_helpers():
    assert has_placeholder("Call [CONFIRM: number]") and not has_placeholder("Call [now]")
    assert find_banned("We grow twine here", ["wine"]) == []
    assert find_banned("Red wine pairing", ["wine"]) == ["wine"]


def test_arabic_sharing_a_line_with_a_spaced_number_gets_a_note_for_the_editor():
    ctx = make_ctx(client="black-sheep")
    timeline, texts = good_reel(ctx)
    texts[1].text = "راسلنا عالواتساب 76 153 264"
    issues, _fixable, _passed = ReviewAgent(ctx).checks(plan_from(ctx, timeline, texts), ctx.mode("sales"))
    assert [issue.severity for issue in issues] == ["note"] and "reverse order" in issues[0].fix

    texts[1].text = "راسلنا عالواتساب\n76 153 264"            # on its own line it is still flagged: the whole box may read right to left
    issues, _fixable, _passed = ReviewAgent(ctx).checks(plan_from(ctx, timeline, texts), ctx.mode("sales"))
    assert [issue.severity for issue in issues] == ["note"]

    texts[1].text = "راسلنا عالواتساب 76-153-264"             # joined with dashes: nothing to flip
    issues, _fixable, _passed = ReviewAgent(ctx).checks(plan_from(ctx, timeline, texts), ctx.mode("sales"))
    assert issues == []

    texts[1].text = "WhatsApp 76 153 264"                     # no Arabic at all
    issues, _fixable, _passed = ReviewAgent(ctx).checks(plan_from(ctx, timeline, texts), ctx.mode("sales"))
    assert issues == []


# ---------------------------------------------------------------------------- preview

def test_the_preview_joins_arabic_itself_when_pillow_cannot(monkeypatch):
    from swarm.exporters import preview

    line = "اطلب عالواتساب"
    monkeypatch.setattr(preview, "_has_shaping_engine", lambda: True)
    assert preview._for_display(line) == line                 # Pillow does it: leave the text alone

    monkeypatch.setattr(preview, "_has_shaping_engine", lambda: False)
    shown = preview._for_display(line)
    assert shown != line and len(shown) == len(line)
    assert all("ﭐ" <= char <= "﻿" or char == " " for char in shown)    # joined letter forms
    assert shown.index(" ") == len(line) - 1 - line.index(" ")                    # and in right-to-left order
    assert preview._for_display("Order now") == "Order now"   # Latin text is never touched


def test_a_clip_id_is_found_however_it_is_written():
    ctx = make_ctx()
    assert [ctx.clip(written).id for written in ("c02", "C02", " c2 ", "clip c02", "Clip 2", "02", "#2")] == ["c02"] * 7
    assert ctx.clip("c99") is None and ctx.clip("") is None and ctx.clip("food.mp4") is None
