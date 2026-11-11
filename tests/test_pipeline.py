"""Runs the whole swarm on small test videos: offline, and with a stand-in for Claude."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from swarm import learnings, media
from swarm.config import ConfigError, load_settings
from swarm.models import Word
from swarm.orchestrator import learn, make

from fakes import CTA, FakeLLM


def draft_json(result) -> dict:
    return json.loads((result.draft_path / "draft_content.json").read_text(encoding="utf-8"))


def track_segments(draft: dict, kind: str) -> list[dict]:
    return [segment for track in draft["tracks"] if track["type"] == kind for segment in track["segments"]]


# ---------------------------------------------------------------------------- reading the footage

def test_the_footage_is_read_correctly(footage, tmp_path):
    clips = media.scan_footage([footage], load_settings(), tmp_path / "cache", log=lambda _line: None)
    by_name = {clip.name: clip for clip in clips}
    assert [clip.id for clip in clips] == ["c01", "c02", "c03", "c04", "c05"]
    assert by_name["01_talking.mp4"].duration == pytest.approx(7.0, abs=0.2)
    assert by_name["04_wide.mp4"].orientation == "horizontal" and by_name["03_product.mp4"].orientation == "vertical"
    assert not by_name["03_product.mp4"].has_audio and by_name["02_action.mp4"].has_audio
    (start, end), = by_name["01_talking.mp4"].silences
    assert start == pytest.approx(2.0, abs=0.2) and end == pytest.approx(4.0, abs=0.2)
    assert by_name["05_two_shots.mp4"].cuts == [pytest.approx(3.0, abs=0.2)]

    stills = media.frames_for(clips[0], media.frame_times(clips[0].duration, load_settings()), load_settings(), tmp_path / "cache")
    assert len(stills) == 4 and all(path.exists() for _time, path in stills)


# ---------------------------------------------------------------------------- offline

def test_offline_reel_builds_a_full_structure_and_a_capcut_draft(footage, tmp_path):
    results = make("house-of-pizza", [footage], brief="New protein pizza", offline=True, preview=True,
                   output_root=tmp_path / "out", learnings_dir=tmp_path / "learn", log=lambda _line: None)
    assert len(results) == 1
    result = results[0]
    plan = result.plan
    roles = [item.role for item in plan.timeline]
    assert roles[0] == "hook" and roles[-1] == "cta" and "body" in roles and "attention" in roles
    assert 12 <= plan.duration <= 45
    assert plan.cta_text == CTA

    # Offline text is a placeholder, and the review refuses to call that ready.
    assert plan.review is not None and not plan.review.passed
    assert [issue.where for issue in plan.review.blocking] == ["words on screen"]

    draft = draft_json(result)
    video = track_segments(draft, "video")
    assert len(video) == len(plan.timeline)
    assert draft["duration"] == pytest.approx(plan.duration * 1_000_000, abs=2000)
    starts = [segment["target_timerange"]["start"] for segment in video]
    ends = [segment["target_timerange"]["start"] + segment["target_timerange"]["duration"] for segment in video]
    assert starts[0] == 0 and starts[1:] == ends[:-1]                      # no gaps, no overlaps
    assert len(track_segments(draft, "text")) == len(plan.texts)
    assert result.draft_path.name.startswith("CHECK ")                     # flagged in CapCut's project list

    assert result.preview_path is not None and result.preview_path.stat().st_size > 10_000
    sheet = result.sheet_path.read_text(encoding="utf-8")
    assert "Do not send this page to the client" in sheet and "Needs a person" in sheet


def test_offline_stories_are_single_clips_of_the_asked_length(footage, tmp_path):
    results = make("house-of-pizza", [footage], fmt="story", count=3, seconds=6, offline=True,
                   output_root=tmp_path / "out", learnings_dir=tmp_path / "learn", log=lambda _line: None)
    assert len(results) == 3
    used = set()
    for result in results:
        plan = result.plan
        assert len(plan.timeline) == 1 and plan.timeline[0].role == "story"
        assert plan.duration == pytest.approx(6.0, abs=0.05)
        assert {text.role for text in plan.texts} >= {"hook", "cta"}
        assert len(track_segments(draft_json(result), "video")) == 1
        used.add(plan.timeline[0].clip_id)
    assert len(used) == 3                                                   # three different clips


def test_a_story_cut_from_one_long_video_takes_different_moments(long_video, tmp_path):
    results = make("apero", [long_video], fmt="story", count=3, offline=True,
                   output_root=tmp_path / "out", learnings_dir=tmp_path / "learn", log=lambda _line: None)
    windows = sorted((result.plan.timeline[0].src_in, result.plan.timeline[0].src_out) for result in results)
    assert len(windows) == 3
    assert all(end - start == pytest.approx(5.0, abs=0.05) for start, end in windows)
    assert all(later[0] >= earlier[1] - 1.0 for earlier, later in zip(windows, windows[1:]))   # they do not overlap


def test_a_story_longer_than_ten_seconds_is_refused(footage, tmp_path):
    with pytest.raises(ConfigError, match="at most 10 seconds"):
        make("house-of-pizza", [footage], fmt="story", seconds=11, offline=True, output_root=tmp_path / "out")


def test_unknown_mode_and_unknown_client_give_a_clear_message(footage, tmp_path):
    with pytest.raises(ConfigError, match="Known modes"):
        make("house-of-pizza", [footage], modes=["viral"], offline=True, output_root=tmp_path / "out")
    with pytest.raises(ConfigError, match="Known clients"):
        make("nobody", [footage], offline=True, output_root=tmp_path / "out")


# ---------------------------------------------------------------------------- with a stand-in for Claude

def test_reel_with_claude_three_versions_and_the_guards_hold(footage, tmp_path, monkeypatch):
    # Pretend the first clip was transcribed, so speech captions are exercised too.
    def fake_speech(clips, settings, cache_dir, log=print):
        clips[0].words = [Word(start=0.3, end=0.6, text="This"), Word(start=0.65, end=0.9, text="one"),
                          Word(start=0.95, end=1.2, text="has"), Word(start=1.25, end=1.9, text="protein.")]
        return True
    monkeypatch.setattr(media, "add_speech", fake_speech)

    settings = load_settings()
    llm = FakeLLM(settings, hook_scores=(8,))
    results = make("house-of-pizza", [footage], brief="Push the protein pizza", variants=3, llm=llm,
                   output_root=tmp_path / "out", learnings_dir=tmp_path / "learn", log=lambda _line: None)
    assert [result.plan.variant for result in results] == ["A", "B", "C"]
    a, b, c = (result.plan for result in results)

    # What Claude got wrong never reaches the edit.
    assert {item.clip_id for plan in (a, b, c) for item in plan.timeline} <= {"c01", "c02", "c03", "c04", "c05"}
    assert a.mode == "sales"                                                # "Sales" was recognised as the sales mode

    # Structure and words.
    roles = [item.role for item in a.timeline]
    assert roles[0] == "hook" and roles[-1] == "cta" and roles.count("attention") >= 1
    assert a.hook_text == "47g of protein. In a pizza."
    texts = {text.role: text for text in a.texts}
    assert texts["cta"].text == "Order: houseofpizzalb.com\n81 386 932"
    assert "SO GOOD" in [text.text for text in a.texts if text.role == "pop"]
    assert not any("100%" in text.text for text in a.texts)                 # the promise was dropped
    assert [text.text for text in a.texts if text.role == "caption"] == ["This one has", "protein."]
    assert [marker.kind for marker in a.sfx] == ["whoosh"]                  # "explosion" was dropped
    assert any(item.zoom > 1.0 for item in a.timeline)                      # the punch-in was applied

    # Version A is ready, version B carries a price nobody confirmed and is blocked, C is ready.
    assert a.review.passed and a.review.hook_score == 8
    assert not b.review.passed and any('"9"' in issue.problem for issue in b.review.blocking)
    assert c.review.passed
    assert results[0].draft_path.name.startswith("House of Pizza reel sales")
    assert results[1].draft_path.name.startswith("CHECK ")

    # Sound is kept only where the script asked for it and the clip has sound.
    spoken = [item for item in a.timeline if item.volume > 0]
    assert spoken and all(item.clip_id == "c01" for item in spoken)

    # The agents were given what they need to do the job properly.
    script_prompt = llm.prompts_for("script")[0]
    assert CTA in script_prompt and "Half & half on any two flavors" in script_prompt
    assert "Never promise or guarantee" in script_prompt and "WOW" in script_prompt
    footage_prompt = llm.prompts_for("footage")[0]
    assert "CLIP c05" in footage_prompt and "Hard cuts detected at: 3.0s" in footage_prompt and "<image>" in footage_prompt
    assert "[0.30-0.60] This [0.65-0.90] one" in footage_prompt
    assert "sales (Sales)" in llm.prompts_for("strategy")[0]

    # The second run on the same footage reuses the footage log instead of paying for it again.
    llm2 = FakeLLM(settings)
    make("house-of-pizza", [footage], modes=["engagement"], llm=llm2, capcut=False,
         output_root=tmp_path / "out", learnings_dir=tmp_path / "learn", log=lambda _line: None)
    assert "footage" not in [agent for agent, *_rest in llm2.asked]


def test_a_weak_hook_is_sent_back_to_the_script_agent_once(footage, tmp_path):
    llm = FakeLLM(load_settings(), hook_scores=(4, 8))
    results = make("house-of-pizza", [footage], llm=llm, capcut=False,
                   output_root=tmp_path / "out", learnings_dir=tmp_path / "learn", log=lambda _line: None)
    plan = results[0].plan
    assert llm.scripts_written == 2
    assert plan.hook_text == "This pizza has 47g of protein"                # the rewritten hook
    assert plan.review.passed and plan.review.hook_score == 8
    rewrite_prompt = llm.prompts_for("script")[1]
    assert "THE REVIEW AGENT SENT THE LAST VERSION BACK" in rewrite_prompt and "The line is flat." in rewrite_prompt


def test_a_hook_that_stays_weak_is_delivered_but_marked(footage, tmp_path):
    llm = FakeLLM(load_settings(), hook_scores=(3,))
    results = make("house-of-pizza", [footage], llm=llm,
                   output_root=tmp_path / "out", learnings_dir=tmp_path / "learn", log=lambda _line: None)
    assert llm.scripts_written == 2                                         # one rewrite, then it stops
    assert not results[0].plan.review.passed
    assert results[0].draft_path.name.startswith("CHECK ")


def test_stories_with_claude_use_the_second_look_and_drop_the_overlapping_pick(footage, tmp_path):
    llm = FakeLLM(load_settings())
    results = make("house-of-pizza", [footage], fmt="story", count=2, llm=llm,
                   output_root=tmp_path / "out", learnings_dir=tmp_path / "learn", log=lambda _line: None)
    assert len(results) == 2
    first, second = (result.plan for result in results)
    assert first.hook_text == "Hot out of the oven" and second.hook_text == "Tonight's order"
    assert (first.timeline[0].clip_id, first.timeline[0].src_in, first.timeline[0].src_out) == ("c02", 0.9, 5.9)
    assert second.timeline[0].clip_id == "c01" and second.duration == pytest.approx(5.0, abs=0.05)
    assert second.cta_text == CTA                                           # the empty CTA was filled from the client file
    assert first.timeline[0].volume == 1.0                                  # keep_audio on a clip with sound
    assert all(result.plan.review.passed for result in results)
    assert "RefinedWindow" in [schema for _agent, schema, *_rest in llm.asked]


# ---------------------------------------------------------------------------- learning

def test_results_are_recorded_and_fed_back_into_the_next_brief(footage, tmp_path):
    out, learn_dir = tmp_path / "out", tmp_path / "learn"
    results = make("house-of-pizza", [footage], llm=FakeLLM(load_settings()), capcut=False,
                   output_root=out, learnings_dir=learn_dir, log=lambda _line: None)
    learn("house-of-pizza", {"views": 12000, "messages": 43, "orders": 12, "hold_3s": 41}, run=results[0].folder,
          llm=FakeLLM(load_settings()), learnings_dir=learn_dir, log=lambda _line: None)
    learn("house-of-pizza", {"views": 30000, "messages": 5}, fmt="reel", mode="engagement", hook="You won't believe this",
          offline=True, learnings_dir=learn_dir, log=lambda _line: None)

    data = learnings.load("house-of-pizza", learn_dir)
    assert len(data["videos"]) == 2
    assert data["videos"][0]["hook"] == "47g of protein. In a pizza." and data["videos"][0]["mode"] == "sales"
    assert "sales mode" in data["summary"]                                  # the offline count: sales brought more per view

    text = learnings.text_for_agents(data)
    assert text.index("47g of protein") < text.index("You won't believe this")   # closest to money first

    llm = FakeLLM(load_settings())
    make("house-of-pizza", [footage], llm=llm, capcut=False, output_root=out, learnings_dir=learn_dir, log=lambda _line: None)
    assert "47g of protein. In a pizza." in llm.prompts_for("strategy")[0]
    assert "messages 43" in llm.prompts_for("script")[0]

    with pytest.raises(ConfigError, match="at least one number"):
        learn("house-of-pizza", {"views": None}, offline=True, learnings_dir=learn_dir, log=lambda _line: None)


def test_a_draft_writer_failure_never_loses_the_finished_edit(footage, tmp_path, monkeypatch):
    from swarm import orchestrator

    def broken(*_args, **_kwargs):
        raise ValueError("CapCut changed its file format")
    monkeypatch.setattr(orchestrator, "export_capcut", broken)
    monkeypatch.setattr(orchestrator, "render_preview", broken)

    logged: list[str] = []
    results = make("house-of-pizza", [footage], llm=FakeLLM(load_settings()), preview=True,
                   output_root=tmp_path / "out", learnings_dir=tmp_path / "learn", log=logged.append)
    result = results[0]
    assert result.draft_path is None and result.preview_path is None and not result.in_capcut
    assert result.plan_path.exists() and result.sheet_path.exists()                     # the edit itself is on disk
    saved = json.loads(result.plan_path.read_text(encoding="utf-8"))
    assert len(saved["timeline"]) == len(result.plan.timeline)
    assert any("draft was not written: ValueError" in note for note in saved["notes"])
    assert "The CapCut draft was not written" in result.sheet_path.read_text(encoding="utf-8")
    assert any(line.startswith("[capcut]") for line in logged) and any(line.startswith("[preview]") for line in logged)


def test_a_story_from_a_clip_shorter_than_asked_says_so_on_the_edit_sheet(footage, tmp_path):
    # The test footage has one 7 second clip. The second story has to come from a 6 second one.
    results = make("house-of-pizza", [footage], fmt="story", count=2, seconds=7, offline=True, capcut=False,
                   output_root=tmp_path / "out", learnings_dir=tmp_path / "learn", log=lambda _line: None)
    first, second = results
    assert first.plan.duration == pytest.approx(7.0, abs=0.05) and second.plan.duration == pytest.approx(6.0, abs=0.05)
    assert not any("You asked for" in note for note in first.plan.notes)
    sheet = second.sheet_path.read_text(encoding="utf-8")
    assert "- [ ] You asked for 7 seconds." in sheet and "so this story runs 6.0 seconds" in sheet
    assert "- **Why this moment:**" in sheet and "- [ ] Why this moment" not in sheet       # a reason, not a to-do
