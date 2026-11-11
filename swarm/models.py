"""The data the agents pass to each other.

The first half is what Claude fills in. Those models keep every field required
and use plain types, because the API turns them into a strict output schema.
The second half is what the code builds from Claude's answers.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


def _lower(value):
    return value.strip().lower() if isinstance(value, str) else value


# ----------------------------------------------------------------------------
# What Claude fills in
# ----------------------------------------------------------------------------

class Offer(BaseModel):
    """Offer agent: what the video sells and how a viewer buys."""

    product: str = Field(description="The one thing this video sells, in the client's own words")
    audience: str = Field(description="Who it is for, as one specific kind of person")
    why_now: str = Field(description="The reason to act this week. [CONFIRM: ...] if the brief gives none")
    objection: str = Field(description="The main reason this person hesitates, which the video should answer")
    proof: str = Field(description="What in the client file or brief makes the claim believable. [CONFIRM: ...] if none")
    selling_angle: str = Field(description="One sentence: the idea the whole video should leave in the viewer's head")
    cta_text: str = Field(description="The call to action line for the screen, taken from the client's CTA")
    countable_by: str = Field(description="How the client can count what this video brought")


class Moment(BaseModel):
    """One usable window of one clip."""

    clip_id: str = Field(description="Id of the clip exactly as given, for example c03")
    start: float = Field(description="Start of the window, in seconds from the start of that clip")
    end: float = Field(description="End of the window, in seconds from the start of that clip")
    what: str = Field(description="What is seen and heard in this window, in one plain sentence")
    kind: Literal["talking", "product", "action", "people", "place", "detail", "other"]
    quality: int = Field(description="Picture quality 1 to 5. 1 unusable, 3 fine, 5 excellent")
    energy: int = Field(description="Movement and energy 1 to 5")
    wow: bool = Field(description="True only if this moment alone would stop a stranger scrolling")
    speech: str = Field(description="The words spoken in this window. Empty string if nobody speaks")

    _norm = field_validator("kind", mode="before")(_lower)


class FootageReport(BaseModel):
    """Footage agent: the log of everything usable in the footage."""

    summary: str = Field(description="Two or three sentences on what this footage is and what it is strongest at")
    moments: list[Moment]
    missing: list[str] = Field(description="Shots an edit will probably want that are not in the footage")


class BeatPlan(BaseModel):
    role: Literal["hook", "body", "attention", "cta"]
    seconds: float = Field(description="Length of this beat in seconds")
    purpose: str = Field(description="What this beat must do for the viewer, in one line")

    _norm = field_validator("role", mode="before")(_lower)


class Strategy(BaseModel):
    """Strategy agent: which kind of edit, and the beats it is built from."""

    mode: str = Field(description="The key of the chosen mode, exactly as written in the library")
    reason: str = Field(description="Why this mode fits this footage and this client, in one or two sentences")
    target_seconds: float = Field(description="Total length of the edit in seconds")
    hook_type: str = Field(description="The kind of hook to open with, for example curiosity gap, bold claim, visual contrast")
    beats: list[BeatPlan] = Field(description="The beats in order. Empty for a Story")
    path_to_sale: str = Field(description="What the viewer does after watching and how the client can count it")


class Shot(BaseModel):
    clip_id: str = Field(description="Id of the clip exactly as given, for example c03")
    start: float = Field(description="Seconds from the start of that clip")
    end: float = Field(description="Seconds from the start of that clip")


class HookOption(BaseModel):
    text: str = Field(description="The on-screen hook line")
    type: str = Field(description="The kind of hook, for example curiosity gap, bold claim, relatable pain")
    shot: Shot = Field(description="The opening shot for this hook")
    keep_audio: bool = Field(description="True when the original sound of this shot should be heard")
    why: str = Field(description="Why this hook should stop the scroll, in one line")


class Beat(BaseModel):
    role: Literal["body", "attention", "cta"]
    shots: list[Shot] = Field(description="The shots of this beat, in order")
    text: str = Field(description="Words on screen for this beat. Empty string for none")
    keep_audio: bool = Field(description="True when the original sound of these shots should be heard")
    note: str = Field(description="A note for the editor about this beat. Empty string for none")

    _norm = field_validator("role", mode="before")(_lower)


class Script(BaseModel):
    """Script agent: the edit on paper."""

    hooks: list[HookOption] = Field(description="Different hooks to test, the strongest first")
    beats: list[Beat] = Field(description="The beats after the hook, in play order: body beats, exactly one attention beat past the halfway point, and exactly one cta beat last")
    cta_text: str = Field(description="The call to action line on the last beat")
    caption: str = Field(description="The caption for the post")
    music: str = Field(description="One line for the editor on what kind of track fits")


class StoryPick(BaseModel):
    clip_id: str = Field(description="Id of the clip exactly as given, for example c03")
    start: float = Field(description="Seconds from the start of that clip")
    end: float = Field(description="Seconds from the start of that clip")
    hook_text: str = Field(description="The one short line on screen")
    cta_text: str = Field(description="The call to action line")
    keep_audio: bool = Field(description="True only when the original sound is worth hearing")
    why: str = Field(description="Why this moment works as a Story, in one line")


class StoryPicks(BaseModel):
    """Script agent, Story format: the best single moments."""

    picks: list[StoryPick] = Field(description="The picks, the strongest first")


class RefinedWindow(BaseModel):
    """Footage agent, second look: the exact window for a Story."""

    start: float = Field(description="Seconds from the start of the clip")
    end: float = Field(description="Seconds from the start of the clip")
    reason: str = Field(description="Why the window starts and ends here, in one line")


class Interrupt(BaseModel):
    at: float = Field(description="Time in the finished edit, in seconds")
    kind: Literal["zoom", "text_pop", "sfx"]
    value: str = Field(description='zoom: "in". text_pop: the one to three words. sfx: whoosh, pop, hit or riser')

    _norm = field_validator("kind", mode="before")(_lower)


class RetentionPlan(BaseModel):
    """Retention agent: what changes on screen and when."""

    interrupts: list[Interrupt]
    music: str = Field(description="One line for the editor on the track and where its beat should land")
    notes: list[str] = Field(description="Things the editor should finish by hand in CapCut")


class Issue(BaseModel):
    severity: Literal["block", "fix", "note"]
    where: str = Field(description="Where in the edit, for example hook, body shot 3, CTA text")
    problem: str
    fix: str = Field(description="The specific change that solves it")

    _norm = field_validator("severity", mode="before")(_lower)


class Judgement(BaseModel):
    """Review agent: Claude's part of the review."""

    hook_score: int = Field(description="1 to 10. Would a stranger stop scrolling and stay for the next shot")
    sells_score: int = Field(description="1 to 10. Does the viewer know what is on offer and what to do next")
    issues: list[Issue]
    verdict: str = Field(description="Two sentences for the team lead")


class Insights(BaseModel):
    """Performance agent: what past results say about the next videos."""

    what_works: list[str]
    stop_doing: list[str]
    test_next: list[str]
    summary: str = Field(description="A short paragraph the strategy and script agents read before the next video")


# ----------------------------------------------------------------------------
# What the code builds
# ----------------------------------------------------------------------------

class Word(BaseModel):
    start: float
    end: float
    text: str


class Clip(BaseModel):
    """One source video file and what the analysis found in it."""

    id: str
    path: str
    name: str
    duration: float
    width: int
    height: int
    fps: float = 30.0
    has_audio: bool = False
    rotated: bool = False
    cuts: list[float] = Field(default_factory=list)
    activity: list[float] = Field(default_factory=list)
    silences: list[list[float]] = Field(default_factory=list)
    words: list[Word] = Field(default_factory=list)

    @property
    def orientation(self) -> str:
        if self.height > self.width * 1.1:
            return "vertical"
        if self.width > self.height * 1.1:
            return "horizontal"
        return "square"

    @property
    def sound_seconds(self) -> float:
        """Seconds of the clip that are not silent."""
        if not self.has_audio:
            return 0.0
        silent = sum(max(0.0, end - start) for start, end in self.silences)
        return max(0.0, self.duration - silent)


Role = Literal["hook", "body", "attention", "cta", "story"]


class TimelineItem(BaseModel):
    """One piece of footage in the finished edit."""

    clip_id: str
    path: str
    src_in: float
    src_out: float
    start: float = 0.0
    role: Role = "body"
    volume: float = 1.0
    zoom: float = 1.0
    fill_scale: float = 1.0
    what: str = ""

    @property
    def duration(self) -> float:
        return max(0.0, self.src_out - self.src_in)

    @property
    def end(self) -> float:
        return self.start + self.duration


TextRole = Literal["hook", "label", "attention", "pop", "caption", "cta", "handle"]


class TextItem(BaseModel):
    """One piece of text on screen."""

    text: str
    start: float
    end: float
    role: TextRole
    y: float = 0.0
    size: float = 10.0
    color: str = "#FFFFFF"
    stroke: Optional[str] = "#000000"
    box: Optional[str] = None
    bold: bool = True
    font: Optional[str] = None


class SfxItem(BaseModel):
    at: float
    kind: str
    path: Optional[str] = None


class LogoItem(BaseModel):
    path: str
    position: str = "top"
    width_fraction: float = 0.26   # share of the canvas width
    x: float = 0.0                 # CapCut units: -1 left edge, +1 right edge
    y: float = 0.6                 # CapCut units: -1 bottom edge, +1 top edge


class Review(BaseModel):
    passed: bool
    hook_score: int = 0
    sells_score: int = 0
    issues: list[Issue] = Field(default_factory=list)
    checks_passed: list[str] = Field(default_factory=list)
    verdict: str = ""
    rewrite: bool = False   # True when the script agent could fix what is wrong

    @property
    def blocking(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.severity == "block"]

    @property
    def to_fix(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.severity in ("block", "fix")]


class EditPlan(BaseModel):
    """A finished edit: everything CapCut needs, and everything the editor should know."""

    name: str
    client: str
    client_name: str
    format: str
    mode: str
    variant: str = "A"
    width: int = 1080
    height: int = 1920
    fps: int = 30
    timeline: list[TimelineItem] = Field(default_factory=list)
    texts: list[TextItem] = Field(default_factory=list)
    sfx: list[SfxItem] = Field(default_factory=list)
    logo: Optional[LogoItem] = None
    music_path: Optional[str] = None
    hook_text: str = ""
    hook_type: str = ""
    cta_text: str = ""
    hook_options: list[HookOption] = Field(default_factory=list)
    caption: str = ""
    music_note: str = ""
    notes: list[str] = Field(default_factory=list)
    offer: Optional[Offer] = None
    strategy: Optional[Strategy] = None
    review: Optional[Review] = None

    @property
    def duration(self) -> float:
        return max((item.end for item in self.timeline), default=0.0)
