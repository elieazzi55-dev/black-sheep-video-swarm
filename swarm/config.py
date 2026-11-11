"""Loads the settings, the format library and the client files."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
CLIENTS_DIR = CONFIG_DIR / "clients"
LEARNINGS_DIR = ROOT / "learnings"
OUTPUT_DIR = ROOT / "output"
SFX_DIR = ROOT / "assets" / "sfx"


class ConfigError(RuntimeError):
    """Something in a config file is missing or wrong. The message says what to fix."""


# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------

class FrameSettings(BaseModel):
    long_edge: int = 560
    interval_seconds: float = 1.5
    min_per_clip: int = 3
    max_per_clip: int = 40
    max_per_request: int = 40


class TranscriptionSettings(BaseModel):
    enabled: str = "auto"
    model: str = "small"
    language: Optional[str] = None


class CanvasSettings(BaseModel):
    width: int = 1080
    height: int = 1920
    fps: int = 30


class ReviewSettings(BaseModel):
    max_fix_rounds: int = 1
    min_hook_score: int = 6


class Settings(BaseModel):
    model: str = "claude-sonnet-5-5"
    models: dict[str, str] = Field(default_factory=dict)
    max_tokens: int = 16000
    effort: Optional[str] = None
    frames: FrameSettings = Field(default_factory=FrameSettings)
    transcription: TranscriptionSettings = Field(default_factory=TranscriptionSettings)
    canvas: CanvasSettings = Field(default_factory=CanvasSettings)
    landscape: str = "fill"
    review: ReviewSettings = Field(default_factory=ReviewSettings)
    capcut_drafts_dir: Optional[str] = None


# ----------------------------------------------------------------------------
# Format library
# ----------------------------------------------------------------------------

class FormatSpec(BaseModel):
    key: str
    label: str
    min_seconds: float
    max_seconds: float
    default_seconds: float
    hook_max_seconds: float = 3
    hook_hard_max_seconds: float = 5
    cta_min_seconds: float = 2.5
    shot_min_seconds: float = 0.8
    shot_max_seconds: float = 4
    hook_max_words: int = 7
    label_max_words: int = 6
    safe_top: float = 0.12
    safe_bottom: float = 0.22


class ModeSpec(BaseModel):
    key: str
    label: str
    goal: str
    use_when: str
    hook: str
    body: str
    attention: str
    cta: str
    pacing: str
    max_static_seconds: float = 4


class Library(BaseModel):
    formats: dict[str, FormatSpec]
    modes: dict[str, ModeSpec]

    def describe_modes(self) -> str:
        lines = []
        for mode in self.modes.values():
            lines.append(
                f"- {mode.key} ({mode.label})\n"
                f"  Goal: {mode.goal}\n"
                f"  Use when: {mode.use_when}\n"
                f"  Hook: {mode.hook}\n"
                f"  Body: {mode.body}\n"
                f"  Attention moment: {mode.attention}\n"
                f"  CTA: {mode.cta}\n"
                f"  Pacing: {mode.pacing}"
            )
        return "\n".join(lines)


# ----------------------------------------------------------------------------
# Clients
# ----------------------------------------------------------------------------

class Cta(BaseModel):
    text: str
    action: str = "order"
    countable_by: str = ""


class Brand(BaseModel):
    text_color: str = "#FFFFFF"
    stroke_color: Optional[str] = "#000000"
    text_box: bool = False
    box_color: str = "#000000"
    accent_color: str = "#FFD400"
    accent_text_color: str = "#000000"
    font: Optional[str] = None
    brand_font: Optional[str] = None
    logo: Optional[str] = None
    logo_position: str = "top"
    show_handle: bool = True
    text_scale: float = 1.0


class Client(BaseModel):
    slug: str
    name: str
    handle: str = ""
    language: str = "English"
    sells: str = ""
    audience: str = ""
    goal: str = "orders"
    voice: str = ""
    cta: Cta
    facts: list[str] = Field(default_factory=list)
    confirm_before_using: list[str] = Field(default_factory=list)
    never_say: list[str] = Field(default_factory=list)
    brand: Brand = Field(default_factory=Brand)
    music: Optional[str] = None

    def describe(self) -> str:
        """The client file as plain text for the agents."""
        facts = "\n".join(f"  - {fact}" for fact in self.facts) or "  (none listed)"
        confirm = "\n".join(f"  - {item}" for item in self.confirm_before_using) or "  (none listed)"
        never = ", ".join(self.never_say) or "(nothing extra)"
        return (
            f"Name: {self.name}\n"
            f"Instagram: {self.handle}\n"
            f"Sells: {self.sells}\n"
            f"Audience: {self.audience}\n"
            f"Goal of the work: {self.goal}\n"
            f"Voice: {self.voice}\n"
            f"Language for words on screen: {self.language}\n"
            f"Call to action line: {self.cta.text}\n"
            f"The client counts results by: {self.cta.countable_by}\n"
            f"Confirmed facts (the only facts that may go on screen):\n{facts}\n"
            f"Not confirmed, do not state as fact:\n{confirm}\n"
            f"Never say: {never}"
        )


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------

def _read_yaml(path: Path) -> dict:
    if not path.exists():
        raise ConfigError(f"Missing file: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ConfigError(f"{path.name} is not valid YAML: {error}") from error
    return data or {}


def _drop_empty(data: dict) -> dict:
    """An empty YAML value means 'use the default', not None."""
    return {key: value for key, value in data.items() if value is not None}


def load_settings(config_dir: Path = CONFIG_DIR) -> Settings:
    path = config_dir / "settings.yaml"
    data = _read_yaml(path) if path.exists() else {}
    try:
        return Settings(**_drop_empty(data))
    except Exception as error:
        raise ConfigError(f"settings.yaml has a wrong value: {error}") from error


def load_library(config_dir: Path = CONFIG_DIR) -> Library:
    data = _read_yaml(config_dir / "modes.yaml")
    try:
        formats = {key: FormatSpec(key=key, **value) for key, value in (data.get("formats") or {}).items()}
        modes = {key: ModeSpec(key=key, **value) for key, value in (data.get("modes") or {}).items()}
    except Exception as error:
        raise ConfigError(f"modes.yaml has a missing or wrong line: {error}") from error
    if not formats or not modes:
        raise ConfigError("modes.yaml needs at least one format and one mode.")
    return Library(formats=formats, modes=modes)


def list_clients(config_dir: Path = CONFIG_DIR) -> list[str]:
    folder = config_dir / "clients"
    return sorted(path.stem for path in folder.glob("*.yaml") if not path.stem.startswith("_"))


def load_client(slug: str, config_dir: Path = CONFIG_DIR) -> Client:
    path = config_dir / "clients" / f"{slug}.yaml"
    if not path.exists():
        known = ", ".join(list_clients(config_dir)) or "none yet"
        raise ConfigError(
            f"No client file called {slug}.yaml in config/clients. Known clients: {known}. "
            "Copy _template.yaml to add one."
        )
    data = _drop_empty(_read_yaml(path))
    if isinstance(data.get("brand"), dict):
        data["brand"] = _drop_empty(data["brand"])
    try:
        return Client(slug=slug, **data)
    except Exception as error:
        raise ConfigError(f"{path.name} has a missing or wrong line: {error}") from error


def load_env(root: Path = ROOT) -> None:
    """Reads KEY=value lines from .env into the environment. Existing values win."""
    path = root / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def find_capcut_drafts_dir(settings: Settings) -> Optional[Path]:
    """Where CapCut keeps its projects, or None when it cannot be found."""
    if settings.capcut_drafts_dir:
        path = Path(os.path.expandvars(settings.capcut_drafts_dir)).expanduser()
        return path if path.is_dir() else None
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA")
        if local:
            path = Path(local) / "CapCut" / "User Data" / "Projects" / "com.lveditor.draft"
            if path.is_dir():
                return path
    return None


def resolve_path(value: Optional[str], root: Path = ROOT) -> Optional[Path]:
    """A path from a config file, relative to the repo unless it is absolute."""
    if not value:
        return None
    path = Path(os.path.expandvars(value)).expanduser()
    if not path.is_absolute():
        path = root / path
    return path if path.exists() else None
