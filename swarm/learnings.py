"""The learning file: what each client's past videos actually brought.

One YAML file per client in the learnings folder. The strategy and script
agents read it before every new video, so next month's edits are built on
what sold last month. Keep this folder in a private repo: it holds client results.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Optional

import yaml

from .config import LEARNINGS_DIR

# Closest to money first. This order is how videos are ranked.
METRICS = [
    ("orders", "orders or bookings"),
    ("messages", "WhatsApp or DM messages"),
    ("link_clicks", "link clicks"),
    ("profile_visits", "profile visits"),
    ("saves", "saves"),
    ("shares", "shares"),
    ("comments", "comments"),
    ("likes", "likes"),
    ("hold_3s", "percent still watching at 3 seconds"),
    ("watch_seconds", "average seconds watched"),
    ("completion", "percent who watched to the end"),
    ("views", "views"),
    ("reach", "accounts reached"),
    ("spend", "ad spend"),
]
METRIC_KEYS = [key for key, _label in METRICS]


def path_for(client: str, folder: Path = LEARNINGS_DIR) -> Path:
    return folder / f"{client}.yaml"


def load(client: str, folder: Path = LEARNINGS_DIR) -> dict:
    path = path_for(client, folder)
    if not path.exists():
        return {"client": client, "summary": "", "what_works": [], "stop_doing": [], "test_next": [], "videos": []}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    data.setdefault("client", client)
    for key in ("what_works", "stop_doing", "test_next", "videos"):
        data.setdefault(key, [])
    data.setdefault("summary", "")
    return data


def save(data: dict, folder: Path = LEARNINGS_DIR) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = path_for(data["client"], folder)
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=100), encoding="utf-8")
    return path


def money_rank(video: dict) -> tuple:
    """Sorts videos by what is closest to money, per thousand views when views are known."""
    metrics = video.get("metrics") or {}
    views = float(metrics.get("views") or 0)
    per = (1000.0 / views) if views > 0 else 1.0
    return tuple(float(metrics.get(key) or 0) * per for key in ("orders", "messages", "link_clicks", "saves", "shares")) + (
        float(metrics.get("hold_3s") or 0),
    )


def describe_video(video: dict) -> str:
    metrics = video.get("metrics") or {}
    numbers = ", ".join(f"{key} {metrics[key]:g}" for key in METRIC_KEYS if metrics.get(key) is not None)
    note = f" Note: {video['note']}" if video.get("note") else ""
    return (
        f"- {video.get('date', '?')} | {video.get('format', '?')} | {video.get('mode', '?')} | "
        f"hook ({video.get('hook_type', '?')}): \"{video.get('hook', '')}\" | CTA: \"{video.get('cta', '')}\" | "
        f"{numbers or 'no numbers'}.{note}"
    )


def text_for_agents(data: dict, limit: int = 8) -> str:
    """What the strategy and script agents read before a new video."""
    videos = data.get("videos") or []
    if not videos and not data.get("summary"):
        return ""
    lines: list[str] = []
    if data.get("summary"):
        lines.append(str(data["summary"]).strip())
    for title, key in (("What works", "what_works"), ("Stop doing", "stop_doing"), ("Test next", "test_next")):
        if data.get(key):
            lines.append(f"{title}: " + "; ".join(str(item) for item in data[key]))
    if videos:
        best = sorted(videos, key=money_rank, reverse=True)[:limit]
        lines.append(f"Best of {len(videos)} recorded videos, closest to money first:")
        lines.extend(describe_video(video) for video in best)
    return "\n".join(lines)


def add_video(
    client: str,
    metrics: dict,
    *,
    fmt: str = "",
    mode: str = "",
    hook: str = "",
    hook_type: str = "",
    cta: str = "",
    seconds: Optional[float] = None,
    run: str = "",
    note: str = "",
    folder: Path = LEARNINGS_DIR,
) -> dict:
    data = load(client, folder)
    clean = {key: float(value) for key, value in metrics.items() if key in METRIC_KEYS and value is not None}
    data["videos"].append({
        "date": date.today().isoformat(),
        "run": run,
        "format": fmt,
        "mode": mode,
        "hook": hook,
        "hook_type": hook_type,
        "cta": cta,
        "seconds": seconds,
        "metrics": clean,
        "note": note,
    })
    save(data, folder)
    return data
