"""Performance agent: reads how past videos did and turns that into guidance for the next ones."""

from __future__ import annotations

from collections import defaultdict

from .. import learnings
from ..models import Insights
from .base import Agent

SYSTEM = """You are the performance agent in Black Sheep's video editing team. You read how a client's past videos actually performed and turn that into guidance for the next ones. The strategy and script agents read what you write before every new video.

Rank by what is closest to money: orders or bookings first, then messages and link clicks, then saves and shares, then how long people watched, then views. A video with many views and no messages is a hook that worked and an offer that did not. Say so.

Be specific to this client. Name the hooks, the modes and the calls to action that worked, in the words that were used.

With fewer than five videos the pattern is early. Say that, and say what to test to confirm it. Never state a cause the numbers do not show, and never predict a result.

`summary` is one short paragraph. `what_works`, `stop_doing` and `test_next` are short lines, three at most in each.
"""


class PerformanceAgent(Agent):
    name = "performance"

    def run(self, data: dict) -> dict:
        """Rewrites the summary of a client's learning file from all its videos."""
        videos = data.get("videos") or []
        if not videos:
            return data
        if self.ctx.llm.offline:
            insights = self._offline(videos)
        else:
            self.say(f"reading {len(videos)} past videos")
            listing = "\n".join(learnings.describe_video(video) for video in videos[-60:])
            insights = self.ctx.llm.ask(
                self.name,
                SYSTEM,
                (
                    f"CLIENT FILE\n{self.ctx.client.describe()}\n\n"
                    "WHAT THE NUMBERS MEAN\n"
                    + "\n".join(f"- {key}: {label}" for key, label in learnings.METRICS)
                    + f"\n\nTHE VIDEOS, OLDEST FIRST\n{listing}"
                ),
                Insights,
            )
        data["summary"] = insights.summary.strip()
        data["what_works"] = [line.strip() for line in insights.what_works if line.strip()][:3]
        data["stop_doing"] = [line.strip() for line in insights.stop_doing if line.strip()][:3]
        data["test_next"] = [line.strip() for line in insights.test_next if line.strip()][:3]
        return data

    @staticmethod
    def _offline(videos: list[dict]) -> Insights:
        """Simple counting when Claude is not used: which mode and which hook brought the most."""
        ranked = sorted(videos, key=learnings.money_rank, reverse=True)
        best = ranked[0]
        by_mode: dict[str, list[tuple]] = defaultdict(list)
        for video in videos:
            by_mode[video.get("mode") or "unknown"].append(learnings.money_rank(video))
        best_mode = max(by_mode, key=lambda mode: sum(rank[0] + rank[1] for rank in by_mode[mode]) / len(by_mode[mode]))
        early = " With fewer than five videos this is an early pattern." if len(videos) < 5 else ""
        return Insights(
            what_works=[f'Hook "{best.get("hook", "")}" ({best.get("mode", "?")} {best.get("format", "?")}) brought the most.'],
            stop_doing=[],
            test_next=[f"Run the {best_mode} mode again with a different hook to confirm it."],
            summary=(
                f"{len(videos)} videos recorded. The {best_mode} mode has brought the most orders and messages "
                f"per view so far.{early} (Counted without Claude.)"
            ),
        )
