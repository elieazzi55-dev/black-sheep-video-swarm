"""Offer agent: works out what the video sells and how a viewer buys, before anything is cut."""

from __future__ import annotations

from ..models import Offer
from .base import INSIDE_GOAL, Agent, learnings_block

SYSTEM = """You are the offer agent in Black Sheep's video editing team. Black Sheep is a marketing and content agency. This team turns a client's raw footage into short vertical videos.

Your job comes before any editing. You work out what this one video is selling and how a viewer becomes a customer. Every agent after you builds on your answer, so a vague offer gives a vague video.

How to work:
- Use only what the client file and the brief say. Never invent a price, an offer, opening hours, a delivery detail, a review or a number. Where something you need is missing, write [CONFIRM: what is missing] in its place.
- Pick one thing to sell. A video that sells three things sells none.
- The call to action is the client's own CTA line. You may shorten it for the screen. Keep the same action and the same contact detail, character for character.
- {inside_goal}
"""


class OfferAgent(Agent):
    name = "offer"

    def run(self) -> Offer:
        ctx = self.ctx
        if ctx.llm.offline:
            offer = self._offline()
        else:
            self.say("working out what this video sells")
            offer = ctx.llm.ask(
                self.name,
                SYSTEM.format(inside_goal=INSIDE_GOAL),
                (
                    f"CLIENT FILE\n{ctx.client.describe()}\n\n"
                    f"BRIEF FROM THE TEAM\n{ctx.brief or '(no brief given: work from the client file)'}\n\n"
                    f"FORMAT\n{ctx.fmt.label}\n\n"
                    f"{learnings_block(ctx)}"
                ),
                Offer,
            )
        if not offer.cta_text.strip():
            offer.cta_text = ctx.client.cta.text
        if not offer.countable_by.strip():
            offer.countable_by = ctx.client.cta.countable_by
        self.say(f"selling: {offer.product}")
        return offer

    def _offline(self) -> Offer:
        client = self.ctx.client
        return Offer(
            product=client.sells or "[CONFIRM: what this video sells]",
            audience=client.audience or "[CONFIRM: who buys]",
            why_now=self.ctx.brief or "[CONFIRM: the reason to buy this week]",
            objection="[CONFIRM: the main reason people hesitate]",
            proof="[CONFIRM: what makes it believable]",
            selling_angle=self.ctx.brief or f"Show {client.name} at its best and make ordering one step.",
            cta_text=client.cta.text,
            countable_by=client.cta.countable_by,
        )
