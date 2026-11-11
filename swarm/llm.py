"""The one place that talks to Claude.

Every agent asks through `LLM.ask` and gets back a filled-in data model.
The API is told the exact shape of the answer, so the reply always parses.
"""

from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Callable, Optional, TypeVar, Union

from pydantic import BaseModel, ValidationError

from .config import Settings

T = TypeVar("T", bound=BaseModel)

MAX_TOKENS_CEILING = 64000


class LLMError(RuntimeError):
    """Claude could not be reached or did not give a usable answer. The message says what to do."""


def text_block(text: str) -> dict:
    return {"type": "text", "text": text}


def image_block(path: Path) -> dict:
    data = base64.standard_b64encode(Path(path).read_bytes()).decode("ascii")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}


class LLM:
    def __init__(
        self,
        settings: Settings,
        offline: bool = False,
        client=None,
        log: Callable[[str], None] = print,
    ) -> None:
        self.settings = settings
        self.offline = offline
        self.log = log
        self._client = client
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    # -- setup ---------------------------------------------------------------

    @property
    def client(self):
        if self._client is None:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise LLMError(
                    "No Claude API key found. Put ANTHROPIC_API_KEY=your-key in a file called .env "
                    "in this folder (copy .env.example), or add --offline to test without Claude."
                )
            import anthropic

            self._client = anthropic.Anthropic(max_retries=4, timeout=900.0)
        return self._client

    def model_for(self, agent: str) -> str:
        return self.settings.models.get(agent) or self.settings.model

    # -- asking --------------------------------------------------------------

    def ask(
        self,
        agent: str,
        system: str,
        content: Union[str, list[dict]],
        schema: type[T],
        max_tokens: Optional[int] = None,
    ) -> T:
        """Sends one request and returns the answer as `schema`."""
        if self.offline:
            raise LLMError("ask() was called in offline mode. This is a bug in the agent, not in your setup.")

        from anthropic import transform_schema

        limit = max_tokens or self.settings.max_tokens
        output_config: dict = {"format": {"type": "json_schema", "schema": transform_schema(schema)}}
        if self.settings.effort:
            output_config["effort"] = self.settings.effort
        if isinstance(content, str):
            content = [text_block(content)]

        last_problem = ""
        for _attempt in range(2):
            message = self._send(
                model=self.model_for(agent),
                max_tokens=limit,
                system=system,
                messages=[{"role": "user", "content": content}],
                output_config=output_config,
            )
            self.calls += 1
            usage = getattr(message, "usage", None)
            self.input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
            self.output_tokens += int(getattr(usage, "output_tokens", 0) or 0)

            stop = getattr(message, "stop_reason", None)
            if stop == "refusal":
                raise LLMError(f"Claude declined the {agent} request. Check the brief and the client file for anything it would refuse.")
            if stop == "max_tokens":
                last_problem = "the answer was cut off"
                limit = min(MAX_TOKENS_CEILING, limit * 2)
                continue

            text = "".join(block.text for block in message.content if getattr(block, "type", "") == "text")
            try:
                return schema.model_validate_json(text)
            except ValidationError as error:
                last_problem = f"the answer did not have the expected shape ({error.error_count()} problems)"
                continue

        raise LLMError(
            f"The {agent} agent did not get a usable answer from Claude: {last_problem}. "
            "Try again, or raise max_tokens in config/settings.yaml."
        )

    def _send(self, **request):
        import anthropic

        try:
            with self.client.messages.stream(**request) as stream:
                return stream.get_final_message()
        except anthropic.AuthenticationError as error:
            raise LLMError("Claude rejected the API key. Check ANTHROPIC_API_KEY in the .env file.") from error
        except anthropic.PermissionDeniedError as error:
            raise LLMError(f"This API key is not allowed to use {request['model']}. Pick another model in config/settings.yaml.") from error
        except anthropic.NotFoundError as error:
            raise LLMError(f"Claude does not know the model '{request['model']}'. Check the model name in config/settings.yaml.") from error
        except anthropic.RateLimitError as error:
            raise LLMError("Claude's rate limit was hit and retrying did not help. Wait a minute and run again, or use fewer frames in config/settings.yaml.") from error
        except anthropic.APIConnectionError as error:
            raise LLMError("Could not reach Claude. Check the internet connection and run again.") from error
        except anthropic.APIStatusError as error:
            raise LLMError(f"Claude returned an error ({error.status_code}): {error.message}") from error

    # -- reporting -----------------------------------------------------------

    def usage_line(self) -> str:
        if self.offline:
            return "Offline run: Claude was not used."
        return (
            f"Claude usage: {self.calls} requests, {self.input_tokens:,} tokens in, "
            f"{self.output_tokens:,} tokens out ({self.settings.model})."
        )
