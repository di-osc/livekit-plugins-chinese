"""Shared DuplexJev gateway helpers for turn and interruption detection."""

from __future__ import annotations

import io
import wave
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any

import aiohttp
import numpy as np
from livekit.agents import utils

SAMPLE_RATE = 16000
DEFAULT_URL = "https://api.adventists.cn/duplexjev"

TURN_QUESTION = {
    "en": {
        "id": "turn",
        "text": "Has the user finished speaking?",
        "options": [
            "finished, the assistant can reply",
            "not finished, still talking",
            "just a backchannel, not taking the turn",
            "hesitating or asking to wait",
        ],
        "lang": "en",
    },
}

BARGE_IN_QUESTION = {
    "id": "barge_in",
    "text": (
        "Is the user trying to interrupt or take over the conversation? "
        "Answer no for a brief listener acknowledgment such as 'mm-hmm' or 'uh-huh'. "
        "Answer yes if the user is asking the assistant to stop or intends to take the floor."
    ),
    "options": ["yes", "no"],
    "lang": "en",
}

TURN_CLASSES = ["finished", "not_finished", "backchannel", "hesitating"]

HOSTED_PREDICTION_TIMEOUT = 4.0
SELF_HOSTED_PREDICTION_TIMEOUT = 1.0
# How much of each side of the exchange a log line keeps.
SNIPPET_CHARS = 40


def question_options(labels: Sequence[str], options: Mapping[str, str]) -> list[str]:
    """Order gateway choices by semantic label, independent of mapping order."""
    if not isinstance(options, Mapping) or set(options) != set(labels):
        raise ValueError(f"options must contain exactly {', '.join(labels)}")
    choices = [options[label] for label in labels]
    if any(not isinstance(choice, str) or not choice.strip() for choice in choices):
        raise ValueError("options must be non-empty strings")
    if len({choice.strip() for choice in choices}) != len(labels):
        raise ValueError("options must be distinct")
    return choices


def snippet(text: str, limit: int = SNIPPET_CHARS) -> str:
    """Collapse whitespace and keep the tail, for readable log lines."""
    text = " ".join((text or "").split())
    return text if len(text) <= limit else "…" + text[-limit:]


def wav16k(pcm: np.ndarray) -> bytes:
    """16 kHz mono int16 samples as WAV bytes."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(np.asarray(pcm, dtype="<i2").tobytes())
    return buf.getvalue()


def trim_leading_silence(
    pcm: np.ndarray, *, preroll_s: float = 0.3, block_s: float = 0.05
) -> np.ndarray:
    """Drop quiet audio before the first loud block, keeping ``preroll_s``."""
    block = int(block_s * SAMPLE_RATE)
    if len(pcm) < 2 * block:
        return pcm
    blocks = pcm[: len(pcm) // block * block].astype(np.float32).reshape(-1, block)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1))
    peak = float(rms.max())
    if peak < 100.0:
        return pcm
    first = int(np.argmax(rms >= max(0.1 * peak, 60.0)))
    start = max(0, first * block - int(preroll_s * SAMPLE_RATE))
    return pcm[start:]


def assistant_text(chat_ctx: Any) -> str:
    """Last assistant message in a LiveKit chat context, collapsed to 300 characters."""
    items = getattr(chat_ctx, "items", None)
    if not items:
        return ""
    for item in reversed(list(items)):
        if getattr(item, "role", None) != "assistant":
            continue
        text = getattr(item, "text_content", None)
        if callable(text):
            text = text()
        if text and str(text).strip():
            return " ".join(str(text).split())[-300:]
    return ""


class InvalidGatewayResponse(ValueError):
    """The gateway did not return a usable decision."""


def decision_answer(
    data: Any, question: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, float]]:
    question_id = question["id"]
    options = question["options"]
    try:
        answer = data["answers"][question_id]
        choice = answer["answer"]
        probabilities = answer["probs"]
    except (KeyError, TypeError) as exc:
        raise InvalidGatewayResponse(f"missing decision for {question_id}") from exc

    if (
        choice not in options
        or not isinstance(probabilities, dict)
        or choice not in probabilities
    ):
        raise InvalidGatewayResponse(
            f"invalid answer or probabilities for {question_id}"
        )

    scores: dict[str, float] = {}
    # Older gateways can omit scores for some unselected options.
    for option, probability in probabilities.items():
        if option not in options:
            raise InvalidGatewayResponse(f"unknown option for {question_id}")
        if (
            isinstance(probability, bool)
            or not isinstance(probability, (int, float))
            or not 0.0 <= probability <= 1.0
        ):
            raise InvalidGatewayResponse(f"invalid probability for {question_id}")
        scores[option] = float(probability)

    if not any(scores.values()) or sum(scores.values()) > 1.00001:
        raise InvalidGatewayResponse(f"invalid probability total for {question_id}")
    return answer, scores


@asynccontextmanager
async def http_session(
    explicit: aiohttp.ClientSession | None = None,
) -> AsyncIterator[aiohttp.ClientSession]:
    """Borrow a supplied or job client, or open a client for this request."""
    if explicit is not None and not explicit.closed:
        yield explicit
    else:
        async with utils.http_context.open() as session:
            yield session
