"""Records every LLM call a linker makes, the same way for every system:
both LOTUS and palimpzest call `litellm.completion`, so wrapping that one
function sees each call whatever the system's own bookkeeping does.

A call that fails (a timeout or any other error) or stops at the token cap
gives no answer. The wrapper never lets such a call decide a pair: a failed
call returns an empty reply instead of raising (LOTUS would otherwise abort
its whole join), and the runner removes every pair without an answer from
the system's output. Those pairs are listed in calls.csv, not guessed.

The wrapper also applies the experiment's sampling settings to every call,
so both systems decode identically whatever their own defaults are (both
hard-code temperature 0).
"""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import hashlib
import io
import json
import threading
import time
from typing import Any, Iterator

import litellm
import pandas as pd

from bench_extract.linkers.base import (
    IMAGE_COLUMN,
    IMAGE_ID_COLUMN,
    RECORD_COLUMN,
    RECORD_ID_COLUMN,
)

STATUS_OK = "ok"
STATUS_TRUNCATED = "truncated"  # stopped at max_tokens: no final answer
STATUS_TIMEOUT = "timeout"
STATUS_ERROR = "error"
UNANSWERED_STATUSES = {STATUS_TRUNCATED, STATUS_TIMEOUT, STATUS_ERROR}
TRUNCATED_FINISH_REASON = "length"
DATA_URL_SEPARATOR = ","
# Sampling settings litellm forwards as standard OpenAI parameters for a
# hosted vLLM model; any other one (top_k, min_p, repetition_penalty, ...) is
# a vLLM extension and travels in extra_body
OPENAI_SAMPLING_PARAMS = {"temperature", "top_p", "presence_penalty", "seed"}
CALL_COLUMNS = [
    "image_id", "record_id", "status", "started_seconds", "seconds",
    "finish_reason", "prompt_tokens", "completion_tokens", "error",
]

@dataclasses.dataclass
class Call:
    image_key: str | None  # sha1 of the image's data URL, as sent
    record_id: str | None
    started_seconds: float  # since tracking began
    seconds: float
    status: str
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str = ""
    image_id: str | None = None  # filled in after the join

def pixel_hash(image: Any) -> str:
    return hashlib.sha1(image.convert("RGB").tobytes()).hexdigest()

def image_ids_by_pixels(images: pd.DataFrame) -> dict[str, str]:
    """{pixel hash: image_id}. Systems re-encode images (LOTUS sends PNG,
    palimpzest the original JPEG), so a sent image is matched to its file
    by its decoded pixels, not its bytes"""
    from PIL import Image

    return {
        pixel_hash(Image.open(path)): image_id
        for image_id, path in zip(images[IMAGE_ID_COLUMN], images[IMAGE_COLUMN])
    }

def message_parts(messages: list[dict]) -> tuple[str, list[str]]:
    """(all text, image data URLs) of a chat request"""
    texts, image_urls = [], []
    for message in messages:
        content = message.get("content")
        parts = content if isinstance(content, list) else [content]
        for part in parts:
            if isinstance(part, str):
                texts.append(part)
            elif isinstance(part, dict) and "image_url" in part:
                url = part["image_url"]
                image_urls.append(url["url"] if isinstance(url, dict) else url)
            elif isinstance(part, dict):
                texts.append(part.get("text") or "")
    return "\n".join(texts), image_urls

def apply_sampling(kwargs: dict, sampling: dict[str, Any]) -> dict:
    """A copy of a litellm.completion call's kwargs with `sampling` set,
    replacing whatever the system chose"""
    kwargs = dict(kwargs)
    extra_body = dict(kwargs.get("extra_body") or {})
    for name, value in sampling.items():
        if name in OPENAI_SAMPLING_PARAMS:
            kwargs[name] = value
        else:
            extra_body[name] = value
    if extra_body:
        kwargs["extra_body"] = extra_body
    return kwargs

class CallLog:
    """Thread-safe list of the calls made while `tracking()` is active"""
    def __init__(self, records: pd.DataFrame, sampling: dict[str, Any]):
        self.sampling = dict(sampling)
        # A record shows up in a prompt verbatim (LOTUS) or JSON-escaped as
        # a string value (palimpzest)
        self.record_texts = {
            record_id: (text, json.dumps(text)[1:-1])
            for record_id, text in zip(
                records[RECORD_ID_COLUMN], records[RECORD_COLUMN]
            )
        }
        self.calls: list[Call] = []
        self.sample_image_urls: dict[str, str] = {}  # image_key -> one URL
        self.lock = threading.Lock()
        self.started = time.perf_counter()

    def identify(self, messages: list[dict]) -> tuple[str | None, str | None]:
        """(image_key, record_id) of the pair a request asks about"""
        text, image_urls = message_parts(messages)
        record_ids = [
            record_id
            for record_id, forms in self.record_texts.items()
            if any(form in text for form in forms)
        ]
        image_key = None
        if len(image_urls) == 1:
            image_key = hashlib.sha1(image_urls[0].encode()).hexdigest()
            with self.lock:
                self.sample_image_urls.setdefault(image_key, image_urls[0])
        record_id = record_ids[0] if len(record_ids) == 1 else None
        return image_key, record_id

    def wrap(self, completion):
        def tracked_completion(*args, **kwargs):
            kwargs = apply_sampling(kwargs, self.sampling)
            image_key, record_id = self.identify(kwargs.get("messages") or [])
            started = time.perf_counter()
            call = Call(
                image_key=image_key,
                record_id=record_id,
                started_seconds=started - self.started,
                seconds=0.0,
                status=STATUS_OK,
            )
            try:
                response = completion(*args, **kwargs)
            except Exception as exc:  # no answer: noted, never guessed
                call.seconds = time.perf_counter() - started
                call.status = (
                    STATUS_TIMEOUT
                    if isinstance(exc, litellm.exceptions.Timeout)
                    else STATUS_ERROR
                )
                call.error = f"{type(exc).__name__}: {exc}"[:500]
                self.append(call)
                return empty_response(kwargs.get("model"))
            call.seconds = time.perf_counter() - started
            choice = response.choices[0]
            call.finish_reason = choice.finish_reason
            usage = getattr(response, "usage", None)
            if usage is not None:
                call.prompt_tokens = usage.prompt_tokens or 0
                call.completion_tokens = usage.completion_tokens or 0
            if choice.finish_reason == TRUNCATED_FINISH_REASON:
                call.status = STATUS_TRUNCATED
                if choice.message.content is None:  # LOTUS raises on None
                    choice.message.content = ""
            self.append(call)
            return response

        return tracked_completion

    def append(self, call: Call) -> None:
        with self.lock:
            self.calls.append(call)

    def resolve_images(self, images: pd.DataFrame) -> None:
        """Fills in each call's image_id (after the join, off the clock)"""
        from PIL import Image

        by_pixels = image_ids_by_pixels(images)
        image_ids = {}
        for image_key, url in self.sample_image_urls.items():
            data = base64.b64decode(url.split(DATA_URL_SEPARATOR, 1)[1])
            image_ids[image_key] = by_pixels.get(
                pixel_hash(Image.open(io.BytesIO(data)))
            )
        for call in self.calls:
            call.image_id = image_ids.get(call.image_key)

    def unanswered_pairs(self) -> set[tuple[str, str]]:
        return {
            (call.image_id, call.record_id)
            for call in self.calls
            if call.status in UNANSWERED_STATUSES
        }

    def rows(self) -> list[dict]:
        return [
            {
                column: getattr(call, column) for column in CALL_COLUMNS
            }
            for call in sorted(self.calls, key=lambda c: c.started_seconds)
        ]

    def metrics(self) -> dict[str, float]:
        statuses = [call.status for call in self.calls]
        return {
            "n_calls": len(self.calls),
            "n_truncated": statuses.count(STATUS_TRUNCATED),
            "n_timeouts": statuses.count(STATUS_TIMEOUT),
            "n_errors": statuses.count(STATUS_ERROR),
            "n_unanswered_pairs": len(self.unanswered_pairs()),
            "n_unidentified_calls": sum(
                call.image_id is None or call.record_id is None
                for call in self.calls
            ),
            "max_call_seconds": max(
                (call.seconds for call in self.calls), default=0.0
            ),
        }

def empty_response(model: str | None) -> litellm.ModelResponse:
    """What a failed call returns to the system: no text, no tokens"""
    return litellm.ModelResponse(
        model=model,
        choices=[{
            "message": {"role": "assistant", "content": ""},
            "finish_reason": "stop",
        }],
        usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    )

@contextlib.contextmanager
def tracking(
    records: pd.DataFrame, sampling: dict[str, Any]
) -> Iterator[CallLog]:
    """Records every litellm.completion call made inside the block, and
    applies `sampling` to each"""
    log = CallLog(records, sampling)
    original = litellm.completion
    litellm.completion = log.wrap(original)
    try:
        yield log
    finally:
        litellm.completion = original
