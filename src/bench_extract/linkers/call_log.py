"""Records every LLM call a linker makes, the same way for every system:
both LOTUS and palimpzest call `litellm.completion`, so wrapping that one
function sees each call whatever the system's own bookkeeping does.

A call that fails (a timeout or any other error) or stops at the token cap
gives no answer. The wrapper never lets such a call decide a pair: a failed
call returns an empty reply instead of raising (LOTUS would otherwise abort
its whole join), and the runner removes every pair without an answer from
the system's output. Those pairs are listed in calls.csv, not guessed.

The wrapper also applies the experiment's sampling settings and per-call
timeout to every call, so both systems decode identically and wait equally
long whatever their own defaults are (both hard-code temperature 0 and
inherit a 600 s client timeout). It counts the calls in flight, so the
concurrency each system actually reaches is measured, not assumed.

Each call is also appended to a live CSV the moment it finishes, so a long
join can be watched as it runs and what it did survives a crash. Its
`answer` column is the model's TRUE/FALSE as this log reads it, for
watching only: the system's own decision (pairs.csv) is what is scored.
"""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import hashlib
import csv
import io
import json
import re
import threading
import time
from pathlib import Path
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
STATUS_EMPTY = "empty"  # stopped on its own but wrote no answer (e.g. only thinking)
STATUS_TIMEOUT = "timeout"
STATUS_ERROR = "error"
UNANSWERED_STATUSES = {STATUS_TRUNCATED, STATUS_EMPTY, STATUS_TIMEOUT, STATUS_ERROR}
TRUNCATED_FINISH_REASON = "length"
DATA_URL_SEPARATOR = ","
# Sampling settings litellm forwards as standard OpenAI parameters for a
# hosted vLLM model; any other one (top_k, min_p, repetition_penalty, ...) is
# a vLLM extension and travels in extra_body
OPENAI_SAMPLING_PARAMS = {"temperature", "top_p", "presence_penalty", "seed"}
CALL_COLUMNS = [
    "image_id", "record_id", "status", "answer", "in_flight",
    "started_seconds", "seconds",
    "finish_reason", "prompt_tokens", "completion_tokens", "error",
    "reply",
]
# "Answer: True" (LOTUS) / "ANSWER: TRUE\n---" (palimpzest); the last one
# counts. Without a label, a reply that is only TRUE/FALSE, possibly followed
# by palimpzest's "---" end marker ("TRUE\n---", its thinking-off reply)
ANSWER_PATTERN = re.compile(r"answer\s*:\s*\**\s*(true|false)\b", re.IGNORECASE)
BARE_ANSWERS = {"true", "false"}
END_MARKER_CHARS = " \t\r\n-*."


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
    answer: str = ""  # "true" / "false" as read from the reply, else ""
    # The reply's full answer text (not the model's hidden thinking), so any
    # system's decision can be replayed from the log with that system's own
    # reading rules if the system itself never writes its results
    reply: str = ""
    in_flight: int = 0  # calls running when this one was sent, itself included
    image_id: str | None = None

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

def read_answer(content: str | None) -> str:
    """The reply's final TRUE/FALSE, lower-cased, or "" if it has none"""
    if not content:
        return ""
    matches = ANSWER_PATTERN.findall(content)
    if matches:
        return matches[-1].lower()
    lines = [line for line in content.splitlines() if line.strip(END_MARKER_CHARS)]
    if not lines:
        return ""
    # an unlabelled verdict on the reply's last line ("...reasoning\n\nFALSE\n---")
    last = lines[-1].strip(END_MARKER_CHARS).lower()
    return last if last in BARE_ANSWERS else ""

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
    """Thread-safe list of the calls made while `tracking()` is active,
    each also appended to `live_path` as it finishes"""
    def __init__(
        self,
        images: pd.DataFrame,
        records: pd.DataFrame,
        sampling: dict[str, Any],
        request_timeout_seconds: float,
        live_path: Path,
    ):
        self.sampling = dict(sampling)
        self.request_timeout_seconds = request_timeout_seconds
        self.in_flight = 0
        self.max_in_flight = 0
        # A record shows up in a prompt verbatim (LOTUS) or JSON-escaped as
        # a string value (palimpzest)
        self.record_texts = {
            record_id: (text, json.dumps(text)[1:-1])
            for record_id, text in zip(
                records[RECORD_ID_COLUMN], records[RECORD_COLUMN]
            )
        }
        self.image_ids_by_pixels = image_ids_by_pixels(images)
        self.image_ids: dict[str, str | None] = {}  # image_key -> image_id
        self.calls: list[Call] = []
        self.lock = threading.Lock()
        self.live_file = open(live_path, "w", newline="")
        self.live_writer = csv.DictWriter(self.live_file, fieldnames=CALL_COLUMNS)
        self.live_writer.writeheader()
        self.live_file.flush()
        self.started = time.perf_counter()

    def identify(
        self, messages: list[dict]
    ) -> tuple[str | None, str | None, str | None]:
        """(image_key, record_id, image data URL) of the pair a request asks
        about; the URL only for an image not seen before"""
        text, image_urls = message_parts(messages)
        record_ids = [
            record_id
            for record_id, forms in self.record_texts.items()
            if any(form in text for form in forms)
        ]
        image_key, new_url = None, None
        if len(image_urls) == 1:
            image_key = hashlib.sha1(image_urls[0].encode()).hexdigest()
            with self.lock:
                if image_key not in self.image_ids:
                    self.image_ids[image_key] = None  # claimed, resolving
                    new_url = image_urls[0]
        record_id = record_ids[0] if len(record_ids) == 1 else None
        return image_key, record_id, new_url

    def resolve_image(self, image_key: str, url: str) -> None:
        """Matches an image, the first time it is sent, to its file by its
        decoded pixels (once per image)"""
        from PIL import Image

        data = base64.b64decode(url.split(DATA_URL_SEPARATOR, 1)[1])
        image_id = self.image_ids_by_pixels.get(
            pixel_hash(Image.open(io.BytesIO(data)))
        )
        with self.lock:
            self.image_ids[image_key] = image_id

    def wrap(self, completion):
        def tracked_completion(*args, **kwargs):
            kwargs = apply_sampling(kwargs, self.sampling)
            kwargs["timeout"] = self.request_timeout_seconds
            image_key, record_id, new_url = self.identify(
                kwargs.get("messages") or []
            )
            if new_url is not None:  # once per image, before its first call
                self.resolve_image(image_key, new_url)
            with self.lock:
                self.in_flight += 1
                in_flight = self.in_flight
                self.max_in_flight = max(self.max_in_flight, in_flight)
            started = time.perf_counter()
            call = Call(
                image_key=image_key,
                record_id=record_id,
                started_seconds=started - self.started,
                seconds=0.0,
                status=STATUS_OK,
                in_flight=in_flight,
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
                response = empty_response(kwargs.get("model"))
            else:
                call.seconds = time.perf_counter() - started
                choice = response.choices[0]
                call.finish_reason = choice.finish_reason
                usage = getattr(response, "usage", None)
                if usage is not None:
                    call.prompt_tokens = usage.prompt_tokens or 0
                    call.completion_tokens = usage.completion_tokens or 0
                if choice.finish_reason == TRUNCATED_FINISH_REASON:
                    call.status = STATUS_TRUNCATED
                elif choice.message.content is None:
                    call.status = STATUS_EMPTY
                else:
                    call.answer = read_answer(choice.message.content)
                if choice.message.content is None:
                    # LOTUS raises on None, failing its whole join; the pair
                    # is left unanswered instead (see UNANSWERED_STATUSES)
                    choice.message.content = ""
                call.reply = choice.message.content or ""
            self.append(call)
            return response

        return tracked_completion

    def append(self, call: Call) -> None:
        with self.lock:
            self.in_flight -= 1
            call.image_id = self.image_ids.get(call.image_key)
            self.calls.append(call)
            # an image still being matched by another thread's first call
            # (seconds, against minutes per call) is written by finish()
            if call.image_id is not None or call.image_key is None:
                self.write_live(call)

    def write_live(self, call: Call) -> None:
        self.live_writer.writerow(
            {column: getattr(call, column) for column in CALL_COLUMNS}
        )
        self.live_file.flush()

    def finish(self) -> None:
        """Writes any call whose image was still being matched when it
        finished, and closes the live file"""
        with self.lock:
            for call in self.calls:
                if call.image_id is None and call.image_key is not None:
                    call.image_id = self.image_ids.get(call.image_key)
                    self.write_live(call)
            self.live_file.close()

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
            "n_empty": statuses.count(STATUS_EMPTY),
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
            "max_in_flight_calls": self.max_in_flight,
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
    images: pd.DataFrame,
    records: pd.DataFrame,
    sampling: dict[str, Any],
    request_timeout_seconds: float,
    live_path: Path,
) -> Iterator[CallLog]:
    """Records every litellm.completion call made inside the block, applies
    `sampling` and the timeout to each, and appends each to `live_path` as
    it finishes"""
    log = CallLog(images, records, sampling, request_timeout_seconds, live_path)
    original = litellm.completion
    litellm.completion = log.wrap(original)
    try:
        yield log
    finally:
        litellm.completion = original
        log.finish()
