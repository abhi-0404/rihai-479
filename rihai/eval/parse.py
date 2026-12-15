"""Robust JSON extraction from raw model text, validated as a ModelOutput.

The model is asked for one JSON object and nothing else, but real outputs carry <think> blocks
(Qwen3.5 thinks by default), code fences, prose before or after the object, or are cut off by the
token limit. `parse_model_output` returns `(ModelOutput | None, error_kind)`; the kind is None on
success. Anything that does not validate is an invalid output and is scored as wrong everywhere.

Error kinds:
  empty        nothing left after removing think blocks and whitespace
  no_json      no "{" in the text
  json_decode  the first "{" does not start a complete JSON value (truncated or malformed)
  not_object   the first JSON value is not an object (cannot happen from "{", kept for safety)
  schema       a JSON object, but not a valid ModelOutput (missing, extra or ill-typed field)

`parse_model_output_lenient` (product path only, never used for scoring) additionally sets aside
offences whose code is not BNS or IPC.
"""

from __future__ import annotations

import json
import re

from pydantic import ValidationError

from rihai.schema import Code, ModelOutput

EMPTY = "empty"
NO_JSON = "no_json"
JSON_DECODE = "json_decode"
NOT_OBJECT = "not_object"
SCHEMA = "schema"

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```(?:json|JSON)?\s*")
_DECODER = json.JSONDecoder()


def strip_think(text: str) -> str:
    """Remove <think>...</think> blocks.

    Also handles a lone closing tag (the chat template can put the opening tag in the prompt, so
    only "...</think>" shows up in the output: keep what follows the last one) and an unclosed
    opening tag (generation stopped inside the thought: nothing usable follows, drop the rest).
    """
    text = _THINK_BLOCK.sub("", text)
    lower = text.lower()
    close = lower.rfind("</think>")
    if close != -1:
        text = text[close + len("</think>") :]
        lower = text.lower()
    open_ = lower.find("<think>")
    if open_ != -1:
        text = text[:open_]
    return text


def strip_fences(text: str) -> str:
    """Drop markdown code-fence markers (```json and ```), keeping the content."""
    return _FENCE.sub("", text).replace("```", "")


def extract_json_object(text: str) -> tuple[dict | None, str | None]:
    """First complete JSON object in `text`: (object, None) or (None, error_kind)."""
    start = text.find("{")
    if start == -1:
        return None, NO_JSON
    try:
        value, _end = _DECODER.raw_decode(text, start)
    except json.JSONDecodeError:
        return None, JSON_DECODE
    if not isinstance(value, dict):
        return None, NOT_OBJECT
    return value, None


def parse_model_output(raw: str | None) -> tuple[ModelOutput | None, str | None]:
    """Parse raw model text into a ModelOutput. Returns (output, None) or (None, error_kind)."""
    if raw is None:
        return None, EMPTY
    text = strip_fences(strip_think(raw)).strip()
    if not text:
        return None, EMPTY
    obj, error = extract_json_object(text)
    if obj is None:
        return None, error
    try:
        return ModelOutput.model_validate(obj), None
    except ValidationError:
        return None, SCHEMA


def parse_model_output_lenient(
    raw: str | None,
) -> tuple[ModelOutput | None, str | None, list[dict]]:
    """Product-path parse: `(output, error_kind, set_aside_offences)`.

    Tries `parse_model_output` first. Only when that fails with `schema` and the object's
    "offences" list has entries whose "code" is not a valid Code (for example a state law written
    as "UP"), those entries are removed and the rest is validated. The removed entries come back
    as `set_aside_offences` so the caller can flag them; the engine cannot look them up. Nothing
    else is ever set aside. If the rest still fails, the strict result is returned with an empty
    list. The benchmark scoring uses `parse_model_output`, which stays strict.
    """
    output, error = parse_model_output(raw)
    if error != SCHEMA:
        return output, error, []
    text = strip_fences(strip_think(raw or "")).strip()
    obj, _ = extract_json_object(text)
    offences = obj.get("offences") if obj is not None else None
    if not isinstance(offences, list):
        return None, error, []
    valid = {c.value for c in Code}
    kept, aside = [], []
    for entry in offences:
        if isinstance(entry, dict) and "code" in entry and not _is_valid_code(entry["code"], valid):
            aside.append(entry)
        else:
            kept.append(entry)
    if not aside:
        return None, error, []
    try:
        return ModelOutput.model_validate({**obj, "offences": kept}), None, aside
    except ValidationError:
        return None, error, []


def _is_valid_code(value: object, valid: set[str]) -> bool:
    return isinstance(value, str) and value in valid
