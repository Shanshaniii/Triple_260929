"""P2 source offsets. All offsets refer to the unmodified Python Unicode body."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

BOUNDARY_VERSION = "p2-codepoint-boundary-v1"
ID_VERSION = "p2-id-v1"
_END = set("。！？；!?;")
_IDS: dict[str, str] = {}


def stable_id(prefix: str, *parts: Any) -> str:
    """Typed SHA256 over a versioned, unambiguous UTF-8 serialization."""
    payload = json.dumps([ID_VERSION, prefix, *parts], ensure_ascii=False,
                         separators=(",", ":"))
    result = f"{prefix}:{hashlib.sha256(payload.encode('utf-8')).hexdigest()}"
    prior = _IDS.setdefault(result, payload)
    if prior != payload:
        raise ValueError(f"ID collision: {result}")
    return result


def body_sha256(body: str) -> str:
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def split_source_sentences(article_id: str, body: str) -> list[dict]:
    """Keep whitespace, emoji and newlines in source spans; never strip body."""
    if not body:
        return []
    records: list[dict] = []
    paragraph_index = 0
    sentence_index = 0
    start = 0
    i = 0
    while i < len(body):
        char = body[i]
        boundary = char in _END or char == "\n"
        if boundary:
            end = i + 1
            # CRLF is one paragraph boundary, with both codepoints in the span.
            if char == "\n" and i > start and body[i - 1] == "\r":
                pass
            if body[start:end].strip():
                records.append(_sentence(article_id, paragraph_index,
                                         sentence_index, start, end, body))
                sentence_index += 1
            start = end
            if char == "\n":
                paragraph_index += 1
                sentence_index = 0
        i += 1
    if start < len(body) and body[start:].strip():
        records.append(_sentence(article_id, paragraph_index, sentence_index,
                                 start, len(body), body))
    for index, row in enumerate(records):
        row["s_minus_1"] = records[index - 1]["sentence_id"] if index else None
        row["s_0"] = row["sentence_id"]
        row["s_plus_1"] = (records[index + 1]["sentence_id"]
                           if index + 1 < len(records) else None)
        assert body[row["start"]:row["end"]] == row["text"]
    return records


def _sentence(article_id: str, paragraph_index: int, sentence_index: int,
              start: int, end: int, body: str) -> dict:
    return {
        "sentence_id": stable_id("sent", article_id, BOUNDARY_VERSION, start, end),
        "article_id": article_id,
        "paragraph_index": paragraph_index,
        "sentence_index": sentence_index,
        "start": start,
        "end": end,
        "text": body[start:end],
        "boundary_version": BOUNDARY_VERSION,
    }


def exact_mention(body: str, sentences: list[dict], raw_extraction_id: str,
                  article_id: str, raw_name: str, endpoint_role: str,
                  occurrence_ordinal: int = 0,
                  raw_type: str | None = None,
                  parsed_type: str | None = None) -> dict:
    """Resolve an occurrence by ordinal. Missing text never gets an invented span."""
    if endpoint_role not in {"head", "tail", "entity"}:
        raise ValueError("invalid endpoint_role")
    if occurrence_ordinal < 0:
        raise ValueError("negative occurrence_ordinal")
    matches = list(re.finditer(re.escape(raw_name), body)) if raw_name else []
    hit = matches[occurrence_ordinal] if occurrence_ordinal < len(matches) else None
    start, end = (hit.start(), hit.end()) if hit else (None, None)
    sentence_id = next((s["sentence_id"] for s in sentences
                        if start is not None and s["start"] <= start
                        and end <= s["end"]), None)
    if start is not None and sentence_id is None:
        start = end = None
    mention_id = stable_id("men", article_id, start, end,
                           raw_extraction_id, endpoint_role, occurrence_ordinal)
    return {
        "mention_id": mention_id, "raw_extraction_id": raw_extraction_id,
        "article_id": article_id, "sentence_id": sentence_id,
        "start": start, "end": end,
        "surface": body[start:end] if start is not None else None,
        "endpoint_role": endpoint_role, "occurrence_ordinal": occurrence_ordinal,
        "raw_name": raw_name, "raw_type": raw_type, "parsed_type": parsed_type,
        "source_anchor_status": "exact" if start is not None else "unresolved",
    }
