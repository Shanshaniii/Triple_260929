"""P2 source offsets. All offsets refer to the unmodified Python Unicode body."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from contracts.v1_2_identity import VERSION, sha256_text, stable_id as contract_id

BOUNDARY_VERSION = "p2-codepoint-boundary-v1"
ID_VERSION = VERSION
LEGACY_ID_VERSION = "p2-id-v1"
MENTION_ANCHOR_VERSION = "p2-mention-anchor-v5"
_END = set("。！？；!?;")
_IDS: dict[str, str] = {}


def stable_id(prefix: str, *parts: Any) -> str:
    """Read-only P2-v1 ID encoder, retained solely for migration."""
    payload = json.dumps([LEGACY_ID_VERSION, prefix, *parts], ensure_ascii=False,
                         separators=(",", ":"))
    result = f"{prefix}:{hashlib.sha256(payload.encode('utf-8')).hexdigest()}"
    prior = _IDS.setdefault(result, payload)
    if prior != payload:
        raise ValueError(f"ID collision: {result}")
    return result


def body_sha256(body: str) -> str:
    return sha256_text(body)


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
        "sentence_id": contract_id("sentence", article_id, BOUNDARY_VERSION, start, end),
        "article_id": article_id,
        "paragraph_index": paragraph_index,
        "sentence_index": sentence_index,
        "start": start,
        "end": end,
        "text": body[start:end],
        "boundary_version": BOUNDARY_VERSION,
    }


def exact_mention(body: str, sentences: list[dict], raw_triple_id: str,
                  article_id: str, raw_name: str, endpoint_role: str,
                  raw_endpoint_ordinal: int | None = None,
                  raw_type: str | None = None,
                  parsed_type: str | None = None,
                  *, sentence_id: str | None = None,
                  allowed_span: tuple[int, int] | None = None) -> dict:
    """Anchor only a unique literal occurrence within the supplied source scope.

    An unscoped repeated name stays unresolved even if an ordinal was supplied:
    a model's ordinal does not establish which source sentence produced it.
    Within a sentence/span, an explicit ordinal disambiguates repeated literals.
    """
    if endpoint_role not in {"head", "tail", "entity"}:
        raise ValueError("invalid endpoint_role")
    if not raw_triple_id.startswith("triple:"):
        raise ValueError("v1.2 mention requires raw_triple_id")
    if raw_endpoint_ordinal is not None and raw_endpoint_ordinal < 0:
        raise ValueError("negative occurrence_ordinal")
    scope_start, scope_end = 0, len(body)
    if allowed_span is not None:
        scope_start, scope_end = allowed_span
        if not (0 <= scope_start < scope_end <= len(body)):
            raise ValueError("allowed_span is outside source body")
    source_sentence = None
    if sentence_id is not None:
        source_sentence = next((s for s in sentences
                                if s["sentence_id"] == sentence_id
                                and s["article_id"] == article_id), None)
        if source_sentence is None:
            raise ValueError("sentence_id is not in this article")
        scope_start = max(scope_start, source_sentence["start"])
        scope_end = min(scope_end, source_sentence["end"])
    matches: list[tuple[int, int]] = []
    if raw_name and raw_name.strip() and scope_start < scope_end:
        search_from = scope_start
        while (found := body.find(raw_name, search_from, scope_end)) >= 0:
            match_end = found + len(raw_name)
            if any(s["article_id"] == article_id and s["start"] <= found
                   and match_end <= s["end"] for s in sentences):
                matches.append((found, match_end))
            search_from = found + 1  # allow overlapping literal occurrences
    scoped = sentence_id is not None or allowed_span is not None
    reason = None
    if not matches:
        reason = "no_exact_match_in_scope"
    elif not scoped and len(matches) > 1:
        reason = "ambiguous_without_source_scope"
    elif len(matches) > 1 and raw_endpoint_ordinal is None:
        reason = "ambiguous_within_source_scope"
    elif raw_endpoint_ordinal is not None and raw_endpoint_ordinal >= len(matches):
        reason = "occurrence_ordinal_out_of_scope"
    hit = None if reason else matches[raw_endpoint_ordinal or 0]
    start, end = hit if hit else (None, None)
    resolved_sentence_id = (next((s["sentence_id"] for s in sentences
                                  if s["article_id"] == article_id
                                  and s["start"] <= start and end <= s["end"]), None)
                            if hit else None)
    resolved_ordinal = (None if hit is None else
                        (raw_endpoint_ordinal if raw_endpoint_ordinal is not None else 0))
    mention_id = contract_id("mention", article_id, raw_triple_id, endpoint_role,
                             resolved_ordinal, start, end)
    return {
        "mention_id": mention_id, "raw_triple_id": raw_triple_id,
        "article_id": article_id, "sentence_id": resolved_sentence_id,
        "start": start, "end": end,
        "surface": body[start:end] if start is not None else None,
        "endpoint_role": endpoint_role, "occurrence_ordinal": resolved_ordinal,
        "raw_endpoint_ordinal": raw_endpoint_ordinal,
        "raw_name": raw_name, "raw_type": raw_type, "parsed_type": parsed_type,
        "final_type": None, "type_reason_code": "type_review_pending",
        "source_anchor_status": "exact" if start is not None else "unresolved",
        "source_anchor_reason": reason,
        "source_anchor_version": MENTION_ANCHOR_VERSION,
    }
