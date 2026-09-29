"""Shared conservative checks for source grounding and article identity.

All rules here are deterministic. A doubtful match is sent to review instead of
being silently converted into a graph fact.
"""

from __future__ import annotations

import hashlib
import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

SENT_END = "。！？；"
SENT_RE = re.compile(r"(?<=[。！？；])")
NUMBER_RE = re.compile(r"(?<![A-Za-z])\d+(?:\.\d+)?\s*(?:%|％|万|亿|千|百|元|台|座|个|项|kW|MW|kWh|亩|平方米|平米)")
TRACKING_KEYS = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content"}
PLANNED_PREFIX = re.compile(r"(?:计划|拟|将|预计|有望|旨在).{0,3}$")
NEGATED_PREFIX = re.compile(r"(?:尚未|未能|未曾|并未|不再|取消|停止).{0,3}$")


def md5_id(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def stable_url(url: str) -> str:
    url = (url or "").strip()
    if not url:
        return ""
    parsed = urlsplit(url)
    query = urlencode(sorted((k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True)
                             if k.lower() not in TRACKING_KEYS))
    return urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(),
                       parsed.path.rstrip("/"), query, ""))


def article_key(url: str, body: str) -> str:
    """Exact-content dedup works across sources; changed text is a new version."""
    normalized_body = re.sub(r"\s+", "", body or "")
    return md5_id("BODY::" + normalized_body) if normalized_body else md5_id("URL::" + stable_url(url))


def split_paragraphs(body: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n|\n", body or "") if p.strip()]


def split_sentences(body: str) -> list[str]:
    return [s.strip() for p in split_paragraphs(body) for s in SENT_RE.split(p)
            if s and s.strip()]


def locate_evidence(fragment: str, body: str) -> str:
    """Return only a sentence that occurs literally in the source body."""
    fragment = (fragment or "").strip()
    if not fragment or fragment not in (body or ""):
        return ""
    for sentence in split_sentences(body):
        if fragment in sentence:
            return sentence
    return ""


def paragraph_for_evidence(evidence: str, body: str) -> int | None:
    for i, paragraph in enumerate(split_paragraphs(body)):
        if evidence and evidence in paragraph:
            return i
    return None


def predicate_in_evidence(pred_raw: str, evidence: str) -> bool:
    """Require at least one substantive literal phrase from a raw predicate."""
    pred = (pred_raw or "").strip()
    if not pred:
        return False
    pieces = [p.strip() for p in re.split(r"\.\.\.|…|·|/|[()（）]", pred) if p.strip()]
    substantive = [p for p in pieces if len(p) >= 2]
    if not substantive:
        return True  # one-character verbs require a human semantic judgment
    return any(p in evidence for p in substantive)


def relation_modality_reasons(pred_raw: str, evidence: str) -> list[str]:
    """Hold a proposed or negated action before it becomes a positive graph edge.

    Only the short clause immediately preceding the literal relation is checked.
    Wider temporal interpretation remains in the review queue.
    """
    if not pred_raw or pred_raw not in evidence:
        return []
    position = evidence.find(pred_raw)
    clause = re.split(r"[。！？；，,]", evidence[:position])[-1]
    prefix = clause[-10:]
    if NEGATED_PREFIX.search(prefix):
        return ["negated_relation"]
    if PLANNED_PREFIX.search(prefix):
        return ["planned_relation_not_realized"]
    return []


def edge_grounding_reasons(edge: dict, body: str) -> list[str]:
    evidence = (edge.get("evidence_full_sent") or "").strip()
    reasons = []
    if not evidence or evidence not in (body or ""):
        return ["evidence_not_in_source"]
    paragraph_idx = paragraph_for_evidence(evidence, body)
    if paragraph_idx is None:
        reasons.append("evidence_crosses_paragraph")
    elif not any(evidence in sentence for sentence in split_sentences(split_paragraphs(body)[paragraph_idx])):
        reasons.append("evidence_not_single_sentence")
    subject = (edge.get("subject_name") or "").strip()
    obj = (edge.get("object_name") or "").strip()
    if subject and subject not in evidence:
        reasons.append("subject_not_in_evidence_coreference_unresolved")
    if obj and obj not in evidence:
        reasons.append("object_not_in_evidence")
    if not predicate_in_evidence(edge.get("pred_raw") or "", evidence):
        reasons.append("predicate_not_in_evidence")
    if not subject or not obj or subject == obj:
        reasons.append("invalid_endpoints")
    if (edge.get("object_type") == "指标" and not edge.get("value") and
            not NUMBER_RE.search(evidence)):
        reasons.append("numeric_shell_without_value")
    value = str(edge.get("value") or "").strip()
    if value and value not in evidence:
        reasons.append("value_not_in_evidence")
    return reasons
