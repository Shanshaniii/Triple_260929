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

# These are review triggers within one explicitly anchored relation event. A
# ±80 character scan, a news title, or another clause is not an event label.
EVENT_CUES = (
    ("negated", re.compile(r"尚未|未能|未曾|并未|从未|没有|不再|无法|不能|未(?!来)|不(?!仅)(?=.{0,2}(?:实现|实施|获得|包含|构建|布局|部署|建设))")),
    ("predicted", re.compile(r"预计|预测|预期|有望|可能|可(?=.{0,2}(?:实现|达到|提升|增长|降低))")),
    ("planned", re.compile(r"计划|拟(?=.{0,4}(?:实施|实现|构建|布局|建设|部署|获得))|将|准备|打算|旨在|力争|争取|目标|(?:规划|设计)(?=.{0,4}(?:建设|部署|实施|布局|打造|构建|扩建))")),
)


def assess_relation_event(body: str, evidence: dict, event: dict,
                          pred_raw: str, head: dict, tail: dict) -> dict:
    """Screen one source-anchored event; return cues, never a fact approval.

    Spans use absolute Unicode code-point offsets in the decoded original
    body. The caller supplies an event scope rather than a word window.
    """
    reasons: list[str] = []
    event_span = event.get("event_span")
    pred_span = event.get("predicate_span")
    ev_start, ev_end = evidence.get("start"), evidence.get("end")

    def valid(span: object) -> bool:
        return (isinstance(span, list) and len(span) == 2 and
                all(isinstance(x, int) and not isinstance(x, bool) for x in span) and
                isinstance(ev_start, int) and isinstance(ev_end, int) and
                0 <= ev_start <= span[0] < span[1] <= ev_end <= len(body))

    if not valid(event_span):
        reasons.append("relation_event_span_unresolved")
    if not valid(pred_span) or (valid(pred_span) and body[pred_span[0]:pred_span[1]] != pred_raw):
        reasons.append("relation_predicate_span_unresolved")
    if valid(event_span) and valid(pred_span) and not (
            event_span[0] <= pred_span[0] < pred_span[1] <= event_span[1]):
        reasons.append("predicate_outside_event")
    if valid(event_span):
        for role, mention in (("head", head), ("tail", tail)):
            start, end = mention.get("start"), mention.get("end")
            if not (isinstance(start, int) and isinstance(end, int) and
                    event_span[0] <= start < end <= event_span[1]):
                reasons.append(f"{role}_outside_event")
    if reasons:
        return {"state": "unresolved", "cue_spans": [], "reason_codes": reasons}

    text = body[event_span[0]:event_span[1]]
    cues = [{"kind": kind, "span": [event_span[0] + match.start(),
                                     event_span[0] + match.end()],
             "surface": match.group()}
            for kind, regex in EVENT_CUES for match in regex.finditer(text)]
    kinds = {cue["kind"] for cue in cues}
    if len(kinds) > 1:
        return {"state": "conflicted", "cue_spans": cues,
                "reason_codes": ["event_modality_conflict"]}
    if kinds:
        kind = next(iter(kinds))
        return {"state": kind, "cue_spans": cues,
                "reason_codes": [f"event_{kind}_not_actual"]}
    return {"state": "actual_candidate", "cue_spans": [], "reason_codes": []}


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
