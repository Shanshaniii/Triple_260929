"""Append-only raw → parsed → reviewed → final semantic decisions.

One writer owns each JSONL file. Revisions append a superseding event; readers
replay the log and never edit earlier lines.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from type_schema import validate_type

STEPS = ("raw", "parsed", "reviewed", "final")
STAGES = frozenset({"type", "predicate", "news_identity", "company_identity",
                    "concept", "technology_domain", "article_qualification",
                    "fact_status"})


def read_events(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    events = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"blank ledger line {line_no}")
            event = json.loads(line)
            if event.get("decision_id") in {e["decision_id"] for e in events}:
                raise ValueError(f"duplicate decision_id at line {line_no}")
            events.append(event)
    return events


def latest_event(events: Iterable[dict], target_kind: str, target_id: str,
                 stage: str) -> dict | None:
    current = None
    for event in events:
        if (event.get("target_kind"), event.get("target_id"), event.get("stage")) == (
                target_kind, target_id, stage):
            current = event
    return current


def append_transition(path: str | Path, *, target_kind: str, target_id: str,
                      stage: str, step: str, value: Any, method: str,
                      rule_id: str, kb_version: str | None = None,
                      reviewer: str | None = None, candidate_ids: list[str] | None = None,
                      evidence_ids: list[str] | None = None,
                      reason_code: str | None = None,
                      decided_at: str | None = None) -> dict:
    """Append a decision with an exact predecessor check and immutable raw step."""
    if stage not in STAGES or step not in STEPS:
        raise ValueError("invalid semantic stage or step")
    if stage == "type" and step != "raw":
        validate_type(value)
        if value == "未知" and not reason_code:
            raise ValueError("unknown type decision requires reason_code")
    if stage == "fact_status" and step != "raw" and value not in {"accepted", "review", "noise"}:
        raise ValueError("invalid fact status")
    if stage == "predicate" and step == "final":
        if not kb_version or value not in (candidate_ids or []):
            raise ValueError("final predicate requires KB version and reviewed candidate")
    path = Path(path)
    events = read_events(path)
    prior = latest_event(events, target_kind, target_id, stage)
    previous_step = prior["after"]["step"] if prior else None
    expected = {None: "raw", "raw": "parsed", "parsed": "reviewed",
                "reviewed": "final", "final": "reviewed"}[previous_step]
    if step != expected:
        raise ValueError(f"expected {expected} after {previous_step}, got {step}")
    if step in {"reviewed", "final"} and (not reviewer or not evidence_ids):
        raise ValueError("reviewed/final decision requires reviewer and evidence")
    allowed_final = {"human_review", "fixture_only"}
    if stage == "predicate":
        allowed_final.add("approved_kb_rule")
    if stage == "fact_status":
        allowed_final.add("deterministic_rule")
    if step == "final" and method not in allowed_final:
        raise ValueError("final decision lacks an approved review method")
    if step == "raw" and method not in {"model_output", "source_import", "fixture_only"}:
        raise ValueError("raw step must name the immutable source")
    timestamp = decided_at or datetime.now().astimezone().isoformat()
    if datetime.fromisoformat(timestamp).tzinfo is None:
        raise ValueError("decided_at needs timezone")
    event = {
        "target_kind": target_kind, "target_id": target_id, "stage": stage,
        "before": prior["after"] if prior else None,
        "after": {"step": step, "value": value},
        "candidate_ids": list(candidate_ids or []),
        "evidence_ids": list(evidence_ids or []), "method": method,
        "rule_id": rule_id, "kb_version": kb_version, "reviewer": reviewer,
        "decided_at": timestamp, "status": "active",
        "supersedes": prior["decision_id"] if prior else None,
        "reason_code": reason_code,
    }
    canonical = json.dumps(event, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"))
    event["decision_id"] = "dec:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if any(e["decision_id"] == event["decision_id"] for e in events):
        raise ValueError("decision ID collision or duplicate event")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return event


def current_value(events: Iterable[dict], target_kind: str, target_id: str,
                  stage: str) -> Any:
    event = latest_event(events, target_kind, target_id, stage)
    return event["after"]["value"] if event and event["after"]["step"] == "final" else None
