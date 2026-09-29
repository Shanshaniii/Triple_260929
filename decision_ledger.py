"""Append-only raw → parsed → reviewed → final semantic decisions.

One writer owns each JSONL file. Revisions append a superseding event; readers
replay the log and never edit earlier lines.
"""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from type_schema import validate_type

STEPS = ("raw", "parsed", "reviewed", "final")
STAGES = frozenset({"type", "predicate", "news_identity", "company_identity",
                    "concept", "technology_domain", "article_qualification",
                    "fact_status"})


@contextmanager
def _single_writer(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    try:
        fd = os.open(lock_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise RuntimeError(f"decision ledger already has a writer: {lock_path}") from exc
    try:
        os.write(fd, str(os.getpid()).encode("ascii"))
        yield
    finally:
        os.close(fd)
        lock_path.unlink()


def replay_decisions(events: Iterable[dict], *, strict: bool = True,
                     cutoff_seq: int | None = None) -> dict[tuple[str, str, str], dict]:
    """Validate append order and reconstruct current decisions at a cutoff.

    Strict mode is for formal runs. It rejects mixed run/contract generations,
    broken per-target predecessors, non-monotone sequence, and altered events.
    P1's compact synthetic fixture may use strict=False only in tests.
    """
    current: dict[tuple[str, str, str], dict] = {}
    seen_ids: set[str] = set()
    last_seq = 0
    generation = None
    for event in events:
        seq = event.get("ledger_seq")
        if cutoff_seq is not None and isinstance(seq, int) and seq > cutoff_seq:
            break
        if event.get("decision_id") in seen_ids:
            raise ValueError("duplicate decision_id during replay")
        seen_ids.add(event.get("decision_id"))
        key = (event.get("target_kind"), event.get("target_id"), event.get("stage"))
        prior = current.get(key)
        if strict:
            if not isinstance(seq, int) or isinstance(seq, bool) or seq != last_seq + 1:
                raise ValueError("ledger_seq gap or conflict")
            last_seq = seq
            target_seq = event.get("target_seq")
            expected = 1 if prior is None else prior["target_seq"] + 1
            if target_seq != expected:
                raise ValueError("target_seq gap or conflict")
            if event.get("supersedes") != (prior["decision_id"] if prior else None):
                raise ValueError("decision predecessor mismatch")
            if event.get("before") != (prior["after"] if prior else None):
                raise ValueError("decision before-state mismatch")
            step = (event.get("after") or {}).get("step")
            previous_step = (prior.get("after") or {}).get("step") if prior else None
            expected_step = {None: "raw", "raw": "parsed", "parsed": "reviewed",
                             "reviewed": "final", "final": "reviewed"}.get(previous_step)
            if step != expected_step:
                raise ValueError("decision stage transition mismatch")
            if event.get("status") != "active":
                raise ValueError("invalid effective decision status")
            try:
                if datetime.fromisoformat(event["decided_at"]).tzinfo is None:
                    raise ValueError("missing timezone")
            except (KeyError, TypeError) as exc:
                raise ValueError("invalid decision timestamp") from exc
            current_generation = (event.get("run_id"), event.get("contract_version"))
            if not all(current_generation):
                raise ValueError("formal decision requires run_id and contract_version")
            if generation is None:
                generation = current_generation
            elif current_generation != generation:
                raise ValueError("mixed decision generation")
            canonical = json.dumps({k: v for k, v in event.items() if k != "decision_id"},
                                   ensure_ascii=False, sort_keys=True,
                                   separators=(",", ":")).encode("utf-8")
            if event.get("decision_id") != "dec:" + hashlib.sha256(canonical).hexdigest():
                raise ValueError("decision content hash mismatch")
        current[key] = event
    return current


def read_events(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    events = []
    seen_ids = set()
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"blank ledger line {line_no}")
            event = json.loads(line)
            if event.get("decision_id") in seen_ids:
                raise ValueError(f"duplicate decision_id at line {line_no}")
            seen_ids.add(event.get("decision_id"))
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


def _append_transition_locked(path: str | Path, *, target_kind: str, target_id: str,
                      stage: str, step: str, value: Any, method: str,
                      rule_id: str, kb_version: str | None = None,
                      reviewer: str | None = None, candidate_ids: list[str] | None = None,
                      evidence_ids: list[str] | None = None,
                      reason_code: str | None = None,
                      decided_at: str | None = None,
                      run_id: str | None = None, contract_version: str | None = None,
                      source_event_key: str | None = None) -> dict:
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
    if bool(run_id) != bool(contract_version):
        raise ValueError("run_id and contract_version must be supplied together")
    if run_id:
        if not source_event_key:
            raise ValueError("formal append requires source_event_key")
        if events:
            replay_decisions(events, strict=True)
            if any((event.get("run_id"), event.get("contract_version")) !=
                   (run_id, contract_version) for event in events):
                raise ValueError("mixed decision generation")
    if source_event_key:
        matches = [event for event in events if
                   (event.get("target_kind"), event.get("target_id"),
                    event.get("stage"), event.get("after", {}).get("step"),
                    event.get("source_event_key")) ==
                   (target_kind, target_id, stage, step, source_event_key)]
        if matches:
            requested = {"after": {"step": step, "value": value},
                         "method": method, "rule_id": rule_id,
                         "kb_version": kb_version, "reviewer": reviewer,
                         "candidate_ids": list(candidate_ids or []),
                         "evidence_ids": list(evidence_ids or []),
                         "reason_code": reason_code, "run_id": run_id,
                         "contract_version": contract_version}
            if (len(matches) != 1 or
                    any(matches[0].get(key) != expected for key, expected in requested.items()) or
                    (decided_at is not None and matches[0].get("decided_at") != decided_at)):
                raise ValueError("conflicting idempotency key")
            return matches[0]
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
        "ledger_seq": max((e.get("ledger_seq", 0) for e in events), default=0) + 1,
        "target_seq": (prior.get("target_seq", 0) if prior else 0) + 1,
        "run_id": run_id, "contract_version": contract_version,
        "source_event_key": source_event_key,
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


def append_transition(path: str | Path, **kwargs: Any) -> dict:
    """Serialize one append; a competing writer fails instead of forking history."""
    path = Path(path)
    with _single_writer(path):
        return _append_transition_locked(path, **kwargs)


def current_value(events: Iterable[dict], target_kind: str, target_id: str,
                  stage: str) -> Any:
    event = latest_event(events, target_kind, target_id, stage)
    return event["after"]["value"] if event and event["after"]["step"] == "final" else None
