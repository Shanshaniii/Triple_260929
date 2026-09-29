"""Append-only raw → parsed → reviewed → final semantic decisions.

One writer owns each JSONL file. Revisions append a superseding event; readers
replay the log and never edit earlier lines.
"""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from contracts.v1_2_identity import (CONTRACT as V12_CONTRACT,
                                     append_decision_event as append_v12_event,
                                     decision_id as v12_decision_id,
                                     request_fingerprint as v12_request_fingerprint,
                                     source_event_key as v12_source_event_key)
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
    events = list(events)
    if strict and not events and cutoff_seq is not None:
        raise ValueError("decision cutoff not in ledger")
    if strict and events and events[0].get("contract_version") == V12_CONTRACT:
        return _replay_v12(events, cutoff_seq=cutoff_seq)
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


def _replay_v12(events: list[dict], *, cutoff_seq: int | None) -> dict[tuple[str, str, str], dict]:
    """Replay one P1-v1.2 run partition using its normative identity vectors."""
    if cutoff_seq is not None and (type(cutoff_seq) is not int or cutoff_seq < 1 or
                                   cutoff_seq > len(events)):
        raise ValueError("decision cutoff not in ledger")
    current: dict[tuple[str, str, str], dict] = {}
    snapshot: dict[tuple[str, str, str], dict] | None = None
    seen_ids: set[str] = set()
    seen_keys: dict[str, str] = {}
    generation = None
    for index, event in enumerate(events, 1):
        run = event.get("run_id")
        version = event.get("contract_version")
        if not run or version != V12_CONTRACT:
            raise ValueError("cross-generation decision")
        if generation is None:
            generation = (run, version)
        elif generation != (run, version):
            raise ValueError("cross-generation decision")
        if type(event.get("ledger_seq")) is not int or event["ledger_seq"] != index:
            raise ValueError("ledger sequence gap")
        key = (event.get("target_kind"), event.get("target_id"), event.get("stage"))
        if not all(key):
            raise ValueError("decision target incomplete")
        prior = current.get(key)
        if event.get("target_seq") != (prior["target_seq"] + 1 if prior else 1):
            raise ValueError("target sequence gap")
        if event.get("supersedes") != (prior["decision_id"] if prior else None):
            raise ValueError("decision predecessor mismatch")
        if event.get("before") != (prior["after"] if prior else None):
            raise ValueError("decision before-state mismatch")
        if not isinstance(event.get("after"), dict) or event.get("request_value") != event["after"]:
            raise ValueError("decision after/request mismatch")
        if event.get("status") != "active":
            raise ValueError("decision status invalid")
        try:
            expected_key = v12_source_event_key(event)
            expected_request = v12_request_fingerprint(event)
            expected_id = v12_decision_id(event)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("decision identity fields invalid") from exc
        if event.get("source_event_key") != expected_key or event.get("request_fingerprint") != expected_request:
            raise ValueError("decision source/request fingerprint mismatch")
        if expected_key in seen_keys:
            raise ValueError("duplicate source event key in ledger")
        seen_keys[expected_key] = expected_request
        if event.get("decision_id") != expected_id or expected_id in seen_ids:
            raise ValueError("decision ID mismatch or duplicate")
        seen_ids.add(expected_id)
        current[key] = event
        if cutoff_seq == index:
            snapshot = dict(current)
    return snapshot if snapshot is not None else current


def append_decision_request(path: str | Path, request: dict) -> dict:
    """Append one normative v1.2 event; retries return the original event."""
    path = Path(path)
    with _single_writer(path):
        events = read_events(path)
        if request.get("contract_version") != V12_CONTRACT or not request.get("run_id"):
            raise ValueError("P1-v1.2 request requires run_id and contract_version")
        if events:
            _replay_v12(events, cutoff_seq=None)
            if events[0]["run_id"] != request["run_id"]:
                raise ValueError("cross-generation decision append")
            if request.get("step") in STEPS and request.get("stage") in STAGES:
                prior = latest_event(events, request["target_kind"], request["target_id"],
                                     request["stage"])
                previous_step = (prior or {}).get("after", {}).get("step")
                expected_step = {None: "raw", "raw": "parsed", "parsed": "reviewed",
                                 "reviewed": "final", "final": "reviewed"}.get(previous_step)
                # An identical retry may refer to an earlier event; the P1
                # identity helper checks that fingerprint before appending.
                if request["step"] != expected_step and not any(
                        event["source_event_key"] == v12_source_event_key(request)
                        for event in events):
                    raise ValueError("P3 semantic stage transition mismatch")
        elif request.get("step") in STEPS and request.get("step") != "raw":
            raise ValueError("P3 semantic chain must begin with raw")
        previous_count = len(events)
        result = append_v12_event(events, request)
        if len(events) == previous_count:
            return result
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return result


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
    """P3 transition adapter; v1.2 events use normative P1 identities."""
    path = Path(path)
    if kwargs.get("contract_version") == V12_CONTRACT:
        stage, step = kwargs.get("stage"), kwargs.get("step")
        value = kwargs.get("value")
        if stage not in STAGES or step not in STEPS:
            raise ValueError("invalid semantic stage or step")
        if stage == "type" and step != "raw":
            validate_type(value)
            if value == "未知" and not kwargs.get("reason_code"):
                raise ValueError("unknown type decision requires reason_code")
        if stage == "fact_status" and step != "raw" and value not in {"accepted", "review", "noise"}:
            raise ValueError("invalid fact status")
        if stage == "predicate" and step == "final" and (
                not kwargs.get("kb_version") or value not in (kwargs.get("candidate_ids") or [])):
            raise ValueError("final predicate requires reviewed KB candidate")
        if step in {"reviewed", "final"} and (
                not kwargs.get("reviewer") or not kwargs.get("evidence_ids")):
            raise ValueError("reviewed/final decision requires reviewer and evidence")
        if step == "final":
            allowed = {"human_review", "fixture_only"}
            if stage == "predicate":
                allowed.add("approved_kb_rule")
            if stage == "fact_status":
                allowed.add("deterministic_rule")
            if kwargs.get("method") not in allowed:
                raise ValueError("final decision lacks approved method")
        origin = (kwargs.get("origin_kind"), kwargs.get("origin_ref"),
                  kwargs.get("origin_action_ordinal"))
        if not origin[0] or not origin[1] or type(origin[2]) is not int or origin[2] < 1:
            raise ValueError("v1.2 transition requires stable origin tuple")
        after = {"step": step, "value": value}
        request = {
            "run_id": kwargs.get("run_id"), "contract_version": V12_CONTRACT,
            "target_kind": kwargs.get("target_kind"), "target_id": kwargs.get("target_id"),
            "stage": stage, "step": step, "after": after,
            "request_value": after,
            "origin_kind": origin[0], "origin_ref": origin[1],
            "origin_action_ordinal": origin[2],
            "candidate_ids": list(kwargs.get("candidate_ids") or []),
            "evidence_ids": list(kwargs.get("evidence_ids") or []),
            "method": kwargs.get("method"), "rule_id": kwargs.get("rule_id"),
            "kb_version": kwargs.get("kb_version"), "reviewer": kwargs.get("reviewer"),
            "decided_at": kwargs.get("decided_at") or datetime.now(timezone.utc).isoformat(),
            "status": "active", "reason_code": kwargs.get("reason_code"),
        }
        expected_key = v12_source_event_key(request)
        if kwargs.get("source_event_key") not in {None, expected_key}:
            raise ValueError("source_event_key differs from v1.2 origin tuple")
        return append_decision_request(path, request)
    with _single_writer(path):
        return _append_transition_locked(path, **kwargs)


def current_value(events: Iterable[dict], target_kind: str, target_id: str,
                  stage: str) -> Any:
    event = latest_event(events, target_kind, target_id, stage)
    return event["after"]["value"] if event and event["after"]["step"] == "final" else None
