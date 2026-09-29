"""P1-v1.2 normative ID encoding. Do not use for v1/v1.1 assets."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation

VERSION = "identity-v1.2"
CONTRACT = "P1-v1.2"
PREFIX = {
    "source_row": "src", "corp_observation": "obs", "article": "art",
    "sentence": "sent", "model_call": "call", "raw_response": "resp",
    "parse_attempt": "parse", "raw_triple": "triple", "mention": "men",
    "evidence": "ev", "fact_occurrence": "occ", "fact_observation": "fobs",
    "news_entity": "newsent", "company_entity": "companyent",
    "canonical_enterprise": "ent", "canonical_third_party": "ent",
    "canonical_unresolved": "ent", "canonical_fact": "cfact",
    "split_group": "split", "graph_edge": "gedge",
    "attribute_assertion": "attr", "source_event": "sourceevt",
    "decision": "dec", "external_key": "extkey", "predicate": "pred",
}


def _norm(value):
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, list) or isinstance(value, tuple):
        return [_norm(item) for item in value]
    if isinstance(value, dict):
        normalized = {_norm(key): _norm(item) for key, item in value.items()}
        if len(normalized) != len(value):
            raise ValueError("NFC key collision")
        return normalized
    if value is None or isinstance(value, (bool, int, float)):
        return value
    raise TypeError(f"unsupported ID value: {type(value).__name__}")


def canonical_bytes(value) -> bytes:
    return json.dumps(_norm(value), ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def stable_id(kind: str, *fields) -> str:
    if kind not in PREFIX:
        raise ValueError(f"unknown ID kind: {kind}")
    digest = hashlib.sha256(canonical_bytes([VERSION, kind, *fields])).hexdigest()
    return f"{PREFIX[kind]}:{digest}"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def utc_iso(value: str) -> str:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timestamp must have timezone")
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def source_event_key(event: dict) -> str:
    return stable_id("source_event", event["run_id"], event["contract_version"],
                     event["target_kind"], event["target_id"], event["stage"],
                     event["step"], event["origin_kind"], event["origin_ref"],
                     event["origin_action_ordinal"])


def decision_id(event: dict) -> str:
    return stable_id("decision", event["run_id"], event["contract_version"],
                     event["ledger_seq"], event["target_kind"], event["target_id"],
                     event["stage"], event["target_seq"], event["supersedes"],
                     event["source_event_key"], event["before"], event["after"],
                     sorted(event["candidate_ids"]), sorted(event["evidence_ids"]),
                     event["method"], event["rule_id"], event["kb_version"],
                     event["reviewer"], utc_iso(event["decided_at"]), event["status"],
                     event["reason_code"])


def request_fingerprint(event: dict) -> str:
    """Idempotence input; excludes server-generated sequence, time and predecessor."""
    return sha256_bytes(canonical_bytes([
        event["run_id"], event["contract_version"], event["target_kind"],
        event["target_id"], event["stage"], event["step"], event["origin_kind"],
        event["origin_ref"], event["origin_action_ordinal"], event["request_value"],
        sorted(event["candidate_ids"]), sorted(event["evidence_ids"]),
        event["method"], event["rule_id"], event["kb_version"],
        event["reviewer"], event["reason_code"],
    ]))


def append_decision_event(ledger: list[dict], request: dict) -> dict:
    """Append a decision, or return the existing event for an identical retry."""
    event = dict(request)
    if event["contract_version"] != CONTRACT:
        raise ValueError("decision contract mismatch")
    event["candidate_ids"] = sorted(event["candidate_ids"])
    event["evidence_ids"] = sorted(event["evidence_ids"])
    event["source_event_key"] = source_event_key(event)
    event["request_fingerprint"] = request_fingerprint(event)
    for prior in ledger:
        if prior["source_event_key"] == event["source_event_key"]:
            if prior["request_fingerprint"] != event["request_fingerprint"]:
                raise ValueError("conflicting retry on source event key")
            return prior
    same = [prior for prior in ledger if
            (prior["target_kind"], prior["target_id"], prior["stage"]) ==
            (event["target_kind"], event["target_id"], event["stage"])]
    event["ledger_seq"] = len(ledger) + 1
    event["target_seq"] = len(same) + 1
    event["supersedes"] = same[-1]["decision_id"] if same else None
    event["before"] = same[-1]["after"] if same else None
    event["decision_id"] = decision_id(event)
    ledger.append(event)
    return event


def canonical_fact_key(row: dict) -> str:
    if row.get("value") is not None and not isinstance(row["value"], str):
        raise TypeError("canonical numeric value must be a decimal string")
    if row.get("value") is not None:
        try:
            number = Decimal(row["value"])
        except InvalidOperation as exc:
            raise ValueError("invalid canonical decimal value") from exc
        normalized = "0" if number == 0 else format(number.normalize(), "f")
        if not number.is_finite() or row["value"] != normalized:
            raise ValueError("noncanonical decimal value")
    return stable_id("canonical_fact", row["head_canonical_id"], row["predicate_id"],
                     row["tail_canonical_id"], row["direction"], row.get("value_role"),
                     row.get("value"), row.get("unit"), row.get("comparison_kind"),
                     row.get("comparison_period"), row.get("measurement_period"),
                     row.get("event_time"), row["assertion_state"])


def split_group_key(row: dict) -> str:
    return stable_id("split_group", row["head_canonical_id"], row["predicate_id"],
                     row["tail_canonical_id"])
