"""Versioned predicate KB validation and safe loading.

B01 suggestions may be inspected with validate_candidate, but cannot be loaded
as publishable entries until their endpoint types and approval are corrected.
"""

from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from type_schema import TYPE_SET, validate_type

REQUIRED = frozenset({
    "predicate_id", "canonical_name", "definition", "upper_class",
    "allowed_head_types", "allowed_tail_types", "direction",
    "positive_examples", "negative_examples", "allowed_expressions",
    "exclusion_context", "modality_policy", "industry_scope",
    "review_status", "version",
})
UPPER_CLASSES = frozenset({
    "部署采用", "技术应用", "集成融合", "赋能支撑", "管理运维",
    "数据生成", "成效产出", "合作协同", "背景属性",
})
DIRECTIONS = frozenset({"head_to_tail", "tail_to_head", "symmetric"})
NUMERIC_VALUE_ROLES = frozenset({"level", "count", "share", "change_amount",
                                 "growth_rate", "yoy_growth_rate", "mom_growth_rate",
                                 "range", "target", "forecast"})
PRED_ID = re.compile(r"pred:[0-9a-f]{64}\Z")
DEC_ID = re.compile(r"dec:[0-9a-f]{64}\Z")


def kb_digest(data: Mapping[str, Any]) -> str:
    """SHA256 of all publication metadata and entries except the digest field."""
    payload = {key: value for key, value in data.items() if key != "sha256"}
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _nonempty(value: Any, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be nonempty text")


def validate_candidate(entry: Mapping[str, Any], *, fixture_only: bool = False) -> dict:
    """Validate one schema entry; this does not approve or publish it."""
    missing = REQUIRED - entry.keys()
    if missing:
        raise ValueError(f"predicate KB missing fields: {sorted(missing)}")
    item = dict(entry)
    for field in ("predicate_id", "canonical_name", "definition", "version"):
        _nonempty(item[field], field)
    if not PRED_ID.fullmatch(item["predicate_id"]):
        raise ValueError("predicate_id must be pred:sha256")
    if item["upper_class"] not in UPPER_CLASSES:
        raise ValueError(f"unapproved upper class: {item['upper_class']!r}")
    if item["direction"] not in DIRECTIONS:
        raise ValueError(f"invalid direction: {item['direction']!r}")
    for field in ("allowed_head_types", "allowed_tail_types"):
        values = item[field]
        if not isinstance(values, list) or not values:
            raise ValueError(f"{field} must be a nonempty list")
        for value in values:
            validate_type(value)
    for field in ("positive_examples", "negative_examples", "allowed_expressions"):
        if not isinstance(item[field], list) or not item[field]:
            raise ValueError(f"{field} requires examples/expressions")
    if not isinstance(item["exclusion_context"], list):
        raise ValueError("exclusion_context must be a list")
    numeric_roles = item.get("allowed_numeric_roles", [])
    if not isinstance(numeric_roles, list) or any(role not in NUMERIC_VALUE_ROLES for role in numeric_roles):
        raise ValueError("allowed_numeric_roles must use the closed value-role set")
    if item["review_status"] == "approved":
        _nonempty(item.get("decision_id"), "decision_id")
        if not DEC_ID.fullmatch(item["decision_id"]):
            raise ValueError("approved entry decision_id must be dec:sha256")
    elif item["review_status"] == "fixture_approved" and fixture_only:
        pass
    elif item["review_status"] not in {"pending", "rejected", "fixture_approved"}:
        raise ValueError("invalid review_status")
    return item


def stage_legacy_candidate(entry: Mapping[str, Any],
                           proposed_type_map: Mapping[str, str] | None = None) -> dict:
    """Preserve a B01-style proposal for review without publishing a KB row.

    Proposed mappings are suggestions. They do not change the raw candidate,
    create a predicate ID, or confer semantic approval (including PC-008).
    """
    proposal = dict(proposed_type_map or {})
    for target in proposal.values():
        validate_type(target)
    raw = deepcopy(dict(entry))
    heads = list(raw.get("allowed_head_types") or [])
    tails = list(raw.get("allowed_tail_types") or [])
    illegal_head = [value for value in heads if value not in TYPE_SET]
    illegal_tail = [value for value in tails if value not in TYPE_SET]
    return {
        "candidate_id": raw.get("candidate_id"), "raw_candidate": raw,
        "illegal_head_types": illegal_head, "illegal_tail_types": illegal_tail,
        "proposed_type_map": proposal,
        "parsed_head_type_candidates": [value if value in TYPE_SET else proposal.get(value)
                                        for value in heads],
        "parsed_tail_type_candidates": [value if value in TYPE_SET else proposal.get(value)
                                        for value in tails],
        "review_status": "pending", "publication_eligible": False,
    }


@dataclass(frozen=True)
class PredicateKB:
    version: str
    sha256: str
    entries: tuple[dict, ...]
    fixture_only: bool = False

    def approved(self, predicate_id: str) -> dict | None:
        for entry in self.entries:
            if entry["predicate_id"] == predicate_id:
                if entry["review_status"] == "approved":
                    return entry
                if self.fixture_only and entry["review_status"] == "fixture_approved":
                    return entry
        return None

    def candidates(self, raw: str) -> list[dict]:
        # Exact wording only; even an approved entry is still only a candidate.
        return [e for e in self.entries if raw in e["allowed_expressions"]]


def load_predicate_kb(source: str | Path | Mapping[str, Any], *,
                      allow_fixture: bool = False) -> PredicateKB:
    if isinstance(source, (str, Path)):
        data = json.loads(Path(source).read_text(encoding="utf-8"))
    else:
        data = dict(source)
    if not isinstance(data, dict) or not isinstance(data.get("predicates"), list):
        raise ValueError("KB requires an object with predicates list")
    version = data.get("version")
    _nonempty(version, "version")
    fixture = data.get("fixture_only") is True
    if fixture and not allow_fixture:
        raise ValueError("fixture_only KB cannot enter formal publication")
    entries = tuple(validate_candidate(e, fixture_only=fixture) for e in data["predicates"])
    ids = [e["predicate_id"] for e in entries]
    names = [e["canonical_name"] for e in entries]
    if len(set(ids)) != len(ids) or len(set(names)) != len(names):
        raise ValueError("duplicate predicate id or canonical name")
    if any(e["version"] != version for e in entries):
        raise ValueError("entry version differs from KB version")
    if not fixture and any(e["review_status"] == "fixture_approved" for e in entries):
        raise ValueError("fixture approval in formal KB")
    if not fixture and any(e["review_status"] == "approved" for e in entries):
        _nonempty(data.get("publication_decision_id"), "publication_decision_id")
        if not DEC_ID.fullmatch(data["publication_decision_id"]):
            raise ValueError("publication_decision_id must be dec:sha256")
        if not isinstance(data.get("migration_impact"), dict):
            raise ValueError("formal KB publication requires migration_impact")
        _nonempty(data.get("sha256"), "sha256")
    digest = kb_digest(data)
    if data.get("sha256") and data["sha256"] != digest:
        raise ValueError("KB digest mismatch")
    return PredicateKB(version, digest, entries, fixture)
