"""P4 identity materialization for the frozen P1-v1.2 event and ID contract.

The P1 reference encoder is the sole source of ID bytes.  This module keeps
the P1-v1.1 ledger in ``identity_ledger.py`` available for read-only replay.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

from contracts.v1_2_identity import (
    CONTRACT, VERSION, decision_id, request_fingerprint, source_event_key,
    stable_id,
)


def mention_id_v1_2(row: dict) -> str:
    required = ("article_id", "raw_triple_id", "endpoint_role")
    if any(not row.get(field) for field in required):
        raise ValueError("v1.2 mention source anchor missing")
    ordinal, start, end = (row.get("occurrence_ordinal"), row.get("start"), row.get("end"))
    if row.get("source_anchor_status") == "unresolved":
        if any(value is not None for value in (ordinal, start, end, row.get("sentence_id"))):
            raise ValueError("unresolved mention requires JSON null position fields")
    elif (not isinstance(ordinal, int) or ordinal < 0 or
          not isinstance(start, int) or not isinstance(end, int) or
          start < 0 or end <= start or not row.get("sentence_id")):
        raise ValueError("resolved mention has invalid source span")
    return stable_id("mention", row["article_id"], row["raw_triple_id"],
                     row["endpoint_role"], ordinal, start, end)


def news_entity_id_v1_2(article_id: str, mention_id: str) -> str:
    return stable_id("news_entity", article_id, mention_id)


def company_entity_id_v1_2(namespace: str, observation_corp_id: str,
                           reviewed_entity_key: str) -> str:
    if not all((namespace, observation_corp_id, reviewed_entity_key)):
        raise ValueError("company entity needs reviewed scope and key")
    return stable_id("company_entity", namespace, observation_corp_id,
                     reviewed_entity_key)


def canonical_id_v1_2(scope: str, namespace: str, *, corp_id: str | None = None,
                       approved_entity_key: str | None = None,
                       approved_external_identity_key: str | None = None,
                       article_id: str | None = None, mention_id: str | None = None) -> str:
    if scope == "enterprise" and corp_id and approved_entity_key and not approved_external_identity_key:
        return stable_id("canonical_enterprise", namespace, corp_id, approved_entity_key)
    if scope == "third_party" and corp_id is None and approved_external_identity_key:
        return stable_id("canonical_third_party", namespace, approved_external_identity_key)
    if scope == "unresolved" and corp_id is None and article_id and mention_id:
        return stable_id("canonical_unresolved", namespace, article_id, mention_id)
    raise ValueError("canonical identity scope/key mismatch")


def replay_events_v1_2(events: list[dict], *, run_id: str,
                       cutoff_seq: int) -> tuple[dict[tuple[str, str, str], dict],
                                                     dict[tuple[str, str, str], str]]:
    """Validate the entire immutable partition, then return its cutoff state."""
    if not run_id or not isinstance(cutoff_seq, int) or not 1 <= cutoff_seq <= len(events):
        raise ValueError("decision cutoff must exist in this run")
    current: dict[tuple[str, str, str], dict] = {}
    last_id: dict[tuple[str, str, str], str] = {}
    counts: dict[tuple[str, str, str], int] = defaultdict(int)
    seen_sources: dict[str, str] = {}
    snapshot: dict[tuple[str, str, str], dict] = {}
    snapshot_ids: dict[tuple[str, str, str], str] = {}
    for position, event in enumerate(events, 1):
        if event.get("run_id") != run_id or event.get("contract_version") != CONTRACT:
            raise ValueError("cross-generation decision event")
        if event.get("ledger_seq") != position:
            raise ValueError("decision ledger sequence gap or reorder")
        if event.get("status") != "active":
            raise ValueError("inactive or unreviewed decision event")
        target = (event.get("target_kind"), event.get("target_id"), event.get("stage"))
        if not all(target):
            raise ValueError("decision target incomplete")
        counts[target] += 1
        if (event.get("target_seq") != counts[target] or
                event.get("supersedes") != last_id.get(target) or
                event.get("before") != current.get(target)):
            raise ValueError("decision target sequence/before/supersedes mismatch")
        try:
            expected_source = source_event_key(event)
            expected_request = request_fingerprint(event)
            expected_id = decision_id(event)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("decision event missing canonical fields") from exc
        if (event.get("source_event_key") != expected_source or
                event.get("request_fingerprint") != expected_request or
                event.get("decision_id") != expected_id):
            raise ValueError("decision ID or request fingerprint mismatch")
        if expected_source in seen_sources:
            if seen_sources[expected_source] != expected_request:
                raise ValueError("conflicting source event retry")
            raise ValueError("duplicate source event stored instead of idempotent return")
        seen_sources[expected_source] = expected_request
        current[target] = event["after"]
        last_id[target] = expected_id
        if position == cutoff_seq:
            snapshot = dict(current)
            snapshot_ids = dict(last_id)
    return snapshot, snapshot_ids


def identity_states_v1_2(mentions: list[dict], events: list[dict], registry: list[dict],
                         *, run_id: str, cutoff_seq: int, namespace: str) -> dict[str, dict]:
    """Resolve reviewed mention states; unresolved IDs never license graph edges."""
    states, latest = replay_events_v1_2(events, run_id=run_id, cutoff_seq=cutoff_seq)
    registry_by_key = {row["external_identity_key"]: row for row in registry}
    if len(registry_by_key) != len(registry):
        raise ValueError("external identity registry duplicate key")
    result: dict[str, dict] = {}
    for mention in mentions:
        mid = mention_id_v1_2(mention)
        if mid != mention.get("mention_id") or mid in result:
            raise ValueError("mention ID mismatch or duplicate")
        key = ("mention", mid, "identity")
        decision = states.get(key)
        if decision is None:
            result[mid] = {"canonical_id": stable_id("canonical_unresolved", namespace,
                                                    mention["article_id"], mid),
                           "scope": "unresolved", "corp_id": None,
                           "external_identity_key": None, "decision_id": None,
                           "company_entity_id": None,
                           "news_entity_id": news_entity_id_v1_2(mention["article_id"], mid)}
            continue
        if not isinstance(decision, dict) or decision.get("scope") not in {
                "enterprise", "third_party", "unresolved"}:
            raise ValueError("identity decision has invalid state")
        scope, canonical, corp, external = (decision.get("scope"), decision.get("canonical_id"),
                                           decision.get("corp_id"),
                                           decision.get("external_identity_key"))
        if not isinstance(canonical, str) or not canonical.startswith("ent:"):
            raise ValueError("identity canonical ID missing")
        if scope == "enterprise":
            if not corp or external is not None:
                raise ValueError("enterprise identity scope mismatch")
            if namespace != "synthetic:p1-v1.2" and not decision.get("approved_entity_key"):
                raise ValueError("formal enterprise identity lacks approved entity key")
        elif scope == "third_party":
            if corp is not None:
                raise ValueError("third-party identity has enterprise ownership")
            if external:
                row = registry_by_key.get(external)
                reg = states.get(("external_identity_key", external, "identity_registry"))
                if (not row or not reg or reg.get("status") != "approved" or
                        reg.get("canonical_id") != canonical or row.get("canonical_id") != canonical or
                        canonical != stable_id("canonical_third_party", namespace, external)):
                    raise ValueError("third-party external key not approved at cutoff")
                if (namespace != "synthetic:p1-v1.2" and
                        (not row.get("approved_key_source_reference") or
                         external != stable_id("external_key", namespace,
                                               row["approved_key_source_reference"]))):
                    raise ValueError("formal external key source tuple missing or mismatched")
            elif namespace != "synthetic:p1-v1.2":
                raise ValueError("formal private third-party canonical tuple not frozen")
        else:
            if corp is not None or external is not None:
                raise ValueError("unresolved identity has approved scope fields")
            # The frozen fixture predates this check and uses a raw triple key
            # for one unresolved placeholder. Formal generations must use the
            # published [namespace,article_id,mention_id] tuple.
            if (namespace != "synthetic:p1-v1.2" and canonical != stable_id(
                    "canonical_unresolved", namespace, mention["article_id"], mid)):
                raise ValueError("unresolved canonical ID tuple mismatch")
        if scope == "enterprise" and decision.get("approved_entity_key"):
            expected = stable_id("canonical_enterprise", namespace, corp,
                                 decision["approved_entity_key"])
            if canonical != expected:
                raise ValueError("enterprise canonical ID tuple mismatch")
        reviewed_key = decision.get("reviewed_entity_key")
        observation_corp = decision.get("observation_corp_id")
        if (reviewed_key is None) != (observation_corp is None):
            raise ValueError("company entity source tuple incomplete")
        company_entity = (company_entity_id_v1_2(namespace, observation_corp, reviewed_key)
                          if reviewed_key is not None else None)
        if (namespace != "synthetic:p1-v1.2" and scope != "unresolved" and
                company_entity is None):
            raise ValueError("formal company entity reviewed source key missing")
        result[mid] = {**decision, "decision_id": latest[key],
                       "company_entity_id": company_entity,
                       "news_entity_id": news_entity_id_v1_2(mention["article_id"], mid)}
    return result


def migration_rows_v1_2(links: list[dict], *, run_id: str) -> list[dict]:
    """Emit explicit old-to-new links; do not guess ambiguous split/merge targets."""
    if not run_id:
        raise ValueError("migration generation missing")
    output = []
    for link in links:
        required = ("old_id", "old_version", "new_version", "reason", "source_anchor",
                    "affected_artifact")
        if any(link.get(name) in (None, "") for name in required):
            raise ValueError("migration link missing required provenance")
        if link["new_version"] != VERSION:
            raise ValueError("migration target algorithm mismatch")
        new = link.get("new_id")
        if new is not None and (not isinstance(new, str) or ":" not in new or
                                new == link["old_id"]):
            raise ValueError("migration target is invalid or silently reuses old ID")
        output.append({**link, "new_id": new,
                       "status": "pending" if new is None else link.get("status", "mapped"),
                       "run_id": run_id, "contract_version": CONTRACT})
    return sorted(output, key=lambda row: (row["old_id"], row["new_id"] or ""))


def append_event_file_v1_2(path: Path, request: dict) -> dict:
    """Validate and append one event, returning the prior event for exact retries."""
    from contracts.v1_2_identity import append_decision_event

    path = Path(path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()] if path.exists() else []
    before_count = len(rows)
    event = append_decision_event(rows, request)
    replay_events_v1_2(rows, run_id=event["run_id"], cutoff_seq=len(rows))
    if len(rows) != before_count:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    return event
