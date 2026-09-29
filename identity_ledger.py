"""P1-v1.1 source anchored identity IDs and append-only review decisions.

No name, similarity score, or candidate is an identity approval.  Callers must
retain the original events; ``materialize`` only computes the current view.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Iterable

CONTRACT_VERSION = "P1-v1.1"
ID_VERSION = "identity-v1"
STAGES = {"news_identity", "company_identity"}
SCOPES = {"enterprise", "third_party", "unresolved"}


def stable_id(prefix: str, *parts: object) -> str:
    """Hash a typed, versioned tuple; JSON separators prevent ambiguous joins."""
    if not prefix or any(part is None for part in parts):
        raise ValueError("ID 组成字段不可为空")
    payload = json.dumps([ID_VERSION, prefix, *parts], ensure_ascii=False,
                         separators=(",", ":"), sort_keys=True)
    return f"{prefix}:{hashlib.sha256(payload.encode('utf-8')).hexdigest()}"


def mention_id(mention: dict) -> str:
    """Independent of canonical_id, name, type and later identity decisions."""
    required = ("article_id", "raw_extraction_id", "endpoint_role", "occurrence_ordinal")
    if any(mention.get(key) is None for key in required):
        raise ValueError("mention 源锚不完整")
    start, end = mention.get("start"), mention.get("end")
    if (start is None) != (end is None):
        raise ValueError("mention 跨度必须同时为空或同时有值")
    if start is not None and (not isinstance(start, int) or not isinstance(end, int)
                              or start < 0 or end <= start):
        raise ValueError("mention 跨度无效")
    return stable_id("men", mention["article_id"], mention["raw_extraction_id"],
                     mention["endpoint_role"], mention["occurrence_ordinal"],
                     start if start is not None else "unresolved",
                     end if end is not None else "unresolved")


def seed_news_entity(mention: dict) -> str:
    return stable_id("newsent", mention["article_id"], mention["mention_id"])


def provisional_company_entity(news_entity_id: str, corp_observation_id: str) -> str:
    """A private candidate, never a cross-company merge or accepted identity."""
    return stable_id("companyent", corp_observation_id, news_entity_id)


def candidate_id(stage: str, left_id: str, right_id: str) -> str:
    if stage not in STAGES or left_id == right_id:
        raise ValueError("候选阶段或端点无效")
    return stable_id("idcand", stage, *sorted((left_id, right_id)))


def canonical_id(scope: str, company_entity_id: str | None = None,
                 corp_id: str | None = None,
                 external_identity_key: str | None = None,
                 observation_corp_id: str | None = None) -> str:
    if scope == "enterprise" and company_entity_id and corp_id and not external_identity_key:
        return stable_id("ent", "enterprise", corp_id, company_entity_id)
    if scope == "third_party" and company_entity_id and corp_id is None:
        # An approved external key is the only route to cross-observation sharing.
        if external_identity_key:
            return stable_id("ent", "external", external_identity_key)
        if observation_corp_id:
            return stable_id("ent", "third_party_private", observation_corp_id,
                             company_entity_id)
    raise ValueError("身份作用域与归属不一致")


def _approved_event(event: dict) -> bool:
    return bool(event.get("reviewer") and event.get("decision_id") and
                event.get("decided_at") and event.get("method") and
                event.get("status") == "active")


def materialize_external_registry(events: Iterable[dict]) -> dict[str, dict]:
    """Fold an append-only external-key registry without approving candidates.

    Registry values are opaque.  In particular, neither a normalized name nor
    an old formula-compatible ID is allowed to synthesize an approved key.
    """
    current: dict[str, dict] = {}
    decision_ids = set()
    for row in events:
        key = row.get("external_identity_key")
        did = row.get("decision_id")
        if not isinstance(key, str) or not key or not did or did in decision_ids:
            raise ValueError("外部身份注册事件缺键或决议 ID 重复")
        decision_ids.add(did)
        previous = current.get(key)
        if row.get("supersedes") != (previous.get("decision_id") if previous else None):
            raise ValueError(f"外部身份键事件链断裂: {key}")
        if row.get("review_status") not in {"approved", "revoked"}:
            raise ValueError("外部身份注册仅接受已审或撤销事件")
        if row["review_status"] == "revoked" and previous is None:
            raise ValueError("不能撤销从未批准的外部身份键")
        if not row.get("reviewer") or not row.get("decided_at") or not row.get("version"):
            raise ValueError("外部身份注册缺审核人与版本")
        for field in ("identity_kind", "normalized_name"):
            if not row.get(field):
                raise ValueError(f"外部身份注册缺 {field}")
        if not row.get("evidence_ids"):
            raise ValueError("外部身份注册缺证据")
        if row.get("legal_identifier") is None and not row.get("missing_reason"):
            raise ValueError("未明示注册标识须给 missing_reason")
        if previous:
            for field in ("identity_kind", "legal_identifier", "normalized_name"):
                if previous.get(field) != row.get(field):
                    raise ValueError("同一外部键不能重新指向不同主体")
        current[key] = dict(row)
    return current


def materialize(mentions: Iterable[dict], events: Iterable[dict], *, run_id: str,
                external_registry: dict[str, dict] | None = None) -> list[dict]:
    """Fold superseding events; revoke/split returns mentions to unresolved.

    An event's ``after`` is a complete identity state for one mention.  A split
    therefore consists of new reviewed per-mention states superseding the old
    merge decisions; historical decisions remain in the input ledger.
    """
    if not run_id:
        raise ValueError("身份派生代次缺 run_id")
    mention_rows: dict[str, dict] = {}
    for item in mentions:
        mid = item.get("mention_id") or mention_id(item)
        if mid in mention_rows:
            raise ValueError(f"重复 mention_id: {mid}")
        if item.get("mention_id") and mid != mention_id(item):
            raise ValueError(f"mention_id 与源锚不一致: {mid}")
        mention_rows[mid] = {**item, "mention_id": mid}
    by_target: dict[str, list[dict]] = defaultdict(list)
    seen_decisions: set[str] = set()
    for event in events:
        did = event.get("decision_id")
        if not did or did in seen_decisions:
            raise ValueError("decision_id 缺失或重复")
        seen_decisions.add(did)
        if event.get("stage") not in STAGES or event.get("target_kind") != "mention":
            raise ValueError("身份事件必须以 mention 为目标")
        mid = event.get("target_id")
        if mid not in mention_rows:
            raise ValueError(f"事件引用不存在的 mention: {mid}")
        by_target[mid].append(event)
    result = []
    for mid, mention in mention_rows.items():
        news_id = seed_news_entity(mention)
        state = {"mention_id": mid, "news_entity_id": news_id,
                 "company_entity_id": None, "canonical_id": None,
                 "scope": "unresolved", "corp_id": None,
                 "external_identity_key": None, "candidate_ids": [],
                 "evidence_ids": [], "decision_id": None, "merge_applied": False,
                 "run_id": run_id, "contract_version": CONTRACT_VERSION}
        previous: str | None = None
        for event in by_target[mid]:
            if not _approved_event(event):
                raise ValueError(f"身份事件未审或无有效时间: {event.get('decision_id')}")
            if event.get("supersedes") != previous:
                raise ValueError(f"身份事件链断裂: {event['decision_id']}")
            after = event.get("after") or {}
            required_after = {"canonical_id", "scope", "corp_id", "external_identity_key"}
            if not required_after <= after.keys():
                raise ValueError("身份事件 after 缺 v1.1 显式字段")
            if after.get("action") == "revoke":
                if any(after.get(field) is not None for field in required_after):
                    raise ValueError("撤销事件不能保留旧身份字段")
                state.update({"news_entity_id": news_id,
                              "company_entity_id": None, "canonical_id": None,
                              "scope": "unresolved", "corp_id": None,
                              "external_identity_key": None, "merge_applied": False})
            else:
                scope = after.get("scope")
                company_id = after.get("company_entity_id")
                corp = after.get("corp_id")
                key = after.get("external_identity_key")
                if scope not in SCOPES:
                    raise ValueError("身份作用域缺失或无效")
                if scope == "unresolved":
                    if company_id or corp or key or after.get("canonical_id"):
                        raise ValueError("未决身份不得带已决 ID")
                    state.update({"company_entity_id": None, "canonical_id": None,
                                  "scope": scope, "corp_id": None,
                                  "external_identity_key": None, "merge_applied": False})
                else:
                    if not isinstance(company_id, str) or not company_id.startswith("companyent:"):
                        raise ValueError("已决身份缺 companyent: 键")
                    if key:
                        registry_row = (external_registry or {}).get(key)
                        if not registry_row or registry_row.get("review_status") != "approved":
                            raise ValueError("外部身份键未在有效注册账批准")
                    expected = canonical_id(scope, company_id, corp, key,
                                            mention.get("corp_id"))
                    if after.get("canonical_id") not in (None, expected):
                        raise ValueError("canonical_id 不符合已审作用域键")
                    if scope == "enterprise" and corp != mention.get("corp_id"):
                        raise ValueError("企业身份不能跨观察公司")
                    state.update({"company_entity_id": company_id,
                                  "canonical_id": expected, "scope": scope,
                                  "corp_id": corp, "external_identity_key": key,
                                  "merge_applied": bool(after.get("merge_applied"))})
                if after.get("news_entity_id"):
                    if not str(after["news_entity_id"]).startswith("newsent:"):
                        raise ValueError("新闻身份必须使用 newsent: 键")
                    state["news_entity_id"] = after["news_entity_id"]
            state["merge_applied"] = bool(after.get("merge_applied")) or state["news_entity_id"] != news_id
            state.update({"candidate_ids": list(event.get("candidate_ids") or []),
                          "evidence_ids": list(event.get("evidence_ids") or []),
                          "decision_id": event["decision_id"]})
            previous = event["decision_id"]
        result.append(state)
    # Shared keys must resolve to exactly one ID; private IDs must not cross companies.
    keys: dict[str, str] = {}
    for row in result:
        key = row["external_identity_key"]
        if key:
            if row["scope"] != "third_party" or row["corp_id"] is not None:
                raise ValueError("外部身份键仅适用于第三方")
            if key in keys and keys[key] != row["canonical_id"]:
                raise ValueError("同一外部身份键映射多个实体")
            keys[key] = row["canonical_id"]
    return result


def append_decision_event(path: Path, event: dict, mentions: Iterable[dict],
                          *, external_registry: dict[str, dict] | None = None) -> None:
    """Validate the full chain, then append one UTF-8 JSONL event without rewrite."""
    path = Path(path)
    if path.exists():
        existing = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip()]
    else:
        existing = []
    materialize(list(mentions), [*existing, event], run_id="event-validation",
                external_registry=external_registry)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        if os.write(fd, payload) != len(payload):
            raise OSError("身份决议事件写入不完整")
        os.fsync(fd)
    finally:
        os.close(fd)


def append_external_identity_event(path: Path, event: dict) -> None:
    """Append one reviewed registry decision; never overwrite earlier events."""
    path = Path(path)
    existing = ([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                 if line.strip()] if path.exists() else [])
    materialize_external_registry([*existing, event])
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        if os.write(fd, payload) != len(payload):
            raise OSError("外部身份注册事件写入不完整")
        os.fsync(fd)
    finally:
        os.close(fd)


def migration_rows(legacy_entities: Iterable[dict], identity_decisions: Iterable[dict],
                   *, run_id: str) -> list[dict]:
    """Explicit old→new table; ambiguous split and pending rows are not guessed."""
    if not run_id:
        raise ValueError("迁移表缺 run_id")
    current = {row["mention_id"]: row for row in identity_decisions}
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in legacy_entities:
        old = row.get("legacy_canonical_id") or row.get("old_canonical_id")
        if not old:
            raise ValueError("迁移记录缺旧 ID")
        grouped[old].append(row)
    output = []
    for old, rows in sorted(grouped.items()):
        mids = sorted({row["mention_id"] for row in rows})
        targets = sorted({current[mid]["canonical_id"] for mid in mids
                          if mid in current and current[mid].get("canonical_id")})
        missing = [mid for mid in mids if mid not in current or not current[mid].get("canonical_id")]
        status = "pending" if missing else "split" if len(targets) > 1 else "mapped"
        output.append({"old_canonical_id": old,
                       "new_canonical_ids": targets, "mention_ids": mids,
                       "status": status, "unresolved_mention_ids": missing,
                       "run_id": run_id, "contract_version": CONTRACT_VERSION})
    return output


def write_migration_table(path: Path, rows: Iterable[dict]) -> None:
    """Write a derived migration table; caller chooses a new generation path."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"迁移表代次已存在: {path}")
    payload = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                      for row in rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")
