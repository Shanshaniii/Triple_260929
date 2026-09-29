#!/usr/bin/env python3
"""L1 lexical normalization and L2 candidate recall; L3 decisions require review.

The optional vector input maps entity IDs to precomputed name+context vectors.
No candidate is merged automatically: type, company and context are necessary
checks, and a similarity score alone is never a merge decision.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

from identity_ledger import candidate_id, seed_news_entity, provisional_company_entity

ABBREVIATIONS = {"ai": "人工智能", "iot": "物联网", "mes": "制造执行系统"}
THIRD_PARTY_MARKERS = ("有限公司", "股份", "集团", "政府", "协会", "大学", "学院")
FUNCTION_WORDS = set("的是为了和与及在对从")


def generate_identity_candidates(mentions: list[dict], *, stage: str,
                                 corp_id: str | None = None) -> list[dict]:
    """Source-anchored recall for one article or one observation scope.

    Identical names are only a recall signal.  No candidate has a canonical ID,
    external key, or merge decision.  Cross-company third parties need separate
    reviewed external identity events.
    """
    if stage not in {"news_identity", "company_identity"}:
        raise ValueError("未知身份候选阶段")
    if stage == "company_identity" and not corp_id:
        raise ValueError("公司级候选需要观察作用域")
    seen_mentions = set()
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in mentions:
        mid = row.get("mention_id")
        if not mid or mid in seen_mentions:
            raise ValueError("候选输入 mention_id 缺失或重复")
        seen_mentions.add(mid)
        if row.get("source_anchor_status") != "exact":
            continue
        article = row.get("article_id")
        scope = article if stage == "news_identity" else row.get("corp_id")
        if stage == "company_identity" and scope != corp_id:
            continue
        typ = row.get("final_type") or row.get("parsed_type") or row.get("type")
        name = lexical_normalize(row.get("surface") or row.get("raw_name") or "", typ or "")
        if not article or not scope or not name or not typ:
            continue
        groups[(str(scope), str(typ), name)].append(row)
    output = []
    for (scope, typ, name), group in sorted(groups.items()):
        for i, left in enumerate(group):
            for right in group[i + 1:]:
                lid = seed_news_entity(left) if stage == "news_identity" else \
                    provisional_company_entity(seed_news_entity(left), corp_id)
                rid = seed_news_entity(right) if stage == "news_identity" else \
                    provisional_company_entity(seed_news_entity(right), corp_id)
                if lid == rid:
                    continue
                output.append({"candidate_id": candidate_id(stage, lid, rid),
                               "stage": stage, "scope_key": scope, "entity_type": typ,
                               "normalized_name": name, "left_id": lid, "right_id": rid,
                               "left_mention_id": left["mention_id"],
                               "right_mention_id": right["mention_id"],
                               "evidence_ids": sorted(set((left.get("evidence_ids") or []) +
                                                          (right.get("evidence_ids") or []))),
                               "decision": "pending", "merge_applied": False})
    return output


def lexical_normalize(name: str, entity_type: str = "") -> str:
    text = unicodedata.normalize("NFKC", name or "").strip()
    text = " ".join(text.split())
    if entity_type in {"技术", "概念", "系统"}:
        return ABBREVIATIONS.get(text.casefold(), text)
    return text


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("向量维度不一致或为空")
    norm_a = math.sqrt(sum(x*x for x in a))
    norm_b = math.sqrt(sum(x*x for x in b))
    if not norm_a or not norm_b:
        return 0.0
    return sum(x*y for x, y in zip(a, b)) / (norm_a * norm_b)


def short_candidate(long_name: str, short_name: str) -> bool:
    if not short_name or len(short_name) > 6 or short_name == long_name:
        return False
    if any(c in FUNCTION_WORDS for c in short_name):
        return False
    if any(marker in long_name or marker in short_name for marker in THIRD_PARTY_MARKERS):
        return False
    return short_name in long_name


def encode_entities(entities: list[dict], model_name: str) -> dict[str, list[float]]:
    """Generate L2 name+evidence embeddings from an explicit local/available model."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("L2 编码需要安装 sentence-transformers") from exc
    by_id: dict[str, dict] = {}
    evidence: dict[str, list[str]] = defaultdict(list)
    for ent in entities:
        eid = str(ent.get("canonical_id") or "")
        if not eid or ent.get("corp_id") is None or ent.get("is_third_party"):
            continue
        by_id[eid] = ent
        sentence = str(ent.get("evidence_full_sent") or "").strip()
        if sentence and sentence not in evidence[eid] and len(evidence[eid]) < 2:
            evidence[eid].append(sentence)
    ids = sorted(by_id)
    if not ids:
        return {}
    texts = [
        f"{by_id[eid].get('canonical_name', '')}；{by_id[eid].get('type', '')}；"
        + "；".join(evidence[eid]) for eid in ids
    ]
    model = SentenceTransformer(model_name)
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return {eid: vector.tolist() for eid, vector in zip(ids, vectors)}


def vector_neighbor_pairs(values: list[dict], vectors: dict[str, list[float]],
                          tau_c: float, top_k: int = 20) -> set[tuple[str, str]] | None:
    """Bound L2 recall to nearest neighbors instead of all vector pairs."""
    try:
        import numpy as np
        from sklearn.neighbors import NearestNeighbors
    except ImportError:
        return None
    pairs: set[tuple[str, str]] = set()
    by_type: dict[str, list[dict]] = defaultdict(list)
    for ent in values:
        if ent["canonical_id"] in vectors:
            by_type[str(ent.get("type") or "")].append(ent)
    for group in by_type.values():
        if len(group) < 2:
            continue
        ids = [ent["canonical_id"] for ent in group]
        matrix = np.asarray([vectors[eid] for eid in ids], dtype="float32")
        n = min(top_k + 1, len(ids))
        distances, indexes = NearestNeighbors(n_neighbors=n, metric="cosine").fit(
            matrix).kneighbors(matrix)
        for i, (row_distances, row_indexes) in enumerate(zip(distances, indexes)):
            for distance, j in zip(row_distances, row_indexes):
                if i != j and 1.0 - float(distance) >= tau_c:
                    pairs.add(tuple(sorted((ids[i], ids[j]))))
    return pairs


def generate_candidates(entities: list[dict], vectors: dict[str, list[float]] | None = None,
                        tau_c: float = 0.60) -> list[dict]:
    """Return candidate pairs only; never perform semantic merging."""
    vectors = vectors or {}
    groups: dict[str, dict[str, dict]] = defaultdict(dict)
    evidence_by_id: dict[str, list[str]] = defaultdict(list)
    for ent in entities:
        corp = ent.get("corp_id")
        if corp is None or ent.get("is_third_party"):
            continue
        eid = str(ent.get("canonical_id") or "")
        if eid:
            groups[str(corp)][eid] = ent
            evidence = str(ent.get("evidence_full_sent") or "").strip()
            if evidence and evidence not in evidence_by_id[eid] and len(evidence_by_id[eid]) < 3:
                evidence_by_id[eid].append(evidence)
    candidates = []
    for corp, by_id in groups.items():
        values = list(by_id.values())
        vector_pairs = vector_neighbor_pairs(values, vectors, tau_c) if vectors else None
        for i, left in enumerate(values):
            for right in values[i+1:]:
                if left.get("type") != right.get("type"):
                    continue
                typ = str(left.get("type") or "")
                a = lexical_normalize(str(left.get("canonical_name") or ""), typ)
                b = lexical_normalize(str(right.get("canonical_name") or ""), typ)
                lexical = a == b or short_candidate(a, b) or short_candidate(b, a)
                aid, bid = left["canonical_id"], right["canonical_id"]
                if not lexical and vector_pairs is not None and tuple(sorted((aid, bid))) not in vector_pairs:
                    continue
                score = None
                if aid in vectors and bid in vectors:
                    score = cosine(vectors[aid], vectors[bid])
                if not lexical and (score is None or score < tau_c):
                    continue
                candidates.append({
                    "corp_id": corp, "left_id": aid, "right_id": bid,
                    "left_name": left.get("canonical_name"), "right_name": right.get("canonical_name"),
                    "entity_type": left.get("type"), "lexical_candidate": lexical,
                    "similarity": round(score, 6) if score is not None else None,
                    "left_evidence": evidence_by_id[aid],
                    "right_evidence": evidence_by_id[bid],
                    "decision": "L3待判别", "merge_applied": False,
                })
    return candidates


def judge_candidate(candidate: dict, client: Any) -> dict:
    """Contextual L3 suggestion. A model vote never applies a merge."""
    prompt = (
        "判断以下两个同企业、同类型的实体名称在各自新闻语境中是否指同一实体。"
        "上下位、整体部分、产品型号与产品类别、同名异义必须判为不同。"
        "仅输出 JSON: {\"decision\":\"同一实体|不同实体|无法判断\",\"reason\":\"简短依据\"}。\n"
        f"企业: {candidate['corp_id']} 类型: {candidate['entity_type']}\n"
        f"A: {candidate['left_name']} 证据: {json.dumps(candidate['left_evidence'], ensure_ascii=False)}\n"
        f"B: {candidate['right_name']} 证据: {json.dumps(candidate['right_evidence'], ensure_ascii=False)}"
    )
    from json_repair import loads_repaired
    try:
        result = loads_repaired(client.generate(prompt, num_predict_override=512))
        decision = str(result.get("decision") or "无法判断")
        if decision not in {"同一实体", "不同实体", "无法判断"}:
            decision = "无法判断"
        return {**candidate, "decision": decision, "reason": str(result.get("reason") or ""),
                "merge_applied": False, "judge_source": "llm_context"}
    except Exception as exc:
        return {**candidate, "decision": "无法判断", "reason": f"judge_error:{type(exc).__name__}",
                "merge_applied": False, "judge_source": "llm_context"}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--entities", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--vectors-json", type=Path)
    p.add_argument("--encoder-model", help="可选 L2 编码器名称或本地权重路径")
    p.add_argument("--save-vectors-json", type=Path)
    p.add_argument("--tau-c", type=float, default=0.60)
    p.add_argument("--judge-config", type=Path, help="可选：对候选做上下文 L3 模型判别")
    p.add_argument("--max-judge", type=int, default=0, help="本次最多判别的候选数；0 为全部")
    args = p.parse_args()
    entities = [json.loads(line) for line in args.entities.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.vectors_json and args.encoder_model:
        p.error("--vectors-json 与 --encoder-model 只能选一个")
    vectors = json.loads(args.vectors_json.read_text(encoding="utf-8")) if args.vectors_json else (
        encode_entities(entities, args.encoder_model) if args.encoder_model else {})
    if args.save_vectors_json:
        args.save_vectors_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_vectors_json.write_text(json.dumps(vectors, ensure_ascii=False),
                                          encoding="utf-8")
    rows = generate_candidates(entities, vectors, args.tau_c)
    if args.judge_config:
        from llm_client import LLMClient
        client = LLMClient.from_yaml(str(args.judge_config))
        count = len(rows) if args.max_judge == 0 else min(args.max_judge, len(rows))
        rows[:count] = [judge_candidate(row, client) for row in rows[:count]]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["corp_id", "left_id", "right_id", "left_name",
                                                "right_name", "entity_type", "lexical_candidate",
                                                "similarity", "left_evidence", "right_evidence",
                                                "decision", "reason", "judge_source", "merge_applied"],
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"candidates": len(rows), "automatically_merged": 0,
                      "vectors_supplied": bool(vectors)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
