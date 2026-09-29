#!/usr/bin/env python3
"""Conservative post-extraction gate for an archived or fresh company run.

Raw extraction files stay immutable. Accepted facts and review queues are
written to a separate directory so uncertain material remains traceable.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from concept_catalog import ConceptCatalog, audit_assignments
from company_aliases import aliases_for, canonical_company_name
from disambiguation import lexical_normalize
from normalize_pred import load_bucket_map, normalize_edge_design
from quality_rules import (NUMBER_RE, article_key, edge_grounding_reasons,
                           md5_id, paragraph_for_evidence, split_paragraphs,
                           split_sentences, stable_url, relation_modality_reasons)

TYPE_24 = {
    "企业主体", "技术", "产品分类", "指标", "人员", "产业", "产品", "活动",
    "地点", "方案", "荣誉", "概念", "系统", "设施", "任务", "未知",
    "设备", "政策", "项目", "组件", "资质", "问题", "数据", "品牌",
}
FORBIDDEN = {"SAME_AS", "SIMILAR_TO", "has_form", "HAS_CONCEPT"}
PRECISE_TECH = re.compile(r"\d+\s*(?:nm|μm|纳米)|FinFET|光刻|刻蚀|制程|掺杂|沉积")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_concepts(path: Path) -> ConceptCatalog:
    return ConceptCatalog.from_path(path)


def csv_index(path: Path) -> tuple[dict[str, dict], dict[str, str], dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    by_news: dict[str, dict] = {}
    duplicate_of: dict[str, str] = {}
    seen: dict[str, str] = {}
    sources_by_key: dict[str, set[str]] = defaultdict(set)
    for i, row in enumerate(rows, 1):
        company = (row.get("公司名称") or path.stem).strip()
        news_id = (row.get("_news_id") or "").strip() or f"{company}_{i:04d}"
        body = (row.get("新闻正文") or "").strip()
        link = (row.get("新闻链接") or "").strip()
        key = (row.get("_article_id") or "").strip() or article_key(link, body)
        source_name = (row.get("_source") or "").strip() or (
            "公众号" if "weixin.qq.com" in link else ("网页待核" if link else "未知"))
        sources_by_key[key].add(source_name)
        aliases_json = (row.get("_source_aliases") or "").strip()
        if aliases_json:
            sources_by_key[key].update(json.loads(aliases_json))
        by_news[news_id] = {
            "body": body, "company": company, "article_id": key,
            "link": stable_url(link), "published_at": (row.get("新闻日期") or "").strip(),
            "source": source_name, "industry": (row.get("行业") or "").strip(),
        }
        if key in seen:
            duplicate_of[news_id] = seen[key]
        else:
            seen[key] = news_id
    for info in by_news.values():
        info["source_aliases"] = sorted(sources_by_key[info["article_id"]])
    return by_news, duplicate_of, {
        "csv_rows": len(rows), "unique_articles": len(seen), "duplicate_rows": len(duplicate_of),
        "source_distribution": dict(Counter(v["source"] for k, v in by_news.items() if k not in duplicate_of)),
        "exposure_chars_unique": sum(len(v["body"]) for k, v in by_news.items() if k not in duplicate_of),
    }


def refine(input_dir: Path, csv_path: Path, output_dir: Path,
           concept_dict: Path, affiliate_dict: Path) -> dict[str, Any]:
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("输出目录必须与原始输入目录不同")
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_data, duplicates, exposure = csv_index(csv_path)
    company = csv_path.stem
    company_aliases = aliases_for(company)
    catalog = load_concepts(concept_dict)
    affiliates = json.loads(affiliate_dict.read_text(encoding="utf-8")).get(company, [])
    affiliates = set(affiliates)
    raw_entities = read_jsonl(input_dir / "entities.jsonl")
    raw_edges = read_jsonl(input_dir / "edges.jsonl")
    extraction_drops = read_jsonl(input_dir / "dropped_edges.jsonl")
    model_outputs = read_jsonl(input_dir / "model_outputs.jsonl")
    bucket_map = load_bucket_map()

    # A name-only hash cannot represent two incompatible types. We quarantine
    # the whole conflicting node until a human resolves the entity boundary.
    types_by_id: dict[str, set[str]] = defaultdict(set)
    names_by_id: dict[str, set[str]] = defaultdict(set)
    for ent in raw_entities:
        if ent.get("news_id") not in duplicates:
            cid = str(ent.get("canonical_id"))
            types_by_id[cid].add(str(ent.get("type")))
            names_by_id[cid].add(str(ent.get("canonical_name")))
    type_conflicting_ids = {cid for cid, types in types_by_id.items() if len(types) > 1}
    name_conflicting_ids = {cid for cid, names in names_by_id.items() if len(names) > 1}
    conflicting_ids = type_conflicting_ids | name_conflicting_ids
    normalized_types: dict[str, set[str]] = defaultdict(set)
    for ent in raw_entities:
        if ent.get("news_id") not in duplicates:
            name = str(ent.get("canonical_name") or "")
            typ = str(ent.get("type") or "")
            if name and typ in TYPE_24:
                normalized_types[lexical_normalize(name, typ)].add(typ)
    lexical_conflicts = {name for name, types in normalized_types.items() if len(types) > 1}

    entities: list[dict] = []
    review_entities: list[dict] = []
    noise_entities: list[dict] = []
    old_to_new: dict[str, str] = {}
    external_candidates = set()
    for ent in raw_entities:
        rec = dict(ent)
        news_id = str(rec.get("news_id") or "")
        old_id = str(rec.get("canonical_id") or "")
        news = csv_data.get(news_id)
        if news_id in duplicates:
            noise_entities.append({"record": rec, "reasons": ["duplicate_article"],
                                   "primary_news_id": duplicates[news_id]})
            continue
        reasons = []
        if not news:
            reasons.append("news_id_not_in_csv")
        if old_id in type_conflicting_ids:
            reasons.append("canonical_type_conflict")
        if old_id in name_conflicting_ids:
            reasons.append("canonical_name_conflict")
        if rec.get("type") not in TYPE_24:
            reasons.append("type_outside_closed_set")
        original_name = str(rec.get("canonical_name") or "").strip()
        name = canonical_company_name(
            lexical_normalize(original_name, str(rec.get("type") or "")),
            str(rec.get("type") or ""), company, company_aliases)
        if name in lexical_conflicts:
            reasons.append("lexical_normalization_type_conflict")
        mention = str(rec.get("mention_name") or "").strip()
        ev = str(rec.get("evidence_full_sent") or "").strip()
        body = news["body"] if news else ""
        if not name or not mention:
            reasons.append("empty_entity_name")
        if not ev or ev not in body:
            reasons.append("evidence_not_in_source")
        else:
            pidx = paragraph_for_evidence(ev, body)
            if pidx is None:
                reasons.append("evidence_crosses_paragraph")
            elif not any(ev in sentence for sentence in split_sentences(split_paragraphs(body)[pidx])):
                reasons.append("evidence_not_single_sentence")
        if mention and mention not in ev:
            reasons.append("mention_not_in_evidence")
        if reasons:
            review_entities.append({"record": rec, "reasons": reasons})
            continue

        external = rec["type"] == "企业主体" and name != company and name not in affiliates
        if external:
            external_candidates.add(name)
        corp_id = None if external else company
        id_scope = f"EXTERNAL::{company}::" if external else f"{company}::"
        new_id = "e_" + md5_id(id_scope + name)
        rec.update({
            "canonical_id": new_id, "canonical_name": name, "corp_id": corp_id,
            "legacy_canonical_id": old_id,
            "pre_l1_canonical_name": original_name,
            "company_alias_applied": original_name != name and name == company,
            "observed_in_corp": company, "is_third_party": external,
            "article_id": news["article_id"], "source": news["source"],
            "source_aliases": news["source_aliases"],
            "published_at": news["published_at"],
            "industry": news["industry"],
            "paragraph_id": paragraph_for_evidence(ev, body),
        })
        spec = catalog.lookup(name, rec["type"], news["industry"])
        rec["concept_label"] = spec["concept_label"] if spec else None
        rec["specific_label"] = rec["concept_label"]
        rec["broad_label"] = spec["broad_label"] if spec else None
        rec["concept_scope"] = spec["scope"] if spec else None
        rec["is_digital"] = None  # Stage 8, not an LLM judgment.
        rec["is_precise_tech"] = bool(rec["type"] == "技术" and PRECISE_TECH.search(name))
        old_to_new[old_id] = new_id
        entities.append(rec)

    exported_mentions = {(str(e.get("news_id") or ""),
                          str(e.get("mention_name") or "")) for e in raw_entities}
    for model_row in model_outputs:
        news_id = str(model_row.get("news_id") or "")
        for raw in (model_row.get("output") or {}).get("entities", []):
            if not isinstance(raw, dict):
                continue
            mention = str(raw.get("mention_name") or raw.get("entity_name") or "")
            if (news_id, mention) not in exported_mentions:
                review_entities.append({
                    "record": {"news_id": news_id, "article_id": model_row.get("article_id"),
                               "raw_entity": raw},
                    "reasons": ["model_entity_not_exported"],
                })

    edges: list[dict] = []
    review_edges: list[dict] = []
    noise_edges: list[dict] = []
    duplicate_edges = 0
    seen_facts = set()
    accepted_types = defaultdict(set)
    for ent in entities:
        accepted_types[ent["canonical_id"]].add(ent["type"])
    for ed in raw_edges:
        rec = normalize_edge_design(dict(ed), bucket_map)
        news_id = str(rec.get("news_id") or "")
        news = csv_data.get(news_id)
        if news_id in duplicates:
            noise_edges.append({"record": rec, "reasons": ["duplicate_article"],
                                "primary_news_id": duplicates[news_id]})
            continue
        reasons = []
        if not news:
            reasons.append("news_id_not_in_csv")
        if news:
            reasons += edge_grounding_reasons(rec, news["body"])
            reasons += relation_modality_reasons(
                str(rec.get("pred_raw") or ""),
                str(rec.get("evidence_full_sent") or ""))
        sid = old_to_new.get(str(rec.get("subject_canonical_id") or ""))
        oid = old_to_new.get(str(rec.get("object_canonical_id") or ""))
        if not sid or not oid:
            reasons.append("endpoint_not_accepted")
        if sid and rec.get("subject_type") not in accepted_types[sid]:
            reasons.append("subject_type_disagrees_with_entity")
        if oid and rec.get("object_type") not in accepted_types[oid]:
            reasons.append("object_type_disagrees_with_entity")
        if rec.get("predicate") in FORBIDDEN or rec.get("pred_raw") in FORBIDDEN:
            reasons.append("forbidden_invented_relation")
        if rec.get("predicate") == "任职" and (
                rec.get("subject_type") != "人员"
                or rec.get("object_type") != "企业主体"):
            reasons.append("role_relation_type_mismatch")
        if not reasons and rec.get("object_type") == "指标" and not rec.get("value"):
            candidates = NUMBER_RE.findall(rec.get("evidence_full_sent") or "")
            if len(candidates) == 1:
                rec["value"] = candidates[0]
            else:
                reasons.append("numeric_value_ambiguous")
        if reasons:
            review_edges.append({"record": rec, "reasons": sorted(set(reasons))})
            continue

        rec["subject_canonical_id"] = sid
        rec["object_canonical_id"] = oid
        rec["article_id"] = news["article_id"]
        rec["source"] = news["source"]
        rec["source_aliases"] = news["source_aliases"]
        rec["published_at"] = news["published_at"]
        rec["industry"] = news["industry"]
        rec["paragraph_id"] = paragraph_for_evidence(rec["evidence_full_sent"], news["body"])
        rec["predicate_class_status"] = "待复核" if rec["predicate_pending"] else "已分类"
        if rec["predicate_pending"]:
            review_edges.append({"record": rec, "reasons": ["predicate_needs_review"]})
            continue
        key = (sid, rec["predicate"], oid, rec["article_id"])
        if key in seen_facts:
            duplicate_edges += 1
            noise_edges.append({"record": rec, "reasons": ["duplicate_fact_same_article"]})
            continue
        seen_facts.add(key)
        edges.append(rec)

    for dropped in extraction_drops:
        reason = str(dropped.get("reason") or "extraction_unresolved")
        item = {"record": dropped, "reasons": [reason]}
        if reason == "drop_selfloop":
            noise_edges.append(item)
        else:
            review_edges.append(item)

    mentions = [{
        "mention_id": md5_id(f"{e['news_id']}::{e['mention_name']}::{e['canonical_id']}"),
        "entity_id": e["canonical_id"], "corp_id": e["corp_id"],
        "news_id": e["news_id"], "surface_form": e["mention_name"],
        "evidence": e["evidence_full_sent"],
    } for e in entities]
    write_jsonl(output_dir / "entities.jsonl", entities)
    write_jsonl(output_dir / "edges.jsonl", edges)
    write_jsonl(output_dir / "mentions.jsonl", mentions)
    write_jsonl(output_dir / "review_entities.jsonl", review_entities)
    write_jsonl(output_dir / "review_edges.jsonl", review_edges)
    write_jsonl(output_dir / "noise_entities.jsonl", noise_entities)
    write_jsonl(output_dir / "noise_edges.jsonl", noise_edges)
    (output_dir / "concept_audit.json").write_text(
        json.dumps(audit_assignments(entities, catalog), ensure_ascii=False, indent=2),
        encoding="utf-8")
    with (output_dir / "skipped_duplicate.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["news_id", "duplicate_of", "article_id", "news_link", "published_at", "source"])
        for nid, primary in sorted(duplicates.items()):
            info = csv_data[nid]
            writer.writerow([nid, primary, info["article_id"], info["link"],
                             info["published_at"], info["source"]])
    summary = {
        "source_dir": str(input_dir), "source_csv": str(csv_path), **exposure,
        "raw_entities": len(raw_entities), "accepted_entities": len(entities),
        "model_output_articles": len(model_outputs),
        "review_entities": len(review_entities), "noise_entities": len(noise_entities),
        "raw_edges": len(raw_edges), "accepted_edges": len(edges),
        "extraction_dropped_edges": len(extraction_drops),
        "review_edges": len(review_edges), "noise_edges": len(noise_edges),
        "conflicting_canonical_ids": len(conflicting_ids),
        "lexical_type_conflicting_names": len(lexical_conflicts),
        "type_conflicting_ids": len(type_conflicting_ids), "name_conflicting_ids": len(name_conflicting_ids),
        "duplicate_facts_same_article": duplicate_edges,
        "external_names_requiring_affiliation_review": sorted(external_candidates),
        "entity_review_reasons": dict(Counter(r for item in review_entities for r in item["reasons"])),
        "edge_review_reasons": dict(Counter(r for item in review_edges for r in item["reasons"])),
        "predicate_class_missing": sum(e["predicate_class"] is None for e in edges),
    }
    (output_dir / "quality_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    root = Path(__file__).resolve().parent
    parser.add_argument("--concept-dict", type=Path, default=root / "configs" / "concept_dict.json")
    parser.add_argument("--affiliate-dict", type=Path, default=root / "configs" / "company_affiliates.json")
    args = parser.parse_args()
    result = refine(args.input_dir, args.csv, args.output_dir, args.concept_dict, args.affiliate_dict)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
