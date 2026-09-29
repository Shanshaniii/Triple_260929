#!/usr/bin/env python3
"""Audit source grounding and review backlog in the refined graph view."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from quality_rules import edge_grounding_reasons, md5_id, split_paragraphs
from refine_output import TYPE_24, csv_index, read_jsonl
from predicate_schema import PREDICATE_CLASS


def run_audit(data_dir: Path, csv_path: Path) -> dict:
    source, duplicates, exposure = csv_index(csv_path)
    entities = read_jsonl(data_dir / "entities.jsonl")
    edges = read_jsonl(data_dir / "edges.jsonl")
    rev_ent = read_jsonl(data_dir / "review_entities.jsonl")
    rev_edge = read_jsonl(data_dir / "review_edges.jsonl")
    noise_ent = read_jsonl(data_dir / "noise_entities.jsonl")
    noise_edge = read_jsonl(data_dir / "noise_edges.jsonl")
    contexts = read_jsonl(data_dir / "context_window.jsonl")
    issues = []
    ent_ids = defaultdict(set)
    for ent in entities:
        nid = ent.get("news_id")
        ev = str(ent.get("evidence_full_sent") or "")
        mention = str(ent.get("mention_name") or "")
        body = source.get(nid, {}).get("body", "")
        if nid in duplicates:
            issues.append(("duplicate_article_in_entities", nid))
        if not ev or ev not in body or mention not in ev:
            issues.append(("entity_evidence_not_grounded", nid))
        if ent.get("type") not in TYPE_24:
            issues.append(("invalid_entity_type", nid))
        canonical = ent.get("canonical_name") or ""
        if ent.get("corp_id") is None:
            observer = str(ent.get("observed_in_corp") or "")
            scope = f"EXTERNAL::{observer}::"
            if not observer or observer != source.get(nid, {}).get("company"):
                issues.append(("external_observer_scope_mismatch", nid))
        else:
            scope = str(ent.get("corp_id")) + "::"
        expected_id = "e_" + md5_id(scope + canonical)
        if ent.get("canonical_id") != expected_id:
            issues.append(("wrong_canonical_id", nid))
        ent_ids[ent.get("canonical_id")].add(ent.get("type"))
    for eid, types in ent_ids.items():
        if len(types) > 1:
            issues.append(("canonical_type_conflict", eid))

    if not contexts and entities:
        issues.append(("context_window_missing", len(entities)))
    for context in contexts:
        nid = context.get("news_id")
        body = source.get(nid, {}).get("body", "")
        if context.get("used_for_text"):
            window = [context.get(k) or "" for k in ("s_minus1", "s_0", "s_plus1")]
            if not window[1] or window[1] not in body:
                issues.append(("context_s0_not_in_source", nid))
            elif not any(all(not sent or sent in paragraph for sent in window)
                         for paragraph in split_paragraphs(body)):
                issues.append(("context_crosses_paragraph", nid))

    edge_keys = set()
    for edge in edges:
        nid = edge.get("news_id")
        body = source.get(nid, {}).get("body", "")
        if nid in duplicates:
            issues.append(("duplicate_article_in_edges", nid))
        for reason in edge_grounding_reasons(edge, body):
            issues.append((reason, nid))
        if edge.get("subject_canonical_id") not in ent_ids or edge.get("object_canonical_id") not in ent_ids:
            issues.append(("dangling_edge", nid))
        if edge.get("predicate") not in PREDICATE_CLASS:
            issues.append(("predicate_outside_fine_vocabulary", nid))
        if edge.get("predicate_class") != PREDICATE_CLASS.get(edge.get("predicate")):
            issues.append(("predicate_class_mismatch", nid))
        if edge.get("predicate_pending"):
            issues.append(("pending_predicate_in_accepted", nid))
        for field in ("article_id", "source", "pred_raw", "evidence_full_sent"):
            if not edge.get(field):
                issues.append((f"missing_{field}", nid))
        key = (edge.get("subject_canonical_id"), edge.get("predicate"),
               edge.get("object_canonical_id"), edge.get("article_id"))
        if key in edge_keys:
            issues.append(("duplicate_fact_same_article", nid))
        edge_keys.add(key)

    covered = {x.get("news_id") for x in entities + edges}
    checkpoint = data_dir.parent / "checkpoint" / "done_news_ids.txt"
    if checkpoint.exists():
        covered.update(line.strip() for line in checkpoint.read_text(encoding="utf-8").splitlines()
                       if line.strip())
    eligible = set(source) - set(duplicates)
    uncovered = sorted(eligible - covered)
    if uncovered:
        issues.append(("unique_articles_without_output", len(uncovered)))
    summary = json.loads((data_dir / "quality_summary.json").read_text(encoding="utf-8")) if (
        data_dir / "quality_summary.json").exists() else {}
    review_count = len(rev_ent) + len(rev_edge)
    if summary.get("external_names_requiring_affiliation_review"):
        review_count += len(summary["external_names_requiring_affiliation_review"])
    concept_audit = data_dir / "concept_audit.json"
    if concept_audit.exists():
        anomalies = json.loads(concept_audit.read_text(encoding="utf-8")).get("anomalies", [])
        for anomaly in anomalies:
            issues.append(("concept_assignment_not_licensed", anomaly.get("entity_id")))
    status = "FAIL" if issues else ("REVIEW_REQUIRED" if review_count else "PASS")
    report = {
        "status": status,
        "source_rows": exposure["csv_rows"], "unique_articles": exposure["unique_articles"],
        "duplicate_source_rows": exposure["duplicate_rows"],
        "covered_unique_articles": len(eligible - set(uncovered)),
        "uncovered_unique_articles": uncovered,
        "accepted_entities": len(entities), "accepted_edges": len(edges),
        "review_entities": len(rev_ent), "review_edges": len(rev_edge),
        "pure_noise_entities": len(noise_ent), "pure_noise_edges": len(noise_edge),
        "quarantined_duplicate_entity_rows": sum("duplicate_article" in x.get("reasons", []) for x in noise_ent),
        "quarantined_duplicate_edge_rows": sum("duplicate_article" in x.get("reasons", []) for x in noise_edge),
        "review_items_minimum": review_count,
        "issue_counts": dict(Counter(kind for kind, _ in issues)),
        "issue_examples": issues[:25],
    }
    return report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--csv", required=True, type=Path)
    p.add_argument("--report-json", type=Path)
    args = p.parse_args()
    report = run_audit(args.data_dir, args.csv)
    if args.report_json:
        args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    # 区分预期的待复核状态与硬失败，供入口安全地阻断下游导出。
    return {"PASS": 0, "REVIEW_REQUIRED": 2, "FAIL": 1}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
