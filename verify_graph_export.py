#!/usr/bin/env python3
"""Verify ID and evidence conservation across accepted output, graph, and KGE files."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def read_required(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"缺少跨阶段核验文件: {path}")
    rows = []
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"JSONL 第 {number} 行不是对象: {path}")
                rows.append(row)
    return rows


def verify(validated_dir: Path, graph_dir: Path, kge_dir: Path) -> dict:
    source_entities = read_required(validated_dir / "entities.jsonl")
    source_edges = read_required(validated_dir / "edges.jsonl")
    graph_nodes = read_required(graph_dir / "nodes.jsonl")
    graph_edges = read_required(graph_dir / "graph_edges.jsonl")
    graph_mentions = read_required(graph_dir / "graph_mentions.jsonl")
    node_text = read_required(graph_dir / "node_text.jsonl")
    vocabulary = read_required(kge_dir / "entity_vocabulary.jsonl")
    triples = read_required(kge_dir / "triples.jsonl")
    provenance = read_required(kge_dir / "triples_provenance.jsonl")

    accepted_ids = {str(row.get("canonical_id") or "") for row in source_entities}
    graph_ids = [str(row.get("entity_id") or "") for row in graph_nodes]
    vocabulary_ids = [str(row.get("id") or "") for row in vocabulary]
    mention_ids = {str(row.get("entity_id") or "") for row in graph_mentions}
    text_ids = [str(row.get("entity_id") or "") for row in node_text]
    issues = []
    if "" in accepted_ids or "" in graph_ids or "" in vocabulary_ids:
        issues.append("empty_entity_id")
    if len(graph_ids) != len(set(graph_ids)) or len(vocabulary_ids) != len(set(vocabulary_ids)):
        issues.append("duplicate_node_id")
    if len(text_ids) != len(set(text_ids)):
        issues.append("duplicate_node_text_id")
    if accepted_ids != set(graph_ids):
        issues.append("accepted_to_graph_node_mismatch")
    if set(graph_ids) != set(vocabulary_ids):
        issues.append("graph_to_kge_vocabulary_mismatch")
    if set(graph_ids) != set(text_ids):
        issues.append("graph_to_node_text_mismatch")
    if not mention_ids <= set(graph_ids):
        issues.append("mention_node_missing")

    accepted_keys = [
        (str(row.get("subject_canonical_id") or ""), str(row.get("predicate") or ""),
         str(row.get("object_canonical_id") or ""), str(row.get("article_id") or ""))
        for row in source_edges
    ]
    graph_keys = [
        (str(row.get("head_id") or ""), str(row.get("predicate") or ""),
         str(row.get("tail_id") or ""), str(row.get("article_id") or ""))
        for row in graph_edges
    ]
    if any(not all(key) for key in accepted_keys + graph_keys):
        issues.append("incomplete_edge_key")
    if len(accepted_keys) != len(set(accepted_keys)) or len(graph_keys) != len(set(graph_keys)):
        issues.append("duplicate_article_edge")
    if set(accepted_keys) != set(graph_keys):
        issues.append("accepted_to_graph_edge_mismatch")

    graph_triples = Counter((h, r, t) for h, r, t, _ in graph_keys)
    triple_keys = [(str(row.get("h") or ""), str(row.get("r") or ""),
                    str(row.get("t") or "")) for row in triples]
    provenance_keys = [(str(row.get("h") or ""), str(row.get("r") or ""),
                        str(row.get("t") or "")) for row in provenance]
    if len(triple_keys) != len(set(triple_keys)) or len(provenance_keys) != len(set(provenance_keys)):
        issues.append("duplicate_kge_triple")
    if set(graph_triples) != set(triple_keys) or set(triple_keys) != set(provenance_keys):
        issues.append("graph_to_kge_triple_mismatch")
    for row in provenance:
        key = (str(row.get("h") or ""), str(row.get("r") or ""),
               str(row.get("t") or ""))
        mentions = row.get("mentions")
        if not isinstance(mentions, list) or len(mentions) != graph_triples[key] or row.get("evidence_count") != len(mentions):
            issues.append("provenance_count_mismatch")
            break

    return {
        "status": "FAIL" if issues else "PASS",
        "issues": sorted(set(issues)),
        "accepted_entity_mentions": len(source_entities),
        "accepted_unique_ids": len(accepted_ids),
        "graph_nodes": len(graph_nodes), "kge_vocabulary": len(vocabulary),
        "accepted_edges": len(source_edges), "graph_edges": len(graph_edges),
        "kge_unique_triples": len(triples),
        "accepted_ids_missing_from_graph": sorted(accepted_ids - set(graph_ids))[:20],
        "graph_ids_missing_from_kge": sorted(set(graph_ids) - set(vocabulary_ids))[:20],
        "accepted_edges_missing_from_graph": [list(key) for key in sorted(set(accepted_keys) - set(graph_keys))[:20]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validated-dir", required=True, type=Path)
    parser.add_argument("--graph-dir", required=True, type=Path)
    parser.add_argument("--kge-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = verify(args.validated_dir, args.graph_dir, args.kge_dir)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        report = {"status": "FAIL", "issues": [f"unreadable_input: {exc}"]}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
