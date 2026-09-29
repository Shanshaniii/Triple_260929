#!/usr/bin/env python3
"""Inspect pure-noise deletion, review backlog, concepts, and graph completeness."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from refine_output import read_jsonl

PURE_NOISE = {"duplicate_article", "duplicate_fact_same_article", "drop_selfloop"}


def inspect(validated_dir: Path, graph_dir: Path) -> dict:
    entities = read_jsonl(validated_dir / "entities.jsonl")
    edges = read_jsonl(validated_dir / "edges.jsonl")
    review_entities = read_jsonl(validated_dir / "review_entities.jsonl")
    review_edges = read_jsonl(validated_dir / "review_edges.jsonl")
    noise_entities = read_jsonl(validated_dir / "noise_entities.jsonl")
    noise_edges = read_jsonl(validated_dir / "noise_edges.jsonl")
    noise = noise_entities + noise_edges
    review = review_entities + review_edges
    unsafe_noise = [
        {"reasons": row.get("reasons"), "record": row.get("record")}
        for row in noise if not row.get("reasons")
        or not set(row.get("reasons") or ()) <= PURE_NOISE
    ]
    graph_nodes = read_jsonl(graph_dir / "nodes.jsonl")
    graph_edges = read_jsonl(graph_dir / "graph_edges.jsonl")
    required_graph_edge = {
        "head_id", "tail_id", "predicate", "pred_raw", "predicate_class",
        "article_id", "news_id", "source", "evidence", "source_text",
        "published_at", "value",
    }
    missing_graph_fields = [
        {"news_id": edge.get("news_id"),
         "missing": sorted(required_graph_edge - set(edge))}
        for edge in graph_edges if required_graph_edge - set(edge)
    ]
    concept_path = validated_dir / "concept_audit.json"
    concept = json.loads(concept_path.read_text(encoding="utf-8")) if concept_path.exists() else {}
    return {
        "accepted_entities": len(entities), "accepted_edges": len(edges),
        "review_entities": len(review_entities), "review_edges": len(review_edges),
        "review_reasons": dict(Counter(reason for row in review
                                       for reason in row.get("reasons") or [])),
        "pure_noise_entities": len(noise_entities), "pure_noise_edges": len(noise_edges),
        "noise_reasons": dict(Counter(reason for row in noise
                                      for reason in row.get("reasons") or [])),
        "unsafe_noise": unsafe_noise,
        "graph_nodes": len(graph_nodes), "graph_edges": len(graph_edges),
        "missing_graph_fields": missing_graph_fields,
        "concept_summary": concept.get("concepts", {}),
        "concept_contamination": concept.get("anomalies", []),
        "checks": {
            "all_deleted_items_are_provable_noise": not unsafe_noise,
            "graph_edge_fields_complete": not missing_graph_fields,
            "concept_assignments_exact_and_typed": not concept.get("anomalies"),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validated-dir", required=True, type=Path)
    parser.add_argument("--graph-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    report = inspect(args.validated_dir, args.graph_dir)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["checks"], ensure_ascii=False))
    return 0 if all(report["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
