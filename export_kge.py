#!/usr/bin/env python3
"""Export a loss-accounted KGE view without filtering entity vocabulary."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from refine_output import read_jsonl, write_jsonl

RELATION_FIELDS = ("predicate", "predicate_class", "predicate_legacy_bucket")


def export(graph_dir: Path, out_dir: Path, relation_field: str = "predicate") -> dict:
    if relation_field not in RELATION_FIELDS:
        raise ValueError(f"未知关系字段: {relation_field}")
    nodes = read_jsonl(graph_dir / "nodes.jsonl")
    edges = read_jsonl(graph_dir / "graph_edges.jsonl")
    ids = {str(node.get("entity_id") or "") for node in nodes}
    if len(ids) != len(nodes) or "" in ids:
        raise ValueError("节点 ID 缺失或重复")
    triples: dict[tuple[str, str, str], dict] = {}
    evidence: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for edge in edges:
        head, tail = str(edge.get("head_id") or ""), str(edge.get("tail_id") or "")
        relation = str(edge.get(relation_field) or "")
        if head not in ids or tail not in ids:
            raise ValueError(f"图边端点不在实体词表: {head} / {tail}")
        if not relation:
            raise ValueError(f"图边缺少 {relation_field}: {edge.get('news_id')}")
        if head == tail:
            raise ValueError(f"图中含自环: {head}")
        key = (head, relation, tail)
        triples[key] = {"h": head, "r": relation, "t": tail}
        evidence[key].append({
            "article_id": edge.get("article_id"), "news_id": edge.get("news_id"),
            "source": edge.get("source"), "evidence": edge.get("evidence"),
            "pred_raw": edge.get("pred_raw"), "value": edge.get("value"),
        })
    out_dir.mkdir(parents=True, exist_ok=True)
    vocabulary = [
        {"id": node["entity_id"], "name": node.get("canonical_name"),
         "type": node.get("entity_type"), "corp_id": node.get("corp_id"),
         "observed_in_corp": node.get("observed_in_corp"),
         "concept_label": node.get("concept_label"), "broad_label": node.get("broad_label"),
         "is_precise_tech": node.get("is_precise_tech"), "is_digital": node.get("is_digital")}
        for node in nodes
    ]
    write_jsonl(out_dir / "entity_vocabulary.jsonl", vocabulary)
    write_jsonl(out_dir / "triples.jsonl", list(triples.values()))
    write_jsonl(out_dir / "triples_provenance.jsonl", [
        {**triple, "evidence_count": len(evidence[key]), "mentions": evidence[key]}
        for key, triple in triples.items()
    ])
    counts = Counter(triple["r"] for triple in triples.values())
    write_jsonl(out_dir / "relation_vocabulary.jsonl",
                [{"id": label, "count": count} for label, count in sorted(counts.items())])
    manifest = {
        "relation_field": relation_field,
        "graph_nodes": len(nodes), "exported_entity_vocabulary": len(vocabulary),
        "graph_edges": len(edges), "unique_training_triples": len(triples),
        "repeated_fact_evidence": len(edges) - len(triples),
        "isolated_nodes_retained": len(ids - {
            endpoint for h, _, t in triples for endpoint in (h, t)
        }),
        "node_loss": len(nodes) - len(vocabulary),
    }
    (out_dir / "export_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--relation-field", choices=RELATION_FIELDS, default="predicate")
    args = parser.parse_args()
    print(json.dumps(export(args.graph_dir, args.output_dir, args.relation_field),
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
