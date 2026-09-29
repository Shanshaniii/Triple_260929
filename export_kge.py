#!/usr/bin/env python3
"""Export a loss-accounted KGE view without filtering entity vocabulary."""

from __future__ import annotations

import argparse
import json
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from refine_output import read_jsonl, write_jsonl

RELATION_FIELDS = ("predicate", "predicate_class", "predicate_legacy_bucket")


def export_v1_2(graph_dir: Path, out_dir: Path, *, fixture_only: bool = False) -> dict:
    """Export a P1-v1.2 graph with exact row-to-source provenance paths."""
    from contracts.v1_2_identity import CONTRACT, canonical_bytes, sha256_bytes, stable_id
    from graph_contract_v1_2 import FORBIDDEN_PREDICATES, SYNTHETIC_NAMESPACE

    graph_dir, out_dir = Path(graph_dir), Path(out_dir)
    summary = json.loads((graph_dir / "graph_summary.json").read_text(encoding="utf-8"))
    required = ("run_id", "contract_version", "input_sha256", "code_commit",
                "kb_versions", "decision_cutoff_seq", "as_of_run_id")
    if (summary.get("contract_version") != CONTRACT or
            any(summary.get(k) in (None, "") for k in required) or
            summary["as_of_run_id"] != summary["run_id"] or
            bool(summary.get("fixture_only")) != fixture_only):
        raise ValueError("R5 graph generation or fixture mode mismatch")
    if fixture_only:
        if summary.get("fixture_namespace") != SYNTHETIC_NAMESPACE:
            raise ValueError("R5 fixture namespace mismatch")
    elif (summary.get("fixture_namespace") or
          summary["input_sha256"] == sha256_bytes(b"P1-v1.2 synthetic CSV\n") or
          any(str(v).startswith("fixture") for v in summary["kb_versions"].values())):
        raise ValueError("synthetic graph rejected from formal R5")
    if fixture_only and not any("synthetic" in part.lower() or "fixture" in part.lower()
                                for part in out_dir.parts):
        raise ValueError("fixture R5 requires isolated synthetic output path")
    required_assets = {"nodes.jsonl", "graph_edges.jsonl",
                       "identity_decisions.jsonl",
                       "fact_observation_backlinks.jsonl", "source_row_graph_backlinks.jsonl",
                       "attribute_assertions.jsonl", "held_fact_occurrences.jsonl"}
    if set(summary.get("asset_sha256", {})) != required_assets:
        raise ValueError("R5 graph asset manifest incomplete")
    for filename, digest in summary["asset_sha256"].items():
        if sha256_bytes((graph_dir / filename).read_bytes()) != digest:
            raise ValueError(f"graph asset digest mismatch: {filename}")
    nodes = read_jsonl(graph_dir / "nodes.jsonl")
    edges = read_jsonl(graph_dir / "graph_edges.jsonl")
    identity_rows = read_jsonl(graph_dir / "identity_decisions.jsonl")
    backlinks = read_jsonl(graph_dir / "fact_observation_backlinks.jsonl")
    sources = read_jsonl(graph_dir / "source_row_graph_backlinks.jsonl")
    identities = {node.get("canonical_id"): node for node in nodes}
    if len(identities) != len(nodes) or None in identities:
        raise ValueError("R5 node ID missing or duplicate")
    licensed_nodes = {row.get("canonical_id") for row in identity_rows
                      if row.get("scope") in {"enterprise", "third_party"}
                      and row.get("decision_id")}
    if not set(identities) <= licensed_nodes:
        raise ValueError("R5 node lacks reviewed identity decision")
    for node in nodes:
        if (any(node.get(k) != summary[k] for k in required) or
                bool(node.get("fixture_only")) != fixture_only or
                node.get("scope") not in {"enterprise", "third_party"} or
                (node["scope"] == "enterprise" and not node.get("corp_id")) or
                (node["scope"] == "third_party" and node.get("corp_id") is not None)):
            raise ValueError("R5 node generation/identity invalid")
    source_obs = {row["source_row_id"]: row["corp_observation_id"] for row in sources}
    if len(source_obs) != len(sources):
        raise ValueError("R5 source row backlink duplicate")
    bridge = {(row["fact_occurrence_id"], row["corp_observation_id"]): row
              for row in backlinks}
    if len(bridge) != len(backlinks):
        raise ValueError("R5 fact observation backlink duplicate")
    grouped = defaultdict(list)
    seen_edges = set()
    for edge in edges:
        eid, key = edge.get("graph_edge_id"), edge.get("canonical_fact_key")
        head, pred, tail = edge.get("head"), edge.get("predicate"), edge.get("tail")
        if (any(edge.get(k) != summary[k] for k in required) or
                bool(edge.get("fixture_only")) != fixture_only or
                edge.get("status") != "accepted" or not key or
                eid != stable_id("graph_edge", key) or eid in seen_edges or
                not pred or pred in FORBIDDEN_PREDICATES or
                head not in identities or tail not in identities or head == tail or
                edge.get("split_group_key") != stable_id("split_group", head, pred, tail)):
            raise ValueError("R5 graph edge is unreviewed, cross-generation or invalid")
        seen_edges.add(eid)
        paths = edge.get("provenance_paths")
        if not isinstance(paths, list) or not paths:
            raise ValueError("R5 edge lacks relevant provenance")
        if len({canonical_bytes(path) for path in paths}) != len(paths):
            raise ValueError("R5 edge contains duplicate provenance")
        for path in paths:
            pair = (path.get("fact_occurrence_id"), path.get("corp_observation_id"))
            back = bridge.get(pair)
            if (path.get("graph_edge_id") != eid or
                    path.get("canonical_fact_key") != key or not back or
                    back["relevance_status"] != "relevant" or
                    back["decision_id"] != path.get("relevance_decision_id") or
                    back["source_row_id"] != path.get("source_row_id") or
                    back["article_id"] != path.get("article_id") or
                    source_obs.get(path.get("source_row_id")) != path.get("corp_observation_id") or
                    not path.get("evidence_id") or not path.get("fact_decision_id")):
                raise ValueError("R5 path does not close through relevant observation")
        for field, path_field in (("fact_occurrence_ids", "fact_occurrence_id"),
                                  ("article_ids", "article_id"),
                                  ("evidence_ids", "evidence_id"),
                                  ("observation_ids", "corp_observation_id"),
                                  ("source_row_ids", "source_row_id")):
            if edge.get(field) != sorted({p[path_field] for p in paths}):
                raise ValueError(f"R5 edge {field} does not match paths")
        decisions = sorted({p[k] for p in paths for k in
                            ("fact_decision_id", "relevance_decision_id")})
        if edge.get("decision_ids") != decisions:
            raise ValueError("R5 edge decision IDs do not match paths")
        grouped[(head, pred, tail)].append(edge)
    if (len(edges) != summary.get("global_edges") or
            len(nodes) != summary.get("global_nodes")):
        raise ValueError("R5 graph count does not match immutable summary")
    triples = [list(key) for key in sorted(grouped)]
    artifact = json.dumps(triples, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    artifact_digest = sha256_bytes(artifact)
    meta = {key: summary[key] for key in required}
    meta.update({"fixture_only": fixture_only,
                 "fixture_namespace": summary.get("fixture_namespace")})
    row_ledger = []
    for index, triple in enumerate(triples):
        parts = grouped[tuple(triple)]
        split = stable_id("split_group", *triple)
        if any(edge["split_group_key"] != split for edge in parts):
            raise ValueError("same R5 triple has conflicting split group")
        paths = sorted((p for edge in parts for p in edge["provenance_paths"]),
                       key=canonical_bytes)
        row_ledger.append({**meta, "export_row_index": index, "export_key": split,
                           "head": triple[0], "predicate": triple[1], "tail": triple[2],
                           "split_group_key": split,
                           "graph_edge_ids": sorted({e["graph_edge_id"] for e in parts}),
                           "canonical_fact_keys": sorted({e["canonical_fact_key"] for e in parts}),
                           "fact_occurrence_ids": sorted({p["fact_occurrence_id"] for p in paths}),
                           "article_ids": sorted({p["article_id"] for p in paths}),
                           "evidence_ids": sorted({p["evidence_id"] for p in paths}),
                           "decision_ids": sorted({p[k] for p in paths for k in
                                                   ("fact_decision_id", "relevance_decision_id")}),
                           "observation_ids": sorted({p["corp_observation_id"] for p in paths}),
                           "source_row_ids": sorted({p["source_row_id"] for p in paths}),
                           "artifact_sha256": artifact_digest,
                           "provenance_paths": paths})
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"v1.2 R5 generation already exists: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "r5_export.json").write_bytes(artifact)
    write_jsonl(out_dir / "r5_row_ledger.jsonl", row_ledger)
    write_jsonl(out_dir / "entity_vocabulary.jsonl", [
        {**meta, "id": n["canonical_id"], "name": n.get("canonical_name"),
         "type": n.get("entity_type"), "scope": n["scope"], "corp_id": n.get("corp_id")}
        for n in sorted(nodes, key=lambda item: item["canonical_id"])])
    write_jsonl(out_dir / "relation_vocabulary.jsonl", [
        {**meta, "id": relation,
         "count": sum(row[1] == relation for row in triples)}
        for relation in sorted({row[1] for row in triples})])
    names = ("r5_export.json", "r5_row_ledger.jsonl", "entity_vocabulary.jsonl",
             "relation_vocabulary.jsonl")
    report = {**meta, "graph_nodes": len(nodes), "graph_edges": len(edges),
              "r5_rows": len(triples), "r5_export_sha256": artifact_digest,
              "graph_summary_sha256": sha256_bytes((graph_dir / "graph_summary.json").read_bytes()),
              "export_key_kind": "split_group",
              "artifact_sha256": {name: sha256_bytes((out_dir / name).read_bytes())
                                  for name in names}}
    (out_dir / "export_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def export_v2(graph_dir: Path, out_dir: Path) -> dict:
    """Export only the strict P1-v1.1 graph as an R5 JSON array and vocabularies."""
    summary_path = graph_dir / "graph_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("contract_version") != "P1-v1.1" or not summary.get("run_id"):
        raise ValueError("R5 输入不是 P1-v1.1 已审图代次")
    nodes = read_jsonl(graph_dir / "nodes.jsonl")
    edges = read_jsonl(graph_dir / "graph_edges.jsonl")
    ids = {row.get("canonical_id") for row in nodes}
    if None in ids or len(ids) != len(nodes):
        raise ValueError("图节点 ID 缺失或重复")
    for node in nodes:
        if node.get("scope") == "third_party" and node.get("corp_id") is not None:
            raise ValueError("第三方进入企业分母")
        if node.get("scope") == "enterprise" and not node.get("corp_id"):
            raise ValueError("企业节点缺归属")
    triples = {}
    provenance = defaultdict(list)
    seen_fact_keys = set()
    for edge in edges:
        h, r, t = edge.get("head_id"), edge.get("predicate_id"), edge.get("tail_id")
        if edge.get("status") != "accepted" or not r or r in {"OTHER", "unmapped", "pending"}:
            raise ValueError("未审或非 accepted 边禁止导出")
        if h not in ids or t not in ids or h == t:
            raise ValueError("R5 边端点无效")
        if edge.get("run_id") != summary["run_id"] or not edge.get("decision_ids"):
            raise ValueError("图边代次或决议链缺失")
        fact_key = edge.get("canonical_fact_key")
        if not fact_key or fact_key in seen_fact_keys or not edge.get("split_group_key"):
            raise ValueError("图边规范事实键缺失或重复")
        seen_fact_keys.add(fact_key)
        key = (h, r, t)
        split_key = "kgtrip:" + hashlib.sha256(
            json.dumps([h, r, t], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if edge["split_group_key"] != split_key:
            raise ValueError("训练分组键与规范三元组不一致")
        triples[key] = [h, r, t]
        provenance[key].append({"canonical_fact_key": fact_key,
                                "fact_ids": edge.get("fact_ids"),
                                "article_ids": edge.get("article_ids"),
                                "corp_observation_ids": edge.get("corp_observation_ids"),
                                "source_row_ids": edge.get("source_row_ids"),
                                "evidence_ids": edge.get("evidence_ids"),
                                "decision_ids": edge.get("decision_ids")})
    if summary.get("global_nodes") != len(nodes) or summary.get("global_edges") != len(edges):
        raise ValueError("图摘要与节点/边数量不一致")
    ordered = [triples[key] for key in sorted(triples)]
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(ordered, ensure_ascii=False, indent=2) + "\n"
    (out_dir / "r5_export.json").write_text(payload, encoding="utf-8")
    entities = [{"id": node["canonical_id"], "name": node.get("canonical_name"),
                 "type": node.get("entity_type"), "scope": node["scope"],
                 "corp_id": node.get("corp_id"),
                 "external_identity_key": node.get("external_identity_key")}
                for node in sorted(nodes, key=lambda n: n["canonical_id"])]
    write_jsonl(out_dir / "entity_vocabulary.jsonl", entities)
    write_jsonl(out_dir / "relation_vocabulary.jsonl", [
        {"id": relation, "count": sum(triple[1] == relation for triple in ordered)}
        for relation in sorted({triple[1] for triple in ordered})])
    row_ledger = [
        {"row_index": index, "h": h, "r": r, "t": t,
         "split_group_key": "kgtrip:" + hashlib.sha256(
             json.dumps([h, r, t], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
         ).hexdigest(),
         "canonical_fact_keys": sorted({source["canonical_fact_key"]
                                         for source in provenance[(h, r, t)]}),
         "fact_ids": sorted({fid for source in provenance[(h, r, t)]
                             for fid in source.get("fact_ids") or []}),
         "article_ids": sorted({aid for source in provenance[(h, r, t)]
                                for aid in source.get("article_ids") or []}),
         "corp_observation_ids": sorted({oid for source in provenance[(h, r, t)]
                                         for oid in source.get("corp_observation_ids") or []}),
         "source_row_ids": sorted({sid for source in provenance[(h, r, t)]
                                  for sid in source.get("source_row_ids") or []}),
         "evidence_ids": sorted({eid for source in provenance[(h, r, t)]
                                 for eid in source.get("evidence_ids") or []}),
         "decision_ids": sorted({did for source in provenance[(h, r, t)]
                                 for did in source.get("decision_ids") or []}),
         "run_id": summary["run_id"], "contract_version": "P1-v1.1",
         "sources": provenance[(h, r, t)]}
        for index, (h, r, t) in enumerate(sorted(triples))]
    write_jsonl(out_dir / "triples_provenance.jsonl", row_ledger)
    write_jsonl(out_dir / "r5_row_ledger.jsonl", row_ledger)
    report = {"contract_version": "P1-v1.1", "run_id": summary["run_id"],
              "graph_nodes": len(nodes), "graph_edges": len(edges),
              "r5_positive_edges": len(ordered), "entity_vocabulary": len(entities),
              "relation_vocabulary": len({triple[1] for triple in ordered}),
              "r5_export_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
              "deduplication_key": "canonical_fact_key",
              "training_split_group": "split_group_key",
              "artifact_sha256": {name: hashlib.sha256((out_dir / name).read_bytes()).hexdigest()
                                  for name in ("r5_export.json", "entity_vocabulary.jsonl",
                                               "relation_vocabulary.jsonl", "r5_row_ledger.jsonl")}}
    (out_dir / "export_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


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
    parser.add_argument("--p1-v1", action="store_true", help="导出严格合同图 JSON 数组")
    parser.add_argument("--p1-v1-2", action="store_true", help="导出 P1-v1.2 行血缘 JSON 数组")
    parser.add_argument("--fixture-only", action="store_true", help="仅输出合成 v1.2 测试资产")
    args = parser.parse_args()
    if args.p1_v1_2:
        result = export_v1_2(args.graph_dir, args.output_dir,
                             fixture_only=args.fixture_only)
    elif args.p1_v1:
        result = export_v2(args.graph_dir, args.output_dir)
    else:
        result = export(args.graph_dir, args.output_dir, args.relation_field)
    print(json.dumps(result,
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
