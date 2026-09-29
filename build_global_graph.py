#!/usr/bin/env python3
"""Build factual graph tables and isolated company slices from refined output."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from refine_output import FORBIDDEN, read_jsonl, write_jsonl
from graph_contract import company_slices, project_graph
from identity_ledger import CONTRACT_VERSION


def _read_v1_2_input(input_path: Path) -> dict:
    """Accept a consolidated trace or I1's manifest plus JSONL tables."""
    input_path = Path(input_path)
    if input_path.is_file():
        data = json.loads(input_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("v1.2 input must be a JSON object")
        return data
    manifest = json.loads((input_path / "manifest.json").read_text(encoding="utf-8"))
    from graph_contract_v1_2 import TABLES
    for table in (*TABLES, "decision_events"):
        manifest[table] = read_jsonl(input_path / f"{table}.jsonl")
    kb_name = "fixture_predicate_kb" if manifest.get("fixture_only") else "predicate_kb"
    manifest[kb_name] = read_jsonl(input_path / f"{kb_name}.jsonl")
    return manifest


def build_graph_v1_2(input_path: Path, output_dir: Path, *,
                     fixture_only: bool = False, cutoff_seq: int | None = None) -> dict:
    """Materialize an immutable P1-v1.2 graph with observation-aware slices."""
    import hashlib
    from graph_contract_v1_2 import project_graph_v1_2

    data = _read_v1_2_input(input_path)
    if bool(data.get("fixture_only")) != fixture_only:
        raise ValueError("v1.2 fixture flag must match the input generation")
    projection = project_graph_v1_2(data, cutoff_seq=cutoff_seq)
    output_dir = Path(output_dir)
    if fixture_only and not any("synthetic" in part.lower() or "fixture" in part.lower()
                                for part in output_dir.parts):
        raise ValueError("fixture graph requires isolated synthetic output path")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"v1.2 graph generation already exists: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    assets = {
        "nodes.jsonl": projection["nodes"],
        "graph_edges.jsonl": projection["edges"],
        "identity_decisions.jsonl": projection["identity_decisions"],
        "attribute_assertions.jsonl": projection["attribute_assertions"],
        "fact_observation_backlinks.jsonl": projection["fact_observation_backlinks"],
        "held_fact_occurrences.jsonl": projection["held_fact_occurrences"],
    }
    obs_by_source = {row["source_row_id"]: row for row in data["corp_observations"]}
    backlinks_by_obs = defaultdict(list)
    for row in projection["fact_observation_backlinks"]:
        backlinks_by_obs[row["corp_observation_id"]].append(row)
    assets["source_row_graph_backlinks.jsonl"] = [
        {"source_row_id": row["source_row_id"],
         "corp_observation_id": obs_by_source[row["source_row_id"]]["corp_observation_id"],
         "article_id": row["article_id"],
         "fact_observations": sorted(backlinks_by_obs[
             obs_by_source[row["source_row_id"]]["corp_observation_id"]],
             key=lambda x: x["fact_observation_id"]),
         **projection["meta"]}
        for row in sorted(data["source_rows"], key=lambda x: x["source_row_id"])]
    for name, rows in assets.items():
        write_jsonl(output_dir / name, rows)
    slice_counts = {}
    for corp, value in projection["company_slices"].items():
        folder = output_dir / "corp_slices" / hashlib.sha256(corp.encode("utf-8")).hexdigest()[:16]
        folder.mkdir(parents=True, exist_ok=True)
        write_jsonl(folder / "nodes.jsonl", value["nodes"])
        write_jsonl(folder / "edges.jsonl", value["edges"])
        (folder / "slice_manifest.json").write_text(json.dumps({
            **projection["meta"], "corp_id": corp,
            "denominator_node_ids": value["denominator_node_ids"], **value["counts"]},
            ensure_ascii=False, indent=2), encoding="utf-8")
        slice_counts[corp] = value["counts"]
    report = {**projection["meta"], **projection["reconciliation"],
              "corp_slices": slice_counts,
              "asset_sha256": {name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest()
                               for name in assets}}
    (output_dir / "graph_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def build_graph_v2(input_dir: Path, output_dir: Path, *, run_id: str,
                   fixture_only: bool = False) -> dict:
    """P1-v1.1 graph path; all gates run before writing any output."""
    entities = read_jsonl(input_dir / "entities.jsonl")
    identities = read_jsonl(input_dir / "identity_decisions.jsonl")
    facts = read_jsonl(input_dir / "facts.jsonl")
    decision_events = read_jsonl(input_dir / "decision_events.jsonl")
    mentions = read_jsonl(input_dir / "mentions.jsonl")
    identity_events = read_jsonl(input_dir / "identity_events.jsonl")
    registry_events = read_jsonl(input_dir / "external_identity_registry.jsonl")
    if not fixture_only:
        for filename in ("entities.jsonl", "identity_decisions.jsonl", "facts.jsonl",
                         "predicate_kb.jsonl", "decision_events.jsonl", "mentions.jsonl",
                         "identity_events.jsonl", "external_identity_registry.jsonl"):
            if not (input_dir / filename).exists():
                raise ValueError(f"正式图缺输入账: {filename}")
    predicates = read_jsonl(input_dir / "predicate_kb.jsonl")
    approved = set()
    approved_specs = {}
    seen_predicates = set()
    for item in predicates:
        predicate_id = item.get("predicate_id")
        if not predicate_id or predicate_id in seen_predicates:
            raise ValueError("谓词 KB ID 缺失或重复")
        seen_predicates.add(predicate_id)
        status = item.get("review_status")
        if status == "approved" or (fixture_only and status == "fixture_approved"):
            if not fixture_only:
                required = ("canonical_name", "definition", "upper_class", "allowed_head_types",
                            "allowed_tail_types", "direction", "positive_examples",
                            "negative_examples", "allowed_expressions", "exclusion_context",
                            "modality_policy", "industry_scope", "version", "decision_id")
                if any(item.get(field) in (None, "", []) for field in required):
                    raise ValueError(f"已审谓词 KB 条目不完整: {predicate_id}")
            approved.add(predicate_id)
            approved_specs[predicate_id] = item
    projection = project_graph(entities, identities, facts, approved,
                               run_id=run_id, fixture_only=fixture_only,
                               decision_events=decision_events, mentions=mentions,
                               identity_events=identity_events,
                               external_registry_events=registry_events,
                               predicate_specs=approved_specs)
    slices, slice_report = company_slices(projection["nodes"], projection["edges"])
    report = {**projection["reconciliation"], **slice_report,
              "run_id": run_id, "contract_version": CONTRACT_VERSION,
              "fixture_only": fixture_only}
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "nodes.jsonl", projection["nodes"])
    write_jsonl(output_dir / "graph_edges.jsonl", projection["edges"])
    for corp, data in slices.items():
        # Use a stable digest rather than an untrusted corp string as a path.
        import hashlib
        folder = output_dir / "corp_slices" / hashlib.sha256(corp.encode("utf-8")).hexdigest()[:16]
        folder.mkdir(parents=True, exist_ok=True)
        write_jsonl(folder / "nodes.jsonl", data["nodes"])
        write_jsonl(folder / "edges.jsonl", data["edges"])
        (folder / "slice_manifest.json").write_text(json.dumps({"corp_id": corp,
            "denominator_node_ids": data["denominator_node_ids"], **data["counts"]},
            ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "graph_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def build_graph(input_dir: Path, output_dir: Path) -> dict:
    entities = read_jsonl(input_dir / "entities.jsonl")
    edges = read_jsonl(input_dir / "edges.jsonl")
    contexts = read_jsonl(input_dir / "context_window.jsonl")
    context_index = {(row.get("canonical_id"), row.get("news_id"), row.get("s_0")): row
                     for row in contexts}
    output_dir.mkdir(parents=True, exist_ok=True)
    nodes = {}
    mentions = defaultdict(list)
    for rec in entities:
        eid = rec["canonical_id"]
        if eid in nodes:
            if (nodes[eid]["corp_id"], nodes[eid]["entity_type"]) != (rec.get("corp_id"), rec.get("type")):
                raise ValueError(f"同一节点 ID 的企业或类型冲突: {eid}")
        else:
            nodes[eid] = {
                "entity_id": eid, "corp_id": rec.get("corp_id"),
                "canonical_name": rec.get("canonical_name"), "entity_type": rec.get("type"),
                "concept_label": rec.get("concept_label"), "specific_label": rec.get("specific_label"),
                "broad_label": rec.get("broad_label"), "concept_scope": rec.get("concept_scope"),
                "is_third_party": rec.get("is_third_party"),
                "observed_in_corp": rec.get("observed_in_corp"),
                "is_precise_tech": rec.get("is_precise_tech"),
                "is_digital": rec.get("is_digital"),
            }
        context = context_index.get((eid, rec.get("news_id"), rec.get("evidence_full_sent")))
        mentions[eid].append({
            "entity_id": eid, "news_id": rec.get("news_id"),
            "article_id": rec.get("article_id"), "surface_form": rec.get("mention_name"),
            "entity_type": rec.get("type"), "evidence": rec.get("evidence_full_sent"),
            "source_text": rec.get("source_text"),
            "context_window": {key: context.get(key) for key in
                               ("s_minus1", "s_0", "s_plus1")} if context else None,
            "source": rec.get("source"), "source_aliases": rec.get("source_aliases"),
            "news_link": rec.get("news_link"), "news_title": rec.get("news_title"),
            "published_at": rec.get("published_at"), "paragraph_id": rec.get("paragraph_id"),
            "industry": rec.get("industry"), "value": rec.get("value"),
        })
    for eid, node in nodes.items():
        node["mention_count"] = len(mentions[eid])
        node["article_count"] = len({m["article_id"] for m in mentions[eid] if m["article_id"]})
    edge_out = []
    keys = set()
    for rec in edges:
        predicate = rec.get("predicate")
        if predicate in FORBIDDEN or rec.get("pred_raw") in FORBIDDEN:
            raise ValueError(f"禁止的人造边: {predicate}")
        sid, oid = rec["subject_canonical_id"], rec["object_canonical_id"]
        if sid not in nodes or oid not in nodes:
            raise ValueError(f"悬空边: {sid} -> {oid}")
        if sid == oid:
            continue
        key = (sid, predicate, oid, rec.get("article_id"))
        if key in keys:
            continue
        keys.add(key)
        edge_out.append({
            "head_id": sid, "tail_id": oid, "predicate": predicate,
            "pred_raw": rec.get("pred_raw"),
            "predicate_class": rec.get("predicate_class"),
            "predicate_legacy_bucket": rec.get("predicate_legacy_bucket"),
            "predicate_norm_status": rec.get("predicate_norm_status"),
            "predicate_pending": rec.get("predicate_pending"),
            "corp_id": rec.get("company"),
            "article_id": rec.get("article_id"), "news_id": rec.get("news_id"),
            "source": rec.get("source"), "evidence": rec.get("evidence_full_sent"),
            "source_text": rec.get("source_text"), "source_aliases": rec.get("source_aliases"),
            "news_link": rec.get("news_link"), "news_title": rec.get("news_title"),
            "published_at": rec.get("published_at"), "paragraph_id": rec.get("paragraph_id"),
            "industry": rec.get("industry"), "value": rec.get("value"),
        })
    write_jsonl(output_dir / "nodes.jsonl", list(nodes.values()))
    write_jsonl(output_dir / "graph_mentions.jsonl",
                [mention for group in mentions.values() for mention in group])
    text_rows = []
    for eid, node in nodes.items():
        facts = list(dict.fromkeys(
            str(m["evidence"]) for m in mentions[eid] if m.get("evidence")))
        text_rows.append({
            "entity_id": eid, "canonical_name": node["canonical_name"],
            "entity_type": node["entity_type"], "concept_label": node["concept_label"],
            "text": "；".join([node["canonical_name"], node["entity_type"], *facts]),
            "source_news_ids": sorted({m["news_id"] for m in mentions[eid] if m["news_id"]}),
        })
    write_jsonl(output_dir / "node_text.jsonl", text_rows)
    write_jsonl(output_dir / "graph_edges.jsonl", edge_out)
    corp_ids = sorted({node["corp_id"] for node in nodes.values() if node["corp_id"] is not None})
    slice_stats = {}
    for corp in corp_ids:
        own = {eid for eid, node in nodes.items() if node["corp_id"] == corp}
        own_nodes = [nodes[eid] for eid in sorted(own)]
        own_edges = [e for e in edge_out if e["head_id"] in own and e["tail_id"] in own]
        child = output_dir / "corp_slices" / str(corp)
        child.mkdir(parents=True, exist_ok=True)
        write_jsonl(child / "nodes.jsonl", own_nodes)
        write_jsonl(child / "edges.jsonl", own_edges)
        slice_stats[str(corp)] = {"nodes": len(own_nodes), "edges": len(own_edges)}
    report = {
        "nodes": len(nodes), "edges": len(edge_out), "external_nodes": sum(n["corp_id"] is None for n in nodes.values()),
        "unclassified_edges": sum(e["predicate_class"] is None for e in edge_out),
        "corp_slices": slice_stats,
    }
    (output_dir / "graph_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--run-id", help="P1-v1.1 派生代次；提供时启用严格合同图")
    p.add_argument("--fixture-only", action="store_true", help="只在脱敏 fixture 中接受 fixture_approved")
    p.add_argument("--p1-v1-2", action="store_true", help="按正式 P1-v1.2 接口构图")
    p.add_argument("--decision-cutoff-seq", type=int, help="v1.2 事件账截止序号")
    args = p.parse_args()
    if args.p1_v1_2:
        result = build_graph_v1_2(args.input_dir, args.output_dir,
                                  fixture_only=args.fixture_only,
                                  cutoff_seq=args.decision_cutoff_seq)
    elif args.run_id:
        result = build_graph_v2(args.input_dir, args.output_dir, run_id=args.run_id,
                                fixture_only=args.fixture_only)
    else:
        result = build_graph(args.input_dir, args.output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
