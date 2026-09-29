"""No-model P1-v1.2 assembly gates for I1. Legacy entry points stay separate."""

from __future__ import annotations

import json
from pathlib import Path

from contracts.v1_2_identity import CONTRACT, sha256_bytes, stable_id
from contracts.validate_v1_2_fixture import load_and_validate
from raw_trace_v1_2 import read_jsonl, validate_generation

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent


def _project_output(path: Path) -> Path:
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(PROJECT.resolve()):
        raise ValueError("I1 outputs must stay under the D-root project")
    return resolved


def _index(rows: list[dict], key: str) -> dict[str, dict]:
    found = {row[key]: row for row in rows}
    if len(found) != len(rows):
        raise ValueError(f"duplicate {key}")
    return found


def inverse_provenance(data: dict) -> dict:
    """Check every exported path and provide both source→row and row→source."""
    sources = _index(data["source_rows"], "source_row_id")
    observations = _index(data["corp_observations"], "corp_observation_id")
    articles = _index(data["articles"], "article_id")
    facts = _index(data["fact_occurrences"], "fact_occurrence_id")
    evidence = _index(data["evidence"], "evidence_id")
    bridges = _index(data["fact_observations"], "fact_observation_id")
    decisions = _index(data["decision_events"], "decision_id")
    edges = _index(data["graph_edges"], "graph_edge_id")
    by_pair = {(b["fact_occurrence_id"], b["corp_observation_id"]): b
               for b in bridges.values()}
    if len(by_pair) != len(bridges):
        raise ValueError("duplicate fact-observation pair")
    rows_to_sources: dict[int, list[str]] = {}
    sources_to_rows: dict[str, set[int]] = {source_id: set() for source_id in sources}
    physical = data["r5_export"]
    if len(data["r5_row_ledger"]) != len(physical):
        raise ValueError("R5 row ledger count mismatch")
    for row in data["r5_row_ledger"]:
        number = row["export_row_index"]
        if type(number) is not int or number < 0 or number >= len(physical) or number in rows_to_sources:
            raise ValueError("R5 row index duplicate or out of range")
        if physical[number] != [row["head"], row["predicate"], row["tail"]]:
            raise ValueError("R5 physical row mismatch")
        if row["artifact_sha256"] != data["r5_artifact_sha256"]:
            raise ValueError("R5 row artifact digest mismatch")
        if row["split_group_key"] != stable_id("split_group", *physical[number]) or not row[
                "provenance_paths"]:
            raise ValueError("R5 split or provenance missing")
        linked = set()
        for path in row["provenance_paths"]:
            source = sources[path["source_row_id"]]
            observation = observations[path["corp_observation_id"]]
            article = articles[path["article_id"]]
            fact = facts[path["fact_occurrence_id"]]
            ev = evidence[path["evidence_id"]]
            bridge = by_pair[(fact["fact_occurrence_id"], observation["corp_observation_id"])]
            edge = edges[path["graph_edge_id"]]
            if (observation["source_row_id"] != source["source_row_id"] or
                    source["article_id"] != article["article_id"] or
                    observation["article_id"] != article["article_id"] or
                    fact["article_id"] != article["article_id"] or
                    ev["article_id"] != article["article_id"] or
                    bridge["source_row_id"] != source["source_row_id"] or
                    bridge["relevance_status"] != "relevant" or
                    edge["canonical_fact_key"] != path["canonical_fact_key"] or
                    [edge["head"], edge["predicate"], edge["tail"]] != physical[number] or
                    path["fact_decision_id"] not in decisions or
                    path["relevance_decision_id"] not in decisions or
                    bridge["decision_id"] != path["relevance_decision_id"]):
                raise ValueError("R5 path fails source/observation/fact/evidence/decision join")
            linked.add(source["source_row_id"])
            sources_to_rows[source["source_row_id"]].add(number)
        if "source_row_ids" in row and linked != set(row["source_row_ids"]):
            raise ValueError("R5 row source ID union differs from paths")
        rows_to_sources[number] = sorted(linked)
    if set(rows_to_sources) != set(range(len(physical))):
        raise ValueError("R5 physical row without ledger")
    return {"source_to_r5_rows": {k: sorted(v) for k, v in sources_to_rows.items()},
            "r5_row_to_sources": rows_to_sources}


def validate_prepared(directory: Path) -> dict:
    """Validate the P2 no-model source generation without approving semantics."""
    directory = Path(directory)
    manifest = json.loads((directory / "generation_manifest.json").read_text(encoding="utf-8"))
    validate_generation({**manifest, "fixture_namespace": manifest.get("fixture_namespace")})
    if manifest.get("contract_version") != CONTRACT or manifest.get("code_dirty"):
        raise ValueError("prepare generation is dirty or legacy")
    for name, digest in manifest["artifact_sha256"].items():
        if sha256_bytes((directory / name).read_bytes()) != digest:
            raise ValueError(f"prepared artifact SHA changed: {name}")
    sources = read_jsonl(directory / "source_rows.jsonl")
    observations = read_jsonl(directory / "corp_observations.jsonl")
    qualifications = read_jsonl(directory / "article_qualifications.jsonl")
    articles = read_jsonl(directory / "articles.jsonl")
    sentences = read_jsonl(directory / "sentences.jsonl")
    bodies = _index(read_jsonl(directory / "source_bodies.jsonl"), "source_row_id")
    source_by_id = _index(sources, "source_row_id")
    observation_by_id = _index(observations, "corp_observation_id")
    qualification_by_source = _index(qualifications, "source_row_id")
    article_by_id = _index(articles, "article_id")
    if not (len(sources) == len(observations) == len(qualifications) == len(bodies)):
        raise ValueError("P2 source/observation/qualification conservation failed")
    if {q["status"] for q in qualifications} - {"extractable", "duplicate", "skipped", "review_input"}:
        raise ValueError("P2 qualification outside four states")
    for source_id, source in source_by_id.items():
        obs = observation_by_id[source["corp_observation_id"]]
        qual = qualification_by_source[source_id]
        if (obs["source_row_id"] != source_id or
                obs["article_id"] != source["article_id"] or
                qual["article_id"] != source["article_id"] or
                sha256_bytes(bodies[source_id]["body"].encode("utf-8")) != source["body_sha256"]):
            raise ValueError("P2 source/observation/qualification/body mismatch")
        if source["article_id"] is not None and source["article_id"] not in article_by_id:
            raise ValueError("P2 article foreign key missing")
    for sentence in sentences:
        article = article_by_id[sentence["article_id"]]
        body = bodies[article["primary_source_row_id"]]["body"]
        if body[sentence["start"]:sentence["end"]] != sentence["text"]:
            raise ValueError("P2 sentence span does not round-trip")
    return {"run_id": manifest["run_id"], "source_rows": len(sources),
            "corp_observations": len(observations), "articles": len(articles),
            "sentences": len(sentences), "qualification_counts": manifest["article_counts"]}


def run_fixture(trace_path: Path, output_root: Path) -> dict:
    """Exercise P1/P4/P5 no-model synthetic graph and compare independent outputs."""
    output_root = _project_output(output_root)
    if not any("synthetic" in part.lower() or "fixture" in part.lower()
               for part in output_root.parts):
        raise ValueError("synthetic output must be isolated by path")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError("v1.2 synthetic generation already exists")
    counts = load_and_validate(trace_path)
    data = json.loads(Path(trace_path).read_text(encoding="utf-8"))
    inverse = inverse_provenance(data)
    try:
        from build_global_graph import build_graph_v1_2
        from export_kge import export_v1_2
        from r5_adapter import write_export_v1_2
    except ImportError as exc:
        raise RuntimeError("P4/P5 v1.2 branches must be integrated before G1") from exc
    graph_dir = output_root / "graph"
    r5_dir = output_root / "p4_r5"
    adapter_dir = output_root / "p5_r5"
    graph = build_graph_v1_2(trace_path, graph_dir, fixture_only=True)
    p4 = export_v1_2(graph_dir, r5_dir, fixture_only=True)
    p5 = write_export_v1_2(data, adapter_dir, fixture_only=True)
    expected = (Path(trace_path).parent / "r5_v1_2.json").read_bytes()
    if ((r5_dir / "r5_export.json").read_bytes() != expected or
            (adapter_dir / "r5_v1_2.json").read_bytes() != expected):
        raise ValueError("P1/P4/P5 R5 physical JSON differs")
    report = {"fixture_counts": counts, "inverse": inverse,
              "graph_edges": graph["global_edges"], "p4_r5_rows": p4["r5_rows"],
              "p5_r5_rows": p5["counts"]["r5_rows"],
              "r5_artifact_sha256": sha256_bytes(expected)}
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "i1_g1_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
