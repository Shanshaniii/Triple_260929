#!/usr/bin/env python3
"""Reapply current rules to immutable raw extraction without another model run."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from run_pipeline import run_step

RAW_FILES = ("entities.jsonl", "edges.jsonl", "dropped_edges.jsonl",
             "model_outputs.jsonl", "stats.json", "llm_request_journal.jsonl")


def reprocess(raw_dir: Path, csv_path: Path, output_dir: Path) -> dict:
    if not raw_dir.is_dir() or not csv_path.is_file():
        raise FileNotFoundError("原始抽取目录或输入 CSV 不存在")
    if raw_dir.resolve() == output_dir.resolve():
        raise ValueError("重处理输出不得覆盖原始抽取")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("重处理输出目录必须为空，避免混入旧版本产物")
    output_dir.mkdir(parents=True, exist_ok=True)
    copied = output_dir / "raw_copy"
    copied.mkdir(exist_ok=True)
    for name in RAW_FILES:
        source = raw_dir / name
        if source.exists():
            shutil.copy2(source, copied / name)
    checkpoint = raw_dir / "checkpoint" / "done_news_ids.txt"
    if checkpoint.exists():
        (output_dir / "checkpoint").mkdir(exist_ok=True)
        shutil.copy2(checkpoint, output_dir / "checkpoint" / checkpoint.name)
    if not (copied / "entities.jsonl").exists():
        (copied / "entities.jsonl").touch()
    if not (copied / "edges.jsonl").exists():
        (copied / "edges.jsonl").touch()
    steps = []
    logs = output_dir / "logs"

    def step(name: str, script: str, *args: str) -> None:
        result = run_step(name, script, list(args), logs)
        steps.append(result)
        if result["returncode"] and name != "strict_audit":
            raise RuntimeError(f"{name} 失败，详见 {result['stderr_log']}")

    step("normalize", "normalize_pred.py", "--edges", str(copied / "edges.jsonl"),
         "--stats-out", str(copied / "pred_norm_stats.json"))
    validated = output_dir / "validated"
    step("refine", "refine_output.py", "--input-dir", str(copied), "--csv", str(csv_path),
         "--output-dir", str(validated))
    step("context", "build_context.py", "--entities", str(validated / "entities.jsonl"),
         "--csv", str(csv_path), "--out", str(validated / "context_window.jsonl"))
    audit_path = validated / "strict_audit.json"
    step("strict_audit", "strict_audit.py", "--data-dir", str(validated),
         "--csv", str(csv_path), "--report-json", str(audit_path))
    if not audit_path.is_file():
        raise RuntimeError("严格审计未生成报告，停止图与 KGE 导出")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    status = audit.get("status")
    audit_rc = steps[-1]["returncode"]
    if status == "FAIL" or status not in {"PASS", "REVIEW_REQUIRED"}:
        raise RuntimeError(f"严格审计状态 {status!r}，停止图与 KGE 导出")
    if audit_rc != (0 if status == "PASS" else 2):
        raise RuntimeError(f"严格审计退出码 {audit_rc} 与状态 {status!r} 不一致")
    graph = output_dir / "graph"
    step("graph", "build_global_graph.py", "--input-dir", str(validated),
         "--output-dir", str(graph))
    step("kge_export", "export_kge.py", "--graph-dir", str(graph),
         "--output-dir", str(output_dir / "kge_export"))
    step("graph_contract", "verify_graph_export.py", "--validated-dir", str(validated),
         "--graph-dir", str(graph), "--kge-dir", str(output_dir / "kge_export"),
         "--report", str(validated / "graph_contract.json"))
    step("quality_inspection", "review_quality.py", "--validated-dir", str(validated),
         "--graph-dir", str(graph),
         "--report", str(validated / "quality_inspection.json"))
    step("disambiguation", "disambiguation.py",
         "--entities", str(validated / "entities.jsonl"),
         "--out", str(validated / "disambiguation_candidates.csv"))
    report = {"raw_dir": str(raw_dir.resolve()), "output_dir": str(output_dir.resolve()),
              "model_calls": 0, "status": status,
              "steps": steps}
    (output_dir / "reprocess_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    report = reprocess(args.raw_dir, args.csv, args.output_dir)
    print(json.dumps({"model_calls": 0, "output_dir": report["output_dir"],
                      "status": report["status"],
                      "steps": {step["name"]: step["returncode"] for step in report["steps"]}},
                     ensure_ascii=False))
    return 1 if report["status"] in {"FAIL", "AUDIT_MISSING"} else 0


if __name__ == "__main__":
    raise SystemExit(main())
