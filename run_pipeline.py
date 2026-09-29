#!/usr/bin/env python3
"""Single entry point for preparation, extraction, validation, and graph export."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from prepare_input import prepare
from sample_stratified import stratified_sample

ROOT = Path(__file__).resolve().parent
SOURCE_SUFFIXES = {".csv", ".xlsx", ".xlsm"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def make_manifest(paths: list[Path], config: Path, limit: int | None,
                  encoder_model: str | None, judge_disambiguation: bool) -> dict:
    code_paths = sorted([*ROOT.glob("*.py"), *ROOT.glob("configs/*.json"),
                         *ROOT.glob("configs/*.yaml")])
    return {
        "schema_version": 1,
        "code": {p.relative_to(ROOT).as_posix(): sha256(p) for p in code_paths},
        "input": {str(p.resolve()): sha256(p) for p in paths},
        "endpoint_config": {str(config.resolve()): sha256(config)},
        "limit_articles": limit,
        "encoder_model": encoder_model,
        "judge_disambiguation": judge_disambiguation,
        "python": sys.version.split()[0],
    }


def run_step(name: str, script: str, arguments: list[str], work_dir: Path) -> dict:
    python_binary = sys.executable if Path(sys.executable).is_file() else shutil.which("python")
    if not python_binary:
        raise RuntimeError("找不到可执行的 Python 解释器")
    cmd = [python_binary, str(ROOT / script), *arguments]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                            encoding="utf-8", errors="replace")
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / f"{name}.stdout.log").write_text(result.stdout, encoding="utf-8")
    (work_dir / f"{name}.stderr.log").write_text(result.stderr, encoding="utf-8")
    return {"name": name, "returncode": result.returncode,
            "stdout_log": str(work_dir / f"{name}.stdout.log"),
            "stderr_log": str(work_dir / f"{name}.stderr.log")}


def run_company(csv_path: Path, out_dir: Path, config: Path,
                limit: int | None, encoder_model: str | None,
                judge_disambiguation: bool,
                identity_ok: Callable[[], bool] | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    if limit is not None:
        # 分层采样：按 硬业务75%/软性25% 比例抽取，贴近全量分布。
        # 详见 sample_stratified.py 设计约束；seed=42 保证可复现。
        sample_dir = out_dir / "sample_input"
        sample_dir.mkdir(exist_ok=True)
        sample_path = sample_dir / csv_path.name
        with csv_path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            fieldnames = list(reader.fieldnames or [])
            all_rows = [dict(r) for r in reader]
        company = csv_path.stem
        picked = stratified_sample(all_rows, n=limit, hard_frac=0.75,
                                   base_seed=42, company=company)
        from sample_stratified import is_extractable, is_placeholder_body, is_soft_title
        bodies = [row.get("新闻正文", "") or "" for row in all_rows]
        sample_audit = {
            "input_rows": len(all_rows),
            "eligible_rows": sum(is_extractable(row) for row in all_rows),
            "skipped_placeholder": sum(is_placeholder_body(body) for body in bodies),
            "skipped_empty_body": sum(not body.strip() for body in bodies),
            "requested_rows": limit,
            "selected_rows": len(picked),
            "selected_hard": sum(not is_soft_title(row.get("新闻标题", "")) for row in picked),
            "selected_soft": sum(is_soft_title(row.get("新闻标题", "")) for row in picked),
            "selected_news_ids": [row.get("_news_id") for row in picked],
        }
        (sample_dir / "sample_audit.json").write_text(
            json.dumps(sample_audit, ensure_ascii=False, indent=2), encoding="utf-8")
        with sample_path.open("w", encoding="utf-8-sig", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=fieldnames)
            writer.writeheader()
            for row in picked:
                writer.writerow({k: row.get(k, "") for k in fieldnames})
        csv_path = sample_path
    logs = out_dir / "logs"
    stages = []

    def step(name: str, script: str, *args: str) -> int:
        if identity_ok is not None and not identity_ok():
            logs.mkdir(parents=True, exist_ok=True)
            message = "运行期间代码、配置、输入或解释器版本发生变化；停止后续阶段。"
            error_path = logs / f"{name}.stderr.log"
            error_path.write_text(message + "\n", encoding="utf-8")
            stages.append({"name": name, "returncode": 97,
                           "stdout_log": "", "stderr_log": str(error_path)})
            print(f"[{csv_path.stem}] {name}: VERSION_CHANGED", flush=True)
            return 97
        result = run_step(name, script, list(args), logs)
        stages.append(result)
        print(f"[{csv_path.stem}] {name}: {result['returncode']}", flush=True)
        return result["returncode"]

    def failed_status(default: str = "PIPELINE_FAILED") -> dict:
        status = "VERSION_CHANGED" if stages[-1]["returncode"] == 97 else default
        return {"company": csv_path.stem, "status": status, "stages": stages}

    extract_args = ["--csv", str(csv_path), "--out-dir", str(out_dir),
                    "--config", str(config)]
    if step("extract", "extract_batch.py", *extract_args) != 0:
        return failed_status("EXTRACTION_FAILED")
    if step("normalize", "normalize_pred.py", "--edges", str(out_dir / "edges.jsonl"),
            "--stats-out", str(out_dir / "pred_norm_stats.json")) != 0:
        return failed_status()
    validated = out_dir / "validated"
    if step("refine", "refine_output.py", "--input-dir", str(out_dir),
            "--csv", str(csv_path), "--output-dir", str(validated)) != 0:
        return failed_status("REFINE_FAILED")
    if step("context", "build_context.py", "--entities", str(validated / "entities.jsonl"),
            "--csv", str(csv_path), "--out", str(validated / "context_window.jsonl")) != 0:
        return failed_status()
    audit_path = validated / "strict_audit.json"
    audit_path.unlink(missing_ok=True)
    audit_rc = step("strict_audit", "strict_audit.py", "--data-dir", str(validated),
                    "--csv", str(csv_path), "--report-json", str(audit_path))
    if audit_rc == 97:
        return failed_status()
    if not audit_path.is_file():
        return {"company": csv_path.stem, "status": "AUDIT_MISSING", "stages": stages}
    try:
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        status = audit["status"]
    except (OSError, ValueError, KeyError, TypeError):
        return {"company": csv_path.stem, "status": "AUDIT_INVALID", "stages": stages}
    if status == "FAIL":
        return {"company": csv_path.stem, "status": "FAIL", "stages": stages,
                "strict_audit": str(audit_path)}
    if status not in {"PASS", "REVIEW_REQUIRED"} or audit_rc != (0 if status == "PASS" else 2):
        return {"company": csv_path.stem, "status": "AUDIT_INVALID", "stages": stages,
                "strict_audit": str(audit_path)}
    if step("graph", "build_global_graph.py", "--input-dir", str(validated),
            "--output-dir", str(out_dir / "graph")) != 0:
        return failed_status()
    if step("kge_export", "export_kge.py", "--graph-dir", str(out_dir / "graph"),
            "--output-dir", str(out_dir / "kge_export")) != 0:
        return failed_status()
    contract_path = validated / "graph_contract.json"
    contract_path.unlink(missing_ok=True)
    if step("graph_contract", "verify_graph_export.py",
            "--validated-dir", str(validated), "--graph-dir", str(out_dir / "graph"),
            "--kge-dir", str(out_dir / "kge_export"),
            "--report", str(contract_path)) != 0:
        return failed_status()
    if not contract_path.is_file():
        return {"company": csv_path.stem, "status": "GRAPH_CONTRACT_MISSING", "stages": stages}
    try:
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        if contract.get("status") != "PASS" or contract.get("issues"):
            return {"company": csv_path.stem, "status": "GRAPH_CONTRACT_FAILED", "stages": stages}
    except (OSError, ValueError, AttributeError):
        return {"company": csv_path.stem, "status": "GRAPH_CONTRACT_FAILED", "stages": stages}
    if step("quality_inspection", "review_quality.py",
            "--validated-dir", str(validated), "--graph-dir", str(out_dir / "graph"),
            "--report", str(validated / "quality_inspection.json")) != 0:
        return failed_status()
    disambiguation_args = ["--entities", str(validated / "entities.jsonl"),
                           "--out", str(validated / "disambiguation_candidates.csv")]
    if encoder_model:
        disambiguation_args.extend(["--encoder-model", encoder_model])
    if judge_disambiguation:
        disambiguation_args.extend(["--judge-config", str(config)])
    if step("disambiguation", "disambiguation.py", *disambiguation_args) != 0:
        return failed_status()
    return {"company": csv_path.stem, "status": status, "stages": stages,
            "strict_audit": str(audit_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="源 CSV/XLSX 或其目录")
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--p1-v1-2", action="store_true",
                        help="显式启用 P1-v1.2 同代入口；旧路径不自动升版")
    parser.add_argument("--fixture-trace", type=Path,
                        help="仅 v1.2 无模型合成闭环；输入为 P1 合同 trace")
    parser.add_argument("--original-r5-loader", type=Path,
                        help="仅合成模式，使用原 R5 load_v7.py 真读输出并确认合成门禁")
    parser.add_argument("--prior-generation", type=Path,
                        help="正式 v1.2 prepare 的前代只读目录，用于逐条 ID 迁移")
    parser.add_argument("--h04-cases", type=Path,
                        help="可选 H04 旧记录号和源跨度桥接输入")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "llm_endpoint.yaml")
    parser.add_argument("--company", action="append", help="限定公司，可重复指定")
    parser.add_argument("--limit-articles", type=int, help="每公司分层抽取至多 N 篇可抽取正文")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--encoder-model", help="阶段 3 L2 编码器名称或模型权重路径")
    parser.add_argument("--judge-disambiguation", action="store_true",
                        help="对候选执行 L3 上下文模型复判；建议仅试跑使用")
    args = parser.parse_args()
    if args.p1_v1_2:
        from contracts.validate_v1_2_fixture import REAL_INPUT_SHA256
        from v1_2_integration import _project_output, run_fixture, validate_prepared
        out_root = _project_output(args.output_root)
        if args.fixture_trace:
            if args.input or args.prior_generation or not args.prepare_only:
                parser.error("v1.2 fixture requires --prepare-only and no real input/prior generation")
            report = run_fixture(args.fixture_trace.resolve(), out_root,
                                 original_r5_loader=args.original_r5_loader)
            print(json.dumps(report, ensure_ascii=False))
            return 0
        if args.input is None or not args.prepare_only or args.prior_generation is None:
            parser.error("v1.2 real mode currently requires --input, --prior-generation, --prepare-only; no model call")
        if not args.input.is_file():
            parser.error("v1.2 real prepare needs the single frozen source CSV")
        if args.original_r5_loader:
            parser.error("original R5 loader probe only applies to synthetic fixture mode")
        if args.input.suffix.lower() != ".csv" or sha256(args.input) != REAL_INPUT_SHA256:
            parser.error("v1.2 real prepare requires the frozen authority CSV SHA256")
        if args.limit_articles or args.company or args.encoder_model or args.judge_disambiguation:
            parser.error("v1.2 prepare uses full source rows; sampling occurs after qualification")
        paths = [args.input.resolve()]
        report = prepare(paths, out_root, namespace="real:triple-260929",
                         prior_generation=args.prior_generation,
                         h04_cases=args.h04_cases)
        report["i1_prepare_audit"] = validate_prepared(out_root)
        print(json.dumps(report, ensure_ascii=False))
        return 0
    if args.fixture_trace or args.prior_generation or args.h04_cases or args.original_r5_loader:
        parser.error("v1.2 options require --p1-v1-2")
    if args.input is None:
        parser.error("--input is required for legacy pipeline")
    if args.limit_articles is not None and args.limit_articles < 1:
        parser.error("--limit-articles 必须大于 0")
    paths = sorted(p for p in args.input.iterdir() if p.suffix.lower() in SOURCE_SUFFIXES
                   ) if args.input.is_dir() else [args.input]
    if args.company and args.input.is_dir():
        paths = [p for p in paths if p.stem in set(args.company)]
    if not paths or any(not p.is_file() for p in paths):
        parser.error("输入文件不存在，或没有匹配的公司文件")
    if not args.prepare_only and not args.config.is_file():
        parser.error(f"模型配置不存在: {args.config}")
    out_root = args.output_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = make_manifest(paths, args.config, args.limit_articles,
                             args.encoder_model, args.judge_disambiguation
                             ) if args.config.exists() else {}
    def identity_ok() -> bool:
        return make_manifest(paths, args.config, args.limit_articles,
                             args.encoder_model, args.judge_disambiguation) == manifest
    manifest_path = out_root / "run_manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("identity") != manifest:
            parser.error("输出目录已用于不同代码、输入或试跑范围；请指定新的 --output-root")
    else:
        manifest_path.write_text(json.dumps({
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "identity": manifest,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    prepared = out_root / "prepared"
    prep_report = prepare(paths, prepared)
    print(json.dumps(prep_report, ensure_ascii=False), flush=True)
    if args.prepare_only:
        return 0
    selected = sorted(prepared.glob("*.csv"))
    if args.company:
        selected = [p for p in selected if p.stem in set(args.company)]
    results = []
    for path in selected:
        result = run_company(path, out_root / "companies" / path.stem,
                             args.config.resolve(), args.limit_articles,
                             args.encoder_model, args.judge_disambiguation,
                             identity_ok=identity_ok)
        results.append(result)
        if result["status"] == "VERSION_CHANGED":
            break
    (out_root / "run_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return 1 if any(x["status"] in {"EXTRACTION_FAILED", "REFINE_FAILED",
                                   "PIPELINE_FAILED", "AUDIT_MISSING", "AUDIT_INVALID",
                                   "GRAPH_CONTRACT_MISSING", "GRAPH_CONTRACT_FAILED",
                                   "VERSION_CHANGED", "FAIL"}
                    for x in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
