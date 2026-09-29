#!/usr/bin/env python3
"""Prepare immutable P1 input ledgers and qualified company CSVs without a model.

Each output directory is one generation. Existing files are never overwritten.
The 1-based ``row_number`` counts CSV/XLSX data records, not physical text lines.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from input_ledger import (CORP_OBSERVATION_VERSION, QUALIFICATION_EVENT_KEY_VERSION,
                          InputPolicy, Qualification, assert_input_conservation,
                          observation_source_context, qualification_record)
from quality_rules import article_key, stable_url
from source_anchor import (BOUNDARY_VERSION, ID_VERSION, MENTION_ANCHOR_VERSION,
                           body_sha256, split_source_sentences, stable_id)

REQUIRED = ("行业", "公司名称", "新闻日期", "新闻标题", "新闻正文")
FIELDS = (*REQUIRED, "新闻链接", "_news_id", "_article_id", "_source",
          "_source_aliases", "_original_file", "_original_row",
          "_source_row_id", "_qualification_status", "_qualification_decision_id",
          "_run_id", "_body_sha256")


def _source_for(link: str) -> str:
    from urllib.parse import urlsplit
    host = urlsplit(stable_url(link)).netloc.lower()
    if "weixin.qq.com" in host:
        return "公众号"
    return "网页待核" if host else "未知"


def iter_rows(path: Path, sheet: str | None = None) -> Iterator[tuple[int, dict[str, str]]]:
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            missing = set(REQUIRED) - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"{path} 缺少列: {sorted(missing)}")
            for index, row in enumerate(reader, 1):
                yield index, {str(k): "" if v is None else str(v)
                              for k, v in row.items() if k}
        return
    if path.suffix.lower() not in {".xlsx", ".xlsm"}:
        raise ValueError(f"不支持的输入格式: {path}")
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise RuntimeError("读取 Excel 需要安装 openpyxl") from exc
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        worksheet = workbook[sheet] if sheet else workbook.active
        iterator = worksheet.iter_rows(values_only=True)
        headers = [str(x or "").strip() for x in next(iterator)]
        missing = set(REQUIRED) - set(headers)
        if missing:
            raise ValueError(f"{path} / {worksheet.title} 缺少列: {sorted(missing)}")
        for index, values in enumerate(iterator, 1):
            if not any(x is not None and str(x).strip() for x in values):
                continue
            yield index, {key: str(value) if value is not None else ""
                          for key, value in zip(headers, values) if key}
    finally:
        workbook.close()


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(paths: list[Path], out_dir: Path, sheet: str | None = None,
            policy: InputPolicy | None = None) -> dict:
    policy = policy or InputPolicy()
    paths = sorted(Path(p).resolve() for p in paths)
    if not paths:
        raise ValueError("no input files")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"generation already exists: {out_dir}")
    input_hashes = {str(path): _sha256_file(path) for path in paths}
    generation_hash = (next(iter(input_hashes.values())) if len(paths) == 1 else
                       hashlib.sha256(json.dumps(input_hashes, sort_keys=True)
                                      .encode("utf-8")).hexdigest())
    created_at = datetime.now(timezone.utc).isoformat()
    run_id = stable_id("run", generation_hash, policy.version,
                       BOUNDARY_VERSION, created_at, uuid.uuid4().hex)
    source_rows: list[dict] = []
    source_bodies: list[dict] = []
    article_records: list[dict] = []
    qualifications: list[dict] = []
    decisions: list[dict] = []
    sentences: list[dict] = []
    legacy_manifest: list[dict] = []
    id_migration: list[dict] = []
    bodies: dict[str, str] = {}
    primary_by_body: dict[str, tuple[str, str, str]] = {}
    by_company: dict[str, list[dict]] = defaultdict(list)
    sources: dict[str, set[str]] = defaultdict(set)
    company_indices: dict[str, int] = defaultdict(int)
    article_corp_observations: dict[str, list[str]] = defaultdict(list)

    for path in paths:
        input_sha = input_hashes[str(path)]
        for row_number, raw in iter_rows(path, sheet):
            company = raw.get("公司名称", "").strip() or path.stem
            company_indices[company] += 1
            news_id = f"{company}_{company_indices[company]:04d}"
            body = raw.get("新闻正文", "")  # no strip, NFC, newline or whitespace rewrite
            body_hash = body_sha256(body)
            source_id = stable_id("src", input_sha, row_number)
            corp_id = stable_id("corp", company)
            observation_id = stable_id("obs", source_id, corp_id)
            source = _source_for(raw.get("新闻链接", ""))
            source_rows.append({
                "source_row_id": source_id, "input_sha256": input_sha,
                "row_number": row_number, "corp_observation_id": observation_id,
                "corp_id": corp_id, "source": source,
                "title": raw.get("新闻标题", ""),
                # Source CSV has local-looking dates without an explicit zone.
                "published_at": None,
                "published_at_missing_reason": "source_timezone_unspecified",
                "published_at_raw": raw.get("新闻日期", ""),
                "url": raw.get("新闻链接") or None,
                "body_sha256": body_hash,
                "body_ref": f"source_bodies.jsonl#{source_id}",
                "raw_columns": raw, "input_file": str(path),
            })
            source_bodies.append({"source_row_id": source_id, "body": body,
                                  "body_sha256": body_hash})
            bodies[source_id] = body
            if not body.strip():
                article_id = None
                primary_id = None
                verdict = Qualification("skipped", "empty_body")
            elif body_hash in primary_by_body:
                article_id, primary_id, primary_body = primary_by_body[body_hash]
                if primary_body != body:
                    raise ValueError("body SHA256 collision")
                verdict = Qualification("duplicate", "exact_body_duplicate")
                sources[article_id].add(source)
                article_corp_observations[article_id].append(observation_id)
            else:
                article_id = stable_id("art", body_hash)
                primary_id = source_id
                primary_by_body[body_hash] = (article_id, source_id, body)
                verdict = policy.classify(body, raw.get("新闻标题", ""),
                                          company, source_id)
                sources[article_id].add(source)
                article_corp_observations[article_id].append(observation_id)
                article_records.append({
                    "article_id": article_id, "primary_source_row_id": source_id,
                    "duplicate_group_key": stable_id("dup", body_hash),
                    "body_sha256": body_hash,
                    "body_ref": f"source_bodies.jsonl#{source_id}",
                    "body_length": len(body),
                    "sentence_boundary_version": BOUNDARY_VERSION,
                    "source_class": source, "source_class_version": "p2-source-url-v1",
                    "run_id": run_id, "contract_version": "P1-v1",
                    "source_event_key": source_id,
                })
                sentences.extend({**s, "run_id": run_id,
                                  "contract_version": "P1-v1",
                                  "source_event_key": source_id}
                                 for s in split_source_sentences(article_id, body))
            qualification, event = qualification_record(
                source_id, article_id, primary_id, verdict, policy.version, run_id)
            qualifications.append(qualification)
            decisions.append(event)
            legacy_manifest.append({
                "news_id": news_id, "company": company, "input_file": str(path),
                "input_row": row_number, "source_row_id": source_id,
                "corp_observation_id": observation_id, "article_id": article_id,
                "source": source, "news_link": stable_url(raw.get("新闻链接", "")),
                "news_title": raw.get("新闻标题", ""), "status": verdict.status,
                "reason_code": verdict.reason_code,
                "duplicate_of": primary_id if verdict.status == "duplicate" else None,
                "primary_source_row_id": primary_id,
            })
            id_migration.append({
                "old_namespace": "legacy-r2-preparation",
                "old_news_id": news_id,
                "old_article_key": (article_key(raw.get("新闻链接", ""), body.strip())
                                    if body.strip() else None),
                "new_source_row_id": source_id,
                "new_article_id": article_id,
                "mapping_scope": "input_row",
                "migration_reason": "P1 source-row and exact-body global article IDs",
                "run_id": run_id, "contract_version": "P1-v1",
            })
            if verdict.status == "extractable":
                cleaned = {field: raw.get(field, "") for field in REQUIRED}
                cleaned["公司名称"] = company
                cleaned["新闻链接"] = raw.get("新闻链接", "")
                cleaned.update({
                    "_news_id": news_id, "_article_id": article_id,
                    "_source": source, "_source_aliases": "",
                    "_original_file": str(path), "_original_row": str(row_number),
                    "_source_row_id": source_id,
                    "_qualification_status": verdict.status,
                    "_qualification_decision_id": qualification["decision_id"],
                    "_run_id": run_id, "_body_sha256": body_hash,
                })
                by_company[company].append(cleaned)

    source_by_observation = {r["corp_observation_id"]: r for r in source_rows}
    article_observation_records = [
        {"article_id": article_id, "corp_observation_ids": observations,
         "source_row_ids": [source_by_observation[obs]["source_row_id"]
                            for obs in observations],
         "run_id": run_id, "contract_version": "P1-v1"}
        for article_id, observations in article_corp_observations.items()]
    qualification_by_source = {q["source_row_id"]: q for q in qualifications}
    corp_observation_records = [
        {"corp_observation_id": source["corp_observation_id"],
         "source_row_id": source["source_row_id"],
         "observation_corp_id": source["corp_id"],
         "article_id": qualification_by_source[source["source_row_id"]]["article_id"],
         "qualification_decision_id": qualification_by_source[source["source_row_id"]]["decision_id"],
         "qualification_status": qualification_by_source[source["source_row_id"]]["status"],
         "qualification_reason_code": qualification_by_source[source["source_row_id"]]["reason_code"],
         "source_context": observation_source_context(source),
         "input_sha256": source["input_sha256"],
         "observation_version": CORP_OBSERVATION_VERSION,
         "run_id": run_id, "contract_version": "P1-v1"}
        for source in source_rows]
    assert_input_conservation(source_rows, article_records, qualifications,
                              bodies, sentences, article_observation_records,
                              corp_observation_records)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[Path] = []
    for name, data in [
        ("source_rows.jsonl", source_rows),
        ("source_bodies.jsonl", source_bodies),
        ("articles.jsonl", article_records),
        ("article_qualifications.jsonl", qualifications),
        ("article_qualification_events.jsonl", decisions),
        ("article_observations.jsonl", article_observation_records),
        ("corp_observations.jsonl", corp_observation_records),
        ("sentences.jsonl", sentences),
        ("input_manifest.jsonl", legacy_manifest),
        ("id_migration.jsonl", id_migration),
    ]:
        target = out_dir / name
        _write_jsonl(target, data)
        artifacts.append(target)
    for company, rows in sorted(by_company.items()):
        for row in rows:
            row["_source_aliases"] = json.dumps(
                sorted(sources[row["_article_id"]]), ensure_ascii=False)
        target = out_dir / f"{company}.csv"
        with target.open("x", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        artifacts.append(target)
    counts = Counter(q["status"] for q in qualifications)
    report = {
        "run_id": run_id, "contract_version": "P1-v1",
        "input_sha256": generation_hash, "input_file_sha256": input_hashes,
        "policy_version": policy.version, "boundary_version": BOUNDARY_VERSION,
        "id_version": ID_VERSION,
        "mention_anchor_version": MENTION_ANCHOR_VERSION,
        "qualification_event_key_version": QUALIFICATION_EVENT_KEY_VERSION,
        "corp_observation_version": CORP_OBSERVATION_VERSION,
        "input_rows": len(source_rows), "unique_articles": len(article_records),
        "duplicate_rows": counts["duplicate"],
        "empty_body_rows": sum(q["reason_code"] == "empty_body" for q in qualifications),
        "qualification_counts": {k: counts[k] for k in
                                 ("extractable", "duplicate", "skipped", "review_input")},
        "reason_counts": dict(sorted(Counter(q["reason_code"] for q in qualifications).items())),
        "company_articles": {k: len(v) for k, v in sorted(by_company.items())},
        "cross_company_articles": sum(len({source_by_observation[obs]["corp_id"]
                                            for obs in observations}) > 1
                                      for observations in article_corp_observations.values()),
        "output_dir": str(out_dir),
    }
    report_path = out_dir / "input_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    artifacts.append(report_path)
    code_commit = subprocess.run(["git", "rev-parse", "HEAD"],
                                 cwd=Path(__file__).resolve().parent,
                                 capture_output=True, text=True, check=True).stdout.strip()
    code_dirty = bool(subprocess.run(["git", "status", "--porcelain"],
                                     cwd=Path(__file__).resolve().parent,
                                     capture_output=True, text=True, check=True).stdout.strip())
    manifest = {
        "run_id": run_id, "parent_run_id": None,
        "input_sha256": generation_hash, "code_commit": code_commit,
        "code_dirty": code_dirty, "contract_version": "P1-v1",
        "kb_versions": {}, "model_id": None, "model_digest": None,
        "prompt_sha256": None, "config_sha256": None, "tokenizer_id": None,
        "output_root": str(out_dir), "created_at": created_at,
        "article_counts": {"source_rows": len(source_rows),
                           "unique_articles": len(article_records), **report["qualification_counts"]},
        "call_counts": {"total": 0}, "raw_counts": {"total": 0},
        "fact_status_counts": {}, "graph_counts": {}, "r5_counts": {},
        "artifact_sha256": {p.name: _sha256_file(p) for p in artifacts},
        "exclusion_reasons": report["reason_counts"],
        "id_composition_version": ID_VERSION,
        "mention_anchor_version": MENTION_ANCHOR_VERSION,
        "qualification_event_key_version": QUALIFICATION_EVENT_KEY_VERSION,
        "corp_observation_version": CORP_OBSERVATION_VERSION,
        "missing_reason": {"parent_run_id": "initial_p2_generation",
                           "model_id": "prepare_only_no_model",
                           "model_digest": "prepare_only_no_model",
                           "prompt_sha256": "prepare_only_no_prompt",
                           "config_sha256": "prepare_only_no_model_config",
                           "tokenizer_id": "prepare_only_no_tokenization"},
        "note": "prepare-only; semantic A1/A2 review remains pending",
    }
    (out_dir / "generation_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--sheet")
    args = parser.parse_args()
    paths = sorted(p for p in args.input.iterdir()
                   if p.suffix.lower() in {".csv", ".xlsx", ".xlsm"}) if args.input.is_dir() else [args.input]
    if not paths:
        parser.error("输入目录内没有 CSV/XLSX 文件")
    print(json.dumps(prepare(paths, args.output_dir, args.sheet), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
