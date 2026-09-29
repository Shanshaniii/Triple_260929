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
import unicodedata
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from contracts.v1_2_identity import (CONTRACT, VERSION, canonical_bytes,
                                     stable_id as contract_id)
from input_ledger import (CORP_OBSERVATION_VERSION, QUALIFICATION_EVENT_KEY_VERSION,
                          InputPolicy, Qualification, assert_input_conservation,
                          observation_source_context, qualification_record)
from quality_rules import stable_url
from source_anchor import (BOUNDARY_VERSION, ID_VERSION, LEGACY_ID_VERSION,
                           MENTION_ANCHOR_VERSION, body_sha256,
                           split_source_sentences, stable_id as legacy_id)

REAL_NAMESPACE = "real:triple-260929"
FROZEN_INPUT_SHA256 = "ec1145c6c8c65e099f1403efa1ecd61bb504729cd9fbc7a86c85bbb1427bdec1"
OBSERVATION_CORP_KEY_VERSION = "p2-observation-corp-v1"
H04_ROW_NUMBER_SCHEME = "h04_csv_record_1_based_including_header"
P2_ROW_NUMBER_SCHEME = "csv_data_record_1_based"

REQUIRED = ("行业", "公司名称", "新闻日期", "新闻标题", "新闻正文")
FIELDS = (*REQUIRED, "新闻链接", "_news_id", "_article_id", "_source",
          "_source_aliases", "_original_file", "_original_row",
          "_source_row_id", "_qualification_status", "_qualification_decision_id",
          "_run_id", "_body_sha256", "_namespace", "_contract_version",
          "_input_sha256", "_source_input_sha256", "_code_commit",
          "_kb_versions", "_decision_cutoff_seq", "_fixture_only")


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


def observation_corp_id(namespace: str, company: str) -> str:
    """An observed source label, not an approved canonical identity."""
    digest = hashlib.sha256(canonical_bytes([
        OBSERVATION_CORP_KEY_VERSION, namespace,
        unicodedata.normalize("NFC", company)])).hexdigest()
    return f"corp:{digest}"


def h04_data_row_number(legacy_record_number: str | int,
                        row_number_scheme: str) -> int:
    if row_number_scheme != H04_ROW_NUMBER_SCHEME:
        raise ValueError("unknown H04 row number scheme")
    text = str(legacy_record_number)
    if not text.isdecimal() or int(text) < 2:
        raise ValueError("H04 record number must be numeric, not a news ID")
    return int(text) - 1


def h04_bridge(cases_path: Path, source_rows: list[dict],
               bodies: dict[str, str], meta: dict) -> list[dict]:
    by_row = {r["row_number"]: r for r in source_rows}
    output = []
    with cases_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for case in csv.DictReader(handle):
            row_number = h04_data_row_number(case["source_row_id"],
                                             H04_ROW_NUMBER_SCHEME)
            source = by_row.get(row_number)
            if source is None or case["corp_observation"] != source["raw_columns"]["公司名称"]:
                raise ValueError("H04 row/company mismatch")
            span = case["char_span"]
            evidence_span = None
            status = "meta_case_no_span"
            if span not in {"", "—"}:
                start_text, end_text = span.split(",", 1)
                start, end = int(start_text), int(end_text)
                body = bodies[source["source_row_id"]]
                if not (0 <= start < end <= len(body)) or body[start:end] != case["original_evidence"]:
                    raise ValueError("H04 evidence span mismatch")
                evidence_span = {"start": start, "end": end,
                                 "text": case["original_evidence"]}
                status = "exact"
            output.append({**meta, "case_id": case["case_id"],
                           "old_record_number": int(case["source_row_id"]),
                           "old_row_number_scheme": H04_ROW_NUMBER_SCHEME,
                           "row_number": row_number,
                           "row_number_scheme": P2_ROW_NUMBER_SCHEME,
                           "source_row_id": source["source_row_id"],
                           "corp_observation_id": source["corp_observation_id"],
                           "article_id": source["article_id"],
                           "evidence_span": evidence_span, "status": status})
    return output


def _read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def build_id_migration(prior_generation: Path | None,
                       source_rows: list[dict], articles: list[dict],
                       qualifications: list[dict], sentences: list[dict],
                       decisions: list[dict], legacy_manifest: list[dict],
                       meta: dict) -> list[dict]:
    """Enumerate every persisted P2 input ID and legacy news-row alias."""
    if prior_generation is None:
        return []  # Synthetic unit inputs have no prior real generation.
    prior_generation = prior_generation.resolve()
    prior_manifest = json.loads((prior_generation / "generation_manifest.json")
                                .read_text(encoding="utf-8"))
    if prior_manifest["input_sha256"] != meta["input_sha256"]:
        raise ValueError("prior generation input SHA256 mismatch")
    old_sources = _read_jsonl(prior_generation / "source_rows.jsonl")
    old_articles = _read_jsonl(prior_generation / "articles.jsonl")
    old_quals = _read_jsonl(prior_generation / "article_qualifications.jsonl")
    old_sentences = _read_jsonl(prior_generation / "sentences.jsonl")
    old_manifest_rows = _read_jsonl(prior_generation / "input_manifest.jsonl")
    old_by_row = {(r["input_sha256"], r["row_number"]): r for r in old_sources}
    old_article_by_body = {r["body_sha256"]: r for r in old_articles}
    old_article_by_id = {r["article_id"]: r for r in old_articles}
    old_qual_by_source = {r["source_row_id"]: r for r in old_quals}
    old_sentence_by_key = {
        (old_article_by_id[r["article_id"]]["body_sha256"], r["start"], r["end"]): r
        for r in old_sentences}
    next_article_by_id = {r["article_id"]: r for r in articles}
    new_qual_by_source = {r["source_row_id"]: r for r in qualifications}
    new_event_by_id = {r["decision_id"]: r for r in decisions}
    old_news_by_row = {(r["input_file"], r["input_row"]): r for r in old_manifest_rows}
    if (len(old_by_row) != len(source_rows) or len(old_article_by_body) != len(articles)
            or len(old_qual_by_source) != len(source_rows)
            or len(old_sentence_by_key) != len(sentences)):
        raise ValueError("prior generation cardinality mismatch")
    rows: list[dict] = []

    def add(kind: str, old_id: str, new_id: str, anchor: dict,
            artifact: str, old_version: str = LEGACY_ID_VERSION) -> None:
        if not old_id or not new_id:
            raise ValueError(f"missing {kind} ID in migration")
        rows.append({**meta, "kind": kind, "old_id": old_id, "new_id": new_id,
                     "old_version": old_version, "new_version": VERSION,
                     "reason": "normative_P1_v1_2_rekey",
                     "source_anchor": anchor, "affected_artifact": artifact,
                     "status": "mapped"})

    for source in source_rows:
        anchor = {"input_sha256": source["source_input_sha256"],
                  "row_number": source["row_number"],
                  "row_number_scheme": P2_ROW_NUMBER_SCHEME}
        old = old_by_row.get((anchor["input_sha256"], anchor["row_number"]))
        if old is None or old["body_sha256"] != source["body_sha256"]:
            raise ValueError("prior source row/body mismatch")
        old_q = old_qual_by_source[old["source_row_id"]]
        new_q = new_qual_by_source[source["source_row_id"]]
        if (old_q["status"], old_q["reason_code"]) != (
                new_q["status"], new_q["reason_code"]):
            raise ValueError("qualification changed during technical rekey")
        add("source_row", old["source_row_id"], source["source_row_id"],
            anchor, "source_rows.jsonl")
        add("corp_observation", old["corp_observation_id"],
            source["corp_observation_id"], anchor, "corp_observations.jsonl")
        add("decision", old_q["decision_id"], new_q["decision_id"],
            anchor, "article_qualification_events.jsonl")
        add("source_event", old_q["source_event_key"], new_q["source_event_key"],
            anchor, "article_qualification_events.jsonl",
            prior_manifest.get("qualification_event_key_version", LEGACY_ID_VERSION))
        old_news = old_news_by_row.get((source["input_file"], source["row_number"]))
        if old_news is None:
            raise ValueError("prior legacy news row missing")
        add("legacy_news_id", old_news["news_id"], source["source_row_id"],
            anchor, "source_rows.jsonl", "legacy-news-id")
    for article in articles:
        old = old_article_by_body.get(article["body_sha256"])
        if old is None:
            raise ValueError("prior article body missing")
        anchor = {"body_sha256": article["body_sha256"],
                  "primary_source_row_id": article["primary_source_row_id"]}
        add("article", old["article_id"], article["article_id"],
            anchor, "articles.jsonl")
    for sentence in sentences:
        article = next_article_by_id[sentence["article_id"]]
        key = (article["body_sha256"], sentence["start"], sentence["end"])
        old = old_sentence_by_key.get(key)
        if old is None or old["text"] != sentence["text"]:
            raise ValueError("prior sentence span missing")
        anchor = {"body_sha256": article["body_sha256"],
                  "start": sentence["start"], "end": sentence["end"],
                  "primary_source_row_id": article["primary_source_row_id"]}
        add("sentence", old["sentence_id"], sentence["sentence_id"],
            anchor, "sentences.jsonl")
    if len(new_event_by_id) != len(decisions):
        raise ValueError("duplicate new decision in migration")
    if len({(r["kind"], r["old_id"]) for r in rows}) != len(rows):
        raise ValueError("duplicate old ID in migration")
    return rows


def prepare(paths: list[Path], out_dir: Path, sheet: str | None = None,
            policy: InputPolicy | None = None, *,
            namespace: str | None = None,
            prior_generation: Path | None = None,
            h04_cases: Path | None = None) -> dict:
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
    if namespace is None:
        namespace = (REAL_NAMESPACE if generation_hash == FROZEN_INPUT_SHA256
                     else f"synthetic:p2-local-{generation_hash[:16]}")
    fixture_only = namespace.startswith("synthetic:")
    if not namespace or (not fixture_only and namespace != REAL_NAMESPACE):
        raise ValueError("unsupported input namespace")
    if not fixture_only and generation_hash != FROZEN_INPUT_SHA256:
        raise ValueError("real namespace requires the frozen input SHA256")
    if not fixture_only and prior_generation is None:
        raise ValueError("real v1.2 upgrade requires prior P2 generation for migration")
    if h04_cases is not None and len(paths) != 1:
        raise ValueError("H04 record numbers require exactly one input CSV")
    code_commit = subprocess.run(["git", "rev-parse", "HEAD"],
                                 cwd=Path(__file__).resolve().parent,
                                 capture_output=True, text=True, check=True).stdout.strip()
    code_dirty = bool(subprocess.run(["git", "status", "--porcelain"],
                                     cwd=Path(__file__).resolve().parent,
                                     capture_output=True, text=True, check=True).stdout.strip())
    if not fixture_only and code_dirty:
        raise ValueError("real v1.2 generation requires a clean code commit")
    created_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    run_id = f"run:{uuid.uuid4().hex}"
    meta = {"run_id": run_id, "contract_version": CONTRACT,
            "input_sha256": generation_hash, "code_commit": code_commit,
            "kb_versions": {}, "as_of_run_id": run_id,
            "namespace": namespace, "fixture_only": fixture_only,
            "fixture_namespace": namespace if fixture_only else None}
    source_rows: list[dict] = []
    source_bodies: list[dict] = []
    article_records: list[dict] = []
    qualifications: list[dict] = []
    decisions: list[dict] = []
    sentences: list[dict] = []
    legacy_manifest: list[dict] = []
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
            source_id = contract_id("source_row", namespace, input_sha, row_number)
            old_source_id = legacy_id("src", input_sha, row_number)
            corp_id = observation_corp_id(namespace, company)
            observation_id = contract_id("corp_observation", source_id, corp_id)
            source = _source_for(raw.get("新闻链接", ""))
            source_rows.append({
                **meta, "source_row_id": source_id, "source_input_sha256": input_sha,
                "row_number": row_number, "corp_observation_id": observation_id,
                "row_number_scheme": P2_ROW_NUMBER_SCHEME,
                "corp_id": corp_id, "observed_company_name": company,
                "article_id": None, "source": source,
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
            source_bodies.append({**meta, "source_row_id": source_id, "body": body,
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
                article_id = contract_id("article", namespace, body_hash)
                primary_id = source_id
                primary_by_body[body_hash] = (article_id, source_id, body)
                verdict = policy.classify(body, raw.get("新闻标题", ""),
                                          company, old_source_id)
                sources[article_id].add(source)
                article_corp_observations[article_id].append(observation_id)
                article_records.append({
                    **meta, "article_id": article_id, "primary_source_row_id": source_id,
                    "duplicate_group_key": body_hash,
                    "body_sha256": body_hash,
                    "body_ref": f"source_bodies.jsonl#{source_id}",
                    "body_length": len(body),
                    "sentence_boundary_version": BOUNDARY_VERSION,
                    "source_class": source, "source_class_version": "p2-source-url-v1",
                })
                sentences.extend({**meta, **s}
                                 for s in split_source_sentences(article_id, body))
            source_rows[-1]["article_id"] = article_id
            qualification, event = qualification_record(
                source_id, article_id, primary_id, verdict, policy.version,
                decisions, created_at, meta)
            qualifications.append(qualification)
            legacy_manifest.append({
                **meta, "news_id": news_id, "company": company, "input_file": str(path),
                "input_row": row_number, "source_row_id": source_id,
                "row_number_scheme": P2_ROW_NUMBER_SCHEME,
                "legacy_source_row_id": old_source_id,
                "corp_observation_id": observation_id, "article_id": article_id,
                "source": source, "news_link": stable_url(raw.get("新闻链接", "")),
                "news_title": raw.get("新闻标题", ""), "status": verdict.status,
                "reason_code": verdict.reason_code,
                "duplicate_of": primary_id if verdict.status == "duplicate" else None,
                "primary_source_row_id": primary_id,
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
                    "_namespace": namespace, "_contract_version": CONTRACT,
                    "_input_sha256": generation_hash,
                    "_source_input_sha256": input_sha,
                    "_code_commit": code_commit, "_kb_versions": "{}",
                    "_decision_cutoff_seq": "",
                    "_fixture_only": "true" if fixture_only else "false",
                })
                by_company[company].append(cleaned)

    source_by_observation = {r["corp_observation_id"]: r for r in source_rows}
    article_observation_records = [
        {**meta, "article_id": article_id, "corp_observation_ids": observations,
         "source_row_ids": [source_by_observation[obs]["source_row_id"]
                            for obs in observations]}
        for article_id, observations in article_corp_observations.items()]
    qualification_by_source = {q["source_row_id"]: q for q in qualifications}
    corp_observation_records = [
        {**meta, "corp_observation_id": source["corp_observation_id"],
         "source_row_id": source["source_row_id"],
         "observation_corp_id": source["corp_id"],
         "article_id": qualification_by_source[source["source_row_id"]]["article_id"],
         "qualification_decision_id": qualification_by_source[source["source_row_id"]]["decision_id"],
         "qualification_status": qualification_by_source[source["source_row_id"]]["status"],
         "qualification_reason_code": qualification_by_source[source["source_row_id"]]["reason_code"],
         "source_context": observation_source_context(source),
         "observation_version": CORP_OBSERVATION_VERSION}
        for source in source_rows]
    decision_cutoff_seq = len(decisions)
    meta["decision_cutoff_seq"] = decision_cutoff_seq
    for records in (source_rows, source_bodies, article_records, qualifications,
                    sentences, legacy_manifest, article_observation_records,
                    corp_observation_records):
        for record in records:
            record["decision_cutoff_seq"] = decision_cutoff_seq
    for company_rows in by_company.values():
        for row in company_rows:
            row["_decision_cutoff_seq"] = str(decision_cutoff_seq)
    id_migration = build_id_migration(prior_generation, source_rows, article_records,
                                      qualifications, sentences, decisions,
                                      legacy_manifest, meta)
    h04_records = (h04_bridge(h04_cases, source_rows, bodies, meta)
                   if h04_cases is not None else [])
    assert_input_conservation(source_rows, article_records, qualifications,
                              bodies, sentences, article_observation_records,
                              corp_observation_records, decisions)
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
        ("h04_row_bridge.jsonl", h04_records),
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
        "run_id": run_id, "contract_version": CONTRACT,
        "input_sha256": generation_hash, "input_file_sha256": input_hashes,
        "namespace": namespace, "fixture_only": fixture_only,
        "fixture_namespace": namespace if fixture_only else None,
        "code_commit": code_commit, "kb_versions": {},
        "decision_cutoff_seq": decision_cutoff_seq,
        "policy_version": policy.version, "boundary_version": BOUNDARY_VERSION,
        "id_version": ID_VERSION,
        "mention_anchor_version": MENTION_ANCHOR_VERSION,
        "qualification_event_key_version": QUALIFICATION_EVENT_KEY_VERSION,
        "corp_observation_version": CORP_OBSERVATION_VERSION,
        "input_rows": len(source_rows), "unique_articles": len(article_records),
        "corp_observations": len(corp_observation_records),
        "decision_events": len(decisions), "id_migration_rows": len(id_migration),
        "h04_cases": len(h04_records),
        "h04_exact_spans": sum(r["status"] == "exact" for r in h04_records),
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
    manifest = {
        "run_id": run_id, "parent_run_id": None,
        "input_sha256": generation_hash, "code_commit": code_commit,
        "code_dirty": code_dirty, "contract_version": CONTRACT,
        "namespace": namespace, "fixture_only": fixture_only,
        "fixture_namespace": namespace if fixture_only else None,
        "decision_cutoff_seq": decision_cutoff_seq,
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
        "body_sha256_semantics": "decoded_unmodified_body_utf8_sha256",
        "row_number_scheme": P2_ROW_NUMBER_SCHEME,
        "mention_anchor_version": MENTION_ANCHOR_VERSION,
        "qualification_event_key_version": QUALIFICATION_EVENT_KEY_VERSION,
        "corp_observation_version": CORP_OBSERVATION_VERSION,
        "migration_counts": dict(sorted(Counter(r["kind"] for r in id_migration).items())),
        "h04_span_counts": dict(sorted(Counter(r["status"] for r in h04_records).items())),
        "missing_reason": {"parent_run_id": "initial_p2_generation",
                           "model_id": "prepare_only_no_model",
                           "model_digest": "prepare_only_no_model",
                           "prompt_sha256": "prepare_only_no_prompt",
                           "config_sha256": "prepare_only_no_model_config",
                           "tokenizer_id": "prepare_only_no_tokenization"},
        "note": "P2 prepare-only; no model or fact_observation; A1/A2 review pending",
    }
    (out_dir / "generation_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--sheet")
    parser.add_argument("--namespace", default=REAL_NAMESPACE)
    parser.add_argument("--prior-generation", type=Path)
    parser.add_argument("--h04-cases", type=Path)
    args = parser.parse_args()
    paths = sorted(p for p in args.input.iterdir()
                   if p.suffix.lower() in {".csv", ".xlsx", ".xlsm"}) if args.input.is_dir() else [args.input]
    if not paths:
        parser.error("输入目录内没有 CSV/XLSX 文件")
    print(json.dumps(prepare(paths, args.output_dir, args.sheet,
                             namespace=args.namespace,
                             prior_generation=args.prior_generation,
                             h04_cases=args.h04_cases), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
