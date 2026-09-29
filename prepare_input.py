#!/usr/bin/env python3
"""Prepare company CSV files from CSV/XLSX and deduplicate before any LLM work.

Deduplication is exact after whitespace normalization, scoped to each company.
Every original row is retained in the manifest; the extraction input contains
only primary articles with stable IDs derived from original row positions.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterator

from quality_rules import article_key, stable_url

REQUIRED = ("行业", "公司名称", "新闻日期", "新闻标题", "新闻正文")
FIELDS = (*REQUIRED, "新闻链接", "_news_id", "_article_id", "_source",
          "_source_aliases", "_original_file", "_original_row")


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
            for index, row in enumerate(reader, 2):
                yield index, {str(k): str(v or "").strip() for k, v in row.items() if k}
        return
    if path.suffix.lower() not in {".xlsx", ".xlsm"}:
        raise ValueError(f"不支持的输入格式: {path}")
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise RuntimeError("读取 Excel 需要安装 requirements.txt 中的 openpyxl") from exc
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        worksheet = workbook[sheet] if sheet else workbook.active
        iterator = worksheet.iter_rows(values_only=True)
        headers = [str(x or "").strip() for x in next(iterator)]
        missing = set(REQUIRED) - set(headers)
        if missing:
            raise ValueError(f"{path} / {worksheet.title} 缺少列: {sorted(missing)}")
        for index, values in enumerate(iterator, 2):
            if not any(x is not None and str(x).strip() for x in values):
                continue
            yield index, {key: str(value).strip() if value is not None else ""
                          for key, value in zip(headers, values) if key}
    finally:
        workbook.close()


def prepare(paths: list[Path], out_dir: Path, sheet: str | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    primary: dict[tuple[str, str], dict] = {}
    sources: dict[tuple[str, str], set[str]] = defaultdict(set)
    by_company: dict[str, list[dict]] = defaultdict(list)
    manifest: list[dict] = []
    indices: dict[str, int] = defaultdict(int)
    for path in sorted(paths):
        for row_number, raw in iter_rows(path, sheet):
            company = raw.get("公司名称", "").strip() or path.stem
            indices[company] += 1
            news_id = f"{company}_{indices[company]:04d}"
            body = raw.get("新闻正文", "").strip()
            link = raw.get("新闻链接", "").strip()
            source = _source_for(link)
            key = article_key(link, body) if body else ""
            record = {
                "news_id": news_id, "company": company, "input_file": str(path),
                "input_row": row_number, "article_id": key, "source": source,
                "news_link": stable_url(link), "news_title": raw.get("新闻标题", ""),
                "status": "", "duplicate_of": "",
            }
            if not body:
                record["status"] = "empty_body"
            elif (company, key) in primary:
                record["status"] = "duplicate_body"
                record["duplicate_of"] = primary[(company, key)]["_news_id"]
                sources[(company, key)].add(source)
            else:
                record["status"] = "primary"
                sources[(company, key)].add(source)
                cleaned = {field: raw.get(field, "") for field in REQUIRED}
                cleaned["公司名称"] = company
                cleaned["新闻链接"] = link
                cleaned.update({
                    "_news_id": news_id, "_article_id": key, "_source": source,
                    "_source_aliases": "", "_original_file": str(path),
                    "_original_row": str(row_number),
                })
                primary[(company, key)] = cleaned
                by_company[company].append(cleaned)
            manifest.append(record)
    for company, rows in by_company.items():
        for row in rows:
            row["_source_aliases"] = json.dumps(
                sorted(sources[(company, row["_article_id"])]), ensure_ascii=False)
        target = out_dir / f"{company}.csv"
        with target.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    with (out_dir / "input_manifest.jsonl").open("w", encoding="utf-8") as handle:
        for row in manifest:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "input_rows": len(manifest),
        "unique_articles": sum(x["status"] == "primary" for x in manifest),
        "duplicate_rows": sum(x["status"] == "duplicate_body" for x in manifest),
        "empty_body_rows": sum(x["status"] == "empty_body" for x in manifest),
        "company_articles": {k: len(v) for k, v in sorted(by_company.items())},
        "output_dir": str(out_dir),
    }
    (out_dir / "input_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="CSV/XLSX 文件或目录")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--sheet", help="Excel 工作表名称；默认活动表")
    args = parser.parse_args()
    paths = sorted(p for p in args.input.iterdir()
                   if p.suffix.lower() in {".csv", ".xlsx", ".xlsm"}) if args.input.is_dir() else [args.input]
    if not paths:
        parser.error("输入目录内没有 CSV/XLSX 文件")
    print(json.dumps(prepare(paths, args.output_dir, args.sheet), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
