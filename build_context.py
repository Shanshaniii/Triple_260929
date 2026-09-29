#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_context.py — s-1,s0,s+1 → context_window.jsonl（按 46 号 D2）

职责：
  对每条实体（以 evidence_full_sent 为 s0），从同 news 正文切句后取
  上一句 s-1 / 当前句 s0 / 下一句 s+1，旁路写入 context_window.jsonl。

按 46 号：
  D2  旁路 context_window.jsonl（entity_id, s_minus1, s_0, s_plus1）；
      主表不混拼接句；权威证据 = evidence_full_sent。
  A3  s0 应为完整句（句界。！？；）；跨段/无邻句可空字符串（32b §3）。
  B5/H4  Auto-created 实体不得进入 Text/描述链（本文件默认跳过 is_auto=true，
      由 audit.py H4 独立复核）。

输出行 schema：
  {"entity_id", "canonical_id", "news_id", "company",
   "s_minus1", "s_0", "s_plus1", "is_auto", "used_for_text"}
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Any, Dict, Iterable, List, Optional, Tuple
from quality_rules import split_paragraphs

# 与 extract_batch 同源的句界规则（B1）
SENT_END = "。！？；"


def split_sentences(body: str) -> List[str]:
    """B1：按 (?<=[。！？；]) 切分，去掉空白句。"""
    import re
    if not body:
        return []
    parts = re.split(r"(?<=[。！？；])", body)
    return [p.strip() for p in parts if p and p.strip()]


def find_sent_index(sents: List[str], s0: str) -> int:
    """定位 s0 在切句列表中的下标；找不到返回 -1。"""
    s0 = (s0 or "").strip()
    if not s0:
        return -1
    # 精确
    for i, s in enumerate(sents):
        if s == s0:
            return i
    # Source quote may be a substring of the segmented sentence.
    for i, s in enumerate(sents):
        if s0 in s:
            return i
    return -1


def build_window(sents: List[str], idx: int) -> Tuple[str, str, str]:
    """返回 (s_minus1, s_0, s_plus1)。越界为空串（32b §3 允许）。"""
    if idx < 0 or idx >= len(sents):
        return "", "", ""
    s0 = sents[idx]
    s_m = sents[idx - 1] if idx - 1 >= 0 else ""
    s_p = sents[idx + 1] if idx + 1 < len(sents) else ""
    return s_m, s0, s_p


def load_news_bodies(csv_path: str) -> Dict[str, str]:
    """news_id → 新闻正文。news_id 规则 = f\"{公司名}_{序号:04d}\"（D8，CSV 内 1-based）。"""
    bodies: Dict[str, str] = {}
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for i, rec in enumerate(reader, start=1):
            company = (rec.get("公司名称") or "").strip()
            body = (rec.get("新闻正文") or "").strip()
            if not company or not body:
                continue
            news_id = (rec.get("_news_id") or "").strip() or f"{company}_{i:04d}"
            bodies[news_id] = body
    return bodies


def build_context_for_entities(
    entities_path: str,
    news_bodies: Dict[str, str],
    out_path: str,
    skip_auto: bool = True,
) -> Dict[str, Any]:
    """主入口：entities.jsonl + 正文索引 → context_window.jsonl。

    D2：旁路文件，不改主表；权威证据仍是 evidence_full_sent。
    B5：skip_auto=True 时 is_auto=true 不进 Text 链（写 used_for_text=false）。
    """
    stats = {
        "n_entities": 0,
        "n_written": 0,
        "n_auto_skipped_text": 0,
        "n_no_body": 0,
        "n_s0_not_found": 0,
    }
    tmp = out_path + ".tmp"
    with open(entities_path, "r", encoding="utf-8") as fin, \
         open(tmp, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            ent = json.loads(line)
            stats["n_entities"] += 1

            eid = ent.get("canonical_id") or ent.get("entity_id") or ""
            news_id = ent.get("news_id") or ""
            company = ent.get("company") or ent.get("corp_id") or ""
            s0_src = (ent.get("evidence_full_sent") or "").strip()
            is_auto = bool(ent.get("is_auto", False))

            body = news_bodies.get(news_id, "")
            paragraph_id = None
            if not body:
                stats["n_no_body"] += 1
                sents: List[str] = []
                idx = -1
            else:
                paragraphs = split_paragraphs(body)
                for para_idx, paragraph in enumerate(paragraphs):
                    if s0_src and s0_src in paragraph:
                        paragraph_id = para_idx
                        break
                sents = split_sentences(paragraphs[paragraph_id]) if paragraph_id is not None else []
                idx = find_sent_index(sents, s0_src) if sents else -1

            if idx < 0 and s0_src:
                stats["n_s0_not_found"] += 1
                # Source cannot be located: do not fabricate a Text window.
                s_m, s0, s_p = "", "", ""
            elif idx < 0:
                s_m, s0, s_p = "", "", ""
            else:
                s_m, s0, s_p = build_window(sents, idx)

            used_for_text = (not is_auto or not skip_auto) and idx >= 0
            if is_auto and skip_auto:
                stats["n_auto_skipped_text"] += 1

            rec = {
                "entity_id": eid,
                "canonical_id": eid,
                "news_id": news_id,
                "company": company,
                "paragraph_id": paragraph_id,
                "s_minus1": s_m,
                "s_0": s0,
                "s_plus1": s_p,
                "is_auto": is_auto,
                "used_for_text": used_for_text,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["n_written"] += 1

    os.replace(tmp, out_path)
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="构建 context_window.jsonl（46 号 D2）")
    ap.add_argument("--entities", required=True, help="entities.jsonl")
    ap.add_argument("--csv", required=True, help="对应公司/批源 CSV（取新闻正文）")
    ap.add_argument("--out", default=None,
                    help="输出 context_window.jsonl；缺省与 entities 同目录")
    ap.add_argument("--keep-auto-text", action="store_true",
                    help="允许 is_auto 进 Text 链（默认禁止，B5/H4）")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.entities):
        print(f"[context] entities 不存在: {args.entities}", file=sys.stderr)
        return 2
    if not os.path.isfile(args.csv):
        print(f"[context] CSV 不存在: {args.csv}", file=sys.stderr)
        return 2

    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.entities)),
                                   "context_window.jsonl")
    bodies = load_news_bodies(args.csv)
    stats = build_context_for_entities(
        args.entities, bodies, out, skip_auto=(not args.keep_auto_text),
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"[context] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
