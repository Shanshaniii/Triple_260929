#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""保留原文谓词，归一到技术路线的 38 个中文细谓词与 8+1 上层类。

旧 35 桶仅留在 predicate_legacy_bucket 中，用于历史结果对照。无法回源或
依赖语境的边会标记待复核；不为了提高覆盖率猜测谓词。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Tuple
from predicate_schema import (AMBIGUOUS_REVIEW_LEADS, CONTEXT_DEPENDENT,
                              PREDICATE_CLASS, PREDICATES,
                              is_ambiguous_expression,
                              fine_from_raw)

# ---------------------------------------------------------------------------
# 35 桶封闭集（与 data\\kepler_official_smoke_clean\\relation2id.txt 对齐）
# ---------------------------------------------------------------------------

BUCKET_35: Tuple[str, ...] = (
    "OTHER", "is_a", "下降", "任职", "分享", "包含", "协同", "参与", "发布",
    "启动", "地理位置", "基于", "增长", "实施", "实现", "导致", "布局", "建成",
    "强调", "承办", "技术用于", "提供服务", "支撑", "政策", "构建", "状态",
    "突破", "组成", "组织关联", "获得", "解决", "设立", "部署", "采用", "预警",
)

# 默认 _bucket_map.json 路径（与 FRZ 同源；执行方也可 --bucket-map 指定）
_TOOLKIT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_BUCKET_MAP_CANDIDATES = (
    os.path.join(_TOOLKIT_DIR, "configs", "_bucket_map.json"),
)


def load_bucket_map(path: Optional[str] = None) -> Dict[str, str]:
    """加载 raw_pred → 35 桶映射。

    缺省查找 FRZ `_bucket_map.json`；映射值必须落在 BUCKET_35 内。
    """
    candidates: List[str] = []
    if path:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"指定的 bucket_map 不存在: {path}")
        candidates.append(path)
    else:
        candidates.extend(_DEFAULT_BUCKET_MAP_CANDIDATES)
    resolved = None
    for p in candidates:
        p2 = os.path.abspath(p)
        if os.path.isfile(p2):
            resolved = p2
            break
    if not resolved:
        raise FileNotFoundError(
            "找不到 _bucket_map.json。请用 --bucket-map 指定 FRZ 映射表路径，"
            "或拷贝到 configs/_bucket_map.json（46 号 D5：同源规则）。"
        )
    with open(resolved, "r", encoding="utf-8") as f:
        raw_map = json.load(f)
    if not isinstance(raw_map, dict):
        raise ValueError(f"bucket_map 必须是 object: {resolved}")
    # An invalid hand-maintained mapping is a configuration error, not OTHER.
    out: Dict[str, str] = {}
    for k, v in raw_map.items():
        vv = str(v).strip()
        if vv not in BUCKET_35:
            raise ValueError(f"非法关系桶 {vv!r}，映射键 {k!r}")
        out[str(k).strip()] = vv
    out["__meta__"] = json.dumps({"path": resolved, "n_bad_values": 0}, ensure_ascii=False)
    return out


def lookup_bucket(pred_raw: str, bucket_map: Dict[str, str]) -> Tuple[str, bool]:
    """pred_raw → (bucket, hit)。未命中返回 (\"OTHER\", False)。

    规则（保守精确匹配）：
      1) 精确命中
      2) 去空白后命中
      3) 其余 OTHER，交人工审查扩表。禁止子串猜关系。

    D（20260927 Step0）：为...提供 / 提供 / 推出 / 赋能 / 集成 / 融合 /
    设有 / 在...设有 等高频短语进 _bucket_map；不改 pred_raw 原文。
    """
    pr = (pred_raw or "").strip()
    if not pr:
        return "OTHER", False
    if pr in bucket_map:
        return bucket_map[pr], True
    # 去内部空白
    pr2 = "".join(pr.split())
    for k, v in bucket_map.items():
        if k == "__meta__":
            continue
        if "".join(k.split()) == pr2:
            return v, True
    return "OTHER", False


def normalize_edge(edge: Dict[str, Any], bucket_map: Dict[str, str]) -> Dict[str, Any]:
    """单边归一：写 predicate=35桶，保留 pred_raw（D5）。

    F13 计数口径：
      direct_hit — 模型已直出 35 桶（prompt 骨架要求）
      map_hit    — pred_raw 经 _bucket_map 映射命中
      miss_other — 未命中，落 OTHER
    """
    out = dict(edge)
    if "pred_raw" in edge:
        out["pred_raw_original"] = edge["pred_raw"]
    pred_raw = (edge.get("pred_raw") or edge.get("predicate") or "").strip()
    out["pred_raw"] = pred_raw
    # F13：predicate 已是 35 桶则直接保留（模型直出）
    pred_in = (edge.get("predicate") or "").strip()
    if pred_in in BUCKET_35:
        out["predicate"] = pred_in
        out["pred_norm_hit"] = True
        out["pred_norm_mode"] = "direct"
        return out
    bucket, hit = lookup_bucket(pred_raw, bucket_map)
    out["predicate"] = bucket
    out["pred_norm_hit"] = bool(hit)
    out["pred_norm_mode"] = "map" if hit else "miss"
    return out


def normalize_edge_design(edge: Dict[str, Any], bucket_map: Dict[str, str]) -> Dict[str, Any]:
    """Normalize to the 38-predicate Chinese design while preserving legacy buckets.

    Unmapped or unsupported wording is retained with a pending flag. It is
    never forced into a nearby relation solely to improve coverage.
    """
    out = dict(edge)
    if "pred_raw" in edge:
        out["pred_raw_original"] = edge["pred_raw"]
    raw = str(edge.get("pred_raw") or edge.get("predicate_raw") or "").strip()
    model = str(edge.get("predicate") or "").strip()
    evidence = str(edge.get("evidence_full_sent") or edge.get("source_text") or "")
    model_fine = model if model in PREDICATES else ("是" if model == "is_a" else None)
    recovered_literal = False
    if (not raw or raw not in evidence or "..." in raw or "…" in raw) and model_fine:
        if (len(model_fine) >= 2 and model_fine in evidence
                and model_fine not in str(edge.get("subject_name") or "")
                and model_fine not in str(edge.get("object_name") or "")):
            out["pred_raw_model"] = raw
            raw = model_fine
            recovered_literal = True
    candidate, source = fine_from_raw(raw)
    raw_grounded = bool(raw and raw in evidence and "..." not in raw and "…" not in raw)
    subject_name = str(edge.get("subject_name") or "")
    object_name = str(edge.get("object_name") or "")
    span_suspicious = (len(raw) > 12 or any(mark in raw for mark in "。！？；")
                       or bool(subject_name and subject_name in raw)
                       or bool(object_name and object_name in raw))
    if model_fine and candidate and model_fine != candidate:
        fine, status = model_fine, "mapping_disagreement"
    elif model_fine:
        fine, status = model_fine, "model_and_mapping" if candidate else "model"
    elif candidate:
        fine, status = candidate, source
    else:
        fine, status = "OTHER", source
    if raw in CONTEXT_DEPENDENT and status == "model":
        status = "context_model"
    # A model label alone cannot license an arbitrary raw phrase as this
    # predicate. The phrase must itself be a fine label or a curated alias.
    unlicensed_semantics = bool(model_fine and candidate is None and not recovered_literal)
    pending = (not raw_grounded or span_suspicious or fine == "OTHER"
               or status in {"mapping_disagreement", "context_model"}
               or unlicensed_semantics)
    if not raw_grounded:
        status = "raw_not_literal" if raw else "raw_missing"
    elif span_suspicious:
        status = "raw_span_suspicious"
    elif unlicensed_semantics:
        status = "semantic_mapping_unlicensed"
    elif (recovered_literal or edge.get("pred_raw_model")) and not pending:
        status = "recovered_literal_predicate"
    old_bucket = model if model in BUCKET_35 else lookup_bucket(raw, bucket_map)[0]
    if is_ambiguous_expression(raw) or is_ambiguous_expression(model):
        pending = True
        status = "ambiguous_context_required"
    out.update({
        "pred_raw": raw, "predicate": fine,
        "predicate_class": PREDICATE_CLASS.get(fine),
        "predicate_legacy_bucket": old_bucket,
        "predicate_norm_status": status,
        "predicate_pending": pending,
        "pred_norm_hit": fine != "OTHER" and not pending,
        "pred_norm_mode": status,
    })
    return out


def predicate_review_leads(raw: str, kb: Any, evidence: str = "") -> Dict[str, Any]:
    """P1 adapter: preserve wording and offer KB candidates without approval.

    `kb` is a kb_loader.PredicateKB. Context clues and B01 counterexample IDs
    are review aids only; no legacy bucket or model label can become final here.
    """
    raw_value = raw  # even whitespace/case is part of the immutable model value
    lookup = (raw or "").strip()
    candidates = kb.candidates(lookup)
    result = {
        "pred_raw": raw_value,
        "parsed_predicate": None,
        "reviewed_predicate": None,
        "final_predicate_id": None,
        "predicate_candidate_ids": [e["predicate_id"] for e in candidates],
        "predicate_status": "pending",
        "reason_code": "ambiguous_context_required" if is_ambiguous_expression(lookup) else
                       "candidate_conflict" if len(candidates) > 1 else
                       "candidate_requires_review" if candidates else "unmapped",
        "evidence_literal": bool(lookup and lookup in evidence),
    }
    if lookup in AMBIGUOUS_REVIEW_LEADS:
        result["review_leads"] = AMBIGUOUS_REVIEW_LEADS[lookup]
    return result


def normalize_edges_file(
    in_path: str,
    out_path: Optional[str] = None,
    bucket_map_path: Optional[str] = None,
    inplace: bool = True,
) -> Dict[str, Any]:
    """对 edges.jsonl 做中文细谓词归一，返回统计。

    D1：每边一行 .jsonl；缺省原地写回（inplace）或写 out_path。
    """
    bucket_map = load_bucket_map(bucket_map_path)
    meta = json.loads(bucket_map.get("__meta__", "{}"))
    dst = in_path if (inplace and not out_path) else (out_path or in_path + ".norm.jsonl")

    stats = {
        "n_edges": 0,
        "hit": 0,
        "pending_review": 0,
        "other": 0,
        "direct_hit": 0,
        "map_hit": 0,
        "bucket_hist": {},
        "bucket_map_path": meta.get("path", ""),
    }
    hist: Counter = Counter()
    tmp_path = dst + ".tmp"
    with open(in_path, "r", encoding="utf-8") as fin, \
         open(tmp_path, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            edge = json.loads(line)
            rec = normalize_edge_design(edge, bucket_map)
            stats["n_edges"] += 1
            hist[rec["predicate"]] += 1
            mode = rec.get("pred_norm_mode", "")
            if rec["predicate"] == "OTHER":
                stats["other"] += 1
            if rec.get("predicate_pending"):
                stats["pending_review"] += 1
            elif mode.startswith("model"):
                stats["direct_hit"] += 1
                stats["hit"] += 1
            else:
                stats["map_hit"] += 1
                stats["hit"] += 1
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp_path, dst)
    stats["bucket_hist"] = dict(hist)
    n = stats["n_edges"] or 1
    stats["coverage"] = round(stats["hit"] / n, 4)
    stats["direct_ratio"] = round(stats["direct_hit"] / n, 4)
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="原文谓词归一到 38 个中文细谓词")
    ap.add_argument("--edges", required=True, help="edges.jsonl 路径")
    ap.add_argument("--out", default=None, help="输出路径；缺省原地更新")
    ap.add_argument("--bucket-map", default=None, help="_bucket_map.json 路径")
    ap.add_argument("--stats-out", default=None, help="归一统计 json 落盘路径")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.edges):
        print(f"[normalize] 文件不存在: {args.edges}", file=sys.stderr)
        return 2

    stats = normalize_edges_file(
        args.edges,
        out_path=args.out,
        bucket_map_path=args.bucket_map,
        inplace=(args.out is None),
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if args.stats_out:
        with open(args.stats_out, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

    used = len(stats.get("bucket_hist") or {})
    print(f"[normalize] 中文细谓词可用={stats['hit']}/{stats['n_edges']} "
          f"待复核={stats['pending_review']} OTHER={stats['other']} "
          f"出现类别数={used} direct={stats['direct_hit']} map={stats['map_hit']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
