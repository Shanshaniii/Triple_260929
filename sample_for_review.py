#!/usr/bin/env python3
"""Create a reproducible human adjudication sheet from accepted and held edges."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from refine_output import read_jsonl


FIELDS = ["queue", "reason", "news_id", "subject", "pred_raw", "predicate", "predicate_class",
          "object", "evidence", "valid_subject", "valid_relation", "valid_object_type",
          "correct_predicate_class", "reviewer_note"]


def safe_cell(value) -> str:
    text = str(value or "")
    return "'" + text if text.startswith(("=", "+", "-", "@")) else text


def make_sheet(data_dir: Path, output: Path, accepted_n: int, review_n: int, seed: int) -> dict:
    rng = random.Random(seed)
    accepted = read_jsonl(data_dir / "edges.jsonl")
    held = [x for x in read_jsonl(data_dir / "review_edges.jsonl")
            if "duplicate_article" not in x.get("reasons", [])]
    # Stratify accepted edges by predicate, held edges by principal failure.
    groups = defaultdict(list)
    for edge in accepted:
        groups[("accepted", edge.get("predicate"))].append((edge, ""))
    for item in held:
        reason = next((r for r in item.get("reasons", []) if r != "duplicate_article"), "review")
        groups[("review", reason)].append((item["record"], ";".join(item.get("reasons", []))))
    selected = []
    for queue, target in (("accepted", accepted_n), ("review", review_n)):
        keys = sorted(k for k in groups if k[0] == queue)
        rng.shuffle(keys)
        # One case per stratum first, then fill randomly from the remainder.
        primary = [rng.choice(groups[k]) for k in keys]
        selected.extend((queue, edge, reason) for edge, reason in primary[:target])
        remaining = [item for key in keys for item in groups[key] if item not in primary]
        rng.shuffle(remaining)
        selected.extend((queue, edge, reason) for edge, reason in remaining[:max(0, target - len(primary))])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for queue, edge, reason in selected:
            writer.writerow({k: safe_cell(v) for k, v in {
                "queue": queue, "reason": reason, "news_id": edge.get("news_id"),
                "subject": edge.get("subject_name"), "pred_raw": edge.get("pred_raw"),
                "predicate": edge.get("predicate"), "predicate_class": edge.get("predicate_class"),
                "object": edge.get("object_name"), "evidence": edge.get("evidence_full_sent"),
                "valid_subject": "", "valid_relation": "", "valid_object_type": "",
                "correct_predicate_class": "", "reviewer_note": "",
            }.items()})
    return {"selected": len(selected), "accepted": sum(x[0] == "accepted" for x in selected),
            "review": sum(x[0] == "review" for x in selected), "seed": seed}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--accepted-n", type=int, default=100)
    p.add_argument("--review-n", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    print(json.dumps(make_sheet(args.data_dir, args.out, args.accepted_n, args.review_n, args.seed),
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
