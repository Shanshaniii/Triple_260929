from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from extract_batch import main as extract_main, read_company_csv, source_mentions
from input_ledger import InputPolicy
from prepare_input import prepare
from source_anchor import exact_mention, split_source_sentences


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class P2InputTests(unittest.TestCase):
    def test_audited_cases_do_not_become_keyword_rules(self):
        policy = InputPolicy()
        same_body = "非公司相关科普正文。"
        audited = policy.classify(same_body, "科普", "甲公司",
            "src:f503c6c2e9129de2051ead563640102fdc6e8c1d484c1ff80fe0cfb8ea762b0c")
        other = policy.classify(same_body, "科普", "甲公司", "src:other")
        self.assertEqual(audited.status, "skipped")
        self.assertEqual(other.status, "extractable")

    def test_four_states_global_exact_dedup_and_verbatim_spans(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            src = root / "source.csv"
            body = "甲公司\r\n与乙公司合作。🙂甲公司计划扩产！"
            with src.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["行业", "公司名称",
                    "新闻日期", "新闻标题", "新闻正文", "新闻链接"])
                writer.writeheader()
                for company, text in [
                    ("甲公司", body), ("乙公司", body),
                    ("甲公司", "【结构化占位正文】\n只有图片"),
                    ("甲公司", "阅读原文"), ("甲公司", "甲公司"),
                    ("甲公司", "  ")]:
                    writer.writerow({"行业": "测试", "公司名称": company,
                                     "新闻日期": "2026/9/29 8:00", "新闻标题": "题",
                                     "新闻正文": text, "新闻链接": ""})
            out = root / "generation"
            report = prepare([src], out)
            self.assertEqual(report["qualification_counts"], {
                "extractable": 1, "duplicate": 1, "skipped": 3,
                "review_input": 1})
            sources = read_jsonl(out / "source_rows.jsonl")
            articles = read_jsonl(out / "articles.jsonl")
            quals = read_jsonl(out / "article_qualifications.jsonl")
            bodies = {r["source_row_id"]: r["body"]
                      for r in read_jsonl(out / "source_bodies.jsonl")}
            self.assertEqual(len(sources), len(quals))
            self.assertEqual(quals[1]["primary_source_row_id"], sources[0]["source_row_id"])
            self.assertEqual(bodies[sources[0]["source_row_id"]], body)
            self.assertEqual(bodies[sources[1]["source_row_id"]], body)
            self.assertEqual(quals[2]["evidence_span"]["text"], "【结构化占位正文】")
            self.assertEqual(len(articles), 4)
            for sentence in read_jsonl(out / "sentences.jsonl"):
                article = next(a for a in articles if a["article_id"] == sentence["article_id"])
                original = bodies[article["primary_source_row_id"]]
                self.assertEqual(original[sentence["start"]:sentence["end"]], sentence["text"])
            prepared = read_company_csv(str(out / "甲公司.csv"))
            self.assertEqual(len(prepared), 1)
            self.assertEqual(prepared[0].body, body)
            mention = source_mentions(prepared[0], "raw:one", "甲公司", "head", 1)
            self.assertEqual(body[mention["start"]:mention["end"]], "甲公司")
            self.assertEqual(mention["source_anchor_status"], "exact")
            self.assertEqual(source_mentions(prepared[0], "raw:one", "不存在", "tail")
                             ["source_anchor_status"], "unresolved")
            self.assertEqual(extract_main(["--csv", str(src),
                                           "--out-dir", str(root / "forbidden")]), 5)
            with self.assertRaises(FileExistsError):
                prepare([src], out)

    def test_mention_id_ignores_canonical_identity(self):
        body = "甲🙂甲。"
        sentences = split_source_sentences("art:test", body)
        a = exact_mention(body, sentences, "raw:test", "art:test", "甲", "head", 1)
        b = exact_mention(body, sentences, "raw:test", "art:test", "甲", "head", 1,
                          raw_type="未知", parsed_type="企业主体")
        self.assertEqual(a["mention_id"], b["mention_id"])
        self.assertEqual(body[a["start"]:a["end"]], "甲")


if __name__ == "__main__":
    unittest.main()
