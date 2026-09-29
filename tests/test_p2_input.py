from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from extract_batch import main as extract_main, read_company_csv, source_mentions
from input_ledger import InputPolicy, assert_input_conservation
from prepare_input import prepare
from source_anchor import MENTION_ANCHOR_VERSION, exact_mention, split_source_sentences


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
        # An absent legal company name does not prove absence of a target fact.
        self.assertEqual(policy.classify("本公司自主研发的系统获得认证。",
                                         "研发进展", "甲公司", "src:other")
                         .status, "extractable")
        greeting = "端午临中夏，祝您永远安康！"
        reviewed = policy.classify(greeting, "端午安康", "甲公司",
            "src:6ff258efcc53a8909ac6468e8bed39e79e26d7dde7765de8bc253b3171c64f58")
        self.assertEqual(reviewed.status, "review_input")
        self.assertEqual(reviewed.reason_code, "H01_greeting_A1A2_boundary_pending")
        self.assertEqual(policy.classify(greeting, "端午安康", "甲公司", "src:other")
                         .status, "extractable")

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
            second_id = split_source_sentences(prepared[0].article_id, body)[2]["sentence_id"]
            mention = source_mentions(prepared[0], "raw:one", "甲公司", "head",
                                      sentence_id=second_id)
            self.assertEqual(body[mention["start"]:mention["end"]], "甲公司")
            self.assertEqual(mention["source_anchor_status"], "exact")
            self.assertEqual(source_mentions(prepared[0], "raw:one", "甲公司", "head")
                             ["source_anchor_status"], "unresolved")
            self.assertEqual(source_mentions(prepared[0], "raw:one", "不存在", "tail")
                             ["source_anchor_status"], "unresolved")
            self.assertEqual(extract_main(["--csv", str(src),
                                           "--out-dir", str(root / "forbidden")]), 5)
            with self.assertRaises(FileExistsError):
                prepare([src], out)

    def test_mention_id_ignores_canonical_identity(self):
        body = "甲🙂甲。"
        sentences = split_source_sentences("art:test", body)
        sentence_id = sentences[0]["sentence_id"]
        unresolved = exact_mention(body, sentences, "raw:test", "art:test",
                                   "甲", "head", sentence_id=sentence_id)
        self.assertEqual(unresolved["source_anchor_status"], "unresolved")
        self.assertIsNone(unresolved["sentence_id"])
        self.assertIsNone(unresolved["start"])
        self.assertIsNone(unresolved["end"])
        a = exact_mention(body, sentences, "raw:test", "art:test", "甲", "head", 1,
                          sentence_id=sentence_id)
        b = exact_mention(body, sentences, "raw:test", "art:test", "甲", "head", 1,
                          raw_type="未知", parsed_type="企业主体",
                          sentence_id=sentence_id)
        self.assertEqual(a["mention_id"], b["mention_id"])
        self.assertEqual(body[a["start"]:a["end"]], "甲")

    def test_repeated_name_requires_proven_source_scope(self):
        body = "甲公司研发甲系统。甲公司部署乙系统。"
        sentences = split_source_sentences("art:two", body)
        second = sentences[1]
        ambiguous = exact_mention(body, sentences, "raw:second", "art:two",
                                  "甲公司", "head", 0)
        self.assertEqual(ambiguous["source_anchor_status"], "unresolved")
        self.assertIsNone(ambiguous["start"])
        self.assertEqual(ambiguous["source_anchor_reason"],
                         "ambiguous_without_source_scope")
        anchored = exact_mention(body, sentences, "raw:second", "art:two",
                                 "甲公司", "head", sentence_id=second["sentence_id"])
        self.assertEqual(anchored["sentence_id"], second["sentence_id"])
        self.assertEqual(anchored["source_anchor_version"], MENTION_ANCHOR_VERSION)
        self.assertEqual(anchored["start"], second["start"])
        self.assertEqual(body[anchored["start"]:anchored["end"]], "甲公司")
        by_span = exact_mention(body, sentences, "raw:second", "art:two",
                                "甲公司", "head",
                                allowed_span=(second["start"], second["end"]))
        self.assertEqual(by_span["mention_id"], anchored["mention_id"])
        broad_span = exact_mention(body, sentences, "raw:second", "art:two",
                                   "甲公司", "head", allowed_span=(0, len(body)))
        self.assertEqual(broad_span["source_anchor_status"], "unresolved")
        missing = exact_mention(body, sentences, "raw:second", "art:two",
                                "甲系统", "tail", sentence_id=second["sentence_id"])
        self.assertEqual(missing["source_anchor_status"], "unresolved")
        self.assertEqual(missing["source_anchor_reason"], "no_exact_match_in_scope")
        self.assertIsNone(missing["sentence_id"])

    def test_cross_company_source_article_observation_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            src = root / "cross.csv"
            body = "甲公司与第三方合作。"
            with src.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["行业", "公司名称",
                    "新闻日期", "新闻标题", "新闻正文", "新闻链接"])
                writer.writeheader()
                for company in ("甲公司", "乙公司", "甲公司"):
                    writer.writerow({"行业": "测试", "公司名称": company,
                                     "新闻日期": "2026/9/29 8:00",
                                     "新闻标题": "合作报道", "新闻正文": body,
                                     "新闻链接": ""})
            out = root / "generation"
            report = prepare([src], out)
            self.assertEqual(report["cross_company_articles"], 1)
            sources = read_jsonl(out / "source_rows.jsonl")
            articles = read_jsonl(out / "articles.jsonl")
            quals = read_jsonl(out / "article_qualifications.jsonl")
            groups = read_jsonl(out / "article_observations.jsonl")
            sentences = read_jsonl(out / "sentences.jsonl")
            bodies = {r["source_row_id"]: r["body"]
                      for r in read_jsonl(out / "source_bodies.jsonl")}
            self.assertEqual(len(articles), 1)
            self.assertEqual([q["status"] for q in quals],
                             ["extractable", "duplicate", "duplicate"])
            self.assertEqual(len({r["corp_observation_id"] for r in sources}), 3)
            self.assertEqual(len({r["corp_id"] for r in sources}), 2)
            self.assertEqual(len(groups), 1)
            group = groups[0]
            self.assertEqual(group["article_id"], articles[0]["article_id"])
            self.assertEqual(group["source_row_ids"],
                             [r["source_row_id"] for r in sources])
            self.assertEqual(group["corp_observation_ids"],
                             [r["corp_observation_id"] for r in sources])
            for source, qualification in zip(sources, quals):
                self.assertEqual(qualification["source_row_id"], source["source_row_id"])
                self.assertEqual(qualification["article_id"], group["article_id"])
                self.assertEqual(qualification["primary_source_row_id"],
                                 articles[0]["primary_source_row_id"])
            self.assertNotEqual(sources[0]["corp_id"], sources[1]["corp_id"])
            self.assertNotIn("corp_id", articles[0])
            assert_input_conservation(sources, articles, quals, bodies,
                                      sentences, groups)
            broken_group = {**group,
                            "source_row_ids": group["source_row_ids"][:1],
                            "corp_observation_ids": group["corp_observation_ids"][:1]}
            with self.assertRaisesRegex(ValueError, "reverse conservation"):
                assert_input_conservation(sources, articles, quals, bodies,
                                          sentences, [broken_group])
            wrong_observation = {**group,
                                 "corp_observation_ids": [
                                     group["corp_observation_ids"][1],
                                     group["corp_observation_ids"][0],
                                     group["corp_observation_ids"][2]]}
            with self.assertRaisesRegex(ValueError, "invalid source/article/observation"):
                assert_input_conservation(sources, articles, quals, bodies,
                                          sentences, [wrong_observation])
            with self.assertRaisesRegex(ValueError, "duplicate article observation group"):
                assert_input_conservation(sources, articles, quals, bodies,
                                          sentences, [group, group])


if __name__ == "__main__":
    unittest.main()
