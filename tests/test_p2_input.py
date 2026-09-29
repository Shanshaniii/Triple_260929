from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from extract_batch import main as extract_main, read_company_csv, source_mentions
from input_ledger import (InputPolicy, Qualification, assert_input_conservation,
                          qualification_record)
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
        self.assertIsNone(unresolved["occurrence_ordinal"])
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
        self.assertIsNone(ambiguous["occurrence_ordinal"])
        self.assertEqual(ambiguous["requested_occurrence_ordinal"], 0)
        self.assertEqual(ambiguous["source_anchor_reason"],
                         "ambiguous_without_source_scope")
        other_hint = exact_mention(body, sentences, "raw:second", "art:two",
                                   "甲公司", "head", 1)
        self.assertIsNone(other_hint["occurrence_ordinal"])
        self.assertEqual(other_hint["requested_occurrence_ordinal"], 1)
        self.assertEqual(other_hint["mention_id"], ambiguous["mention_id"])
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

    def test_qualification_event_key_is_scoped_to_generation_and_decision(self):
        source_id = "src:one"
        article_id = "art:one"
        first, first_event = qualification_record(
            source_id, article_id, source_id,
            Qualification("extractable", "no_exclusion_evidence"),
            "policy:v1", "run:first")
        retry, retry_event = qualification_record(
            source_id, article_id, source_id,
            Qualification("extractable", "no_exclusion_evidence"),
            "policy:v1", "run:first")
        next_run, next_event = qualification_record(
            source_id, article_id, source_id,
            Qualification("extractable", "no_exclusion_evidence"),
            "policy:v1", "run:next")
        changed, changed_event = qualification_record(
            source_id, article_id, source_id,
            Qualification("review_input", "A1A2_boundary_pending"),
            "policy:v1", "run:next")
        self.assertEqual(first, retry)
        self.assertEqual(first_event, retry_event)
        self.assertEqual(first["source_event_key"], first_event["source_event_key"])
        self.assertNotEqual(first["source_event_key"], source_id)
        self.assertEqual(first["decision_id"], next_run["decision_id"])
        self.assertNotEqual(first_event["source_event_key"],
                            next_event["source_event_key"])
        self.assertNotEqual(next_event["source_event_key"],
                            changed_event["source_event_key"])

    def test_cross_company_source_article_observation_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            src = root / "cross.csv"
            body = "甲公司与第三方合作。"
            with src.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["行业", "公司名称",
                    "新闻日期", "新闻标题", "新闻正文", "新闻链接"])
                writer.writeheader()
                for company, text in (("甲公司", body), ("乙公司", body),
                                      ("甲公司", body), ("乙公司", "")):
                    writer.writerow({"行业": "测试", "公司名称": company,
                                     "新闻日期": "2026/9/29 8:00",
                                     "新闻标题": "合作报道", "新闻正文": text,
                                     "新闻链接": ""})
            out = root / "generation"
            report = prepare([src], out)
            self.assertEqual(report["cross_company_articles"], 1)
            sources = read_jsonl(out / "source_rows.jsonl")
            articles = read_jsonl(out / "articles.jsonl")
            quals = read_jsonl(out / "article_qualifications.jsonl")
            groups = read_jsonl(out / "article_observations.jsonl")
            observations = read_jsonl(out / "corp_observations.jsonl")
            sentences = read_jsonl(out / "sentences.jsonl")
            bodies = {r["source_row_id"]: r["body"]
                      for r in read_jsonl(out / "source_bodies.jsonl")}
            self.assertEqual(len(articles), 1)
            self.assertEqual([q["status"] for q in quals],
                             ["extractable", "duplicate", "duplicate", "skipped"])
            self.assertEqual(len({r["corp_observation_id"] for r in sources}), 4)
            self.assertEqual(len({r["corp_id"] for r in sources}), 2)
            self.assertEqual(len(observations), len(sources))
            for source, qualification, observation in zip(sources, quals, observations):
                self.assertEqual(observation["source_row_id"], source["source_row_id"])
                self.assertEqual(observation["corp_observation_id"],
                                 source["corp_observation_id"])
                self.assertEqual(observation["observation_corp_id"], source["corp_id"])
                self.assertEqual(observation["article_id"], qualification["article_id"])
                self.assertEqual(observation["qualification_decision_id"],
                                 qualification["decision_id"])
                self.assertEqual(observation["source_context"]["title"], source["title"])
            self.assertIsNone(observations[-1]["article_id"])
            self.assertEqual(observations[-1]["qualification_reason_code"], "empty_body")
            self.assertEqual(len(groups), 1)
            group = groups[0]
            self.assertEqual(group["article_id"], articles[0]["article_id"])
            self.assertEqual(group["source_row_ids"],
                             [r["source_row_id"] for r in sources[:3]])
            self.assertEqual(group["corp_observation_ids"],
                             [r["corp_observation_id"] for r in sources[:3]])
            for source, qualification in zip(sources[:3], quals[:3]):
                self.assertEqual(qualification["source_row_id"], source["source_row_id"])
                self.assertEqual(qualification["article_id"], group["article_id"])
                self.assertEqual(qualification["primary_source_row_id"],
                                 articles[0]["primary_source_row_id"])
            self.assertNotEqual(sources[0]["corp_id"], sources[1]["corp_id"])
            self.assertNotIn("corp_id", articles[0])
            assert_input_conservation(sources, articles, quals, bodies,
                                      sentences, groups, observations)
            with self.assertRaisesRegex(ValueError, "corp observation conservation"):
                assert_input_conservation(sources, articles, quals, bodies,
                                          sentences, groups, observations[:-1])
            wrong_corp = {**observations[1], "observation_corp_id": sources[0]["corp_id"]}
            with self.assertRaisesRegex(ValueError, "invalid source/corp observation"):
                assert_input_conservation(sources, articles, quals, bodies,
                                          sentences, groups,
                                          [observations[0], wrong_corp, *observations[2:]])
            wrong_article = {**observations[1], "article_id": None}
            with self.assertRaisesRegex(ValueError, "invalid source/corp observation"):
                assert_input_conservation(sources, articles, quals, bodies,
                                          sentences, groups,
                                          [observations[0], wrong_article, *observations[2:]])
            wrong_run = {**observations[1], "run_id": "run:other"}
            with self.assertRaisesRegex(ValueError, "invalid source/corp observation"):
                assert_input_conservation(sources, articles, quals, bodies,
                                          sentences, groups,
                                          [observations[0], wrong_run, *observations[2:]])
            reused_event_key = {**quals[1],
                                "source_event_key": quals[0]["source_event_key"]}
            with self.assertRaisesRegex(ValueError, "duplicate qualification source_event_key"):
                assert_input_conservation(sources, articles,
                                          [quals[0], reused_event_key, *quals[2:]],
                                          bodies, sentences, groups, observations)
            broken_group = {**group,
                            "source_row_ids": group["source_row_ids"][:1],
                            "corp_observation_ids": group["corp_observation_ids"][:1]}
            with self.assertRaisesRegex(ValueError, "reverse conservation"):
                assert_input_conservation(sources, articles, quals, bodies,
                                          sentences, [broken_group], observations)
            wrong_observation = {**group,
                                 "corp_observation_ids": [
                                     group["corp_observation_ids"][1],
                                     group["corp_observation_ids"][0],
                                     group["corp_observation_ids"][2]]}
            with self.assertRaisesRegex(ValueError, "invalid source/article/observation"):
                assert_input_conservation(sources, articles, quals, bodies,
                                          sentences, [wrong_observation], observations)
            with self.assertRaisesRegex(ValueError, "duplicate article observation group"):
                assert_input_conservation(sources, articles, quals, bodies,
                                          sentences, [group, group], observations)


if __name__ == "__main__":
    unittest.main()
