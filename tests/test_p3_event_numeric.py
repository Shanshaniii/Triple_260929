"""Synthetic event-scope regressions inspired by H02-043/079/083; no news data."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fact_resolution import numeric_evidence_reasons
from quality_rules import assess_relation_event


def _mention(body: str, surface: str, start: int = 0, typ: str | None = None) -> dict:
    i = body.index(surface, start)
    return {"surface": surface, "start": i, "end": i + len(surface),
            "source_anchor_status": "exact", "parsed_type": typ}


def _event(body: str, text: str, predicate: str, head: dict, tail: dict) -> tuple[dict, dict]:
    start = body.index(text)
    end = start + len(text)
    p = body.index(predicate, start, end)
    event = {"event_span": [start, end], "predicate_span": [p, p + len(predicate)]}
    evidence = {"start": 0, "end": len(body), "text": body}
    assessment = assess_relation_event(body, evidence, event, predicate, head, tail)
    return event, assessment


class EventNumericTests(unittest.TestCase):
    def test_event_scope_separates_actual_from_later_plan(self):
        body = "甲公司已部署系统，甲公司计划扩建厂房。"
        first_head = _mention(body, "甲公司")
        first_tail = _mention(body, "系统")
        _, actual = _event(body, "甲公司已部署系统", "部署", first_head, first_tail)
        self.assertEqual(actual["state"], "actual_candidate")
        self.assertEqual(actual["cue_spans"], [])
        second_head = _mention(body, "甲公司", first_head["end"])
        second_tail = _mention(body, "厂房")
        _, planned = _event(body, "甲公司计划扩建厂房", "扩建", second_head, second_tail)
        self.assertEqual(planned["state"], "planned")
        self.assertEqual([cue["surface"] for cue in planned["cue_spans"]], ["计划"])

    def test_negation_prediction_and_lexical_false_positive(self):
        for body, predicate, expected in (
            ("甲公司尚未部署系统。", "部署", "negated"),
            ("甲公司预计实现营收增长13%。", "实现", "predicted"),
            ("甲公司目标营收13亿元。", "营收", "planned"),
            ("甲公司规划建设新厂房。", "建设", "planned"),
            ("甲公司不仅实现节能，也部署了系统。", "实现", "actual_candidate"),
        ):
            head = _mention(body, "甲公司")
            tail = (_mention(body, "系统") if predicate == "部署" else
                    _mention(body, "厂房") if "厂房" in body else
                    _mention(body, "13亿元") if predicate == "营收" else
                    _mention(body, "营收") if "营收" in body else _mention(body, "节能"))
            event_text = body[:-1]
            _, assessment = _event(body, event_text, predicate, head, tail)
            with self.subTest(body=body):
                self.assertEqual(assessment["state"], expected)

    def test_yoy_growth_cannot_be_revenue_level(self):
        body = "甲公司营收同比增长13%。"
        head = _mention(body, "甲公司")
        tail = _mention(body, "营收", typ="指标")
        number = body.index("13")
        unit = body.index("%")
        compare = body.index("同比")
        fact = {"value": "13", "unit": "%", "time": None, "modality": "actual",
                "relation_event": {"event_span": [0, len(body) - 1]},
                "numeric_evidence": {
                    "value_role": "yoy_growth_rate", "comparison_kind": "year_over_year",
                    "number_span": [number, number + 2],
                    "quantity_span": [number, unit + 1], "unit_span": [unit, unit + 1],
                    "binding_span": [tail["start"], unit + 1],
                    "comparison_marker_span": [compare, compare + 2],
                    "comparison_period_span": None, "time_span": None,
                    "measurement_period_span": None, "event_time_span": None,
                    "modality_span": None,
                    "missing_reasons": {
                        "comparison_period_span": "implicit_in_yoy_marker",
                        "time_span": "not_stated", "measurement_period_span": "not_stated",
                        "event_time_span": "not_stated",
                        "modality_span": "no_explicit_marker"}}}
        evidence = {"start": 0, "end": len(body), "text": body}
        self.assertEqual(numeric_evidence_reasons(fact, head, tail, evidence, body), [])
        wrong_level = {**fact, "numeric_evidence": {**fact["numeric_evidence"],
                                                  "value_role": "level"}}
        self.assertIn("numeric_level_vs_change_conflict",
                      numeric_evidence_reasons(wrong_level, head, tail, evidence, body))
        value_tail = _mention(body, "13%", typ="指标")
        self.assertIn("numeric_value_used_as_tail_node",
                      numeric_evidence_reasons(fact, head, value_tail, evidence, body))

    def test_measurement_period_and_competing_numbers(self):
        body = "2025年上半年，甲公司海外营收已达2.66亿元，同比增长47.77%。未来公司将扩张。"
        head = _mention(body, "甲公司")
        tail = _mention(body, "海外营收", typ="指标")
        number = body.index("2.66")
        unit = body.index("亿元", number)
        period = body.index("2025年上半年")
        first_end = body.index("，", unit)
        event, assessment = _event(body, body[:first_end], "已达", head, tail)
        self.assertEqual(assessment["state"], "actual_candidate")
        fact = {"value": "2.66", "unit": "亿元", "time": "2025-H1",
                "modality": "actual", "relation_event": event,
                "numeric_evidence": {
                    "value_role": "level", "comparison_kind": "none",
                    "number_span": [number, number + 4],
                    "quantity_span": [number, unit + 2], "unit_span": [unit, unit + 2],
                    "binding_span": [tail["start"], unit + 2],
                    "comparison_marker_span": None, "comparison_period_span": None,
                    "time_span": [period, period + len("2025年上半年")],
                    "time_surface": "2025年上半年", "time_role": "measurement_period",
                    "measurement_period_span": [period, period + len("2025年上半年")],
                    "event_time_span": None, "modality_span": None,
                    "missing_reasons": {
                        "comparison_marker_span": "not_applicable",
                        "comparison_period_span": "not_applicable",
                        "event_time_span": "not_stated",
                        "modality_span": "no_explicit_marker"}}}
        evidence = {"start": 0, "end": len(body), "text": body}
        self.assertEqual(numeric_evidence_reasons(fact, head, tail, evidence, body), [])
        broad = {**fact, "numeric_evidence": {**fact["numeric_evidence"],
                                             "binding_span": [tail["start"], body.index("%。") + 1]},
                 "relation_event": {"event_span": [0, body.index("%。") + 1]}}
        self.assertIn("numeric_binding_has_competing_number",
                      numeric_evidence_reasons(broad, head, tail, evidence, body))

    def test_numeric_literal_and_comparison_marker_are_exactly_bound(self):
        body = "甲公司营收同比增长13.5%，另一指标同比增长13%。"
        head = _mention(body, "甲公司")
        tail = _mention(body, "营收", typ="指标")
        number = body.index("13.5")
        unit = body.index("%")
        marker = body.index("同比")
        evidence = {"start": 0, "end": len(body), "text": body}
        fields = {"value_role": "yoy_growth_rate",
                  "comparison_kind": "year_over_year",
                  "number_span": [number, number + 4],
                  "quantity_span": [number, unit + 1],
                  "unit_span": [unit, unit + 1],
                  "binding_span": [tail["start"], unit + 1],
                  "comparison_marker_span": [marker, marker + 2],
                  "comparison_period_span": None,
                  "time_span": None, "measurement_period_span": None,
                  "event_time_span": None, "modality_span": None,
                  "missing_reasons": {
                      "comparison_period_span": "implicit_in_yoy_marker",
                      "time_span": "not_stated", "measurement_period_span": "not_stated",
                      "event_time_span": "not_stated", "modality_span": "no_explicit_marker"}}
        fact = {"value": "13.5", "unit": "%", "time": None,
                "modality": "actual",
                "relation_event": {"event_span": [0, unit + 1]},
                "numeric_evidence": fields}
        self.assertEqual(numeric_evidence_reasons(fact, head, tail, evidence, body), [])
        wrong_value = {**fact, "value": "13"}
        self.assertIn("numeric_value_mismatch",
                      numeric_evidence_reasons(wrong_value, head, tail, evidence, body))
        other_marker = body.index("同比", unit)
        wrong_marker = {**fact, "relation_event": {"event_span": [0, len(body)]},
                        "numeric_evidence": {**fields,
                                             "comparison_marker_span": [other_marker,
                                                                        other_marker + 2]}}
        self.assertIn("numeric_comparison_marker_outside_binding",
                      numeric_evidence_reasons(wrong_marker, head, tail, evidence, body))

    def test_publication_date_cannot_replace_measurement_period(self):
        body = "2026年9月公告：甲公司2025年营收达到13亿元。"
        head = _mention(body, "甲公司")
        tail = _mention(body, "营收", typ="指标")
        number = body.index("13")
        unit = body.index("亿元")
        published = [0, len("2026年9月")]
        measured_start = body.index("2025年")
        measured = [measured_start, measured_start + len("2025年")]
        evidence = {"start": 0, "end": len(body), "text": body}
        fact = {"value": "13", "unit": "亿元", "time": "2025",
                "modality": "actual", "relation_event": {"event_span": [0, len(body) - 1]},
                "numeric_evidence": {
                    "value_role": "level", "comparison_kind": "none",
                    "number_span": [number, number + 2],
                    "quantity_span": [number, unit + 2],
                    "unit_span": [unit, unit + 2],
                    "binding_span": [tail["start"], unit + 2],
                    "comparison_marker_span": None,
                    "comparison_period_span": None,
                    "time_span": published, "time_surface": body[:published[1]],
                    "time_role": "measurement_period",
                    "measurement_period_span": measured,
                    "event_time_span": None, "modality_span": None,
                    "missing_reasons": {"comparison_marker_span": "not_stated",
                                        "comparison_period_span": "not_stated",
                                        "event_time_span": "not_stated",
                                        "modality_span": "not_stated"}}}
        self.assertIn("numeric_measurement_period_mismatch",
                      numeric_evidence_reasons(fact, head, tail, evidence, body))


if __name__ == "__main__":
    unittest.main()
