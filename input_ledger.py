"""Versioned, conservative P2 input qualifications and ledger validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from contracts.v1_2_identity import (CONTRACT, VERSION, append_decision_event,
                                     decision_id as contract_decision_id,
                                     request_fingerprint, source_event_key,
                                     sha256_text, stable_id as contract_id)
from source_anchor import BOUNDARY_VERSION

POLICY_VERSION = "p2-input-policy-v3"
QUALIFICATION_EVENT_KEY_VERSION = VERSION
CORP_OBSERVATION_VERSION = "p2-corp-observation-v1"
PLACEHOLDER_MARKER = "【结构化占位正文】"
STATUSES = frozenset({"extractable", "duplicate", "skipped", "review_input"})

# Each of these is a complete body, not a substring test on a news article.
_COMPLETE_TEMPLATE = frozenset({"修改于", "阅读原文", "点击阅读原文", "END\n阅读原文"})

# Individually cited cases from this frozen input, not a keyword classifier.
# CA-001/002 were expressly found irrelevant in B01 and the total-control
# pending-standards note. CA-005 is still awaiting the user's boundary ruling.
_AUDITED_CASES = {
    "src:f503c6c2e9129de2051ead563640102fdc6e8c1d484c1ff80fe0cfb8ea762b0c":
        ("skipped", "B01_CA-001_obviously_unrelated"),
    "src:d02a12b9f1ab040917b776e418d5ce9535d64a2043d5c114033a72a66338f2d3":
        ("skipped", "B01_CA-002_obviously_unrelated"),
    "src:156492cc54fdd6b65bc7f8267afcbe03154f4662f0b43eae048c318a921fbb07":
        ("review_input", "B01_CA-005_A1A2_boundary_pending"),
    # Five H01 sample bodies were inspected in full. They contain greetings or
    # promotional copy without an established target-company business fact;
    # A1/A2 still needs to decide their final relevance.
    "src:6ff258efcc53a8909ac6468e8bed39e79e26d7dde7765de8bc253b3171c64f58":
        ("review_input", "H01_greeting_A1A2_boundary_pending"),
    "src:f114329644642a26d1df891c3cb286349172fb006aa167cfb34345c27904d50e":
        ("review_input", "H01_greeting_A1A2_boundary_pending"),
    "src:1afcd706a2c28ee90782b3b66f325b0ba983618aba3e479f10771591f43eb868":
        ("review_input", "H01_greeting_A1A2_boundary_pending"),
    "src:a8487af4df70107e6ab9edc2f4f4497e23641d1f815b94c0f62d483d902eb906":
        ("review_input", "H01_greeting_A1A2_boundary_pending"),
    "src:3afab25b095f4aa0258d1abadc8c6ec27bc43fa322a737848dc37568e6c76370":
        ("review_input", "H01_greeting_A1A2_boundary_pending"),
}


@dataclass(frozen=True)
class Qualification:
    status: str
    reason_code: str
    evidence_span: dict | None = None


# A1/A2 may install an approved, versioned rule later. It must return None
# for uncertain/company-background articles; no keyword-only semantic verdict.
RelevanceRule = Callable[[str, str, str], Qualification | None]


@dataclass(frozen=True)
class InputPolicy:
    version: str = POLICY_VERSION
    relevance_rule: RelevanceRule | None = None

    def __post_init__(self) -> None:
        if self.relevance_rule is not None and self.version == POLICY_VERSION:
            raise ValueError("custom relevance rule requires a new policy version")

    def classify(self, body: str, title: str, company: str,
                 source_row_id: str | None = None) -> Qualification:
        if not body.strip():
            return Qualification("skipped", "empty_body")
        pos = body.find(PLACEHOLDER_MARKER)
        if pos >= 0:
            return Qualification("skipped", "structured_placeholder",
                                 {"start": pos, "end": pos + len(PLACEHOLDER_MARKER),
                                  "text": PLACEHOLDER_MARKER})
        compact = body.strip()
        if compact in _COMPLETE_TEMPLATE:
            start = body.index(compact)
            return Qualification("skipped", "complete_navigation_template",
                                 {"start": start, "end": start + len(compact),
                                 "text": compact})
        if source_row_id in _AUDITED_CASES:
            status, reason = _AUDITED_CASES[source_row_id]
            return Qualification(status, reason,
                                 {"start": 0, "end": len(body), "text": body})
        if self.relevance_rule:
            verdict = self.relevance_rule(body, title, company)
            if verdict is not None:
                if verdict.status not in {"skipped", "review_input", "extractable"}:
                    raise ValueError("relevance rule returned invalid status")
                if verdict.status == "skipped" and not verdict.evidence_span:
                    raise ValueError("skipped relevance decision requires evidence_span")
                return verdict
        # A short fragment without sentence punctuation needs human judgment.
        # Length by itself never proves irrelevance.
        if len(compact) < 30 and not any(x in compact for x in "。！？；!?;"):
            return Qualification("review_input", "short_fragment_boundary_pending")
        return Qualification("extractable", "no_exclusion_evidence")


def qualification_record(source_row_id: str, article_id: str | None,
                         primary_source_row_id: str | None, verdict: Qualification,
                         policy_version: str, ledger: list[dict],
                         created_at: str, meta: dict) -> tuple[dict, dict]:
    if verdict.status not in STATUSES:
        raise ValueError("invalid qualification status")
    if verdict.status == "duplicate" and not primary_source_row_id:
        raise ValueError("duplicate without primary source")
    after = {"status": verdict.status, "reason_code": verdict.reason_code,
             "article_id": article_id, "primary_source_row_id": primary_source_row_id,
             "evidence_span": verdict.evidence_span, "policy_version": policy_version}
    request = {
        "run_id": meta["run_id"], "contract_version": CONTRACT,
        "target_kind": "source_row", "target_id": source_row_id,
        "stage": "article_qualification", "step": "deterministic_prepare",
        "origin_kind": "source_row", "origin_ref": source_row_id,
        "origin_action_ordinal": 1, "request_value": after,
        "after": after, "candidate_ids": [], "evidence_ids": [],
        "method": "p2_input_policy", "rule_id": verdict.reason_code,
        "kb_version": None, "reviewer": "p2-input-policy",
        "decided_at": created_at, "status": "active",
        "reason_code": verdict.reason_code,
    }
    event = append_decision_event(ledger, request)
    record = {
        **meta,
        "source_row_id": source_row_id,
        "article_id": article_id,
        "status": verdict.status,
        "reason_code": verdict.reason_code,
        "evidence_span": verdict.evidence_span,
        "policy_version": policy_version,
        "decision_id": event["decision_id"],
        "primary_source_row_id": primary_source_row_id,
        "source_event_key": event["source_event_key"],
        "decision_ledger_seq": event["ledger_seq"],
    }
    return record, event


def observation_source_context(source_row: dict) -> dict:
    """Copy compact provenance while retaining the source row as authority."""
    return {key: source_row[key] for key in
            ("source", "title", "published_at_raw", "url", "body_sha256")}


def assert_input_conservation(source_rows: list[dict], articles: list[dict],
                              qualifications: list[dict], bodies: dict[str, str],
                              sentences: list[dict],
                              article_observations: list[dict],
                              corp_observations: list[dict],
                              decisions: list[dict]) -> None:
    if len(source_rows) != len(qualifications):
        raise ValueError("source row/qualification conservation failed")
    source_ids = [r["source_row_id"] for r in source_rows]
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("duplicate source_row_id")
    if set(source_ids) != {q["source_row_id"] for q in qualifications}:
        raise ValueError("qualification source row mismatch")
    article_by_id = {a["article_id"]: a for a in articles}
    if len(article_by_id) != len(articles):
        raise ValueError("duplicate article_id")
    source_by_id = {r["source_row_id"]: r for r in source_rows}
    generation = {key: source_rows[0][key] for key in
                  ("run_id", "contract_version", "input_sha256", "code_commit",
                   "namespace", "decision_cutoff_seq", "fixture_only")}
    if (generation["contract_version"] != CONTRACT
            or generation["decision_cutoff_seq"] != len(decisions)
            or not generation["run_id"] or not generation["code_commit"]):
        raise ValueError("invalid generation provenance or cutoff")
    for kind, records in (("source", source_rows), ("article", articles),
                          ("qualification", qualifications),
                          ("sentence", sentences),
                          ("article_observation", article_observations),
                          ("corp_observation", corp_observations)):
        if any(any(row.get(key) != value for key, value in generation.items())
               or row.get("as_of_run_id") != generation["run_id"]
               for row in records):
            raise ValueError(f"cross-generation {kind} record")
    for source in source_rows:
        if source["source_row_id"] != contract_id(
                "source_row", source["namespace"], source["source_input_sha256"],
                source["row_number"]):
            raise ValueError("non-normative source_row_id")
        if (source["source_row_id"] not in bodies
                or source["body_sha256"] != sha256_text(bodies[source["source_row_id"]])):
            raise ValueError("source body hash mismatch")
        if source["article_id"] is not None and source["article_id"] not in article_by_id:
            raise ValueError("source row points to missing article")
    for article in articles:
        primary = source_by_id.get(article["primary_source_row_id"])
        if (primary is None or
                article["article_id"] != contract_id("article", article["namespace"],
                                                      article["body_sha256"]) or
                primary["article_id"] != article["article_id"] or
                primary["body_sha256"] != article["body_sha256"]):
            raise ValueError("non-normative or dangling article")
    observation_ids = [r["corp_observation_id"] for r in source_rows]
    if len(set(observation_ids)) != len(observation_ids):
        raise ValueError("duplicate corp_observation_id")
    qualification_by_source = {q["source_row_id"]: q for q in qualifications}
    event_keys = [q["source_event_key"] for q in qualifications]
    if len(set(event_keys)) != len(event_keys):
        raise ValueError("duplicate qualification source_event_key")
    if len(decisions) != len(qualifications):
        raise ValueError("source row/decision event conservation failed")
    decision_by_id = {e["decision_id"]: e for e in decisions}
    if len(decision_by_id) != len(decisions):
        raise ValueError("duplicate decision_id")
    for index, event in enumerate(decisions, 1):
        if (event["run_id"] != generation["run_id"]
                or event["contract_version"] != generation["contract_version"]
                or event["ledger_seq"] != index or event["target_seq"] != 1
                or event["before"] is not None or event["supersedes"] is not None
                or event["source_event_key"] != source_event_key(event)
                or event["request_fingerprint"] != request_fingerprint(event)
                or event["decision_id"] != contract_decision_id(event)):
            raise ValueError("invalid qualification decision event chain")
        q = qualification_by_source.get(event["target_id"])
        if (q is None or event["target_kind"] != "source_row"
                or event["stage"] != "article_qualification"
                or q["decision_id"] != event["decision_id"]
                or q["source_event_key"] != event["source_event_key"]
                or q["decision_ledger_seq"] != index
                or event["after"] != {
                    "status": q["status"], "reason_code": q["reason_code"],
                    "article_id": q["article_id"],
                    "primary_source_row_id": q["primary_source_row_id"],
                    "evidence_span": q["evidence_span"],
                    "policy_version": q["policy_version"]}):
            raise ValueError("qualification/decision event mismatch")
    if len(corp_observations) != len(source_rows):
        raise ValueError("source row/corp observation conservation failed")
    if (len({o["source_row_id"] for o in corp_observations}) != len(source_rows)
            or len({o["corp_observation_id"] for o in corp_observations})
            != len(source_rows)):
        raise ValueError("duplicate or missing corp observation")
    observation_by_id = {o["corp_observation_id"]: o for o in corp_observations}
    for observation in corp_observations:
        source_row_id = observation["source_row_id"]
        source = source_by_id.get(source_row_id)
        if source is None:
            raise ValueError("corp observation points to missing source row")
        qualification = qualification_by_source[source_row_id]
        if (observation["corp_observation_id"] != source["corp_observation_id"]
                or observation["observation_corp_id"] != source["corp_id"]
                or observation["corp_observation_id"] != contract_id(
                    "corp_observation", source_row_id, source["corp_id"])
                or observation["article_id"] != qualification["article_id"]
                or observation["qualification_decision_id"] != qualification["decision_id"]
                or observation["qualification_status"] != qualification["status"]
                or observation["qualification_reason_code"] != qualification["reason_code"]
                or observation["input_sha256"] != source["input_sha256"]
                or observation["run_id"] != qualification["run_id"]
                or observation["contract_version"] != qualification["contract_version"]
                or observation["observation_version"] != CORP_OBSERVATION_VERSION
                or observation["source_context"] != observation_source_context(source)):
            raise ValueError("invalid source/corp observation/qualification link")
    observation_links: dict[str, str] = {}
    if len({g["article_id"] for g in article_observations}) != len(article_observations):
        raise ValueError("duplicate article observation group")
    for group in article_observations:
        article_id = group["article_id"]
        if article_id not in article_by_id:
            raise ValueError("observation group points to missing article")
        source_row_ids = group["source_row_ids"]
        corp_observation_ids = group["corp_observation_ids"]
        if not source_row_ids or len(source_row_ids) != len(corp_observation_ids):
            raise ValueError("observation/source row pairing mismatch")
        for source_row_id, observation_id in zip(source_row_ids, corp_observation_ids):
            source = source_by_id.get(source_row_id)
            linked_observation = observation_by_id.get(observation_id)
            if (source is None or source["corp_observation_id"] != observation_id
                    or linked_observation is None
                    or linked_observation["article_id"] != article_id
                    or source_row_id in observation_links
                    or qualification_by_source[source_row_id]["article_id"] != article_id):
                raise ValueError("invalid source/article/observation link")
            observation_links[source_row_id] = article_id
        if article_by_id[article_id]["primary_source_row_id"] not in source_row_ids:
            raise ValueError("article primary absent from observation group")
    if observation_links != {q["source_row_id"]: q["article_id"]
                             for q in qualifications if q["article_id"] is not None}:
        raise ValueError("source/article/observation reverse conservation failed")
    for q in qualifications:
        if q["status"] not in STATUSES:
            raise ValueError("invalid qualification state")
        article = article_by_id.get(q["article_id"])
        if (source_by_id[q["source_row_id"]]["article_id"] != q["article_id"]
                or q["decision_cutoff_seq"] != len(decisions)
                or q["as_of_run_id"] != q["run_id"]):
            raise ValueError("qualification source/as-of mismatch")
        if q["article_id"] is not None and article is None:
            raise ValueError("dangling article reference")
        if q["status"] == "duplicate":
            if not article or q["primary_source_row_id"] != article["primary_source_row_id"]:
                raise ValueError("invalid duplicate primary")
            if q["source_row_id"] == q["primary_source_row_id"]:
                raise ValueError("primary marked duplicate")
        if q["status"] == "skipped" and not q["reason_code"]:
            raise ValueError("unexplained skip")
        span = q["evidence_span"]
        if span and bodies[q["source_row_id"]][span["start"]:span["end"]] != span["text"]:
            raise ValueError("qualification evidence does not match source")
    for sentence in sentences:
        article = article_by_id[sentence["article_id"]]
        body = bodies[article["primary_source_row_id"]]
        if sentence["sentence_id"] != contract_id(
                "sentence", sentence["article_id"], BOUNDARY_VERSION,
                sentence["start"], sentence["end"]):
            raise ValueError("non-normative sentence_id")
        if body[sentence["start"]:sentence["end"]] != sentence["text"]:
            raise ValueError("sentence span does not match raw source")
