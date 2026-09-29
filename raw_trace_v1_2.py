"""Append-only P1-v1.2 call, response, parse and raw extraction ledger.

This module does not call a model. A caller must persist each call before sending
it, then persist even an unsuccessful response before attempting to parse it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from contracts.v1_2_identity import (CONTRACT, canonical_bytes, sha256_bytes,
                                      stable_id)
from contracts.validate_v1_2_fixture import REAL_INPUT_SHA256

META = ("run_id", "contract_version", "input_sha256", "code_commit", "kb_versions",
        "fixture_only", "fixture_namespace")
TABLES = ("model_calls", "model_response_raw", "parse_attempts", "raw_extractions",
          "call_outcomes")
KEYS = ("call_id", "raw_response_id", "parse_attempt_id", "raw_triple_id", "call_id")


def validate_generation(meta: dict) -> None:
    if meta.get("contract_version") != CONTRACT or not all(k in meta for k in META):
        raise ValueError("incomplete P1-v1.2 generation")
    if not meta["run_id"] or not meta["code_commit"] or not isinstance(meta["kb_versions"], dict):
        raise ValueError("missing generation identity")
    if meta["fixture_only"] is True:
        if (not str(meta["fixture_namespace"]).startswith("synthetic:") or
                meta["input_sha256"] == REAL_INPUT_SHA256):
            raise ValueError("synthetic generation aliases formal input")
    elif (meta["fixture_only"] is not False or meta["fixture_namespace"] is not None or
          meta["input_sha256"] != REAL_INPUT_SHA256 or
          any(str(v).lower().startswith(("fixture", "test", "synthetic"))
              for v in meta["kb_versions"].values())):
        raise ValueError("invalid formal generation")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class RawLedger:
    """Single-writer durable ledger. A retry may only repeat identical content."""

    def __init__(self, directory: Path, generation: dict):
        validate_generation(generation)
        self.directory = Path(directory)
        self.meta = {key: generation[key] for key in META}
        self.directory.mkdir(parents=True, exist_ok=True)
        self._write_blob("generation.json", canonical_bytes(self.meta))
        for table, key in zip(TABLES, KEYS):
            rows = read_jsonl(self.directory / f"{table}.jsonl")
            if len(rows) != len({row[key] for row in rows}):
                raise ValueError(f"duplicate {key} in {table}")
            for row in rows:
                self._check_meta(row)

    def _check_meta(self, row: dict) -> None:
        if any(row.get(key) != value for key, value in self.meta.items()):
            raise ValueError("mixed raw ledger generation")

    def _write_blob(self, name: str, content: bytes) -> None:
        path = self.directory / name
        if path.exists():
            if path.read_bytes() != content:
                raise ValueError(f"immutable blob conflict: {name}")
            return
        with path.open("xb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())

    def _rows(self, table: str) -> list[dict]:
        if table not in TABLES:
            raise ValueError(f"unknown table {table}")
        return read_jsonl(self.directory / f"{table}.jsonl")

    def _append(self, table: str, key: str, row: dict) -> dict:
        self._check_meta(row)
        for old in self._rows(table):
            if old[key] == row[key]:
                if old != row:
                    raise ValueError(f"immutable {table} conflict: {row[key]}")
                return old
        with (self.directory / f"{table}.jsonl").open("ab") as handle:
            handle.write(canonical_bytes(row) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        return row

    def call(self, *, article_id: str, window_sentence_ids: list[str],
             request: bytes, attempt: int, model_id: str,
             prompt_sha256: str | None = None) -> dict:
        if not article_id or not isinstance(window_sentence_ids, list) or not all(
                isinstance(x, str) and x for x in window_sentence_ids):
            raise ValueError("call needs an article and ordered sentence IDs")
        if type(attempt) is not int or attempt < 1 or not model_id:
            raise ValueError("invalid model call attempt")
        request_sha = sha256_bytes(request)
        call_id = stable_id("model_call", self.meta["run_id"], article_id,
                            window_sentence_ids, request_sha, attempt)
        request_ref = f"bytes/{call_id}.request"
        (self.directory / "bytes").mkdir(exist_ok=True)
        self._write_blob(request_ref, request)
        row = {**self.meta, "call_id": call_id, "article_id": article_id,
               "window_sentence_ids": list(window_sentence_ids),
               "request_sha256": request_sha, "request_bytes_ref": request_ref,
               "attempt": attempt,
               "model_id": model_id, "prompt_sha256": prompt_sha256}
        return self._append("model_calls", "call_id", row)

    def response(self, *, call_id: str, raw_bytes: bytes, encoding: str,
                 received_at: str, provider_metadata: dict | None = None) -> dict:
        calls = {row["call_id"]: row for row in self._rows("model_calls")}
        if call_id not in calls or not encoding or not received_at:
            raise ValueError("response without recorded call or encoding/time")
        digest = sha256_bytes(raw_bytes)
        attempt = calls[call_id]["attempt"]
        response_id = stable_id("raw_response", call_id, attempt, digest)
        for prior in self._rows("model_response_raw"):
            if prior["call_id"] == call_id and prior["raw_response_id"] != response_id:
                raise ValueError("one call cannot have two different raw responses")
        ref = f"bytes/{response_id}.bin"
        (self.directory / "bytes").mkdir(exist_ok=True)
        self._write_blob(ref, raw_bytes)
        row = {**self.meta, "raw_response_id": response_id, "call_id": call_id,
               "attempt": attempt, "response_sha256": digest,
               "byte_length": len(raw_bytes), "encoding": encoding,
               "raw_bytes_ref": ref, "received_at": received_at,
               "provider_metadata": provider_metadata or {}}
        return self._append("model_response_raw", "raw_response_id", row)

    def outcome(self, *, call_id: str, raw_response_id: str | None, status: str,
                finished_at: str, error_code: str | None = None,
                provider_usage: dict | None = None) -> dict:
        """Record final call state without rewriting the pre-request call row."""
        calls = {row["call_id"]: row for row in self._rows("model_calls")}
        responses = {row["raw_response_id"]: row for row in self._rows("model_response_raw")}
        if call_id not in calls or (raw_response_id is not None and
                (raw_response_id not in responses or
                 responses[raw_response_id]["call_id"] != call_id)):
            raise ValueError("call outcome must reference its own immutable raw response")
        if status not in {"succeeded", "failed"} or not finished_at or (
                status == "succeeded" and raw_response_id is None):
            raise ValueError("call outcome status/time invalid")
        row = {**self.meta, "call_id": call_id, "raw_response_id": raw_response_id,
               "status": status, "finished_at": finished_at,
               "error_code": error_code, "provider_usage": provider_usage or {}}
        return self._append("call_outcomes", "call_id", row)

    def assembled_calls(self) -> list[dict]:
        """Project a P1 call view; missing outcomes remain explicit pending."""
        outcomes = {row["call_id"]: row for row in self._rows("call_outcomes")}
        responses = {row["raw_response_id"]: row
                     for row in self._rows("model_response_raw")}
        return [{**call, "status": outcomes[call["call_id"]]["status"]
                 if call["call_id"] in outcomes else "pending",
                 "response_sha256": responses[details["raw_response_id"]]["response_sha256"]
                 if (details := outcomes.get(call["call_id"])) and
                 details["raw_response_id"] is not None else None,
                 "usage": details["provider_usage"] if details else {},
                 "error_code": details["error_code"] if details else None}
                for call in self._rows("model_calls")]

    def parse(self, *, raw_response_id: str, parser_id: str, parser_version: str,
              parser_config: dict, attempt_ordinal: int, parsed: dict | None,
              error_code: str | None = None,
              materialize: bool = True) -> tuple[dict, list[dict]]:
        responses = {row["raw_response_id"]: row for row in self._rows("model_response_raw")}
        calls = {row["call_id"]: row for row in self._rows("model_calls")}
        if raw_response_id not in responses or not parser_id or not parser_version:
            raise ValueError("parse without raw response or parser identity")
        if type(attempt_ordinal) is not int or attempt_ordinal < 1:
            raise ValueError("invalid parse ordinal")
        if (parsed is None) == (error_code is None):
            raise ValueError("parse needs exactly one of parsed payload or error code")
        if parsed is None and materialize:
            materialize = False
        if parsed is not None and not isinstance(parsed, dict):
            raise ValueError("parsed payload must be an object")
        if parsed is not None:
            for field in ("triples", "edges"):
                if field in parsed and (not isinstance(parsed[field], list) or
                                        any(not isinstance(item, dict) for item in parsed[field])):
                    raise ValueError(f"{field} must be a list of objects")
        parse_id = stable_id("parse_attempt", raw_response_id, parser_id,
                             parser_version, attempt_ordinal)
        payload = canonical_bytes(parsed) if parsed is not None else None
        ref = f"bytes/{parse_id}.json" if payload is not None else None
        if payload is not None:
            self._write_blob(ref, payload)
        row = {**self.meta, "parse_attempt_id": parse_id,
               "raw_response_id": raw_response_id, "parser_id": parser_id,
               "parser_version": parser_version,
               "parser_config_sha256": sha256_bytes(canonical_bytes(parser_config)),
               "attempt_ordinal": attempt_ordinal,
               "status": "parsed" if parsed is not None else "error",
               "materialized": materialize,
               "error_code": error_code, "parsed_ref": ref,
               "parsed_sha256": sha256_bytes(payload) if payload is not None else None}
        self._append("parse_attempts", "parse_attempt_id", row)
        triples: list[dict] = []
        if parsed is not None and materialize:
            for field in ("triples", "edges"):
                if field in parsed:
                    if not isinstance(parsed[field], list):
                        raise ValueError(f"{field} must be a list")
                    for ordinal, item in enumerate(parsed[field]):
                        if not isinstance(item, dict):
                            raise ValueError("raw extraction must be an object")
                        path = f"$.{field}[{ordinal}]"
                        raw_id = stable_id("raw_triple", parse_id, path, ordinal)
                        call = calls[responses[raw_response_id]["call_id"]]
                        triple = {**self.meta, "raw_triple_id": raw_id,
                                  "article_id": call["article_id"],
                                  "raw_response_id": raw_response_id,
                                  "parse_attempt_id": parse_id,
                                  "json_path": path, "triple_ordinal": ordinal,
                                  "raw_head": item.get("head"),
                                  "raw_tail": item.get("tail"),
                                  "raw_predicate": item.get("predicate"),
                                  "raw_head_type": item.get("head_type"),
                                  "raw_tail_type": item.get("tail_type"),
                                  "raw_paths": {key: f"{path}.{name}" for key, name in
                                                (("raw_head", "head"), ("raw_tail", "tail"),
                                                 ("raw_predicate", "predicate"))}}
                        triples.append(self._append("raw_extractions", "raw_triple_id", triple))
        return row, triples

    def validate(self) -> dict:
        tables = {name: self._rows(name) for name in TABLES}
        calls = {r["call_id"]: r for r in tables["model_calls"]}
        responses = {r["raw_response_id"]: r for r in tables["model_response_raw"]}
        parses = {r["parse_attempt_id"]: r for r in tables["parse_attempts"]}
        if any(len(tables[name]) != len({r[key] for r in tables[name]})
               for name, key in zip(TABLES, KEYS)):
            raise ValueError("duplicate raw ledger identity")
        for response in responses.values():
            if response["call_id"] not in calls or response["attempt"] != calls[
                    response["call_id"]]["attempt"]:
                raise ValueError("raw response call mismatch")
            data = (self.directory / response["raw_bytes_ref"]).read_bytes()
            if len(data) != response["byte_length"] or sha256_bytes(data) != response["response_sha256"]:
                raise ValueError("raw response bytes changed")
            if response["raw_response_id"] != stable_id(
                    "raw_response", response["call_id"], response["attempt"],
                    response["response_sha256"]):
                raise ValueError("raw response ID mismatch")
        for call in calls.values():
            request = (self.directory / call["request_bytes_ref"]).read_bytes()
            if (sha256_bytes(request) != call["request_sha256"] or
                    call["call_id"] != stable_id("model_call", self.meta["run_id"],
                                                  call["article_id"],
                                                  call["window_sentence_ids"],
                                                  call["request_sha256"], call["attempt"])):
                raise ValueError("model call request changed")
        for outcome in tables["call_outcomes"]:
            if (outcome["call_id"] not in calls or
                    (outcome["raw_response_id"] is not None and
                     (outcome["raw_response_id"] not in responses or
                      responses[outcome["raw_response_id"]]["call_id"] != outcome["call_id"])) or
                    outcome["status"] not in {"succeeded", "failed"} or
                    (outcome["status"] == "succeeded" and
                     outcome["raw_response_id"] is None)):
                raise ValueError("call outcome lineage invalid")
        expected: dict[str, tuple[dict, str, int, str]] = {}
        for parse in parses.values():
            if parse["raw_response_id"] not in responses:
                raise ValueError("parse response missing")
            if parse["parse_attempt_id"] != stable_id(
                    "parse_attempt", parse["raw_response_id"], parse["parser_id"],
                    parse["parser_version"], parse["attempt_ordinal"]):
                raise ValueError("parse ID mismatch")
            if parse["status"] == "parsed":
                data = (self.directory / parse["parsed_ref"]).read_bytes()
                if sha256_bytes(data) != parse["parsed_sha256"]:
                    raise ValueError("parsed bytes changed")
                parsed = json.loads(data)
                if canonical_bytes(parsed) != data:
                    raise ValueError("parsed payload not canonical")
                if parse["materialized"]:
                    for field in ("triples", "edges"):
                        for ordinal, item in enumerate(parsed.get(field, [])):
                            path = f"$.{field}[{ordinal}]"
                            raw_id = stable_id("raw_triple", parse["parse_attempt_id"],
                                               path, ordinal)
                            expected[raw_id] = (item, path, ordinal, parse["raw_response_id"])
        observed = set()
        for triple in tables["raw_extractions"]:
            if triple["parse_attempt_id"] not in parses or triple["raw_response_id"] != parses[
                    triple["parse_attempt_id"]]["raw_response_id"]:
                raise ValueError("raw extraction lineage mismatch")
            if triple["raw_triple_id"] != stable_id(
                    "raw_triple", triple["parse_attempt_id"], triple["json_path"],
                    triple["triple_ordinal"]):
                raise ValueError("raw triple ID mismatch")
            if triple["raw_triple_id"] not in expected:
                raise ValueError("extraction not present in parsed payload")
            item, path, ordinal, response_id = expected[triple["raw_triple_id"]]
            call = calls[responses[response_id]["call_id"]]
            if (triple["json_path"] != path or triple["triple_ordinal"] != ordinal or
                    triple["article_id"] != call["article_id"] or
                    any(triple[f"raw_{name}"] != item.get(name)
                        for name in ("head", "tail", "predicate")) or
                    triple["raw_head_type"] != item.get("head_type") or
                    triple["raw_tail_type"] != item.get("tail_type")):
                raise ValueError("raw extraction payload changed")
            observed.add(triple["raw_triple_id"])
        if observed != set(expected):
            raise ValueError("parse-to-extraction conservation mismatch")
        return {"model_calls": len(calls), "raw_responses": len(responses),
                "parse_attempts": len(parses), "raw_extractions": len(observed),
                "finished_calls": len(tables["call_outcomes"]),
                "pending_calls": len(calls) - len(tables["call_outcomes"])}
