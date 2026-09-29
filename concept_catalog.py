"""Exact, typed concept labels with shared and industry-specific namespaces."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

P1_PROPERTY_FIELDS = ("concept_id", "concept_label", "specific_forms",
                      "specific_label", "broad_label", "general_tech_domain",
                      "induced_tech_domain")


class ReviewedPropertyCatalog:
    """Load external human decisions as properties; empty input is safe.

    This loader does not infer concepts from substrings, co-occurrence, or
    frequency.  It never writes a KB.  ``specific_forms`` requires mention
    evidence, and the two technology-domain tables retain separate versions.
    """

    def __init__(self, assignments: list[dict] | None = None):
        self.by_mention: dict[str, list[dict]] = {}
        for row in assignments or []:
            mid = row.get("mention_id")
            if not mid or not row.get("article_id"):
                raise ValueError("属性断言缺 mention/文章源锚")
            if row.get("review_status") != "approved" or not row.get("decision_id") or not row.get("evidence_ids"):
                raise ValueError("属性断言必须有人工批准与证据")
            if row.get("property_name"):
                items = [row]
            else:
                versions = {"concept_id": "concept_version", "concept_label": "concept_version",
                            "specific_forms": "specific_forms_version",
                            "specific_label": "conversion_version", "broad_label": "conversion_version",
                            "general_tech_domain": "general_domain_version",
                            "induced_tech_domain": "induced_domain_version"}
                items = [{**row, "property_name": field, "value": row[field],
                          "version": row.get(versions[field])}
                         for field in P1_PROPERTY_FIELDS if row.get(field) is not None]
            if not items:
                raise ValueError("属性断言没有值")
            for item in items:
                field = item.get("property_name")
                if field not in P1_PROPERTY_FIELDS or item.get("value") is None or not item.get("version"):
                    raise ValueError("属性断言缺字段、值或版本")
                if field == "specific_forms" and (not isinstance(item["value"], list)
                                                  or not all(isinstance(x, str) and x for x in item["value"])):
                    raise ValueError("SpecificForms 必须为具体形态列表")
                self.by_mention.setdefault(mid, []).append({
                    "mention_id": mid, "article_id": row["article_id"],
                    "property_name": field, "value": item["value"],
                    "evidence_ids": list(row["evidence_ids"]),
                    "decision_id": row["decision_id"], "review_status": "approved",
                    "version": item["version"]})

    @classmethod
    def from_path(cls, path: Path | None) -> "ReviewedPropertyCatalog":
        if path is None or not path.exists():
            return cls([])
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("属性分配文件必须为 JSON 数组")
        return cls(data)

    def lookup(self, mention_id: str) -> dict:
        assertions = self.by_mention.get(mention_id, [])
        if not assertions:
            return {**{key: None for key in P1_PROPERTY_FIELDS},
                    "property_review_status": None, "property_decision_id": None,
                    "property_version": None, "property_assertions": []}
        values = {key: None for key in P1_PROPERTY_FIELDS}
        for field in P1_PROPERTY_FIELDS:
            items = [item for item in assertions if item["property_name"] == field]
            if field == "specific_forms" and items:
                values[field] = sorted({value for item in items for value in item["value"]})
            elif items:
                variants = {json.dumps(item["value"], ensure_ascii=False, sort_keys=True)
                            for item in items}
                if len(variants) > 1:
                    raise ValueError(f"同 mention 属性冲突: {field}")
                values[field] = items[0]["value"]
        return {**values,
                "property_review_status": "approved",
                "property_decision_id": None,
                "property_version": None,
                "property_assertions": list(assertions)}


def normalize_name(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value or "").strip().casefold().split())


class ConceptCatalog:
    def __init__(self, data: dict):
        if "schema_version" not in data:
            data = {"schema_version": 1, "shared": {
                label: {"aliases": spec.get("aliases", []),
                        "entity_types": ["技术", "概念"],
                        "broad_label": spec.get("domain")}
                for label, spec in data.items()
            }, "industries": {}}
        if data.get("schema_version") != 1:
            raise ValueError("concept catalog schema_version 必须为 1")
        self.index: dict[tuple[str, str], dict] = {}
        self.concepts: dict[str, dict] = {}
        for scope, concepts in [("shared", data.get("shared", {})),
                                *[(industry, rows) for industry, rows in data.get("industries", {}).items()]]:
            for label, spec in concepts.items():
                if not isinstance(spec, dict):
                    raise ValueError(f"概念定义不是对象: {label}")
                entity_types = set(spec.get("entity_types") or ())
                if not entity_types or not entity_types <= {"技术", "概念", "系统", "数据", "方案", "任务"}:
                    raise ValueError(f"概念 {label} 的适用类型无效")
                aliases = [label, *(spec.get("aliases") or [])]
                if any(not isinstance(name, str) or not name.strip() for name in aliases):
                    raise ValueError(f"概念 {label} 有空别名")
                item = {"concept_label": label, "broad_label": spec.get("broad_label"),
                        "scope": scope, "entity_types": sorted(entity_types)}
                self.concepts[f"{scope}::{label}"] = item
                for name in aliases:
                    key = (scope, normalize_name(name))
                    if key in self.index and self.index[key]["concept_label"] != label:
                        raise ValueError(f"概念别名冲突: {scope} / {name}")
                    self.index[key] = item

    @classmethod
    def from_path(cls, path: Path) -> "ConceptCatalog":
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def lookup(self, name: str, entity_type: str, industry: str = "") -> dict | None:
        key = normalize_name(name)
        item = self.index.get((industry, key)) or self.index.get(("shared", key))
        if not item or entity_type not in item["entity_types"]:
            return None
        return dict(item)


def audit_assignments(entities: list[dict], catalog: ConceptCatalog) -> dict:
    """Report assignments and possible contamination without inventing labels."""
    groups: dict[str, dict] = {}
    anomalies = []
    for entity in entities:
        label = entity.get("concept_label")
        if not label:
            continue
        name = str(entity.get("canonical_name") or "")
        typ = str(entity.get("type") or entity.get("entity_type") or "")
        industry = str(entity.get("industry") or "")
        match = catalog.lookup(name, typ, industry)
        if not match or match["concept_label"] != label:
            anomalies.append({"entity_id": entity.get("canonical_id") or entity.get("entity_id"),
                              "name": name, "type": typ, "concept_label": label,
                              "reason": "label_not_licensed_by_exact_typed_alias"})
        group = groups.setdefault(label, {"mentions": 0, "surface_forms": set(),
                                          "types": set(), "industries": set()})
        group["mentions"] += 1
        group["surface_forms"].add(name)
        group["types"].add(typ)
        if industry:
            group["industries"].add(industry)
    return {
        "concepts": {
            label: {"mentions": item["mentions"],
                    "surface_forms": sorted(item["surface_forms"]),
                    "types": sorted(item["types"]),
                    "industries": sorted(item["industries"])}
            for label, item in sorted(groups.items())
        },
        "anomalies": anomalies,
    }
