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
        self.by_mention: dict[str, dict] = {}
        for row in assignments or []:
            mid = row.get("mention_id")
            if not mid or mid in self.by_mention:
                raise ValueError("属性分配的 mention_id 缺失或重复")
            if row.get("review_status") != "approved" or not row.get("decision_id"):
                raise ValueError("属性分配必须有人工批准 decision_id")
            if row.get("specific_forms") and not row.get("evidence_ids"):
                raise ValueError("SpecificForms 缺 mention 证据")
            if row.get("general_tech_domain") and not row.get("general_domain_version"):
                raise ValueError("通用技术域缺版本")
            if row.get("induced_tech_domain") and not row.get("induced_domain_version"):
                raise ValueError("归纳技术域缺版本")
            if row.get("concept_id") and not row.get("concept_version"):
                raise ValueError("concept 缺版本")
            if (row.get("specific_label") or row.get("broad_label")) and not row.get("conversion_version"):
                raise ValueError("阶段4标签转换缺版本")
            self.by_mention[mid] = row

    @classmethod
    def from_path(cls, path: Path | None) -> "ReviewedPropertyCatalog":
        if path is None or not path.exists():
            return cls([])
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("属性分配文件必须为 JSON 数组")
        return cls(data)

    def lookup(self, mention_id: str) -> dict:
        row = self.by_mention.get(mention_id)
        if row is None:
            return {**{key: None for key in P1_PROPERTY_FIELDS},
                    "property_review_status": None, "property_decision_id": None,
                    "property_version": None}
        version = {"concept": row.get("concept_version"),
                   "general_domain": row.get("general_domain_version"),
                   "induced_domain": row.get("induced_domain_version"),
                   "conversion": row.get("conversion_version")}
        return {**{key: row.get(key) for key in P1_PROPERTY_FIELDS},
                "property_review_status": "approved",
                "property_decision_id": row["decision_id"],
                "property_version": version}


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
