"""Exact, typed concept labels with shared and industry-specific namespaces."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path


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
