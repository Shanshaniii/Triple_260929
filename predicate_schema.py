"""Chinese fine predicates and the 8+1 relation classes.

Raw wording is evidence, not a class label. Aliases here are deliberately
small and unambiguous; candidate mappings from older experiments are never
silently promoted to facts.
"""

from __future__ import annotations

from collections import defaultdict

PREDICATE_CLASS = {
    "部署": "部署采用", "建成": "部署采用", "落地": "部署采用", "落户": "部署采用",
    "设立": "部署采用", "启动": "部署采用", "构建": "部署采用", "布局": "部署采用",
    "技术用于": "技术应用", "采用": "技术应用", "基于": "技术应用", "应用": "技术应用",
    "包含": "集成融合", "组成": "集成融合", "协同": "集成融合",
    "支撑": "赋能支撑", "提供服务": "赋能支撑", "预警": "赋能支撑",
    "实施": "管理运维", "参与": "管理运维", "承办": "管理运维",
    "增长": "数据生成", "下降": "数据生成", "比例": "数据生成",
    "突破": "成效产出", "解决": "成效产出", "导致": "成效产出",
    "合作": "合作协同",
    "获得": "背景属性", "任职": "背景属性", "组织关联": "背景属性",
    "发布": "背景属性", "地理位置": "背景属性", "状态": "背景属性",
    "是": "背景属性", "政策": "背景属性", "创始人": "背景属性", "拥有": "背景属性",
}
PREDICATES = frozenset(PREDICATE_CLASS)
CLASS_NAMES = frozenset(PREDICATE_CLASS.values())

# The map is exact phrase -> predicate. No substring or frequency matching.
SAFE_ALIASES = {
    "荣获": "获得", "获评": "获得", "获奖": "获得", "授予": "获得",
    "荣登": "获得",
    "推出": "发布", "已推出": "发布",
    "位于": "地理位置", "坐落于": "地理位置", "坐落在": "地理位置",
    "包括": "包含", "由": "组成", "配备了": "拥有",
    "助力": "支撑", "赋能": "支撑",
    "设有": "设立", "成立": "设立",
    "积极布局": "布局", "依托": "基于",
    "上线": "部署", "投用": "部署",
    "适用于": "技术用于", "应用于": "技术用于",
    "采用了": "采用", "使用": "采用",
    "参与了": "参与", "参加": "参与", "深度参与": "参与",
    "增至": "增长", "提升": "增长", "降低": "下降", "减少": "下降",
    "签约": "合作", "签署合作协议": "合作", "达成合作": "合作",
    "联合开发": "合作", "主任": "任职",
    "has": "拥有", "is_a": "是", "subsidiary_of": "组织关联",
    "located_in": "地理位置", "part_of": "组成",
    "belongs_to": "组织关联",
}

# These expressions require type/context; their old table mappings are not
# reliable enough to be accepted without a source-grounded model decision.
CONTEXT_DEPENDENT = frozenset({
    "实现", "完成", "通过", "具有", "形成", "结合", "进入", "聚焦", "举行",
    "成为", "满足", "取得", "针对", "在", "由", "推动", "用于",
    "分享", "强调", "亮相", "举办", "主办", "组织", "签署",
})

# B01 cases are review leads, never semantic approvals. The literal expression
# alone cannot choose among these readings; XD-000 has no observed r2 example.
SIX_AMBIGUOUS = frozenset({"包含", "获得", "实施", "实现", "构建", "布局"})
AMBIGUOUS_REVIEW_LEADS = {
    "包含": {"candidates": ("whole_part", "classification"),
           "counterexamples": ("CD-003", "CD-004")},
    "获得": {"candidates": ("award_or_funding", "other_acquisition"),
           "counterexamples": ("OD-004",)},
    "实施": {"candidates": ("project_execution", "technical_application"),
           "counterexamples": ("MD-002", "MD-003")},
    "实现": {"candidates": ("achieved_result", "aspirational_claim"),
           "counterexamples": (), "evidence_gaps": ("XD-000",)},
    "构建": {"candidates": ("built_system", "established_process"),
           "counterexamples": ("GD-002", "GD-003")},
    "布局": {"candidates": ("strategic_investment", "participation_or_plan"),
           "counterexamples": ("LD-001",), "evidence_gaps": ("LD-003",)},
}


def is_ambiguous_expression(raw: str) -> bool:
    key = (raw or "").strip()
    return key in SIX_AMBIGUOUS or SAFE_ALIASES.get(key) in SIX_AMBIGUOUS


def fine_from_raw(raw: str) -> tuple[str | None, str]:
    key = (raw or "").strip()
    if is_ambiguous_expression(key):
        return None, "context_required"
    if key in PREDICATES:
        return key, "exact"
    if key in SAFE_ALIASES and key not in CONTEXT_DEPENDENT:
        return SAFE_ALIASES[key], "curated_alias"
    return None, "context_required" if key in CONTEXT_DEPENDENT else "unmapped"


def vocabulary_report() -> dict:
    by_class: dict[str, list[str]] = defaultdict(list)
    for predicate, layer in PREDICATE_CLASS.items():
        by_class[layer].append(predicate)
    return {"fine_predicates": len(PREDICATES),
            "classes": {k: sorted(v) for k, v in sorted(by_class.items())}}
