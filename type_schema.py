"""Closed endpoint types from the P1 handoff (extract_batch.TYPE_24).

This module deliberately has no extraction/model imports. A new raw label is
retained, while its parsed value is the legal 未知 review state.
"""

from __future__ import annotations

TYPE_24 = (
    "企业主体", "技术", "产品分类", "指标", "人员", "产业", "产品", "活动",
    "地点", "方案", "荣誉", "概念", "系统", "设施", "任务", "未知",
    "设备", "政策", "项目", "组件", "资质", "问题", "数据", "品牌",
)
TYPE_SET = frozenset(TYPE_24)


def validate_type(value: str) -> str:
    if value not in TYPE_SET:
        raise ValueError(f"endpoint type outside TYPE_24: {value!r}")
    return value


def parse_type(raw_type: str | None) -> dict:
    """Preserve the model value; out-of-vocabulary labels stay under review."""
    parsed = raw_type if raw_type in TYPE_SET else "未知"
    return {
        "raw_type": raw_type,
        "parsed_type": parsed,
        "reviewed_type": None,
        "final_type": None,
        "reason_code": ("raw_type_unmapped" if raw_type not in TYPE_SET else
                        "unknown_type_requires_reason" if raw_type == "未知" else None),
    }


def validate_type_chain(record: dict) -> None:
    for field in ("parsed_type", "reviewed_type", "final_type"):
        value = record.get(field)
        if value is not None:
            validate_type(value)
    if record.get("parsed_type") == "未知" and not record.get("reason_code"):
        raise ValueError("unknown type requires a reason")
