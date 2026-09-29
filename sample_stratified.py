#!/usr/bin/env python3
"""分层小样本采样：在"硬业务/软性内容"两类间按固定比例抽取每公司样本。

设计约束（v0928-A 阶段 2 裁定）：
  - 分层依据仅为"新闻标题"的软性内容判定，用于让抽样分布贴近全量分布，
    避免 --limit-articles 默认的"取最新前 N 篇"严重偏向节日/团建/招聘类软性内容。
  - 不参与任何业务规则：不改变关系映射、类型定义、谓词表、concept 字典。
  - 确定性可复现：随机种子由 (base_seed, company, 类别) 派生，重跑结果一致。
  - 不猜类别：标题无法明确归入软性关键词表的一律视为"硬业务"，
    这是从全量占比校准得到的保守默认，非强行归类。
"""

from __future__ import annotations

import random
import re

# 软性内容判定：节日节气 / 团建工会生活 / 招聘 / 纯荣誉庆典。
# 以标题为判定源（标题信号最强，且全量校准软性占比 20.7%）。
SOFT_PATTERNS: tuple[str, ...] = (
    # 节日节气
    "新年快乐", "拜年", "新春", "贺岁", "开工大吉", "开工", "元宵", "清明", "中秋",
    "国庆", "端午", "七夕", "重阳", "元旦", "儿童节", "六一", "妇女节", "三八",
    "女神", "她力量", "巾帼", "植树", "谷雨", "惊蛰", "立春", "立夏", "小满",
    "芒种", "夏至", "霜降", "白露", "寒露", "立冬", "大雪", "小雪", "春分",
    "秋分", "冬至", "龙抬头", "母亲节", "父亲节", "情人节", "520",
    # 团建 / 工会 / 生活
    "团建", "生日", "生日会", "运动会", "拓展", "亲子", "聚会", "聚餐", "游园",
    "篮球", "乒乓", "象棋", "读书", "培训", "学习", "分享会", "沙龙", "慰问",
    "关怀", "家访", "联谊", "踏青", "野餐", "周年快乐", "快乐",
    # 招聘
    "招聘", "校招", "秋招", "春招", "实习", "纳新",
    # 纯荣誉庆典（非业务实质）
    "荣登", "上榜", "500强", "百强", "100强", "喜报",
)

_SOFT_COMPILED = tuple(re.compile(p) for p in SOFT_PATTERNS)

# 与 extract_batch.py 的 PLACEHOLDER_MARKER 保持一致：
# "【结构化占位正文】" 表示原页面正文主要由图片/海报/长图构成，HTML 中无稳定连续文本。
# 这类文章在 extract_batch.py 的抽取阶段会被判定 is_placeholder_body 直接跳过（不进 LLM），
# 因此不应占用采样槽位。去重后 3607 篇中有 370 篇（10.3%）属此情况。
PLACEHOLDER_MARKER = "【结构化占位正文】"


def is_placeholder_body(body: str) -> bool:
    """正文是否为图片/海报占位（无可用文本，抽取阶段会被跳过）。"""
    return PLACEHOLDER_MARKER in (body or "")



def is_extractable(row: dict[str, str]) -> bool:
    """该行是否含可用正文文本（非空、非占位）。"""
    body = row.get("新闻正文", "") or ""
    return bool(body.strip()) and not is_placeholder_body(body)

def is_soft_title(title: str) -> bool:
    """标题命中任一软性关键词即判为软性内容；否则视为硬业务。"""
    return any(rx.search(title) for rx in _SOFT_COMPILED)


def _draw(pool: list[dict[str, str]], k: int, cls: str, company: str,
          base_seed: int) -> list[dict[str, str]]:
    """确定性抽样：对索引洗牌取前 k，结果按原序排列保证可复现。"""
    if k <= 0 or not pool:
        return []
    rng = random.Random(f"{base_seed}:{company}:{cls}")
    idx = list(range(len(pool)))
    rng.shuffle(idx)
    chosen = [pool[i] for i in idx[:k]]
    order = {id(r): pos for pos, r in enumerate(pool)}
    return sorted(chosen, key=lambda r: order[id(r)])


def stratified_sample(rows: list[dict[str, str]], n: int,
                      hard_frac: float, base_seed: int,
                      company: str) -> list[dict[str, str]]:
    """从 rows 中分层抽取 n 条：硬业务约 n*hard_frac，软性内容其余。

    硬:软比例按 n 的 hard_frac 取整分配，n=8 -> 硬6/软2、n=3 -> 硬2/软1。
    任一类别不足时由另一类别的未选文章回填；总候选数不足 n 时返回全部候选。
    返回顺序：硬业务样本在前、软性样本在后，便于人工核验。
    """
    if n <= 0:
        return []
    # 先剔除无正文文本的文章：它们在抽取阶段会被跳过，不应消耗采样槽位。
    rows = [r for r in rows if is_extractable(r)]
    hard = [r for r in rows if not is_soft_title(r.get("新闻标题", ""))]
    soft = [r for r in rows if is_soft_title(r.get("新闻标题", ""))]

    want_hard = round(n * hard_frac)
    want_soft = n - want_hard

    picked_hard = _draw(hard, want_hard, "hard", company, base_seed)
    picked_soft = _draw(soft, want_soft, "soft", company, base_seed)

    soft_deficit = want_soft - len(picked_soft)
    if soft_deficit > 0 and hard:
        taken = {id(r) for r in picked_hard}
        extra_pool = [r for r in hard if id(r) not in taken]
        if extra_pool:
            picked_hard += _draw(extra_pool, soft_deficit, "hard_extra", company, base_seed)

    hard_deficit = want_hard - len(picked_hard)
    if hard_deficit > 0 and soft:
        taken = {id(r) for r in picked_soft}
        extra_pool = [r for r in soft if id(r) not in taken]
        if extra_pool:
            picked_soft += _draw(extra_pool, hard_deficit, "soft_extra", company, base_seed)

    return (picked_hard + picked_soft)[:n]
