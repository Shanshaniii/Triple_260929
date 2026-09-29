#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""json_repair.py — B1 JSON 修复层（20260927 Step0 抢救补丁）

职责：
  对模型输出的损坏 JSON 做确定性修复后重 parse：
    1) 剥代码块围栏 / 前后杂讯
    2) 补缺失逗号（对象/数组元素之间）
    3) 转义字符串内未转义的直引号（0036/0073 `line 53 col 42` 主因）
    4) 去尾逗号
    5) 闭合未闭合的引号/括号
    6) 按 `line L column C` / `char N` 错误位置启发式定点修复

禁止：编造字段/实体；修复失败必须抛错，不得返回占位对象。
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

# 与 extract_batch 一致的句界（此处仅作启发式，不参与抽取）
_ERROR_POS_RE = re.compile(
    r"(?:line\s+(\d+)\s+column\s+(\d+))|(?:char\s+(\d+))",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# 基础扫描
# ---------------------------------------------------------------------------

def strip_code_fences(text: str) -> str:
    """剥 ```json ... ``` 围栏；返回去掉围栏后的文本。"""
    t = (text or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    return t


def extract_first_json_object(text: str) -> str:
    """取第一个平衡 JSON 对象子串（字符串感知）。找不到返回空串。"""
    t = strip_code_fences(text)
    start = t.find("{")
    if start < 0:
        return ""
    in_str = False
    esc = False
    depth = 0
    for i in range(start, len(t)):
        ch = t[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return t[start : i + 1]
    return t[start:]  # 未闭合：返回剩余，交修复层


def is_json_balanced(text: str) -> bool:
    """字符串感知的括号/引号是否已平衡（可解析出完整对象）。"""
    t = strip_code_fences(text)
    start = t.find("{")
    if start < 0:
        return False
    in_str = False
    esc = False
    depth = 0
    saw_close = False
    for i in range(start, len(t)):
        ch = t[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                saw_close = True
                break
    return saw_close and not in_str and depth == 0


# ---------------------------------------------------------------------------
# 修复原语
# ---------------------------------------------------------------------------

def remove_trailing_commas(text: str) -> str:
    """去掉对象/数组尾逗号：`,}` → `}`，`,]` → `]`（字符串感知）。"""
    out: List[str] = []
    in_str = False
    esc = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == ",":
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j < n and text[j] in "}]":
                i += 1  # 丢弃尾逗号
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def escape_unescaped_quotes(text: str) -> str:
    """转义字符串值内未转义的直引号。

    启发式：在字符串内遇到 `"` 时，向前看下一个非空白字符；
    若不是 `: , } ]`（即不像合法的字符串结束），则视为内容引号并转义。
    这是 0036/0073 `Expecting ',' delimiter` 的主修复。
    """
    out: List[str] = []
    in_str = False
    esc = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_str:
            if esc:
                out.append(ch)
                esc = False
                i += 1
                continue
            if ch == "\\":
                out.append(ch)
                esc = True
                i += 1
                continue
            if ch == '"':
                # 展望：下一个非空白字符
                j = i + 1
                while j < n and text[j] in " \t\r\n":
                    j += 1
                nxt = text[j] if j < n else ""
                # 结构符（含 `{`/`[`：缺逗号的兄弟值）→ 合法字符串结束；
                # 其他（字母/中文/数字等）→ 内容引号，转义。
                if nxt in (":", ",", "}", "]", "{", "[", ""):
                    out.append(ch)
                    in_str = False
                    i += 1
                    continue
                # 内容引号 → 转义
                out.append('\\"')
                i += 1
                continue
            out.append(ch)
            i += 1
            continue
        # 字符串外
        if ch == '"':
            in_str = True
        out.append(ch)
        i += 1
    return "".join(out)


def insert_missing_commas(text: str) -> str:
    """补缺失逗号/缺右括号：值结束后紧跟下一个值时补齐结构。

    覆盖：
      `}{` / `]["` / `"x"{` / `1"b"`（数字字面量后缺逗号）
      以及 `{"a":1{"b":2}` → `{"a":1},{"b":2}`（对象未闭合就开兄弟对象）。
    不在 key 后补（`"key":` 处保留冒号）。
    """
    out: List[str] = []
    in_str = False
    esc = False
    just_ended_value = False
    stack: List[str] = []  # "{" or "[" 开容器
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
                just_ended_value = True
            i += 1
            continue
        if ch == '"':
            if just_ended_value:
                out.append(",")
                just_ended_value = False
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch in " \t\r\n":
            out.append(ch)
            i += 1
            continue
        if ch == "{":
            # 前值未断句：先闭合未关的同级对象
            if just_ended_value and stack and stack[-1] == "}":
                out.append("}")
                stack.pop()
                just_ended_value = True
            if just_ended_value:
                out.append(",")
                just_ended_value = False
            stack.append("}")
            out.append(ch)
            i += 1
            continue
        if ch == "[":
            if just_ended_value:
                out.append(",")
                just_ended_value = False
            stack.append("]")
            out.append(ch)
            i += 1
            continue
        if ch in "}]":
            if stack and stack[-1] == ch:
                stack.pop()
            out.append(ch)
            just_ended_value = True
            i += 1
            continue
        if ch == ":":
            out.append(ch)
            just_ended_value = False
            i += 1
            continue
        if ch == ",":
            out.append(ch)
            just_ended_value = False
            i += 1
            continue
        out.append(ch)
        just_ended_value = True
        i += 1
    return "".join(out)


def close_unbalanced(text: str) -> str:
    """闭合未闭合的字符串/括号（截断场景）。"""
    in_str = False
    esc = False
    stack: List[str] = []
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if stack and stack[-1] == ch:
                stack.pop()
    out = text
    if in_str:
        out += '"'
    out += "".join(reversed(stack))
    return out


# ---------------------------------------------------------------------------
# 位置启发式（0036/0073 line 53 col 42）
# ---------------------------------------------------------------------------

def _char_index_from_error(text: str, msg: str) -> Optional[int]:
    """从 JSONDecodeError 文本解析 char 索引；支持 line/column 换算。"""
    m = re.search(r"char\s+(\d+)", msg or "", re.I)
    if m:
        return int(m.group(1))
    m = re.search(r"line\s+(\d+)\s+column\s+(\d+)", msg or "", re.I)
    if not m:
        return None
    line_no, col_no = int(m.group(1)), int(m.group(2))
    lines = text.splitlines(keepends=True)
    if line_no < 1 or line_no > len(lines):
        return None
    pos = sum(len(x) for x in lines[: line_no - 1])
    return pos + max(0, col_no - 1)


def repair_at_error(text: str, err_msg: str) -> str:
    """按错误位置做定点启发式修复（插逗号/闭括号/转义引号）。"""
    pos = _char_index_from_error(text, err_msg)
    if pos is None or pos > len(text):
        return text
    candidates: List[str] = []
    # 1) 在错误点插入结构修复
    for ins in (",", "}", "],", "},", '"},', '"],', "},{", "],["):
        candidates.append(text[:pos] + ins + text[pos:])
    # 2) 错误点若是引号，先转义 / 删除
    if pos < len(text) and text[pos] == '"':
        candidates.append(text[:pos] + '\\"' + text[pos + 1 :])
        candidates.append(text[:pos] + text[pos + 1 :])
    # 3) 错误点前一字符若是引号，转义之
    if pos > 0 and text[pos - 1] == '"':
        candidates.append(text[: pos - 1] + '\\"' + text[pos:])
    # 4) 全局原语组合
    for base in (text, insert_missing_commas(text), escape_unescaped_quotes(text)):
        candidates.append(close_unbalanced(base))
        candidates.append(close_unbalanced(insert_missing_commas(base)))
    for cand in candidates:
        cand = close_unbalanced(cand)
        try:
            json.loads(cand)
            return cand
        except json.JSONDecodeError:
            continue
    return text


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def repair_json(text: str) -> str:
    """完整修复流水线。返回尽量可 parse 的 JSON 对象字符串（不含围栏）。"""
    t = extract_first_json_object(text)
    if not t:
        t = strip_code_fences(text)
    if not t:
        return t
    t = remove_trailing_commas(t)
    t = escape_unescaped_quotes(t)
    t = insert_missing_commas(t)
    t = remove_trailing_commas(t)
    t = close_unbalanced(t)
    return t


def loads_repaired(text: str, err_msg: str = "") -> Dict[str, Any]:
    """解析 JSON；失败则修复后重 parse。仍失败抛 ValueError。

    流程：
      1) 严格 json.loads（剥围栏 + 取第一个平衡对象）
      2) repair_json 流水线
      3) repair_at_error 位置启发式
    """
    t = extract_first_json_object(text) or strip_code_fences(text)
    if not t:
        raise ValueError("空响应")
    # 1) 严格
    try:
        obj = json.loads(t)
        if isinstance(obj, dict):
            return obj
        raise ValueError(f"JSON 顶层不是 object: {type(obj).__name__}")
    except json.JSONDecodeError as e:
        first_err = str(e)
    # 2) 流水线修复
    repaired = repair_json(text)
    try:
        obj = json.loads(repaired)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError as e:
        first_err = f"{first_err}; repaired: {e}"
    # 3) 位置启发式（合并原始错误信息，便于对齐 line53col42）
    hint = " ".join(x for x in (err_msg, first_err) if x)
    fixed = repair_at_error(repaired or t, hint)
    try:
        obj = json.loads(fixed)
        if isinstance(obj, dict):
            return obj
        raise ValueError(f"JSON 顶层不是 object: {type(obj).__name__}")
    except json.JSONDecodeError as e:
        raise ValueError(f"JSON 解析失败（含修复层）: {e}") from e
