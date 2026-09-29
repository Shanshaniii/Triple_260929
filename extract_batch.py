#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按公司抽取模型原始 JSON、实体与边，并保留完整证据和断点。

推荐入口是 run_pipeline.py：它先做正文去重，再调用本模块，随后执行
中文细谓词归一、保守复核及图导出。单篇长文按句分块，所有分块成功后
作为同一事务提交；原始模型结果保留在 model_outputs.jsonl。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from llm_client import LLMClient, load_endpoint, NUM_PREDICT_TRUNCATION_CAP
from company_aliases import aliases_for, canonical_company_name
from json_repair import loads_repaired, is_json_balanced
from quality_rules import article_key, locate_evidence, paragraph_for_evidence, stable_url
from disambiguation import lexical_normalize
from predicate_schema import PREDICATES
from contracts.v1_2_identity import CONTRACT, stable_id as contract_id
from prepare_input import FROZEN_INPUT_SHA256, REAL_NAMESPACE
from source_anchor import body_sha256, exact_mention, split_source_sentences

# ---------------------------------------------------------------------------
# 路径常量（46 号 A1 / C2 / D1）
# ---------------------------------------------------------------------------

TOOLKIT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT_ROOT = os.path.join(TOOLKIT_DIR, "runs")

# C1+C2 定案：批号 → (行业集合, 目录名)。B1=空批跳过（已 FRZ）。
# 华熙生物等以 CSV「行业」列为准（46 号 C2），本表只作目录命名与对账。
BATCH_TABLE: Dict[int, Dict[str, Any]] = {
    2: {"industries": ["新材料产业"], "dirname": "s5_out_b2_xincailiao_v1", "expect_n": 10},
    3: {"industries": ["高端装备制造产业"], "dirname": "s5_out_b3_gaozhuang_v1", "expect_n": 10},
    4: {"industries": ["新能源产业"], "dirname": "s5_out_b4_xinnengyuan_v1", "expect_n": 10},
    5: {"industries": ["节能环保产业"], "dirname": "s5_out_b5_jieneng_v1", "expect_n": 5},
    6: {"industries": ["新能源汽车产业"], "dirname": "s5_out_b6_xinnengyuanche_v1", "expect_n": 7},
    7: {"industries": ["航空航天产业", "生物产业"], "dirname": "s5_out_b7_hangsheng_v1", "expect_n": 3},
    8: {"industries": ["海洋装备产业"], "dirname": "s5_out_b8_haiyang_v1", "expect_n": 1},
}

# D6：24 类封闭集（含「未知」）。禁止新类、禁止未知强归。
TYPE_24: Tuple[str, ...] = (
    "企业主体", "技术", "产品分类", "指标", "人员", "产业", "产品", "活动",
    "地点", "方案", "荣誉", "概念", "系统", "设施", "任务", "未知",
    "设备", "政策", "项目", "组件", "资质", "问题", "数据", "品牌",
)

# A2：实体超集字段（提示词10字段 ∪ 参考11字段）
ENTITY_REQUIRED_FIELDS = (
    "canonical_id", "canonical_name", "corp_id", "company", "type", "raw_type",
    "mention_name", "surface_forms", "source_text", "evidence_full_sent",
    "news_id", "is_auto", "is_target_entity",
)
ENTITY_OPTIONAL_FIELDS = ("evidence_source", "news_link", "news_title", "value")

# A2：边表字段
EDGE_REQUIRED_FIELDS = (
    "subject_canonical_id", "subject_name", "subject_type",
    "object_canonical_id", "object_name", "object_type",
    "predicate", "pred_raw", "source_text", "evidence_full_sent",
    "news_id", "company",
)
EDGE_OPTIONAL_FIELDS = ("evidence_source", "news_link", "news_title", "value")

# A3：句界
SENT_END = "。！？；"
SENT_SPLIT_RE = re.compile(r"(?<=[。！？；])")

# A1/A4（20260927 Step0）：短 body 特殊文本阈值
# B-02：结构化占位正文（图片/海报页无稳定连续文本），不得进 LLM
PLACEHOLDER_MARKER = "【结构化占位正文】"
SPECIAL_TEXT_MAX_CHARS = 600
SPECIAL_TEXT_NL_DIVISOR = 30  # 换行数 > len/30 视为拼贴排版
SPECIAL_TEXT_TEMPERATURE = 0.2

# D10：断点
CHECKPOINT_EVERY_ROWS = 2000

# D11：Wave0 冒烟单家（示例：比亚迪）
WAVE0_SMOKE_COMPANY = "比亚迪"


# ---------------------------------------------------------------------------
# 核心工具（可单测；与 LLM 无关）
# ---------------------------------------------------------------------------

def md5_hex(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def _field_text(value: Any) -> str:
    return str(value).strip() if isinstance(value, (str, int, float)) else ""


def _field_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().casefold() in {"true", "1", "yes", "是"}
    return default


def make_canonical_id(corp_id: str, canonical_name: str) -> str:
    """D4：企业作用域 ID。跨公司同名不同 ID；禁用全局 name 哈希。"""
    return "e_" + md5_hex(f"{corp_id}::{canonical_name}")


def make_news_id(company: str, local_idx_1based: int) -> str:
    """D8：news_id = f\"{公司名}_{本地序号:04d}\"，公司 CSV 内 1-based 顺序。"""
    return f"{company}_{local_idx_1based:04d}"


def split_sentences(body: str) -> List[str]:
    """B1 统一定义：按 (?<=[。！？；]) 切分，去掉空白句。"""
    if not body:
        return []
    parts = SENT_SPLIT_RE.split(body)
    return [p.strip() for p in parts if p and p.strip()]


def sentence_end_rate(body: str) -> float:
    """B1：句末率 = 以。！？；结尾的句数 / 总句数。总句数为 0 时返回 0.0。"""
    sents = split_sentences(body)
    if not sents:
        return 0.0
    n_end = sum(1 for s in sents if s and s[-1] in SENT_END)
    return n_end / len(sents)


def is_special_text(body: str) -> bool:
    """A1/A4：短 body 特殊文本判定（红包拼贴/口号短句排版）。

    命中任一即 True：
      1) 正文 < SPECIAL_TEXT_MAX_CHARS（488 字红包封面）
      2) 换行密度过高（每 SPECIAL_TEXT_NL_DIVISOR 字 >1 换行，拼贴排版）
      3) 句末率低（<0.15，非自然段落）
    """
    b = body or ""
    if not b.strip():
        return False
    if len(b.strip()) < SPECIAL_TEXT_MAX_CHARS:
        return True
    if b.count("\n") > len(b) / SPECIAL_TEXT_NL_DIVISOR:
        return True
    if sentence_end_rate(b) < 0.15:
        return True
    return False


def clip_source_text(text: str, cap: int = 50) -> str:
    """A3：source_text 允许 ≤50 字摘录（对齐 FRZ）；不用于 H3 判死。"""
    t = (text or "").strip()
    return t if len(t) <= cap else t[:cap]


def ensure_full_sentence(text: str, body: str) -> str:
    """Return the source sentence, or empty when the model quote cannot be located."""
    return locate_evidence(text, body)


# ---------------------------------------------------------------------------
# CSV 读取（32b 契约字段）
# ---------------------------------------------------------------------------

REQUIRED_CSV_COLS = ("行业", "公司名称", "新闻日期", "新闻标题", "新闻正文")


@dataclass
class NewsRow:
    local_idx: int          # 1-based，CSV 内顺序（D8）
    news_id: str
    company: str
    industry: str
    title: str
    body: str
    link: str
    date: str
    article_id: str = ""
    source: str = ""
    source_aliases: Tuple[str, ...] = ()
    duplicate_of: str = ""
    source_row_id: str = ""
    qualification_status: str = ""
    qualification_decision_id: str = ""
    run_id: str = ""
    namespace: str = ""
    input_sha256: str = ""
    decision_cutoff_seq: int | None = None
    fixture_only: bool = False

    @property
    def is_empty_body(self) -> bool:
        return not (self.body or "").strip()

    @property
    def is_placeholder_body(self) -> bool:
        # B-02：占位正文 skip（与 prep_batch56 同判定）
        return PLACEHOLDER_MARKER in (self.body or "")


def read_company_csv(csv_path: str) -> List[NewsRow]:
    """读单公司 CSV（32b）。空正文仍返回行（由调用方写 skipped_no_body，D9）。"""
    company_guess = os.path.splitext(os.path.basename(csv_path))[0]
    rows: List[NewsRow] = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        missing = [c for c in REQUIRED_CSV_COLS if c not in cols]
        if missing:
            raise ValueError(f"CSV 缺列 {missing}: {csv_path}")
        seen_articles: Dict[str, str] = {}
        source_by_article: Dict[str, set] = {}
        for i, rec in enumerate(reader, start=1):
            company = (rec.get("公司名称") or company_guess).strip()
            link = (rec.get("新闻链接") or "").strip()
            body = rec.get("新闻正文") or ""  # P2: Unicode offsets need untouched source
            qualification_status = (rec.get("_qualification_status") or "").strip()
            if "_qualification_status" in cols and qualification_status != "extractable":
                raise ValueError(f"non-extractable row in prepared CSV: {i}")
            declared_hash = (rec.get("_body_sha256") or "").strip()
            if declared_hash and declared_hash != body_sha256(body):
                raise ValueError(f"prepared body hash mismatch: {i}")
            namespace = (rec.get("_namespace") or "").strip()
            input_sha256 = (rec.get("_input_sha256") or "").strip()
            source_input_sha256 = (rec.get("_source_input_sha256") or "").strip()
            source_row_number = (rec.get("_original_row") or "").strip()
            code_commit = (rec.get("_code_commit") or "").strip()
            kb_versions = (rec.get("_kb_versions") or "").strip()
            cutoff_text = (rec.get("_decision_cutoff_seq") or "").strip()
            fixture_text = (rec.get("_fixture_only") or "").strip()
            if qualification_status and (
                not declared_hash or not namespace
                or (rec.get("_contract_version") or "").strip() != CONTRACT
                or (rec.get("_article_id") or "").strip()
                != contract_id("article", namespace, declared_hash)
                or not input_sha256 or not cutoff_text.isdecimal()
                or int(cutoff_text) < 1
                or fixture_text not in {"true", "false"}
                or not source_input_sha256 or not source_row_number.isdecimal()
                or int(source_row_number) < 1
                or (rec.get("_source_row_id") or "").strip() != contract_id(
                    "source_row", namespace, source_input_sha256,
                    int(source_row_number))
                or not code_commit or kb_versions != "{}"
            ):
                raise ValueError(f"prepared article identity mismatch: {i}")
            key = article_key(link, body)
            news_id = (rec.get("_news_id") or "").strip() or make_news_id(company, i)
            article_id = (rec.get("_article_id") or "").strip() or key
            declared_source = (rec.get("_source") or "").strip()
            from urllib.parse import urlsplit
            domain = urlsplit(stable_url(link)).netloc
            source = declared_source or ("公众号" if "weixin.qq.com" in domain else ("网页待核" if domain else "未知"))
            source_by_article.setdefault(article_id, set()).add(source)
            raw_aliases = (rec.get("_source_aliases") or "").strip()
            if raw_aliases:
                parsed_aliases = json.loads(raw_aliases)
                if not isinstance(parsed_aliases, list):
                    raise ValueError(f"_source_aliases 不是 JSON 列表: {news_id}")
                source_by_article[article_id].update(str(x) for x in parsed_aliases)
            rows.append(NewsRow(
                local_idx=i,
                news_id=news_id,
                company=company,
                industry=(rec.get("行业") or "").strip(),
                title=(rec.get("新闻标题") or "").strip(),
                body=body,
                link=link,
                date=(rec.get("新闻日期") or "").strip(),
                article_id=article_id,
                source=source,
                duplicate_of=seen_articles.get(article_id, ""),
                source_row_id=(rec.get("_source_row_id") or "").strip(),
                qualification_status=qualification_status,
                qualification_decision_id=(rec.get("_qualification_decision_id") or "").strip(),
                run_id=(rec.get("_run_id") or "").strip(),
                namespace=namespace,
                input_sha256=input_sha256,
                decision_cutoff_seq=int(cutoff_text) if cutoff_text.isdecimal() else None,
                fixture_only=fixture_text == "true",
            ))
            seen_articles.setdefault(article_id, news_id)
        for row in rows:
            row.source_aliases = tuple(sorted(source_by_article[row.article_id]))
    return rows


def source_mentions(row: NewsRow, raw_triple_id: str,
                    raw_name: str, endpoint_role: str,
                    occurrence_ordinal: int | None = None,
                    raw_type: str | None = None,
                    parsed_type: str | None = None,
                    *, sentence_id: str | None = None,
                    allowed_span: tuple[int, int] | None = None) -> dict:
    """P2 mention anchor. Pass the extraction's evidence sentence or source span."""
    sentences = split_source_sentences(row.article_id, row.body)
    return exact_mention(row.body, sentences, raw_triple_id,
                         row.article_id, raw_name, endpoint_role,
                         occurrence_ordinal, raw_type, parsed_type,
                         sentence_id=sentence_id, allowed_span=allowed_span)


# ---------------------------------------------------------------------------
# Prompt 组装（D7 基线 + A2/A3 超集字段 + D5 保留 pred_raw）
# ---------------------------------------------------------------------------

def build_extract_prompt(row: NewsRow, special_text: Optional[bool] = None) -> str:
    """组装单篇新闻的抽取 prompt。

    骨架：字段契约 + 24 类封闭集 + 证据完整句硬规（A3）+ pred_raw 保留（D5）。
    C3（20260927 Step0）：扁平 schema，限制嵌套深度（entities/edges 一维，禁嵌套数组）。
    A1/A4（20260927 Step0）：短 body 特殊文本用简化 schema + 允许 0 边。
    """
    if special_text is None:
        special_text = is_special_text(row.body)
    # C3：扁平 schema 硬规（所有 body 通用）
    flat_rules = (
        "  8) 扁平 schema：entities[] 与 edges[] 均为一维数组；"
        "对象内禁止再嵌套对象/数组（surface_forms 仅字符串列表）；"
        "禁止 evidence 数组；JSON 深度不超过 3。\n"
        "  9) 禁止复读/循环输出；JSON 一闭合即停。\n"
    )
    if special_text:
        return (
            "【短文案/拼贴排版】无可靠事实时 entities 和 edges 均可为空；"
            "仍须完整填写类型、端点、证据句和关系字段，不得从标题补正文没有的事实。\n"
            + build_extract_prompt(row, special_text=False)
        )
    # 提示词骨架（真实指令；非 mock 结果）
    return (
        "【KG-GEN 类型化知识抽取 · batch56 / 46 号 A2-A3】\n"
        f"corp_id/company: {row.company}\n"
        f"news_id: {row.news_id}\n"
        f"news_title: {row.title}\n"
        f"news_link: {row.link}\n"
        "=== 新闻正文 ===\n"
        f"{row.body}\n"
        "=== 输出要求 ===\n"
        "只输出严格 JSON（禁止 markdown 代码块），结构：\n"
        '{"entities":[...], "edges":[...]}\n'
        "实体字段（A2 超集，全部必填）：\n"
        "  mention_name, canonical_name, type(24类封闭集), raw_type,\n"
        "  surface_forms(list,至少含自身), source_text(≤50字摘录),\n"
        "  evidence_full_sent(完整句，句界。！？；，禁止50字截断),\n"
        "  is_target_entity(bool), is_auto(bool,你输出的实体一律 false)\n"
        "边字段（A2）：\n"
        "  subject_name, object_name, subject_type, object_type,\n"
        "  pred_raw(原文关系表达，必须保留),\n"
        f"  predicate(必须从下列中文规范谓词中选一：{sorted(PREDICATES)}；拿不准写 OTHER),\n"
        "  source_text(≤50), evidence_full_sent(完整句), value(可选数值原文)\n"
        "硬规：\n"
        f"  1) type 只能是 {list(TYPE_24)} 之一，禁止新类；拿不准写「未知」。\n"
        "  2) evidence_full_sent 必须是新闻正文中的完整句（原始子串）。\n"
        "  3) pred_raw 必须是证据句中的连续原文子串；predicate 写中文规范谓词；禁止省略号。\n"
        "  4) 禁止模拟/编造正文外实体或关系。\n"
        "  5) 数值边仅当尾实体是抽象指标名、头实体完整可指称、证据句含明确数字且 value 逐字等于原文数值时输出；否则不输出。数值放 value，不替换尾实体。\n"
        "  6) 实体只抽可独立指称的名称；会议、荣誉、政策、项目等按原有 24 类判型，"
        "不得将整个句子或功能描述当实体；技术包含各行业真实工艺与方法，不按数智关键词筛除。\n"
        "  7) 概念是实体类型之一，concept_label 由后续词典赋值；不要创造跨行业概念标签。\n"
        "  10) 每条边的 subject_name、object_name 必须以相同字面形式同时出现在"
        "该边的 evidence_full_sent 中，且对应实体均列入 entities。"
        "代词、公司简称、标题暗示不能替代句内明示的主体；无明示主体时保留实体，"
        "不要补造边。pred_raw 必须是表达两端点关系的动词或关系短语，"
        "编号、标点、身份名词不能作为关系词。\n"
        + flat_rules
    )


def chunk_body(body: str, max_chars: int = 3000) -> List[str]:
    """Split at sentence boundaries before model calls; never discard text."""
    if max_chars < 500:
        raise ValueError("max_chars 必须至少 500")
    if len(body) <= max_chars:
        return [body]
    chunks: List[str] = []
    current = ""
    for sentence in split_sentences(body):
        if current and len(current) + len(sentence) > max_chars:
            chunks.append(current)
            current = ""
        if len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(sentence)
        else:
            current += sentence
    if current:
        chunks.append(current)
    if not chunks:
        raise ValueError("正文切片结果为空")
    return chunks


def extract_article_objects(row: NewsRow, client: LLMClient, stats: "ExtractStats",
                            max_chars: int = 3000,
                            request_journal: Optional[str] = None) -> Dict[str, Any]:
    """Call the model for every chunk, then return one article-level transaction."""
    entities: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []

    def call_model(prompt: str, chunk_index: int, retry: bool,
                   temperature: Optional[float], num_predict: Optional[int] = None) -> str:
        # 先持久记录调用，再发请求。断点续跑可据此恢复调用次数；
        # LLMClient 内部网络重试不计入此字段，需另看服务端日志。
        call_id = f"{row.news_id}:{chunk_index}:{time.time_ns()}"
        if request_journal is not None:
            _append_durable_jsonl(request_journal, {
                "event": "start", "call_id": call_id, "news_id": row.news_id,
                "article_id": row.article_id, "chunk_index": chunk_index,
                "parse_retry": retry, "started_unix": time.time(),
            })
        stats.n_llm_calls += 1
        t0 = time.monotonic()
        try:
            return client.generate(prompt, num_predict_override=num_predict,
                                   temperature_override=temperature)
        finally:
            elapsed = time.monotonic() - t0
            stats.llm_seconds += elapsed
            if request_journal is not None:
                _append_durable_jsonl(request_journal, {
                    "event": "finish", "call_id": call_id,
                    "elapsed_sec": elapsed, "finished_unix": time.time(),
                })

    for index, body_chunk in enumerate(chunk_body(row.body, max_chars), 1):
        chunk_row = replace(row, body=body_chunk)
        special = is_special_text(body_chunk)
        prompt = build_extract_prompt(chunk_row, special_text=special)
        temperature = SPECIAL_TEXT_TEMPERATURE if special else None
        raw_text = call_model(prompt, index, False, temperature)
        try:
            obj = parse_llm_json(raw_text)
        except ValueError:
            base_np = int(getattr(client.cfg, "num_predict", 8000) or 8000)
            raw_text = call_model(prompt, index, True, temperature,
                                  min(16000, max(base_np * 2, 8000)))
            obj = parse_llm_json(raw_text)
        if (not isinstance(obj, dict) or not isinstance(obj.get("entities"), list)
                or not isinstance(obj.get("edges", obj.get("triples", [])), list)):
            raise ValueError(f"chunk {index} 的模型输出 schema 错误")
        chunk_id = f"{row.news_id}#c{index:03d}"
        for entity in obj["entities"]:
            if isinstance(entity, dict):
                entities.append({**entity, "_chunk_id": chunk_id})
        for edge in obj.get("edges", obj.get("triples", [])):
            if isinstance(edge, dict):
                edges.append({**edge, "_chunk_id": chunk_id})
            else:
                edges.append(edge)
    return {"entities": entities, "edges": edges}


# ---------------------------------------------------------------------------
# 模型响应解析（真实解析；失败写 skipped，不编造）
# ---------------------------------------------------------------------------

def parse_llm_json(text: str) -> Dict[str, Any]:
    """从模型原文解析 JSON。容忍前后杂讯/代码块围栏；失败抛 ValueError。

    B1（20260927 Step0）：严格 parse 失败后走 json_repair 流水线
    （补逗号/转义引号/去尾逗号/位置启发式），仍失败才抛。
    """
    t = (text or "").strip()
    if not t:
        raise ValueError("空响应")
    try:
        return loads_repaired(t)
    except ValueError as e:
        raise ValueError(f"JSON 解析失败: {e}") from e


def normalize_entity_record(
    raw: Dict[str, Any],
    row: NewsRow,
    special_text: bool = False,
) -> Dict[str, Any]:
    """把模型实体写成 A2 超集 schema。不填假证据；缺证据保留空串交 audit 如实判。"""
    corp = row.company
    mention = _field_text(raw.get("mention_name") or raw.get("entity_name"))
    canonical_raw = _field_text(raw.get("canonical_name") or mention)
    typ = _field_text(raw.get("type") or raw.get("entity_type") or "未知")
    if typ not in TYPE_24:
        raw_type = typ or ""
        typ = "未知"  # D6：禁止新类；未知不强归
    else:
        raw_type = _field_text(raw.get("raw_type") or typ)
    canonical = canonical_company_name(
        lexical_normalize(canonical_raw, typ), typ, corp, aliases_for(corp))

    body = row.body
    ev_raw = _field_text(raw.get("evidence_full_sent") or raw.get("evidence_sentence") or mention)
    ev = ensure_full_sentence(ev_raw, body) if ev_raw else ""
    st = clip_source_text(_field_text(raw.get("source_text") or ev or mention))

    sf = raw.get("surface_forms")
    if isinstance(sf, list) and sf:
        surface_forms = [str(x).strip() for x in sf if str(x).strip()]
    else:
        surface_forms = [mention] if mention else []
    if mention and mention not in surface_forms:
        surface_forms.insert(0, mention)

    is_target = _field_bool(raw.get("is_target_entity"), mention == corp)
    return {
        "canonical_id": make_canonical_id(corp, canonical or mention),
        "canonical_name": canonical,
        "corp_id": corp,
        "company": corp,
        "type": typ,
        "raw_type": raw_type,
        "mention_name": mention,
        "surface_forms": surface_forms,
        "source_text": st,
        "evidence_full_sent": ev,
        "news_id": row.news_id,
        "is_auto": _field_bool(raw.get("is_auto")),
        "is_target_entity": is_target,
        "evidence_source": (raw.get("evidence_source") or ("fullsent" if ev else "auto")),
        "news_link": row.link,
        "news_title": row.title,
        "article_id": row.article_id,
        "chunk_id": raw.get("_chunk_id"),
        "source": row.source,
        "source_aliases": list(row.source_aliases),
        "published_at": row.date,
        "paragraph_id": paragraph_for_evidence(ev, body),
        "confidence": raw.get("confidence"),
        # A4：短 body 特殊文本标记（超集字段，不进 15 必有契约）
        "special_text_flag": bool(special_text),
    }


def normalize_edge_record(
    raw: Dict[str, Any],
    row: NewsRow,
    ent_index: Dict[str, str],  # mention/canonical_name -> canonical_id（同公司内）
    special_text: bool = False,
) -> Optional[Dict[str, Any]]:
    """把模型边写成 A2 边 schema；中文谓词归一交 normalize_pred。

    D3 守恒：自环/无证据/悬空 在写盘前丢弃并计数（drop_* 进 stats，不在本函数伪造）。
    A4：special_text 允许 0 边（调用方不强制补边）。
    """
    s_name = _field_text(raw.get("subject_name") or raw.get("head_name"))
    o_name = _field_text(raw.get("object_name") or raw.get("tail_name"))
    if not s_name or not o_name:
        return None
    if s_name == o_name:
        return None  # drop_selfloop（由调用方计数）

    pred_raw = _field_text(raw.get("pred_raw") or raw.get("predicate_raw") or raw.get("predicate"))
    if not pred_raw:
        return None

    # 模型直出中文细谓词；无法判定保留 OTHER，后续归一与复核。
    pred_from_model = _field_text(raw.get("predicate"))
    if pred_from_model in PREDICATES:
        predicate = pred_from_model
    else:
        predicate = "OTHER"

    ev_raw = _field_text(raw.get("evidence_full_sent") or raw.get("evidence_sentence"))
    ev = ensure_full_sentence(ev_raw, row.body) if ev_raw else ""
    st = clip_source_text(_field_text(raw.get("source_text") or ev or pred_raw))
    if not ev:
        return None  # A source_text excerpt cannot replace a grounded full sentence.

    s_id = ent_index.get(s_name, "")
    o_id = ent_index.get(o_name, "")
    raw_s_type = _field_text(raw.get("subject_type") or raw.get("head_type") or "未知") or "未知"
    raw_o_type = _field_text(raw.get("object_type") or raw.get("tail_type") or "未知") or "未知"

    return {
        "subject_canonical_id": s_id,
        "subject_name": s_name,
        "subject_type": raw_s_type if raw_s_type in TYPE_24 else "未知",
        "object_canonical_id": o_id,
        "object_name": o_name,
        "object_type": raw_o_type if raw_o_type in TYPE_24 else "未知",
        "subject_raw_type": raw_s_type,
        "object_raw_type": raw_o_type,
        # 模型直出中文细谓词；原文表达另存 pred_raw。
        "predicate": predicate,
        "pred_raw": pred_raw,
        "source_text": st,
        "evidence_full_sent": ev,
        "news_id": row.news_id,
        "company": row.company,
        "corp_id": row.company,
        "evidence_source": (raw.get("evidence_source") or ("fullsent" if ev else "short")),
        "news_link": row.link,
        "news_title": row.title,
        "article_id": row.article_id,
        "chunk_id": raw.get("_chunk_id"),
        "source": row.source,
        "source_aliases": list(row.source_aliases),
        "published_at": row.date,
        "paragraph_id": paragraph_for_evidence(ev, row.body),
        "value": str(raw.get("value") or "").strip(),
        "confidence": raw.get("confidence"),
        # A4：短 body 特殊文本标记（超集字段，不进 13 必有契约）
        "special_text_flag": bool(special_text),
    }


# ---------------------------------------------------------------------------
# F2 补丁（20260926 主动风险 T1-10 / T1-07）：出口 schema 15+13 + D3 stats 断言
# ---------------------------------------------------------------------------

# A2 实体契约 15 必有字段（46 号 A2 必有 13 + D8 news_link/news_title）
ENTITY_SCHEMA_FIELDS = (
    "canonical_id",
    "canonical_name",
    "corp_id",
    "company",
    "type",
    "raw_type",
    "mention_name",
    "surface_forms",
    "source_text",
    "evidence_full_sent",
    "news_id",
    "is_auto",
    "is_target_entity",
    "news_link",
    "news_title",
    "article_id",
    "source",
    "published_at",
    "paragraph_id",
)

# A2 边契约 13 必有字段（46 号 A2 边 12 + evidence_source）
EDGE_SCHEMA_FIELDS = (
    "subject_canonical_id",
    "subject_name",
    "subject_type",
    "object_canonical_id",
    "object_name",
    "object_type",
    "predicate",
    "pred_raw",
    "source_text",
    "evidence_full_sent",
    "news_id",
    "company",
    "evidence_source",
    "corp_id",
    "article_id",
    "source",
    "published_at",
    "paragraph_id",
    "value",
)

# D3 守恒 stats 字段（audit.py CONSERVATION_KEYS 同源 + 守恒布尔）
D3_STATS_FIELDS = (
    "n_edges_in",
    "n_edges_out",
    "drop_selfloop",
    "drop_no_evidence",
    "drop_dangling",
    "edge_conservation_ok",
)


class SchemaContractError(AssertionError):
    """出口 schema / D3 stats 契约失败（禁止带病放行）。"""


def _missing_fields(rec: Dict[str, Any], required: Sequence[str]) -> List[str]:
    return [k for k in required if k not in rec]


def assert_record_schema(
    rec: Dict[str, Any],
    required: Sequence[str],
    kind: str,
    where: str = "",
) -> None:
    """单条记录 schema 断言：必有字段缺一即抛（允许多余超集字段）。"""
    miss = _missing_fields(rec, required)
    if miss:
        raise SchemaContractError(
            f"[schema] {kind} 记录缺字段 {miss} @ {where or '?'} "
            f"(要求 {len(required)} 字段, 实有 {len(rec)})"
        )


def assert_export_contract(out_dir: str, stats: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """出口总断言：entities 15 字段 + edges 13 字段 + D3 stats 字段。

    在 extract_one_company 落盘后调用；失败抛 SchemaContractError（进程非 0）。
    返回校验摘要（供 run_meta / 日志）。
    """
    summary: Dict[str, Any] = {
        "entity_schema_n": len(ENTITY_SCHEMA_FIELDS),
        "edge_schema_n": len(EDGE_SCHEMA_FIELDS),
        "d3_fields": list(D3_STATS_FIELDS),
        "ok": False,
    }

    # --- stats.json D3 字段 ---
    stats_path = os.path.join(out_dir, "stats.json")
    if stats is None:
        if not os.path.isfile(stats_path):
            raise SchemaContractError(f"[D3] 缺 stats.json: {stats_path}")
        with open(stats_path, encoding="utf-8") as f:
            stats = json.load(f)
    miss_d3 = [k for k in D3_STATS_FIELDS if k not in stats]
    if miss_d3:
        raise SchemaContractError(f"[D3] stats.json 缺字段 {miss_d3} (要求 {list(D3_STATS_FIELDS)})")
    # D3 修复 R6：磁盘事实对账（jsonl 是唯一权威源）
    recount = _recount_from_jsonl(out_dir)
    if recount["n_edges_out"] != int(stats.get("n_edges_out", 0)):
        raise SchemaContractError(
            f"[D3] stats.json n_edges_out={stats.get('n_edges_out')} "
            f"与 edges.jsonl 实际={recount['n_edges_out']} 不一致"
        )
    for k in ("drop_selfloop", "drop_no_evidence", "drop_dangling"):
        if recount[k] != int(stats.get(k, 0)):
            raise SchemaContractError(
                f"[D3] stats.json {k}={stats.get(k)} "
                f"与 dropped_edges.jsonl 实际={recount[k]} 不一致"
            )
    # 用 jsonl 反推的 n_edges_in 覆盖 stats.json 的可能污染
    lhs = recount["n_edges_in_implied"]
    rhs = (
        int(stats.get("n_edges_out", 0))
        + int(stats.get("drop_selfloop", 0))
        + int(stats.get("drop_no_evidence", 0))
        + int(stats.get("drop_dangling", 0))
    )
    if lhs != rhs:
        raise SchemaContractError(
            f"[D3] 边守恒失败: n_edges_in={lhs} != out+drop={rhs} "
            f"(out={stats.get('n_edges_out')} selfloop={stats.get('drop_selfloop')} "
            f"no_ev={stats.get('drop_no_evidence')} dangling={stats.get('drop_dangling')})"
        )
    if not stats.get("edge_conservation_ok", False):
        raise SchemaContractError(f"[D3] edge_conservation_ok 应为 True，实为 {stats.get('edge_conservation_ok')}")
    summary["d3"] = {"n_edges_in": lhs, "rhs": rhs, "edge_conservation_ok": True}

    # --- entities.jsonl 15 字段 ---
    ent_path = os.path.join(out_dir, "entities.jsonl")
    n_ent = 0
    if os.path.isfile(ent_path):
        with open(ent_path, encoding="utf-8") as f:
            for i, ln in enumerate(f, 1):
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                assert_record_schema(rec, ENTITY_SCHEMA_FIELDS, "entity", f"{ent_path}:{i}")
                n_ent += 1
    summary["n_entities_checked"] = n_ent

    # --- edges.jsonl 13 字段 ---
    edge_path = os.path.join(out_dir, "edges.jsonl")
    n_edge = 0
    if os.path.isfile(edge_path):
        with open(edge_path, encoding="utf-8") as f:
            for i, ln in enumerate(f, 1):
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                assert_record_schema(rec, EDGE_SCHEMA_FIELDS, "edge", f"{edge_path}:{i}")
                n_edge += 1
    summary["n_edges_checked"] = n_edge

    # 写出边数应与 stats.n_edges_out 一致（防半截写盘）
    if n_edge != int(stats.get("n_edges_out", n_edge)):
        raise SchemaContractError(
            f"[D3] edges.jsonl 行数 {n_edge} != stats.n_edges_out {stats.get('n_edges_out')}"
        )

    summary["ok"] = True
    print(
        f"[schema] 出口断言 PASS: entity {len(ENTITY_SCHEMA_FIELDS)} 字段 × {n_ent} 行, "
        f"edge {len(EDGE_SCHEMA_FIELDS)} 字段 × {n_edge} 行, "
        f"D3 守恒 in={lhs}==out+drop"
    )
    return summary


# ---------------------------------------------------------------------------
# 主流程：单公司抽取
# ---------------------------------------------------------------------------

@dataclass
class ExtractStats:
    n_rows: int = 0
    n_duplicate: int = 0
    n_empty_body: int = 0
    n_placeholder: int = 0   # B-02：占位正文 skip
    n_llm_calls: int = 0
    n_llm_fail: int = 0
    n_entities: int = 0
    n_edges_in: int = 0          # 模型给出的边行（D3 守恒左端）
    n_edges_out: int = 0         # 写出边
    drop_selfloop: int = 0
    drop_no_evidence: int = 0
    drop_dangling: int = 0
    llm_seconds: float = 0.0
    llm_seconds_incomplete_attempts: int = 0  # 崩溃期间发出但未记下结束时间的调用
    resume_runs: int = 0         # T1-1-01：本目录累计 resume 次数
    recounted: bool = False      # T1-1-01：启动时是否从 jsonl 反推过计数

    def to_json(self) -> Dict[str, Any]:
        return {
            "n_rows": self.n_rows,
            "n_duplicate": self.n_duplicate,
            "n_empty_body": self.n_empty_body,
            "n_placeholder": self.n_placeholder,
            "n_llm_calls": self.n_llm_calls,
            "n_llm_fail": self.n_llm_fail,
            "n_entities": self.n_entities,
            "n_edges_in": self.n_edges_in,
            "n_edges_out": self.n_edges_out,
            "drop_selfloop": self.drop_selfloop,
            "drop_no_evidence": self.drop_no_evidence,
            "drop_dangling": self.drop_dangling,
            "llm_seconds": round(self.llm_seconds, 3),
            "llm_seconds_incomplete_attempts": self.llm_seconds_incomplete_attempts,
            "resume_runs": self.resume_runs,
            "recounted": self.recounted,
            # D3 守恒式：边输入行 = 写出边 + drop_selfloop + drop_no_evidence + drop_dangling
            "edge_conservation_ok": (
                self.n_edges_in
                == self.n_edges_out + self.drop_selfloop + self.drop_no_evidence + self.drop_dangling
            ),
        }


def _append_jsonl(path: str, obj: Dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _append_durable_jsonl(path: str, obj: Dict[str, Any]) -> None:
    """持久记录模型调用事件；不得写入 prompt、响应或密钥。"""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _recount_request_journal(path: str) -> Dict[str, Any]:
    """从调用事件恢复 wrapper 调用数和已记录的模型耗时。"""
    starts: Dict[str, Dict[str, Any]] = {}
    finishes: Dict[str, float] = {}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                event = json.loads(line)
                call_id = event.get("call_id")
                if not call_id:
                    raise ValueError(f"模型调用日志缺少 call_id: {path}")
                if event.get("event") == "start":
                    if call_id in starts:
                        raise ValueError(f"模型调用日志出现重复 call_id: {call_id}")
                    starts[call_id] = event
                elif event.get("event") == "finish":
                    if call_id in finishes:
                        raise ValueError(f"模型调用日志出现重复 finish: {call_id}")
                    finishes[call_id] = float(event["elapsed_sec"])
                else:
                    raise ValueError(f"模型调用日志含未知事件: {event.get('event')}")
    if set(finishes) - set(starts):
        raise ValueError("模型调用日志存在无 start 的 finish")
    return {
        "n_calls": len(starts),
        "llm_seconds": sum(finishes.values()),
        "incomplete_attempts": len(set(starts) - set(finishes)),
        "attempted_news_ids": {event.get("news_id") for event in starts.values()
                               if event.get("news_id")},
    }


def _skipped_news_ids(path: str) -> set[str]:
    if not os.path.isfile(path):
        return set()
    with open(path, encoding="utf-8-sig", newline="") as source:
        return {str(row.get("news_id") or "") for row in csv.DictReader(source)
                if row.get("news_id")}


def _count_jsonl_rows(path: str) -> int:
    if not os.path.isfile(path):
        return 0
    with open(path, encoding="utf-8") as source:
        return sum(bool(line.strip()) for line in source)


def _load_written_news_ids(*jsonl_paths: str) -> set:
    """T1-1-02：从已有 jsonl 反推已落盘 news_id，resume 时写侧幂等。"""
    written: set = set()
    for path in jsonl_paths:
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict) and rec.get("news_id"):
                    written.add(rec["news_id"])
    return written


def _replace_article_rows(path: str, news_id: str, records: List[Dict[str, Any]]) -> None:
    """Idempotent replay: replace all rows for one article while pending exists.

    Each JSONL is swapped atomically. If the process stops between files, the
    pending transaction remains and the next resume repeats the replacement.
    """
    tmp_path = path + ".replay.tmp"
    with open(tmp_path, "w", encoding="utf-8") as target:
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as original:
                for line in original:
                    if not line.strip():
                        continue
                    old = json.loads(line)
                    if old.get("news_id") != news_id:
                        target.write(line if line.endswith("\n") else line + "\n")
        for rec in records:
            target.write(json.dumps(rec, ensure_ascii=False) + "\n")
        target.flush()
        try:
            os.fsync(target.fileno())
        except OSError:
            pass
    os.replace(tmp_path, path)


def _replay_pending(
    out_dir: str,
    ckpt_dir: str,
    done_ids: set,
    written_ids: set,
) -> Dict[str, int]:
    """T1-1-02 事务重放（D3 修复 R3）：把 pending/ 里未完成的事务补齐主 jsonl。

    返回：本事务重放新增的计数（供调用方同步 stats）。
        {n_entities, n_edges_out, drop_selfloop, drop_no_evidence, drop_dangling}
    """
    pending_dir = os.path.join(ckpt_dir, "pending")
    replayed: Dict[str, int] = {
        "n_entities": 0,
        "n_edges_out": 0,
        "drop_selfloop": 0,
        "drop_no_evidence": 0,
        "drop_dangling": 0,
    }
    if not os.path.isdir(pending_dir):
        return replayed

    for name in sorted(os.listdir(pending_dir)):
        if not name.endswith(".json"):
            continue
        path = os.path.join(pending_dir, name)
        try:
            with open(path, encoding="utf-8") as f:
                payload = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        news_id = payload.get("news_id") or name[:-5]
        if news_id in done_ids:
            try:
                os.remove(path)
            except OSError:
                pass
            continue
        entity_rows = [r for r in payload.get("entities") or [] if isinstance(r, dict)]
        edge_rows = [r for r in payload.get("edges") or [] if isinstance(r, dict)]
        drop_rows = [r for r in payload.get("dropped") or [] if isinstance(r, dict)]
        for filename, records in (("entities.jsonl", entity_rows),
                                  ("edges.jsonl", edge_rows),
                                  ("dropped_edges.jsonl", drop_rows),
                                  ("model_outputs.jsonl",
                                   [payload["model_output"]] if isinstance(
                                       payload.get("model_output"), dict) else [])):
            _replace_article_rows(os.path.join(out_dir, filename), news_id, records)
        replayed["n_entities"] += len(entity_rows)
        replayed["n_edges_out"] += len(edge_rows)
        for rec in drop_rows:
            reason = rec.get("reason", "")
            if reason in replayed:
                replayed[reason] += 1
        written_ids.add(news_id)
        _mark_done(ckpt_dir, news_id)
        done_ids.add(news_id)
        try:
            os.remove(path)
        except OSError:
            pass
    return replayed


def _recount_from_jsonl(out_dir: str) -> Dict[str, int]:
    """D3 修复 R1：从 jsonl 反推全部边计数（jsonl 是唯一权威源）。

    返回：
        {n_entities, n_edges_out, drop_selfloop, drop_no_evidence,
         drop_dangling, n_edges_in_implied}
    n_edges_in_implied = n_edges_out + 3 种 drop 之和
    """
    ent_path = os.path.join(out_dir, "entities.jsonl")
    edge_path = os.path.join(out_dir, "edges.jsonl")
    # Empty extraction is a valid article result; downstream stages still
    # need a real zero-row JSONL file.
    for path in (ent_path, edge_path):
        open(path, "a", encoding="utf-8").close()
    drop_path = os.path.join(out_dir, "dropped_edges.jsonl")

    n_ent = 0
    if os.path.isfile(ent_path):
        with open(ent_path, encoding="utf-8") as f:
            n_ent = sum(1 for ln in f if ln.strip())

    n_out = 0
    if os.path.isfile(edge_path):
        with open(edge_path, encoding="utf-8") as f:
            n_out = sum(1 for ln in f if ln.strip())

    drops: Dict[str, int] = {
        "drop_selfloop": 0,
        "drop_no_evidence": 0,
        "drop_dangling": 0,
    }
    if os.path.isfile(drop_path):
        with open(drop_path, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                    r = rec.get("reason", "")
                    if r in drops:
                        drops[r] += 1
                except json.JSONDecodeError:
                    continue

    n_in_implied = (
        n_out
        + drops["drop_selfloop"]
        + drops["drop_no_evidence"]
        + drops["drop_dangling"]
    )

    return {
        "n_entities": n_ent,
        "n_edges_out": n_out,
        "drop_selfloop": drops["drop_selfloop"],
        "drop_no_evidence": drops["drop_no_evidence"],
        "drop_dangling": drops["drop_dangling"],
        "n_edges_in_implied": n_in_implied,
    }


def _commit_article(
    out_dir: str,
    ckpt_dir: str,
    news_id: str,
    ent_recs: List[Dict[str, Any]],
    edge_recs: List[Dict[str, Any]],
    drop_recs: List[Dict[str, Any]],
    written_ids: set,
    model_output: Optional[Dict[str, Any]] = None,
) -> None:
    """T1-1-02：一篇一事务。

    顺序：pending 落盘(fsync) → 追加主 jsonl → mark_done → 删 pending。
    崩溃后由 _replay_pending 补齐；news_id 已在 written_ids 则跳过重复追加。
    """
    pending_dir = os.path.join(ckpt_dir, "pending")
    os.makedirs(pending_dir, exist_ok=True)
    pending_path = os.path.join(pending_dir, f"{news_id}.json")
    payload = {
        "news_id": news_id,
        "entities": ent_recs,
        "edges": edge_recs,
        "dropped": drop_recs,
        "model_output": model_output,
        "ts": time.time(),
    }
    with open(pending_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass

    if news_id not in written_ids:
        for rec in ent_recs:
            _append_jsonl(os.path.join(out_dir, "entities.jsonl"), rec)
        for rec in edge_recs:
            _append_jsonl(os.path.join(out_dir, "edges.jsonl"), rec)
        for rec in drop_recs:
            _append_jsonl(os.path.join(out_dir, "dropped_edges.jsonl"), rec)
        if model_output is not None:
            _append_jsonl(os.path.join(out_dir, "model_outputs.jsonl"), model_output)
        written_ids.add(news_id)

    _mark_done(ckpt_dir, news_id)
    try:
        os.remove(pending_path)
    except OSError:
        pass


def _seed_stats_for_resume(out_dir: str, stats: "ExtractStats") -> None:
    """F2 / T1-1-01 / D3 修复 R2：resume 记账（jsonl 是唯一权威源）。

    运行时非派生字段优先从持久调用日志恢复；旧版无日志时才使用 stats.json。

    全部边计数（n_edges_in / n_edges_out / drop_*）从 jsonl 反推，
    不信任 stats.json 里可能过期的快照——因为崩溃期间 stats.json 可能
    与 edges.jsonl / dropped_edges.jsonl 不一致（历史 bug 根因）。
    """
    stats_path = os.path.join(out_dir, "stats.json")
    old: Dict[str, Any] = {}
    had_previous_work = os.path.isfile(stats_path) or os.path.isfile(
        os.path.join(out_dir, "checkpoint", "done_news_ids.txt"))
    if os.path.isfile(stats_path):
        try:
            with open(stats_path, encoding="utf-8") as f:
                old = json.load(f)
        except (OSError, json.JSONDecodeError):
            old = {}
        if not isinstance(old, dict):
            old = {}
        if isinstance(old, dict):
            # 只从 stats.json 恢复"jsonl 里没有"的运行时字段
            for k in ("n_rows", "n_duplicate", "n_empty_body", "n_placeholder", "n_llm_calls", "n_llm_fail"):
                if k in old:
                    try:
                        setattr(stats, k, int(old[k]))
                    except (TypeError, ValueError):
                        pass
            if "llm_seconds" in old:
                try:
                    stats.llm_seconds = float(old["llm_seconds"])
                except (TypeError, ValueError):
                    pass
        stats.recounted = True

    journal_path = os.path.join(out_dir, "llm_request_journal.jsonl")
    journal = _recount_request_journal(journal_path)
    if os.path.isfile(journal_path):
        stats.n_llm_calls = journal["n_calls"]
        stats.llm_seconds = journal["llm_seconds"]
        stats.llm_seconds_incomplete_attempts = journal["incomplete_attempts"]
        had_previous_work = had_previous_work or bool(journal["n_calls"])
    if had_previous_work:
        try:
            stats.resume_runs = int(old.get("resume_runs", 0)) + 1
        except (TypeError, ValueError):
            stats.resume_runs = 1

    # 关键：全部边计数从 jsonl 反推（不信任 stats.json 的边计数快照）
    recount = _recount_from_jsonl(out_dir)
    stats.n_entities = recount["n_entities"]
    stats.n_edges_out = recount["n_edges_out"]
    stats.drop_selfloop = recount["drop_selfloop"]
    stats.drop_no_evidence = recount["drop_no_evidence"]
    stats.drop_dangling = recount["drop_dangling"]
    # n_edges_in 从反推值同步，保证账本自洽
    stats.n_edges_in = recount["n_edges_in_implied"]
    stats.recounted = True


def extract_one_company(
    csv_path: str,
    out_dir: str,
    client: Optional[LLMClient] = None,
    limit_rows: Optional[int] = None,
    checkpoint_every: int = CHECKPOINT_EVERY_ROWS,
    max_fail_streak: int = 5,
    row_offset: int = 0,
    row_limit: Optional[int] = None,
) -> ExtractStats:
    """对单公司 CSV 跑完整抽取（真实 LLM）。骨架可跑通 IO/解析/落盘；无 mock 结果。

    D10：每 checkpoint_every 行写 checkpoint/；可 --resume 跳过已处理 news_id。
    D11：run_meta 记录预算/时长。
    """
    if client is None:
        client = LLMClient.from_yaml()

    os.makedirs(out_dir, exist_ok=True)
    ckpt_dir = os.path.join(out_dir, "checkpoint")
    os.makedirs(ckpt_dir, exist_ok=True)

    ent_path = os.path.join(out_dir, "entities.jsonl")
    edge_path = os.path.join(out_dir, "edges.jsonl")
    skip_path = os.path.join(out_dir, "skipped_no_body.csv")
    duplicate_path = os.path.join(out_dir, "skipped_duplicate.csv")
    skip_ph_path = os.path.join(out_dir, "skipped_placeholder.csv")
    stats_path = os.path.join(out_dir, "stats.json")
    request_journal = os.path.join(out_dir, "llm_request_journal.jsonl")

    rows = read_company_csv(csv_path)
    # T1-2-02：先 shard 再 limit，避免 limit_rows 先截断再偏移导致窗口错位
    # shard 支持：T1-2-01 row_offset 为 1-based 原 CSV 行号（1=从第一行开始）
    # 例：row_offset=49, row_limit=48 → rows[48:96]，local_idx 依次为 49..96
    if row_offset or row_limit:
        start0 = max(0, (row_offset - 1) if row_offset else 0)
        end = (start0 + row_limit) if row_limit else None
        rows = rows[start0:end]
    if limit_rows:
        rows = rows[:limit_rows]

    # 断点：已处理 news_id（D10）
    done_ids = set()
    if os.path.isfile(os.path.join(ckpt_dir, "done_news_ids.txt")):
        with open(os.path.join(ckpt_dir, "done_news_ids.txt"), "r", encoding="utf-8") as f:
            done_ids = {ln.strip() for ln in f if ln.strip()}

    # T1-1-02：已写盘 news_id（entities/edges jsonl 任一出现即视为已产出），
    # 防「写完 jsonl 但 mark_done 前被杀」resume 后重复 append。
    written_ids = _load_written_news_ids(ent_path, edge_path)

    stats = ExtractStats()
    # F2/T1-1-01 / D3 修复 R2：resume 时先累计历史 stats（jsonl 为权威源）
    _seed_stats_for_resume(out_dir, stats)
    attempted_ids = _recount_request_journal(request_journal)["attempted_news_ids"]
    skipped_duplicate_ids = _skipped_news_ids(duplicate_path)
    skipped_empty_ids = _skipped_news_ids(skip_path)
    skipped_placeholder_ids = _skipped_news_ids(skip_ph_path)
    for skipped_id in sorted((skipped_duplicate_ids | skipped_empty_ids |
                              skipped_placeholder_ids) - done_ids):
        _mark_done(ckpt_dir, skipped_id)
        done_ids.add(skipped_id)
    stats.n_duplicate = len(skipped_duplicate_ids)
    stats.n_empty_body = len(skipped_empty_ids)
    stats.n_placeholder = len(skipped_placeholder_ids)
    stats.n_llm_fail = _count_jsonl_rows(os.path.join(out_dir, "llm_errors.jsonl"))
    counted_row_ids = (done_ids | attempted_ids | skipped_duplicate_ids |
                       skipped_empty_ids | skipped_placeholder_ids)
    stats.n_rows = len(counted_row_ids)

    # T1-1-02 / D3 修复 R4：重放崩溃遗留 pending 事务，并同步记账
    replay_deltas = _replay_pending(out_dir, ckpt_dir, done_ids, written_ids)
    counted_row_ids |= done_ids
    stats.n_rows = len(counted_row_ids)
    n_replayed_keys = sum(replay_deltas.values())
    if n_replayed_keys:
        print(
            f"[extract][resume] replayed pending: "
            f"ent+{replay_deltas['n_entities']} "
            f"out+{replay_deltas['n_edges_out']} "
            f"sl+{replay_deltas['drop_selfloop']} "
            f"ne+{replay_deltas['drop_no_evidence']} "
            f"da+{replay_deltas['drop_dangling']}"
        )
    # Replay can replace partially written rows, so deltas are diagnostic only.
    # Recount the three JSONL files after replay instead of adding deltas.
    after_replay = _recount_from_jsonl(out_dir)
    stats.n_entities = after_replay["n_entities"]
    stats.n_edges_out = after_replay["n_edges_out"]
    stats.drop_selfloop = after_replay["drop_selfloop"]
    stats.drop_no_evidence = after_replay["drop_no_evidence"]
    stats.drop_dangling = after_replay["drop_dangling"]
    stats.n_edges_in = after_replay["n_edges_in_implied"]

    company = rows[0].company if rows else os.path.splitext(os.path.basename(csv_path))[0]

    # skipped_no_body.csv 表头（D9，可空表）
    write_skip_header = not os.path.isfile(skip_path)
    if write_skip_header:
        with open(skip_path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["news_id", "company", "news_title", "news_link", "reason"])

    # skipped_placeholder.csv 表头（B-02，可空表）
    if not os.path.isfile(skip_ph_path):
        with open(skip_ph_path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["news_id", "company", "news_title", "news_link", "reason"])
    if not os.path.isfile(duplicate_path):
        with open(duplicate_path, "w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerow(["news_id", "duplicate_of", "article_id", "news_link", "published_at", "source"])

    fail_streak = 0
    since_ckpt = 0
    t_all = time.time()

    for row in rows:
        # T1-1-02：已 done 或已写盘的篇目跳过（防 resume 重复 append）
        if row.news_id in done_ids or row.news_id in written_ids:
            if row.news_id not in done_ids:
                _mark_done(ckpt_dir, row.news_id)
                done_ids.add(row.news_id)
            continue
        if row.news_id not in counted_row_ids:
            stats.n_rows += 1
            counted_row_ids.add(row.news_id)

        if row.duplicate_of:
            stats.n_duplicate += 1
            with open(duplicate_path, "a", encoding="utf-8-sig", newline="") as f:
                csv.writer(f).writerow([row.news_id, row.duplicate_of, row.article_id,
                                        row.link, row.date, row.source])
            _mark_done(ckpt_dir, row.news_id)
            done_ids.add(row.news_id)
            continue

        if row.is_placeholder_body:
            # B-02：占位正文 skip，落 skipped_placeholder.csv（不进 LLM）
            stats.n_placeholder += 1
            with open(skip_ph_path, "a", encoding="utf-8-sig", newline="") as f:
                csv.writer(f).writerow([row.news_id, row.company, row.title, row.link, "placeholder_body"])
            _mark_done(ckpt_dir, row.news_id)
            done_ids.add(row.news_id)
            continue

        if row.is_empty_body:
            stats.n_empty_body += 1
            with open(skip_path, "a", encoding="utf-8-sig", newline="") as f:
                csv.writer(f).writerow([row.news_id, row.company, row.title, row.link, "empty_body"])
            _mark_done(ckpt_dir, row.news_id)
            done_ids.add(row.news_id)
            continue

        special = is_special_text(row.body)
        try:
            obj = extract_article_objects(row, client, stats,
                                          request_journal=request_journal)
        except Exception as e:
            stats.n_llm_fail += 1
            fail_streak += 1
            _append_jsonl(os.path.join(out_dir, "llm_errors.jsonl"), {
                "news_id": row.news_id, "error": repr(e), "ts": time.time(),
            })
            if fail_streak >= max_fail_streak:
                raise RuntimeError(f"连续 {fail_streak} 篇抽取失败，停止: {e}") from e
            continue
        fail_streak = 0

        # T1-1-02：一篇的实体/边先缓冲，经 pending 事务一次性提交
        ent_recs: List[Dict[str, Any]] = []
        edge_recs: List[Dict[str, Any]] = []
        drop_recs: List[Dict[str, Any]] = []
        ent_index: Dict[str, str] = {}
        for er in obj.get("entities") or []:
            if not isinstance(er, dict):
                continue
            rec = normalize_entity_record(er, row, special_text=special)
            if (not rec["mention_name"] or not rec["evidence_full_sent"]
                    or rec["mention_name"] not in rec["evidence_full_sent"]):
                continue

            ent_recs.append(rec)
            stats.n_entities += 1
            ent_index[rec["mention_name"]] = rec["canonical_id"]
            ent_index[rec["canonical_name"]] = rec["canonical_id"]

        # Only explicitly curated, source-visible company variants can point
        # to the company's node. A collision stays unresolved.
        company_ids = {rec["canonical_id"] for rec in ent_recs
                       if rec["type"] == "企业主体"
                       and rec["canonical_name"] == row.company}
        if len(company_ids) == 1:
            company_id = next(iter(company_ids))
            for alias in aliases_for(row.company):
                if alias not in row.body:
                    continue
                existing = ent_index.get(alias)
                if existing is None:
                    ent_index[alias] = company_id
                elif existing != company_id:
                    ent_index.pop(alias, None)

        raw_edges = obj.get("edges") or obj.get("triples") or []
        for tr in raw_edges:
            stats.n_edges_in += 1
            if not isinstance(tr, dict):
                stats.drop_no_evidence += 1
                drop_recs.append({"reason": "drop_no_evidence", "news_id": row.news_id,
                                  "article_id": row.article_id, "raw_edge": tr})
                continue
            rec = normalize_edge_record(tr, row, ent_index, special_text=special)
            if rec is None:
                # 区分 drop 原因（D3）
                s = (tr.get("subject_name") or tr.get("head_name") or "").strip()
                o = (tr.get("object_name") or tr.get("tail_name") or "").strip()
                if s and o and s == o:
                    stats.drop_selfloop += 1
                    reason = "drop_selfloop"
                else:
                    stats.drop_no_evidence += 1
                    reason = "drop_no_evidence"
                drop_recs.append({
                    "reason": reason, "subject_name": s, "object_name": o,
                    "pred_raw": tr.get("pred_raw") or tr.get("predicate"),
                    "news_id": row.news_id, "article_id": row.article_id,
                    "raw_edge": tr,
                })
                continue
            # H5 悬空硬门（46 号）：端点 canonical_id 必须在本行实体表中
            # Wave0 26 行诊断发现 4 条 dangling（LLM 偶尔发 edge 到未声明实体）
            sub_id = rec.get("subject_canonical_id", "")
            obj_id = rec.get("object_canonical_id", "")
            known_entity_ids = set(ent_index.values())
            if sub_id not in known_entity_ids or obj_id not in known_entity_ids:
                stats.drop_dangling += 1
                drop_recs.append({
                    "reason": "drop_dangling",
                    "subject_id": sub_id, "subject_name": rec.get("subject_name"),
                    "object_id": obj_id, "object_name": rec.get("object_name"),
                    "pred_raw": rec.get("pred_raw"), "news_id": row.news_id,
                    "article_id": row.article_id, "raw_edge": tr,
                })
                continue
            edge_recs.append(rec)
            stats.n_edges_out += 1

        _commit_article(
            out_dir, ckpt_dir, row.news_id,
            ent_recs, edge_recs, drop_recs, written_ids,
            model_output={"news_id": row.news_id, "article_id": row.article_id,
                          "body_sha256": hashlib.sha256(row.body.encode("utf-8")).hexdigest(),
                          "output": obj},
        )
        done_ids.add(row.news_id)
        since_ckpt += 1
        if since_ckpt >= checkpoint_every:
            _write_checkpoint(ckpt_dir, stats, time.time() - t_all)
            since_ckpt = 0

    # D11：run_meta 预算/时长
    run_meta = {
        "company": company,
        "csv_path": csv_path,
        "out_dir": out_dir,
        "started_unix": t_all,
        "finished_unix": time.time(),
        "elapsed_sec": round(time.time() - t_all, 3),
        "llm_seconds": round(stats.llm_seconds, 3),
        "n_llm_calls": stats.n_llm_calls,
        "n_llm_fail": stats.n_llm_fail,
        "wave": "wave0_smoke" if rows and rows[0].company == WAVE0_SMOKE_COMPANY else "batch",
        "pilot_review_recommended": True,
    }
    with open(os.path.join(out_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(run_meta, f, ensure_ascii=False, indent=2)

    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats.to_json(), f, ensure_ascii=False, indent=2)

    _write_checkpoint(ckpt_dir, stats, time.time() - t_all)

    # F2 出口断言：schema 15+13 + D3 stats（失败即中止，禁止带病放行）
    contract = assert_export_contract(out_dir, stats.to_json())
    stats_json = stats.to_json()
    stats_json["schema_contract"] = contract
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats_json, f, ensure_ascii=False, indent=2)
    return stats


def _mark_done(ckpt_dir: str, news_id: str, done_ids: Optional[set] = None) -> None:
    """T1-1-02：幂等 mark_done。done_ids 传入时先去重，避免重复追加。"""
    if done_ids is not None:
        if news_id in done_ids:
            return
        done_ids.add(news_id)
    with open(os.path.join(ckpt_dir, "done_news_ids.txt"), "a", encoding="utf-8") as f:
        f.write(news_id + "\n")


def _write_checkpoint(ckpt_dir: str, stats: ExtractStats, elapsed: float) -> None:
    with open(os.path.join(ckpt_dir, "checkpoint.json"), "w", encoding="utf-8") as f:
        json.dump({"stats": stats.to_json(), "elapsed_sec": round(elapsed, 3)}, f,
                  ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def resolve_batch_dirname(industry: str) -> Tuple[Optional[int], str]:
    """按 CSV 行业列映射到 C1+C2 定案目录名。B1 新 IT 跳过。"""
    for bno, meta in BATCH_TABLE.items():
        if industry in meta["industries"]:
            return bno, meta["dirname"]
    return None, ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="按公司抽取中文三元组；建议使用 run_pipeline.py 总入口")
    ap.add_argument("--csv", required=True, help="单公司 CSV 路径")
    ap.add_argument("--out-dir", default=None,
                    help="输出目录；缺省 = {OUT_ROOT}/s5_out_b{N}_{拼音}_v1/{公司}")
    ap.add_argument("--config", default=None, help="llm_endpoint.yaml")
    ap.add_argument("--limit-rows", type=int, default=None,
                    help="D11 冒烟：只处理前 N 行（如 240）")
    ap.add_argument("--row-offset", type=int, default=0,
                    help="shard 用：本 shard 首行的原 CSV 1-based 行号（1=从第一行开始；"
                         "默认 0=不偏移）T1-2-01")
    ap.add_argument("--row-limit", type=int, default=None,
                    help="shard 用：本 shard 处理的行数（默认不限）")
    ap.add_argument("--checkpoint-every", type=int, default=CHECKPOINT_EVERY_ROWS)
    ap.add_argument("--dry-run-prompt", action="store_true",
                    help="只打印首条 prompt，不调用 LLM（自检用）")
    args = ap.parse_args(argv)

    rows = read_company_csv(args.csv)
    if not rows:
        print("[extract] CSV 无数据行", file=sys.stderr)
        return 2
    industry = rows[0].industry
    company = rows[0].company
    bno, dirname = resolve_batch_dirname(industry)

    if args.dry_run_prompt:
        print(build_extract_prompt(rows[0])[:2000])
        print(f"\n[dry-run] company={company} industry={industry} batch={bno} rows={len(rows)}")
        return 0

    # The CLI used by run_pipeline may call a model only on P2-qualified rows.
    # The programmatic legacy fixture path is retained for read-only replay tests.
    if any(row.qualification_status != "extractable" or not row.source_row_id
           or not row.qualification_decision_id or not row.run_id
           or row.namespace != REAL_NAMESPACE
           or row.input_sha256 != FROZEN_INPUT_SHA256
           or row.decision_cutoff_seq is None or row.fixture_only for row in rows):
        print("[P2] model extraction requires a qualified prepare_input generation",
              file=sys.stderr)
        return 5

    if args.out_dir:
        out_dir = args.out_dir
    else:
        # D1：批目录 / 公司子目录
        base = dirname or "s5_out_unmapped_v1"
        out_dir = os.path.join(DEFAULT_OUT_ROOT, base, company)

    # H6：拒绝写入历史 s5_out_v3*
    norm = os.path.abspath(out_dir).replace("\\", "/").lower()
    if "s5_out_v3" in norm:
        print(f"[H6] 禁止写入历史目录: {out_dir}", file=sys.stderr)
        return 3

    client = LLMClient.from_yaml(args.config)
    # F12：启动打印实际 num_predict（读配置覆盖；缺 yaml 时回落 DEFAULT_NUM_PREDICT）
    print(f"[extract] llm num_predict={client.cfg.num_predict} "
          f"max_chars={client.cfg.max_chars} config={args.config or '(default)'}")
    print(f"[extract] company={company} industry={industry} batch=B{bno} out={out_dir}")
    try:
        stats = extract_one_company(
            args.csv, out_dir, client=client,
            limit_rows=args.limit_rows,
            row_offset=args.row_offset,
            row_limit=args.row_limit,
            checkpoint_every=args.checkpoint_every,
        )
    except SchemaContractError as e:
        print(f"[schema][FAIL] {e}", file=sys.stderr)
        return 4
    print(f"[extract] done entities={stats.n_entities} edges_out={stats.n_edges_out} "
          f"conservation_ok={stats.to_json()['edge_conservation_ok']}")
    # F2 再次出口断言（防 extract_one_company 内断言被跳过的路径）
    try:
        assert_export_contract(out_dir, stats.to_json())
    except SchemaContractError as e:
        print(f"[schema][FAIL] {e}", file=sys.stderr)
        return 4
    print("[next] 运行 normalize_pred.py、refine_output.py 和 strict_audit.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
