"""Curated company-name variants; no substring guessing across companies."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent / "configs" / "company_aliases.json"


@lru_cache(maxsize=256)
def aliases_for(company: str, path: Path = DEFAULT_PATH) -> tuple[str, ...]:
    data = json.loads(path.read_text(encoding="utf-8"))
    entry = data.get(company, {})
    aliases = entry.get("aliases", []) if isinstance(entry, dict) else entry
    if not isinstance(aliases, list):
        raise ValueError(f"{company} 的 aliases 必须是列表")
    cleaned = []
    for value in aliases:
        alias = str(value).strip()
        if len(alias) < 2 or alias == company:
            continue
        if alias not in cleaned:
            cleaned.append(alias)
    return tuple(cleaned)


def canonical_company_name(name: str, entity_type: str, company: str,
                           aliases: tuple[str, ...]) -> str:
    if entity_type == "企业主体" and name in aliases:
        return company
    return name
