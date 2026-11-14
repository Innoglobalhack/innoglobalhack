"""Очистка и разметка текста: нормализация (общая с бэкендом), сегменты, статистика.

Сегменты ничего не удаляют — только размечают строки, чтобы следующие этапы (кандидаты, модель
упоминаний) знали контекст. В частности, перечни ключевых слов (kw_list, «SEO-хвосты») НЕ вырезаются:
на данных категории, найденные только в таких перечнях, чаще есть в эталоне, чем нет
(test 14 vs 4, train 691 vs 263), поэтому это признак, а не мусор.
"""

import re
import sys
from pathlib import Path

from datapipe.schema import Record, Segment

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "backend"))
from app.pipeline.normalize import normalize, normalize_text  # noqa: E402

__all__ = ["normalize", "normalize_text", "segment", "text_stats", "clean"]

LIST_ITEM = re.compile(r"^\s*(?:[-–—*•]|\d{1,2}[.)])\s*")
ITEM_SPLIT = re.compile(r"[,;|#]")
INTRO = re.compile(r"^[^,;]{0,60}:")  # «Выполняем: …» — это список услуг, а не перечень ключевых слов
# Глагольные формы: 1-е/3-е лицо и инфинитив («выполняем», «делают», «выполнить»), «можем»
VERB = re.compile(r"\b\w{2,}(?:ем|им|ют|ят|ешь|ишь|ть|ти)\b|\bможем\b", re.IGNORECASE)
MIXED_WORD = re.compile(r"\b(?=\w*[а-яёА-ЯЁ])(?=\w*[a-zA-Z])\w+\b")
EMOJI = re.compile(r"[\U0001F000-\U0001FAFF☀-➿⬀-⯿]")


def is_kw_list(line: str) -> bool:
    """Строка-перечень коротких фраз через запятую без вводной и без глаголов."""
    items = [x.strip() for x in ITEM_SPLIT.split(line) if x.strip()]
    if len(items) < 6 or INTRO.match(line):
        return False
    short = sum(len(x.split()) <= 5 for x in items) / len(items)
    return short >= 0.85 and len(VERB.findall(line)) <= 1


def segment(text: str) -> list[Segment]:
    out: list[Segment] = []
    pos = 0
    for line in text.split("\n"):
        start, end = pos, pos + len(line)
        pos = end + 1
        if not line.strip():
            continue
        kind = "kw_list" if is_kw_list(line) else "list_item" if LIST_ITEM.match(line) else "line"
        out.append(Segment(start, end, kind))
    return out


def text_stats(raw: str, norm: str, segments: list[Segment]) -> dict[str, int]:
    return {
        "len_raw": len(raw),
        "len_norm": len(norm),
        "mixed_words": len(MIXED_WORD.findall(raw)),  # слова с латиницей внутри кириллицы (до нормализации)
        "emoji": len(EMOJI.findall(raw)),
        "lines": len(segments),
        "kw_list_lines": sum(s.kind == "kw_list" for s in segments),
        "list_items": sum(s.kind == "list_item" for s in segments),
    }


def clean(r: Record) -> Record:
    r.title_norm = normalize_text(r.title)
    r.text_norm = normalize_text(r.description)
    r.segments = segment(r.text_norm)
    r.stats = text_stats(r.description, r.text_norm, r.segments)
    if not r.text_norm and "пустое описание" not in r.issues:
        r.issues.append("пустое описание после нормализации")
    return r
