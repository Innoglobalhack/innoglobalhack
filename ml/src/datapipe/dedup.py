"""Дубли, противоречия эталона и утечки между наборами.

Ключ дубля — нормализованное описание в нижнем регистре без пунктуации и пробелов, поэтому
«Peмонт  квартир!» и «ремонт квартир» — один текст. Заголовок в ключ не входит: в тесте один
и тот же текст встречается под разными заголовками.
"""

import hashlib
import re
from collections import defaultdict

from datapipe.schema import Record

NON_WORD = re.compile(r"[\W_]+")


def text_key(r: Record) -> str:
    return hashlib.md5(NON_WORD.sub("", r.text_norm.lower()).encode()).hexdigest()[:12]


def assign_groups(records: list[Record]) -> None:
    """group_id, group_size, label_conflict (в группе разные эталоны)."""
    groups: dict[str, list[Record]] = defaultdict(list)
    for r in records:
        r.group_id = text_key(r)
        groups[r.group_id].append(r)
    for members in groups.values():
        label_sets = {frozenset(m.labels) for m in members if m.labels is not None}
        for m in members:
            m.group_size = len(members)
            m.label_conflict = len(label_sets) > 1


def mark_overlap(records: list[Record], others: dict[str, list[Record]]) -> None:
    """in_other_set — имя набора, где встречается тот же текст (утечка train ↔ test)."""
    index = {r.group_id: name for name, rs in others.items() for r in rs}
    for r in records:
        r.in_other_set = index.get(r.group_id, "")


def dedup(records: list[Record], key: str = "group_id") -> list[Record]:
    """Одна запись на группу. Применяется только к обучающим наборам (test не трогаем — он эталон
    метрики). Если эталоны в группе расходятся, берётся самый частый набор меток."""
    by_group: dict[str, list[Record]] = defaultdict(list)
    for r in records:
        by_group[getattr(r, key)].append(r)
    out = []
    for members in by_group.values():
        if members[0].labels is not None and len({frozenset(m.labels or ()) for m in members}) > 1:
            counts: dict[frozenset, int] = defaultdict(int)
            for m in members:
                counts[frozenset(m.labels or ())] += 1
            best = max(counts, key=lambda k: (counts[k], -len(k)))
            keep = next(m for m in members if frozenset(m.labels or ()) == best)
        else:
            keep = members[0]
        out.append(keep)
    return out
