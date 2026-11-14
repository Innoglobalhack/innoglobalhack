"""Чтение наборов в любом из ожидаемых форматов → list[Record] + проверка.

Поддерживается: .jsonl / .json / .parquet / .csv. Колонки определяются автоматически, т.к. формат
проверочного набора второго дня заранее неизвестен:
  текст   — description | text
  заголовок — title (необязателен)
  id      — item_id | id (иначе номер строки)
  исходная mcId — mcId | mc_id | source_mc (иначе 101)
  эталон  — found_microcategories [{mcId}] | categories [названия] | labels [id] | drafts [{mcId}]
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from datapipe.schema import ALL_IDS, CATEGORIES, NAME_TO_ID, SOURCE_MC, Record

TEXT_COLS = ("description", "text")
ID_COLS = ("item_id", "id")
MC_COLS = ("mcId", "mc_id", "source_mc")
LABEL_COLS = ("found_microcategories", "categories", "labels", "drafts")


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True, dtype=False)
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return pd.DataFrame(data if isinstance(data, list) else data.get("items", data.get("data", [])))
    raise ValueError(f"неизвестный формат: {path}")


def _first(cols: pd.Index, names: tuple[str, ...]) -> str | None:
    return next((c for c in names if c in cols), None)


def _as_list(v: Any) -> list:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return []
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, str):
        v = v.strip()
        if v.startswith("["):
            return json.loads(v)
        return [x for x in (p.strip() for p in v.split(",")) if x]
    return list(v)


def parse_labels(value: Any, issues: list[str]) -> set[int]:
    """Элементы эталона: число, строка-число, название категории или объект {mcId|label}."""
    out: set[int] = set()
    for item in _as_list(value):
        if isinstance(item, dict):
            item = item.get("mcId", item.get("label"))
        if isinstance(item, (int, np.integer)) or (isinstance(item, str) and item.strip().isdigit()):
            mc = int(item)
        else:
            mc = NAME_TO_ID.get(str(item).strip().lower().replace("ё", "е"), -1)
        if mc in CATEGORIES:
            out.add(mc)
        else:
            issues.append(f"неизвестная метка: {item!r}")
    return out


def read_records(path: Path, source: str) -> list[Record]:
    df = read_table(path)
    text_col = _first(df.columns, TEXT_COLS)
    if text_col is None:
        raise ValueError(f"{path}: нет колонки с текстом ({' / '.join(TEXT_COLS)}); есть {list(df.columns)}")
    id_col, mc_col, label_col = _first(df.columns, ID_COLS), _first(df.columns, MC_COLS), _first(df.columns, LABEL_COLS)

    records = []
    for i, row in enumerate(df.to_dict("records")):
        issues: list[str] = []
        description = row.get(text_col)
        if not isinstance(description, str) or not description.strip():
            issues.append("пустое описание")
            description = description if isinstance(description, str) else ""
        title = row.get("title")
        title = title if isinstance(title, str) else ""

        mc_id = SOURCE_MC
        if mc_col is not None and row.get(mc_col) is not None and not pd.isna(row.get(mc_col)):
            mc_id = int(row[mc_col])
            if mc_id not in CATEGORIES:
                issues.append(f"исходная mcId вне справочника: {mc_id}")

        labels = None
        if label_col is not None:
            labels = parse_labels(row.get(label_col), issues)
            if mc_id in labels:  # по регламенту исходная категория в эталон не входит
                labels.discard(mc_id)
                issues.append("исходная mcId была в эталоне — удалена")

        rid = str(row[id_col]) if id_col is not None else str(i)
        records.append(Record(id=rid, title=title, description=description, mc_id=mc_id, labels=labels,
                              source=source, issues=issues))  # fmt: skip

    seen: dict[str, int] = {}
    for r in records:
        seen[r.id] = seen.get(r.id, 0) + 1
    for r in records:
        if seen[r.id] > 1:
            r.issues.append("повторяющийся id")
    assert all(mc in ALL_IDS for r in records if r.labels for mc in r.labels)
    return records
