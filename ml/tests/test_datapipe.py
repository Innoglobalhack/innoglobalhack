import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from datapipe import dedup, split, store, text  # noqa: E402
from datapipe.readers import parse_labels, read_records  # noqa: E402
from datapipe.schema import Record  # noqa: E402


def rec(desc: str, labels: set[int] | None = None, rid: str = "1") -> Record:
    return text.clean(Record(id=rid, title="", description=desc, labels=labels))


# --- чтение и проверка -------------------------------------------------------


@pytest.mark.parametrize(
    "value, expected",
    [
        ([{"mcId": 104, "label": "Сантехника"}], {104}),  # train
        (["Сантехника", "Поклейка обоев и малярные работы"], {104, 106}),  # public test
        ([102, "105"], {102, 105}),  # id
        ('[{"mcId": 103}]', {103}),  # json-строка (csv)
        ([], set()),
        (None, set()),
    ],
)
def test_parse_labels(value, expected):
    assert parse_labels(value, []) == expected


def test_parse_labels_reports_unknown():
    issues: list[str] = []
    assert parse_labels(["Кровля", 999], issues) == set()
    assert len(issues) == 2


def test_read_any_format(tmp_path: Path):
    rows = [
        {"id": "a", "text": "Укладка плитки", "mcId": 103, "labels": [103, 104]},
        {"id": "b", "text": "  ", "mcId": 777, "labels": []},
    ]
    p = tmp_path / "check.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    a, b = read_records(p, "check")
    assert a.mc_id == 103 and a.labels == {104}  # исходная категория удалена из эталона
    assert any("исходная" in i for i in a.issues)
    assert "пустое описание" in b.issues and any("вне справочника" in i for i in b.issues)


def test_read_without_labels(tmp_path: Path):
    p = tmp_path / "x.parquet"
    pd.DataFrame({"description": ["Электрика"], "mcId": [101]}).to_parquet(p)
    (r,) = read_records(p, "x")
    assert r.labels is None and r.id == "0"


# --- текст --------------------------------------------------------------------


def test_clean_normalizes_and_counts():
    r = rec("✅ Peмонт квартир\nштукатурка, шпаклевка, покраска, обои, плитка, электрика, сантехника")
    assert r.text_norm.startswith("Ремонт квартир")
    assert r.stats["mixed_words"] == 1 and r.stats["emoji"] == 1
    assert [s.kind for s in r.segments] == ["line", "kw_list"]


@pytest.mark.parametrize(
    "line, is_kw",
    [
        ("ремонт квартир, ремонт домов, штукатурка стен, укладка плитки, электрика, сантехника", True),
        ("Выполняем: штукатурку, шпаклевку, покраску, обои, плитку, электрику", False),  # вводная
        ("Можем демонтировать, восстановить стены, выполнить плитку, покраску, обои, электрику", False),  # глаголы
        ("Делаем ремонт квартир под ключ", False),
    ],
)
def test_kw_list(line, is_kw):
    assert text.is_kw_list(line) is is_kw


def test_segment_offsets():
    t = "Первая строка\n- пункт списка\n\nтретья"
    for s in text.segment(t):
        assert t[s.start : s.end].strip()
    assert [s.kind for s in text.segment(t)] == ["line", "list_item", "line"]


# --- дубли, утечки, фолды ------------------------------------------------------


def test_groups_ignore_case_spaces_emoji_homoglyphs():
    rs = [rec("Ремонт квартир!"), rec("✅ PEМОНТ   квартир"), rec("Ремонт домов")]
    dedup.assign_groups(rs)
    assert rs[0].group_id == rs[1].group_id != rs[2].group_id
    assert rs[0].group_size == 2


def test_conflict_and_dedup_keeps_majority():
    rs = [rec("текст", {104}, "1"), rec("текст", set(), "2"), rec("текст", set(), "3"), rec("другой", {105}, "4")]
    dedup.assign_groups(rs)
    assert rs[0].label_conflict and not rs[3].label_conflict
    kept = dedup.dedup(rs)
    assert len(kept) == 2 and kept[0].labels == set()


def test_overlap():
    a, b = [rec("общий текст")], [rec("общий текст"), rec("свой")]
    dedup.assign_groups(a)
    dedup.assign_groups(b)
    dedup.mark_overlap(a, {"test": b})
    assert a[0].in_other_set == "test"


def test_folds_keep_groups_together():
    rs = [rec(f"текст {i % 30}", {102 + i % 5}, str(i)) for i in range(150)]
    dedup.assign_groups(rs)
    split.assign_folds(rs, n_folds=5)
    by_group: dict[str, set[int]] = {}
    for r in rs:
        by_group.setdefault(r.group_id, set()).add(r.fold)
    assert all(len(f) == 1 for f in by_group.values())
    assert {r.fold for r in rs} == set(range(5))


def test_store_roundtrip(tmp_path: Path):
    rs = [rec("Штукатурка\nобои, плитка, электрика, сантехника, покраска, шпаклевка", {102}), rec("x")]
    rs[1].labels = None
    store.save(rs, tmp_path / "s.parquet", {"version": "t"})
    back = store.load(tmp_path / "s.parquet")
    assert back[0].labels == {102} and back[1].labels is None
    assert back[0].segments == rs[0].segments and back[0].stats == rs[0].stats
    assert back[0].text == rs[0].text
