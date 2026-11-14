"""Загрузка данных кейса в единый формат: список Example(text, labels)."""

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # корень репозитория
TRAIN_PATH = ROOT / "data/public-train-annotated.jsonl"
TEST_PATH = ROOT / "data/public-test-dataset.parquet"

CATEGORIES: dict[int, str] = {
    101: "Ремонт под ключ",
    102: "Штукатурные работы",
    103: "Плиточные работы",
    104: "Сантехника",
    105: "Электрика",
    106: "Поклейка обоев и малярные работы",
}
NAME_TO_ID = {name: mc for mc, name in CATEGORIES.items()}
TARGET_IDS: tuple[int, ...] = (102, 103, 104, 105, 106)
SOURCE_MC = 101  # исходная микрокатегория для всех объявлений публичных наборов


@dataclass
class Example:
    id: str
    title: str
    description: str
    labels: set[int] | None  # None — эталона нет (проверочный набор)
    mc_id: int = SOURCE_MC


def load_train(path: Path = TRAIN_PATH) -> list[Example]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            labels = {x["mcId"] for x in r["found_microcategories"]}
            out.append(Example(str(r["item_id"]), r.get("title") or "", r["description"], labels))
    return out


def load_parquet(path: Path = TEST_PATH) -> list[Example]:
    """Формат публичного теста: title, description, categories (названия). Без categories — эталона нет."""
    df = pd.read_parquet(path)
    out = []
    for i, r in df.iterrows():
        labels = {NAME_TO_ID[c] for c in r["categories"]} if "categories" in df.columns else None
        mc = int(r["mcId"]) if "mcId" in df.columns else SOURCE_MC
        rid = str(r["item_id"]) if "item_id" in df.columns else str(i)
        out.append(Example(rid, r.get("title") or "", r["description"], labels, mc))
    return out


def load(name_or_path: str) -> list[Example]:
    if name_or_path == "train":
        return load_train()
    if name_or_path == "test":
        return load_parquet()
    p = Path(name_or_path)
    return load_train(p) if p.suffix == ".jsonl" else load_parquet(p)
