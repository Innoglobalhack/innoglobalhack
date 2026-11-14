"""Выгрузка обработанных наборов для обучения — плоские файлы, которые читаются без нашего кода.

ml/data/export/<набор>.parquet и .jsonl, колонки:
  id, title, description — как в исходнике;
  text                   — вход модели: нормализованные заголовок + описание;
  mc_id                  — исходная микрокатегория;
  labels                 — эталон, список mcId (102–106); y_102 … y_106 — он же в виде 0/1;
  fold                   — фолд кросс-валидации (почти-дубли всегда в одном фолде), -1 для test;
  cluster_id, cluster_size — шаблон объявления и число его вариантов;
  weight                 — 1 / cluster_size: вес записи, чтобы растиражированный шаблон не перевешивал;
  suspect                — сомнительные метки ("-102" вероятно лишняя, "+104" вероятно пропущена);
  labels_consensus       — (test) эталон по большинству среди копий текста;
  label_conflict         — (test) у копий этого текста разные эталоны;
  item_id, found_microcategories — эталон в исходном формате организаторов: [{"mcId": 102, "label": "..."}];
  categories             — (test) эталон в исходном формате public test: список названий.

ml/data/export/original_format/ — те же строки строго в схеме исходных файлов (для кода, который
читает файлы организаторов): train.jsonl — item_id, title, description, found_microcategories;
test.parquet — title, description, categories. Описание — исходное, без нормализации.
"""

from pathlib import Path

import pandas as pd

from datapipe.schema import CATEGORIES, TARGET_IDS, Record

EXPORT = Path(__file__).resolve().parents[2] / "data" / "export"


def found_microcategories(labels: set[int] | None) -> list[dict] | None:
    """Эталон в формате train организаторов."""
    return None if labels is None else [{"mcId": mc, "label": CATEGORIES[mc]} for mc in sorted(labels)]


def category_names(labels: set[int] | None) -> list[str] | None:
    """Эталон в формате public test организаторов."""
    return None if labels is None else [CATEGORIES[mc] for mc in sorted(labels)]


def to_frame(records: list[Record]) -> pd.DataFrame:
    rows = []
    for r in records:
        row = {
            "id": r.id,
            "title": r.title,
            "description": r.description,
            "text": r.text,
            "mc_id": r.mc_id,
            "labels": None if r.labels is None else sorted(r.labels),
            **{f"y_{mc}": int(mc in r.labels) for mc in TARGET_IDS if r.labels is not None},
            "fold": r.fold,
            "cluster_id": r.cluster_id,
            "cluster_size": r.cluster_size,
            "weight": round(1 / max(r.cluster_size, 1), 4),
            "suspect": r.suspect,
            "label_conflict": r.label_conflict,
            "labels_consensus": None if r.labels_consensus is None else sorted(r.labels_consensus),
            "item_id": r.id,
            "found_microcategories": found_microcategories(r.labels),
            "categories": category_names(r.labels),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def export(final: dict[str, list[Record]], out_dir: Path = EXPORT) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, records in final.items():
        df = to_frame(records)
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
        df.to_json(out_dir / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)
        print(f"export: {name} — {len(df)} записей → {out_dir / name}.parquet / .jsonl")
    export_original_format(final, out_dir / "original_format")


def export_original_format(final: dict[str, list[Record]], out_dir: Path) -> None:
    """Очищенные наборы в точной схеме исходных файлов организаторов."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, records in final.items():
        if name == "test":
            df = pd.DataFrame([{"title": r.title, "description": r.description, "categories": category_names(r.labels)}
                               for r in records])  # fmt: skip
            df.to_parquet(out_dir / "test.parquet", index=False)
            path = out_dir / "test.parquet"
        else:
            df = pd.DataFrame([{"item_id": r.id, "title": r.title, "description": r.description,
                                "found_microcategories": found_microcategories(r.labels)} for r in records])  # fmt: skip
            path = out_dir / f"{name}.jsonl"
            df.to_json(path, orient="records", lines=True, force_ascii=False)
        print(f"export: {name} в исходном формате — {len(df)} записей → {path}")
