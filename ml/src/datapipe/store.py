"""Сохранение обработанных наборов в parquet и обратная загрузка."""

import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from datapipe.schema import Record, Segment


def save(records: list[Record], path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in records:
        d = asdict(r)
        d["labels"] = None if r.labels is None else sorted(r.labels)
        d["labels_consensus"] = None if r.labels_consensus is None else sorted(r.labels_consensus)
        d["suspect"] = json.dumps(r.suspect)
        d["segments"] = json.dumps([[s.start, s.end, s.kind] for s in r.segments])
        d["issues"] = json.dumps(r.issues, ensure_ascii=False)
        d["stats"] = json.dumps(r.stats)
        rows.append(d)
    pd.DataFrame(rows).to_parquet(path, index=False)
    path.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def load(path: Path) -> list[Record]:
    out = []
    for d in pd.read_parquet(path).to_dict("records"):
        labels = d.pop("labels")
        d["labels"] = None if labels is None else {int(x) for x in labels}
        cons = d.pop("labels_consensus")
        d["labels_consensus"] = None if cons is None else {int(x) for x in cons}
        d["suspect"] = json.loads(d["suspect"])
        d["segments"] = [Segment(*s) for s in json.loads(d["segments"])]
        d["issues"] = json.loads(d["issues"])
        d["stats"] = json.loads(d["stats"])
        out.append(Record(**d))
    return out


def read_meta(path: Path) -> dict:
    p = path.with_suffix(".meta.json")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
