"""Сборка наборов: чтение → проверка → нормализация → дубли/утечки → (train) дедуп и фолды → parquet + отчёт.

    uv run python src/prepare_data.py                      # train + test → ml/data/processed/
    uv run python src/prepare_data.py --add check=path.jsonl   # + проверочный набор второго дня

Принципы:
- test никогда не фильтруется: метрика считается на нём как есть; дубли/противоречия только размечаются;
- из train по умолчанию убираются тексты, совпадающие с test (иначе оценка на test завышена),
  и схлопываются дубли; для финальной модели перед днём 2 можно собрать train с --keep-overlap;
- результат детерминирован (seed), пересобирается автоматически при смене версии/параметров/исходников.
"""

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from datapipe import dedup as dd
from datapipe import split, store, text
from datapipe.readers import read_records
from datapipe.report import build_report
from datapipe.schema import Record

VERSION = "1.0"
ML_ROOT = Path(__file__).resolve().parents[2]
ROOT = ML_ROOT.parent
PROCESSED = ML_ROOT / "data" / "processed"
SOURCES: dict[str, Path] = {
    "train": ROOT / "public-train-annotated.jsonl",
    "test": ROOT / "public-test-dataset.parquet",
}
TRAIN_SETS = {"train"}  # наборы, к которым применяются дедуп, удаление утечек и фолды


@dataclass
class Options:
    drop_overlap: bool = True  # убрать из train тексты, которые есть в test
    dedup_train: bool = True
    n_folds: int = 5
    seed: int = 42
    extra: dict[str, str] = field(default_factory=dict)  # имя → путь дополнительных наборов


def _signature(opts: Options, sources: dict[str, Path]) -> dict:
    return {
        "version": VERSION,
        "options": {k: v for k, v in asdict(opts).items() if k != "extra"},
        "sources": {n: [str(p), p.stat().st_mtime_ns] for n, p in sources.items()},
    }


def build(opts: Options | None = None, verbose: bool = True) -> dict[str, list[Record]]:
    opts = opts or Options()
    sources = {**SOURCES, **{n: Path(p) for n, p in opts.extra.items()}}
    t0 = time.perf_counter()

    raw: dict[str, list[Record]] = {}
    for name, path in sources.items():
        records = [text.clean(r) for r in read_records(path, name)]
        dd.assign_groups(records)
        raw[name] = records

    for name, records in raw.items():
        dd.mark_overlap(records, {n: rs for n, rs in raw.items() if n != name})

    final: dict[str, list[Record]] = {}
    for name, records in raw.items():
        out = records
        if name in TRAIN_SETS:
            if opts.drop_overlap:
                out = [r for r in out if not r.in_other_set]
            if opts.dedup_train:
                out = dd.dedup(out)
            split.assign_folds(out, opts.n_folds, opts.seed)
        final[name] = out

    meta = _signature(opts, sources)
    for name, records in final.items():
        store.save(records, PROCESSED / f"{name}.parquet", {**meta, "n": len(records)})
    report = build_report({n: (raw[n], final[n]) for n in raw}, meta)
    (PROCESSED / "report.md").write_text(report, encoding="utf-8")
    if verbose:
        sizes = ", ".join(f"{n}: {len(raw[n])}→{len(final[n])}" for n in raw)
        print(f"datapipe v{VERSION}: {sizes} за {time.perf_counter() - t0:.1f} с → {PROCESSED}")
    return final


def load(name: str, opts: Options | None = None) -> list[Record]:
    """Обработанный набор по имени (train/test/…); пересобирает при устаревании.
    Путь к файлу — обрабатывается на лету (без дедупа и фолдов), с разметкой утечек относительно train."""
    if name in SOURCES or (opts and name in opts.extra):
        path = PROCESSED / f"{name}.parquet"
        meta = store.read_meta(path)
        fresh = path.exists() and meta.get("version") == VERSION
        if fresh:  # исходники не менялись
            fresh = all(Path(p).exists() and Path(p).stat().st_mtime_ns == m for p, m in meta["sources"].values())
        if fresh and opts is not None:  # явно заданы параметры — они должны совпасть
            fresh = meta["options"] == _signature(opts, SOURCES)["options"] and name in meta["sources"]
        if not fresh:
            if opts is None and meta.get("options"):  # пересобрать с теми же параметрами, что и раньше
                opts = Options(**meta["options"], extra={n: p for n, (p, _) in meta["sources"].items()
                                                          if n not in SOURCES})  # fmt: skip
            return build(opts)[name]
        return store.load(path)
    p = Path(name)
    records = [text.clean(r) for r in read_records(p, p.stem)]
    dd.assign_groups(records)
    dd.mark_overlap(records, {"train": load("train")})
    return records
