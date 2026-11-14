"""Сборка наборов: чтение → проверка → нормализация → дубли/утечки → (train) дедуп и фолды → parquet + отчёт.

    uv run python src/prepare_data.py                      # train + test → ml/data/processed/
    uv run python src/prepare_data.py --add check=path.jsonl   # + проверочный набор второго дня

Принципы:
- test никогда не фильтруется: метрика считается на нём как есть; дубли/противоречия только размечаются;
- из train по умолчанию убираются тексты, совпадающие с test (иначе оценка на test завышена),
  и схлопываются дубли; для финальной модели перед днём 2 можно собрать train с --keep-overlap;
- результат детерминирован (seed), пересобирается автоматически при смене версии/параметров/исходников.
"""

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from datapipe import dedup as dd
from datapipe import near, noise, split, store, text
from datapipe.readers import read_records
from datapipe.report import build_report
from datapipe.schema import Record

VERSION = "1.2"
ML_ROOT = Path(__file__).resolve().parents[2]
ROOT = ML_ROOT.parent
PROCESSED = ML_ROOT / "data" / "processed"
OVERRIDES = ML_ROOT / "relabel" / "overrides.jsonl"  # результат relabel.py: {"id", "labels"}
DATA_DIRS = (ROOT / "data", ROOT)  # исходники организаторов: сейчас в data/, раньше лежали в корне


def _find(name: str) -> Path:
    """Первый существующий путь из DATA_DIRS (если файла нет нигде — путь в data/, ошибка будет понятной)."""
    return next((d / name for d in DATA_DIRS if (d / name).exists()), DATA_DIRS[0] / name)


SOURCES: dict[str, Path] = {
    "train": _find("public-train-annotated.jsonl"),
    "test": _find("public-test-dataset.parquet"),
}
TRAIN_SETS = {"train"}  # наборы, к которым применяются дедуп, удаление утечек, фолды и поиск шума


@dataclass
class Options:
    drop_overlap: bool = True  # убрать из train тексты, которые есть в test (точно или почти)
    dedup_train: bool = True  # схлопнуть точные дубли
    n_folds: int = 5
    seed: int = 42
    near_thr: float = 0.9  # порог сходства почти-дублей; 0 — не искать
    dedup_near: bool = False  # оставить по одному тексту на кластер почти-дублей
    suspects: str = "flag"  # сомнительные метки: off | flag (пометить) | drop (убрать записи) | fix (исправить метки)
    use_overrides: bool = True  # применить переразметку из ml/relabel/overrides.jsonl
    extra: dict[str, str] = field(default_factory=dict)  # имя → путь дополнительных наборов


def _signature(opts: Options, sources: dict[str, Path]) -> dict:
    files = {**sources, **({"overrides": OVERRIDES} if OVERRIDES.exists() else {})}
    return {
        "version": VERSION,
        "options": {k: v for k, v in asdict(opts).items() if k != "extra"},
        "sources": {n: [str(p), p.stat().st_mtime_ns] for n, p in files.items()},
    }


def _apply_overrides(records: list[Record]) -> None:
    if not OVERRIDES.exists():
        return
    fixed = {}
    for line in OVERRIDES.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            fixed[str(d["id"])] = {int(x) for x in d["labels"]}
    for r in records:
        if r.id in fixed:
            r.labels, r.relabeled = fixed[r.id] - {r.mc_id}, True


def _fix(r: Record) -> None:
    for s in r.suspect:
        (r.labels.add if s[0] == "+" else r.labels.discard)(int(s[1:]))


def process(opts: Options | None = None) -> tuple[dict[str, list[Record]], dict[str, list[Record]]]:
    """Все этапы без записи на диск. Возвращает (raw, final): raw — все записи с разметкой
    (дубли, утечки, кластеры), final — то, что идёт в обучение/оценку."""
    opts = opts or Options()
    sources = {**SOURCES, **{n: Path(p) for n, p in opts.extra.items()}}

    raw: dict[str, list[Record]] = {}
    for name, path in sources.items():
        records = [text.clean(r) for r in read_records(path, name)]
        if name in TRAIN_SETS and opts.use_overrides:
            _apply_overrides(records)
        dd.assign_groups(records)
        raw[name] = records

    for name, records in raw.items():
        dd.mark_overlap(records, {n: rs for n, rs in raw.items() if n != name})
    if opts.near_thr > 0:
        vec = near.fit_vectorizer(list(raw.values()))
        for name, records in raw.items():
            near.assign_clusters(records, vec, opts.near_thr)
            near.mark_near_overlap(records, {n: rs for n, rs in raw.items() if n != name}, vec, opts.near_thr)
    else:
        for records in raw.values():
            for r in records:
                r.cluster_id = r.group_id

    final: dict[str, list[Record]] = {}
    for name, records in raw.items():
        out = records
        if name in TRAIN_SETS:
            if opts.drop_overlap:
                out = [r for r in out if not r.in_other_set]
            if opts.dedup_train:
                out = dd.dedup(out)
            if opts.dedup_near:
                out = dd.dedup(out, key="cluster_id")
            split.assign_folds(out, opts.n_folds, opts.seed)
            if opts.suspects != "off":
                noise.flag_suspects(out)
                if opts.suspects == "drop":
                    out = [r for r in out if not r.suspect]
                elif opts.suspects == "fix":
                    for r in out:
                        _fix(r)
        elif records and records[0].labels is not None:
            noise.assign_consensus(records)
        final[name] = out
    return raw, final


def build(opts: Options | None = None, verbose: bool = True) -> dict[str, list[Record]]:
    opts = opts or Options()
    sources = {**SOURCES, **{n: Path(p) for n, p in opts.extra.items()}}
    t0 = time.perf_counter()
    raw, final = process(opts)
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
            fresh = fresh and ("overrides" in meta["sources"]) == OVERRIDES.exists()
        if fresh and opts is not None:  # явно заданы параметры — они должны совпасть
            fresh = meta["options"] == _signature(opts, SOURCES)["options"] and name in meta["sources"]
        if not fresh:
            if opts is None and meta.get("options"):  # пересобрать с теми же параметрами, что и раньше
                opts = Options(**meta["options"], extra={n: p for n, (p, _) in meta["sources"].items()
                                                          if n not in SOURCES and n != "overrides"})  # fmt: skip
            return build(opts)[name]
        return store.load(path)
    p = Path(name)
    records = [text.clean(r) for r in read_records(p, p.stem)]
    dd.assign_groups(records)
    dd.mark_overlap(records, {"train": load("train")})
    return records
