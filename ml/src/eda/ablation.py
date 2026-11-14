"""Влияние каждого решения по данным на метрику: одна и та же модель (TF-IDF + логрег, порог 0.5)
обучается на вариантах train и оценивается на public test тремя способами:
  official  — эталон как есть;
  consensus — эталон, согласованный по большинству среди копий одного текста;
  unseen    — только тексты test, у которых нет ни точной, ни почти-копии в исходном train
              (честная оценка обобщения: её нельзя поднять запоминанием).
"""

from datapipe import Options
from datapipe.pipeline import process
from metrics import report
from models import TfidfModel, to_sets

BASE = {"drop_overlap": False, "dedup_train": False, "near_thr": 0.0, "suspects": "off", "use_overrides": False}
STEPS: list[tuple[str, str, dict]] = [
    ("Исходный train", "10 000 записей как выдали", {}),
    ("+ удаление точных дублей", "один экземпляр каждого текста", {"dedup_train": True}),
    ("+ удаление текстов, совпадающих с test", "точные совпадения", {"dedup_train": True, "drop_overlap": True}),
    (
        "+ удаление почти-копий текстов test",
        "сходство ≥ 0.9; фолды по шаблонам",
        {"dedup_train": True, "drop_overlap": True, "near_thr": 0.9},
    ),  # fmt: skip
    (
        "+ исправление сомнительных меток",
        "автоматически, по двум сигналам",
        {"dedup_train": True, "drop_overlap": True, "near_thr": 0.9, "suspects": "fix"},
    ),  # fmt: skip
    (
        "вариант: удалить записи с сомнительными метками",
        "вместо исправления",
        {"dedup_train": True, "drop_overlap": True, "near_thr": 0.9, "suspects": "drop"},
    ),  # fmt: skip
    (
        "вариант: один текст на шаблон",
        "жёсткая дедупликация почти-дублей",
        {"dedup_train": True, "drop_overlap": True, "near_thr": 0.9, "dedup_near": True},
    ),  # fmt: skip
]


def run(verbose: bool = True) -> list[dict]:
    rows = []
    unseen_ids: set[str] | None = None
    for name, note, override in STEPS:
        opts = Options(**{**BASE, **override})
        raw, final = process(opts)
        train, test = final["train"], final["test"]
        if unseen_ids is None:  # фиксируем один раз по полной разметке утечек
            full_raw, _ = process(Options(**{**BASE, "near_thr": 0.9}))
            unseen_ids = {r.id for r in full_raw["test"] if not r.in_other_set}
        pred = to_sets(TfidfModel().fit(train).predict_proba(test), test, 0.5)
        idx = [i for i, r in enumerate(test) if r.id in unseen_ids]
        row = {
            "name": name,
            "note": note,
            "n_train": len(train),
            "official": report([r.labels for r in test], pred)["micro_f1"],
            "consensus": report([r.labels_consensus for r in test], pred)["micro_f1"],
            "unseen": report([test[i].labels for i in idx], [pred[i] for i in idx])["micro_f1"],
            "n_unseen": len(idx),
        }
        rows.append(row)
        if verbose:
            print(f"{name:52s} n={row['n_train']:5d}  F1 {row['official']:.3f}  согл. {row['consensus']:.3f}  "
                  f"новые {row['unseen']:.3f}")  # fmt: skip
    return rows
