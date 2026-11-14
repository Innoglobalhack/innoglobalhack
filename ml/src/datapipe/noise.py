"""Сомнительные метки и согласованный эталон.

train размечен автоматически (LLM + правила), поэтому часть меток ошибочна. Метка считается
сомнительной, только если с ней не согласны ОБА независимых сигнала:
  - словарь: есть ли в тексте хоть одно упоминание услуг категории (регулярки бэкенда);
  - модель: вероятность от TF-IDF-классификатора, обученного на ДРУГИХ фолдах (out-of-fold).
"-102" — метка стоит, но упоминаний нет и модель её не ждёт (вероятно лишняя);
"+104" — метки нет, но упоминание есть и модель уверена (вероятно пропущена).
Записи не удаляются: только пометка; что с ними делать — решается параметрами и переразметкой.

В test противоречия другие: одинаковый текст с разными эталонами. Для них считается
labels_consensus — метки, которые поставило большинство копий (вторая линейка рядом с официальной).
"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline

from datapipe.schema import TARGET_IDS, Record

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "backend"))
from app.pipeline.rules import COMPILED  # noqa: E402

P_EXTRA = 0.3  # метка есть, модель даёт меньше → кандидат в лишние
P_MISSING = 0.9  # метки нет, модель даёт больше → кандидат в пропущенные


def mentions(r: Record) -> set[int]:
    """Категории, услуги которых названы в тексте (без учёта контекста)."""
    return {mc for mc in TARGET_IDS if COMPILED[mc].search(r.text)}


def oof_proba(records: list[Record]) -> np.ndarray:
    """Вероятности [n, 5] от модели, не видевшей фолд записи."""
    y = np.array([[int(mc in (r.labels or ())) for mc in TARGET_IDS] for r in records])
    texts = [r.text.lower() for r in records]
    folds = np.array([r.fold for r in records])
    out = np.zeros(y.shape)
    for f in sorted(set(folds)):
        tr, va = np.where(folds != f)[0], np.where(folds == f)[0]
        model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            OneVsRestClassifier(LogisticRegression(C=4.0, max_iter=1000), n_jobs=-1),
        )
        model.fit([texts[i] for i in tr], y[tr])
        out[va] = model.predict_proba([texts[i] for i in va])
    return out


def flag_suspects(records: list[Record]) -> None:
    proba = oof_proba(records)
    for r, p in zip(records, proba, strict=True):
        if r.relabeled:
            continue
        found = mentions(r)
        r.suspect = []
        for k, mc in enumerate(TARGET_IDS):
            has = mc in (r.labels or ())
            if has and mc not in found and p[k] < P_EXTRA:
                r.suspect.append(f"-{mc}")
            elif not has and mc in found and p[k] > P_MISSING:
                r.suspect.append(f"+{mc}")


def assign_consensus(records: list[Record]) -> None:
    groups: dict[str, list[Record]] = defaultdict(list)
    for r in records:
        if r.labels is not None:
            groups[r.group_id].append(r)
    for members in groups.values():
        cons = {mc for mc in TARGET_IDS if sum(mc in m.labels for m in members) * 2 > len(members)}
        for m in members:
            m.labels_consensus = set(cons) if m.label_conflict else set(m.labels)


def noise_ceiling(records: list[Record]) -> float:
    """Максимальный micro-F1 для модели, которая одинаковым текстам даёт одинаковый ответ."""
    tp = fp = fn = 0
    for r in records:
        if r.labels is None or r.labels_consensus is None:
            continue
        tp += len(r.labels & r.labels_consensus)
        fp += len(r.labels_consensus - r.labels)
        fn += len(r.labels - r.labels_consensus)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0
