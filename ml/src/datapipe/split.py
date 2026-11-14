"""Фолды для кросс-валидации: дубли не разъезжаются по разным фолдам, распределение
наборов меток примерно одинаковое. Позволяет подбирать пороги/модели на train, а public test
оставить для финальной проверки, а не для подгонки."""

import warnings

from sklearn.model_selection import StratifiedGroupKFold

from datapipe.schema import TARGET_IDS, Record


def label_code(r: Record) -> int:
    """Набор меток как битовая маска (0..31) — класс для стратификации."""
    return sum(1 << i for i, mc in enumerate(TARGET_IDS) if r.labels and mc in r.labels)


def assign_folds(records: list[Record], n_folds: int = 5, seed: int = 42) -> None:
    if not records or records[0].labels is None:
        return
    y = [label_code(r) for r in records]
    groups = [r.cluster_id or r.group_id for r in records]  # почти-дубли — в одном фолде
    skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    with warnings.catch_warnings():  # редкие наборы меток (<n_folds записей) — ожидаемо
        warnings.simplefilter("ignore", UserWarning)
        folds = list(skf.split(records, y, groups))
    for fold, (_, idx) in enumerate(folds):
        for i in idx:
            records[i].fold = fold
