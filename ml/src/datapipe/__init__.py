"""Пайплайн подготовки данных.

    from datapipe import load
    train = load("train")   # нормализовано, без дублей и утечек, с фолдами
    test = load("test")     # нормализовано, дубли и противоречия размечены, строки не удалены

Этапы: readers (чтение любого формата + проверка) → text (нормализация, сегменты, статистика)
→ dedup (дубли, противоречия, утечки) → split (фолды) → store (parquet) + report (отчёт).
"""

from datapipe.pipeline import Options, build, load
from datapipe.schema import CATEGORIES, NAME_TO_ID, SOURCE_MC, TARGET_IDS, Record, Segment

__all__ = ["CATEGORIES", "NAME_TO_ID", "SOURCE_MC", "TARGET_IDS", "Options", "Record", "Segment", "build", "load"]
