"""Совместимый вход для train/eval/predict: данные отдаёт пайплайн datapipe.

Example — это datapipe.Record (те же поля id, title, description, labels, mc_id + нормализованный
text, group_id, fold, segments и т.д.). Подготовка: uv run python src/prepare_data.py
"""

from datapipe import CATEGORIES, NAME_TO_ID, SOURCE_MC, TARGET_IDS
from datapipe import Record as Example
from datapipe import load as _load
from datapipe.pipeline import ROOT, SOURCES

TRAIN_PATH = SOURCES["train"]
TEST_PATH = SOURCES["test"]

__all__ = ["CATEGORIES", "NAME_TO_ID", "ROOT", "SOURCE_MC", "TARGET_IDS", "TEST_PATH", "TRAIN_PATH", "Example", "load"]


def load(name_or_path: str) -> list[Example]:
    """train / test — обработанные наборы (кэш в ml/data/processed); путь — обработка на лету."""
    return _load(name_or_path)
