"""Единая схема записи и справочник микрокатегорий."""

from dataclasses import dataclass, field

CATEGORIES: dict[int, str] = {
    101: "Ремонт под ключ",
    102: "Штукатурные работы",
    103: "Плиточные работы",
    104: "Сантехника",
    105: "Электрика",
    106: "Поклейка обоев и малярные работы",
}
ALL_IDS: tuple[int, ...] = tuple(CATEGORIES)
TARGET_IDS: tuple[int, ...] = (102, 103, 104, 105, 106)  # цели публичных наборов (исходная везде 101)
SOURCE_MC = 101
NAME_TO_ID: dict[str, int] = {name.lower().replace("ё", "е"): mc for mc, name in CATEGORIES.items()}


@dataclass
class Segment:
    """Строка/пункт нормализованного текста. kind: line | list_item | kw_list (перечень ключевых слов)."""

    start: int
    end: int
    kind: str


@dataclass
class Record:
    # --- исходные поля ---
    id: str
    title: str
    description: str
    mc_id: int = SOURCE_MC
    labels: set[int] | None = None  # None — эталона нет (проверочный набор)
    source: str = ""  # имя набора: train / test / check ...
    # --- производные (заполняет пайплайн) ---
    title_norm: str = ""
    text_norm: str = ""  # нормализованное описание
    segments: list[Segment] = field(default_factory=list)
    group_id: str = ""  # одинаковый для дублей (по нормализованному тексту)
    group_size: int = 1
    label_conflict: bool = False  # в группе дублей разные эталоны
    in_other_set: str = ""  # текст есть в другом наборе (утечка): "test" — точно, "test~" — почти-дубль
    cluster_id: str = ""  # кластер почти-дублей (один шаблон с мелкими правками)
    cluster_size: int = 1  # уникальных текстов в кластере
    suspect: list[str] = field(default_factory=list)  # сомнительные метки: "-102" лишняя, "+104" пропущена
    relabeled: bool = False  # эталон заменён переразметкой (relabel.py)
    labels_consensus: set[int] | None = None  # эталон по большинству в группе дублей (для test)
    fold: int = -1  # фолд кросс-валидации (только для обучающих наборов)
    issues: list[str] = field(default_factory=list)  # проблемы валидации
    stats: dict[str, int] = field(default_factory=dict)

    @property
    def text(self) -> str:
        """Вход для моделей: нормализованные заголовок + описание."""
        return f"{self.title_norm}\n{self.text_norm}" if self.title_norm else self.text_norm
