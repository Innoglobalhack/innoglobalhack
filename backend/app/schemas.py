"""Схемы API. Обязательная часть — по постановке задачи: вход {description, mcId}, выход {drafts}."""

from typing import Literal

from pydantic import BaseModel, Field

McId = Literal[101, 102, 103, 104, 105, 106]


class ProcessRequest(BaseModel):
    description: str = Field(min_length=1, max_length=20_000)
    mcId: McId
    # Необязательно, вне контракта оценки: модель обучалась на «title + description» и с ним точнее.
    title: str | None = Field(default=None, max_length=500)


class Draft(BaseModel):
    mcId: McId
    title: str | None
    text: str | None


class Evidence(BaseModel):
    """Точная цитата из description, на которой основана категория (для подсветки в интерфейсе)."""

    mcId: McId
    quote: str


class Rejection(BaseModel):
    mcId: McId
    quote: str
    reason: str


class Meta(BaseModel):
    classifier: str
    generator: str
    ms: float


class ProcessResponse(BaseModel):
    drafts: list[Draft]
    # Необязательные поля для интерфейса — не входят в контракт оценки.
    evidence: list[Evidence] = Field(default_factory=list)
    rejected: list[Rejection] = Field(default_factory=list)
    scores: dict[int, float] = Field(default_factory=dict)
    meta: Meta | None = None
