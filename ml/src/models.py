"""Классификаторы. Общий интерфейс: fit(examples), predict_proba(examples) -> [n, 5] по TARGET_IDS, save/load."""

import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, make_pipeline

from data import ROOT, TARGET_IDS, Example
from metrics import to_matrix


def text_of(e: Example) -> str:
    return f"{e.title}\n{e.description}".lower().replace("ё", "е")


class TfidfModel:
    name = "tfidf"

    def __init__(self, c: float = 4.0):
        features = FeatureUnion(
            [
                ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True)),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=300_000, sublinear_tf=True
                    ),
                ),
            ]
        )
        clf = OneVsRestClassifier(LogisticRegression(C=c, max_iter=2000), n_jobs=-1)
        self.pipe = make_pipeline(features, clf)

    def fit(self, examples: list[Example]) -> "TfidfModel":
        self.pipe.fit([text_of(e) for e in examples], to_matrix([e.labels for e in examples]))
        return self

    def predict_proba(self, examples: list[Example]) -> np.ndarray:
        return self.pipe.predict_proba([text_of(e) for e in examples])


class RulesModel:
    """Текущие правила бэкенда как базовая линия (вероятности 0/1)."""

    name = "rules"

    def __init__(self):
        sys.path.insert(0, str(ROOT / "backend"))
        from app.pipeline.rules import classify

        self._classify = classify

    def fit(self, examples):
        return self

    def predict_proba(self, examples: list[Example]) -> np.ndarray:
        return np.array(
            [[float(mc in self._classify(e.description, e.mc_id).detections) for mc in TARGET_IDS] for e in examples]
        )


ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"

# Энкодеры: имя HF-модели и префикс для текстов (e5 требует "passage: ")
ENCODERS: dict[str, tuple[str, str]] = {
    "tiny2": ("cointegrated/rubert-tiny2", ""),
    "e5": ("intfloat/multilingual-e5-base", "passage: "),
    "bge-m3": ("BAAI/bge-m3", ""),
    "user-base": ("deepvk/USER-base", ""),
    "rumodernbert": ("deepvk/RuModernBERT-base", ""),
}
CHUNK_CHARS = 1000


def chunk_text(text: str, size: int = CHUNK_CHARS) -> list[str]:
    """Режет текст по строкам на куски ≤ size символов (длинная строка режется жёстко)."""
    chunks, cur = [], ""
    for line in text.splitlines():
        line = line.strip()
        while len(line) > size:
            chunks.append(line[:size])
            line = line[size:]
        if not line:
            continue
        if cur and len(cur) + len(line) + 1 > size:
            chunks.append(cur)
            cur = ""
        cur = f"{cur}\n{line}" if cur else line
    if cur:
        chunks.append(cur)
    return chunks or [text[:size]]


class EmbedModel:
    """Эмбеддинги энкодера (среднее по кускам текста) + логрег по каждому классу."""

    def __init__(self, encoder: str = "tiny2", c: float = 10.0):
        self.encoder = encoder
        self.name = f"emb-{encoder}"
        self.clf = OneVsRestClassifier(LogisticRegression(C=c, max_iter=5000), n_jobs=-1)
        self._st = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_st"] = None  # энкодер не сохраняем, грузится по имени
        return state

    def _model(self):
        if self._st is None:
            import torch
            from sentence_transformers import SentenceTransformer

            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            self._st = SentenceTransformer(ENCODERS[self.encoder][0], device=device)
            self._st.max_seq_length = min(self._st.max_seq_length or 512, 512)
        return self._st

    def embed(self, examples: list[Example]) -> np.ndarray:
        import hashlib

        texts = [f"{e.title}\n{e.description}" for e in examples]
        key = hashlib.sha1("\0".join(texts).encode()).hexdigest()[:12]
        cache = ARTIFACTS / "emb_cache" / f"{self.encoder}_{CHUNK_CHARS}_{key}.npy"
        if cache.exists():
            return np.load(cache)
        prefix = ENCODERS[self.encoder][1]
        chunks, owner = [], []
        for i, t in enumerate(texts):
            for c in chunk_text(t):
                chunks.append(prefix + c)
                owner.append(i)
        vecs = self._model().encode(chunks, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
        owner = np.array(owner)
        doc = np.stack([vecs[owner == i].mean(axis=0) for i in range(len(texts))])
        doc /= np.linalg.norm(doc, axis=1, keepdims=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, doc)
        return doc

    def fit(self, examples: list[Example]) -> "EmbedModel":
        self.clf.fit(self.embed(examples), to_matrix([e.labels for e in examples]))
        return self

    def predict_proba(self, examples: list[Example]) -> np.ndarray:
        return self.clf.predict_proba(self.embed(examples))


MODELS = {
    "tfidf": TfidfModel,
    "rules": RulesModel,
    **{f"emb-{k}": (lambda k=k: EmbedModel(k)) for k in ENCODERS},
}


def save(model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load(name_or_path: str):
    if name_or_path == "rules":
        return RulesModel()
    p = Path(name_or_path)
    return joblib.load(p if p.suffix else ARTIFACTS / f"{name_or_path}.joblib")


def to_sets(proba: np.ndarray, examples: list[Example], threshold: float = 0.5) -> list[set[int]]:
    """Порог → множества mcId; исходная микрокатегория из ответа исключается."""
    return [
        {mc for j, mc in enumerate(TARGET_IDS) if row[j] >= threshold and mc != e.mc_id}
        for row, e in zip(proba, examples, strict=True)
    ]
