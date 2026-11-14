"""Почти-дубли: один шаблон объявления с мелкими правками (город, телефон, пара фраз).

Сходство — косинус TF-IDF по символьным n-граммам; кластеры — связные компоненты графа
«сходство ≥ порога». Считается по уникальным текстам (по одному на группу точных дублей).
Зачем: (1) фолды режутся по кластерам, иначе шаблон попадает и в обучение, и в проверку;
(2) из train убираются почти-копии текстов test; (3) видны шаблоны с разными метками.
"""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

from datapipe.schema import Record

BLOCK = 500


def _reps(records: list[Record]) -> list[Record]:
    seen: dict[str, Record] = {}
    for r in records:
        seen.setdefault(r.group_id, r)
    return list(seen.values())


def fit_vectorizer(sets: list[list[Record]]) -> TfidfVectorizer:
    texts = [r.text_norm.lower() for rs in sets for r in _reps(rs)]
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True).fit(texts)


def assign_clusters(records: list[Record], vec: TfidfVectorizer, thr: float) -> None:
    reps = _reps(records)
    x = vec.transform([r.text_norm.lower() for r in reps])
    rows: list[int] = []
    cols: list[int] = []
    for s in range(0, x.shape[0], BLOCK):
        i, j = np.where((x[s : s + BLOCK] @ x.T).toarray() >= thr)
        rows += (i + s).tolist()
        cols += j.tolist()
    n = len(reps)
    _, comp = connected_components(csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)), directed=False)
    name: dict[int, str] = {}
    size: dict[int, int] = {}
    for r, c in zip(reps, comp, strict=True):
        name[c] = min(name.get(c, r.group_id), r.group_id)  # стабильное имя кластера
        size[c] = size.get(c, 0) + 1
    by_group = {r.group_id: (f"c{name[c]}", size[c]) for r, c in zip(reps, comp, strict=True)}
    for r in records:
        r.cluster_id, r.cluster_size = by_group[r.group_id]


def mark_near_overlap(records: list[Record], others: dict[str, list[Record]], vec: TfidfVectorizer, thr: float) -> None:
    """Помечает записи, у которых в другом наборе есть почти-копия: in_other_set = "<набор>~"."""
    reps = [r for r in _reps(records) if not r.in_other_set]
    if not reps:
        return
    x = vec.transform([r.text_norm.lower() for r in reps])
    hit: dict[str, str] = {}
    for other_name, rs in others.items():
        o = vec.transform([r.text_norm.lower() for r in _reps(rs)])
        for s in range(0, x.shape[0], BLOCK):
            best = (x[s : s + BLOCK] @ o.T).toarray().max(axis=1)
            for k in np.where(best >= thr)[0]:
                hit.setdefault(reps[s + k].group_id, f"{other_name}~")
    for r in records:
        if not r.in_other_set and r.group_id in hit:
            r.in_other_set = hit[r.group_id]
