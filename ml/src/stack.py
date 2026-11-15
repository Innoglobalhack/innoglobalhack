"""Надстройка над моделями без LLM: логрег по (объявление, категория) поверх логитов моделей и правил.

Учится на публичном тесте (его критерий разметки отличается от трейна), оценка — повторённый CV по группам
одинаковых текстов, так что цифра честная. Итоговая надстройка — по всему тесту, для набора 2-го дня.

uv run python src/stack.py --proba artifacts/ft-tiny2-lora16/proba_test_model.npy [--proba ...]
"""

import argparse
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from data import load
from metrics import to_matrix
from models import RulesModel


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def features(probas: list[np.ndarray], rules: np.ndarray, examples, kind: str) -> np.ndarray:
    """Строки (объявление, категория) в порядке ravel(): i*5 + j."""
    n = len(examples)
    cols = []
    for p in probas:
        lg = logit(p)
        cols.append(lg.ravel())
        if kind in ("ctx", "full"):
            # контекст объявления: сколько категорий модель считает уверенными
            cols.append(np.repeat((p >= 0.5).sum(1), 5))
    cols.append(rules.ravel())
    if kind in ("ctx", "full"):
        cols.append(np.repeat(rules.sum(1), 5))
    if kind == "full":
        text = [f"{e.title}\n{e.description}".lower() for e in examples]
        title = [e.title.lower() for e in examples]
        doc = np.array(
            [
                ["под ключ" in t for t in title],
                ["под ключ" in t for t in text],
                [re.search(r"ремонт (квартир|дом|кухн|комнат)|капитальн", t) is not None for t in title],
                [np.log1p(len(t)) for t in text],
            ],
            dtype=float,
        ).T
        cols += [np.repeat(doc[:, k], 5) for k in range(doc.shape[1])]
    onehot = np.tile(np.eye(5), (n, 1))  # своё смещение у каждой категории
    return np.column_stack(cols + [onehot])


def cv(X, y, groups, C, repeats=30, seed=0):
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    n = len(groups)
    out = []
    for _ in range(repeats):
        remap = dict(zip(uniq, rng.permutation(len(uniq)), strict=True))
        g = np.array([remap[x] for x in groups])
        pred = np.zeros(n * 5, dtype=int)
        for tr, te in GroupKFold(5).split(np.zeros(n), groups=g):
            rtr = (tr[:, None] * 5 + np.arange(5)).ravel()
            rte = (te[:, None] * 5 + np.arange(5)).ravel()
            clf = LogisticRegression(C=C, max_iter=2000).fit(X[rtr], y.ravel()[rtr])
            pred[rte] = clf.predict(X[rte])
        out.append(f1_score(y.ravel(), pred, zero_division=0))  # бинарный F1 по всем парам = micro-F1
    return np.array(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proba", action="append", required=True, help="npy вероятностей модели на тесте")
    ap.add_argument("--repeats", type=int, default=30)
    args = ap.parse_args()

    test = load("test")
    y = to_matrix([e.labels for e in test])
    groups = np.array([f"{e.title}\n{e.description}".strip() for e in test])
    probas = [np.load(p) for p in args.proba]
    rules = RulesModel().predict_proba(test).astype(int)

    for p, name in zip(probas, args.proba, strict=True):
        print(f"база {name}: порог 0.5 → micro-F1 {f1_score(y.ravel(), (p >= 0.5).ravel().astype(int)):.4f}")
    print(f"база правила: micro-F1 {f1_score(y.ravel(), rules.ravel()):.4f}\n")
    print("честная оценка (CV по текстам):")
    for kind in ("plain", "ctx", "full"):
        for C in (0.03, 0.1, 0.3, 1.0):
            s = cv(features(probas, rules, test, kind), y, groups, C, args.repeats)
            print(f"  признаки={kind:5s} C={C:<5} F1 {s.mean():.4f} ± {s.std():.4f}")


if __name__ == "__main__":
    main()
