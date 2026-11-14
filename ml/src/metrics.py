"""micro-F1 ровно по регламенту: бинарные матрицы объявления × (102..106), sklearn f1_score(average="micro")."""

import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support

from data import TARGET_IDS


def to_matrix(sets: list[set[int]]) -> np.ndarray:
    return np.array([[int(mc in s) for mc in TARGET_IDS] for s in sets], dtype=int)


def report(gold: list[set[int]], pred: list[set[int]]) -> dict:
    y, p = to_matrix(gold), to_matrix(pred)
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, average=None, zero_division=0)
    mp, mr, _, _ = precision_recall_fscore_support(y, p, average="micro", zero_division=0)
    return {
        "micro_f1": float(f1_score(y, p, average="micro", zero_division=0)),
        "micro_p": float(mp),
        "micro_r": float(mr),
        "per_class": {
            mc: {"p": float(pr[i]), "r": float(rc[i]), "f1": float(f1[i]), "n": int(sup[i])}
            for i, mc in enumerate(TARGET_IDS)
        },
    }


def format_report(r: dict) -> str:
    lines = [
        f"micro-F1 {r['micro_f1']:.4f}  P {r['micro_p']:.3f}  R {r['micro_r']:.3f}",
        "mcId    P      R      F1     n",
    ]
    for mc, m in r["per_class"].items():
        lines.append(f"{mc}   {m['p']:.3f}  {m['r']:.3f}  {m['f1']:.3f}  {m['n']}")
    return "\n".join(lines)
