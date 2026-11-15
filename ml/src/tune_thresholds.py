"""Подбор порогов на публичном тесте с честной оценкой (CV по группам одинаковых текстов).

Пороги подбираются на 4/5 уникальных текстов, F1 считается на оставшейся 1/5; повторяется с разными
разбиениями. Итоговые пороги — по всему тесту (для набора 2-го дня).

uv run python src/tune_thresholds.py --model-dir artifacts/ft-tiny2-lora16
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from transformers import AutoTokenizer

from data import load
from finetune import CHUNK, DocClassifier, device, predict
from metrics import format_report, report, to_matrix
from models import ENCODERS

GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)


def f1(y, proba, thr) -> float:
    return f1_score(y, (proba >= thr).astype(int), average="micro", zero_division=0)


def fit_global(y, proba) -> np.ndarray:
    best = max(GRID, key=lambda t: f1(y, proba, t))
    return np.full(proba.shape[1], best)


def fit_per_class(y, proba, passes: int = 3) -> np.ndarray:
    """Покоординатно по micro-F1 (метрика общая, поэтому не независимо по классам)."""
    thr = fit_global(y, proba)
    for _ in range(passes):
        for j in range(proba.shape[1]):
            cands = []
            for t in GRID:
                cand = thr.copy()
                cand[j] = t
                cands.append((f1(y, proba, cand), -abs(t - 0.5), t))  # при равенстве — ближе к 0.5
            thr[j] = max(cands)[2]
    return thr


def cv(y, proba, groups, fit, repeats: int, seed: int = 0) -> np.ndarray:
    """F1 на отложенных фолдах; в каждом повторе фолды собираются в одно предсказание на весь тест."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    scores = []
    for _ in range(repeats):
        remap = dict(zip(uniq, rng.permutation(len(uniq)), strict=True))  # новое разбиение групп
        g = np.array([remap[x] for x in groups])
        pred = np.zeros_like(y)
        for tr, te in GroupKFold(5).split(proba, y, g):
            pred[te] = (proba[te] >= fit(y[tr], proba[tr])).astype(int)
        scores.append(f1_score(y, pred, average="micro", zero_division=0))
    return np.array(scores)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--weights", default="model.pt", help="model.pt или checkpoint.pt")
    ap.add_argument("--repeats", type=int, default=50)
    args = ap.parse_args()

    mdir = Path(args.model_dir)
    cfg = json.loads((mdir / "config.json").read_text())
    test = load("test")
    cache = mdir / f"proba_test_{Path(args.weights).stem}.npy"
    if cache.exists():
        proba = np.load(cache)
    else:
        dev = device()
        CHUNK["chars"] = cfg.get("chunk_chars", 1000)
        # в config.json "encoder" — короткое имя (vars(args) перетирает полное), поэтому через ENCODERS
        name, prefix = ENCODERS.get(cfg["encoder"], (cfg["encoder"], cfg["prefix"]))
        model = DocClassifier(name, cfg["lora"]).to(dev)
        state = torch.load(mdir / args.weights, map_location=dev)
        model.load_state_dict(state.get("model", state))
        tok = AutoTokenizer.from_pretrained(name)
        proba = predict(model, test, tok, prefix, cfg["max_len"], dev)
        np.save(cache, proba)

    y = to_matrix([e.labels for e in test])
    groups = np.array([f"{e.title}\n{e.description}".strip() for e in test])
    print(f"{mdir.name}/{args.weights}: {len(test)} объявлений, {len(np.unique(groups))} уникальных текстов")
    print(f"порог 0.5 (без подбора): micro-F1 {f1(y, proba, 0.5):.4f}\n")

    for name, fit in [("один порог", fit_global), ("порог на класс", fit_per_class)]:
        s = cv(y, proba, groups, fit, args.repeats)
        thr = fit(y, proba)
        print(
            f"== {name}: честная оценка (CV по текстам, {args.repeats}×5 фолдов) "
            f"F1 {s.mean():.4f} ± {s.std():.4f}  [мин {s.min():.4f}, макс {s.max():.4f}]"
        )
        print(f"пороги по всему тесту: {dict(zip((102, 103, 104, 105, 106), thr.tolist(), strict=True))}")
        sets = [{mc for j, mc in enumerate((102, 103, 104, 105, 106)) if row[j] >= thr[j]} for row in proba]
        print("на всём тесте (оптимистично):\n" + format_report(report([e.labels for e in test], sets)) + "\n")


if __name__ == "__main__":
    main()
