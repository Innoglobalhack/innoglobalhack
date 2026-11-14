"""Перебор способов получить вектор объявления из энкодера (+ логрег).

Энкодер прогоняется один раз: для каждого куска текста сохраняются два вектора — [CLS] и среднее по
токенам. Дальше без пересчёта перебираются:
  пулинг внутри куска:   cls | mean
  агрегация по кускам:   mean | max | mean+max (конкатенация)
  C логрега:             1 | 10 | 100

uv run python src/emb_sweep.py --encoder tiny2
"""

import argparse
import itertools
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from transformers import AutoModel, AutoTokenizer

from data import load
from metrics import report, to_matrix
from models import ARTIFACTS, CHUNK_CHARS, ENCODERS, chunk_text, to_sets


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


@torch.no_grad()
def encode_chunks(texts: list[str], encoder: str, batch: int = 64) -> dict[str, np.ndarray]:
    name, prefix = ENCODERS[encoder]
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to(device()).eval()
    chunks, owner = [], []
    for i, t in enumerate(texts):
        for c in chunk_text(t):
            chunks.append(prefix + c)
            owner.append(i)
    cls_out, mean_out = [], []
    t0 = time.perf_counter()
    for s in range(0, len(chunks), batch):
        enc = tok(chunks[s : s + batch], padding=True, truncation=True, max_length=512, return_tensors="pt").to(
            device()
        )
        h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        cls_out.append(h[:, 0].float().cpu().numpy())
        mean_out.append(((h * m).sum(1) / m.sum(1)).float().cpu().numpy())
        if (s // batch) % 50 == 0:
            print(f"  {s + batch}/{len(chunks)} кусков, {time.perf_counter() - t0:.0f} с", flush=True)
    return {"cls": np.concatenate(cls_out), "mean": np.concatenate(mean_out), "owner": np.array(owner)}


def chunk_cache(examples, encoder: str, tag: str) -> dict[str, np.ndarray]:
    path = ARTIFACTS / "emb_cache" / f"chunks_{encoder}_{CHUNK_CHARS}_{tag}.npz"
    if path.exists():
        return dict(np.load(path))
    print(f"кодирую {tag} ({len(examples)} объявлений)…")
    out = encode_chunks([f"{e.title}\n{e.description}" for e in examples], encoder)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    return out


def l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def doc_vectors(cache: dict, pooling: str, agg: str, n_docs: int) -> np.ndarray:
    v, owner = l2(cache[pooling]), cache["owner"]
    order = np.argsort(owner, kind="stable")
    v, owner = v[order], owner[order]
    starts = np.searchsorted(owner, np.arange(n_docs))
    mean = l2(np.add.reduceat(v, starts) / np.diff(np.append(starts, len(owner)))[:, None])
    mx = l2(np.maximum.reduceat(v, starts))
    return {"mean": mean, "max": mx, "mean+max": np.hstack([mean, mx])}[agg]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="tiny2", choices=sorted(ENCODERS))
    args = ap.parse_args()

    train, test = load("train"), load("test")
    c_tr, c_te = chunk_cache(train, args.encoder, "train"), chunk_cache(test, args.encoder, "test")
    y_tr = to_matrix([e.labels for e in train])
    gold = [e.labels for e in test]

    rows = []
    for pooling, agg, c in itertools.product(["cls", "mean"], ["mean", "max", "mean+max"], [1.0, 10.0, 100.0]):
        x_tr = doc_vectors(c_tr, pooling, agg, len(train))
        x_te = doc_vectors(c_te, pooling, agg, len(test))
        clf = OneVsRestClassifier(LogisticRegression(C=c, max_iter=5000), n_jobs=-1).fit(x_tr, y_tr)
        r = report(gold, to_sets(clf.predict_proba(x_te), test))
        rows.append((r["micro_f1"], r["micro_p"], r["micro_r"], pooling, agg, c, x_tr.shape[1]))
        print(
            f"{pooling:4} {agg:8} C={c:<5} dim={x_tr.shape[1]:<4} F1 {r['micro_f1']:.4f}  P {r['micro_p']:.3f}  R {r['micro_r']:.3f}",
            flush=True,
        )

    best = max(rows)
    print(f"\nлучший: pooling={best[3]} agg={best[4]} C={best[5]}  F1 {best[0]:.4f} (правила 0.8195)")


if __name__ == "__main__":
    main()
