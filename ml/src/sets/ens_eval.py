"""Ансамбль по сидам: средние вероятности нескольких артефактов ft-* на срезах v2.

    python src/sets/ens_eval.py <data_dir> <имя>=<art1>,<art2>,... [<имя>=...] > runs/ens_eval.log

Запускать из ml/. Все артефакты должны быть обучены с --data (нормализованный text).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

sys.path.insert(0, "src")
from data import Example  # noqa: E402
from finetune import CHUNK, DocClassifier, predict  # noqa: E402
from metrics import report  # noqa: E402
from models import ENCODERS, to_sets  # noqa: E402

DATA = Path(sys.argv[1])
SLICES = ["val", "test", "test_public_raw", "test_golden"]
dev = "cuda" if torch.cuda.is_available() else "cpu"
sets = {}
for s in SLICES:
    df = pd.read_parquet(DATA / f"{s}.parquet")
    sets[s] = [
        Example(str(r.id), *(r.text.split("\n", 1) + [""])[:2], {int(x) for x in r.labels}, int(r.mc_id))
        for r in df.itertuples()
    ]
    if "disputed" in df:
        sets[s + "_undisp"] = [e for e, d in zip(sets[s], df.disputed, strict=True) if not d]

cache: dict[str, dict[str, np.ndarray]] = {}


def proba(art: str) -> dict[str, np.ndarray]:
    if art not in cache:
        d = Path(art)
        cfg = json.loads((d / "config.json").read_text())
        name = ENCODERS[cfg["encoder"]][0] if cfg["encoder"] in ENCODERS else cfg["encoder"]
        CHUNK["chars"] = cfg.get("chunk_chars", 1000)
        m = DocClassifier(name, cfg["lora"])
        m.load_state_dict(torch.load(d / "model.pt", map_location="cpu"))
        m.to(dev).eval()
        tok = AutoTokenizer.from_pretrained(name)
        cache[art] = {
            s: np.asarray(predict(m, exs, tok, cfg.get("prefix", ""), cfg["max_len"], dev)) for s, exs in sets.items()
        }
        del m
        torch.cuda.empty_cache()
    return cache[art]


def line(name: str, p: dict[str, np.ndarray]) -> None:
    f1 = {s: report([e.labels for e in exs], to_sets(p[s], exs, 0.5))["micro_f1"] for s, exs in sets.items()}
    print(f"{name:40s} " + " | ".join(f"{s} {v:.3f}" for s, v in f1.items()), flush=True)


for spec in sys.argv[2:]:
    name, arts = spec.split("=")
    arts = arts.split(",")
    for a in arts:
        line("  " + Path(a).name, proba(a))
    line(f"АНСАМБЛЬ {name} ({len(arts)})", {s: np.mean([proba(a)[s] for a in arts], axis=0) for s in sets})
