"""Набор v3 = трейн v2 + синтетика synth2.py (ловушки на смысл всего объявления) + подделки под служебный текст.

    uv run python src/sets/build_v3.py            # data/v2 + artifacts/sets/synth2.jsonl → data/v3

val/test копируются из v2 без изменений. Метки новых строк заданы по построению (synth2.py), подделки
(inject) метку не меняют: добавляются к части новых строк и к части коротких реальных объявлений трейна.
"""

import random
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build import CATS, D, add_y, key_of, normalizer, read_jsonl  # noqa: E402
from synth2 import inject  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
SRC, OUT = ROOT / "data/v2", ROOT / "data/v3"
N_INJECT_SYNTH, N_INJECT_REAL = 350, 450


def row(rid: str, title: str, description: str, labels: list[int], kind: str, norm, like=None) -> dict:
    text = f"{norm(title)}\n{norm(description)}" if title else norm(description)
    return {
        "id": rid, "title": title, "description": description, "text": text, "mc_id": 101,
        "labels": sorted(labels),
        "fold": int(like.fold) if like is not None else int(key_of(text), 16) % 5,
        "cluster_id": like.cluster_id if like is not None else "s" + key_of(text),
        "cluster_size": 1, "weight": 1.0, "suspect": [], "label_conflict": False, "labels_consensus": None,
        "labels_orig": None, "status": "", "evidence": "", "source": "synth2", "kind": kind,
    }  # fmt: skip


def main() -> None:
    norm = normalizer()
    rng = random.Random(3)
    tr = pd.read_parquet(SRC / "train.parquet")
    syn = [s for s in read_jsonl("synth2.jsonl") if set(s["labels"]) <= set(CATS)]
    rows = [row(s["key"], "", s["description"], s["labels"], s["kind"], norm) for s in syn]
    for s in rng.sample(syn, min(N_INJECT_SYNTH, len(syn))):
        rows.append(row(s["key"] + "-inj", "", inject(s["description"], rng), s["labels"], s["kind"] + "+inject", norm))
    real = tr[(tr.source == "real") & (tr.description.str.len() <= 1500)]
    for _, r in real.sample(min(N_INJECT_REAL, len(real)), random_state=3).iterrows():
        labels = [int(x) for x in r["labels"]]
        rows.append(row(f"{r.id}-inj", r.title or "", inject(r.description, rng), labels, "real+inject", norm, like=r))
    new = add_y(pd.DataFrame(rows))
    out = pd.concat([tr, new[tr.columns]], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT / "train.parquet")
    for name in ("val.parquet", "test.parquet", "test_golden.parquet"):
        shutil.copy(SRC / name, OUT / name)
    print(f"v3: {len(tr)} + {len(new)} = {len(out)} строк → {OUT}")
    print(new.kind.str.replace(r"^.*\+inject$", "…+inject", regex=True).value_counts().to_string())
    print("пустых меток среди новых:", int((new.labels.str.len() == 0).sum()), "из", len(new))
    print("длина описаний новых (медиана):", int(new.description.str.len().median()), D)


if __name__ == "__main__":
    main()
