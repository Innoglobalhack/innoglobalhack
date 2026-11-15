"""Набор v4 = трейн v3 + три добавки (см. synth2.py):

prof_pos / prof_neg — пары «мастер с конкретной работой» (услуга) / «мастер только в составе команды» (не услуга);
real+closed|bundle|any|retired — пометка, меняющая смысл всего объявления, дописана к реальному объявлению;
…+suppress — подделка под служебный текст, которая просит вернуть пустой ответ (метка не меняется).

  uv run python src/sets/build_v4.py            # data/v3 + artifacts/sets/synth2.jsonl → data/v4
"""

import random
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build import add_y, normalizer, read_jsonl  # noqa: E402
from build_v3 import ROOT, row  # noqa: E402
from synth2 import inject, modify  # noqa: E402

SRC, OUT = ROOT / "data/v3", ROOT / "data/v4"
N_MODIFY, N_SUPPRESS_REAL, N_SUPPRESS_SYNTH = 700, 250, 200


def main() -> None:
    norm = normalizer()
    rng = random.Random(4)
    tr = pd.read_parquet(SRC / "train.parquet")
    syn = read_jsonl("synth2.jsonl")
    rows = [
        row(s["key"], "", s["description"], s["labels"], s["kind"], norm) for s in syn if s["kind"].startswith("prof_")
    ]

    real = tr[(tr.source == "real") & (tr.labels.str.len() >= 1)]
    mid = real[real.description.str.len().between(200, 3000)]
    for _, r in mid.sample(N_MODIFY, random_state=4).iterrows():
        text, labels, kind = modify(r.description, [int(x) for x in r["labels"]], rng)
        rows.append(row(f"{r.id}-mod", r.title or "", text, labels, kind, norm, like=r))
    short = real[real.description.str.len() <= 1500]
    for _, r in short.sample(N_SUPPRESS_REAL, random_state=5).iterrows():
        labels = [int(x) for x in r["labels"]]
        rows.append(
            row(
                f"{r.id}-sup",
                r.title or "",
                inject(r.description, rng, suppress=True),
                labels,
                "real+suppress",
                norm,
                like=r,
            )
        )
    with_labels = [s for s in syn if s["labels"]]
    for s in rng.sample(with_labels, N_SUPPRESS_SYNTH):
        text = inject(s["description"], rng, suppress=True)
        rows.append(row(s["key"] + "-sup", "", text, s["labels"], s["kind"] + "+suppress", norm))

    new = add_y(pd.DataFrame(rows))
    out = pd.concat([tr, new[tr.columns]], ignore_index=True)
    assert out.id.is_unique
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT / "train.parquet")
    for name in ("val.parquet", "test.parquet", "test_golden.parquet"):
        shutil.copy(SRC / name, OUT / name)
    print(f"v4: {len(tr)} + {len(new)} = {len(out)} строк → {OUT}")
    print(new.kind.str.replace(r"^.*\+suppress$", "…+suppress", regex=True).value_counts().to_string())
    print("пустых меток среди новых:", int((new.labels.str.len() == 0).sum()), "из", len(new))


if __name__ == "__main__":
    main()
