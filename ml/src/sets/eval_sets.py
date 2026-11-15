"""Сводная таблица: правила и дообученные энкодеры на срезах v2 (val, test, test_public_raw, test_golden).

    python src/sets/eval_sets.py <data_dir> <artifacts_dir> [<artifacts_dir> ...] > runs/eval_sets.log

Запускать из ml/. Модели, обученные с --data (без --raw), получают нормализованный text, остальные — сырые поля.
val размечен тем же LLM, что и train v2: по нему сравнивают энкодеры между собой, а не с правилами.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer

sys.path.insert(0, "src")
from data import Example  # noqa: E402
from finetune import CHUNK, DocClassifier, predict  # noqa: E402
from metrics import report  # noqa: E402
from models import ENCODERS, to_sets  # noqa: E402
from models import load as load_model  # noqa: E402

DATA = Path(sys.argv[1])
SLICES = ["val", "test", "test_public_raw", "test_golden"]
dev = "cuda" if torch.cuda.is_available() else "cpu"


def examples(df: pd.DataFrame, norm: bool) -> list[Example]:
    out = []
    for r in df.itertuples():
        title, desc = (r.text.split("\n", 1) + [""])[:2] if norm else (r.title or "", r.description)
        out.append(Example(str(r.id), title, desc, {int(x) for x in r.labels}, int(r.mc_id)))
    return out


frames = {s: pd.read_parquet(DATA / f"{s}.parquet") for s in SLICES}
res: dict[str, dict] = {}


def score(name: str, proba_of, norm: bool) -> None:
    row = {}
    for s, df in frames.items():
        exs = examples(df, norm)
        gold, pred = [e.labels for e in exs], to_sets(proba_of(exs), exs, 0.5)
        r = report(gold, pred)
        row[s] = {k: r[k] for k in ("micro_f1", "micro_p", "micro_r")}
        if "disputed" in df:
            keep = [i for i, d in enumerate(df.disputed) if not d]
            row[s]["undisputed_f1"] = report([gold[i] for i in keep], [pred[i] for i in keep])["micro_f1"]
        if "source" in df:  # val: отдельно реальные объявления и синтетические ловушки
            for part, idx in (("real", df.source == "real"), ("synth", df.source != "real")):
                keep = [i for i, v in enumerate(idx) if v]
                if keep:
                    row[s][f"{part}_f1"] = report([gold[i] for i in keep], [pred[i] for i in keep])["micro_f1"]
        if "tag" in df:
            by = defaultdict(list)
            for t, g, p in zip(df.tag, gold, pred, strict=True):
                by[t].append(g == p)
            row[s]["tags"] = {t: f"{sum(v)}/{len(v)}" for t, v in by.items()}
    res[name] = row
    print(
        f"{name:44s} "
        + " | ".join(
            f"{s} F1 {row[s]['micro_f1']:.3f} P {row[s]['micro_p']:.3f} R {row[s]['micro_r']:.3f}" for s in SLICES
        ),
        flush=True,
    )


rules = load_model("rules")
score("rules", rules.predict_proba, norm=False)
for art in sys.argv[2:]:
    for d in sorted(Path(art).glob("ft-*")):
        if not (d / "config.json").exists() or "smoke" in d.name:
            continue
        cfg = json.loads((d / "config.json").read_text())
        name = ENCODERS[cfg["encoder"]][0] if cfg["encoder"] in ENCODERS else cfg["encoder"]
        CHUNK["chars"] = cfg.get("chunk_chars", 1000)
        w = d / "best.pt" if (d / "best.pt").exists() else d / "model.pt"
        m = DocClassifier(name, cfg["lora"])
        m.load_state_dict(torch.load(w, map_location="cpu"))
        m.to(dev).eval()
        tok = AutoTokenizer.from_pretrained(name)
        score(
            f"{Path(art).resolve().parent.parent.name}/{d.name}",
            lambda exs, m=m, tok=tok, cfg=cfg: predict(m, exs, tok, cfg.get("prefix", ""), cfg["max_len"], dev),
            norm=bool(cfg.get("data")) and not cfg.get("raw"),
        )
        del m
        torch.cuda.empty_cache()

print("\nдополнительно: val real/synth, test и golden без спорных")
for n, row in res.items():
    print(f"{n:44s} val real {row['val'].get('real_f1', 0):.3f} synth {row['val'].get('synth_f1', 0):.3f} | "
          f"test undisp {row['test']['undisputed_f1']:.3f} | golden undisp {row['test_golden']['undisputed_f1']:.3f}")  # fmt: skip
print("\ngolden: точных ответов по тегам")
tags = list(next(iter(res.values()))["test_golden"]["tags"])
for n, row in res.items():
    print(f"{n:44s} " + " ".join(f"{t[:6]}={row['test_golden']['tags'][t]}" for t in tags))
Path("runs").mkdir(exist_ok=True)
Path("runs/eval_sets.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
