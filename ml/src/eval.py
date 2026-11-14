"""Оценка модели на наборе с эталоном: micro-F1, P/R по классам, список ошибок.

uv run python src/eval.py --model tfidf --data test          # модель → метрики
uv run python src/eval.py --pred runs/tfidf_test.jsonl --data test   # готовые предсказания → метрики
Ошибки пишутся в runs/errors_<model>_<data>.jsonl.
"""

import argparse
import json
from pathlib import Path

from data import CATEGORIES, load
from metrics import format_report, report
from models import load as load_model
from models import to_sets

RUNS = Path(__file__).resolve().parents[1] / "runs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tfidf")
    ap.add_argument("--pred", default=None, help="JSONL из predict.py вместо модели")
    ap.add_argument("--data", default="test")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    examples = load(args.data)
    gold = [e.labels for e in examples]
    if args.pred:
        with open(args.pred, encoding="utf-8") as f:
            preds = [{d["mcId"] for d in json.loads(line)["drafts"]} for line in f]
        tag = Path(args.pred).stem
    else:
        proba = load_model(args.model).predict_proba(examples)
        preds = to_sets(proba, examples, args.threshold)
        tag = f"{Path(args.model).stem}_{Path(args.data).stem}"

    print(f"[{tag}] {len(examples)} объявлений")
    print(format_report(report(gold, preds)))

    RUNS.mkdir(exist_ok=True)
    err_path = RUNS / f"errors_{tag}.jsonl"
    n_err = 0
    with open(err_path, "w", encoding="utf-8") as f:
        for e, g, p in zip(examples, gold, preds, strict=True):
            if g != p:
                n_err += 1
                rec = {
                    "id": e.id,
                    "fp": [CATEGORIES[m] for m in sorted(p - g)],
                    "fn": [CATEGORIES[m] for m in sorted(g - p)],
                    "title": e.title,
                    "description": e.description,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"объявлений с ошибками: {n_err} → {err_path}")


if __name__ == "__main__":
    main()
