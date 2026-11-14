"""Предсказания в формате кейса: по строке JSONL на объявление {"id", "drafts": [{"mcId", "title", "text"}]}.

uv run python src/predict.py --model tfidf --data test --out runs/tfidf_test.jsonl
--data: train | test | путь к .jsonl/.parquet (проверочный набор 2-го дня).
"""

import argparse
import json
import time
from pathlib import Path

from data import load
from models import load as load_model
from models import to_sets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tfidf")
    ap.add_argument("--data", default="test")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    examples = load(args.data)
    model = load_model(args.model)
    t0 = time.perf_counter()
    proba = model.predict_proba(examples)
    ms = (time.perf_counter() - t0) * 1000 / len(examples)
    preds = to_sets(proba, examples, args.threshold)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for e, p, row in zip(examples, preds, proba, strict=True):
            rec = {
                "id": e.id,
                "drafts": [{"mcId": mc, "title": None, "text": None} for mc in sorted(p)],
                "scores": [round(float(x), 4) for x in row],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{len(examples)} объявлений, {ms:.2f} мс/объявление → {out}")


if __name__ == "__main__":
    main()
