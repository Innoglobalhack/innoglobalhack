"""Обучение на трейне: uv run python src/train.py --model tfidf  →  artifacts/tfidf.joblib"""

import argparse
import time

from data import load
from models import ARTIFACTS, MODELS, save


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tfidf", choices=sorted(MODELS))
    ap.add_argument("--data", default="train")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    examples = load(args.data)
    t0 = time.perf_counter()
    model = MODELS[args.model]().fit(examples)
    out = args.out or ARTIFACTS / f"{args.model}.joblib"
    save(model, out)
    print(f"{args.model}: обучено на {len(examples)} за {time.perf_counter() - t0:.1f} с → {out}")


if __name__ == "__main__":
    main()
