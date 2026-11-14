"""Подготовка данных: uv run python src/prepare_data.py [--add check=path] [--keep-overlap] [--no-dedup]

Результат: ml/data/processed/{train,test,...}.parquet и ml/data/processed/report.md
"""

import argparse

from datapipe import Options, build


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--add", action="append", default=[], metavar="ИМЯ=ПУТЬ", help="дополнительный набор")
    ap.add_argument("--keep-overlap", action="store_true", help="не убирать из train тексты, которые есть в test")
    ap.add_argument("--no-dedup", action="store_true", help="не схлопывать дубли в train")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    extra = dict(a.split("=", 1) for a in args.add)
    opts = Options(not args.keep_overlap, not args.no_dedup, args.folds, args.seed, extra)
    build(opts)


if __name__ == "__main__":
    main()
