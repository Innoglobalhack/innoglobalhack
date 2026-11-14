"""Подготовка данных.

    uv run python src/prepare_data.py                    # стандартная сборка → ml/data/processed/
    uv run python src/prepare_data.py --export           # + выгрузка для обучения → ml/data/export/
    uv run python src/prepare_data.py --add check=путь   # + проверочный набор второго дня

Параметры качества train: --suspects off|flag|drop|fix, --dedup-near, --keep-overlap, --no-dedup.
"""

import argparse

from datapipe import Options, build
from datapipe.export import export


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--add", action="append", default=[], metavar="ИМЯ=ПУТЬ", help="дополнительный набор")
    ap.add_argument("--keep-overlap", action="store_true", help="не убирать из train тексты, которые есть в test")
    ap.add_argument("--no-dedup", action="store_true", help="не схлопывать точные дубли в train")
    ap.add_argument("--dedup-near", action="store_true", help="оставить по одному тексту на кластер почти-дублей")
    ap.add_argument("--near-thr", type=float, default=0.9, help="порог сходства почти-дублей (0 — не искать)")
    ap.add_argument("--suspects", choices=["off", "flag", "drop", "fix"], default="flag", help="сомнительные метки")
    ap.add_argument("--no-overrides", action="store_true", help="не применять ml/relabel/overrides.jsonl")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--export", action="store_true", help="выгрузить наборы для обучения в ml/data/export/")
    args = ap.parse_args()

    opts = Options(
        drop_overlap=not args.keep_overlap,
        dedup_train=not args.no_dedup,
        n_folds=args.folds,
        seed=args.seed,
        near_thr=args.near_thr,
        dedup_near=args.dedup_near,
        suspects=args.suspects,
        use_overrides=not args.no_overrides,
        extra=dict(a.split("=", 1) for a in args.add),
    )
    final = build(opts)
    if args.export:
        export(final)


if __name__ == "__main__":
    main()
