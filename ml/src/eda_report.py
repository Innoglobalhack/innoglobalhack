"""EDA-отчёт: uv run python src/eda_report.py [--no-ablation] → ml/reports/eda.html (+ eda.json с цифрами).

Аблация обучает модель на 7 вариантах train (несколько минут); --no-ablation берёт её из прошлого запуска.
"""

import argparse
import json
from dataclasses import asdict

from datapipe import Options
from datapipe.pipeline import ML_ROOT, VERSION, process
from eda import ablation, analysis
from eda.html import render

REPORTS = ML_ROOT / "reports"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ablation", action="store_true", help="не пересчитывать аблацию (взять из eda.json)")
    args = ap.parse_args()
    REPORTS.mkdir(exist_ok=True)
    cache = REPORTS / "eda.json"

    opts = Options()
    raw, final = process(opts)
    a = analysis.analyze(raw, final)
    if args.no_ablation and cache.exists():
        abl = json.loads(cache.read_text(encoding="utf-8"))["ablation"]
    else:
        abl = ablation.run()
    meta = {"version": VERSION, "options": {k: v for k, v in asdict(opts).items() if k != "extra"}}
    cache.write_text(
        json.dumps({"analysis": a, "ablation": abl, "meta": meta}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (REPORTS / "eda.html").write_text(render(a, abl, meta), encoding="utf-8")
    print(f"отчёт → {REPORTS / 'eda.html'}")


if __name__ == "__main__":
    main()
