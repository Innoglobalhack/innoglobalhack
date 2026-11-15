"""CSV организаторов → CSV с ответом: testcase,description → testcase,microcats,descriptions.

uv run python -m app.submit input.csv submission.csv
Тот же путь, что у POST /process (классификатор и генератор — из настроек), сервер поднимать не нужно.
"""

import csv
import json
import sys

from fastapi.testclient import TestClient

from app.main import app

SOURCE_MC = 101  # в наборах кейса исходная микрокатегория всегда «Ремонт под ключ»


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("Использование: python -m app.submit input.csv submission.csv")
    src, dst = sys.argv[1:]
    csv.field_size_limit(sys.maxsize)
    with open(src, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    failed = 0
    # utf-8-sig и \n — как в example-response.csv
    with TestClient(app) as client, open(dst, "w", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["testcase", "microcats", "descriptions"])
        for i, row in enumerate(rows, 1):
            r = client.post("/process", json={"description": row["description"], "mcId": SOURCE_MC})
            drafts = r.json()["drafts"] if r.status_code == 200 else []
            if r.status_code != 200:
                failed += 1
                print(
                    f"{row['testcase']}: ошибка {r.status_code}, записан пустой ответ: {r.text[:200]}", file=sys.stderr
                )
            out.writerow(
                [
                    row["testcase"],
                    json.dumps([d["mcId"] for d in drafts], separators=(",", ":")),
                    json.dumps([d["text"] or "" for d in drafts], ensure_ascii=False, separators=(",", ":")),
                ]
            )
            if i % 20 == 0 or i == len(rows):
                print(f"{i}/{len(rows)}", file=sys.stderr)
    print(f"{len(rows)} строк → {dst}, ошибок: {failed}", file=sys.stderr)


if __name__ == "__main__":
    main()
