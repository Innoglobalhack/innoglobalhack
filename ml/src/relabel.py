"""Переразметка сомнительных записей train через LLM (OpenAI-совместимый API, например gpt-oss-120b).

    uv run python src/relabel.py                 # только записи с пометкой suspect
    uv run python src/relabel.py --sample 300    # + случайная выборка для оценки согласия LLM с разметкой
    uv run python src/prepare_data.py            # пайплайн сам подхватит ml/relabel/overrides.jsonl

Настройки — те же, что у бэкенда (backend/.env): LLM_BASE_URL, LLM_API_KEY, LLM_MODEL.
Результат: ml/relabel/llm_labels.jsonl — полный ответ модели с цитатами (для разбора),
           ml/relabel/overrides.jsonl — {"id", "labels"} для записей, где LLM не согласна с разметкой.
Скрипт дозаписывает файл: повторный запуск пропускает уже обработанные id.
"""

import argparse
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor

import httpx
from dotenv import load_dotenv

from data import ROOT, TARGET_IDS, load
from datapipe.pipeline import ML_ROOT, OVERRIDES

OUT = ML_ROOT / "relabel" / "llm_labels.jsonl"
GUIDE_PATH = next(
    (p for p in (ROOT / "docs" / "microcategories-guide.md", ROOT / "microcategories-guide.md") if p.exists()), None
)
GUIDE = GUIDE_PATH.read_text(encoding="utf-8") if GUIDE_PATH else ""

PROMPT = """Ты размечаешь объявления Авито из категории «Ремонт под ключ».
Определи, какие услуги из микрокатегорий 102–106 исполнитель ДЕЙСТВИТЕЛЬНО ПРЕДЛАГАЕТ в тексте.

Справочник микрокатегорий:
{guide}

Правила:
- Услуга считается предложенной, если исполнитель называет её среди выполняемых работ (в том числе в перечне).
- НЕ считается: отрицание («электрику не делаем»), услуги других людей или партнёров, сравнения,
  состав команды без названия работ («в бригаде есть электрики»), проектирование вместо монтажа,
  общая фраза «ремонт под ключ» без названия конкретных работ.
- 102 — штукатурка и выравнивание стен штукатурными составами; 106 — обои, покраска, шпаклёвка под них.

Ответь строго JSON:
{{"102": {{"offered": true|false, "evidence": "точная цитата или пусто"}}, "103": {{...}}, "104": {{...}}, "105": {{...}}, "106": {{...}}}}

Объявление:
\"\"\"{text}\"\"\"
"""


def ask(client: httpx.Client, text: str) -> dict:
    body = {
        "model": os.environ["LLM_MODEL"],
        "messages": [{"role": "user", "content": PROMPT.format(guide=GUIDE, text=text[:6000])}],
        "response_format": {"type": "json_object"},
        "temperature": 0,
    }
    if os.environ.get("LLM_REASONING_EFFORT"):
        body["reasoning_effort"] = os.environ["LLM_REASONING_EFFORT"]
    r = client.post(
        f"{os.environ['LLM_BASE_URL'].rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {os.environ.get('LLM_API_KEY', '')}"},
        json=body,
    )
    r.raise_for_status()
    return json.loads(r.json()["choices"][0]["message"]["content"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0, help="дополнительно N случайных записей без пометки")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    load_dotenv(ROOT / "backend" / ".env")
    if not (os.environ.get("LLM_BASE_URL") and os.environ.get("LLM_MODEL")):
        raise SystemExit("Задайте LLM_BASE_URL и LLM_MODEL (backend/.env)")

    train = load("train")
    todo = [r for r in train if r.suspect]
    rest = [r for r in train if not r.suspect]
    random.Random(42).shuffle(rest)
    todo += rest[: args.sample]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in OUT.read_text(encoding="utf-8").splitlines()} if OUT.exists() else set()
    todo = [r for r in todo if r.id not in done]
    print(f"к разметке: {len(todo)} (уже готово: {len(done)})")

    def work(r):
        try:
            ans = ask(client, r.text)
            labels = sorted(mc for mc in TARGET_IDS if ans.get(str(mc), {}).get("offered") is True)
            return {"id": r.id, "old": sorted(r.labels), "labels": labels, "suspect": r.suspect, "answer": ans}
        except Exception as e:  # noqa: BLE001 — одна неудача не должна ронять весь прогон
            print(f"  {r.id}: {e}")
            return None

    with (
        httpx.Client(timeout=120) as client,
        ThreadPoolExecutor(args.workers) as pool,
        OUT.open("a", encoding="utf-8") as f,
    ):
        for res in pool.map(work, todo):
            if res:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                f.flush()

    rows = [json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines()]
    # в overrides идут только сомнительные записи: случайная выборка нужна для оценки согласия, не для правки
    changed = [r for r in rows if r["suspect"] and r["labels"] != r["old"]]
    with OVERRIDES.open("w", encoding="utf-8") as f:
        for r in changed:
            f.write(json.dumps({"id": r["id"], "labels": r["labels"]}) + "\n")
    sus = [r for r in rows if r["suspect"]]
    plain = [r for r in rows if not r["suspect"]]
    print(f"размечено {len(rows)}; исправлений в overrides: {len(changed)} → {OVERRIDES}")
    if sus:
        print(f"  среди сомнительных: изменено {sum(r['labels'] != r['old'] for r in sus)} из {len(sus)}")
    if plain:
        print(f"  среди случайных:    изменено {sum(r['labels'] != r['old'] for r in plain)} из {len(plain)}")


if __name__ == "__main__":
    main()
