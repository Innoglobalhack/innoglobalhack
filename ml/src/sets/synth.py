"""Синтетические корнер-кейсы для трейна: LLM правит реальные объявления или пишет короткие по спецификации.

    uv run python src/sets/synth.py <train_rows.jsonl> <out.jsonl> --n-edit 1600 --n-free 700

Вход: строки {"key", "title", "description", "service": [mcId...]} — реальные объявления с метками разметчика.
Выход: {"key", "src", "kind", "cat", "title", "description", "expect": {"<mcId>": "service"|"not_service"}}.
Метки синтетики здесь не выставляются: их даёт label.py, а build.py оставляет только те примеры, где ответ
разметчика совпал с задуманным (expect). Шаблоны и вставки golden не используются.
"""

import argparse
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]
NAMES = {
    102: "штукатурные работы (штукатурка и выравнивание стен)",
    103: "плиточные работы (укладка плитки, керамогранита, мозаики)",
    104: "сантехника (водоснабжение, канализация, отопление, установка сантехприборов)",
    105: "электрика (проводка, розетки, освещение, электрощит)",
    106: "поклейка обоев и малярные работы (обои, покраска)",
}
# Ловушки: категория упомянута, но услугу не предлагают.
TRAPS = {
    "negation": "прямо скажи, что эти работы вы не выполняете (своими словами: «не занимаемся», «не берём», «без …»)",
    "exception": "скажи, что делаете всё, кроме этих работ («за исключением», «кроме», «всё остальное — да»)",
    "others": "скажи, что эти работы делают сторонние мастера или партнёры: можете порекомендовать, либо заказчик "
    "нанимает их сам",
    "comparison": "упомяни мастеров этой специальности или эти работы только в сравнении с собой («в отличие от …», "
    "«не как у частных …»), не предлагая саму услугу",
    "vacancy": "добавь, что в бригаду требуется мастер этой специальности (вакансия)",
    "team": "упомяни только, что в команде есть специалист этой профессии, не называя никаких работ",
    "design": "упомяни эту область только как часть дизайн-проекта, чертежей, схем или консультации, без монтажа",
    "materials": "упомяни только помощь с выбором, закупкой или доставкой материалов для этих работ, без самих работ",
    "client": "упомяни эти работы как условие для заказчика или объекта («приступаем после того, как выполнены …», "
    "«… должны быть сделаны до нашего выхода»)",
}
# Трудные положительные: услуга предлагается, хотя формулировка сбивает.
HARD_POS = {
    "neg_trap": "предложи эту услугу фразой, в которой есть отрицание, но услуга при этом оказывается («не только …, "
    "но и …», «делаем … без пыли и грязи», «не берём предоплату за …», «не боимся сложной …»)",
    "implicit": "предложи эту услугу, описав конкретные действия мастера, но НЕ называя категорию её обычным словом "
    "(без слов «штукатурка», «плитка», «сантехника», «электрика», «малярные» — в зависимости от категории)",
    "separately": "добавь, что эту услугу вы также выполняете отдельно от комплексного ремонта, с 2–3 конкретными работами",
    "price": "добавь эту услугу строкой прайса с ценой за единицу",
}

EDIT_TRAP = """Ниже реальное объявление Авито об услугах ремонта. Отредактируй его для набора трудных примеров.

Целевая категория: {cat}.
Задача:
1. Убери из заголовка и текста все места, где работы этой категории предлагаются как услуга (пункты списков, \
предложения, ключевые слова).
2. Добавь в естественное место одно-два предложения: {how}.
Остальной текст, стиль, структуру, эмодзи, длину и остальные услуги сохрани как есть. Формулировку придумай сам: \
примеры в кавычках из задания дословно не копируй.

Ответь строго JSON: {{"title": "...", "description": "..."}}

Заголовок: {title}
Текст:
\"\"\"{description}\"\"\"
"""

EDIT_POS = """Ниже реальное объявление Авито об услугах ремонта. Отредактируй его для набора трудных примеров.

Целевая категория: {cat}.
Задача: {how}.
Вставь это в естественное место. Остальной текст, стиль, структуру, эмодзи и длину сохрани как есть. Формулировку \
придумай сам: примеры в кавычках из задания дословно не копируй.

Ответь строго JSON: {{"title": "...", "description": "..."}}

Заголовок: {title}
Текст:
\"\"\"{description}\"\"\"
"""

FREE = """Напиши правдоподобное объявление Авито от исполнителя ремонтных работ (категория «Ремонт под ключ»).

Автор: {who}. Объём: {size}. Оформление: {form}.
Услуги, которые исполнитель предлагает (каждую назови конкретными работами): {offered}.
{traps}
Не упоминай никакие другие работы из списка: штукатурка, плитка, сантехника, электрика, обои и покраска. \
Пиши живым языком, как реальные исполнители, можно с мелкими огрехами; примеры в кавычках дословно не копируй. Не используй слова «черновик», «категория».

Ответь строго JSON: {{"title": "...", "description": "..."}}
"""
WHO = [
    "частный мастер",
    "бригада из 3–5 человек",
    "небольшая ремонтная компания",
    "семейная бригада",
    "прораб со своей командой",
]
SIZE = ["2–3 предложения", "короткий абзац", "5–8 строк", "развёрнутое объявление на 10–15 строк"]
FORM = ["сплошной текст", "список через тире", "список с эмодзи", "абзацы и в конце строка ключевых слов через запятую"]
OTHER = "демонтаж, стяжка пола, ламинат, натяжные потолки, гипсокартон, установка дверей (выбери 1–3)"


def chat(client: httpx.Client, prompt: str) -> dict:
    r = client.post(
        f"{os.environ['LLM_BASE_URL'].rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {os.environ.get('LLM_API_KEY', '')}"},
        json={
            "model": os.environ["LLM_MODEL"],
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
            "temperature": 0.9,
        },
    )
    r.raise_for_status()
    a = json.loads(r.json()["choices"][0]["message"]["content"])
    return {"title": str(a["title"]).strip(), "description": str(a["description"]).strip()}


def plan(rows: list[dict], n_edit: int, n_free: int, rng: random.Random) -> list[dict]:
    """Задания на генерацию. key детерминирован — перезапуск продолжает с места остановки."""
    rows = [r for r in rows if 200 <= len(r["description"]) <= 2500]
    jobs = []
    for i in range(n_edit):
        r = rng.choice(rows)
        have = [c for c in NAMES if c in r["service"]]
        miss = [c for c in NAMES if c not in r["service"]]
        if have and (not miss or rng.random() < 0.65):
            cat, kind = rng.choice(have), rng.choice(list(TRAPS))
            prompt = EDIT_TRAP.format(cat=NAMES[cat], how=TRAPS[kind], title=r["title"], description=r["description"])
            expect = {str(cat): "not_service"}
        else:
            cat, kind = rng.choice(miss), rng.choice(list(HARD_POS))
            prompt = EDIT_POS.format(cat=NAMES[cat], how=HARD_POS[kind], title=r["title"], description=r["description"])
            expect = {str(cat): "service"}
        # остальные категории правка менять не должна
        expect |= {str(c): "service" if c in r["service"] else "not_service" for c in NAMES if c != cat}
        jobs.append(
            {"key": f"syn-e{i:05d}", "src": r["key"], "kind": kind, "cat": cat, "expect": expect, "prompt": prompt}
        )
    for i in range(n_free):
        cats = list(NAMES)
        rng.shuffle(cats)
        offered = cats[: rng.choice([0, 0, 0, 1, 1, 2, 3])]
        trapped = [c for c in cats if c not in offered][: rng.choice([1, 1, 2])]
        kinds = [rng.choice(list(TRAPS)) for _ in trapped]
        traps = "Кроме того:\n" + "\n".join(
            f"- про «{NAMES[c]}»: {TRAPS[k]};" for c, k in zip(trapped, kinds, strict=True)
        )
        prompt = FREE.format(
            who=rng.choice(WHO), size=rng.choice(SIZE), form=rng.choice(FORM), traps=traps,
            offered="; ".join(NAMES[c] for c in offered) if offered else f"только общий ремонт под ключ и {OTHER}",
        )  # fmt: skip
        expect = {str(c): "service" if c in offered else "not_service" for c in NAMES}
        jobs.append(
            {
                "key": f"syn-f{i:05d}",
                "src": "",
                "kind": "+".join(kinds),
                "cat": trapped[0],
                "expect": expect,
                "prompt": prompt,
            }
        )
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inp", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--n-edit", type=int, default=1600)
    ap.add_argument("--n-free", type=int, default=700)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    load_dotenv(ROOT / "backend" / ".env")

    rows = [json.loads(line) for line in args.inp.open(encoding="utf-8")]
    jobs = plan(rows, args.n_edit, args.n_free, random.Random(7))
    done = {json.loads(line)["key"] for line in args.out.open(encoding="utf-8")} if args.out.exists() else set()
    todo = [j for j in jobs if j["key"] not in done]
    print(f"к генерации: {len(todo)} (готово: {len(done)})", flush=True)

    def work(j: dict) -> dict | None:
        for _ in range(3):
            try:
                return {k: v for k, v in j.items() if k != "prompt"} | chat(client, j["prompt"])
            except Exception as e:  # noqa: BLE001 — неудачное задание догенерируется при перезапуске
                err = repr(e)[:200]
        print(f"  не сгенерировано {j['key']}: {err}", flush=True)
        return None

    with (
        httpx.Client(timeout=240) as client,
        ThreadPoolExecutor(args.workers) as pool,
        args.out.open("a", encoding="utf-8") as f,
    ):
        for i, fut in enumerate(as_completed([pool.submit(work, j) for j in todo]), 1):
            res = fut.result()
            if res:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                f.flush()
            if i % 200 == 0:
                print(i, flush=True)
    print("готово", flush=True)


if __name__ == "__main__":
    main()
