# Avito: дополнительные черновики из объявления

По тексту объявления и его микрокатегории находим услуги из других микрокатегорий (102–106) и предлагаем
черновики объявлений. Постановка — `Innoglobalhack-Avito_2026.md`, критерии — `hackathon-evaluation.md`.

| Часть | Стек | Папка |
| --- | --- | --- |
| Бэкенд | FastAPI, окружение uv | `backend/` |
| Фронтенд | React + TypeScript + Vite, в контейнере — nginx | `frontend/` |

## Веса классификатора

Веса не лежат в git (581 МБ). Перед запуском положите папку модели в `backend/models/rumodernbert-v4/`:

```
backend/models/rumodernbert-v4/
├── config.json      # препроцессинг и порог
├── head.pt          # линейная голова
└── encoder/         # RuModernBERT со влитой LoRA + токенизатор
```

Папку можно взять у команды или собрать заново (раздел «Обучение»). Другая модель — `MODEL_DIR=models/<папка>` в
`backend/.env`; без весов бэкенд работает только на правилах: `CLASSIFIER=rules`.

## Запуск в Docker

Нужны Docker с Compose и веса (см. выше).

```bash
docker compose up --build
```

- интерфейс: http://localhost:8080
- API: http://localhost:8001/docs (порт меняется `BACKEND_PORT=…`, интерфейс — `FRONTEND_PORT=…`)

Фронтенд ходит в бэкенд через nginx (`/api/*` → `backend:8000`), поэтому наружу бэкенд можно не открывать.
Настройки бэкенда — `backend/.env` (образец `backend/.env.example`), файл необязателен: без него черновики
собираются из фраз исходника, LLM не нужна.

## Локальный запуск без Docker

Нужны [uv](https://docs.astral.sh/uv/) и Node.js 20+.

```bash
# бэкенд
cd backend && uv sync && uv run uvicorn app.main:app --port 8001
uv run pytest

# фронтенд
cd frontend && npm install
cp .env.example .env    # и поставить VITE_USE_MOCK=false, иначе работает встроенный мок без бэкенда
npm run dev             # http://localhost:5173, /api → localhost:8001
```

## Ответ на CSV организаторов

Вход — CSV с колонками `testcase,description`, выход — `testcase,microcats,descriptions` (как в
`example-response.csv`): `microcats` — JSON-список найденных микрокатегорий, `descriptions` — JSON-список текстов
черновиков в том же порядке. Исходная микрокатегория для всех строк — 101.

**Командой** (сервер поднимать не нужно):

```bash
cd backend
uv run python -m app.submit путь/к/input.csv submission.csv
```

В Docker — через папку `data/`, она смонтирована в контейнер:

```bash
cp путь/к/input.csv data/input.csv
docker compose exec backend python -m app.submit data/input.csv data/submission.csv
```

**Через интерфейс**: кнопка «Загрузить» → выбрать CSV → после прогона кнопка «CSV» (файл
`batch_results.csv`). Интерфейс нумерует строки сам (`case-001`, `case-002`, …) по порядку в файле, а команда
переносит `testcase` из входа как есть.

Оба способа идут через один и тот же `/process`. С `GENERATOR=llm` тексты пишет LLM, и прогон идёт со скоростью
LLM; категории от генератора не зависят. На CPU без LLM 262 объявления обрабатываются примерно за минуту.

## API

`POST /process` — `{"description": "...", "mcId": 101}` → `{"drafts": [{"mcId": 104, "title": "...", "text": "..."}]}`
плюс необязательные `evidence`, `rejected`, `scores`, `meta` для интерфейса. `GET /health`, `GET /categories`.

## Качество кода и CI/CD

В проекте настроен строгий контроль качества как локально, так и на уровне репозитория:

- **Линтеры**: `Ruff` для Python (в `backend/`) и `ESLint` + `Prettier` для TypeScript (в `frontend/`).
- **Pre-commit хуки (Husky)**: при каждом коммите через `lint-staged` автоматически проверяются и форматируются только измененные файлы.
- **Commitlint**: сообщения коммитов должны соответствовать стандарту [Conventional Commits](https://www.conventionalcommits.org/) (`feat: ...`, `fix: ...`).
- **Pre-push хуки**: перед отправкой кода в удаленный репозиторий запускаются все тесты (`pytest`) и проверка сборки фронтенда (`npm run build`).
- **GitHub Actions**: настроены пайплайны (`backend-ci.yml`, `frontend-ci.yml`), которые блокируют мерж в `main`, если тесты или линтеры падают.

## Решение

- **Классификатор** — `deepvk/RuModernBERT-base`, дообученный LoRA (r=16) на наборе v4, пять независимых выходов
  102–106, порог 0.5 (`backend/app/pipeline/model.py`). На тесте набора v4 (140 объявлений) micro-F1 0.83.
  Цитаты для подсветки и отсечение отрицаний — правила (`backend/app/pipeline/rules.py`); `CLASSIFIER=rules`
  оставляет только их.
- **Генерация** — `GENERATOR=extractive` (по умолчанию): черновик собирается из фраз исходника, только про
  целевую категорию, без новых фактов. `GENERATOR=llm` + `LLM_BASE_URL`/`LLM_MODEL`/`LLM_API_KEY` — переписывание
  через OpenAI-совместимый API с откатом на extractive при ошибке.

## Обучение

Код — `ml/` (окружение uv), данные — `data/`. Набор v4 = трейн v3 + синтетика `ml/src/sets/synth2.py`
(описание — в начале `build_v3.py` и `build_v4.py`); готовые `data/v3` и `data/v4` лежат в репозитории.

```bash
cd ml && uv sync
# дообучение (GPU, ~35 минут на RTX 3070, пик памяти 2.3 ГБ)
uv run python src/finetune.py --data ../data/v4 --encoder rumodernbert --epochs 3 \
  --amp --chunk-chars 20000 --max-len 2048 --grad-ckpt
# экспорт для бэкенда: LoRA вливается в энкодер, проверяется совпадение вероятностей
uv run python src/export.py --model-dir artifacts/<папка из лога обучения> --out ../backend/models/rumodernbert-v4
```

Веса v4 обучены на `transformers` 4.57.1 (GPU-сервер), та же версия закреплена в `backend/`: в 5.x ModernBERT при
тех же весах даёт другие вероятности. В `ml/uv.lock` сейчас 5.23.0, поэтому для повторения обучения после
`uv sync` поставьте `uv pip install transformers==4.57.1`.
