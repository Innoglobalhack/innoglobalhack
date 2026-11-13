# Avito: дополнительные черновики из объявления

По тексту объявления и его микрокатегории находим услуги из других микрокатегорий (102–106) и предлагаем
черновики объявлений. Постановка — `Innoglobalhack-Avito_2026.md`, критерии — `hackathon-evaluation.md`.

| Часть | Стек | Папка |
| --- | --- | --- |
| Бэкенд | FastAPI, окружение uv | `backend/` |
| Фронтенд | React + TypeScript + Vite, в контейнере — nginx | `frontend/` |

## Запуск в Docker

```bash
docker compose up --build
```

- интерфейс: http://localhost:8080
- API: http://localhost:8001/docs (порт меняется `BACKEND_PORT=…`, интерфейс — `FRONTEND_PORT=…`)

Фронтенд ходит в бэкенд через nginx (`/api/*` → `backend:8000`), поэтому наружу бэкенд можно не открывать.
Настройки бэкенда — `backend/.env` (образец `backend/.env.example`), файл необязателен.

## Локальная разработка

```bash
# бэкенд
cd backend && uv sync && uv run uvicorn app.main:app --reload --port 8001
uv run pytest

# фронтенд (в .env: VITE_USE_MOCK=false — к бэкенду, true — встроенный мок)
cd frontend && npm install && npm run dev   # http://localhost:5173, /api → localhost:8001
```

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

## Текущее состояние решения

- **Классификатор** — правила по справочнику микрокатегорий с отсечением отрицаний (`backend/app/pipeline/rules.py`).
  Это базовая версия; ML-часть (модель и оценка micro-F1) будет отдельно.
- **Генерация** — `GENERATOR=extractive` (по умолчанию): черновик собирается из фраз исходника, только про
  целевую категорию, без новых фактов. `GENERATOR=llm` + `LLM_BASE_URL`/`LLM_MODEL`/`LLM_API_KEY` — переписывание
  через OpenAI-совместимый API с откатом на extractive при ошибке.
