# Фронтенд: дополнительные черновики

React 19 + TypeScript + Vite. Экран демо: исходное объявление с подсветкой найденных услуг и черновики для других
микрокатегорий с редактированием.

## Запуск

```bash
cd frontend
npm install
cp .env.example .env   # по умолчанию работает на моке
npm run dev            # http://localhost:5173
npm run build          # проверка типов + сборка в dist/
```

## Режимы API

| Переменная | Значение |
| --- | --- |
| `VITE_USE_MOCK=true` | встроенный мок `src/api/mock.ts`: ключевые слова и грубая проверка отрицаний, **не решение задачи** |
| `VITE_USE_MOCK=false` | запросы `POST {VITE_API_URL}/process` |
| `VITE_API_URL` | по умолчанию `/api`; в dev `/api` проксируется на `VITE_API_PROXY` (по умолчанию `http://localhost:8001`) |

## Контракт с бэкендом

`POST /process`, тело — вход из постановки:

```json
{ "description": "текст объявления", "mcId": 101 }
```

Ответ — обязательное поле `drafts` из постановки, остальные поля необязательны и нужны только интерфейсу:

```jsonc
{
  "drafts": [{ "mcId": 104, "title": "Сантехнические работы", "text": "…" }],
  // необязательно — подсветка в описании (точные цитаты из description)
  "evidence": [{ "mcId": 104, "quote": "устанавливаем унитазы" }],
  // необязательно — отклонённые упоминания (отрицания, чужие услуги)
  "rejected": [{ "mcId": 105, "quote": "Электромонтаж не выполняем", "reason": "Отрицание" }],
  // необязательно — уверенность 0..1
  "scores": { "104": 0.96 }
}
```

`title`/`text` могут быть `null`, если генерация не реализована. Типы — `src/api/types.ts`.

## Структура

- `src/App.tsx` — экран: объявление слева, черновики справа, сравнение с эталоном (TP/FP/FN) для примеров, JSON-ответ.
- `src/components/HighlightedText.tsx` — подсветка цитат `evidence`/`rejected` в тексте.
- `src/components/DraftCard.tsx` — карточка черновика с редактированием.
- `src/data/examples.json` — 6 объявлений из `public-test-dataset.parquet` с эталонными категориями.
- `src/data/categories.ts` — микрокатегории 101–106 и их цвета.

## Шрифт и логотип

`public/avito-logo.png` — логотип. Avito Sans проприетарный: файлы `AvitoSans-{Regular,Medium,Bold,Black}.woff2`
положить в `public/fonts/` (в git не попадают). Без них — системный Avito Sans или Inter.
