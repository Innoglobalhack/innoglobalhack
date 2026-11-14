# ML: данные, обучение, оценка

Исходные файлы организаторов — в `data/` в корне репозитория (`public-train-annotated.jsonl`, `public-test-dataset.parquet`).
Что изменилось в данных после предобработки и как учить на них модель — `DATA_CHANGES.md`.

```bash
cd ml
uv sync
uv run python src/prepare_data.py              # данные → data/processed/{train,test}.parquet + report.md
uv run python src/train.py --model tfidf        # обучение
uv run python src/eval.py --model tfidf --data test
uv run python src/predict.py --model rules --data путь/к/check.parquet --out preds.jsonl
uv run pytest tests                             # тесты пайплайна
```

## Данные для обучения

```bash
uv run python src/prepare_data.py --export     # → data/export/{train,test}.parquet и .jsonl
uv run python src/eda_report.py                # → reports/eda.html: аудит данных, решения, влияние на метрику
uv run python src/relabel.py --sample 300      # переразметка сомнительных меток через LLM (нужен backend/.env)
```

В коде: `from data import load; train = load("train")`. Вне нашего кода — файлы из `data/export`:

| Колонка | Смысл |
|---|---|
| `text` | вход модели: нормализованные заголовок + описание |
| `labels`, `y_102…y_106` | эталон списком и в виде 0/1 |
| `fold` | фолд кросс-валидации; почти-дубли всегда в одном фолде — подбирать пороги и модели по нему, не по test |
| `cluster_id`, `cluster_size`, `weight` | шаблон объявления, число его вариантов, вес 1/размер (для `sample_weight`) |
| `suspect` | сомнительные метки: `-102` вероятно лишняя, `+104` вероятно пропущена |
| `labels_consensus`, `label_conflict` | (test) эталон по большинству среди копий текста; признак противоречия |

Оценивать стоит двумя способами: по `labels` (официально) и по `labels_consensus` (без шума дублей).
Потолок micro-F1 на public test из-за противоречий в эталоне — 0.92.

## Пайплайн данных (`src/datapipe`)

`data.load("train" | "test" | путь)` отдаёт обработанные записи; кэш в `data/processed`
пересобирается сам, если поменялись исходники или версия пайплайна.

| Этап | Модуль | Что делает |
|---|---|---|
| чтение и проверка | `readers.py` | jsonl/json/parquet/csv, автоопределение колонок и формата эталона; исходная категория убирается из эталона; проблемы → `issues` |
| текст | `text.py` | нормализация (общая с бэкендом); сегменты строк `line` / `list_item` / `kw_list`; статистика |
| дубли и утечки | `dedup.py`, `near.py` | точные дубли, почти-дубли (кластеры шаблонов, сходство ≥ 0.9), пересечения train ↔ test |
| разбиение | `split.py` | 5 фолдов StratifiedGroupKFold по кластерам шаблонов |
| шум разметки | `noise.py` | сомнительные метки train (словарь + out-of-fold модель), согласованный эталон test |
| хранение, выгрузка, отчёт | `store.py`, `export.py`, `report.py` | parquet + meta.json, плоские файлы для обучения, `report.md` |

Правила: **test не фильтруется**, дубли и противоречия только размечаются. Из train убираются точные дубли
и тексты, совпадающие с test (точно и почти). Сомнительные метки по умолчанию только помечаются
(`--suspects off|flag|drop|fix`); исправления LLM из `relabel/overrides.jsonl` применяются автоматически.
Для финальной модели перед днём 2: `--keep-overlap`. Проверочный набор: `--add check=путь` или `load("путь")`.
