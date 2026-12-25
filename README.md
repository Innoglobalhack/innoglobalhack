# Avito Services Draft Generator (InnoGlobalHack 2026)

3rd place at InnoGlobalHack 2026 (Avito Services track) by Team InnoPolice.

Many sellers on Avito Services publish a single listing under 101 Turnkey Renovation (`Ремонт под ключ`) that actually offers multiple standalone services. This system detects which target microcategories (`102`-`106`) the seller genuinely provides, filters out traps and prompt injections, and generates ready-to-publish draft listings for each detected service without inventing facts.

![Avito Services Draft Generator UI](docs/assets/ui-preview.jpg)

## Target Microcategories

Input listings come from source microcategory `101` (Turnkey Renovation / `Ремонт под ключ`). The classifier predicts a multi-label subset of:

| `mcId` | Microcategory | Scope |
|---:|---|---|
| `102` | Plastering works (`Штукатурные работы`) | Wall/ceiling plastering, leveling, slopes, decorative plaster |
| `103` | Tiling works (`Плиточные работы`) | Tile, porcelain stoneware, mosaic, kitchen backsplash, grouting |
| `104` | Plumbing (`Сантехника`) | Water supply, sewage, heating, fixture installation |
| `105` | Electrical works (`Электрика`) | Wiring, outlets, lighting, electrical panels |
| `106` | Painting and wallpapering (`Поклейка обоев и малярные работы`) | Wallpapering, painting, puttying for paint/wallpaper |

## Architecture & Pipeline

Each listing passes through a 5-stage pipeline (`backend/app/`):

1. **Normalization (`app/pipeline/normalize.py`)**
   Shared identically between training and inference. Cleans literal line breaks, invisible Unicode characters, and emoji/list markers, maps `ё` to `е`, repairs Latin homoglyphs inside Cyrillic words (`Peмонт` -> `Ремонт`, affecting ~5–6% of listings), and maintains a character index map for UI highlighting. Casing, numbers, and SEO keyword lists are preserved.
2. **Multi-label Classification (`app/pipeline/model.py`)**
   Fine-tuned `deepvk/RuModernBERT-base` (~149M parameters, LoRA `r=16` merged into weights, 5 independent binary heads, threshold `0.5`). Supports `CLASSIFIER=rules` as a lightweight regex fallback.
3. **Rule Engine & Evidence Extraction (`app/pipeline/rules.py`)**
   Extracts supporting sentences for UI highlights and extractive drafts while filtering negated clauses and prompt-injection patterns.
4. **Draft Generation (`app/pipeline/generator.py`)**
   - `GENERATOR=extractive` (default, zero-LLM): assembles drafts strictly from matching source sentences (clean sentences first, clause-split mixed sentences next, up to 5 service fragments plus up to 2 work-condition sentences).
   - `GENERATOR=llm`: runs an OpenAI-compatible self-hosted LLM (`Qwen/Qwen3.8-27B-FP8` in demo) in parallel per detected category, protected by dynamic sandboxing and `AVITO_SEC_GUARD_` canary tokens. Each LLM draft is checked by `check_draft` (foreign categories, turnkey wording, hallucinated numbers, calls-to-action, emojis), retried on violations (up to 3 attempts), and falls back to `extractive` on any LLM error.
   - Responses are cached in memory by `(description, mcId, title)`.
5. **Post-processing (`app/postprocess.py`)**
   `sanitize_drafts` keeps only target IDs (`102`–`106`), drops the source microcategory (`source_mc`), deduplicates by `mcId`, strips empty fields, and sorts outputs by `mcId`.

## Experiments & Results

The main takeaway from our experiments is that data quality drove the gains, not model architecture.

### Key Results

- 0.96 micro-F1 on the private leaderboard (262 listings, up from 0.90 -> 0.95 -> 0.96 across `v2` -> `v3` -> `v4`)
- 0.848 micro-F1 on the raw public test set (208 listings, where human annotator disagreement sets an upper ceiling of ~0.92)
- 0.953 micro-F1 on the 211-item adversarial golden slice after post-processing (0.937 raw)
- ~245-264 ms per listing for classification on CPU (Apple M1 / Intel i7-11700KF, 0.8-1.15 GB RAM, no paid APIs)
- ~2-3 s per listing end-to-end with parallel LLM draft generation and self-verification (`Qwen/Qwen3.8-27B-FP8`, automatic fallback to extractive mode)

### 1. Data Audit & Cleaning (`ml/src/datapipe/`)

- Train deduplication: the raw training set (`public-train-annotated.jsonl`, 10,000 rows) was labeled by an organizer model rather than humans. Exact deduplication reduced it from 10,000 to 4,803 unique ads (one template appeared 94 times). Removing train-test overlap (12 exact + 9 near-duplicates at char 3-5-gram TF-IDF cosine >= 0.9) left 4,782 rows.
- Template leakage prevention: clustering near-duplicates (cosine >= 0.9) found ~1,030 template variants across 173 clusters (largest cluster: 266 ads). Validation splits use `StratifiedGroupKFold` grouped by `cluster_id`.
- Noisy public test ceiling: the 208-row public test set contains only 140 unique texts labeled by multiple human annotators. 13 duplicate groups (56 rows) have conflicting human annotations, capping any deterministic model at ~0.92 micro-F1 on the raw public test.
- Label distribution shift: empty-label ads make up 27% of deduplicated train vs 51% of the public test, pushing models trained on raw labels toward false positives on broad turnkey listings.

### 2. Iterative Dataset Construction (`v1` -> `v4`) & Private Leaderboard Progression

| Version | Total rows | Real rows | Synthetic rows | Empty-label share | Private LB (262) | What changed |
|---|---:|---:|---:|---:|---:|---|
| Raw | 10,000 | 10,000 | 0 | N/A | N/A | Original organizer-labeled train |
| `v1` (cleaned) | 4,782 | 4,782 | 0 | 27.0% | N/A | Normalization, exact dedup, test-overlap removal, 5 cluster folds |
| `v2` | 6,418 | 4,439 | 1,979 | 22.0% | 0.90 | `gpt-oss-120b` relabeling into 4 statuses (`service`, `stage`, `not_offered`, `absent`), changing label sets on 18.1% of ads + putty moved to `106`. Verified synthetic edits (1,413) and short ads (566) for negations, exceptions, partners, vacancies, design/materials traps, and hard positives. Golden leakage filtering (5-gram Jaccard >= 0.5) |
| `v3` | 8,838 | 4,439 | 4,399 | 27.5% | 0.95 | Added 2,420 ad-level semantic traps (`bundle_only`, `bundle_mixed`, `closed`, `retired`, `client_pain`, `not_repair`), positive counterexamples (`pos_any`, `pos_notban`, `pos_typos`), and 800 `inject` prompt-injection examples |
| `v4` | 10,388 | 4,439 | 5,949 | 28.6% | 0.96 | Added 1,550 rows: `prof_pos`/`prof_neg` pairs (229/200), 1,400 real-ad sense modifiers (`real+closed/bundle/any/retired`), and 450 `suppress` prompt-injection attacks |

Validation (`val`, 461 rows) holds out 300 full near-duplicate clusters together with their derived synthetic edits so train, val, and test never share clusters.

Across the 3 leaderboard submissions on Day 2, micro-F1 on the private test set (262 listings) climbed from 0.90 (`v2`) to 0.95 (`v3`, +0.05 from ad-level semantic traps and prompt-injection training) and 0.96 (`v4`, +0.01 from profession pairs, real-ad modifiers, and suppress-attack hardening).

### 3. Model Comparison

All models are evaluated at the default `0.5` probability threshold without tuning on the test set (micro-F1):

| Model / Approach | Public Test (208 raw) | Golden Slice (211) | Notes |
|---|---:|---:|---|
| TF-IDF + Logistic Regression (raw) | 0.754 | N/A | Exact dedup alone raised TF-IDF from 0.758 to 0.796 |
| Rule-based classifier (guide regexes) | 0.820 | 0.775 | Fast baseline, struggles with context and traps |
| `RuModernBERT-base` (organizer train) | 0.817 | 0.747 | Inherits organizer-model noise |
| `rubert-tiny2` (relabeled train) | 0.830 | 0.791 | Compact encoder |
| `USER-base` (relabeled train) | 0.847 | 0.913 | Strong encoder on relabeled + synthetic data |
| `RuModernBERT-base` + LoRA `r=16` (`v4`) | 0.848 | 0.937 (0.953 post-proc) | 0.96 micro-F1 on private leaderboard (262 ads) |

On all evaluation slices (`RuModernBERT-base` + LoRA `v4` vs rule-based baseline, threshold `0.5`):

| Test slice | Listings | Rules | `RuModernBERT-base` (`v4`) |
|---|---:|---:|---:|
| Public test (raw) | 208 | 0.820 | 0.848 (P 0.75, R 0.97) |
| Public test (deduplicated consensus `test v4`) | 140 | 0.806 | 0.825 (P 0.72, R 0.96) |
| Golden adversarial slice (`test_golden.parquet`) | 211 | 0.775 | 0.937 (0.953 after `sanitize_drafts`) |
| Hard adversarial extension (`golden_ext.jsonl`) | 42 | 0.630 | 0.950 |
| Private leaderboard | 262 | N/A | 0.96 |

Per-category F1 for `RuModernBERT-base` (`v4`, threshold `0.5`):

| Split | `102` Plastering | `103` Tiling | `104` Plumbing | `105` Electrical | `106` Painting/Wallpaper | Overall Micro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| Public test (208 raw) | 0.771 | 0.819 | 0.878 | 0.882 | 0.885 | 0.848 |
| Consensus test `v4` (140 unique) | 0.744 | 0.786 | 0.841 | 0.857 | 0.899 | 0.825 |

### 4. Error Analysis & Practical Findings

- False positives dominate public-test errors: 94 FP vs 8 FN (precision 0.75, recall 0.97). Two-thirds of FPs (63/94) occur on 18 empty-label turnkey listings where works appear as renovation stages. About half of all FPs (49/94) fall on duplicate listings where another human annotator assigned the same label.
- Thresholds are not the bottleneck: sweeping the threshold from `0.3` to `0.9` keeps public-test F1 flat (0.848-0.851) because model confidence on turnkey FPs is above 0.9.
- Strong trap resistance: on the 211-item golden slice, the `v4` model made 0 errors on false-negation traps (`negation_trap`), Latin homoglyph obfuscation (`obfuscated`), vacancies, profession mentions, and SEO keyword lists. Remaining misses were mostly implicit/paraphrased service descriptions (7 FN) and boundary cases.
- Transformers version parity: `deepvk/RuModernBERT-base` outputs diverge slightly on long sequences (>16 tokens) between `transformers==4.57.1` and `5.x` due to sliding-window attention differences. Both `backend/` and `ml/` pin `transformers==4.57.1` to match the training environment.

### 5. Runtime Benchmarks

Measured with `CLASSIFIER=model` (`RuModernBERT-base` + LoRA `v4`), `GENERATOR=extractive`, threshold `0.5`:

| Hardware | Threads | Throughput | Latency / listing | Peak RAM | API cost |
|---|---:|---|---|---:|---|
| Intel i7-11700KF | 8 | ~245 ads/min | ~245 ms | 1.15 GB | 0 |
| Intel i7-11700KF | 4 | 190–211 ads/min | 285–317 ms | 1.15 GB | 0 |
| Apple M1 | 4 | 227–245 ads/min | 245–264 ms | 0.80 GB | 0 |

With `GENERATOR=llm` (`Qwen/Qwen3.8-27B-FP8` on a self-hosted GPU server), end-to-end latency is ~2–3 s per listing (~1.8 LLM calls per listing on average, parallelized across detected categories).

## Repository Structure

```text
.
├── backend/                # FastAPI service, classifier, rules, draft generator, tests
│   ├── app/
│   │   ├── pipeline/       # normalize.py, model.py, rules.py, generator.py
│   │   ├── main.py         # /process, /regenerate endpoints and caching
│   │   └── postprocess.py  # sanitize_drafts
│   └── models/             # Place exported rumodernbert-v4 weights here (gitignored)
├── frontend/               # React + Vite web UI
├── ml/                     # Data pipeline, synthetic generators, training, evaluation, export
│   └── src/
│       ├── sets/           # label.py, synth.py, synth2.py, build.py, build_v3.py, build_v4.py
│       ├── finetune.py     # LoRA fine-tuning
│       ├── eval.py         # Model evaluation
│       ├── export.py       # Export weights for backend
│       ├── stack.py        # Stacking experiments
│       └── tune_thresholds.py
├── data/                   # Raw datasets and prepared v3/v4 parquet splits
├── docs/                   # Task spec, evaluation criteria, microcategories guide
└── docker-compose.yml
```

## Setup & Running

### 1. Model Weights

Model weights (~581 MB) are not stored in git. Place the exported model directory at:

```text
backend/models/rumodernbert-v4/
├── config.json
├── head.pt
└── encoder/
```

You can also train and export the weights from scratch using the `ml/` instructions below, or run without weights by setting `CLASSIFIER=rules`.

### 2. Environment Configuration

Create `backend/.env` from `backend/.env.example`:

```bash
cp backend/.env.example backend/.env
```

Key settings:

- `CLASSIFIER=model` (`model` for RuModernBERT-v4, `rules` for regex-only fallback)
- `GENERATOR=extractive` (`extractive` for zero-LLM drafts, `llm` for OpenAI-compatible LLM generation)
- `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` (required only when `GENERATOR=llm`, e.g. `Qwen/Qwen3.8-27B-FP8`)
- `LLM_DISABLE_THINKING=true` (recommended for Qwen3 models)
- `LLM_REASONING_EFFORT` (`low`, `medium`, or `high` for `gpt-oss`, leave empty to omit)

### 3. Run with Docker Compose

```bash
docker compose up -d --build
```

The Docker build always connects the frontend directly to the backend.

### 4. Local Development (without Docker)

**Backend** (Python via `uv`):

```bash
cd backend
uv sync
uv run uvicorn app.main:app --reload --port 8000
```

**Frontend** (React + Vite):

```bash
cd frontend
npm install
npm run dev
```

To run the frontend against built-in mock responses without starting the backend, set `VITE_USE_MOCK=true` in `frontend/.env`.

## Training & Evaluation (`ml/`)

Pre-built `data/v3` and `data/v4` splits are included in the repository.

```bash
cd ml
uv sync
```

**Evaluate baseline rules on the public test set:**

```bash
uv run python src/eval.py --model rules --data test
```

**Fine-tune `RuModernBERT-base` (LoRA `r=16`, ~35 min on RTX 3070, 2.3 GB peak VRAM):**

```bash
uv run python src/finetune.py --data ../data/v4 --encoder rumodernbert --epochs 3
```

**Export trained weights for the backend:**

```bash
uv run python src/export.py --model-dir artifacts/<run-dir> --out ../backend/models/rumodernbert-v4
```

**Rebuild dataset splits from scratch (optional):**

```bash
uv run python src/sets/label.py <in.jsonl> <out.jsonl> --workers 16
uv run python src/sets/synth.py <train_rows.jsonl> <out.jsonl> --n-edit 1600 --n-free 700
uv run python src/sets/build.py
uv run python src/sets/synth2.py <out.jsonl> --n 180 --workers 16
uv run python src/sets/build_v3.py
uv run python src/sets/build_v4.py
```

## Team InnoPolice

- Maxim Izyumov, ML Engineer
- Albert Khechoyan, Security Engineer
- Konstantin Smirnov, Fullstack Developer
- Azamat Kharisov, Data Analyst
