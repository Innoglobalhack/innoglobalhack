"""Сборка наборов v2 из ответов разметчика (label.py) и синтетики (synth.py).

    uv run python src/sets/build.py            # → data/v2/{train,val,test,test_public_raw,test_golden}.parquet

Вход — ml/artifacts/sets/: train.parquet и test.parquet (дедуп-пайплайн ветки data-pipeline), golden.jsonl,
test_split.csv, lab_train.jsonl, lab_test_v2.jsonl, synth.jsonl, lab_synth.jsonl.

train          реальные объявления с метками разметчика + синтетические корнер-кейсы, прошедшие проверку.
val            300 случайных кластеров реальных объявлений и синтетика из них: выбор архитектуры и порогов.
               Метки те же, что в train (от разметчика), поэтому сравнивать на нём правила с моделями нельзя.
test           публичный тест: одна строка на уникальный текст, метка — большинство асессоров, disputed — были разногласия.
test_public_raw публичный тест как есть (208 строк) — число, сопоставимое с подсчётом организаторов.
test_golden    синтетические корнер-кейсы с тегами (отдельный срез, в трейн не входит).
Рядом пишутся data/v2-old и data/v2-agree: тот же состав, но у реальных объявлений исходные метки
или пересечение исходных и новых.
Схема train/test совместима с `finetune.py --data data/v2`.
"""

import hashlib
import importlib.util
import json
import random
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "ml" / "artifacts" / "sets"
OUT = ROOT / "data" / "v2"
CATS = (102, 103, 104, 105, 106)
PUTTY_TO = 106  # справочник: шпаклёвка под покраску или обои — малярный цикл
VAL_CLUSTERS = 300  # столько кластеров реальных объявлений откладывается в val
GOLDEN_SIM = 0.5  # порог похожести на golden (Жаккар по символьным 5-граммам), выше — строка в трейн не идёт


def normalizer():
    """normalize_text живёт в ветке data-pipeline; берём тот же код, которым нормализован столбец text."""
    path = D / "normalize_dp.py"
    if not path.exists():
        src = subprocess.run(
            ["git", "show", "origin/data-pipeline:backend/app/pipeline/normalize.py"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout  # fmt: skip
        path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("normalize_dp", path)
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["normalize_dp"] = mod
    spec.loader.exec_module(mod)
    return mod.normalize_text


def key_of(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def read_jsonl(name: str) -> list[dict]:
    p = D / name
    return [json.loads(line) for line in p.open(encoding="utf-8")] if p.exists() else []


def labels_of(ans: dict) -> list[int]:
    s = {c for c in CATS if ans[str(c)]["status"] == "service"}
    if ans["putty"]["status"] == "service":
        s.add(PUTTY_TO)
    return sorted(s)


def shingles(text: str) -> set[str]:
    t = " ".join(text.lower().split())
    return {t[i : i + 5] for i in range(max(len(t) - 4, 1))}


def add_y(df: pd.DataFrame) -> pd.DataFrame:
    for c in CATS:
        df[f"y_{c}"] = df["labels"].map(lambda x, c=c: int(c in x))
    return df


def micro(gold: list[set], pred: list[set]) -> str:
    tp = sum(len(g & p) for g, p in zip(gold, pred, strict=True))
    fp = sum(len(p - g) for g, p in zip(gold, pred, strict=True))
    fn = sum(len(g - p) for g, p in zip(gold, pred, strict=True))
    return f"F1 {2 * tp / max(2 * tp + fp + fn, 1):.3f} P {tp / max(tp + fp, 1):.3f} R {tp / max(tp + fn, 1):.3f} (n={len(gold)})"


def build_train(norm, golden_sh: list[set]) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = pd.read_parquet(D / "train.parquet")
    lab = {r["key"]: r["answer"] for r in read_jsonl("lab_train.jsonl")}
    tr["key"] = tr["text"].map(key_of)
    print(f"трейн: {len(tr)} строк, размечено {tr.key.isin(lab).sum()}")
    tr = tr[tr.key.isin(lab)].copy()
    tr["labels_orig"] = tr["labels"].map(lambda x: sorted(int(i) for i in x))
    tr["labels"] = tr["key"].map(lambda k: labels_of(lab[k]))
    tr["status"] = tr["key"].map(lambda k: json.dumps({c: v["status"] for c, v in lab[k].items()}))
    tr["evidence"] = tr["key"].map(
        lambda k: json.dumps({c: v["evidence"] for c, v in lab[k].items() if v["evidence"]}, ensure_ascii=False)
    )
    tr["source"], tr["kind"] = "real", ""

    # синтетика: оставляем только то, что разметчик понял так, как было задумано
    syn_lab = {r["key"]: r["answer"] for r in read_jsonl("lab_synth.jsonl")}
    by_key = tr.drop_duplicates("key").set_index("key")
    rows, drop = [], Counter()
    for s in read_jsonl("synth.jsonl"):
        a = syn_lab.get(s["key"])
        if a is None:
            drop["нет разметки"] += 1
            continue
        got = {str(c): "service" if a[str(c)]["status"] == "service" else "not_service" for c in CATS}
        check = [str(s["cat"])] if s["key"].startswith("syn-e") else list(got)  # правка отвечает за целевую категорию
        if any(got[c] != s["expect"][c] for c in check):
            drop["разметчик не согласен"] += 1
            continue
        text = f"{norm(s['title'])}\n{norm(s['description'])}"
        if max((len(sh & g) / len(sh | g) for g in golden_sh for sh in [shingles(text)]), default=0) >= GOLDEN_SIM:
            drop["похоже на golden"] += 1
            continue
        src = by_key.loc[s["src"]] if s["src"] in by_key.index else None
        rows.append(
            {
                "id": s["key"], "title": s["title"], "description": s["description"], "text": text, "mc_id": 101,
                "labels": labels_of(a),
                "fold": int(src.fold) if src is not None else int(key_of(text), 16) % 5,
                "cluster_id": src.cluster_id if src is not None else "s" + key_of(text),
                "cluster_size": 1, "weight": 1.0, "suspect": [], "label_conflict": False, "labels_consensus": None,
                "key": key_of(text), "labels_orig": None,
                "status": json.dumps({c: v["status"] for c, v in a.items()}),
                "evidence": json.dumps({c: v["evidence"] for c, v in a.items() if v["evidence"]}, ensure_ascii=False),
                "source": "synth_edit" if s["key"].startswith("syn-e") else "synth_free", "kind": s["kind"],
            }
        )  # fmt: skip
    print(f"синтетика: принято {len(rows)}, отброшено {dict(drop)}")
    real_sim = tr["text"].map(lambda t: max(len(shingles(t) & g) / len(shingles(t) | g) for g in golden_sh))
    print(f"реальные строки, похожие на golden (≥{GOLDEN_SIM}): {(real_sim >= GOLDEN_SIM).sum()} — убраны")
    tr = add_y(pd.concat([tr[real_sim < GOLDEN_SIM], pd.DataFrame(rows)], ignore_index=True)).drop(columns="key")
    # val: случайные кластеры реальных объявлений целиком, вместе с синтетическими правками этих же объявлений
    clusters = sorted(tr.loc[tr.source == "real", "cluster_id"].unique())
    held = set(random.Random(0).sample(clusters, VAL_CLUSTERS))
    is_val = tr.cluster_id.isin(held)
    return tr[~is_val].reset_index(drop=True), tr[is_val].reset_index(drop=True)


def build_test() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_parquet(D / "test.parquet")
    half = pd.read_csv(D / "test_split.csv", dtype=str).set_index("id")["half"]
    out = []
    for _, g in raw.groupby("text", sort=False):
        votes = [sorted(int(x) for x in v) for v in g["labels"]]
        cnt = Counter(c for v in votes for c in v)
        r = g.iloc[0].to_dict()
        r |= {
            "labels": sorted(c for c in CATS if cnt[c] * 2 > len(g)),
            "n_votes": len(g), "votes": json.dumps(votes),
            "disputed": any(0 < cnt[c] < len(g) for c in CATS),
            "half": half[str(r["id"])], "cluster_size": 1, "weight": 1.0,
        }  # fmt: skip
        out.append(r)
    te = add_y(pd.DataFrame(out)).drop(columns=["label_conflict", "labels_consensus", "suspect"])
    return te, raw


def build_golden(norm) -> pd.DataFrame:
    rows = []
    for g in read_jsonl("golden.jsonl"):
        labels = json.loads(g["labels"]) if isinstance(g["labels"], str) else g["labels"]
        rows.append(
            {
                "id": g["id"], "title": g.get("title") or "", "description": g["description"],
                "text": f"{norm(g.get('title') or '')}\n{norm(g['description'])}", "mc_id": int(g["mcId"]),
                "labels": sorted(int(x) for x in labels), "tag": g["tag"], "pair": g["pair"],
                "disputed": str(g["disputed"]).lower() == "true", "note": g["note"],
            }
        )  # fmt: skip
    return pd.DataFrame(rows)


def main() -> None:
    norm = normalizer()
    OUT.mkdir(parents=True, exist_ok=True)
    golden = build_golden(norm)
    test, raw = build_test()
    train, val = build_train(norm, [shingles(t) for t in golden["text"]])
    leak = set(train.cluster_id) & (set(test.cluster_id) | set(val.cluster_id))
    assert not leak, f"кластеры трейна в тесте или val: {len(leak)}"
    train.to_parquet(OUT / "train.parquet", index=False)
    val.to_parquet(OUT / "val.parquet", index=False)
    print(f"val: {len(val)} строк ({dict(val.source.value_counts())}), кластеров {val.cluster_id.nunique()}")
    test.to_parquet(OUT / "test.parquet", index=False)
    raw.to_parquet(OUT / "test_public_raw.parquet", index=False)
    golden.to_parquet(OUT / "test_golden.parquet", index=False)

    # варианты меток реальных объявлений для сравнения; синтетика, val и тесты те же
    variants = {
        "v2-old": lambda r: list(r.labels_orig),  # исходная разметка организаторов
        "v2-agree": lambda r: sorted(set(r.labels_orig) & set(r.labels)),  # метка только при согласии старой и новой
    }
    for name, pick in variants.items():
        alt = train.copy()
        alt["labels"] = [pick(r) if r.source == "real" else list(r.labels) for r in alt.itertuples()]
        (OUT.parent / name).mkdir(exist_ok=True)
        add_y(alt).to_parquet(OUT.parent / name / "train.parquet", index=False)
        for f in ("val", "test", "test_public_raw", "test_golden"):
            shutil.copy(OUT / f"{f}.parquet", OUT.parent / name / f"{f}.parquet")
        print(
            f"{name}: пустых {(alt.labels.map(len) == 0).mean():.2f}, доля классов {[round(alt[f'y_{c}'].mean(), 3) for c in CATS]}"
        )

    real = train[train.source == "real"]
    print(f"\ntrain: {len(train)} строк ({dict(train.source.value_counts())}), кластеров {train.cluster_id.nunique()}")
    print(
        f"  пустых меток: было {(real.labels_orig.map(len) == 0).mean():.2f} → стало {(real.labels.map(len) == 0).mean():.2f} (реальные), всего {(train.labels.map(len) == 0).mean():.2f}"
    )
    print(
        f"  доля классов: было {[round(real.labels_orig.map(lambda x, c=c: c in x).mean(), 3) for c in CATS]} → стало {[round(train[f'y_{c}'].mean(), 3) for c in CATS]}"
    )
    print(f"  реальных строк с изменённой меткой: {(real.labels_orig != real.labels).mean():.3f}")
    print(f"  синтетика по видам: {dict(train[train.source != 'real'].kind.str.split('+').explode().value_counts())}")
    print(
        f"test: {len(test)} уникальных текстов из {len(raw)} строк, спорных {int(test.disputed.sum())}; половины {dict(test.half.value_counts())}"
    )
    print(f"test_golden: {len(golden)} строк, спорных {int(golden.disputed.sum())}")

    lab = {r["key"]: labels_of(r["answer"]) for r in read_jsonl("lab_test_v2.jsonl")}
    if lab:
        test["llm"] = test["text"].map(lambda t: set(lab[key_of(t)]))
        for name, df in [
            ("половина A", test[test.half == "A"]),
            ("половина B", test[test.half == "B"]),
            ("B без спорных", test[(test.half == "B") & ~test.disputed]),
        ]:
            print(f"  разметчик против асессоров, {name}: {micro([set(x) for x in df['labels']], list(df['llm']))}")


if __name__ == "__main__":
    main()
