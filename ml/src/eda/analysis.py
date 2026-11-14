"""Аудит наборов: всё, что показывается в отчёте, считается здесь и возвращается обычным dict."""

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from datapipe.noise import mentions, noise_ceiling
from datapipe.schema import CATEGORIES, TARGET_IDS, Record

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "backend"))
from app.pipeline.rules import COMPILED, NEGATION  # noqa: E402

# только однозначные формы: «электрика/электрики/сантехники» — это и название услуги
PROFESSION = re.compile(
    r"^(электрик(ов|ам|ами)?|сантехник(ов|ам|ами)?|плиточник\w*|штукатур(ы|ов|ам|ами)?|маляр(ы|ов|ам|ами|а)?)$", re.I
)
INVISIBLE = re.compile(r"[​-‏⁠﻿ㅤ]|\\u2028")
WORD_AT = re.compile(r"\w+")
CONTEXTS = [
    ("plain", "обычное упоминание в тексте"),
    ("kw_list", "только в перечне ключевых слов"),
    ("profession", "только как профессия («плиточники, маляры»)"),
    ("negation", "только в строке с отрицанием («не выполняем», «кроме»)"),
]


def pct(a: int, b: int) -> float:
    return round(100 * a / b, 1) if b else 0.0


def composition(rs: list[Record]) -> dict:
    n = len(rs)
    lens = np.array([len(r.description) for r in rs])
    card = Counter(len(r.labels) for r in rs)
    return {
        "n": n,
        "empty_pct": pct(card[0], n),
        "labels_per_record": round(sum(k * v for k, v in card.items()) / n, 2),
        "card_pct": [pct(card[k], n) for k in range(6)],
        "label_pct": {mc: pct(sum(mc in r.labels for r in rs), n) for mc in TARGET_IDS},
        "len_median": int(np.median(lens)),
        "len_p90": int(np.percentile(lens, 90)),
    }


def text_quality(rs: list[Record]) -> dict:
    n = len(rs)
    return {
        "Латиница внутри русских слов": pct(sum(r.stats["mixed_words"] > 0 for r in rs), n),
        "Невидимые символы и «\\u2028»": pct(sum(bool(INVISIBLE.search(r.description)) for r in rs), n),
        "Эмодзи и значки": pct(sum(r.stats["emoji"] > 0 for r in rs), n),
        "Перечень ключевых слов": pct(sum(r.stats["kw_list_lines"] > 0 for r in rs), n),
        "Короче 200 символов": pct(sum(r.stats["len_norm"] < 200 for r in rs), n),
    }


def normalization_examples(rs: list[Record], k: int = 3) -> list[dict]:
    out = []
    for r in sorted(rs, key=lambda r: -r.stats["mixed_words"]):
        m = re.search(r"\b(?=\w*[а-яё])(?=\w*[a-z])\w+\b", r.description, re.I)
        if not m:
            continue
        s = max(0, m.start() - 30)
        raw = r.description[s : s + 110].replace("\n", " ")
        if any(raw[:40] == o["raw"][:40] for o in out):
            continue
        from datapipe.text import normalize_text

        out.append({"raw": raw, "norm": normalize_text(raw), "mixed": r.stats["mixed_words"]})
        if len(out) == k:
            break
    return out


def duplicates(raw: list[Record], final: list[Record]) -> dict:
    groups = Counter(r.group_id for r in raw)
    title = {}
    for r in raw:
        title.setdefault(r.group_id, r.title)
    clusters = defaultdict(set)
    for r in raw:
        clusters[r.cluster_id].add(r.group_id)
    multi = {c: g for c, g in clusters.items() if len(g) > 1}
    cl_labels = defaultdict(set)
    for r in raw:
        if r.labels is not None:
            cl_labels[r.cluster_id].add(frozenset(r.labels))
    top = [{"title": title[g], "copies": c} for g, c in groups.most_common(6) if c > 1]
    return {
        "n": len(raw),
        "unique": len(groups),
        "dup_groups": sum(c > 1 for c in groups.values()),
        "dup_rows": sum(c for c in groups.values() if c > 1),
        "max_copies": max(groups.values()),
        "top": top,
        "exact_overlap": len({r.group_id for r in raw if r.in_other_set and not r.in_other_set.endswith("~")}),
        "near_overlap": len({r.group_id for r in raw if r.in_other_set.endswith("~")}),
        "clusters": len(clusters),
        "near_clusters": len(multi),
        "near_texts": sum(len(g) for g in multi.values()),
        "max_cluster": max(len(g) for g in clusters.values()),
        "near_label_conflicts": sum(len(cl_labels[c]) > 1 for c in multi),
        "final": len(final),
    }


def test_noise(test: list[Record]) -> dict:
    groups = defaultdict(list)
    for r in test:
        groups[r.group_id].append(r)
    conflicts = []
    for members in groups.values():
        if members[0].label_conflict:
            variants = Counter(tuple(sorted(m.labels)) for m in members)
            conflicts.append({
                "title": members[0].title,
                "copies": len(members),
                "variants": [{"labels": list(k), "n": v} for k, v in variants.most_common()],
                "consensus": sorted(members[0].labels_consensus or ()),
            })  # fmt: skip
    conflicts.sort(key=lambda c: -c["copies"])
    return {
        "conflict_groups": len(conflicts),
        "conflict_rows": sum(c["copies"] for c in conflicts),
        "ceiling": round(noise_ceiling(test), 3),
        "conflicts": conflicts,
    }


def train_noise(train: list[Record]) -> dict:
    per = {mc: {"extra": 0, "missing": 0} for mc in TARGET_IDS}
    for r in train:
        for s in r.suspect:
            per[int(s[1:])]["extra" if s[0] == "-" else "missing"] += 1
    examples = []
    for sign in "-+":
        for mc in TARGET_IDS:
            for r in train:
                if f"{sign}{mc}" in r.suspect:
                    m = COMPILED[mc].search(r.text)
                    ctx = r.text[max(0, m.start() - 70) : m.end() + 70] if m else r.text[:160]
                    examples.append(
                        {"flag": f"{sign}{mc}", "labels": sorted(r.labels), "text": ctx.replace("\n", " · ")}
                    )
                    break
    return {
        "records": sum(bool(r.suspect) for r in train),
        "n": len(train),
        "relabeled": sum(r.relabeled for r in train),
        "per_class": per,
        "examples": examples,
    }


def _context(r: Record, mc: int) -> str:
    """В каком контексте категория названа в тексте (если во всех упоминаниях контекст один)."""
    kinds = set()
    offset = len(r.title_norm) + 1 if r.title_norm else 0
    for m in COMPILED[mc].finditer(r.text):
        pos = m.start() - offset
        seg = next((s for s in r.segments if s.start <= pos < s.end), None)
        line = r.text_norm[seg.start : seg.end] if seg else r.title_norm
        w = next((x.group(0) for x in WORD_AT.finditer(r.text) if x.start() <= m.start() < x.end()), m.group(0))
        if PROFESSION.match(w):
            kinds.add("profession")
        elif NEGATION.search(line):
            kinds.add("negation")
        elif seg and seg.kind == "kw_list":
            kinds.add("kw_list")
        else:
            kinds.add("plain")
    return kinds.pop() if len(kinds) == 1 else "plain"


def hard_cases(rs: list[Record]) -> list[dict]:
    """Доля случаев, когда упомянутая категория есть в эталоне, — по контексту упоминания."""
    stat = {k: [0, 0] for k, _ in CONTEXTS}
    for r in rs:
        for mc in mentions(r):
            k = _context(r, mc)
            stat[k][0] += 1
            stat[k][1] += mc in r.labels
    return [{"key": k, "name": name, "n": stat[k][0], "label_pct": pct(stat[k][1], stat[k][0])} for k, name in CONTEXTS]


def recall_of_mentions(rs: list[Record]) -> dict:
    """Какая доля меток эталона вообще находится словарём (верхняя граница recall для подхода «кандидаты»)."""
    out = {}
    for mc in TARGET_IDS:
        gold = [r for r in rs if mc in r.labels]
        out[mc] = pct(sum(mc in mentions(r) for r in gold), len(gold))
    return out


def analyze(raw: dict[str, list[Record]], final: dict[str, list[Record]]) -> dict:
    tr_raw, te = raw["train"], final["test"]
    tr = final["train"]
    uniq = {}
    for r in tr_raw:
        uniq.setdefault(r.group_id, r)
    return {
        "categories": {mc: CATEGORIES[mc] for mc in TARGET_IDS},
        "composition": {"train_raw": composition(tr_raw), "train": composition(tr), "test": composition(te)},
        "quality": {"train": text_quality(list(uniq.values())), "test": text_quality(te)},
        "norm_examples": normalization_examples(list(uniq.values())),
        "dups": {"train": duplicates(tr_raw, tr), "test": duplicates(raw["test"], te)},
        "test_noise": test_noise(te),
        "train_noise": train_noise(tr),
        "hard": {"train": hard_cases(tr), "test": hard_cases(te)},
        "mention_recall": {"train": recall_of_mentions(tr), "test": recall_of_mentions(te)},
    }
