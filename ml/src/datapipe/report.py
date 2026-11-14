"""Отчёт о качестве данных (markdown) — для команды и для раздела «данные» на защите."""

from collections import Counter

from datapipe.schema import CATEGORIES, TARGET_IDS, Record


def _pct(a: int, b: int) -> str:
    return f"{a} ({100 * a / b:.1f}%)" if b else "0"


def section(name: str, raw: list[Record], final: list[Record]) -> str:
    n = len(raw)
    labeled = [r for r in final if r.labels is not None]  # метки — по итоговому набору
    groups = Counter(r.group_id for r in raw)
    dup_groups = [g for g, c in groups.items() if c > 1]
    conflict_groups = {r.group_id for r in raw if r.label_conflict}
    issues = Counter(i for r in raw for i in r.issues)
    lines = [
        f"## {name}",
        "",
        f"- записей: {n}; после очистки и дедупликации: {len(final)}",
        f"- групп дублей: {len(dup_groups)} (строк в них: {sum(groups[g] for g in dup_groups)}), "
        f"с противоречивым эталоном: {len(conflict_groups)}",
        f"- пересечение с другими наборами: {_pct(sum(bool(r.in_other_set) for r in raw), n)}",
        f"- с латиницей внутри русских слов: {_pct(sum(r.stats.get('mixed_words', 0) > 0 for r in raw), n)}",
        f"- с эмодзи: {_pct(sum(r.stats.get('emoji', 0) > 0 for r in raw), n)}",
        f"- с перечнем ключевых слов (kw_list): {_pct(sum(r.stats.get('kw_list_lines', 0) > 0 for r in raw), n)}",
        f"- средняя длина: {sum(r.stats.get('len_raw', 0) for r in raw) / max(n, 1):.0f} → "
        f"{sum(r.stats.get('len_norm', 0) for r in raw) / max(n, 1):.0f} символов после нормализации",
    ]
    mcs = Counter(r.mc_id for r in raw)
    lines.append(f"- исходные mcId: {dict(sorted(mcs.items()))}")
    if issues:
        lines.append("- проблемы: " + "; ".join(f"{k} — {v}" for k, v in issues.most_common()))
    if labeled:
        m = len(labeled)
        card = Counter(len(r.labels or ()) for r in labeled)
        lines += [
            f"- эталон (по итоговым {m} записям): пустой {_pct(card[0], m)}; меток на запись: {sum(k * v for k, v in card.items()) / m:.2f}",
            "",
            "| mcId | категория | записей | доля |",
            "|---|---|---|---|",
        ]
        for mc in TARGET_IDS:
            c = sum(mc in (r.labels or ()) for r in labeled)
            lines.append(f"| {mc} | {CATEGORIES[mc]} | {c} | {100 * c / m:.1f}% |")
    if final and final[0].fold >= 0:
        folds = Counter(r.fold for r in final)
        lines.append(f"\nФолды (строк): {dict(sorted(folds.items()))}")
    return "\n".join(lines) + "\n"


def build_report(sections: dict[str, tuple[list[Record], list[Record]]], meta: dict) -> str:
    head = [
        "# Отчёт о данных",
        "",
        f"Версия пайплайна: {meta['version']}. Параметры: {meta['options']}",
        "",
    ]
    return "\n".join(head) + "\n".join(section(n, raw, fin) for n, (raw, fin) in sections.items())
