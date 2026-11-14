"""Сборка самодостаточной HTML-страницы отчёта (без внешних библиотек и файлов)."""

from html import escape

CSS = """
:root{color-scheme:light;--bg:#f6f5f2;--surface:#fcfcfb;--line:#e4e2dc;--text:#0b0b0b;--text2:#52514e;--muted:#85837c;
--s1:#2a78d6;--s2:#eb6834;--good:#0b7a3b;--warn:#a05a00;--track:#eeece6}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#111110;--surface:#1a1a19;--line:#32312e;--text:#f0efec;
--text2:#c3c2b7;--muted:#8d8b83;--s1:#3987e5;--s2:#d95926;--good:#4cc27e;--warn:#e0a04a;--track:#262624}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1040px;margin:0 auto;padding:32px 20px 80px}
h1{font-size:28px;line-height:1.2;margin:0 0 6px}h2{font-size:21px;margin:44px 0 6px}h3{font-size:15px;margin:0 0 12px}
p{margin:6px 0 12px;max-width:78ch}.lead{color:var(--text2)}.muted{color:var(--muted);font-size:13px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:18px 20px;margin:14px 0}
.grid{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}.grid .card{margin:0}
.tiles{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));margin:20px 0}
.tile{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tile b{display:block;font-size:26px;line-height:1.15;font-variant-numeric:tabular-nums}.tile span{color:var(--text2);font-size:13px}
.take{border-left:3px solid var(--s1);padding:2px 0 2px 12px;margin:14px 0;max-width:78ch}
.legend{display:flex;gap:16px;font-size:13px;color:var(--text2);margin:0 0 10px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px}
.row{display:grid;grid-template-columns:minmax(120px,230px) 1fr;gap:12px;align-items:center;margin:9px 0}
.row .lab{font-size:13px;color:var(--text2);text-align:right}
.bars{display:grid;gap:2px}.bar{display:flex;align-items:center;gap:8px;height:14px}
.bar div{height:12px;border-radius:0 4px 4px 0;min-width:2px}.bar span{font-size:12px;color:var(--text2);font-variant-numeric:tabular-nums}
.bar:hover div{filter:brightness(1.12)}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:12px;color:var(--text2);font-weight:600}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
tr.alt td{color:var(--text2)}.scroll{overflow-x:auto}
code,.mono{font:13px ui-monospace,Consolas,monospace}.pill{display:inline-block;border:1px solid var(--line);border-radius:10px;padding:0 7px;font-size:12px;margin:1px 2px 1px 0;white-space:nowrap}
.up{color:var(--good)}.dn{color:var(--warn)}nav{font-size:13px;margin:14px 0}nav a{color:var(--s1);margin-right:14px;text-decoration:none}
"""

e = escape


def bars(rows: list[tuple[str, list[tuple[str, float, str]]]], vmax: float, unit: str = "%") -> str:
    """rows: (подпись, [(серия, значение, css-цвет)])."""
    out = []
    for label, series in rows:
        inner = "".join(
            f'<div class="bar"><span>{e(s)}: нет случаев</span></div>'
            if v is None
            else f'<div class="bar" title="{e(label)} — {e(s)}: {v:g}{unit}"><div style="width:{max(v, 0) / vmax * 86:.1f}%;'
            f'background:var({c})"></div><span>{v:g}{unit}</span></div>'
            for s, v, c in series
        )
        out.append(f'<div class="row"><div class="lab">{e(label)}</div><div class="bars">{inner}</div></div>')
    return "".join(out)


LEGEND = '<div class="legend"><span><i style="background:var(--s1)"></i>train</span><span><i style="background:var(--s2)"></i>test</span></div>'


def table(head: list[str], rows: list[list], num: set[int] = frozenset(), alt: set[int] = frozenset()) -> str:
    th = "".join(f'<th class="{"num" if i in num else ""}">{h}</th>' for i, h in enumerate(head))
    body = "".join(
        f'<tr class="{"alt" if k in alt else ""}">'
        + "".join(f'<td class="{"num" if i in num else ""}">{c}</td>' for i, c in enumerate(r))
        + "</tr>"
        for k, r in enumerate(rows)
    )
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def pills(ids) -> str:
    return "".join(f'<span class="pill">{i}</span>' for i in ids) or '<span class="muted">пусто</span>'


def tile(value, label) -> str:
    return f'<div class="tile"><b>{value}</b><span>{label}</span></div>'


def n(x: int) -> str:
    return f"{x:,}".replace(",", "\u00a0")


def render(a: dict, abl: list[dict], meta: dict) -> str:
    cats, comp, d, tn, trn = a["categories"], a["composition"], a["dups"], a["test_noise"], a["train_noise"]
    dtr, dte = d["train"], d["test"]
    two = lambda tr, te: [("train", tr, "--s1"), ("test", te, "--s2")]  # noqa: E731
    h: list[str] = []
    w = h.append

    w(f"<h1>Данные хакатона: что нашли и что с этим сделали</h1><p class='lead'>Аудит наборов организаторов, "
      f"решения по предобработке и их влияние на метрику. Отчёт собран автоматически "
      f"(<code>python src/eda_report.py</code>), пайплайн данных v{e(meta['version'])}.</p>")  # fmt: skip
    w('<nav><a href="#s1">1. Состав</a><a href="#s2">2. Дубли</a><a href="#s3">3. Шум разметки</a>'
      '<a href="#s4">4. Текст</a><a href="#s5">5. Трудные случаи</a><a href="#s6">6. Решения и эффект</a></nav>')  # fmt: skip
    w('<div class="tiles">'
      + tile(f"{n(dtr['n'])} → {n(dtr['unique'])}", "записей train → уникальных текстов")
      + tile(f"{dtr['max_copies']}×", "повторяется самое частое объявление train")
      + tile(f"{tn['conflict_groups']} из {dte['dup_groups']}", "групп дублей test размечены по-разному")
      + tile(f"{tn['ceiling']:.2f}", "потолок micro-F1 на public test из-за шума")
      + tile(f"{abl[0]['official']:.2f} → {abl[1]['official']:.2f}", "micro-F1 той же модели после дедупликации")
      + "</div>")  # fmt: skip

    # 1 --------------------------------------------------------------------------------
    c_tr, c_te = comp["train"], comp["test"]
    w('<h2 id="s1">1. Состав наборов и сдвиг между train и test</h2>')
    w("<p>Сравниваем уникальные тексты train с test. Исходная микрокатегория везде 101, цели — 102–106.</p>")
    w('<div class="grid"><div class="card"><h3>Доля объявлений с категорией в эталоне</h3>' + LEGEND
      + bars([(f"{mc} {cats[mc]}", two(c_tr["label_pct"][mc], c_te["label_pct"][mc])) for mc in cats], 100)
      + '</div><div class="card"><h3>Сколько категорий в эталоне одного объявления</h3>' + LEGEND
      + bars([(f"{k} категорий" if k != 1 else "1 категория", two(c_tr["card_pct"][k], c_te["card_pct"][k])) for k in range(6)], 100)
      + "</div></div>")  # fmt: skip
    w(table(["", "train (уникальные)", "test"], [
        ["Записей", n(c_tr["n"]), n(c_te["n"])],
        ["Пустой эталон (черновики не нужны)", f"{c_tr['empty_pct']}%", f"{c_te['empty_pct']}%"],
        ["Категорий на объявление, в среднем", c_tr["labels_per_record"], c_te["labels_per_record"]],
        ["Длина описания: медиана / 90-й перцентиль, симв.", f"{n(c_tr['len_median'])} / {n(c_tr['len_p90'])}",
         f"{n(c_te['len_median'])} / {n(c_te['len_p90'])}"],
    ], num={1, 2}))  # fmt: skip
    w(f"<p class='take'><b>Вывод.</b> Train размечен «щедрее» теста: пустой эталон у {c_tr['empty_pct']}% объявлений против "
      f"{c_te['empty_pct']}%, категорий в среднем {c_tr['labels_per_record']} против {c_te['labels_per_record']}. Модель, "
      f"обученная на train, будет предлагать лишние черновики, поэтому пороги нельзя подбирать только на train.</p>")  # fmt: skip

    # 2 --------------------------------------------------------------------------------
    w('<h2 id="s2">2. Дубли и утечки</h2>')
    w("<p>Три уровня: точные дубли (текст совпадает после нормализации), почти-дубли (один шаблон с мелкими правками, "
      "сходство ≥ 0.9) и пересечение train с test.</p>")  # fmt: skip
    w(table(["Шаг", "train", "test"], [
        ["Записей в исходном файле", n(dtr["n"]), n(dte["n"])],
        ["Уникальных текстов", n(dtr["unique"]), n(dte["unique"])],
        ["Групп точных дублей (строк в них)", f"{n(dtr['dup_groups'])} ({n(dtr['dup_rows'])})", f"{dte['dup_groups']} ({dte['dup_rows']})"],
        ["Шаблонов с несколькими вариантами текста (текстов в них)", f"{dtr['near_clusters']} ({n(dtr['near_texts'])})",
         f"{dte['near_clusters']} ({dte['near_texts']})"],
        ["Независимых шаблонов всего", n(dtr["clusters"]), n(dte["clusters"])],
        ["Текстов, совпадающих с другим набором: точно / почти", f"{dtr['exact_overlap']} / {dtr['near_overlap']}",
         f"{dte['exact_overlap']} / {dte['near_overlap']}"],
        ["<b>Осталось после очистки</b>", f"<b>{n(dtr['final'])}</b>", f"<b>{n(dte['final'])}</b> (не фильтруется)"],
    ], num={1, 2}))  # fmt: skip
    w('<div class="card"><h3>Самые растиражированные объявления train</h3>'
      + bars([(t["title"][:60], [("копий", t["copies"], "--s1")]) for t in dtr["top"]], dtr["top"][0]["copies"], unit="")
      + "</div>")  # fmt: skip
    w(f"<p class='take'><b>Вывод.</b> Больше половины train — копии: реальных текстов {n(dtr['unique'])}, а независимых "
      f"шаблонов около {n(dtr['clusters'])}. Одно объявление повторено {dtr['max_copies']} раз и перетягивало обучение на себя. "
      f"{dte['exact_overlap'] + dte['near_overlap']} текстов test есть в train точно или почти — без их удаления оценка "
      f"на test завышается запоминанием. Дубли схлопываем, пересечения убираем из train, а фолды режем по шаблонам.</p>")  # fmt: skip

    # 3 --------------------------------------------------------------------------------
    w('<h2 id="s3">3. Шум разметки</h2>')
    w(f"<h3>Test: одинаковый текст — разные эталоны</h3><p>В {tn['conflict_groups']} группах дублей ({tn['conflict_rows']} "
      f"строк из {dte['n']}) копии одного и того же текста размечены по-разному. Модель отвечает на одинаковый текст "
      f"одинаково, поэтому даже идеальное решение наберёт на этом наборе не больше <b>{tn['ceiling']:.3f}</b> micro-F1.</p>")  # fmt: skip
    w(table(["Объявление", "Копий", "Варианты эталона (сколько копий)", "По большинству"], [
        [e(c["title"][:70]), c["copies"],
         "<br>".join(f"{pills(v['labels'])} × {v['n']}" for v in c["variants"]), pills(c["consensus"])]
        for c in tn["conflicts"]
    ], num={1}))  # fmt: skip
    per = trn["per_class"]
    w(f"<h3 style='margin-top:26px'>Train: сомнительные метки автоматической разметки</h3><p>Метка считается сомнительной, "
      f"только если с ней не согласны оба независимых сигнала: словарь услуг и модель, обученная на других фолдах. "
      f"Таких записей {trn['records']} из {n(trn['n'])} ({100 * trn['records'] / trn['n']:.1f}%). Кроме того, в "
      f"{dtr['near_label_conflicts']} шаблонах варианты одного текста размечены по-разному.</p>")  # fmt: skip
    w('<div class="card"><h3>Сомнительные метки по категориям, записей</h3><div class="legend">'
      '<span><i style="background:var(--s1)"></i>метка есть, услуга в тексте не названа</span>'
      '<span><i style="background:var(--s2)"></i>метки нет, услуга явно названа</span></div>'
      + bars([(f"{mc} {cats[mc]}", [("вероятно лишняя", per[mc]["extra"], "--s1"), ("вероятно пропущена", per[mc]["missing"], "--s2")])
              for mc in cats], max(max(v.values()) for v in per.values()) or 1, unit="")
      + "</div>")  # fmt: skip
    w(table(["Пометка", "Эталон", "Фрагмент текста"], [
        [f"<span class='mono'>{x['flag']}</span>", pills(x["labels"]), e(x["text"])] for x in trn["examples"]
    ]))  # fmt: skip
    w("<p class='take'><b>Вывод.</b> Шум test нам не исправить, но его нужно учитывать: рядом с официальной метрикой считаем "
      "метрику по эталону большинства, а разницу в 0.01–0.02 между моделями не считаем значимой. Сомнительные метки train "
      "не удаляем молча: помечаем, исправляем по двум сигналам и отдаём на переразметку LLM (<code>relabel.py</code>).</p>")  # fmt: skip

    # 4 --------------------------------------------------------------------------------
    q = a["quality"]
    w('<h2 id="s4">4. Качество текста</h2><p>Доля объявлений, в которых встречается особенность.</p>')
    w('<div class="card">' + LEGEND + bars([(k, two(q["train"][k], q["test"][k])) for k in q["train"]], 100) + "</div>")
    w(table(["До нормализации", "После"], [[e(x["raw"]), e(x["norm"])] for x in a["norm_examples"]]))
    w("<p class='take'><b>Вывод.</b> Латинские буквы внутри русских слов («Peмонт») — обход модерации: поиск по словам такие "
      "слова не видит. Нормализация возвращает кириллицу, убирает невидимые символы и значки и сохраняет позиции в исходном "
      "тексте для подсветки. Перечни ключевых слов не вырезаем — см. раздел 5.</p>")  # fmt: skip

    # 5 --------------------------------------------------------------------------------
    w('<h2 id="s5">5. Трудные случаи: упоминание ≠ предложение услуги</h2>')
    w("<p>Для каждой пары «объявление — категория, названная в тексте» смотрим, в каком контексте она названа и как "
      "часто такая категория действительно стоит в эталоне.</p>")  # fmt: skip
    ht, hs = a["hard"]["train"], a["hard"]["test"]
    w('<div class="card"><h3>Как часто названная категория есть в эталоне</h3>' + LEGEND
      + bars([(x["name"], two(x["label_pct"] if x["n"] else None, y["label_pct"] if y["n"] else None)) for x, y in zip(ht, hs, strict=True)], 100) + "</div>")  # fmt: skip
    w(table(["Контекст упоминания", "train: случаев", "в эталоне", "test: случаев", "в эталоне"], [
        [x["name"], n(x["n"]), f"{x['label_pct']}%", y["n"], f"{y['label_pct']}%" if y["n"] else "—"] for x, y in zip(ht, hs, strict=True)
    ], num={1, 2, 3, 4}))  # fmt: skip
    mr = a["mention_recall"]
    w("<p>Обратная проверка: какую долю меток эталона словарь услуг вообще находит в тексте.</p>")
    w(
        '<div class="card">'
        + LEGEND
        + bars([(f"{mc} {cats[mc]}", two(mr["train"][mc], mr["test"][mc])) for mc in cats], 100)
        + "</div>"
    )
    pr_t, ng_t = ht[2], ht[3]
    w(f"<p class='take'><b>Вывод.</b> Слова в тексте недостаточно: решает контекст. Обычное упоминание подтверждается "
      f"эталоном в {hs[0]['label_pct']}% случаев на test (на train — {ht[0]['label_pct']}%: ещё одно проявление «щедрой» "
      f"разметки). Перечень ключевых слов — не мусор: категория из него есть в эталоне в {hs[1]['label_pct']}% случаев на "
      f"test, как и обычное упоминание, поэтому мы его размечаем, а не вырезаем. Отрицание почти всегда снимает категорию "
      f"({ng_t['label_pct']}% на train), но таких случаев всего {ng_t['n']} в train и {hs[3]['n']} в test; упоминаний только "
      f"профессии — {pr_t['n']} и {hs[2]['n']}. Модели не на чем этому учиться — нужна прицельная синтетика. Штукатурку (102) "
      f"словарь находит хуже остальных ({mr['test'][102]}% меток test): разметка относит к ней «выравнивание стен» и "
      f"«черновые работы».</p>")  # fmt: skip

    # 6 --------------------------------------------------------------------------------
    w('<h2 id="s6">6. Решения и их влияние на метрику</h2>')
    w(table(["Что нашли", "Что сделали", "Почему"], [
        ["Точные дубли в train", "Оставили один экземпляр", "Копии не добавляют информации и смещают модель к растиражированным шаблонам"],
        ["Почти-дубли (шаблоны)", "Оставили, но фолды режем по шаблонам; вес записи = 1 / размер шаблона",
         "Варианты шаблона иногда отличаются услугами, но в проверке и обучении одновременно быть не должны"],
        ["Тексты train, совпадающие с test", "Убрали из train (точные и почти)", "Иначе test измеряет запоминание, а не качество"],
        ["Дубли и противоречия в test", "Ничего не удаляем; считаем вторую метрику по эталону большинства", "Test — линейка организаторов, менять её нельзя"],
        ["Сомнительные метки train", "Помечаем; исправление — по двум сигналам или переразметкой LLM", "Удалять вслепую нельзя: часть «сомнительных» — как раз трудные случаи"],
        ["Латиница, невидимые символы, значки", "Нормализуем с сохранением позиций", "Иначе часть услуг не находится; позиции нужны для подсветки"],
        ["Перечни ключевых слов", "Размечаем как тип строки, не вырезаем", "Категории из них чаще есть в эталоне, чем нет"],
    ]))  # fmt: skip
    w("<h3 style='margin-top:26px'>Одна и та же модель на разных вариантах train</h3><p>TF-IDF + логистическая регрессия, "
      "порог 0.5, оценка на public test. «Согласованный» — эталон по большинству среди копий; «новые тексты» — только "
      f"{abl[0]['n_unseen']} объявлений test, у которых нет копии в исходном train.</p>")  # fmt: skip
    base = abl[0]

    def cell(r, k):  # noqa: E306
        dv = r[k] - base[k]
        return f"{r[k]:.3f}" + (f" <span class='{'up' if dv > 0 else 'dn'}'>{dv:+.3f}</span>" if r is not base else "")

    w(table(["Вариант train", "Записей", "micro-F1", "согласованный", "новые тексты"], [
        [f"{e(r['name'])}<br><span class='muted'>{e(r['note'])}</span>", n(r["n_train"]), cell(r, "official"), cell(r, "consensus"), cell(r, "unseen")]
        for r in abl
    ], num={1, 2, 3, 4}, alt={i for i, r in enumerate(abl) if r["name"].startswith("вариант")}))  # fmt: skip
    best = abl[1]
    w(
        f"<p class='take'><b>Вывод.</b> Основной эффект даёт удаление точных дублей: {base['official']:.3f} → {best['official']:.3f} "
        f"по официальному эталону и {base['unseen']:.3f} → {best['unseen']:.3f} на новых текстах. Остальные шаги меняют результат "
        f"в пределах шума набора из {dte['n']} объявлений (±0.01): удаление пересечений с test и фолды по шаблонам нужны "
        f"не ради прироста, а чтобы оценка не завышалась запоминанием. Автоисправление сомнительных меток затрагивает около "
        f"2% записей и на метрику почти не влияет — надёжнее отдать их на переразметку LLM.</p>"
    )
    w(f"<p class='muted'>Параметры сборки: {e(str(meta['options']))}</p>")

    return (f'<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>Данные хакатона: аудит и решения</title><style>{CSS}</style></head><body><main>{''.join(h)}</main></body></html>")  # fmt: skip
