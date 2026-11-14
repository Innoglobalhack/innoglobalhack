"""Нормализация текста объявления.

Что исправляет (всё найдено в train/test, см. docs в проекте):
- латинские буквы-двойники внутри русских слов: «Peмонт», «cтeн», «ПOД» (~6% объявлений);
- литеральные escape-последовательности «\\u2028», «\\n» вместо переводов строк;
- невидимые символы: word joiner, zero-width, BOM, variation selectors, keycap, hangul filler;
- неразрывные и прочие «особые» пробелы, разделители строк U+2028/U+2029;
- эмодзи и декоративные маркеры (✅ ➤ ● 🔹) — заменяются пробелом, чтобы не склеивать слова;
- разложенные «й»/«ё» (и + U+0306), ударения U+0301;
- ё → е (регистр сохраняется);
- повторные пробелы и пустые строки.

Регистр не меняется: правила и модели сами решают, приводить ли к нижнему.

Каждый символ результата помнит позицию в исходнике (`Normalized.index`), поэтому найденные в
нормализованном тексте фразы можно точно подсветить в исходном объявлении.
"""

import re
import unicodedata
from dataclasses import dataclass

# Латиница → кириллица. Только буквы, которые реально встречаются как двойники в данных.
HOMOGLYPHS = str.maketrans(
    {
        "a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х", "y": "у",
        "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "K": "К", "M": "М",
        "O": "О", "P": "Р", "T": "Т", "X": "Х", "Y": "У",
    }
)  # fmt: skip
CYR = re.compile(r"[а-яёА-ЯЁ]")
LAT = re.compile(r"[a-zA-Z]")
WORD = re.compile(r"\w+")
SINGLE = {"c", "o", "a", "y", "C", "O", "A", "Y", "B"}  # однобуквенные слова-двойники перед русским словом

# Невидимые символы — удаляем.
DROP = set("​‌‍‎‏⁠﻿︎️⃣ㅤ́­")
# Особые пробелы → обычный пробел; разделители строк → \n.
SPACES = set("       　\t\x0b\x0c")
NEWLINES = set("  \r\x85")
# Литеральные escape-последовательности в тексте.
ESCAPES = re.compile(r"\\u2028|\\u2029|\\n|\\r")


@dataclass
class Normalized:
    raw: str
    text: str
    index: list[int]  # index[i] — позиция в raw символа text[i]; index[len(text)] == len(raw)

    def to_raw(self, start: int, end: int) -> tuple[int, int]:
        """Переводит span [start, end) нормализованного текста в span исходного."""
        if start >= end:
            p = self.index[start]
            return p, p
        return self.index[start], self.index[end - 1] + 1


def _is_decor(ch: str) -> bool:
    """Эмодзи, пиктограммы, стрелки, маркеры списков, private use."""
    cat = unicodedata.category(ch)
    return cat in ("So", "Cs", "Co", "Cn") or ch in "•●▪▫◦‣⁃"


def _char_pass(raw: str) -> tuple[list[str], list[int]]:
    """Посимвольная очистка с сохранением позиций."""
    out: list[str] = []
    idx: list[int] = []
    i, n = 0, len(raw)
    while i < n:
        m = ESCAPES.match(raw, i) if raw[i] == "\\" else None
        if m:
            out.append("\n")
            idx.append(i)
            i = m.end()
            continue
        ch = raw[i]
        if ch in DROP:
            pass
        elif ch == "̆" and out and out[-1] in "иИ":  # и + бреве → й
            out[-1] = "й" if out[-1] == "и" else "Й"
        elif ch == "̈" and out and out[-1] in "еЕ":  # е + диерезис → ё (→ е ниже)
            pass
        elif ch in SPACES:
            out.append(" ")
            idx.append(i)
        elif ch in NEWLINES:
            out.append("\n")
            idx.append(i)
        elif _is_decor(ch):
            out.append(" ")
            idx.append(i)
        elif unicodedata.category(ch) == "Mn":  # прочие комбинируемые знаки
            pass
        else:
            out.append("е" if ch == "ё" else "Е" if ch == "Ё" else ch)
            idx.append(i)
        i += 1
    return out, idx


def _fix_homoglyphs(chars: list[str]) -> None:
    """В словах, где есть и кириллица, и латиница, латинские двойники меняются на кириллицу."""
    s = "".join(chars)
    for m in WORD.finditer(s):
        w = m.group(0)
        if CYR.search(w) and LAT.search(w):
            fixed = w.translate(HOMOGLYPHS)
            for k, ch in enumerate(fixed):
                chars[m.start() + k] = ch
        elif w in SINGLE and CYR.match(s, m.end() + 1) and s[m.end() : m.end() + 1] == " ":
            chars[m.start()] = w.translate(HOMOGLYPHS)  # предлог/союз латиницей: «c нуля», «o ремонте»


def _squeeze(chars: list[str], idx: list[int]) -> tuple[list[str], list[int]]:
    """Схлопывает пробелы, убирает пробелы у краёв строк, оставляет не больше одной пустой строки."""
    out: list[str] = []
    oidx: list[int] = []
    for ch, p in zip(chars, idx, strict=True):
        if ch == " ":
            if not out or out[-1] in " \n":
                continue
        elif ch == "\n":
            while out and out[-1] == " ":
                out.pop()
                oidx.pop()
            if len(out) >= 2 and out[-1] == "\n" and out[-2] == "\n":
                continue
            if not out:
                continue
        out.append(ch)
        oidx.append(p)
    while out and out[-1] in " \n":
        out.pop()
        oidx.pop()
    return out, oidx


def normalize(raw: str) -> Normalized:
    chars, idx = _char_pass(raw or "")
    _fix_homoglyphs(chars)
    chars, idx = _squeeze(chars, idx)
    idx.append(len(raw or ""))
    return Normalized(raw=raw or "", text="".join(chars), index=idx)


def normalize_text(raw: str) -> str:
    return normalize(raw).text
