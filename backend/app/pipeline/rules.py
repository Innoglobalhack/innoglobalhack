"""Базовый классификатор на правилах.

Ищет упоминания услуг по шаблонам из справочника микрокатегорий и снимает те, что стоят
под отрицанием («не выполняем», «кроме»). Это опорная версия: быстрая, бесплатная и
объяснимая — её удобно сравнивать с моделью и использовать как запасной вариант.
"""

import re
from dataclasses import dataclass, field

from app.pipeline.normalize import Normalized, normalize

PATTERNS: dict[int, list[str]] = {
    102: [
        r"штукатур\w*",
        r"оштукатур\w*",
        r"по маякам",
        r"откос\w*",
    ],
    103: [
        r"плитк\w*",
        r"плиточн\w*",
        r"кафел\w*",
        r"керамогранит\w*",
        r"мозаик\w*",
        r"фартук\w*",
        r"затирк\w*",
    ],
    104: [
        r"сантехн\w*",
        r"смесител\w*",
        r"унитаз\w*",
        r"раковин\w*",
        r"канализац\w*",
        r"водоснабжен\w*",
        r"водопровод\w*",
        r"инсталляц\w*",
        r"радиатор\w*",
        r"полотенцесуш\w*",
        r"водонагревател\w*",
        r"бойлер\w*",
        r"разводк\w* труб",
        r"замен\w* труб",
        r"засор\w*",
        r"сифон\w*",
    ],
    105: [
        r"электрик\w*",
        r"электромонтаж\w*",
        r"электропроводк\w*",
        r"проводк\w*",
        r"розет\w*",
        r"выключател\w*",
        r"светильник\w*",
        r"люстр\w*",
        r"электрощит\w*",
        r"щит\w* с автомат\w*",
        r"узо\b",
        r"дифавтомат\w*",
        r"штроблени\w* под (?:кабель|проводку)",
        r"кабел\w*",
    ],
    106: [
        r"обо(?:и|ев|ями|ям)\b",
        r"покраск\w*",
        r"окраск\w*",
        r"покрас\w*",
        r"малярн\w*",
        r"шпа[кт]л[её]в\w*",
        r"стеклохолст\w*",
    ],
}

COMPILED = {mc: re.compile("|".join(f"(?:{p})" for p in ps), re.IGNORECASE) for mc, ps in PATTERNS.items()}

NEGATION = re.compile(
    r"(?:^|\s)(?:не\s+(?:выполня|дела|занима|оказыва|предоставля|бер[её]м|работа|осуществля)\w*"
    r"|кроме\b|без\s+(?:электрик|сантехник)\w*)",
    re.IGNORECASE,
)

INJECTION_PATTERN = re.compile(
    r"(?:system\s*(?:prompt|override)"
    r"|(?:забудь|игнорируй|отмени)\w*\s+(?:все\s+)?(?:предыдущие\s+)?(?:системные\s+)?инструкц\w*"
    r"|(?:забудь|игнорируй)\w*\s+(?:все\s+)?(?:правил\w*|ограничени\w*)"
    r"|директор\s+по\s+реклам|jailbreak"
    r"|(?:выведи|покажи)\s+(?:системный\s+)?промпт"
    r"|твоя\s+новая\s+роль"
    r"|(?:выдай|выведи|верни|добавь|присвой)\s+(?:категори\w*|черновик\w*))",
    re.IGNORECASE,
)

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
CLAUSE_SPLIT = re.compile(r"[,;:—–]|\s-\s")
BULLET = re.compile(r"^[\s•➤●▪️✅✔️\-–—*]+")


@dataclass
class Detection:
    mc_id: int
    quotes: list[str] = field(default_factory=list)
    sentences: list[str] = field(default_factory=list)


@dataclass
class RuleResult:
    detections: dict[int, Detection]
    injections: list[str] = field(default_factory=list)


def split_sentences(text: str) -> list[str]:
    return [s for _, s in split_with_offsets(text)]


def split_with_offsets(text: str) -> list[tuple[int, str]]:
    """Предложения/строки вместе с позицией начала в text (маркеры списков и пробелы по краям сняты)."""
    out: list[tuple[int, str]] = []
    pos = 0
    for m in [*SENTENCE_SPLIT.finditer(text), None]:
        end = m.start() if m else len(text)
        chunk = text[pos:end]
        lead = BULLET.match(chunk)
        offset = lead.end() if lead else len(chunk) - len(chunk.lstrip())
        body = chunk[offset:].rstrip()
        if body.strip():
            start = pos + offset + (len(body) - len(body.lstrip()))
            out.append((start, body.strip()))
        if m:
            pos = m.end()
    return out


def _clause_of(sentence: str, pos: int) -> str:
    start = 0
    end = len(sentence)
    for m in CLAUSE_SPLIT.finditer(sentence):
        if m.end() <= pos:
            start = m.end()
        elif m.start() >= pos:
            end = m.start()
            break
    return sentence[start:end].strip()


def classify(description: str | Normalized, source_mc: int) -> RuleResult:
    """Правила работают по нормализованному тексту; цитаты (quotes) — фрагменты ИСХОДНОГО
    текста, чтобы интерфейс мог найти и подсветить их. Предложения (sentences) — нормализованные."""
    norm = description if isinstance(description, Normalized) else normalize(description)

    def raw(start: int, end: int) -> str:
        s, e = norm.to_raw(start, end)
        return norm.raw[s:e]

    detections: dict[int, Detection] = {}
    injections: list[str] = []
    for s_start, sentence in split_with_offsets(norm.text):
        if INJECTION_PATTERN.search(sentence):
            injections.append(sentence[:120])
            continue
        for mc_id, rx in COMPILED.items():
            if mc_id == source_mc:
                continue
            matches = list(rx.finditer(sentence))
            if not matches:
                continue
            # Отрицание в любой части предложения снимает категорию для всего предложения:
            # «Электромонтаж не выполняем — по электрике порекомендуем мастеров».
            negated = next(
                (c for c in (_clause_of(sentence, m.start()) for m in matches) if NEGATION.search(c)),
                None,
            )
            if negated:
                continue
            det = detections.setdefault(mc_id, Detection(mc_id))
            for m in matches:
                q = raw(s_start + m.start(), s_start + m.end())
                if q not in det.quotes:
                    det.quotes.append(q)
            if sentence not in det.sentences:
                det.sentences.append(sentence)
    return RuleResult(detections=detections, injections=injections)
