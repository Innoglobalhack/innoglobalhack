"""Базовый классификатор на правилах.

Ищет упоминания услуг по шаблонам из справочника микрокатегорий и снимает те, что стоят
под отрицанием («не выполняем», «кроме»). Это опорная версия: быстрая, бесплатная и
объяснимая — её удобно сравнивать с моделью и использовать как запасной вариант.
"""

import re
from dataclasses import dataclass, field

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
    parts = (BULLET.sub("", s).strip() for s in SENTENCE_SPLIT.split(text))
    return [p for p in parts if p]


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


def classify(description: str, source_mc: int) -> RuleResult:
    detections: dict[int, Detection] = {}
    injections: list[str] = []
    for sentence in split_sentences(description):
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
                if m.group(0) not in det.quotes:
                    det.quotes.append(m.group(0))
            if sentence not in det.sentences:
                det.sentences.append(sentence)
    return RuleResult(detections=detections, injections=injections)
