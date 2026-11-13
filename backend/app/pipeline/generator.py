"""Генерация черновиков.

extractive — собирает текст из предложений исходника, где упомянута услуга категории, плюс
общие условия работы (договор, смета, сроки), если они есть в исходнике. Ничего не выдумывает,
но текст бывает неровным.

llm — переписывает эти же предложения через OpenAI-совместимый API с запретом добавлять факты.
При ошибке LLM откатывается к extractive.
"""

import json
import logging
import re

import httpx

from app.categories import CATEGORIES, DEFAULT_TITLES
from app.config import settings
from app.pipeline.rules import COMPILED, Detection, split_sentences

log = logging.getLogger(__name__)

CONDITIONS = re.compile(r"договор|смет|согласу|срок|материал", re.IGNORECASE)
MAX_SERVICE_SENTENCES = 5


def _other_category_hits(sentence: str, target: int) -> bool:
    return any(rx.search(sentence) for mc, rx in COMPILED.items() if mc != target)


CLAUSE_SPLIT = re.compile(r"\s*[,;]\s*")


def _own_clauses(sentence: str, target: int) -> str:
    """Из смешанного предложения оставляет только части про целевую категорию."""
    rx = COMPILED[target]
    parts = [
        c for c in CLAUSE_SPLIT.split(sentence.rstrip(".!?")) if rx.search(c) and not _other_category_hits(c, target)
    ]
    return ", ".join(parts)


def extractive(det: Detection, description: str) -> tuple[str, str]:
    # Сначала предложения только про эту категорию, затем — части смешанных предложений.
    pure = [s for s in det.sentences if not _other_category_hits(s, det.mc_id)]
    mixed = [c for c in (_own_clauses(s, det.mc_id) for s in det.sentences if s not in pure) if c]
    body = (pure + mixed)[:MAX_SERVICE_SENTENCES]
    conditions = [
        s
        for s in split_sentences(description)
        if CONDITIONS.search(s) and s not in body and not any(rx.search(s) for rx in COMPILED.values())
    ][:2]
    sentences = [s if s.endswith((".", "!", "?")) else s + "." for s in body + conditions]
    text = " ".join(s[0].upper() + s[1:] for s in sentences)
    return DEFAULT_TITLES[det.mc_id], text


PROMPT = """Ты пишешь черновик объявления для Авито Услуг в категории «{category}».
Используй ТОЛЬКО сведения из фрагментов ниже. Нельзя добавлять виды работ, цены, гарантии,
опыт и условия, которых нет во фрагментах. Не упоминай другие категории работ, исходное
объявление и то, что услуга выделена из комплексного предложения. Не утверждай, что услугу
можно заказать отдельно, если этого нет во фрагментах.

Фрагменты:
{fragments}

Ответь JSON: {{"title": "заголовок до 50 символов", "text": "текст 1–4 предложения"}}"""


async def llm(det: Detection, description: str, client: httpx.AsyncClient) -> tuple[str, str]:
    _, base_text = extractive(det, description)
    prompt = PROMPT.format(category=CATEGORIES[det.mc_id], fragments=base_text)
    resp = await client.post(
        f"{settings.llm_base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {settings.llm_api_key}"},
        json={
            "model": settings.llm_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        },
        timeout=settings.llm_timeout_s,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    data = json.loads(content[content.find("{") : content.rfind("}") + 1])
    return str(data["title"]).strip(), str(data["text"]).strip()


def llm_enabled() -> bool:
    return settings.generator == "llm" and bool(settings.llm_base_url and settings.llm_model)


async def generate(det: Detection, description: str, client: httpx.AsyncClient | None) -> tuple[str, str]:
    if llm_enabled() and client is not None:
        try:
            return await llm(det, description, client)
        except Exception:  # noqa: BLE001 — любая ошибка LLM: откат к extractive
            log.exception("LLM-генерация не удалась для mcId=%s, использую extractive", det.mc_id)
    return extractive(det, description)
