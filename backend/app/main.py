import asyncio
import hashlib
import logging
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.categories import CATEGORIES
from app.config import settings
from app.pipeline import rules
from app.pipeline.generator import generate, llm_enabled
from app.postprocess import sanitize_drafts
from app.schemas import Draft, Evidence, Meta, ProcessRequest, ProcessResponse, Rejection

NEGATION_REASON = "Отрицание: исполнитель не оказывает эту услугу"

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)
_CACHE: dict[str, ProcessResponse] = {}


def _make_cache_key(description: str, mc_id: int) -> str:
    text_hash = hashlib.md5(description.encode("utf-8")).hexdigest()
    return f"{mc_id}:{text_hash}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.http = httpx.AsyncClient() if llm_enabled() else None
    yield
    if app.state.http is not None:
        await app.state.http.aclose()


app = FastAPI(title="Avito: дополнительные черновики", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "generator": "llm" if llm_enabled() else "extractive"}


@app.get("/categories")
def categories() -> dict[int, str]:
    return CATEGORIES


@app.post("/process", response_model=ProcessResponse)
async def process(req: ProcessRequest) -> ProcessResponse:
    t0 = time.perf_counter()
    cache_key = _make_cache_key(req.description, req.mcId)
    if cache_key in _CACHE:
        logger.info(f"Взято из кэша для mcId={req.mcId}")
        cached = _CACHE[cache_key]
        return ProcessResponse(
            **cached.model_dump(exclude={"meta"}),
            meta=Meta(
                classifier="rules (cached)",
                generator=("llm" if llm_enabled() else "extractive") + " (cached)",
                ms=round((time.perf_counter() - t0) * 1000, 1),
            ),
        )

    result = rules.classify(req.description, req.mcId)
    dets = [result.detections[mc] for mc in sorted(result.detections)]

    generated = await asyncio.gather(*(generate(d, req.description, getattr(app.state, "http", None)) for d in dets))
    drafts = [Draft(mcId=d.mc_id, title=t, text=x) for d, (t, x) in zip(dets, generated, strict=True)]
    drafts = sanitize_drafts(drafts, source_mc=req.mcId)

    # scores не заполняем: правила не дают вероятностей. Появятся вместе с моделью.
    response = ProcessResponse(
        drafts=drafts,
        evidence=[Evidence(mcId=d.mc_id, quote=q) for d in dets for q in d.quotes],
        rejected=[Rejection(mcId=mc, quote=q, reason=NEGATION_REASON) for mc, q in result.rejected],
        meta=Meta(
            classifier="rules",
            generator="llm" if llm_enabled() else "extractive",
            ms=round((time.perf_counter() - t0) * 1000, 1),
        ),
    )

    _CACHE[cache_key] = response
    logger.info(f"Сохранено в кэш для mcId={req.mcId}")

    return response


@app.post("/regenerate", response_model=Draft)
async def regenerate(req: ProcessRequest) -> Draft:
    result = rules.classify(req.description, source_mc=-1)

    # Проверяем, действительно ли эта услуга есть в тексте
    if req.mcId not in result.detections:
        raise HTTPException(status_code=404, detail="Указанная услуга не найдена в тексте объявления")

    det = result.detections[req.mcId]
    t, x = await generate(det, req.description, getattr(app.state, "http", None))

    # Очищаем возможные пустые строки (та же логика, что в sanitize)
    title = t.strip() if isinstance(t, str) and t.strip() else None
    text = x.strip() if isinstance(x, str) and x.strip() else None

    return Draft(mcId=det.mc_id, title=title, text=text)
