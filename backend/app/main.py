import asyncio
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.categories import CATEGORIES
from app.config import settings
from app.pipeline import rules
from app.pipeline.generator import generate, llm_enabled
from app.pipeline.normalize import normalize
from app.postprocess import sanitize_drafts
from app.schemas import Draft, Evidence, Meta, ProcessRequest, ProcessResponse, Rejection

NEGATION_REASON = "Отрицание: исполнитель не оказывает эту услугу"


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
    norm = normalize(req.description)
    result = rules.classify(norm, req.mcId)
    dets = [result.detections[mc] for mc in sorted(result.detections)]

    generated = await asyncio.gather(*(generate(d, norm.text, getattr(app.state, "http", None)) for d in dets))
    drafts = [Draft(mcId=d.mc_id, title=t, text=x) for d, (t, x) in zip(dets, generated, strict=True)]
    drafts = sanitize_drafts(drafts, source_mc=req.mcId)

    # scores не заполняем: правила не дают вероятностей. Появятся вместе с моделью.
    return ProcessResponse(
        drafts=drafts,
        evidence=[Evidence(mcId=d.mc_id, quote=q) for d in dets for q in d.quotes],
        rejected=[Rejection(mcId=mc, quote=q, reason=NEGATION_REASON) for mc, q in result.rejected],
        meta=Meta(
            classifier="rules",
            generator="llm" if llm_enabled() else "extractive",
            ms=round((time.perf_counter() - t0) * 1000, 1),
        ),
    )
