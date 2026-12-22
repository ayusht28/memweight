"""HTTP API and static dashboard. Run with `python -m memweight.api`."""
from __future__ import annotations

import time
import unicodedata
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi import Path as PathParam
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictBool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from memweight.config import load_config
from memweight.embeddings import get_embedder
from memweight.scoring import FEATURES, load_weights
from memweight.service import AddResult, ContextResult, MemoryService
from memweight.store import Store

WEB_DIR = Path(__file__).resolve().parent / "web"
ALLOWED_HOSTS = ["127.0.0.1", "localhost", "testserver"]
MAX_TEXT = 2000
MAX_BUDGET = 4000
MAX_BODY = 64 * 1024  # far more than the longest valid request
CSP = "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"


# SQLite ids are signed 64-bit integers.
MemoryId = Annotated[int, PathParam(ge=-(2**63), le=2**63 - 1)]


def _clean(value: str) -> str:
    value.encode("utf-8")  # lone surrogates raise UnicodeEncodeError, a ValueError
    # Control characters (other than line breaks and tabs) have no place in a chat message.
    value = "".join(c for c in value if c in "\n\t" or unicodedata.category(c) != "Cc").strip()
    if not any(unicodedata.category(c)[0] not in "CZM" for c in value):
        raise ValueError("text has no visible characters")
    return value


Text = Annotated[str, AfterValidator(_clean)]
# Strict: "5", true or "no" must be refused, not silently converted.
Budget = Annotated[int | None, Field(strict=True, ge=0, le=MAX_BUDGET)]


class _Body(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")


class MemoryIn(_Body):
    text: Text = Field(min_length=1, max_length=MAX_TEXT)
    importance: float | None = Field(default=None, strict=True, ge=0.0, le=1.0)


class CorrectIn(_Body):
    text: Text = Field(min_length=1, max_length=MAX_TEXT)


class ScoreIn(_Body):
    query: Text = Field(min_length=1, max_length=MAX_TEXT)


class ContextIn(_Body):
    query: Text = Field(min_length=1, max_length=MAX_TEXT)
    budget: Budget = None
    strategy: Literal["memweight", "similarity", "last_n", "full_history"] = "memweight"


class CompareIn(_Body):
    query: Text = Field(min_length=1, max_length=MAX_TEXT)
    budget: Budget = None


class ChatIn(_Body):
    message: Text = Field(min_length=1, max_length=MAX_TEXT)
    budget: Budget = None


class ForgetIn(_Body):
    dry_run: StrictBool = True  # only a real `false` may delete anything


def _default_service() -> MemoryService:
    config = load_config()
    return MemoryService(Store(config.db_path), get_embedder(config.embedder), config)


def create_app(
    service: MemoryService | None = None, clock: Callable[[], float] = time.time
) -> FastAPI:
    svc = service if service is not None else _default_service()
    app = FastAPI(title="MemWeight", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, error: RequestValidationError) -> JSONResponse:
        # Never echo the input: NaN and lone surrogates cannot be serialised.
        detail = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]}
                  for e in error.errors()]
        return JSONResponse({"detail": detail}, status_code=422)

    @app.middleware("http")
    async def guard(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        media = request.headers.get("content-type", "").split(";")[0].strip().lower()
        length = request.headers.get("content-length", "")
        writes = request.method in ("POST", "DELETE")
        if writes and media != "application/json":
            response: Response = JSONResponse(
                {"detail": "Content-Type must be application/json"}, status_code=415
            )
        elif writes and length.isdigit() and int(length) > MAX_BODY:
            response = JSONResponse({"detail": "Request is too large"}, status_code=413)
        elif writes and not length and "chunked" in request.headers.get("transfer-encoding", ""):
            response = JSONResponse({"detail": "Content-Length is required"}, status_code=411)
        else:
            response = await call_next(request)
        response.headers["Content-Security-Policy"] = CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"  # memories must not linger in a browser cache
        return response

    def added_json(result: AddResult, now: float) -> dict:
        return {
            "memory": svc.view(result.memory, now=now),
            "pii_kinds": result.pii_kinds,
            "quarantined": result.quarantined,
            "reasons": result.reasons,
            "replaced": list(result.replaced),
            "similar": [{"id": i, "text": text} for i, text in result.similar],
        }

    def context_json(result: ContextResult, now: float) -> dict:
        selection = result.selection
        return {
            "strategy": selection.strategy,
            "context": selection.context,
            "tokens": selection.tokens,
            "full_tokens": result.full_tokens,
            "tokens_saved": result.tokens_saved,
            "items": [
                {**asdict(item),
                 "why": svc.explain(selection.strategy, item.memory_id, item.relevance, now=now)}
                for item in selection.items
            ],
        }

    def static_file(name: str) -> FileResponse:
        path = WEB_DIR / name
        if not path.is_file():
            raise HTTPException(404, "not found")
        return FileResponse(path)

    @app.get("/")
    def index() -> FileResponse:
        return static_file("index.html")

    @app.get("/static/app.js")
    def app_js() -> FileResponse:
        return static_file("app.js")

    @app.get("/static/results.json")
    def results() -> FileResponse:
        return static_file("results.json")

    @app.get("/static/style.css")
    def style_css() -> FileResponse:
        return static_file("style.css")

    @app.get("/api/health")
    def health() -> dict:
        return {
            "status": "ok",
            "embedder": svc.embedder.name,
            "llm": bool(svc.config.ollama_model),
        }

    def memory_list(query: str | None) -> dict:
        weights = load_weights(svc.store)
        return {
            "memories": svc.views(now=clock(), query=query),
            "weights": {name: getattr(weights, name) for name in FEATURES},
        }

    @app.get("/api/memories")
    def memories() -> dict:
        return memory_list(None)

    # POST, so that a typed question never appears in a web address or history.
    @app.post("/api/memories/score")
    def score_memories(body: ScoreIn) -> dict:
        return memory_list(body.query)

    @app.post("/api/memories")
    def add_memory(body: MemoryIn) -> dict:
        now = clock()
        return added_json(svc.add_memory(body.text, now=now, importance=body.importance), now)

    @app.delete("/api/memories/{memory_id}")
    def delete_memory(memory_id: MemoryId) -> dict:
        if not svc.delete(memory_id):
            raise HTTPException(404, "memory not found")
        return {"deleted": True}

    @app.post("/api/memories/{memory_id}/release")
    def release_memory(memory_id: MemoryId) -> dict:
        if not svc.release(memory_id):
            raise HTTPException(404, "memory not found")
        return {"released": True}

    @app.post("/api/memories/{memory_id}/correct")
    def correct_memory(memory_id: MemoryId, body: CorrectIn) -> dict:
        now = clock()
        result = svc.correct(memory_id, body.text, now=now)
        if result is None:
            raise HTTPException(404, "memory not found or not in use")
        return added_json(result, now)

    @app.post("/api/memories/{memory_id}/replaces/{old_id}")
    def replaces(memory_id: MemoryId, old_id: MemoryId) -> dict:
        if not svc.mark_replaced(old_id, memory_id):
            raise HTTPException(404, "both memories must exist, differ and be in use")
        return {"replaced": True}

    @app.post("/api/context")
    def context(body: ContextIn) -> dict:
        now = clock()
        return context_json(
            svc.build_context(body.query, now=now, budget=body.budget, strategy=body.strategy), now
        )

    @app.post("/api/compare")
    def compare(body: CompareIn) -> dict:
        now = clock()
        results = svc.compare(body.query, now=now, budget=body.budget)
        return {"results": {name: context_json(r, now) for name, r in results.items()}}

    @app.post("/api/chat")
    def chat(body: ChatIn) -> dict:
        now = clock()
        result = svc.chat(body.message, now=now, budget=body.budget)
        return {
            "reply": result.reply,
            "context": context_json(result.context, now),
            "saved": [added_json(item, now) for item in result.saved],
        }

    @app.post("/api/forget")
    def forget(body: ForgetIn) -> dict:
        return asdict(svc.run_forgetting(now=clock(), dry_run=body.dry_run))

    @app.get("/api/stats")
    def stats() -> dict:
        return svc.stats()

    return app


def main() -> None:
    import uvicorn

    config = load_config()
    uvicorn.run(create_app(), host=config.host, port=config.port,
                access_log=False)  # query strings may hold personal data


if __name__ == "__main__":
    main()
