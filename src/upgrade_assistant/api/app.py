import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, HTTPException, Request
from packaging.version import Version
from pydantic import BaseModel, ConfigDict, Field, model_validator

from upgrade_assistant.generation.answer import Generator, answer_question
from upgrade_assistant.retrieval.bm25 import BM25
from upgrade_assistant.schemas.change_entry import ChangeEntry
from upgrade_assistant.storage.index import Embedder, Index

log = logging.getLogger("upgrade_assistant.api")
VERSION_PATTERN = r"^\d+\.\d+\.\d+$"


@dataclass
class Components:
    index: Index
    bm25: BM25
    by_id: dict[str, ChangeEntry]
    embed: Embedder
    generate: Generator


def load_components(index_name: str = "selective") -> Components:
    """Real components. Paths are relative, so run from the repo root."""
    from upgrade_assistant.generation.answer import gemini_generator
    from upgrade_assistant.ingestion.build import load_records
    from upgrade_assistant.retrieval.bm25 import build_bm25
    from upgrade_assistant.storage.index import EMBED_MODEL, load_embedder, load_index

    by_id = {r.entry_id: r for r in load_records()}
    index = load_index(f"data/processed/index_{index_name}", expected_model=EMBED_MODEL)
    return Components(index, build_bm25(by_id, index), by_id, load_embedder(), gemini_generator())


class UpstreamError(Exception):
    """The language model call failed (as opposed to the model declining to answer)."""


def guarded(generate: Generator) -> Generator:
    def call(system: str, user: str) -> str:
        start = time.perf_counter()
        log.info("model call started (%d prompt characters)", len(user))
        try:
            out = generate(system, user)
        except Exception as e:
            log.exception("model call failed")
            raise UpstreamError(type(e).__name__) from e
        log.info("model call finished in %.1fs", time.perf_counter() - start)
        return out

    return call


class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=3, max_length=500)
    min_version: str | None = Field(default=None, pattern=VERSION_PATTERN, max_length=20,
                                    examples=["1.3.0"])
    max_version: str | None = Field(default=None, pattern=VERSION_PATTERN, max_length=20,
                                    examples=["1.5.2"])
    k: int = Field(default=8, ge=1, le=50)

    @model_validator(mode="after")
    def range_is_ordered(self):
        if self.min_version and self.max_version and Version(self.min_version) > Version(self.max_version):
            raise ValueError("min_version must not be greater than max_version")
        return self


class Source(BaseModel):
    entry_id: str
    version: str
    kind: str
    section: str | None
    pr_numbers: list[int]
    source_url: str | None


class AskResponse(BaseModel):
    answerable: bool
    answer: str
    sources: list[Source]
    reason: str | None = None
    retrieved: int


def to_source(r: ChangeEntry) -> Source:
    return Source(entry_id=r.entry_id, version=r.version, kind=r.kind.value,
                  section=r.section, pr_numbers=r.pr_numbers,
                  source_url=str(r.source_url) if r.source_url else None)


def create_app(components: Components | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.components is None:
            app.state.components = load_components()
        yield

    app = FastAPI(title="Version-aware upgrade assistant", lifespan=lifespan)
    app.state.components = components

    @app.get("/health")
    def health(request: Request):
        c: Components = request.app.state.components
        return {"status": "ok", "records": len(c.by_id),
                "index_model": c.index.model_name, "section_mode": c.index.section_mode}

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, request: Request):
        c: Components = request.app.state.components
        try:
            out = answer_question(body.question, c.index, c.bm25, c.by_id, c.embed,
                                  guarded(c.generate), k=body.k,
                                  min_version=body.min_version, max_version=body.max_version)
        except UpstreamError:
            raise HTTPException(status_code=502,
                                detail="The language model request failed. Please try again shortly.")
        return AskResponse(answerable=out.answerable, answer=out.text,
                           sources=[to_source(r) for r in out.citations],
                           reason=out.reason, retrieved=len(out.retrieved))

    return app