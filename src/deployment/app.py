import json
import threading
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from evaluation.rag_eval import REFUSAL, AnswerChecker, sql_scores
from memory.memory_store import MemoryStore, QueryRewriter

SESSION_ID = r"^[A-Za-z0-9_-]{1,64}$"


def load_cfg(path="config/settings.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f).get("app", {})

# ---------- request bodies: FastAPI checks these and returns 422 on bad input ----------
class AskRequest(BaseModel):
    session_id: str = Field(pattern=SESSION_ID)
    question: str = Field(min_length=1, max_length=2000)
    filters: Optional[dict] = None                              # e.g. {"type": "policy", "year": "2024"}


class SQLRequest(BaseModel):
    session_id: str = Field(pattern=SESSION_ID)
    question: str = Field(min_length=1, max_length=2000)


class FeedbackRequest(BaseModel):
    trace_id: str
    rating: Literal["up", "down"]
    comment: str = Field(default="", max_length=1000)


# ---------- logging: one record per request in CHAT-LOGS.json ----------
class ChatLog:
    # A JSON list on disk; a lock so two requests never write at the same time
    def __init__(self, path: str):
        self.path = Path(path)
        self.lock = threading.Lock()
        if not self.path.exists():
            self.path.write_text("[]", encoding="utf-8")

    def _read(self) -> list:
        return json.loads(self.path.read_text(encoding="utf-8") or "[]")

    def _write(self, records: list):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(records, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        tmp.replace(self.path)                                  # write-then-rename: never a half-written log

    def append(self, record: dict):
        with self.lock:
            records = self._read()
            records.append(record)
            self._write(records)

    def set_feedback(self, trace_id: str, rating: str, comment: str) -> bool:
        with self.lock:
            records = self._read()
            for r in records:
                if r.get("trace_id") == trace_id:
                    r["feedback"] = {"rating": rating, "comment": comment, "time": now()}
                    self._write(records)
                    return True
        return False


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Trace:
    # Collects one request's steps and timings: the "debugging trace"
    def __init__(self, endpoint: str, session_id: str, question: str):
        self.record = {"trace_id": uuid.uuid4().hex[:12], "time": now(), "endpoint": endpoint,
                       "session_id": session_id, "question": question, "timings_ms": {}}

    @contextmanager
    def step(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.record["timings_ms"][name] = round((time.perf_counter() - start) * 1000)

    @property
    def id(self) -> str:
        return self.record["trace_id"]

# ---------- start-up: load every model once ----------
def build_components(cfg: dict) -> dict:
    # Heavy imports live here, so they run once when the server starts
    from pipelines.rag_answer import RAGPipeline
    from pipelines.sql_pipeline import SQLPipeline
    from retriever.image_search import ImageSearch

    rag = RAGPipeline()                                         # bge, FAISS, BM25, reranker, LLM client
    llm = rag.llm                                               # one LLM client shared by everything
    images = ImageSearch()                                      # CLIP, image index (BLIP loads on first image)
    images._text_retriever = rag.retriever                      # reuse the loaded retriever, don't load a 2nd copy
    return {
        "llm": llm,
        "rag": rag,
        "images": images,
        "sql": SQLPipeline(llm=llm),                            # schema, validator, read-only executor
        "memory": MemoryStore(cfg.get("memory_dir", "data/memory"), cfg.get("memory_messages", 5)),
        "rewriter": QueryRewriter(llm),
        "checker": AnswerChecker(llm, cfg),
    }


STATE = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_cfg()
    STATE["cfg"] = cfg
    STATE["log"] = ChatLog(cfg.get("chat_log", "CHAT-LOGS.json"))
    STATE.update(build_components(cfg))
    yield                                                       # the server runs here
    STATE.clear()


app = FastAPI(title="Week 2 RAG capstone", lifespan=lifespan)


# ---------- shared steps ----------
def resolve_question(trace: Trace, session_id: str, question: str) -> str:
    # Memory: turn a follow-up into a standalone question using the last messages
    history = STATE["memory"].last(session_id)
    with trace.step("rewrite"):
        rewritten = STATE["rewriter"].rewrite(question, history)
    trace.record["rewritten"] = rewritten
    return rewritten

# Shared answer-generation pipeline used by the /ask and /ask-image endpoints.
# Builds context from retrieved chunks, generates an initial answer using
# the LLM, and evaluates and refines the answer against the available evidence.
# Returns the final answer, supporting sources, evaluation scores, refinement
# rounds, and the original draft when refinement occurs.
# Tracks the execution time of each major pipeline stage.

def answer_from_chunks(trace: Trace, question: str, chunks: list) -> dict:
    # Context builder -> LLM draft -> check and refine; shared by /ask and /ask-image
    
    # Import the utility used to populate the prompt template
    from generator.sql_generator import fill

    # Retrieve the initialized RAG pipeline
    rag = STATE["rag"]
    with trace.step("context"):
        built = rag.builder.build(chunks)

    # Return a predefined refusal if no supporting sources are available
    if not built["sources"]:
        scores = STATE["checker"].check(question, REFUSAL, "", 0, [])
        return {"answer": REFUSAL, "sources": [], "scores": scores, "rounds": 0}

    # Populate the prompt template with the context and user question,
    with trace.step("generate"):
        draft = STATE["llm"].generate(fill(rag.template, context=built["context"], question=question)).strip()
    used_ids = {s["chunk_id"] for s in built["sources"]}
    used = [c for c in chunks if c.get("chunk_id") in used_ids]
   
    # Evaluate the generated draft against the supporting evidence
    # and refine the answer when required
    with trace.step("check_refine"):
        out = STATE["checker"].refine(question, draft, built["context"], len(built["sources"]), used)
    
    return {"answer": out["answer"], "sources": built["sources"], "scores": out["scores"],
            "rounds": out["rounds"], "draft": draft if out["rounds"] else None}


# Finalizes a successfully processed API request.
# Persists the user's question and generated answer in session memory,
# updates the request trace with response metadata, and saves the trace
# for observability and debugging. Returns a standardized API response
# containing the trace ID, generated answer, and additional metadata.

def finish(trace: Trace, session_id: str, question: str, answer: str, extra: dict) -> dict:
    # Save to memory, write the log record, return the response
    STATE["memory"].add(session_id, "user", question)
    STATE["memory"].add(session_id, "assistant", answer)
    trace.record.update({"answer": answer, **extra})
    STATE["log"].append(trace.record)
    return {"trace_id": trace.id, "answer": answer, **extra}


# Centralized error handler for API endpoints.
# Records exception details in the request trace, persists the trace
# for debugging and observability, and returns an appropriate HTTP error
# without exposing internal exception details or stack traces to the user.

def fail(trace: Trace, err: Exception):
    # Log the error, then return a clean HTTP error (never a traceback to the user)
    trace.record["error"] = f"{type(err).__name__}: {err}"
    STATE["log"].append(trace.record)
    unreachable = "connect" in type(err).__name__.lower() or "refused" in str(err).lower()
    raise HTTPException(status_code=503 if unreachable else 500,
                        detail=("LLM server not reachable; is Ollama running?" if unreachable
                                else f"Internal error (trace {trace.id})"))


def short_sources(sources: list) -> list:
    # Define the metadata fields to retain from each source
    keep = ("n", "chunk_id", "source", "page", "company", "rerank_score")

    # Build a simplified dictionary for each source.
    # Use get() to safely handle missing fields, returning None instead
    # of raising a KeyError.
    return [{k: s.get(k) for k in keep} for s in sources]


# ---------- endpoints ----------
# async def: every request runs on the server's one event-loop thread, one at a time.
# That matches one Ollama model and keeps the SQLite connections on the thread that opened them.

# Async endpoints execute on the worker's event-loop thread.
# Synchronous pipeline operations block the event loop until completion,
# keeping SQLite operations on the thread that initialized the connections.

@app.post("/ask")
async def ask(req: AskRequest):

    # Initialize request-level tracing
    trace = Trace("/ask", req.session_id, req.question)

    try:
        # Resolve the question using the session's conversation context
        q = resolve_question(trace, req.session_id, req.question)

        # Retrieve relevant document chunks from the RAG pipeline
        # Apply optional metadata filters and track retrieval time
        with trace.step("retrieve"):
            chunks = STATE["rag"].retriever.search(
                q, filters=req.filters
            )

        # Generate and evaluate an answer using the retrieved evidence
        out = answer_from_chunks(trace, q, chunks)

    except Exception as e:
        # Handle pipeline errors and record failure details
        fail(trace, e)

    # Finalize the request with the generated answer, source citations,
    # evaluation metrics, and answer refinement details
    return finish(
        trace,
        req.session_id,
        req.question,
        out["answer"],
        {
            "rewritten": q,                        # Resolved question
            "sources": short_sources(out["sources"]),  # Evidence sources
            "scores": out["scores"],               # Evaluation metrics
            "confidence": out["scores"]["confidence"],  # Confidence score
            "refinement_rounds": out["rounds"]      # Refinement iterations
        }
    )


# Handles image-based questions using the multimodal RAG pipeline.
# Validates and temporarily stores the uploaded image, extracts its caption
# and OCR text, and retrieves relevant text chunks and similar images.
# Generates a context-aware answer using the uploaded image and retrieved
# evidence, along with source citations, confidence scores, and evaluation
# metrics. Maintains request-level tracing and cleans up uploaded files.

@app.post("/ask-image")
async def ask_image(
    session_id: str = Form(..., pattern=SESSION_ID),
    question: str = Form(
        "What does this image show? Explain it.", max_length=2000
    ),
    image: UploadFile = File(...)
):
    # Load application configuration
    cfg = STATE["cfg"]

    # Validate that the uploaded file has an image content type
    if not (image.content_type or "").startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload an image file (PNG, JPG ...)"
        )

    # Read the uploaded image into memory
    data = await image.read()

    # Reject images exceeding the configured upload size limit
    if len(data) > cfg.get("max_upload_mb", 10) * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image is too large")

    # Initialize request-level tracing
    trace = Trace("/ask-image", session_id, question)

    # Create the upload directory if it does not already exist
    folder = Path(cfg.get("upload_dir", "data/uploads"))
    folder.mkdir(parents=True, exist_ok=True)

    # Generate a unique filename using the trace ID and image extension
    path = folder / f"{trace.id}{Path(image.filename or 'x.png').suffix.lower() or '.png'}"

    # Store the uploaded image on disk for processing
    path.write_bytes(data)

    try:
        # Resolve the question using the session's conversation context
        q = resolve_question(trace, session_id, question)

        # Extract image information and retrieve relevant text and images
        # Track the execution time of the image retrieval pipeline
        with trace.step("image_search"):
            found = STATE["images"].image_to_text(str(path), k=5)

        # Treat the uploaded image as the primary evidence source.
        # Combine its generated caption and extracted OCR text.
        upload = {
            "chunk_id": f"upload::{trace.id}",
            "source": "uploaded image",
            "page": None,
            "rerank_score": None,
            "text": (
                f"Caption: {found['caption']}\n"
                f"Text read from the image: {found['query_used']}"
            )
        }

        # Generate an answer using the uploaded image as source [1],
        # followed by the retrieved text chunks
        out = answer_from_chunks(
            trace, q, [upload] + found["text_hits"]
        )

    except Exception as e:
        # Handle pipeline errors and record failure details
        fail(trace, e)

    finally:
        # Delete the uploaded image unless retention is explicitly enabled
        # This reduces storage usage and protects user privacy
        if not cfg.get("keep_uploads", False):
            path.unlink(missing_ok=True)

    # Extract relevant metadata from retrieved similar images
    similar = [
        {
            k: r.get(k)
            for k in ("score", "source", "page", "path", "caption")
        }
        for r in found["similar_images"]
    ]

    # Finalize the request with the generated answer, image metadata,
    # retrieved sources, evaluation scores and refinement details
    return finish(
        trace,
        session_id,
        f"[image] {question}",
        out["answer"],
        {
            "rewritten": q,                       # Resolved question
            "caption": found["caption"],          # Generated image caption
            "ocr_words": found["ocr_words"],      # OCR word count
            "sources": short_sources(out["sources"]),  # Evidence sources
            "similar_images": similar,            # Retrieved similar images
            "scores": out["scores"],              # Evaluation metrics
            "confidence": out["scores"]["confidence"],
            "refinement_rounds": out["rounds"]     # Answer refinement iterations
        }
    )


@app.post("/ask-sql")
async def ask_sql(req: SQLRequest):
    # Initialize a trace to track the request and pipeline execution
    trace = Trace("/ask-sql", req.session_id, req.question)

    try:
        # Resolve the question using the session's conversation context
        q = resolve_question(trace, req.session_id, req.question)

        # Execute the SQL pipeline and track its execution time
        with trace.step("sql_pipeline"):
            result = STATE["sql"].ask(q)

        # Evaluate the SQL pipeline result and calculate confidence scores
        scores = sql_scores(result, STATE["cfg"])

    except Exception as e:
        # Handle execution errors and record failure details in the trace
        fail(trace, e)

    # Limit the response to 50 rows and convert each row into a list
    rows = [list(r) for r in result["rows"][:50]]

    # Finalize the request with the answer, SQL results and evaluation metadata
    return finish(
        trace,
        req.session_id,
        req.question,
        result["answer"],
        {
            "rewritten": q,                  # Resolved question
            "status": result["status"],      # SQL pipeline execution status
            "sql": result["sql"],            # Generated SQL query
            "columns": result["columns"],    # Result column names
            "rows": rows,                    # Returned database records

            # Indicate whether the result was truncated at any stage
            "truncated": result["truncated"] or len(result["rows"]) > 50,

            "attempts": result["attempts"],  # SQL pipeline attempts
            "scores": scores,                # Evaluation metrics
            "confidence": scores["confidence"]  # Overall confidence score
        }
    )

@app.post("/feedback")
async def feedback(req: FeedbackRequest):
    """
        Submit user feedback for a previously generated response.

        Uses the trace_id to identify the corresponding request in the logs
        and stores the user's rating and optional comment.
    """
    if not STATE["log"].set_feedback(req.trace_id, req.rating, req.comment):
        raise HTTPException(status_code=404, detail="Unknown trace_id")
    return {"ok": True}

@app.get("/health")
async def health():
    """
        Health-check endpoint that verifies whether all application components
        are loaded and whether the Ollama service is reachable.
    """
    import requests
    ollama = "unknown"
    try:
        # Call Ollama's tags API to verify service availability.
        # A successful HTTP response indicates that Ollama is reachable.
        with open("config/model.yaml", encoding="utf-8") as f:
            base = yaml.safe_load(f).get("base_url", "http://localhost:11434")
        ollama = "up" if requests.get(f"{base}/api/tags", timeout=3).ok else "error"
    except Exception:
        ollama = "down"

    # Check whether all required application components are initialized
    # and registered in the global STATE dictionary.
    parts = {k: k in STATE for k in ("rag", "images", "sql", "memory", "checker")}
    
    return {"status": "ok" if all(parts.values()) and ollama == "up" else "degraded",
            "ollama": ollama, "components": parts}


# Run from src/:  uvicorn deployment.app:app --port 8000
# Docs page:      http://localhost:8000/docs