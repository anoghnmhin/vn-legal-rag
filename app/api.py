import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

_HERE = Path(__file__).resolve().parent
ROOT_DIR = _HERE.parent if _HERE.name == "app" else _HERE
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import COLLECTION_NAME, GEMINI_MODEL, OOS_RERANK_THRESHOLD, RAG_TRACE_LOG_FILE
from src.generation.conversation import ConversationalLegalAssistant

assistant: Optional[ConversationalLegalAssistant] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global assistant
    assistant = ConversationalLegalAssistant()
    yield


app = FastAPI(
    title="VN-Legal-RAG API — Trợ lý Pháp luật Giao thông Đường bộ",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    query: str = Field(..., min_length=2)
    session_id: str = Field(default="default")
    use_history: bool = Field(default=True)
    as_of_date: Optional[str] = Field(default=None)
    top_k: int = Field(default=6, ge=1, le=15)
    use_cache: Optional[bool] = Field(default=None)


@app.get("/health")
def health_check() -> Dict[str, Any]:
    if assistant is None:
        return {"status": "initializing"}
    ret = assistant.pipeline.retriever
    return {
        "status": "ok",
        "model": GEMINI_MODEL,
        "collection": COLLECTION_NAME,
        "indexed_chunks": len(ret.chunks),
        "oos_threshold": OOS_RERANK_THRESHOLD,
        "active_sessions": len(assistant.sessions),
    }


@app.post("/api/v1/ask")
def ask_legal_question(req: AskRequest) -> Dict[str, Any]:
    assert assistant is not None
    return assistant.chat(
        user_query=req.query,
        session_id=req.session_id,
        use_history=req.use_history,
        top_k=req.top_k,
        as_of_date=req.as_of_date,
        use_cache=req.use_cache,
    )


@app.delete("/api/v1/sessions/{session_id}")
def reset_session(session_id: str) -> Dict[str, Any]:
    assert assistant is not None
    return {"session_id": session_id, "cleared": assistant.clear_session(session_id)}


@app.get("/api/v1/metrics")
def get_pipeline_metrics(limit: int = 200) -> Dict[str, Any]:
    log_path = Path(RAG_TRACE_LOG_FILE)
    if not log_path.exists():
        return {"total_requests": 0}
    lines = log_path.read_text(encoding="utf-8").splitlines()[-limit:]
    records = [json.loads(line) for line in lines if line.strip()]
    if not records:
        return {"total_requests": 0}
    total = len(records)
    passed = sum(1 for r in records if (r.get("verification") or {}).get("passed"))
    cache_hits = sum(1 for r in records if r.get("cache_hit"))
    refused = sum(1 for r in records if r.get("refused"))
    avg_ms = round(sum((r.get("latency_ms") or {}).get("total", 0) for r in records) / total)
    return {
        "sampled_requests": total,
        "verifier_pass_rate": round(passed / total, 4),
        "cache_hit_rate": round(cache_hits / total, 4),
        "refusal_rate": round(refused / total, 4),
        "avg_latency_ms": avg_ms,
    }