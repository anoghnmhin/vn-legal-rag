import copy
import hashlib
import json
import re
import sqlite3
import time
import unicodedata
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, Optional


def normalize_cache_query(text: str) -> str:
    """Chuẩn hóa câu hỏi đã che PII để gom nhóm các biến thể khoảng trắng/dấu câu."""
    norm = unicodedata.normalize("NFC", text or "").strip().lower()
    norm = re.sub(r"\s+", " ", norm)
    norm = re.sub(r"[?!.,;:]+$", "", norm).strip()
    return norm


class SQLiteResponseCache:
    """
    Bộ nhớ đệm phản hồi sử dụng SQLite (WAL mode) cho VN-Legal-RAG.
    Đảm bảo tách biệt theo mốc hiệu lực thời gian (as_of_date), cấu hình pipeline
    và dấu vân tay dữ liệu văn bản pháp luật.
    """

    def __init__(
        self,
        db_path: Path,
        ttl_days: int = 30,
        corpus_fingerprint: str = "default",
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = max(0, int(ttl_days)) * 86400
        self.corpus_fingerprint = corpus_fingerprint
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS response_cache (
                    cache_key TEXT PRIMARY KEY,
                    normalized_query TEXT NOT NULL,
                    as_of_date TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    refused INTEGER NOT NULL DEFAULT 0,
                    tokens_per_hit INTEGER NOT NULL DEFAULT 0,
                    hit_count INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    last_accessed_at REAL NOT NULL,
                    expires_at REAL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cache_expires ON response_cache(expires_at);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cache_accessed ON response_cache(last_accessed_at);"
            )

    def build_key(
        self,
        masked_query: str,
        as_of_date: Optional[str],
        top_k: int,
        use_query_rewrite: bool,
        use_dual_query: bool,
        use_verifier: bool,
        oos_threshold: float,
        model_name: str,
    ) -> str:
        canonical = {
            "q": normalize_cache_query(masked_query),
            "as_of": as_of_date or "LATEST",
            "top_k": int(top_k),
            "rw": bool(use_query_rewrite),
            "dual": bool(use_dual_query),
            "ver": bool(use_verifier),
            "oos": round(float(oos_threshold), 6),
            "model": str(model_name),
            "corpus": self.corpus_fingerprint,
        }
        raw = json.dumps(canonical, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, cache_key: str) -> Optional[Dict[str, Any]]:
        now = time.time()
        with closing(self._connect()) as conn, conn:
            row = conn.execute(
                "SELECT payload_json, expires_at, hit_count, tokens_per_hit FROM response_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if not row:
                return None

            expires_at = row["expires_at"]
            if expires_at is not None and now > float(expires_at):
                conn.execute("DELETE FROM response_cache WHERE cache_key = ?", (cache_key,))
                return None

            new_hits = int(row["hit_count"]) + 1
            conn.execute(
                "UPDATE response_cache SET hit_count = ?, last_accessed_at = ? WHERE cache_key = ?",
                (new_hits, now, cache_key),
            )

        payload = json.loads(row["payload_json"])
        result = copy.deepcopy(payload)
        result["cache_hit"] = True
        result["cache_meta"] = {
            "cache_key": cache_key[:12],
            "hit_count": new_hits,
            "saved_tokens": int(row["tokens_per_hit"]),
        }
        return result

    def set(
        self,
        cache_key: str,
        masked_query: str,
        as_of_date: Optional[str],
        model_name: str,
        result: Dict[str, Any],
    ) -> bool:
        """
        Chỉ lưu các phản hồi an toàn:
        - Không lưu prompt_injection, verification_failed, invalid_json_output.
        - Yêu cầu verification.passed == True.
        """
        reason = result.get("refusal_reason")
        if reason in ("prompt_injection", "verification_failed", "invalid_json_output"):
            return False

        verification = result.get("verification") or {}
        if not verification.get("passed", False):
            return False

        now = time.time()
        expires_at = (now + self.ttl_seconds) if self.ttl_seconds > 0 else None
        tokens_used = int((result.get("token_usage") or {}).get("total_tokens", 0))

        storable = copy.deepcopy(result)
        storable.pop("cache_hit", None)
        storable.pop("cache_meta", None)

        payload_str = json.dumps(storable, ensure_ascii=False)
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO response_cache (
                    cache_key, normalized_query, as_of_date, model_name,
                    refused, tokens_per_hit, hit_count, created_at,
                    last_accessed_at, expires_at, payload_json
                )
                VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    refused = excluded.refused,
                    tokens_per_hit = excluded.tokens_per_hit,
                    created_at = excluded.created_at,
                    last_accessed_at = excluded.last_accessed_at,
                    expires_at = excluded.expires_at,
                    payload_json = excluded.payload_json
                """,
                (
                    cache_key,
                    normalize_cache_query(masked_query),
                    as_of_date or "LATEST",
                    str(model_name),
                    1 if result.get("refused") else 0,
                    tokens_used,
                    now,
                    now,
                    expires_at,
                    payload_str,
                ),
            )
        return True

    def get_stats(self) -> Dict[str, Any]:
        now = time.time()
        with closing(self._connect()) as conn, conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_entries,
                    COALESCE(SUM(hit_count), 0) AS total_hits,
                    COALESCE(SUM(hit_count * tokens_per_hit), 0) AS total_saved_tokens,
                    COALESCE(SUM(CASE WHEN expires_at IS NOT NULL AND expires_at < ? THEN 1 ELSE 0 END), 0) AS expired_entries
                FROM response_cache
                """,
                (now,),
            ).fetchone()
        db_size_kb = round(self.db_path.stat().st_size / 1024, 1) if self.db_path.exists() else 0.0
        return {
            "db_path": str(self.db_path),
            "db_size_kb": db_size_kb,
            "total_entries": int(row["total_entries"]),
            "total_hits": int(row["total_hits"]),
            "total_saved_tokens": int(row["total_saved_tokens"]),
            "expired_entries": int(row["expired_entries"]),
        }

    def clear_expired(self) -> int:
        now = time.time()
        with closing(self._connect()) as conn, conn:
            cur = conn.execute(
                "DELETE FROM response_cache WHERE expires_at IS NOT NULL AND expires_at < ?",
                (now,),
            )
            return cur.rowcount

    def clear_all(self) -> int:
        with closing(self._connect()) as conn, conn:
            cur = conn.execute("DELETE FROM response_cache")
            return cur.rowcount