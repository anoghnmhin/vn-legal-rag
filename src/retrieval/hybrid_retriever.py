import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import bm25s
import torch
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.config import (
    BM25_DIR,
    CHUNKS_FILE,
    COLLECTION_NAME,
    DEVICE,
    EMBEDDING_MODEL,
    PARENTS_FILE,
    QDRANT_DIR,
    RERANKER_MODEL,
)

RE_TARGET_DIEU = re.compile(r"Điều\s+(\d+[a-zđ]?)", re.IGNORECASE)
RE_STRUCT_PAIR = re.compile(r"\b(điều|khoản|điểm|mục|chương)\s+(\d+[a-zđ]?|[ivxlcdm]+)\b", re.IGNORECASE)


def tokenize_legal_vi(text: str) -> List[str]:
    text = unicodedata.normalize("NFC", text).lower()
    text = RE_STRUCT_PAIR.sub(lambda m: f"{m.group(1)}_{m.group(2)}", text)
    return re.findall(r"[a-zA-ZÀ-ỹ0-9_]+(?:[./-][a-zA-ZÀ-ỹ0-9_]+)*", text)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _enrich_with_title(ch: Dict[str, Any]) -> str:
    """Đảm bảo tiêu đề Điều (chứa tên nhóm phương tiện/chủ thể) luôn đi kèm nội dung Khoản."""
    text = ch.get("text", "")
    title = ch.get("dieu_title", "").strip()
    if title and title.lower() not in text.lower():
        return f"[{title}]\n{text}"
    return text


class LegalHybridRetriever:
    def __init__(self, load_reranker: bool = True):
        self.device = DEVICE if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32

        self.parents_list = _load_jsonl(PARENTS_FILE)
        self.parents_map: Dict[str, Dict[str, Any]] = {p["parent_id"]: p for p in self.parents_list}
        self.chunks: List[Dict[str, Any]] = _load_jsonl(CHUNKS_FILE)

        # Ánh xạ điều khoản sửa đổi (Luật 118/2025, NĐ 238/2026)
        self.amendments_by_target: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for ch in self.chunks:
            target_doc = ch.get("amends_doc_id")
            if target_doc:
                target_dieus = set(RE_TARGET_DIEU.findall(ch.get("raw_text", "")))
                for d_num in target_dieus:
                    self.amendments_by_target.setdefault((target_doc, d_num.lower()), []).append(ch)

        # Ánh xạ các khoản xử phạt bổ sung (tước GPLX) & trừ điểm GPLX ở cuối mỗi Điều
        self.penalty_tail_by_article: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for ch in self.chunks:
            raw_lower = ch.get("raw_text", "").lower()
            if (
                "bị trừ điểm giấy phép lái xe" in raw_lower
                or "hình thức xử phạt bổ sung" in raw_lower
            ):
                key = (ch.get("doc_id", ""), ch.get("dieu", "").lower())
                self.penalty_tail_by_article.setdefault(key, []).append(ch)

        self.embed_model = SentenceTransformer(
            EMBEDDING_MODEL,
            device=self.device,
            model_kwargs={"torch_dtype": self.dtype},
        )

        self.reranker = None
        if load_reranker:
            try:
                self.reranker = CrossEncoder(
                    RERANKER_MODEL,
                    device=self.device,
                    model_kwargs={"torch_dtype": self.dtype},
                )
            except TypeError:
                self.reranker = CrossEncoder(
                    RERANKER_MODEL,
                    device=self.device,
                    automodel_args={"torch_dtype": self.dtype},
                )

        QDRANT_DIR.mkdir(parents=True, exist_ok=True)
        self.qdrant = QdrantClient(path=str(QDRANT_DIR))
        self.bm25 = bm25s.BM25.load(str(BM25_DIR), load_corpus=False) if BM25_DIR.exists() else None

    def build_indexes(self, batch_size: int = 16) -> int:
        if not self.chunks:
            raise FileNotFoundError(f"Không có dữ liệu tại {CHUNKS_FILE}. Hãy chạy Phase 2 trước.")

        corpus_tokens = [tokenize_legal_vi(_enrich_with_title(c)) for c in self.chunks]
        bm25 = bm25s.BM25()
        bm25.index(corpus_tokens, show_progress=False)
        BM25_DIR.mkdir(parents=True, exist_ok=True)
        bm25.save(str(BM25_DIR))
        self.bm25 = bm25

        texts = [_enrich_with_title(c) for c in self.chunks]
        with torch.inference_mode():
            embeddings = self.embed_model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,
            )

        if self.qdrant.collection_exists(COLLECTION_NAME):
            self.qdrant.delete_collection(COLLECTION_NAME)

        self.qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=embeddings.shape[1], distance=Distance.COSINE),
        )

        points = [
            PointStruct(
                id=idx,
                vector=embeddings[idx].tolist(),
                payload=self.chunks[idx],
            )
            for idx in range(len(self.chunks))
        ]
        self.qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
        return len(points)

    def _direct_citation_lookup(
        self,
        query: str,
        domain: Optional[str] = None,
        only_valid: bool = True,
    ) -> Tuple[List[int], set]:
        dieu_matches = re.findall(r"\bĐiều\s+(\d+[a-zđ]?)\b", query, flags=re.IGNORECASE)
        if not dieu_matches:
            return [], set()

        khoan_matches = re.findall(r"\bkhoản\s+(\d+[a-z]?)\b", query, flags=re.IGNORECASE)
        doc_num_matches = re.findall(r"\b(\d+/\d{4}(?:/[A-ZĐ\-]+)?)\b", query, flags=re.IGNORECASE)
        target_dieus = {d.lower() for d in dieu_matches}
        target_khoans = {k.lower() for k in khoan_matches}
        target_docs = [d.lower() for d in doc_num_matches]

        exact_clause_hits: List[int] = []
        article_hits_by_doc: Dict[str, List[int]] = {}

        for idx, ch in enumerate(self.chunks):
            if only_valid and ch.get("status") != "còn hiệu lực":
                continue
            if domain and ch.get("domain") != domain:
                continue
            if ch.get("dieu", "").lower() not in target_dieus:
                continue
            if target_docs:
                doc_num = ch.get("doc_number", "").lower()
                if not any(td in doc_num for td in target_docs):
                    continue

            raw_low = ch.get("raw_text", "").lower()
            ch_khoan = str(ch.get("khoan", "")).lower()
            is_clause_related = bool(target_khoans) and (
                ch_khoan in target_khoans
                or any(re.search(rf"\bkhoản\s+{re.escape(tk)}\b", raw_low) for tk in target_khoans)
            )
            if is_clause_related:
                exact_clause_hits.append(idx)
            else:
                article_hits_by_doc.setdefault(ch["doc_id"], []).append(idx)

        # Lấy tối đa 6 khoản mỗi văn bản để Luật 36 không chiếm hết suất của NĐ 168
        balanced_article_hits: List[int] = []
        for doc_indices in article_hits_by_doc.values():
            balanced_article_hits.extend(doc_indices[:6])

        ordered_ids = list(dict.fromkeys(exact_clause_hits + balanced_article_hits))
        strong_floor_ids = set(exact_clause_hits) if target_khoans else set(ordered_ids)
        return ordered_ids, strong_floor_ids

    def search(
        self,
        query: str,
        top_k: int = 6,
        domain: Optional[str] = "giao_thong",
        only_valid: bool = True,
        candidate_pool: int = 40,
        expand_parent: bool = True,
        max_parent_chars: int = 5500,
        # --- Các cờ phục vụ Ablation Study (mặc định True = hành vi đầy đủ) ---
        use_dense: bool = True,
        use_bm25: bool = True,
        use_direct_lookup: bool = True,
        use_reranker: bool = True,
        attach_tail_penalty: bool = True,
        attach_amendments: bool = True,
    ) -> List[Dict[str, Any]]:
        if use_bm25 and self.bm25 is None:
            raise RuntimeError("Chưa có BM25 index. Hãy chạy scripts/02_build_index.py trước.")

        conditions = []
        if only_valid:
            conditions.append(FieldCondition(key="status", match=MatchValue(value="còn hiệu lực")))
        if domain:
            conditions.append(FieldCondition(key="domain", match=MatchValue(value=domain)))
        q_filter = Filter(must=conditions) if conditions else None

        dense_hits = []
        if use_dense:
            with torch.inference_mode():
                q_vec = self.embed_model.encode(query, normalize_embeddings=True).tolist()
            dense_hits = self.qdrant.query_points(
                collection_name=COLLECTION_NAME,
                query=q_vec,
                query_filter=q_filter,
                limit=candidate_pool,
            ).points

        sparse_ids: List[int] = []
        if use_bm25:
            q_tokens = tokenize_legal_vi(query)
            if q_tokens:
                k_fetch = min(len(self.chunks), candidate_pool * 3)
                doc_ids, scores = self.bm25.retrieve([q_tokens], k=k_fetch, show_progress=False)
                for doc_id, score in zip(doc_ids[0], scores[0]):
                    if float(score) <= 0:
                        continue
                    idx = int(doc_id)
                    ch = self.chunks[idx]
                    if only_valid and ch.get("status") != "còn hiệu lực":
                        continue
                    if domain and ch.get("domain") != domain:
                        continue
                    sparse_ids.append(idx)
                    if len(sparse_ids) >= candidate_pool:
                        break

        direct_ids, strong_direct_set = (
            self._direct_citation_lookup(query, domain=domain, only_valid=only_valid)
            if use_direct_lookup
            else ([], set())
        )
        direct_id_set = set(direct_ids)
        rrf_scores: Dict[int, float] = {}
        k_rrf = 60

        for idx in direct_ids:
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 0.05

        for rank, hit in enumerate(dense_hits):
            idx = int(hit.id)
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k_rrf + rank + 1)

        for rank, idx in enumerate(sparse_ids):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k_rrf + rank + 1)

        if not rrf_scores:
            return []

        merged_indices = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:candidate_pool]
        if use_direct_lookup:
            for idx in reversed(direct_ids[:16]):
                if idx not in merged_indices:
                    merged_indices.insert(0, idx)

        candidates = [(idx, self.chunks[idx]) for idx in merged_indices]

        if use_reranker and self.reranker is not None:
            pairs = [[query, _enrich_with_title(c)] for _, c in candidates]
            with torch.inference_mode():
                rr_scores = self.reranker.predict(pairs)
            scored_candidates = []
            for (idx, c), s in zip(candidates, rr_scores):
                score = float(s)
                if use_direct_lookup and idx in strong_direct_set:
                    score = max(score, 0.85)
                scored_candidates.append((c, score))
            ranked = sorted(scored_candidates, key=lambda x: x[1], reverse=True)
        else:
            ranked = [(c, rrf_scores[idx]) for idx, c in candidates]

        top_items = ranked[:top_k]

        results: List[Dict[str, Any]] = []
        seen_parent_ids = set()
        attached_tail_articles = set()
        attached_amend_articles = set()

        for ch, score in top_items:
            parent_id = ch["parent_id"]
            parent_obj = self.parents_map.get(parent_id)
            article_key = (ch["doc_id"], ch["dieu"].lower())

            if expand_parent and parent_obj and parent_obj["char_len"] <= max_parent_chars:
                if parent_id in seen_parent_ids:
                    continue
                seen_parent_ids.add(parent_id)
                context_text = parent_obj["text"]
                context_scope = "full_article"
            else:
                context_text = _enrich_with_title(ch)
                context_scope = "clause_only"
                if attach_tail_penalty and article_key not in attached_tail_articles:
                    attached_tail_articles.add(article_key)
                    tail_clauses = self.penalty_tail_by_article.get(article_key, [])
                    extra_tails = [t["text"] for t in tail_clauses if t["chunk_id"] != ch["chunk_id"]]
                    if extra_tails:
                        tail_block = "\n\n".join(dict.fromkeys(extra_tails))
                        context_text = (
                            f"{context_text}\n\n"
                            f"[QUY ĐỊNH XỬ PHẠT BỔ SUNG & TRỪ ĐIỂM GPLX CÙNG ĐIỀU]:\n{tail_block}"
                        )

                # Bổ sung khoản liền kề (±1) trong cùng Điều để không sót khung mức phạt kề cận
                khoan_match = re.match(r"^\d+", str(ch.get("khoan", "")).strip())
                if khoan_match and int(khoan_match.group(0)) > 0:
                    k_int = int(khoan_match.group(0))
                    neighbor_keys = {str(k_int - 1), str(k_int + 1)}
                    tail_ids = {t["chunk_id"] for t in self.penalty_tail_by_article.get(article_key, [])}
                    neighbors = [
                        c["text"]
                        for c in self.chunks
                        if c["doc_id"] == ch["doc_id"]
                        and c["dieu"].lower() == ch["dieu"].lower()
                        and str(c.get("khoan", "")).strip() in neighbor_keys
                        and c["chunk_id"] not in tail_ids
                        and not c.get("is_addon_penalty")
                    ]
                    if neighbors:
                        neighbor_block = "\n\n".join(dict.fromkeys(neighbors))
                        context_text = f"{context_text}\n\n[KHOẢN LIỀN KỀ CÙNG ĐIỀU]:\n{neighbor_block}"

            amendments = self.amendments_by_target.get(article_key, []) if attach_amendments else []
            amendment_texts = [a["text"] for a in amendments if a["chunk_id"] != ch["chunk_id"]]
            if amendment_texts and article_key not in attached_amend_articles:
                attached_amend_articles.add(article_key)
                amendment_block = "\n\n".join(dict.fromkeys(amendment_texts))
                context_text = (
                    f"{context_text}\n\n"
                    f"[CẬP NHẬT SỬA ĐỔI, BỔ SUNG MỚI NHẤT LIÊN QUAN]:\n{amendment_block}"
                )

            results.append({
                "chunk_id": ch["chunk_id"],
                "parent_id": parent_id,
                "doc_id": ch["doc_id"],
                "citation": ch["citation"],
                "doc_number": ch["doc_number"],
                "dieu": ch["dieu"],
                "khoan": ch.get("khoan", "0"),
                "dieu_title": ch["dieu_title"],
                "rerank_score": round(score, 4),
                "context_scope": context_scope,
                "has_amendment": bool(amendment_texts),
                "context_text": context_text,
            })

        return results