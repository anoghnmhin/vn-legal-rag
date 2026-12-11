import hashlib
import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import bm25s
import torch
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.config import (
    BM25_DIR,
    CHUNKS_FILE,
    COLLECTION_NAME,
    DEVICE,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL,
    INDEX_MANIFEST_FILE,
    PARENTS_FILE,
    QDRANT_API_KEY,
    QDRANT_DIR,
    QDRANT_TIMEOUT,
    QDRANT_URL,
    RAW_DIR,
    RERANKER_MODEL,
)
from src.retrieval.query_router import build_query_routing_plan
from src.retrieval.temporal import is_effective_at, normalize_as_of_date

RE_DIEU_LIST = re.compile(
    r"Điều\s+(\d+[a-zđ]?(?!\s*/\s*\d{4})(?:\s*(?:,|và)\s*(?:Điều\s+)?\d+[a-zđ]?(?!\s*/\s*\d{4}))*)",
    re.IGNORECASE,
)
RE_DIEU_NUM = re.compile(r"\b(\d+[a-zđ]?)\b", re.IGNORECASE)
RE_QUOTED_PHRASE = re.compile(r'[“"«‘\']([^”"»’\']{4,120})[”"»’\']')
RE_STRUCT_PAIR = re.compile(r"\b(điều|khoản|điểm|mục|chương)\s+(\d+[a-zđ]?|[ivxlcdm]+)\b", re.IGNORECASE)
RE_DOC_REF = re.compile(r"(?<![/\d\-])0*(\d{1,4})/((?:19|20)\d{2})(?!\d)")
RE_CROSS_REF_DETAIL = re.compile(
    r"(?:khoản\s+(\d+[a-z]?)\s+)?(?:(Điều\s+này)|Điều\s+(\d+[a-zđ]?))"
    r"(?:\s+(?:của\s+)?(?:Luật|Nghị\s+định|Thông\s+tư)\s+(?:số\s+)?(\d+/\d{4}(?:/[A-ZĐ\-]+)?))?",
    re.IGNORECASE,
)
METADATA_FILE = RAW_DIR / "metadata.json"

GLOBAL_REPLACEMENT_TRIGGERS = (
    "thay thế cụm từ",
    "bãi bỏ cụm từ",
    "bỏ cụm từ",
)

SPECIFIC_VEHICLE_TAGS = {
    "oto",
    "xe_may",
    "xe_may_chuyen_dung",
    "xe_tho_so",
    "nguoi_di_bo",
}


def _compact_alnum(text: str) -> str:
    norm = unicodedata.normalize("NFC", text or "").lower()
    return re.sub(r"[\s\-_]+", "", norm)


def tokenize_legal_vi(text: str) -> List[str]:
    text = unicodedata.normalize("NFC", text).lower()
    text = RE_STRUCT_PAIR.sub(lambda m: f"{m.group(1)}_{m.group(2)}", text)
    raw_tokens = re.findall(r"[a-zA-ZÀ-ỹ0-9_]+(?:[./-][a-zA-ZÀ-ỹ0-9_]+)*", text)
    expanded: List[str] = []
    for tok in raw_tokens:
        expanded.append(tok)
        if "/" in tok:
            prefix = tok.split("/", 1)[0]
            if len(prefix) >= 2:
                expanded.append(prefix)
    return expanded


def _extract_target_dieus(text: str) -> Set[str]:
    dieus: Set[str] = set()
    for match in RE_DIEU_LIST.finditer(text or ""):
        for num in RE_DIEU_NUM.findall(match.group(1)):
            dieus.add(num.lower())
    return dieus


def _extract_quoted_phrases(text: str) -> List[str]:
    return [m.group(1).strip().lower() for m in RE_QUOTED_PHRASE.finditer(text or "") if m.group(1).strip()]


def _extract_doc_keys(text: str) -> Set[str]:
    return {
        f"{int(m.group(1))}/{m.group(2)}"
        for m in RE_DOC_REF.finditer(text or "")
        if int(m.group(1)) > 0
    }


# Thay trong _extract_code_tokens (dòng 104-112):
def _extract_code_tokens(query: str) -> List[str]:
    norm_q = unicodedata.normalize("NFC", query or "")
    tokens: List[str] = []
    for m in re.finditer(r"(?<![a-zA-ZÀ-ỹ0-9])([A-ZĐ]{1,4})\s*[.\-]?\s*(\d{2,3}[a-z]?)(?![a-zA-ZÀ-ỹ0-9])", norm_q):
        prefix = m.group(1).lower()
        if prefix in ("số", "điều", "khoản", "mục", "chương", "phần", "điểm", "mẫu", "luật", "nghị", "qh", "tt", "nđ", "nd"):
            continue
        tokens.append(f"{prefix}{m.group(2).lower()}")
    return list(dict.fromkeys(tokens))


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _load_doc_metadata(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    items = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(items, dict) and "documents" in items:
        items = items["documents"]
    return {item["doc_id"]: item for item in items if isinstance(item, dict) and item.get("doc_id")}


def _enrich_with_title(ch: Dict[str, Any]) -> str:
    text = ch.get("text", "")
    title = ch.get("dieu_title", "").strip()
    if title and title.lower() not in text.lower():
        return f"[{title}]\n{text}"
    return text


def _compute_doc_fingerprints(chunks: List[Dict[str, Any]]) -> Dict[str, str]:
    """Tính mã băm SHA-256 cho từng văn bản dựa trên toàn bộ chunk & metadata hiệu lực."""
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for ch in chunks:
        doc_id = ch.get("doc_id", "unknown")
        grouped.setdefault(doc_id, []).append({
            "chunk_id": ch.get("chunk_id"),
            "text": _enrich_with_title(ch),
            "effective_date": ch.get("effective_date"),
            "amends_doc_id": ch.get("amends_doc_id"),
            "status": ch.get("status"),
            "domain": ch.get("domain"),
            "topic_group": ch.get("topic_group"),
            "vehicle_scopes": ch.get("vehicle_scopes"),
        })

    fingerprints: Dict[str, str] = {}
    for doc_id, items in grouped.items():
        blob = json.dumps(items, ensure_ascii=False, sort_keys=True)
        fingerprints[doc_id] = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    return fingerprints


class LegalHybridRetriever:
    def __init__(self, load_reranker: bool = True):
        self.device = DEVICE if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.last_index_stats: Dict[str, Any] = {}

        self.doc_meta_map = _load_doc_metadata(METADATA_FILE)
        self.parents_list = _load_jsonl(PARENTS_FILE)
        self.parents_map: Dict[str, Dict[str, Any]] = {p["parent_id"]: p for p in self.parents_list}
        self.chunks: List[Dict[str, Any]] = _load_jsonl(CHUNKS_FILE)

        for ch in self.chunks:
            meta = self.doc_meta_map.get(ch.get("doc_id", ""), {})
            if not ch.get("effective_date") and meta.get("effective_date"):
                ch["effective_date"] = meta["effective_date"]
            if not ch.get("amends_doc_id") and meta.get("amends_doc_id"):
                ch["amends_doc_id"] = meta["amends_doc_id"]
            if not ch.get("topic_group") and meta.get("topic_group"):
                ch["topic_group"] = meta["topic_group"]
            if not ch.get("vehicle_scopes") and meta.get("vehicle_scopes"):
                ch["vehicle_scopes"] = meta["vehicle_scopes"]

        self.doc_num_to_id: Dict[str, str] = {
            meta["doc_number"].lower(): did
            for did, meta in self.doc_meta_map.items()
            if meta.get("doc_number")
        }

        self.amendments_by_target: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        self.global_amendments_by_doc: Dict[str, List[Dict[str, Any]]] = {}
        self.amending_docs_by_base: Dict[str, Set[str]] = {}
        doc_level_targets: Dict[str, Set[str]] = {}

        for ch in self.chunks:
            doc_id = ch.get("doc_id", "")
            target_docs: List[str] = []

            amends = ch.get("amends_doc_id")
            if isinstance(amends, str) and amends:
                target_docs.append(amends)
            elif isinstance(amends, list):
                target_docs.extend([a for a in amends if a])

            meta_entry = self.doc_meta_map.get(doc_id, {})
            doc_title_low = (meta_entry.get("doc_title") or meta_entry.get("title") or "").lower()
            if "sửa đổi" in doc_title_low:
                parent_head = self.parents_map.get(ch.get("parent_id", ""), {}).get("text", "")[:500]
                search_blob = f"{ch.get('dieu_title', '')} {parent_head} {ch.get('raw_text', '')}".lower()
                for d_num_low, d_id in self.doc_num_to_id.items():
                    if d_id != doc_id and d_num_low in search_blob and d_id not in target_docs:
                        target_docs.append(d_id)

            if not target_docs:
                continue

            doc_level_targets.setdefault(doc_id, set()).update(target_docs)

            raw_text = ch.get("raw_text", "")
            raw_low = raw_text.lower()
            target_dieus = _extract_target_dieus(raw_text)
            is_global_replace = any(kw in raw_low for kw in GLOBAL_REPLACEMENT_TRIGGERS)

            for target_doc in target_docs:
                self.amending_docs_by_base.setdefault(target_doc, set()).add(doc_id)
                for d_num in target_dieus:
                    self.amendments_by_target.setdefault((target_doc, d_num), []).append(ch)
                if is_global_replace and (not target_dieus or "toàn bộ" in raw_low):
                    self.global_amendments_by_doc.setdefault(target_doc, []).append(ch)

        for amend_doc_id, targets in doc_level_targets.items():
            for t_doc in targets:
                self.amending_docs_by_base.setdefault(t_doc, set()).add(amend_doc_id)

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

        if QDRANT_URL:
            self.qdrant_mode = f"server ({QDRANT_URL})"
            self.qdrant = QdrantClient(
                url=QDRANT_URL,
                api_key=QDRANT_API_KEY or None,
                timeout=QDRANT_TIMEOUT,
            )
        else:
            self.qdrant_mode = f"local ({QDRANT_DIR})"
            QDRANT_DIR.mkdir(parents=True, exist_ok=True)
            self.qdrant = QdrantClient(path=str(QDRANT_DIR))
        self.bm25 = bm25s.BM25.load(str(BM25_DIR), load_corpus=False) if BM25_DIR.exists() else None

    def _is_chunk_allowed(
        self,
        ch: Dict[str, Any],
        domain: Optional[str],
        only_valid: bool,
        as_of_date: Optional[str],
    ) -> bool:
        if only_valid and ch.get("status") != "còn hiệu lực":
            return False
        if domain and ch.get("domain") != domain:
            return False
        if as_of_date and not is_effective_at(ch, as_of_date, self.doc_meta_map):
            return False
        return True

    def _compute_routing_alignment(
        self,
        ch: Dict[str, Any],
        preferred_vehicles: List[str],
        preferred_topics: List[str],
    ) -> Tuple[float, float]:
        """
        Tính điểm tương thích ngữ nghĩa theo nhóm phương tiện & chuyên đề (Phase 10.1):
        Trả về (rrf_delta, rerank_delta).
        - Cộng điểm nhẹ khi khớp phương tiện hoặc chuyên đề.
        - Trừ điểm mềm khi chunk thuộc riêng một loại phương tiện khác (vd: hỏi xe máy nhưng chunk chỉ quy định ô tô).
        - Giữ nguyên (0.0) với quy định chung ("tat_ca").
        """
        rrf_delta = 0.0
        rerank_delta = 0.0

        q_vehicles = set(preferred_vehicles) & SPECIFIC_VEHICLE_TAGS
        if q_vehicles:
            ch_vehicles = set(ch.get("vehicle_scopes") or ["tat_ca"])
            ch_specific = ch_vehicles & SPECIFIC_VEHICLE_TAGS
            if ch_specific & q_vehicles:
                rrf_delta += 0.008
                rerank_delta += 0.04
            elif ch_specific and "tat_ca" not in ch_vehicles:
                rrf_delta -= 0.006
                rerank_delta -= 0.06

        if preferred_topics:
            ch_topic = ch.get("topic_group") or ""
            if ch_topic in preferred_topics:
                rrf_delta += 0.005
                rerank_delta += 0.025

        return rrf_delta, rerank_delta

    def _matches_target_doc_scope(self, ch: Dict[str, Any], base_doc_id: str) -> int:
        base_meta = self.doc_meta_map.get(base_doc_id, {})
        base_title_low = (base_meta.get("doc_title") or base_meta.get("title") or "").lower()
        base_keys = _extract_doc_keys(f"{base_doc_id} {base_meta.get('doc_number', '')}")

        dieu_title_low = ch.get("dieu_title", "").lower()
        raw_text = ch.get("raw_text", "")
        raw_low = raw_text.lower()

        core_title = re.sub(r"^(?:luật|nghị\s+định|thông\s+tư)\s+", "", base_title_low).strip()

        if "sửa đổi, bổ sung" in dieu_title_low:
            if (core_title and core_title in dieu_title_low) or any(k in dieu_title_low for k in base_keys):
                return 1
            return -1

        mentioned_keys = _extract_doc_keys(raw_text)
        own_keys = _extract_doc_keys(f"{ch.get('doc_id', '')} {ch.get('doc_number', '')}")
        foreign_keys = mentioned_keys - own_keys - base_keys
        if foreign_keys and not (mentioned_keys & base_keys) and not (core_title and core_title in raw_low):
            return -1

        if (core_title and core_title in raw_low) or (mentioned_keys & base_keys):
            return 1

        return 0

    def _find_valid_amendments_for_source(
        self,
        base_doc_id: str,
        base_dieu: str,
        base_chunk_id: str,
        base_context_text: str,
        domain: Optional[str],
        only_valid: bool,
        as_of_date: Optional[str],
        query: str = "",
    ) -> List[Dict[str, Any]]:
        article_key = (base_doc_id, base_dieu.lower())
        candidates: List[Dict[str, Any]] = []
        seen_ids: Set[str] = {base_chunk_id}

        for a in self.amendments_by_target.get(article_key, []):
            cid = a["chunk_id"]
            if cid in seen_ids:
                continue
            if not self._is_chunk_allowed(a, domain=domain, only_valid=only_valid, as_of_date=as_of_date):
                continue
            if self._matches_target_doc_scope(a, base_doc_id) < 0:
                continue
            candidates.append(a)
            seen_ids.add(cid)

        base_text_low = (base_context_text or "").lower()
        for a in self.global_amendments_by_doc.get(base_doc_id, []):
            cid = a["chunk_id"]
            if cid in seen_ids:
                continue
            if not self._is_chunk_allowed(a, domain=domain, only_valid=only_valid, as_of_date=as_of_date):
                continue
            if self._matches_target_doc_scope(a, base_doc_id) < 0:
                continue
            quoted_phrases = _extract_quoted_phrases(a.get("raw_text", ""))
            if quoted_phrases and any(phrase in base_text_low for phrase in quoted_phrases):
                candidates.append(a)
                seen_ids.add(cid)

        code_tokens = _extract_code_tokens(query)
        amending_doc_ids = self.amending_docs_by_base.get(base_doc_id, set())
        if code_tokens and amending_doc_ids:
            for ch in self.chunks:
                if ch.get("doc_id") not in amending_doc_ids:
                    continue
                cid = ch["chunk_id"]
                if cid in seen_ids:
                    continue
                if not self._is_chunk_allowed(ch, domain=domain, only_valid=only_valid, as_of_date=as_of_date):
                    continue
                if self._matches_target_doc_scope(ch, base_doc_id) < 0:
                    continue
                compact_blob = _compact_alnum(
                    f"{ch.get('dieu_title', '')} {ch.get('text', '')} {ch.get('raw_text', '')}"
                )
                if any(ct in compact_blob for ct in code_tokens):
                    candidates.append(ch)
                    seen_ids.add(cid)

        return candidates

    def _expand_valid_amendments(
        self,
        results: List[Dict[str, Any]],
        domain: Optional[str],
        only_valid: bool,
        as_of_date: Optional[str],
        top_k: int,
        max_extra: int = 4,
        query: str = "",
    ) -> List[Dict[str, Any]]:
        if not results:
            return results

        q_tokens = set(tokenize_legal_vi(query))
        code_tokens = _extract_code_tokens(query)
        present_chunk_ids: Set[str] = {r["chunk_id"] for r in results}
        injected: List[Dict[str, Any]] = []

        for base_res in results[:3]:
            valid_amends = self._find_valid_amendments_for_source(
                base_doc_id=base_res["doc_id"],
                base_dieu=str(base_res.get("dieu", "")),
                base_chunk_id=base_res["chunk_id"],
                base_context_text=base_res.get("context_text", ""),
                domain=domain,
                only_valid=only_valid,
                as_of_date=as_of_date,
                query=query,
            )
            if not valid_amends:
                continue

            base_khoan = str(base_res.get("khoan", "")).strip()

            def _amend_priority(ch: Dict[str, Any]) -> Tuple[int, int, int]:
                raw_low = ch.get("raw_text", "").lower()
                compact_blob = _compact_alnum(f"{ch.get('text', '')} {raw_low}")
                code_hit = 1 if (code_tokens and any(ct in compact_blob for ct in code_tokens)) else 0
                scope_score = max(0, self._matches_target_doc_scope(ch, base_res["doc_id"]))
                khoan_hit = (
                    1
                    if (
                        base_khoan
                        and base_khoan != "0"
                        and re.search(rf"\bkhoản\s+{re.escape(base_khoan)}\b", raw_low)
                    )
                    else 0
                )
                global_hit = 1 if any(kw in raw_low for kw in GLOBAL_REPLACEMENT_TRIGGERS) else 0
                overlap = len(q_tokens & set(tokenize_legal_vi(raw_low))) if q_tokens else 0
                return (
                    code_hit * 4 + khoan_hit * 3 + global_hit * 2 + scope_score,
                    khoan_hit + global_hit,
                    overlap,
                )

            valid_amends.sort(key=_amend_priority, reverse=True)

            base_res["has_amendment"] = True
            pointer_notes: List[str] = []

            for idx_a, a in enumerate(valid_amends):
                a_eff = a.get("effective_date") or self.doc_meta_map.get(a["doc_id"], {}).get("effective_date")
                pointer_notes.append(f"{a['citation']} (hiệu lực từ {a_eff or 'N/A'})")

                if a["chunk_id"] in present_chunk_ids or len(injected) >= max_extra:
                    continue

                present_chunk_ids.add(a["chunk_id"])
                injected_score = round(float(base_res["rerank_score"]) - 0.002 * (idx_a + 1), 4)
                injected.append({
                    "chunk_id": a["chunk_id"],
                    "parent_id": a["parent_id"],
                    "doc_id": a["doc_id"],
                    "citation": a["citation"],
                    "doc_number": a["doc_number"],
                    "effective_date": a_eff,
                    "amends_doc_id": a.get("amends_doc_id") or base_res["doc_id"],
                    "applied_as_of_date": as_of_date,
                    "dieu": a["dieu"],
                    "khoan": a.get("khoan", "0"),
                    "dieu_title": a["dieu_title"],
                    "topic_group": a.get("topic_group"),
                    "vehicle_scopes": a.get("vehicle_scopes"),
                    "rerank_score": injected_score,
                    "context_scope": "amendment_link",
                    "has_amendment": False,
                    "is_injected_amendment": True,
                    "linked_base_doc_id": base_res["doc_id"],
                    "context_text": _enrich_with_title(a),
                })

            if pointer_notes:
                unique_notes = "; ".join(dict.fromkeys(pointer_notes))
                base_res["context_text"] = (
                    f"{base_res['context_text']}\n\n"
                    f"[LƯU Ý HIỆU LỰC: Nội dung liên quan có sửa đổi, bổ sung tại {unique_notes} — đối chiếu nguồn đi kèm.]"
                )

        if not injected:
            return results

        primary = results[:top_k]
        floor_score = float(primary[-1].get("rerank_score", 0.0)) if primary else 0.0
        for idx_inj, item in enumerate(injected):
            item["rerank_score"] = round(
                min(float(item.get("rerank_score", 0.0)), floor_score - 0.001 * (idx_inj + 1)),
                4,
            )
        return primary + injected[:max_extra]

    def _resolve_doc_id_by_ref(self, ref_str: Optional[str], fallback_doc_id: str) -> str:
        if not ref_str:
            return fallback_doc_id
        ref_low = ref_str.strip().lower()
        for d_num_low, did in self.doc_num_to_id.items():
            if ref_low in d_num_low or d_num_low.startswith(ref_low):
                return did
        return fallback_doc_id

    def _expand_cross_references(
        self,
        results: List[Dict[str, Any]],
        domain: Optional[str],
        only_valid: bool,
        as_of_date: Optional[str],
        max_extra: int = 2,
    ) -> List[Dict[str, Any]]:
        """
        Phase 10.2 (Multi-Hop Cross-Reference): Tự động nạp điều khoản được dẫn chiếu
        bởi 2 nguồn kết quả hàng đầu (ví dụ: 'vi phạm quy định tại khoản 3 Điều 9').
        """
        if not results or max_extra <= 0:
            return results

        covered_articles: Set[Tuple[str, str]] = {
            (r.get("doc_id", ""), str(r.get("dieu", "")).lower())
            for r in results
            if r.get("context_scope") == "full_article"
        }
        covered_clauses: Set[Tuple[str, str, str]] = {
            (r.get("doc_id", ""), str(r.get("dieu", "")).lower(), str(r.get("khoan", "")).lower())
            for r in results
        }
        present_chunk_ids: Set[str] = {r["chunk_id"] for r in results}
        injected_refs: List[Dict[str, Any]] = []

        for base_res in results[:2]:
            if len(injected_refs) >= max_extra:
                break
            ctx_text = base_res.get("context_text", "")
            for m in RE_CROSS_REF_DETAIL.finditer(ctx_text):
                if len(injected_refs) >= max_extra:
                    break
                target_khoan = (m.group(1) or "").strip().lower()
                is_self_dieu = bool(m.group(2))
                target_dieu = (
                    str(base_res.get("dieu", "")).lower()
                    if is_self_dieu
                    else (m.group(3) or "").strip().lower()
                )
                if not target_dieu:
                    continue

                target_doc_id = self._resolve_doc_id_by_ref(
                    m.group(4), base_res.get("doc_id", "")
                )

                if (target_doc_id, target_dieu) in covered_articles:
                    continue
                if target_khoan and (target_doc_id, target_dieu, target_khoan) in covered_clauses:
                    continue

                matched_chunk: Optional[Dict[str, Any]] = None
                for ch in self.chunks:
                    if ch.get("doc_id") != target_doc_id:
                        continue
                    if str(ch.get("dieu", "")).lower() != target_dieu:
                        continue
                    if not self._is_chunk_allowed(
                        ch, domain=domain, only_valid=only_valid, as_of_date=as_of_date
                    ):
                        continue
                    if target_khoan:
                        if str(ch.get("khoan", "")).lower() == target_khoan:
                            matched_chunk = ch
                            break
                    elif matched_chunk is None:
                        matched_chunk = ch

                if not matched_chunk or matched_chunk["chunk_id"] in present_chunk_ids:
                    continue

                present_chunk_ids.add(matched_chunk["chunk_id"])
                covered_clauses.add((target_doc_id, target_dieu, str(matched_chunk.get("khoan", "")).lower()))
                eff_date = matched_chunk.get("effective_date") or self.doc_meta_map.get(target_doc_id, {}).get("effective_date")

                injected_refs.append({
                    "chunk_id": matched_chunk["chunk_id"],
                    "parent_id": matched_chunk["parent_id"],
                    "doc_id": matched_chunk["doc_id"],
                    "citation": matched_chunk["citation"],
                    "doc_number": matched_chunk["doc_number"],
                    "effective_date": eff_date,
                    "amends_doc_id": matched_chunk.get("amends_doc_id"),
                    "applied_as_of_date": as_of_date,
                    "dieu": matched_chunk["dieu"],
                    "khoan": matched_chunk.get("khoan", "0"),
                    "dieu_title": matched_chunk["dieu_title"],
                    "topic_group": matched_chunk.get("topic_group"),
                    "vehicle_scopes": matched_chunk.get("vehicle_scopes"),
                    "rerank_score": round(max(0.0, float(base_res["rerank_score"]) - 0.005), 4),
                    "context_scope": "cross_ref_link",
                    "has_amendment": False,
                    "is_injected_amendment": False,
                    "is_cross_ref": True,
                    "linked_base_doc_id": base_res["doc_id"],
                    "context_text": (
                        f"[DẪN CHIẾU PHÁP LÝ LIÊN QUAN TỪ {base_res['citation']}]\n"
                        f"{_enrich_with_title(matched_chunk)}"
                    ),
                })

        if not injected_refs:
            return results

        floor_score = float(results[-1].get("rerank_score", 0.0))
        for idx_r, item in enumerate(injected_refs):
            item["rerank_score"] = round(
                max(0.0, min(float(item["rerank_score"]), floor_score - 0.001 * (idx_r + 1))),
                4,
            )
        return results + injected_refs

    def _load_existing_qdrant_vectors(self) -> Dict[str, List[float]]:
        """Đọc các vector đã lưu trên Qdrant theo chunk_id để tái sử dụng khi chạy Incremental Indexing."""
        if not self.qdrant.collection_exists(COLLECTION_NAME):
            return {}
        cached_vectors: Dict[str, List[float]] = {}
        try:
            offset = None
            while True:
                records, offset = self.qdrant.scroll(
                    collection_name=COLLECTION_NAME,
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=True,
                )
                for rec in records:
                    payload = rec.payload or {}
                    cid = payload.get("chunk_id")
                    if cid and rec.vector is not None:
                        cached_vectors[cid] = list(rec.vector)
                if offset is None:
                    break
        except Exception:
            return {}
        return cached_vectors

    def build_indexes(
        self,
        batch_size: int = EMBEDDING_BATCH_SIZE,
        force_rebuild: bool = False,
    ) -> int:
        """
        Xây dựng / cập nhật chỉ mục BM25S và Qdrant Vector (hỗ trợ Incremental Indexing).
        Chỉ tính lại embedding GPU cho các văn bản mới thêm hoặc vừa thay đổi nội dung.
        """
        if not self.chunks:
            raise FileNotFoundError(f"Không có dữ liệu tại {CHUNKS_FILE}. Hãy chạy scripts/01_ingest_docs.py trước.")

        corpus_tokens = [tokenize_legal_vi(_enrich_with_title(c)) for c in self.chunks]
        bm25 = bm25s.BM25()
        bm25.index(corpus_tokens, show_progress=False)
        BM25_DIR.mkdir(parents=True, exist_ok=True)
        bm25.save(str(BM25_DIR))
        self.bm25 = bm25

        new_fingerprints = _compute_doc_fingerprints(self.chunks)
        old_manifest: Dict[str, Any] = {}
        if not force_rebuild and INDEX_MANIFEST_FILE.exists():
            try:
                old_manifest = json.loads(INDEX_MANIFEST_FILE.read_text(encoding="utf-8"))
            except Exception:
                old_manifest = {}

        same_model = old_manifest.get("embedding_model") == EMBEDDING_MODEL
        old_doc_hashes: Dict[str, str] = old_manifest.get("doc_hashes", {}) if same_model else {}

        unchanged_docs: Set[str] = {
            doc_id
            for doc_id, fp in new_fingerprints.items()
            if old_doc_hashes.get(doc_id) == fp
        }
        removed_docs: Set[str] = set(old_doc_hashes.keys()) - set(new_fingerprints.keys())
        changed_or_new_docs: Set[str] = set(new_fingerprints.keys()) - unchanged_docs

        existing_vec_map: Dict[str, List[float]] = {}
        if unchanged_docs and not force_rebuild:
            existing_vec_map = self._load_existing_qdrant_vectors()

        final_vectors: List[Optional[List[float]]] = [None] * len(self.chunks)
        encode_indices: List[int] = []
        encode_texts: List[str] = []

        for idx, ch in enumerate(self.chunks):
            doc_id = ch.get("doc_id", "")
            cid = ch.get("chunk_id", "")
            if doc_id in unchanged_docs and cid in existing_vec_map:
                final_vectors[idx] = existing_vec_map[cid]
            else:
                encode_indices.append(idx)
                encode_texts.append(_enrich_with_title(ch))

        if encode_texts:
            with torch.inference_mode():
                new_embeddings = self.embed_model.encode(
                    encode_texts,
                    batch_size=batch_size,
                    show_progress_bar=True,
                    normalize_embeddings=True,
                )
            for local_i, global_idx in enumerate(encode_indices):
                final_vectors[global_idx] = new_embeddings[local_i].tolist()

        vec_dim = len(final_vectors[0]) if final_vectors and final_vectors[0] is not None else 1024

        if self.qdrant.collection_exists(COLLECTION_NAME):
            self.qdrant.delete_collection(COLLECTION_NAME)

        self.qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=vec_dim, distance=Distance.COSINE),
        )
        for field_name in ("status", "domain"):
            try:
                self.qdrant.create_payload_index(
                    collection_name=COLLECTION_NAME,
                    field_name=field_name,
                    field_schema=PayloadSchemaType.KEYWORD,
                )
            except Exception:
                pass

        points = [
            PointStruct(
                id=idx,
                vector=final_vectors[idx],
                payload=self.chunks[idx],
            )
            for idx in range(len(self.chunks))
        ]
        for start in range(0, len(points), 256):
            self.qdrant.upsert(collection_name=COLLECTION_NAME, points=points[start : start + 256])

        reused_chunks = len(self.chunks) - len(encode_indices)
        self.last_index_stats = {
            "mode": "full_rebuild" if force_rebuild or not old_doc_hashes else "incremental",
            "embedding_model": EMBEDDING_MODEL,
            "total_docs": len(new_fingerprints),
            "unchanged_docs": len(unchanged_docs),
            "changed_or_new_docs": sorted(changed_or_new_docs),
            "removed_docs": sorted(removed_docs),
            "total_chunks": len(self.chunks),
            "reused_vector_chunks": reused_chunks,
            "newly_encoded_chunks": len(encode_indices),
            "vector_dim": vec_dim,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }

        INDEX_MANIFEST_FILE.parent.mkdir(parents=True, exist_ok=True)
        manifest_payload = {
            "embedding_model": EMBEDDING_MODEL,
            "vector_dim": vec_dim,
            "total_chunks": len(self.chunks),
            "updated_at": self.last_index_stats["updated_at"],
            "doc_hashes": new_fingerprints,
        }
        INDEX_MANIFEST_FILE.write_text(
            json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return len(points)

    def _direct_citation_lookup(
        self,
        query: str,
        domain: Optional[str] = None,
        only_valid: bool = True,
        as_of_date: Optional[str] = None,
    ) -> Tuple[List[int], set]:
        dieu_matches = re.findall(r"\bĐiều\s+(\d+[a-zđ]?)\b", query, flags=re.IGNORECASE)
        code_tokens = _extract_code_tokens(query)
        if not dieu_matches and not code_tokens:
            return [], set()

        khoan_matches = re.findall(r"\bkhoản\s+(\d+[a-z]?)\b", query, flags=re.IGNORECASE)
        doc_num_matches = re.findall(r"\b(\d+/\d{4}(?:/[A-ZĐ\-]+)?)\b", query, flags=re.IGNORECASE)
        target_dieus = {d.lower() for d in dieu_matches}
        target_khoans = {k.lower() for k in khoan_matches}
        target_docs = [d.lower() for d in doc_num_matches]

        exact_clause_hits: List[int] = []
        code_hits: List[int] = []
        article_hits_by_doc: Dict[str, List[int]] = {}

        for idx, ch in enumerate(self.chunks):
            if not self._is_chunk_allowed(ch, domain=domain, only_valid=only_valid, as_of_date=as_of_date):
                continue

            if code_tokens:
                compact_txt = _compact_alnum(ch.get("text", ""))
                if any(ct in compact_txt for ct in code_tokens):
                    code_hits.append(idx)

            if not target_dieus or ch.get("dieu", "").lower() not in target_dieus:
                continue
            if target_docs:
                doc_num = ch.get("doc_number", "").lower()
                if not any(td in doc_num for td in target_docs):
                    continue

            raw_low = ch.get("raw_text", "").lower()
            ch_khoan = str(ch.get("khoan", "")).lower()
            is_direct_clause = bool(target_khoans) and (ch_khoan in target_khoans)
            is_mentioned_clause = bool(target_khoans) and any(
                re.search(rf"\bkhoản\s+{re.escape(tk)}\b", raw_low) for tk in target_khoans
            )
            if is_direct_clause:
                exact_clause_hits.append(idx)
            elif is_mentioned_clause or not target_khoans:
                article_hits_by_doc.setdefault(ch["doc_id"], []).append(idx)

        balanced_article_hits: List[int] = []
        for doc_indices in article_hits_by_doc.values():
            balanced_article_hits.extend(doc_indices[:6])

        ordered_ids = list(dict.fromkeys(code_hits + exact_clause_hits + balanced_article_hits))
        strong_floor_ids = set(code_hits) | (set(exact_clause_hits) if target_khoans else set(ordered_ids))
        return ordered_ids, strong_floor_ids

    def search(
        self,
        query: str,
        top_k: int = 6,
        domain: Optional[str] = "giao_thong",
        only_valid: bool = True,
        as_of_date: Optional[str] = None,
        candidate_pool: int = 40,
        expand_parent: bool = True,
        max_parent_chars: int = 5500,
        use_dense: bool = True,
        use_bm25: bool = True,
        use_direct_lookup: bool = True,
        use_reranker: bool = True,
        attach_tail_penalty: bool = True,
        attach_amendments: bool = True,
        attach_cross_refs: bool = True,
        preferred_vehicles: Optional[List[str]] = None,
        preferred_topics: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        if use_bm25 and self.bm25 is None:
            raise RuntimeError("Chưa có BM25 index. Hãy chạy scripts/02_build_index.py trước.")

        norm_date = normalize_as_of_date(as_of_date)

        if preferred_vehicles is None or preferred_topics is None:
            auto_plan = build_query_routing_plan(query)
            active_vehicles = auto_plan.vehicle_scopes if preferred_vehicles is None else preferred_vehicles
            active_topics = auto_plan.topic_groups if preferred_topics is None else preferred_topics
        else:
            active_vehicles = preferred_vehicles
            active_topics = preferred_topics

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
            fetch_limit = min(len(self.chunks), candidate_pool * 3) if norm_date else candidate_pool
            raw_dense_hits = self.qdrant.query_points(
                collection_name=COLLECTION_NAME,
                query=q_vec,
                query_filter=q_filter,
                limit=fetch_limit,
            ).points
            for hit in raw_dense_hits:
                idx = int(hit.id)
                if 0 <= idx < len(self.chunks) and self._is_chunk_allowed(
                    self.chunks[idx], domain=domain, only_valid=only_valid, as_of_date=norm_date
                ):
                    dense_hits.append(hit)
                    if len(dense_hits) >= candidate_pool:
                        break

        sparse_ids: List[int] = []
        if use_bm25:
            q_tokens = tokenize_legal_vi(query)
            if q_tokens:
                k_fetch = min(len(self.chunks), candidate_pool * 4)
                doc_ids, scores = self.bm25.retrieve([q_tokens], k=k_fetch, show_progress=False)
                for doc_id, score in zip(doc_ids[0], scores[0]):
                    if float(score) <= 0:
                        continue
                    idx = int(doc_id)
                    ch = self.chunks[idx]
                    if not self._is_chunk_allowed(
                        ch, domain=domain, only_valid=only_valid, as_of_date=norm_date
                    ):
                        continue
                    sparse_ids.append(idx)
                    if len(sparse_ids) >= candidate_pool:
                        break

        direct_ids, strong_direct_set = (
            self._direct_citation_lookup(
                query, domain=domain, only_valid=only_valid, as_of_date=norm_date
            )
            if use_direct_lookup
            else ([], set())
        )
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

        if active_vehicles or active_topics:
            for idx in list(rrf_scores.keys()):
                rrf_delta, _ = self._compute_routing_alignment(
                    self.chunks[idx], active_vehicles, active_topics
                )
                rrf_scores[idx] = max(0.0, rrf_scores[idx] + rrf_delta)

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
                elif active_vehicles or active_topics:
                    _, rr_delta = self._compute_routing_alignment(c, active_vehicles, active_topics)
                    if rr_delta > 0:
                        # Chỉ cộng điểm tuyệt đối khi ứng viên đã vượt ngưỡng liên quan, tránh làm sai lệch OOS
                        score = score + rr_delta if score >= 0.05 else score * 1.12
                    elif rr_delta < 0:
                        score = score + rr_delta
                    score = max(0.0, min(1.0, score))
                scored_candidates.append((c, score))
            ranked = sorted(scored_candidates, key=lambda x: x[1], reverse=True)
        else:
            ranked = [(c, rrf_scores[idx]) for idx, c in candidates]

        top_items = ranked[:top_k]

        results: List[Dict[str, Any]] = []
        seen_parent_ids = set()
        attached_tail_articles = set()

        for ch, score in top_items:
            parent_id = ch["parent_id"]
            parent_obj = self.parents_map.get(parent_id)
            article_key = (ch["doc_id"], ch["dieu"].lower())
            eff_date = ch.get("effective_date") or self.doc_meta_map.get(ch["doc_id"], {}).get("effective_date")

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

            results.append({
                "chunk_id": ch["chunk_id"],
                "parent_id": parent_id,
                "doc_id": ch["doc_id"],
                "citation": ch["citation"],
                "doc_number": ch["doc_number"],
                "effective_date": eff_date,
                "amends_doc_id": ch.get("amends_doc_id"),
                "applied_as_of_date": norm_date,
                "dieu": ch["dieu"],
                "khoan": ch.get("khoan", "0"),
                "dieu_title": ch["dieu_title"],
                "topic_group": ch.get("topic_group"),
                "vehicle_scopes": ch.get("vehicle_scopes"),
                "rerank_score": round(score, 4),
                "context_scope": context_scope,
                "has_amendment": False,
                "is_injected_amendment": False,
                "is_cross_ref": False,
                "context_text": context_text,
            })

        if attach_amendments:
            results = self._expand_valid_amendments(
                results=results,
                domain=domain,
                only_valid=only_valid,
                as_of_date=norm_date,
                top_k=top_k,
                max_extra=4,
                query=query,
            )

        if attach_cross_refs:
            results = self._expand_cross_references(
                results=results,
                domain=domain,
                only_valid=only_valid,
                as_of_date=norm_date,
                max_extra=2,
            )

        return results