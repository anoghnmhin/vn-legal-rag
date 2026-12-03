import json
import statistics
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.ingestion.legal_parser import parse_legal_document

RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
META_FILE = RAW_DIR / "metadata.json"


def save_jsonl(records, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def resolve_doc_path(rel_pattern: str) -> Path:
    """Hỗ trợ đường dẫn lồng nhau trong thư mục con và pattern có dấu *."""
    if "*" in rel_pattern:
        matches = sorted(RAW_DIR.glob(rel_pattern))
        if matches:
            return matches[0]
    return RAW_DIR / rel_pattern


def main():
    if not META_FILE.exists():
        print(f"[LỖI] Không tìm thấy {META_FILE}. Hãy tạo file metadata.json trước.")
        return

    registry = json.loads(META_FILE.read_text(encoding="utf-8"))
    all_parents, all_chunks = [], []

    print("=" * 65)
    print("BẮT ĐẦU CHUẨN HÓA & PHÂN TÁCH VĂN BẢN PHÁP LUẬT (PHASE 2)")
    print("=" * 65)

    for doc_meta in registry:
        file_path = resolve_doc_path(doc_meta["filename"])
        if not file_path.exists():
            legacy_doc = file_path.with_suffix(".doc")
            if legacy_doc.exists():
                print(
                    f"[LỖI ĐỊNH DẠNG] {legacy_doc.name} đang là file .doc cũ. "
                    f"Hãy mở bằng Word và Save As sang .docx!"
                )
            else:
                print(f"[BỎ QUA] Chưa có file: {file_path}")
            continue

        parents, chunks = parse_legal_document(file_path, doc_meta)
        all_parents.extend(parents)
        all_chunks.extend(chunks)

        addon_count = sum(1 for c in chunks if c["is_addon_penalty"])
        split_count = sum(1 for c in chunks if c["part_total"] > 1)
        print(
            f"[OK] {doc_meta['doc_number']:<18} | "
            f"{len(parents):>3} Điều | {len(chunks):>4} Chunks | "
            f"Trừ điểm/Bổ sung: {addon_count:>2} | Khoản dài đã tách: {split_count:>2}"
        )

    if not all_chunks:
        print("\n[CẢNH BÁO] Chưa parse được chunk nào. Kiểm tra lại tên file trong data/raw/.")
        return

    save_jsonl(all_parents, PROCESSED_DIR / "parents.jsonl")
    save_jsonl(all_chunks, PROCESSED_DIR / "chunks.jsonl")

    lengths = [c["char_len"] for c in all_chunks]
    print("-" * 65)
    print(f"TỔNG CỘNG       : {len(all_parents)} Điều (parents) -> {len(all_chunks)} Chunks")
    print(
        f"Độ dài chunk    : Min={min(lengths)} | Median={int(statistics.median(lengths))} "
        f"| Max={max(lengths)} ký tự"
    )
    print(f"Đã lưu tại      : {PROCESSED_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()