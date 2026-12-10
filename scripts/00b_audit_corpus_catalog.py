import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Set

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

RAW_DIR = ROOT_DIR / "data" / "raw"
METADATA_FILE = RAW_DIR / "metadata.json"
REPORT_FILE = ROOT_DIR / "data" / "processed" / "corpus_catalog_audit.md"

VALID_TOPIC_GROUPS = {
    "01_quy_tac_va_xu_phat",
    "02_ha_tang_va_van_tai",
    "03_bao_hieu_duong_bo",
    "04_dao_tao_sat_hach_gplx",
    "05_dang_kiem_va_bao_hiem",
    "06_tuan_tra_tai_nan_dang_ky",
}


def _is_valid_date(date_str: Any) -> bool:
    if not isinstance(date_str, str):
        return False
    try:
        datetime.strptime(date_str.strip(), "%Y-%m-%d")
        return True
    except ValueError:
        return False


def _normalize_rel_path(p: Path) -> str:
    return p.relative_to(RAW_DIR).as_posix()


def main() -> None:
    if not METADATA_FILE.exists():
        print(f"[Lỗi] Không tìm thấy file {METADATA_FILE}")
        sys.exit(1)

    raw_data = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
    if isinstance(raw_data, dict) and "documents" in raw_data:
        docs: List[Dict[str, Any]] = raw_data["documents"]
    elif isinstance(raw_data, list):
        docs = raw_data
    else:
        print("[Lỗi] metadata.json phải là danh sách (list) hoặc object có khóa 'documents'.")
        sys.exit(1)

    errors: List[str] = []
    warnings: List[str] = []
    doc_map: Dict[str, Dict[str, Any]] = {}
    registered_paths: Set[str] = set()
    topic_counter: Counter = Counter()

    for idx, item in enumerate(docs, 1):
        doc_id = (item.get("doc_id") or "").strip()
        if not doc_id:
            errors.append(f"Mục #{idx}: Thiếu trường 'doc_id'.")
            continue
        if doc_id in doc_map:
            errors.append(f"Mục #{idx}: Trùng lặp 'doc_id' = {doc_id}.")
        doc_map[doc_id] = item

        rel_fp = (item.get("file_path") or "").strip()
        if not rel_fp:
            errors.append(f"[{doc_id}]: Thiếu trường 'file_path'.")
        else:
            full_fp = RAW_DIR / rel_fp
            registered_paths.add(Path(rel_fp).as_posix())
            if not full_fp.exists():
                errors.append(f"[{doc_id}]: Không tìm thấy file vật lý tại data/raw/{rel_fp}")
            elif full_fp.suffix.lower() != ".docx":
                warnings.append(f"[{doc_id}]: Định dạng '{full_fp.suffix}' chưa phải .docx chuẩn.")

        eff_date = item.get("effective_date")
        if not _is_valid_date(eff_date):
            errors.append(f"[{doc_id}]: 'effective_date' không hợp lệ ({eff_date!r}), yêu cầu YYYY-MM-DD.")

        topic = item.get("topic_group")
        if not topic:
            warnings.append(f"[{doc_id}]: Chưa gắn nhãn 'topic_group' (một trong 6 nhóm chuyên đề).")
            topic_counter["chua_phan_nhom"] += 1
        elif topic not in VALID_TOPIC_GROUPS:
            warnings.append(f"[{doc_id}]: 'topic_group' lạ ({topic!r}).")
            topic_counter[topic] += 1
        else:
            topic_counter[topic] += 1

    # Kiểm tra đồ thị quan hệ sửa đổi (amends_doc_id)
    for doc_id, item in doc_map.items():
        amends = item.get("amends_doc_id")
        if not amends:
            continue
        targets = amends if isinstance(amends, list) else [amends]
        for target_id in targets:
            if target_id not in doc_map:
                errors.append(f"[{doc_id}]: 'amends_doc_id' trỏ tới '{target_id}' không tồn tại trong metadata.json.")
                continue
            base_eff = doc_map[target_id].get("effective_date")
            amend_eff = item.get("effective_date")
            if _is_valid_date(base_eff) and _is_valid_date(amend_eff) and amend_eff < base_eff:
                warnings.append(
                    f"[{doc_id}]: Ngày hiệu lực sửa đổi ({amend_eff}) sớm hơn văn bản gốc {target_id} ({base_eff})."
                )

    # Quét file .docx chưa khai báo trong metadata.json
    all_docx = sorted(RAW_DIR.rglob("*.docx"))
    unregistered_files = [
        _normalize_rel_path(p)
        for p in all_docx
        if _normalize_rel_path(p) not in registered_paths and not p.name.startswith("~$")
    ]

    print("=== BÁO CÁO KIỂM TOÁN DANH MỤC VĂN BẢN (MỤC 9.1) ===")
    print(f"- Tổng số văn bản đã khai báo trong metadata.json : {len(docs)}")
    print(f"- Tổng số file .docx tìm thấy trong data/raw/     : {len(all_docx)}")
    print(f"- Số file .docx mới chưa khai báo                 : {len(unregistered_files)}")
    print(f"- Lỗi nghiêm trọng (Errors)                       : {len(errors)}")
    print(f"- Cảnh báo (Warnings)                             : {len(warnings)}")

    print("\n--- PHÂN BỔ THEO 6 NHÓM CHUYÊN ĐỀ ---")
    for grp in sorted(VALID_TOPIC_GROUPS):
        print(f"  {grp:<32}: {topic_counter[grp]} văn bản")
    if topic_counter["chua_phan_nhom"]:
        print(f"  {'chua_phan_nhom':<32}: {topic_counter['chua_phan_nhom']} văn bản")

    if errors:
        print("\n[!] DANH SÁCH LỖI CẦN SỬA:")
        for e in errors:
            print(f"  - {e}")

    if warnings:
        print("\n[?] DANH SÁCH CẢNH BÁO:")
        for w in warnings:
            print(f"  - {w}")

    if unregistered_files:
        print("\n[+] GỢI Ý KHUNG JSON CHO CÁC FILE MỚI CHƯA KHAI BÁO:")
        for rel in unregistered_files:
            stem_clean = re.sub(r"[^A-Za-z0-9]+", "_", Path(rel).stem).strip("_").upper()
            parent_folder = Path(rel).parent.name
            guessed_topic = parent_folder if parent_folder in VALID_TOPIC_GROUPS else "01_quy_tac_va_xu_phat"
            snippet = {
                "doc_id": stem_clean,
                "doc_number": "ĐIỀN_SỐ_HIỆU",
                "doc_type": "Thông tư",
                "title": "ĐIỀN_TÊN_VĂN_BẢN",
                "file_path": rel,
                "domain": "giao_thong",
                "topic_group": guessed_topic,
                "vehicle_scopes": ["tat_ca"],
                "effective_date": "2025-01-01",
                "amends_doc_id": None,
                "contains_tables": False,
                "contains_appendices": False,
            }
            print(json.dumps(snippet, ensure_ascii=False, indent=2) + ",")

    # Xuất báo cáo Markdown
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    md_lines = [
        "# Báo cáo Kiểm toán Danh mục Dữ liệu Mở rộng (Phase 9.1)",
        "",
        f"- **Tổng số văn bản khai báo:** `{len(docs)}`",
        f"- **File `.docx` chưa khai báo:** `{len(unregistered_files)}`",
        f"- **Lỗi cấu trúc:** `{len(errors)}` | **Cảnh báo:** `{len(warnings)}`",
        "",
        "## Độ phủ 6 Nhóm Chuyên đề Giao thông",
        "",
        "| Nhóm chuyên đề (`topic_group`) | Số lượng văn bản |",
        "| :--- | :---: |",
    ]
    for grp in sorted(VALID_TOPIC_GROUPS):
        md_lines.append(f"| `{grp}` | {topic_counter[grp]} |")
    if topic_counter["chua_phan_nhom"]:
        md_lines.append(f"| `chua_phan_nhom` | {topic_counter['chua_phan_nhom']} |")

    REPORT_FILE.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nĐã xuất báo cáo chi tiết tại: {REPORT_FILE}")


if __name__ == "__main__":
    main()