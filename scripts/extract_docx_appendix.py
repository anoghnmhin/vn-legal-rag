import json
import re
import sys
import zipfile
from pathlib import Path

from google import genai
from google.genai import types

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import GEMINI_API_KEY, GEMINI_MODEL

RAW_DIR = ROOT_DIR / "data" / "raw"
APPENDIX_DIR = RAW_DIR / "appendices"
META_FILE = RAW_DIR / "metadata.json"

MIME_BY_EXT = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


def inspect_and_ocr_docx(doc_id: str, docx_path: Path) -> None:
    APPENDIX_DIR.mkdir(parents=True, exist_ok=True)
    out_md = APPENDIX_DIR / f"{doc_id}.md"

    with zipfile.ZipFile(docx_path, "r") as zf:
        xml_names = [n for n in zf.namelist() if n.startswith("word/") and n.endswith(".xml")]
        all_xml_text = " ".join(
            re.sub(r"<[^>]+>", " ", zf.read(n).decode("utf-8", errors="ignore"))
            for n in xml_names
        )
        has_dkx_xml = bool(re.search(r"ĐKX\s*0?1", all_xml_text, flags=re.IGNORECASE))

        media_files = sorted(
            n for n in zf.namelist()
            if n.startswith("word/media/") and Path(n).suffix.lower() in MIME_BY_EXT
        )
        non_raster_media = sorted(
            n for n in zf.namelist()
            if n.startswith("word/media/") and Path(n).suffix.lower() not in MIME_BY_EXT
        )

        print(f"File kiểm tra     : {docx_path}")
        print(f"Có 'ĐKX01' trong XML: {has_dkx_xml}")
        print(f"Ảnh raster (PNG/JPG): {len(media_files)} | Ảnh vector (EMF/WMF): {len(non_raster_media)}")

        if has_dkx_xml:
            print("-> Văn bản đã có 'ĐKX01' trong XML, không cần OCR.")
            return

        if not media_files:
            print(
                "\n[KẾT LUẬN] File .docx này không chứa phần Phụ lục biểu mẫu (cả XML lẫn ảnh raster).\n"
                f"-> Hãy đặt file Phụ lục của {doc_id} (định dạng .pdf, .docx, .md hoặc .txt) vào:\n"
                f"   {APPENDIX_DIR / (doc_id + '.pdf')} (hoặc .docx / .md)"
            )
            return

        if not GEMINI_API_KEY:
            raise ValueError("Thiếu GEMINI_API_KEY trong .env để chạy OCR ảnh phụ lục.")

        client = genai.Client(api_key=GEMINI_API_KEY)
        extracted_blocks = []

        # Thường phần biểu mẫu nằm ở nửa sau danh sách media; quét tối đa 25 ảnh cuối
        target_media = media_files[-25:]
        print(f"-> Đang trích xuất text từ {len(target_media)} ảnh nhúng bằng {GEMINI_MODEL}...")

        for idx, m_name in enumerate(target_media, 1):
            ext = Path(m_name).suffix.lower()
            img_bytes = zf.read(m_name)
            resp = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=[
                    types.Part.from_bytes(data=img_bytes, mime_type=MIME_BY_EXT[ext]),
                    (
                        "Trích xuất nguyên văn toàn bộ chữ, ký hiệu mẫu biểu (ví dụ Mẫu ĐKX01/79...) "
                        "và nội dung trong ảnh văn bản pháp luật này. Không giải thích thêm."
                    ),
                ],
            )
            txt = (resp.text or "").strip()
            if txt:
                extracted_blocks.append(f"### Trang phụ lục {idx} ({Path(m_name).name})\n{txt}")

        if extracted_blocks:
            out_md.write_text("\n\n".join(extracted_blocks), encoding="utf-8")
            print(f"[OK] Đã lưu kết quả OCR phụ lục tại: {out_md}")


def main():
    registry = json.loads(META_FILE.read_text(encoding="utf-8"))
    for item in registry:
        if item.get("doc_id") == "TT_13_2025_BCA":
            pattern = item["filename"]
            matches = sorted(RAW_DIR.glob(pattern)) if "*" in pattern else [RAW_DIR / pattern]
            if matches and matches[0].exists():
                inspect_and_ocr_docx("TT_13_2025_BCA", matches[0])
            else:
                print(f"Không tìm thấy file khớp pattern: {pattern}")
            break


if __name__ == "__main__":
    main()