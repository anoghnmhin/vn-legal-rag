import uuid
from typing import Any

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)


class FinancialDocumentChunker:
    def __init__(
        self,
        chunk_size: int = 1500,
        chunk_overlap: int = 200,
        min_chunk_length: int = 50,
    ):
        self.min_chunk_length = min_chunk_length

        self.header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "h1"),
                ("##", "h2"),
                ("###", "h3"),
            ],
            strip_headers=False,
        )

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    @staticmethod
    def _generate_chunk_uuid(source_file: str, page_number: int, chunk_index: int) -> str:
        """Tạo UUID chuẩn tương thích 100% với Qdrant Local."""
        raw_key = f"{source_file}::p{page_number}::c{chunk_index}"
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, raw_key))

    def chunk_pages(self, pages_data: list[dict[str, Any]]) -> list[dict[str, Any]]:
        all_chunks: list[dict[str, Any]] = []

        for page in pages_data:
            source_file = page["source_file"]
            page_number = page["page_number"]
            content = page["content"]

            header_docs = self.header_splitter.split_text(content)
            sub_chunks = self.text_splitter.split_documents(header_docs)

            chunk_idx_on_page = 0
            for doc in sub_chunks:
                text = doc.page_content.strip()
                if len(text) < self.min_chunk_length:
                    continue

                headers = [
                    doc.metadata[k]
                    for k in ("h1", "h2", "h3")
                    if k in doc.metadata and doc.metadata[k]
                ]
                section_title = " - ".join(headers) if headers else "Nội dung chung"
                has_table = "|" in text and "---" in text

                chunk_id = self._generate_chunk_uuid(
                    source_file, page_number, chunk_idx_on_page
                )
                chunk_idx_on_page += 1

                all_chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "text": text,
                        "metadata": {
                            "source_file": source_file,
                            "page_number": page_number,
                            "section_title": section_title,
                            "has_table": has_table,
                        },
                    }
                )

        return all_chunks