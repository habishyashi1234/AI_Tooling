"""
ingestion/pipeline.py
Document ingestion pipeline for OperationsIQ.
Handles PDF, DOCX, XLSX, HTML documents.
"""

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import pdfplumber
from docx import Document
from openpyxl import load_workbook
from rank_bm25 import BM25Okapi
import chromadb
from openai import AzureOpenAI

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """A single chunk of text with metadata."""
    id: str
    text: str
    source: str          # filename
    page: int            # page number or row number
    chunk_index: int     # position within document
    doc_type: str        # pdf | docx | xlsx | html


class DocumentParser:
    """Extracts text from different file formats."""

    def parse_pdf(self, path: Path) -> List[dict]:
        """Extract text page by page, preserving table structure."""
        pages = []
        with pdfplumber.open(path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                # Extract tables separately to preserve structure
                tables = page.extract_tables()
                text = page.extract_text() or ""

                # Replace table regions with structured text
                for table in tables:
                    table_text = "\n".join([
                        " | ".join([cell or "" for cell in row])
                        for row in table if any(row)
                    ])
                    text += f"\n\n[TABLE]\n{table_text}\n[/TABLE]\n"

                pages.append({"page": page_num, "text": text.strip()})
        return pages

    def parse_docx(self, path: Path) -> List[dict]:
        """Extract paragraphs with heading hierarchy."""
        doc = Document(path)
        sections = []
        current_section = {"page": 1, "text": ""}

        for para in doc.paragraphs:
            if para.style.name.startswith("Heading"):
                if current_section["text"]:
                    sections.append(current_section)
                current_section = {"page": len(sections) + 1, "text": para.text}
            else:
                current_section["text"] += f"\n{para.text}"

        if current_section["text"]:
            sections.append(current_section)
        return sections

    def parse_xlsx(self, path: Path) -> List[dict]:
        """Extract rows with column headers preserved."""
        wb = load_workbook(path, data_only=True)
        pages = []
        for sheet in wb.worksheets:
            rows = list(sheet.iter_rows(values_only=True))
            if not rows:
                continue
            headers = [str(h) if h else "" for h in rows[0]]
            text_rows = []
            for row in rows[1:]:
                if any(row):
                    row_text = " | ".join([
                        f"{headers[i]}: {str(v)}"
                        for i, v in enumerate(row)
                        if v is not None
                    ])
                    text_rows.append(row_text)
            pages.append({"page": 1, "text": "\n".join(text_rows)})
        return pages


class SlidingWindowChunker:
    """
    Chunks text using a sliding window with sentence boundary detection.
    Preserves table blocks as single chunks.
    """

    def __init__(self, window_tokens: int = 512, overlap_tokens: int = 64):
        self.window_tokens = window_tokens
        self.overlap_tokens = overlap_tokens

    def _token_count(self, text: str) -> int:
        # Approximate: 1 token ≈ 4 characters
        return len(text) // 4

    def chunk_page(self, text: str, source: str, page: int) -> List[Chunk]:
        chunks = []

        # Preserve [TABLE] blocks as single chunks regardless of size
        import re
        table_pattern = re.compile(r'\[TABLE\](.*?)\[/TABLE\]', re.DOTALL)
        remaining = text
        chunk_idx = 0

        for match in table_pattern.finditer(text):
            # Chunk text before the table
            before = text[:match.start()].strip()
            if before:
                chunks.extend(self._chunk_plain_text(
                    before, source, page, chunk_idx
                ))
                chunk_idx += len(chunks)

            # Keep table as one chunk
            table_text = match.group(1).strip()
            chunk_id = hashlib.md5(
                f"{source}:{page}:{chunk_idx}".encode()
            ).hexdigest()
            chunks.append(Chunk(
                id=chunk_id,
                text=table_text,
                source=source,
                page=page,
                chunk_index=chunk_idx,
                doc_type="table"
            ))
            chunk_idx += 1
            remaining = text[match.end():]

        # Chunk any remaining text
        if remaining.strip():
            chunks.extend(self._chunk_plain_text(
                remaining.strip(), source, page, chunk_idx
            ))

        return chunks

    def _chunk_plain_text(
        self, text: str, source: str, page: int, start_idx: int
    ) -> List[Chunk]:
        """Split text into overlapping sliding window chunks."""
        sentences = text.replace("\n", " ").split(". ")
        chunks = []
        current = []
        current_tokens = 0

        for sentence in sentences:
            s_tokens = self._token_count(sentence)

            if current_tokens + s_tokens > self.window_tokens and current:
                chunk_text = ". ".join(current) + "."
                chunk_id = hashlib.md5(
                    f"{source}:{page}:{start_idx + len(chunks)}".encode()
                ).hexdigest()
                chunks.append(Chunk(
                    id=chunk_id,
                    text=chunk_text,
                    source=source,
                    page=page,
                    chunk_index=start_idx + len(chunks),
                    doc_type="text"
                ))
                # Overlap: keep last N tokens worth of sentences
                overlap_sents = []
                overlap_tokens = 0
                for s in reversed(current):
                    if overlap_tokens + self._token_count(s) > self.overlap_tokens:
                        break
                    overlap_sents.insert(0, s)
                    overlap_tokens += self._token_count(s)
                current = overlap_sents
                current_tokens = overlap_tokens

            current.append(sentence)
            current_tokens += s_tokens

        if current:
            chunk_text = ". ".join(current)
            chunk_id = hashlib.md5(
                f"{source}:{page}:{start_idx + len(chunks)}".encode()
            ).hexdigest()
            chunks.append(Chunk(
                id=chunk_id,
                text=chunk_text,
                source=source,
                page=page,
                chunk_index=start_idx + len(chunks),
                doc_type="text"
            ))

        return chunks


class IngestionPipeline:
    """
    Main pipeline. Watches a folder and indexes new/modified documents.
    """

    def __init__(self, azure_client: AzureOpenAI, chroma_collection):
        self.parser = DocumentParser()
        self.chunker = SlidingWindowChunker()
        self.chroma = chroma_collection
        self.azure = azure_client
        self.bm25_corpus = []
        self.bm25_chunks = []
        self.bm25_index: Optional[BM25Okapi] = None

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of texts using Azure OpenAI."""
        response = self.azure.embeddings.create(
            model="text-embedding-3-small",
            input=texts
        )
        return [item.embedding for item in response.data]

    def process_document(self, path: Path) -> int:
        """Parse, chunk, embed and index a document. Returns chunk count."""
        suffix = path.suffix.lower()

        if suffix == ".pdf":
            pages = self.parser.parse_pdf(path)
        elif suffix == ".docx":
            pages = self.parser.parse_docx(path)
        elif suffix in [".xlsx", ".xls"]:
            pages = self.parser.parse_xlsx(path)
        else:
            logger.warning(f"Unsupported file type: {suffix}")
            return 0

        all_chunks = []
        for page_data in pages:
            chunks = self.chunker.chunk_page(
                page_data["text"],
                source=path.name,
                page=page_data["page"]
            )
            all_chunks.extend(chunks)

        if not all_chunks:
            return 0

        # Embed in batches of 100
        BATCH_SIZE = 100
        for i in range(0, len(all_chunks), BATCH_SIZE):
            batch = all_chunks[i:i + BATCH_SIZE]
            embeddings = self.embed_batch([c.text for c in batch])

            self.chroma.upsert(
                ids=[c.id for c in batch],
                embeddings=embeddings,
                documents=[c.text for c in batch],
                metadatas=[{
                    "source": c.source,
                    "page": c.page,
                    "chunk_index": c.chunk_index,
                    "doc_type": c.doc_type
                } for c in batch]
            )

        # Update BM25 index
        for chunk in all_chunks:
            tokenized = chunk.text.lower().split()
            self.bm25_corpus.append(tokenized)
            self.bm25_chunks.append(chunk)

        self.bm25_index = BM25Okapi(self.bm25_corpus)
        logger.info(f"Indexed {len(all_chunks)} chunks from {path.name}")
        return len(all_chunks)
