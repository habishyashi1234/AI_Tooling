"""
main.py
FastAPI backend for OperationsIQ.
"""

import os
from pathlib import Path

import chromadb
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import AzureOpenAI

from ingestion.pipeline import IngestionPipeline
from agents.graph import HybridRetriever, build_agent_graph, AgentState

# ─── Initialisation ───────────────────────────────────────────────────────────

app = FastAPI(title="OperationsIQ API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Azure OpenAI client
azure_client = AzureOpenAI(
    api_key=os.environ["AZURE_OPENAI_KEY"],
    api_version="2024-02-01",
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"]
)

# Chroma vector store
chroma_client = chromadb.HttpClient(
    host=os.getenv("CHROMA_HOST", "localhost"),
    port=8001
)
collection = chroma_client.get_or_create_collection(
    name="operations_docs",
    metadata={"hnsw:space": "cosine"}
)

# Ingestion pipeline
pipeline = IngestionPipeline(azure_client, collection)

DOCUMENTS_DIR = Path(os.getenv("DOCUMENTS_DIR", "./documents"))
DOCUMENTS_DIR.mkdir(exist_ok=True)

# Load all existing documents on startup
for doc_path in DOCUMENTS_DIR.iterdir():
    if doc_path.suffix.lower() in [".pdf", ".docx", ".xlsx"]:
        pipeline.process_document(doc_path)


# ─── Request/Response Models ──────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str
    session_id: str = "default"


class QueryResponse(BaseModel):
    answer: str
    citations: list[str]
    confidence: str    # "high" | "medium" | "low"
    chunks_used: int


class IngestResponse(BaseModel):
    filename: str
    chunks_indexed: int
    status: str


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest) -> QueryResponse:
    """
    Answer a natural language question from indexed documents.
    Uses hybrid retrieval (BM25 + dense) and GPT-4o synthesis.
    """
    if not pipeline.bm25_index:
        raise HTTPException(
            status_code=503,
            detail="No documents indexed yet. Please upload documents first."
        )

    retriever = HybridRetriever(
        chroma_collection=collection,
        bm25_index=pipeline.bm25_index,
        bm25_chunks=pipeline.bm25_chunks,
        azure_client=azure_client
    )

    graph = build_agent_graph(azure_client, retriever)

    initial_state: AgentState = {
        "query": request.query,
        "query_type": "",
        "sub_queries": [],
        "retrieved_chunks": [],
        "answer": "",
        "citations": [],
        "error": ""
    }

    result = graph.invoke(initial_state)

    n_chunks = len(result["retrieved_chunks"])
    confidence = "high" if n_chunks >= 5 else "medium" if n_chunks >= 2 else "low"

    return QueryResponse(
        answer=result["answer"],
        citations=result["citations"],
        confidence=confidence,
        chunks_used=n_chunks
    )


@app.post("/ingest", response_model=IngestResponse)
async def ingest_document(file: UploadFile = File(...)) -> IngestResponse:
    """
    Upload and index a new document.
    Supported: PDF, DOCX, XLSX.
    """
    allowed_types = {
        "application/pdf": ".pdf",
        "application/vnd.openxmlformats-officedocument"
        ".wordprocessingml.document": ".docx",
        "application/vnd.openxmlformats-officedocument"
        ".spreadsheetml.sheet": ".xlsx"
    }

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}"
        )

    save_path = DOCUMENTS_DIR / file.filename
    content = await file.read()
    save_path.write_bytes(content)

    chunks_indexed = pipeline.process_document(save_path)

    return IngestResponse(
        filename=file.filename,
        chunks_indexed=chunks_indexed,
        status="indexed"
    )


@app.get("/status")
async def status():
    """Health check and index statistics."""
    return {
        "status": "running",
        "documents_indexed": len(list(DOCUMENTS_DIR.iterdir())),
        "chunks_in_index": collection.count(),
        "bm25_ready": pipeline.bm25_index is not None
    }


@app.get("/health")
async def health():
    return {"status": "ok"}
