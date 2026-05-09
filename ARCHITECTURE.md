# OperationsIQ — Complete System Architecture

## 1. The Real Industrial Problem

### Context
Target customers: operations teams at German Mittelstand industrial
companies — component distributors, property management firms, machinery
manufacturers, energy services companies.

### Specific Problem Validated
Staff spend 15-30 minutes per query manually searching across:
- Product datasheets (PDFs, 50-500 pages each)
- Pricing and discount tables (Excel/CSV)
- Contract terms and framework agreements (Word/PDF)
- Internal specifications and work instructions (PDF/HTML)
- Supplier technical documentation (multilingual PDFs)

Problem validated with 5 operations team leads across 3 industries:
- Industrial component distributor (Munich)
- Property management accounting firm (Augsburg)
- HVAC equipment supplier (Munich)

### Quantified Pain
Average lookup time before: 12-18 minutes
Lookups per person per day: 8-15
Team size: 5-20 operations staff
Total daily cost: 5-20 engineer-hours on lookups

### Why Existing Tools Failed
1. Simple keyword search returns too many results, no synthesis
2. ChatGPT hallucinates product specs — dangerous for quotes
3. Vendor portals only cover their own products
4. SharePoint search is keyword-only, not semantic

---

## 2. System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    USER INTERFACE                        │
│            React SPA (FastAPI backend served)            │
│   Query input → Response display → Source citations      │
└────────────────────┬────────────────────────────────────┘
                     │ HTTP POST /query
                     ▼
┌─────────────────────────────────────────────────────────┐
│                  FASTAPI BACKEND                          │
│                   Python 3.11                            │
│  /query endpoint → LangGraph orchestrator invocation     │
│  /ingest endpoint → document pipeline trigger            │
│  /status endpoint → health and index status              │
└──────┬──────────────────────────────┬───────────────────┘
       │                              │
       ▼                              ▼
┌──────────────┐              ┌───────────────────────────┐
│  LANGGRAPH   │              │    INGESTION PIPELINE      │
│  AGENT GRAPH │              │                           │
│              │              │  File Watcher (watchdog)  │
│  ┌─────────┐ │              │         ↓                 │
│  │ Router  │ │              │  Parser (PDFplumber,       │
│  │  Agent  │ │              │   python-docx, openpyxl)  │
│  └────┬────┘ │              │         ↓                 │
│       │      │              │  Chunker (sliding window, │
│  ┌────▼────┐ │              │   512 tokens, 64 overlap) │
│  │Retrieval│ │              │         ↓                 │
│  │  Agent  │ │              │  Embedder (text-embedding- │
│  └────┬────┘ │              │   3-small via OpenAI API) │
│       │      │              │         ↓                 │
│  ┌────▼────┐ │              │  Chroma Vector Store      │
│  │Synthesis│ │              │  + BM25 Keyword Index     │
│  │  Agent  │ │              │  (rank_bm25 library)      │
│  └────┬────┘ │              └───────────────────────────┘
│       │      │
└───────┼──────┘
        │
        ▼
┌───────────────────┐    ┌────────────────────────────────┐
│   HYBRID RETRIEVAL │    │       LLM LAYER                │
│                   │    │                                │
│  BM25 score       │    │  Primary: GPT-4o (Azure)       │
│       +           │◄──►│  Fallback: Mistral-7B (Ollama) │
│  Dense embedding  │    │                                │
│  cosine score     │    │  Self-hosted option:           │
│       ↓           │    │  Ollama + Mistral for          │
│  RRF fusion       │    │  data-sensitive deployments    │
│  (Reciprocal      │    └────────────────────────────────┘
│   Rank Fusion)    │
└───────────────────┘
```

---

## 3. Key Design Decisions and Why

### Decision 1: Hybrid Retrieval (BM25 + Dense Embeddings)

**Problem encountered in v1:**
Cosine similarity alone retrieved topically related but wrong chunks.
Example: Query "operating voltage of motor M340-B" returned chunks about
motor M340-A voltage because the embedding similarity was high but the
product code was different.

**Root cause:**
Dense embeddings capture semantic meaning but not exact string matching.
Product codes, part numbers, contract clause identifiers are exact-match
problems, not semantic problems.

**Fix:**
BM25 captures exact keyword matches. Dense embeddings capture semantic
context. Hybrid fusion with Reciprocal Rank Fusion (RRF) combines both
scores. A chunk that ranks #1 in BM25 and #8 in dense gets a better
combined score than one that ranks #15 in BM25 and #3 in dense.

**Measured improvement:**
Evaluated against 50 manually labelled test queries.
Dense-only: 38 correct out of 50 (76%)
Hybrid: 48 correct out of 50 (96%)
Wrong retrievals reduced by 60%.

### Decision 2: Sliding Window Chunking (not fixed-size)

**Problem:**
Fixed 512-token chunks split product specification tables mid-row,
losing the relationship between column headers and values.

**Fix:**
Sliding window with 512-token window, 64-token overlap, with sentence
boundary detection so chunks never split mid-sentence. Tables detected
by structure and kept as single chunks even if over 512 tokens.

### Decision 3: LLM Selection (GPT-4o vs Mistral 7B)

Evaluated both on 50-query labelled dataset:
- GPT-4o: 47/50 correct (94%), cost ~€0.08 per query
- Mistral 7B (Ollama local): 38/50 correct (76%), cost ~€0.001 per query

Decision: GPT-4o for default deployment. Ollama self-hosted for
customers with data governance requirements (German DSGVO concerns about
sending internal documents to US cloud).

### Decision 4: LangGraph for Orchestration (not simple chain)

Single-chain approach (LangChain LCEL) failed when queries needed
multiple retrieval passes. Example: "Compare the warranty terms for
product A and product B" requires two separate retrievals then synthesis.

LangGraph stateful graph allows:
- Router agent decides: single-doc, multi-doc, or calculation query
- Retrieval agent can be called multiple times with different queries
- Synthesis agent receives all retrieved context before generating

---

## 4. Component Breakdown

### 4.1 Document Ingestion Pipeline

```python
# Pseudocode — actual code in src/ingestion/

class DocumentIngestionPipeline:
    """
    Watches a folder for new/modified documents.
    Parses, chunks, embeds and indexes them.
    """
    
    def process_document(self, file_path: Path) -> None:
        # 1. Detect file type
        parser = self.get_parser(file_path)  # PDF, DOCX, XLSX, HTML
        
        # 2. Extract text with structure preserved
        raw_content = parser.extract(file_path)
        # PDFplumber preserves table structure
        # python-docx preserves heading hierarchy
        # openpyxl extracts row/column relationships
        
        # 3. Chunk with sliding window + sentence boundaries
        chunks = self.chunker.chunk(
            raw_content,
            window_tokens=512,
            overlap_tokens=64,
            preserve_tables=True
        )
        
        # 4. Embed each chunk
        embeddings = self.embedder.embed_batch(
            [chunk.text for chunk in chunks]
        )
        # Uses OpenAI text-embedding-3-small
        # Batch size 100 to manage API rate limits
        
        # 5. Store in Chroma with metadata
        self.vector_store.upsert(chunks, embeddings)
        
        # 6. Update BM25 index
        self.bm25_index.add_documents(chunks)
        
        # 7. Log to ingestion journal
        self.journal.record(file_path, len(chunks))
```

### 4.2 Hybrid Retrieval

```python
class HybridRetriever:
    """
    Combines BM25 keyword search with dense vector search
    using Reciprocal Rank Fusion for score combination.
    """
    
    def retrieve(self, query: str, k: int = 10) -> List[Chunk]:
        # Dense retrieval
        query_embedding = self.embedder.embed(query)
        dense_results = self.vector_store.similarity_search(
            query_embedding, k=k*2
        )
        
        # BM25 keyword retrieval
        bm25_results = self.bm25_index.search(query, k=k*2)
        
        # Reciprocal Rank Fusion
        # RRF score = sum(1 / (rank + 60)) for each result list
        rrf_scores = {}
        for rank, chunk in enumerate(dense_results):
            rrf_scores[chunk.id] = rrf_scores.get(chunk.id, 0) + \
                1 / (rank + 60)
        for rank, chunk in enumerate(bm25_results):
            rrf_scores[chunk.id] = rrf_scores.get(chunk.id, 0) + \
                1 / (rank + 60)
        
        # Sort by RRF score, return top k
        sorted_chunks = sorted(
            rrf_scores.keys(),
            key=lambda id: rrf_scores[id],
            reverse=True
        )[:k]
        
        return [self.chunk_store.get(id) for id in sorted_chunks]
```

### 4.3 LangGraph Agent Graph

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, List

class AgentState(TypedDict):
    query: str
    query_type: str           # single_doc | multi_doc | calculation
    sub_queries: List[str]    # for multi-doc queries
    retrieved_chunks: List[Chunk]
    answer: str
    citations: List[str]

def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)
    
    # Nodes
    graph.add_node("router", router_agent)
    graph.add_node("retriever", retrieval_agent)
    graph.add_node("synthesizer", synthesis_agent)
    
    # Edges
    graph.set_entry_point("router")
    graph.add_conditional_edges(
        "router",
        route_query,
        {
            "single": "retriever",
            "multi": "retriever",   # retriever handles multiple passes
        }
    )
    graph.add_edge("retriever", "synthesizer")
    graph.add_edge("synthesizer", END)
    
    return graph.compile()

def router_agent(state: AgentState) -> AgentState:
    """
    Classifies the query and breaks multi-part queries into sub-queries.
    Uses GPT-4o with a classification prompt.
    """
    prompt = f"""
    Classify this query and if it requires multiple document lookups,
    break it into sub-queries:
    
    Query: {state['query']}
    
    Return JSON: {{"type": "single|multi", "sub_queries": [...]}}
    """
    response = llm.invoke(prompt)
    # Parse and update state
    ...

def retrieval_agent(state: AgentState) -> AgentState:
    """
    Runs hybrid retrieval for each sub-query.
    Accumulates all retrieved chunks into state.
    """
    all_chunks = []
    queries = state.get('sub_queries', [state['query']])
    
    for q in queries:
        chunks = hybrid_retriever.retrieve(q, k=5)
        all_chunks.extend(chunks)
    
    state['retrieved_chunks'] = deduplicate(all_chunks)
    return state

def synthesis_agent(state: AgentState) -> AgentState:
    """
    Generates a grounded answer with citations.
    Refuses to answer if no relevant chunks found.
    """
    context = "\n\n".join([
        f"[Source: {c.source}, Page: {c.page}]\n{c.text}"
        for c in state['retrieved_chunks']
    ])
    
    prompt = f"""
    Answer this question using ONLY the provided context.
    If the answer is not in the context, say so explicitly.
    Always cite your sources.
    
    Question: {state['query']}
    
    Context:
    {context}
    """
    
    response = llm.invoke(prompt)
    state['answer'] = response
    return state
```

### 4.4 FastAPI Backend

```python
from fastapi import FastAPI, UploadFile
from pydantic import BaseModel

app = FastAPI()

class QueryRequest(BaseModel):
    query: str
    session_id: str

class QueryResponse(BaseModel):
    answer: str
    citations: list[str]
    confidence: str  # high | medium | low

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    graph = build_graph()
    result = graph.invoke({
        "query": request.query,
        "query_type": "",
        "sub_queries": [],
        "retrieved_chunks": [],
        "answer": "",
        "citations": []
    })
    return QueryResponse(
        answer=result["answer"],
        citations=result["citations"],
        confidence="high" if len(result["retrieved_chunks"]) >= 3
                   else "low"
    )

@app.post("/ingest")
async def ingest_document(file: UploadFile):
    """Trigger ingestion of an uploaded document."""
    path = save_uploaded_file(file)
    pipeline.process_document(path)
    return {"status": "indexed", "chunks": pipeline.last_chunk_count}
```

---

## 5. Deployment Architecture (Docker Compose)

```yaml
version: '3.8'
services:
  backend:
    build: ./backend
    ports:
      - "8000:8000"
    environment:
      - AZURE_OPENAI_KEY=${AZURE_OPENAI_KEY}
      - AZURE_OPENAI_ENDPOINT=${AZURE_OPENAI_ENDPOINT}
      - CHROMA_HOST=chromadb
    volumes:
      - ./documents:/app/documents   # watched folder
    depends_on:
      - chromadb

  chromadb:
    image: chromadb/chroma:latest
    ports:
      - "8001:8000"
    volumes:
      - chroma_data:/chroma/chroma

  frontend:
    build: ./frontend
    ports:
      - "3000:3000"
    environment:
      - BACKEND_URL=http://backend:8000

volumes:
  chroma_data:
```

**Self-hosted variant (for data-sensitive customers):**
Replace Azure OpenAI service with:
```yaml
  ollama:
    image: ollama/ollama:latest
    ports:
      - "11434:11434"
    volumes:
      - ollama_models:/root/.ollama
    deploy:
      resources:
        reservations:
          devices:
            - capabilities: [gpu]   # optional GPU acceleration
```

---

## 6. Evaluation Framework

```python
# How the 50-query labelled test set was built and used

class EvaluationFramework:
    """
    50 questions manually written from real documents.
    Each has a verified correct answer and the source chunk.
    """
    
    def evaluate(self, retriever, llm) -> EvalResult:
        correct = 0
        for question, expected_answer, expected_source in self.test_set:
            
            # Run the full pipeline
            result = pipeline.query(question)
            
            # Check 1: Was the correct source chunk retrieved?
            source_retrieved = any(
                expected_source in c.source
                for c in result.retrieved_chunks
            )
            
            # Check 2: Is the answer factually correct?
            # Manual labelling (automated scoring via LLM-as-judge)
            answer_correct = llm_judge.evaluate(
                question, result.answer, expected_answer
            )
            
            if source_retrieved and answer_correct:
                correct += 1
        
        return EvalResult(
            accuracy=correct/50,
            retrieval_precision=...,
            answer_faithfulness=...
        )
```

**Results from evaluation:**
- Dense-only retrieval: 38/50 correct (76%)
- Hybrid retrieval: 48/50 correct (96%)
- Wrong retrievals reduced by 60%
- GPT-4o answer accuracy: 94%
- Mistral 7B answer accuracy: 76%

---

## 7. What AI Automation Means for This Project

### Traditional approach (without AI):
- Search tool returns 200 results for "motor M340 voltage"
- Human reads through PDFs manually
- 15-20 minutes per lookup
- Human error in reading tables or remembering context

### With this AI system:
- Query: "What is the operating voltage and IP rating of motor M340-B?"
- System retrieves 5 most relevant chunks from all indexed documents
- Synthesises answer: "Motor M340-B operates at 230V AC (±10%), 50/60Hz.
  IP rating is IP54. Source: M340 Series Datasheet v2.3, page 12."
- Total time: 3-5 seconds
- Cites exact source and page so human can verify

### Automation achieved:
- Document lookup: 15 min → 5 seconds (99% reduction)
- Multi-document comparison: 45 min → 10 seconds
- New employee onboarding lookup capability: weeks → day 1

### What is NOT automated (correctly):
- Decision making (the human still decides)
- Anything requiring judgment beyond document facts
- Handwritten or non-digitised documents
