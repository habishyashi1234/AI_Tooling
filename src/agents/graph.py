"""
agents/graph.py
LangGraph multi-agent graph for OperationsIQ.
Router → Retriever → Synthesiser pipeline.
"""

import json
import logging
from typing import List, TypedDict

import chromadb
from langgraph.graph import StateGraph, END
from openai import AzureOpenAI
from rank_bm25 import BM25Okapi

from ingestion.pipeline import Chunk, IngestionPipeline

logger = logging.getLogger(__name__)


# ─── State ───────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    query: str
    query_type: str            # "single" | "multi"
    sub_queries: List[str]
    retrieved_chunks: List[dict]
    answer: str
    citations: List[str]
    error: str


# ─── Hybrid Retriever ─────────────────────────────────────────────────────────

class HybridRetriever:
    """
    Combines BM25 keyword search with dense vector search.
    Uses Reciprocal Rank Fusion to combine scores.

    Why hybrid:
    - Dense embeddings miss exact product codes and part numbers
    - BM25 misses semantic context ("how hot does it get" → temperature)
    - Combined, they cover both exact and semantic needs
    """

    def __init__(
        self,
        chroma_collection,
        bm25_index: BM25Okapi,
        bm25_chunks: List[Chunk],
        azure_client: AzureOpenAI,
        k: int = 8
    ):
        self.chroma = chroma_collection
        self.bm25 = bm25_index
        self.bm25_chunks = bm25_chunks
        self.azure = azure_client
        self.k = k

    def _embed_query(self, query: str) -> List[float]:
        response = self.azure.embeddings.create(
            model="text-embedding-3-small",
            input=[query]
        )
        return response.data[0].embedding

    def _rrf_score(self, rank: int, k: int = 60) -> float:
        """Reciprocal Rank Fusion score for a given rank."""
        return 1.0 / (rank + k)

    def retrieve(self, query: str) -> List[dict]:
        """
        Run hybrid retrieval and return top-k chunks with metadata.
        """
        # Dense retrieval via Chroma
        query_embedding = self._embed_query(query)
        dense_results = self.chroma.query(
            query_embeddings=[query_embedding],
            n_results=self.k * 2,
            include=["documents", "metadatas", "distances"]
        )
        dense_ids = dense_results["ids"][0]
        dense_docs = dense_results["documents"][0]
        dense_meta = dense_results["metadatas"][0]

        # BM25 keyword retrieval
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        top_bm25_indices = sorted(
            range(len(bm25_scores)),
            key=lambda i: bm25_scores[i],
            reverse=True
        )[:self.k * 2]

        # Build RRF score map
        rrf_map = {}  # chunk_id -> {score, text, metadata}

        # Score dense results
        for rank, (doc_id, doc_text, meta) in enumerate(
            zip(dense_ids, dense_docs, dense_meta)
        ):
            if doc_id not in rrf_map:
                rrf_map[doc_id] = {
                    "score": 0.0,
                    "text": doc_text,
                    "source": meta.get("source", ""),
                    "page": meta.get("page", 0)
                }
            rrf_map[doc_id]["score"] += self._rrf_score(rank)

        # Score BM25 results
        for rank, idx in enumerate(top_bm25_indices):
            chunk = self.bm25_chunks[idx]
            if chunk.id not in rrf_map:
                rrf_map[chunk.id] = {
                    "score": 0.0,
                    "text": chunk.text,
                    "source": chunk.source,
                    "page": chunk.page
                }
            rrf_map[chunk.id]["score"] += self._rrf_score(rank)

        # Sort by RRF score
        sorted_results = sorted(
            rrf_map.values(),
            key=lambda x: x["score"],
            reverse=True
        )[:self.k]

        return sorted_results


# ─── Agent Nodes ──────────────────────────────────────────────────────────────

def make_router_agent(azure_client: AzureOpenAI):
    """
    Router agent: classifies the query and breaks multi-part
    queries into sub-queries.
    """
    def router_agent(state: AgentState) -> AgentState:
        system = """You are a query classifier for a document Q&A system.
        
Classify the query as:
- "single": requires looking up one specific piece of information
- "multi": requires comparing or combining information from multiple topics

For "multi" queries, break them into 2-3 focused sub-queries.

Respond ONLY with JSON: {"type": "single"|"multi", "sub_queries": [...]}
For "single" queries, sub_queries should contain just the original query."""

        response = azure_client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": state["query"]}
            ],
            temperature=0,
            max_tokens=200
        )

        try:
            parsed = json.loads(response.choices[0].message.content)
            state["query_type"] = parsed.get("type", "single")
            state["sub_queries"] = parsed.get("sub_queries", [state["query"]])
        except json.JSONDecodeError:
            state["query_type"] = "single"
            state["sub_queries"] = [state["query"]]

        return state

    return router_agent


def make_retrieval_agent(retriever: HybridRetriever):
    """
    Retrieval agent: runs hybrid retrieval for each sub-query.
    Deduplicates results across multiple sub-queries.
    """
    def retrieval_agent(state: AgentState) -> AgentState:
        all_chunks = []
        seen_ids = set()

        for sub_query in state["sub_queries"]:
            results = retriever.retrieve(sub_query)
            for chunk in results:
                chunk_key = f"{chunk['source']}:{chunk['page']}:{chunk['text'][:50]}"
                if chunk_key not in seen_ids:
                    seen_ids.add(chunk_key)
                    all_chunks.append(chunk)

        state["retrieved_chunks"] = all_chunks[:10]  # cap at 10 chunks
        return state

    return retrieval_agent


def make_synthesis_agent(azure_client: AzureOpenAI):
    """
    Synthesis agent: generates a grounded answer with citations.
    Explicitly refuses to answer if relevant context is missing.
    """
    def synthesis_agent(state: AgentState) -> AgentState:
        if not state["retrieved_chunks"]:
            state["answer"] = (
                "I could not find relevant information in the indexed documents "
                "to answer this question. Please check if the relevant document "
                "has been uploaded."
            )
            state["citations"] = []
            return state

        # Build context string with source citations
        context_parts = []
        for i, chunk in enumerate(state["retrieved_chunks"]):
            context_parts.append(
                f"[Context {i+1} | Source: {chunk['source']}, "
                f"Page: {chunk['page']}]\n{chunk['text']}"
            )
        context = "\n\n---\n\n".join(context_parts)

        system = """You are a precise document Q&A assistant.
        
Rules:
1. Answer ONLY based on the provided context
2. If the answer is not clearly stated in the context, say so explicitly
3. Always cite your sources using [Source: filename, Page: X] format
4. Do not make assumptions or add information not in the context
5. For product specs, quote exact values from the documents"""

        user = f"""Question: {state["query"]}

Context:
{context}

Provide a precise answer with citations."""

        response = azure_client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user}
            ],
            temperature=0.1,
            max_tokens=800
        )

        state["answer"] = response.choices[0].message.content

        # Extract citations
        state["citations"] = list(set([
            f"{c['source']} (Page {c['page']})"
            for c in state["retrieved_chunks"]
        ]))

        return state

    return synthesis_agent


# ─── Graph Builder ────────────────────────────────────────────────────────────

def build_agent_graph(
    azure_client: AzureOpenAI,
    retriever: HybridRetriever
) -> "CompiledGraph":
    """
    Build and compile the LangGraph agent graph.
    
    Flow: Router → Retriever → Synthesiser → END
    """
    graph = StateGraph(AgentState)

    graph.add_node("router", make_router_agent(azure_client))
    graph.add_node("retriever", make_retrieval_agent(retriever))
    graph.add_node("synthesizer", make_synthesis_agent(azure_client))

    graph.set_entry_point("router")
    graph.add_edge("router", "retriever")
    graph.add_edge("retriever", "synthesizer")
    graph.add_edge("synthesizer", END)

    return graph.compile()
