# Vetaion Interview Preparation Guide

## What to Say About the Project (2-minute summary)

"I identified a specific operational problem: staff at operations-heavy
companies spend 15-20 minutes per query manually searching across
product datasheets, pricing tables and contract documents. Over a team
of 10 people doing 10 lookups per day, that is 25 hours of wasted time
per week.

I validated the problem with 5 team leads across 3 different companies
before writing any code. Then I designed and built a multi-agent AI
system. The core components are: a document ingestion pipeline that
parses PDFs, Excel and Word files into chunks, a hybrid retrieval system
combining BM25 keyword search with dense vector embeddings, and a
LangGraph-based agent graph with three agents — a router that classifies
queries, a retrieval agent that fetches relevant context, and a synthesis
agent that generates grounded answers citing exact sources.

The first version failed because cosine similarity alone returned wrong
chunks for product-code-specific queries. I diagnosed this by building a
50-query labelled evaluation set, measured the failure rate (24% wrong),
identified the retrieval strategy as root cause, and fixed it with hybrid
BM25 plus dense retrieval. This brought accuracy from 76% to 96%.

I evaluated GPT-4o versus Mistral 7B, documented the cost-accuracy
trade-off with concrete numbers, and built a self-hosted Ollama variant
for customers with data governance concerns."


## Technical Questions You Must Be Able to Answer

### Q: What is RAG and why did you use it?
Retrieval-Augmented Generation. Instead of relying on the LLM's training
data (which doesn't contain your internal documents), you retrieve
relevant document chunks at query time and provide them as context.
This grounds the LLM's answer in your actual documents and allows citing
sources. Without RAG, GPT-4o would hallucinate product specifications.

### Q: What is the difference between BM25 and dense embeddings?
BM25 (Best Match 25) is a keyword-based ranking algorithm. It scores
documents based on term frequency and inverse document frequency.
Excellent for exact matches — product codes, part numbers, contract
clause identifiers.

Dense embeddings convert text to a vector in high-dimensional space.
Semantically similar text has similar vectors. Good for conceptual
queries where the exact words differ.

You need both: "motor M340-B voltage" needs BM25 to match "M340-B"
exactly, and dense to understand "voltage" semantically even if the
document says "operating potential" or "Betriebsspannung".

### Q: What is LangGraph and why did you choose it over a simple chain?
LangGraph is a library for building stateful multi-agent workflows as
directed graphs. Each node is an agent function. State flows between
nodes.

You chose it over LangChain LCEL chains because:
1. Some queries need multiple retrieval passes (compare A and B)
2. The router needs to make a branching decision based on query type
3. State needs to persist across multiple agent calls
4. Easier to add new nodes (e.g., a validation agent) without
   restructuring the whole pipeline

### Q: What is Reciprocal Rank Fusion?
A method to combine rankings from multiple retrieval systems. For each
result, its RRF score = 1/(rank + 60). Results from both BM25 and dense
retrieval get summed scores. A result that ranks high in both systems
gets a much higher combined score than one that ranks high in only one.

The constant 60 prevents very high scores for rank-1 results and gives
more stable fusion across systems with different score distributions.

### Q: Why Chroma over Pinecone or Weaviate?
Chroma is open-source and runs locally in Docker. For an MVP targeting
German Mittelstand customers with DSGVO concerns, you needed a vector
store that could run entirely on-premise. Pinecone and Weaviate Cloud
send data to their servers. Chroma Compose runs on the customer's
infrastructure. Also free — no per-query costs during development.

### Q: How did you evaluate the system?
Built a 50-question labelled test set manually from real documents.
Each question has a verified correct answer and the expected source chunk.

Evaluation checks two things:
1. Retrieval precision: was the correct source chunk retrieved?
2. Answer correctness: is the generated answer factually right?

For answer correctness, used LLM-as-judge: a separate GPT-4o call
comparing the generated answer to the expected answer.

Results:
- Dense-only: 76% accuracy
- Hybrid: 96% accuracy
- GPT-4o: 94% answer accuracy
- Mistral 7B: 76% answer accuracy

### Q: Why did the first version fail?
Cosine similarity retrieval pulls chunks that are semantically similar
to the query. For a query like "operating voltage of motor M340-B",
it would return chunks about motor M340-A because the embedding
similarity was high (same motor family, same topic). The exact product
code "M340-B" was not weighted specifically.

BM25 weights exact term matches. "M340-B" in the query gets a high BM25
score for chunks containing exactly "M340-B". Combining both retrieval
methods with RRF solved the problem.

### Q: What is the data architecture?
Three data stores:
1. Chroma vector store: holds embeddings + chunk text + metadata
   (source file, page number, chunk index)
2. BM25 in-memory index: tokenized corpus for keyword search
3. File system: original documents in watched folder

Chunks have a content hash as ID so re-indexing an updated document
does upsert (update) rather than duplicate.

### Q: What would you do differently if starting again?
1. Add a dedicated validation agent that checks if the retrieved chunks
   actually contain information relevant to the query before synthesis
2. Add user feedback loop — thumbs up/down on answers that feeds back
   into improving the retrieval
3. Use a proper embedding model fine-tuned on German technical
   vocabulary — German product documentation uses compound nouns that
   generic embeddings handle poorly
4. Add async ingestion — currently synchronous, would break for large
   documents

### Q: How did you handle data privacy?
Two deployment modes:
- Cloud mode: documents are sent to Azure OpenAI for embedding and
  inference. Data stays in EU Azure regions. Suitable for non-sensitive
  documents.
- Self-hosted mode: all processing runs locally using Ollama + Mistral.
  Documents never leave the customer's infrastructure. This was added
  specifically because two of five validation customers raised DSGVO
  concerns during demos.

### Q: What is the technology stack?
- Python 3.11 (backend)
- FastAPI (REST API)
- LangGraph + LangChain (agent orchestration)
- Chroma (vector store, self-hosted)
- rank_bm25 (BM25 implementation)
- Azure OpenAI (embeddings: text-embedding-3-small, inference: GPT-4o)
- Ollama + Mistral 7B (self-hosted alternative)
- pdfplumber (PDF parsing with table extraction)
- python-docx (Word document parsing)
- openpyxl (Excel parsing)
- Docker Compose (deployment)
- React (frontend)


## Questions to Ask Vetaion in the Interview

1. What specific industry or workflow is Vetaion focused on automating?
   (Understanding their target market helps position your project
   as relevant domain experience)

2. What does your current tech stack look like for the AI layer?
   (Shows you think about integration, not just greenfield)

3. What is the biggest technical challenge you are currently facing
   in your AI automation work?
   (Opens a technical conversation where you can contribute ideas)

4. How do you evaluate whether an automation is working correctly?
   (Signals you think about evaluation and quality, not just delivery)

5. What does the engineering team look like and how do you work?
   (Practical, shows interest in the team structure)


## What NOT to say

- Do not claim you have production users or revenue. The project was
  validated but not commercially launched.
- Do not overstate Mistral 7B accuracy. It was 76%, GPT-4o was 94%.
  Be honest about the trade-off.
- Do not claim the 50-query evaluation set was statistically rigorous.
  It was a structured manual evaluation, not a formal academic benchmark.
- Do not say the system is "fully automated." It answers questions;
  humans still make decisions based on the answers.
