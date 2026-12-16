# RAG Pipeline Demo: LLM + Embeddings + Local Vector Database (LangChain)
 
A **Retrieval-Augmented Generation (RAG)** pipeline built from scratch in Python. It loads PDF documents, splits them into chunks, embeds them with **Sentence-Transformers**, and stores the vectors in a local **ChromaDB** database. At query time it retrieves the most relevant chunks and passes them as context to an LLM served by **Groq**, so answers are grounded in your own documents.
 
> 📄 Step-by-step notes and screenshots are in the Word document in this repository.
 
---
 
## Architecture
 
RAG has two pipelines: **ingestion** (offline) and **query/retrieval** (online).
 
```mermaid
flowchart LR
    subgraph Ingestion["1. Data ingestion pipeline"]
        A[PDF files] --> B[Parsing<br/>PyPDFLoader]
        B --> C[Chunking<br/>RecursiveCharacterTextSplitter]
        C --> D[Embedding<br/>all-MiniLM-L6-v2]
        D --> E[(ChromaDB<br/>persistent vector store)]
    end
 
    subgraph Retrieval["2. Query / retrieval pipeline"]
        Q[User query] --> QE[Embed query]
        QE --> R[Retriever<br/>top-k similarity search]
        E --> R
        R --> P[Context + prompt]
        P --> L[LLM via Groq]
        L --> O[Answer]
    end
```
 
---
 
## Tech Stack
 
| Component | Tool |
|---|---|
| Environment / package manager | `uv` (Python 3.12) |
| Orchestration | LangChain (`langchain`, `langchain-core`, `langchain-community`, `langchain-text-splitters`) |
| Document loading | `PyPDFLoader` |
| Embeddings | `sentence-transformers`, model **`all-MiniLM-L6-v2`** (384 dimensions) |
| Vector database | **ChromaDB** (local, persistent) |
| LLM | **Groq** via `langchain-groq` (`ChatGroq`) |
| Notebook | Jupyter (`ipykernel`) |
 
---
 
## Project Structure
 
```
projects/
├── data/
│   ├── pdf/                 # source documents (attention, embeddings, object detection, proposal)
│   └── vector_store/        # ChromaDB persistent storage (created automatically)
├── notebook/
│   └── *.ipynb              # ingestion + RAG notebook
├── requirement.txt
├── pyproject.toml / uv.lock
└── .env                     # GROQ_API_KEY (not committed)
```
 
---
 
## Setup
 
```bash
# 1. Create the project and the virtual environment
uv init
uv venv
 
# 2. Install the dependencies
uv add -r requirement.txt
uv add ipykernel
 
# 3. Add your Groq API key to a .env file (never commit it)
echo GROQ_API_KEY=your_key_here > .env
```
 
Add `.env` and `data/vector_store/` to `.gitignore`.
 
---
 
## 1. Data Ingestion Pipeline
 
### Parsing: load every PDF in a folder
`process_all_pdfs()` walks the `data/` folder recursively, loads each PDF with `PyPDFLoader`, and adds `source_file` and `file_type` to each page's metadata so that answers can cite their source later.
 
### Chunking
```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    separators=["\n\n", "\n", " ", ""],
)
chunks = text_splitter.split_documents(all_pdf_documents)
```
The overlap keeps context across chunk boundaries, and the separator order tries to split on paragraphs first, then lines, then words.
 
### Embedding: `EmbeddingManager`
- Loads a `SentenceTransformer` model (default `all-MiniLM-L6-v2`).
- `generate_embeddings(texts)` returns a NumPy array of shape `(n_texts, 384)`.
 
### Vector store: `VectorStore` (ChromaDB)
- Uses `chromadb.PersistentClient` at `../data/vector_store`, so the vectors survive restarts.
- `get_or_create_collection("pdf_documents")` makes re-runs safe.
- `add_documents(documents, embeddings)`:
  - checks that there is one embedding per document;
  - gives each chunk a unique ID with `uuid` (`doc_<hex>_<i>`);
  - enriches the metadata with `doc_index` and `content_length`;
  - stores the IDs, embeddings, metadata and text in the collection.
 
```python
texts = [doc.page_content for doc in chunks]
embeddings = embedding_manager.generate_embeddings(texts)
vectorstore.add_documents(chunks, embeddings)
```
 
---
 
## 2. Query / Retrieval Pipeline
 
### Retriever
The retriever embeds the user's query with the same embedding model, runs a similarity search in ChromaDB, and returns the `top_k` chunks above a score threshold, each with its content, metadata and similarity score.
 
### LLM
```python
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
 
load_dotenv()
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="openai/gpt-oss-120b",
    temperature=0.1,
    max_tokens=1024,
)
```
The low temperature keeps answers factual and close to the retrieved context.
 
### Simple RAG: `rag_simple`
```python
def rag_simple(query, retriever, llm, top_k=3):
    results = retriever.retrieve(query, top_k=top_k)
    context = "\n\n".join(doc["content"] for doc in results) if results else ""
    if not context:
        return "No relevant context found to answer the question."
 
    prompt = f"""Use the following context to answer the question concisely.
    Context:
    {context}
 
    Question: {query}
 
    Answer:"""
    return llm.invoke([prompt]).content
```
 
**Example results**
 
| Query | Retrieved | Output |
|---|---|---|
| `What is embedding?` | 3 chunks | *"An embedding is a vector representation of data that captures its semantic meaning…"* |
| `What is nlp?` | 0 chunks | *"No relevant context found to answer the question."* |
 
If nothing relevant is retrieved, the function **refuses to answer** instead of letting the LLM guess. This is a simple, effective guard against **hallucination**.
 
### Enhanced RAG: `rag_advanced`
An extended version that returns a structured result:
 
```python
{
  "answer": "...",
  "sources": [
    {"source": "embeddings.pdf", "page": 0, "score": 0.71, "preview": "first 300 characters..."}
  ],
  "confidence": 0.71,           # highest similarity score among the retrieved chunks
  "context": "..."              # optional, when return_context=True
}
```
It also takes `top_k` and `min_score`, so you can tune recall vs precision.
 
---
 
## Key Concepts
- The two RAG phases: ingestion and retrieval
- Chunk size and overlap trade-offs
- Sentence embeddings and cosine similarity
- Persistent local vector database (ChromaDB)
- Prompt construction with retrieved context
- Hallucination control with a "no context, no answer" rule
- Source attribution and confidence scoring
 
---
 
## Possible Improvements
- Wrap the pipeline in a **Streamlit** or **FastAPI** app
- Add **re-ranking** (for example a cross-encoder) after retrieval
- Support more document types (HTML, Excel, databases)
- Evaluate answer quality with **RAGAS** or a small labelled question set
- Add conversation memory for multi-turn chat
 
