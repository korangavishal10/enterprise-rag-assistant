# 🧠 DocMind AI

An intelligent PDF document analysis assistant powered by Retrieval-Augmented Generation (RAG), Gemini, LangChain, and ChromaDB.

DocMind AI allows users to upload PDF documents, ask natural language questions, generate document overviews, and create adaptive summaries while keeping responses grounded in document content.

---

## 🚀 Features

- 📄 Dynamic PDF upload and processing
- 💬 Natural language document question answering
- 🔍 Semantic search using vector embeddings
- 🧠 Intent-aware query routing
- 📚 Document overview generation
- 📝 Adaptive document summarization
- 🌳 Hierarchical summarization for large documents
- 🎯 MMR-based document retrieval
- 📌 Source page tracking
- ⚡ Persistent overview and summary caching
- 🔐 SHA-256 document identification
- 🚦 Gemini API quota and error handling
- 🎨 Interactive Streamlit interface

---

## 🧠 Smart Query Routing

DocMind AI automatically identifies the user's intent and routes the query to the appropriate processing pipeline.

```text
                         USER QUERY
                              |
                              v
                        INTENT ROUTER
                              |
             +----------------+----------------+
             |                |                |
             v                v                v
          SUMMARY          OVERVIEW        DOCUMENT_QA
             |                |                |
             v                v                v
      Token Analysis    Broad Document     MMR Retriever
             |             Sampling             |
       +-----+-----+           |                v
       |           |           v          Relevant Chunks
       v           v         Gemini              |
  Single Call   Hierarchical    |                v
                 Summary        |             Gemini
       |           |            |                |
       +-----+-----+            |                |
             |                  |                |
             v                  v                v
        Summary Cache      Overview Cache   Grounded Answer
```

---

## 🏗️ RAG Architecture

```text
PDF Upload
    |
    v
PDF Loader
    |
    v
Recursive Text Chunking
    |
    v
Gemini Embeddings
    |
    v
ChromaDB Vector Store
    |
    v
MMR Semantic Retrieval
    |
    v
Relevant Document Context
    |
    v
Gemini LLM
    |
    v
Grounded Answer + Source Pages
```

---

## 📝 Adaptive Summarization

DocMind AI analyzes the estimated document size before selecting a summarization strategy.

### Small Documents

```text
Document
    |
    v
Token Estimation
    |
    v
Single LLM Call
    |
    v
Complete Summary
```

### Large Documents

```text
Large Document
      |
      v
Token-Aware Batching
      |
      v
Section Summaries
      |
      v
Summary Compression
      |
      v
Final Document Summary
```

This reduces unnecessary API calls while allowing DocMind AI to process larger documents.

---

## ⚡ Persistent Caching

DocMind AI uses SHA-256 document hashing and disk-based caching.

```text
PDF
 |
 v
SHA-256 Hash
 |
 v
Document Identifier
 |
 +---- Overview Cache
 |
 +---- Summary Cache
```

Previously generated document overviews and summaries can be reused without additional LLM generation calls.

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| LangChain | RAG pipeline and LLM orchestration |
| Google Gemini | Language model |
| Gemini Embeddings | Vector embeddings |
| ChromaDB | Vector database |
| Streamlit | Interactive web interface |
| PyPDF | PDF document loading |

---

## 📁 Project Structure

```text
enterprise-rag-assistant/
|
|-- embeddings/
|   |-- embedding.py
|
|-- loaders/
|   |-- pdf_loader.py
|
|-- rag/
|   |-- cache.py
|   |-- chain.py
|   |-- rag_pipeline.py
|   |-- retriever.py
|
|-- vectorstore/
|   |-- chroma_store.py
|
|-- streamlit_app.py
|-- pyproject.toml
|-- uv.lock
|-- .gitignore
|-- README.md
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd enterprise-rag-assistant
```

### 2. Install dependencies

Using uv:

```bash
uv sync
```

### 3. Configure environment variables

Create a `.env` file in the project root.

```env
GOOGLE_API_KEY=your_gemini_api_key
```

### 4. Run the application

```bash
uv run streamlit run streamlit_app.py
```

Open the Streamlit application in your browser.

---

## 💡 Example Queries

### Document Question Answering

```text
What is a foreign key?
```

```text
What programming languages does the candidate know?
```

### Document Overview

```text
What topics are covered in this PDF?
```

```text
What is this document about?
```

### Document Summarization

```text
Summarize this document.
```

```text
Give me a detailed summary of this PDF.
```

---

## 🔐 Security

Sensitive configuration files and generated application data are excluded from version control.

The project ignores:

- `.env`
- Local vector databases
- Generated cache files
- Uploaded PDF documents
- Python virtual environments

API keys should never be committed to source control.

---

## 🔮 Future Improvements

- Hybrid BM25 and vector retrieval
- Cross-encoder reranking
- OCR support for scanned PDFs
- Multi-document RAG
- Conversation-aware retrieval
- RAG evaluation using RAGAS
- Docker containerization
- Cloud deployment optimization

---

## 👨‍💻 Author

**Vishal Koranga**

AI & Machine Learning Enthusiast

Specializing in Python, NLP, Generative AI, and Retrieval-Augmented Generation.

---

## ⭐ Project Goal

DocMind AI was built to explore production-oriented RAG concepts including semantic retrieval, intent-aware routing, adaptive document processing, persistent caching, and grounded document question answering.