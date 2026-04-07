# FastAPI Financial Document Management with RAG

## Features
- User Authentication (Register & Login)
- Document Upload API
- RAG-based Semantic Search
- FAISS Vector Database
- End-to-End Pipeline:
  Document → Text Extraction → Chunking → Embeddings → Semantic Search

## Tech Stack
- FastAPI
- Sentence Transformers
- FAISS
- PyMuPDF

## How to Run
1. Install dependencies:
   pip install -r requirements.txt

2. Run server:
   uvicorn main:app --reload

3. Open:
   http://localhost:8000/docs

## Notes
- This is a prototype implementation.
- Can be extended with RBAC, metadata, and improved retrieval.
