# rag_fastapi/app/vectordb.py
import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.utils import embedding_functions
from .config import settings
from typing import List, Dict, Any

_client = None
_collection = None

def get_vectordb():
    global _client, _collection
    if _client is None:
        _client = chromadb.PersistentClient(
            path=settings.CHROMA_PATH,
            settings=ChromaSettings(allow_reset=True)
        )
    if _collection is None:
        _collection = _client.get_or_create_collection(
            settings.VECTOR_COLLECTION,
            embedding_function=None,  # We'll pass embeddings directly
            metadata={"hnsw:space": "cosine"}
        )
    return _collection

def add_documents(docs: List[Dict[str, Any]], embeddings: List[List[float]]):
    collection = get_vectordb()
    ids = [f"{d['filename']}_{d['chunk_index']}_{d['timestamp']}" for d in docs]
    metadatas = [
        {
            "filename": d["filename"],
            "filetype": d["filetype"],
            "timestamp": d["timestamp"],
            "chunk_index": d["chunk_index"]
        }
        for d in docs
    ]
    documents = [d["text"] for d in docs]
    collection.add(
        ids=ids,
        embeddings=embeddings, # pyright: ignore[reportArgumentType]
        documents=documents,
        metadatas=metadatas # pyright: ignore[reportArgumentType]
    )

def get_top_k_chunks(query_embedding: List[float], k: int = None) -> List[Dict[str, Any]]: # pyright: ignore[reportArgumentType]
    collection = get_vectordb()
    k = k or settings.TOP_K
    try:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"]
        )
        docs = []
        for i in range(len(results["ids"][0])):
            docs.append({
                "text": results["documents"][0][i], # type: ignore
                "metadata": results["metadatas"][0][i], # type: ignore
                "distance": results["distances"][0][i] # type: ignore
            })
        return docs
    except Exception:
        return []