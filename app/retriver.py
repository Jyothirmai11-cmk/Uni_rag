# rag_fastapi/app/retriever.py
from .embedding import embed_chunks
from .vectordb import get_top_k_chunks
from .config import settings

def retrieve_contexts(query: str, top_k: int = None): # pyright: ignore[reportArgumentType]
    embedding = embed_chunks([query])[0]
    return get_top_k_chunks(embedding, k=top_k or settings.TOP_K)