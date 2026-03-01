# rag_fastapi/app/embeddings.py
from sentence_transformers import SentenceTransformer
import numpy as np
import torch
from .config import settings

_model = None

def get_embedding_model():
    global _model
    if _model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _model = SentenceTransformer(settings.EMBEDDING_MODEL, device=device)
    return _model

def embed_chunks(texts: list[str]) -> list[list[float]]:
    model = get_embedding_model()
    embeddings = model.encode(
        texts,
        batch_size=settings.EMBEDDING_BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False
    )
    if isinstance(embeddings, np.ndarray):
        return embeddings.tolist()
    return [e.tolist() for e in embeddings] # type: ignore


    