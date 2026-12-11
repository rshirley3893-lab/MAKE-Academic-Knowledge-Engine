from __future__ import annotations

from pgvector import HalfVector
from sentence_transformers import SentenceTransformer

from app.config import get_settings


class LocalEmbedder:
    def __init__(self, model_name: str | None = None, device: str | None = None) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.embed_model
        self.device = device or settings.device
        self._model = SentenceTransformer(self.model_name, device=self.device)

    def embed_texts(self, texts: list[str], batch_size: int = 16) -> list[HalfVector]:
        if not texts:
            return []
        vectors = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [HalfVector(vec.tolist()) for vec in vectors]

    def embed_query(self, query: str) -> HalfVector:
        vec = self._model.encode(query, normalize_embeddings=True, show_progress_bar=False)
        return HalfVector(vec.tolist())
