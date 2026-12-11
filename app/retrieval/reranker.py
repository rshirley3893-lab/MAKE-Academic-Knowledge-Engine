from __future__ import annotations

from sentence_transformers import CrossEncoder

from app.config import get_settings
from app.retrieval.hybrid_sql import RetrievedContext


class LocalReranker:
    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        max_length: int = 512,
    ) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.rerank_model
        self.device = device or settings.device
        self._model = CrossEncoder(
            self.model_name,
            max_length=max_length,
            device=self.device,
        )

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedContext],
        top_k: int = 6,
        use_parent_text: bool = False,  # Score fast child_text; still return full parent_text
        batch_size: int = 12,
    ) -> list[RetrievedContext]:
        if not candidates:
            return []
        pairs = [
            (query, c.parent_text if use_parent_text else c.child_text)
            for c in candidates
        ]
        scores = self._model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        for cand, score in zip(candidates, scores):
            cand.rerank_score = float(score)
        ranked = sorted(candidates, key=lambda c: c.rerank_score or 0.0, reverse=True)
        return ranked[:top_k]
