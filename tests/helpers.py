"""Setup shared by the RAG tests."""

from newshelper.rag_config import (
    ChatConfig,
    ChunkingConfig,
    EmbeddingConfig,
    PersonaConfig,
    RagConfig,
    RetentionConfig,
    RetrievalConfig,
    ServeConfig,
    StoreConfig,
)


def make_config(
    top_k: int = 8, current_weight: float = 0.7, window_days: int = 90
) -> RagConfig:
    """A config that points at nothing real."""
    return RagConfig(
        chunking=ChunkingConfig(chunk_size_words=600, overlap_words=80),
        retention=RetentionConfig(current_window_days=window_days),
        retrieval=RetrievalConfig(top_k=top_k, current_weight=current_weight),
        embedding=EmbeddingConfig(model="fake", host="http://fake", timeout_seconds=1),
        chat=ChatConfig(model="fake", host="http://fake", timeout_seconds=1),
        persona=PersonaConfig(cadence_days=7),
        store=StoreConfig(path="unused"),
        serve=ServeConfig(host="127.0.0.1", port=0),
    )


class FixedEmbed:
    """Embeds every text as the same vector, so tests control distances."""

    def __init__(self, vector: list[float]):
        self._vector = vector

    def embed(self, texts: list[str]) -> list[list[float]]:
        """One copy of the vector per text."""
        return [self._vector for _ in texts]
