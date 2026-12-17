"""
Embedding wrapper for the RAG Document Assistant.

Encapsulates SentenceTransformer model loading and asymmetric encoding
required by E5-family embedding models (`query:` vs. `passage:` prefixes).
"""


class SentenceTransformerEmbedder:
    """Generate L2-normalized multilingual embeddings using SentenceTransformers.

    E5 models are trained with asymmetric input prefixes to distinguish search
    queries from document passages. Applying these prefixes consistently
    improves retrieval accuracy during cosine similarity search.
    """

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small") -> None:
        """Initialize the underlying SentenceTransformer model.

        The import is deferred to `__init__` to keep module load times fast and
        allow unit tests to import this module without requiring heavy ML
        dependencies when mocked.

        Args:
            model_name: Hugging Face model identifier or local path to a saved
                SentenceTransformer model. Defaults to
                `"intfloat/multilingual-e5-small"` (384-dimensional vectors).
        """
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)

    def embed(self, text: str) -> list[float]:
        """Encode a single user search query into a normalized embedding vector.

        Prepends the `"query: "` prefix required by E5 models.

        Args:
            text: Raw natural-language search query.

        Returns:
            list[float]: L2-normalized embedding vector ready for cosine
            similarity search in pgvector.
        """
        return self._model.encode(
            [f"query: {text}"],
            normalize_embeddings=True,
        )[0].tolist()

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Encode a batch of document chunks into normalized embedding vectors.

        Prepends the `"passage: "` prefix required by E5 models.

        Args:
            texts: Sequence of document text chunks to embed.

        Returns:
            list[list[float]]: List of L2-normalized embedding vectors aligned
            with the input order.
        """
        return self._model.encode(
            [f"passage: {t}" for t in texts],
            normalize_embeddings=True,
        ).tolist()