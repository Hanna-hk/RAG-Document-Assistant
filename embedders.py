class SentenceTransformerEmbedder:
    """Multilingual embeddings. E5 models expect 'query:' / 'passage:' prefixes."""

    def __init__(self, model_name="intfloat/multilingual-e5-small"):
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(model_name)

    def embed(self, text):
        """Embed a search query."""
        return self._model.encode(
            [f"query: {text}"], normalize_embeddings=True
        )[0].tolist()

    def embed_many(self, texts):
        """Embed document chunks."""
        return self._model.encode(
            [f"passage: {t}" for t in texts], normalize_embeddings=True
        ).tolist()