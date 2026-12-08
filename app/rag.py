"""Lightweight RAG pipeline using NumPy cosine similarity.

Embeds hotel knowledge (FAQs, policies, amenities) at startup and retrieves
the most relevant chunks for a guest query. Uses OpenAI's embedding model
so the entire project stays on a single LLM provider.
"""

import json
import numpy as np
from openai import OpenAI
from pathlib import Path

EMBED_MODEL = "text-embedding-3-small"


class HotelKnowledgeBase:
    """Vector store over hotel knowledge — FAQs, policies, and amenities."""

    def __init__(self, client: OpenAI):
        self.client = client
        self.documents: list[str] = []
        self.embeddings: np.ndarray | None = None
        self._build_index()

    # ------------------------------------------------------------------
    # Index construction
    # ------------------------------------------------------------------

    def _build_index(self):
        """Chunk hotel data into documents and embed them."""
        data_path = Path(__file__).parent / "knowledge" / "hotel_data.json"
        with open(data_path) as f:
            data = json.load(f)

        # Build text chunks from each knowledge source
        for faq in data.get("faqs", []):
            self.documents.append(
                f"FAQ — Q: {faq['question']} A: {faq['answer']}"
            )

        for policy in data.get("policies", []):
            self.documents.append(
                f"Policy ({policy['topic']}): {policy['content']}"
            )

        for amenity in data.get("amenities", []):
            self.documents.append(
                f"Amenity — {amenity['name']}: {amenity['description']}"
            )

        for room in data.get("rooms", []):
            self.documents.append(
                f"Room — {room['type']}: {room['description']} "
                f"Price: INR {room['price_per_night']}/night. "
                f"Amenities: {', '.join(room['amenities'])}."
            )

        # Embed all documents in one batch call
        response = self.client.embeddings.create(
            model=EMBED_MODEL,
            input=self.documents,
        )
        self.embeddings = np.array([e.embedding for e in response.data])

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def search(self, query: str, top_k: int = 3) -> str:
        """Return the top-k most relevant knowledge chunks for *query*."""
        q_resp = self.client.embeddings.create(
            model=EMBED_MODEL,
            input=[query],
        )
        q_vec = np.array(q_resp.data[0].embedding)

        # Cosine similarity
        sims = self.embeddings @ q_vec / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(q_vec)
        )
        top_indices = np.argsort(sims)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            results.append({
                "content": self.documents[idx],
                "relevance_score": round(float(sims[idx]), 4),
            })

        return json.dumps(results, indent=2)
