"""Lightweight RAG pipeline using TF-IDF keyword matching.

No external embedding API needed. Retrieves the most relevant
hotel knowledge chunks for a guest query using simple text similarity.
"""

import json
import math
import re
from pathlib import Path


class HotelKnowledgeBase:
    """Keyword-based retrieval over hotel knowledge."""

    def __init__(self, client=None):
        self.documents: list[str] = []
        self._build_index()

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r'[a-z0-9]+', text.lower())

    def _build_index(self):
        data_path = Path(__file__).parent / "knowledge" / "hotel_data.json"
        with open(data_path) as f:
            data = json.load(f)

        for faq in data.get("faqs", []):
            self.documents.append(f"FAQ — Q: {faq['question']} A: {faq['answer']}")
        for policy in data.get("policies", []):
            self.documents.append(f"Policy ({policy['topic']}): {policy['content']}")
        for amenity in data.get("amenities", []):
            self.documents.append(f"Amenity — {amenity['name']}: {amenity['description']}")
        for room in data.get("rooms", []):
            self.documents.append(
                f"Room — {room['type']}: {room['description']} "
                f"Price: INR {room['price_per_night']}/night. "
                f"Amenities: {', '.join(room['amenities'])}."
            )

        # Build IDF scores
        self._doc_tokens = [self._tokenize(d) for d in self.documents]
        self._idf: dict[str, float] = {}
        n = len(self.documents)
        all_terms = set(t for tokens in self._doc_tokens for t in tokens)
        for term in all_terms:
            df = sum(1 for tokens in self._doc_tokens if term in tokens)
            self._idf[term] = math.log(n / (1 + df))

    def _score(self, query_tokens: list[str], doc_tokens: list[str]) -> float:
        doc_set = set(doc_tokens)
        return sum(self._idf.get(t, 0) for t in query_tokens if t in doc_set)

    def search(self, query: str, top_k: int = 3) -> str:
        q_tokens = self._tokenize(query)
        scores = [(i, self._score(q_tokens, dt)) for i, dt in enumerate(self._doc_tokens)]
        scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, score in scores[:top_k]:
            results.append({
                "content": self.documents[idx],
                "relevance_score": round(score, 4),
            })
        return json.dumps(results, indent=2)