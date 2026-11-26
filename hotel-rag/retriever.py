"""
Step 2: the "R" in RAG. Turn every hotel profile into a vector (embedding)
and find the hotels whose profiles are closest in meaning to the user's query.

Two backends:
  - "embeddings": sentence-transformers model (semantic search, default)
  - "tfidf":      classic keyword search (no model download, good baseline)
"""
import json
from pathlib import Path

import numpy as np

CITIES = ["London", "Amsterdam", "Paris", "Barcelona", "Milan", "Vienna"]
# Lets users type a city in Ukrainian too.
CITY_ALIASES = {
    "london": "London", "лондон": "London",
    "amsterdam": "Amsterdam", "амстердам": "Amsterdam",
    "paris": "Paris", "париж": "Paris",
    "barcelona": "Barcelona", "барселон": "Barcelona",
    "milan": "Milan", "мілан": "Milan",
    "vienna": "Vienna", "відень": "Vienna", "відні": "Vienna", "wien": "Vienna",
}

EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def detect_city(query: str):
    q = query.lower()
    for alias, city in CITY_ALIASES.items():
        if alias in q:
            return city
    return None


class HotelRetriever:
    def __init__(self, hotels_path="data/hotels.json", backend="embeddings",
                 cache_dir="data"):
        with open(hotels_path, encoding="utf-8") as f:
            self.hotels = json.load(f)
        self.texts = [h["text"] for h in self.hotels]
        self.backend = backend

        if backend == "embeddings":
            from sentence_transformers import SentenceTransformer
            # Multilingual model: an English profile matches a Ukrainian query.
            self.model = SentenceTransformer(EMBED_MODEL)
            cache = Path(cache_dir) / "hotel_embeddings.npy"
            if cache.exists() and len(np.load(cache)) == len(self.texts):
                self.matrix = np.load(cache)
            else:
                print("Computing embeddings (one-time, ~1-3 min)...")
                self.matrix = self.model.encode(
                    self.texts, batch_size=64, show_progress_bar=True,
                    normalize_embeddings=True)
                np.save(cache, self.matrix)
        elif backend == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                              sublinear_tf=True)
            self.matrix = self.vectorizer.fit_transform(self.texts)
        else:
            raise ValueError(f"Unknown backend: {backend}")

    def _scores(self, query: str) -> np.ndarray:
        if self.backend == "embeddings":
            q = self.model.encode([query], normalize_embeddings=True)[0]
            return self.matrix @ q  # cosine similarity (vectors are normalized)
        q = self.vectorizer.transform([query])
        return (self.matrix @ q.T).toarray().ravel()

    def search(self, query: str, k: int = 5, city: str | None = None):
        city = city or detect_city(query)
        scores = self._scores(query)
        if city:
            mask = np.array([h["city"] == city for h in self.hotels])
            scores = np.where(mask, scores, -np.inf)
        top = np.argsort(-scores)[:k]
        return [
            {**self.hotels[i], "similarity": round(float(scores[i]), 3)}
            for i in top if np.isfinite(scores[i])
        ], city
