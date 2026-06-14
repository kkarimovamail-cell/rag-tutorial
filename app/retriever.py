"""Retrieval: загрузка эмбеддингов и поиск top-k по cosine similarity."""

import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

from app.chunker import load_documents
from app.config import TOP_K, INDEX_CHUNKS_JSONL


class Retriever:
    def __init__(
        self,
        chunks_path: Path = INDEX_CHUNKS_JSONL,
        model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
    ) -> None:
        print("Загрузка модели для эмбеддингов...")
        self.model = SentenceTransformer(model_name)
        self.chunks = load_documents(chunks_path)
        
        # Загружаем или вычисляем эмбеддинги
        embeddings_path = chunks_path.parent / "embeddings.npy"
        if embeddings_path.exists():
            print("Загрузка сохраненных эмбеддингов...")
            self.embeddings = np.load(embeddings_path)
        else:
            print("Вычисление эмбеддингов для всех чанков...")
            texts = [chunk["text"] for chunk in self.chunks]
            self.embeddings = self.model.encode(texts, show_progress_bar=True)
            np.save(embeddings_path, self.embeddings)
            print(f"Эмбеддинги сохранены в {embeddings_path}")

    def search(self, query: str, k: int = TOP_K) -> list[dict]:
        if not query.strip():
            return []
        
        k = min(k, len(self.chunks))
        query_embedding = self.model.encode([query.strip()])
        scores = np.dot(self.embeddings, query_embedding.T).flatten()
        
        top_indices = np.argsort(scores)[::-1][:k]
        results = []
        for idx in top_indices:
            chunk = self.chunks[idx]
            results.append(
                {
                    "text": chunk["text"],
                    "doc_id": chunk["doc_id"],
                    "name": chunk["name"],
                    "score": float(scores[idx]),
                }
            )
        return results