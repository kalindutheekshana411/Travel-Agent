import os
import math
import re
from typing import List, Dict, Any

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

from src.rag.chunker import DocumentChunker
from src.schemas import RAGSearchResult

class VectorStore:
    """Domain Knowledge Base Vector Store with hybrid Sklearn TF-IDF / Pure Python Cosine fallback."""

    def __init__(self, kb_directory: str):
        self.kb_directory = kb_directory
        self.chunker = DocumentChunker(chunk_size=400, chunk_overlap=50)
        self.chunks: List[Dict[str, Any]] = []
        self.is_indexed = False

        if HAS_SKLEARN:
            self.vectorizer = TfidfVectorizer(stop_words='english')
            self.tfidf_matrix = None

        self._build_index()

    def _build_index(self):
        if not os.path.exists(self.kb_directory):
            print(f"[VectorStore] Directory not found: {self.kb_directory}")
            return

        all_chunks = []
        for file_name in sorted(os.listdir(self.kb_directory)):
            if file_name.endswith(".md") or file_name.endswith(".txt"):
                file_path = os.path.join(self.kb_directory, file_name)
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()

                first_line = content.strip().split("\n")[0].replace("#", "").strip()
                title = first_line if first_line else file_name

                doc_chunks = self.chunker.chunk_document(content, title, file_name)
                all_chunks.extend(doc_chunks)

        self.chunks = all_chunks
        if self.chunks:
            corpus = [c["content"] for c in self.chunks]
            if HAS_SKLEARN:
                self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
            self.is_indexed = True
            print(f"[VectorStore] Successfully indexed {len(self.chunks)} chunks from {self.kb_directory}")

    def search(self, query: str, top_k: int = 4) -> List[RAGSearchResult]:
        if not self.is_indexed or not self.chunks:
            return []

        if HAS_SKLEARN:
            query_vec = self.vectorizer.transform([query])
            similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
            top_indices = np.argsort(similarities)[::-1][:top_k]

            results = []
            for idx in top_indices:
                score = float(similarities[idx])
                chunk = self.chunks[idx]
                results.append(RAGSearchResult(
                    doc_id=chunk["chunk_id"],
                    title=chunk["title"],
                    content=chunk["content"],
                    score=round(score, 3),
                    source_file=chunk["source_file"]
                ))
            return results
        else:
            # Pure python keyword score fallback
            q_terms = set(re.findall(r'\w+', query.lower()))
            scored_chunks = []
            for c in self.chunks:
                c_text = c["content"].lower()
                matches = sum(1 for t in q_terms if t in c_text)
                score = matches / max(len(q_terms), 1)
                scored_chunks.append((score, c))
            
            scored_chunks.sort(key=lambda x: x[0], reverse=True)
            results = []
            for score, chunk in scored_chunks[:top_k]:
                results.append(RAGSearchResult(
                    doc_id=chunk["chunk_id"],
                    title=chunk["title"],
                    content=chunk["content"],
                    score=round(score, 3),
                    source_file=chunk["source_file"]
                ))
            return results
