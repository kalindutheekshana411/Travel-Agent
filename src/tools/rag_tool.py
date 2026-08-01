from src.rag.vector_store import VectorStore
from src.schemas import RAGSearchResult
from typing import List

class RAGRetrieverTool:
    """Tool wrapper for RAG Vector Store search."""

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store

    def name(self) -> str:
        return "rag_knowledge_search"

    def execute(self, query: str, top_k: int = 4) -> List[RAGSearchResult]:
        return self.vector_store.search(query, top_k=top_k)
