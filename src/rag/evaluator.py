from typing import List
from src.rag.vector_store import VectorStore
from src.schemas import RAGEvalQuery
import config

class RAGEvaluator:
    """Evaluates RAG retrieval performance across 5 standard domain queries."""

    SAMPLE_QUERIES = [
        {
            "id": "Q1",
            "query": "What is the best time of day to climb Sigiriya rock and how much is the entrance fee?",
            "expected_topics": ["Sigiriya", "Lion Rock", "Entrance fee", "Climbing time", "Pidurangala"]
        },
        {
            "id": "Q2",
            "query": "Where can I see wild leopards and Asian elephants on safari in Sri Lanka?",
            "expected_topics": ["Yala National Park", "Udawalawe", "Leopards", "Jeep Safari"]
        },
        {
            "id": "Q3",
            "query": "How do I take the train from Kandy to Ella and what bridge is famous there?",
            "expected_topics": ["Kandy to Ella train", "Nine Arches Bridge", "Demodara", "Highlands"]
        },
        {
            "id": "Q4",
            "query": "Which coastal beaches are best for travel between May and September?",
            "expected_topics": ["East Coast", "Trincomalee", "Nilaveli", "Arugam Bay", "South-West Monsoon"]
        },
        {
            "id": "Q5",
            "query": "What are the rules and dress code for visiting sacred Buddhist temples in Anuradhapura and Kandy?",
            "expected_topics": ["Temple of the Tooth", "Anuradhapura", "Dress code", "Shoulders and knees", "Etiquette"]
        }
    ]

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store

    def evaluate(self) -> List[RAGEvalQuery]:
        results = []
        for item in self.SAMPLE_QUERIES:
            retrieved = self.vector_store.search(item["query"], top_k=3)
            retrieved_titles = [r.title for r in retrieved]
            
            # Check keyword hit ratio in retrieved context
            found_count = 0
            retrieved_text_combined = " ".join([r.content for r in retrieved]).lower()
            for topic in item["expected_topics"]:
                if topic.lower() in retrieved_text_combined:
                    found_count += 1
            
            score = round(found_count / len(item["expected_topics"]), 2) if item["expected_topics"] else 1.0
            
            if score >= 0.7:
                comment = "Highly Relevant: Retrieved context contains exact match parameters, locations, and practical guidance."
            elif score >= 0.4:
                comment = "Partially Relevant: Key location retrieved; minor details missing from top 3 chunks."
            else:
                comment = "Low Relevance: Needs higher top_k or keyword synonym expansion."

            results.append(RAGEvalQuery(
                query_id=item["id"],
                query_text=item["query"],
                expected_topics=item["expected_topics"],
                retrieved_docs=retrieved_titles,
                relevance_score=score,
                evaluation_comment=comment
            ))
        return results

if __name__ == "__main__":
    vs = VectorStore(config.KNOWLEDGE_BASE_DIR)
    evaluator = RAGEvaluator(vs)
    evals = evaluator.evaluate()
    print("\n--- RAG RETRIEVAL EVALUATION (5 SAMPLE QUERIES) ---")
    for e in evals:
        print(f"[{e.query_id}] {e.query_text}")
        print(f"    Docs Retrieved: {e.retrieved_docs}")
        print(f"    Relevance Score: {e.relevance_score * 100}% | {e.evaluation_comment}\n")
