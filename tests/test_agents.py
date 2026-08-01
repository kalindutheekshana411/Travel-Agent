import unittest
import os
import sys

# Add project root to python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import config
from src.schemas import TravelPreferences
from src.rag.vector_store import VectorStore
from src.rag.evaluator import RAGEvaluator
from src.agents.orchestrator import MasterOrchestrator

class TestLankaTravelAgents(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.vector_store = VectorStore(config.KNOWLEDGE_BASE_DIR)

    def test_vector_store_indexing(self):
        self.assertTrue(self.vector_store.is_indexed)
        self.assertGreater(len(self.vector_store.chunks), 15)

    def test_rag_search(self):
        results = self.vector_store.search("Sigiriya entrance fee", top_k=2)
        self.assertGreater(len(results), 0)
        self.assertIn("Sigiriya", results[0].content)

    def test_rag_evaluator(self):
        evaluator = RAGEvaluator(self.vector_store)
        evals = evaluator.evaluate()
        self.assertEqual(len(evals), 5)
        for e in evals:
            self.assertGreaterEqual(e.relevance_score, 0.0)

    def test_orchestrator_pipeline_lkr(self):
        orchestrator = MasterOrchestrator(self.vector_store, provider="groq")
        prefs = TravelPreferences(duration_days=3, budget_level="Mid-Range", interests=["Culture", "Highlands"])
        plan, messages = orchestrator.process_travel_request(prefs, "3-day trip to Kandy and Ella")
        
        self.assertIsNotNone(plan)
        self.assertEqual(len(plan.days), 3)
        self.assertGreater(plan.estimated_total_cost_lkr, 1000.0)
        self.assertGreater(len(messages), 3)

if __name__ == '__main__':
    unittest.main()
