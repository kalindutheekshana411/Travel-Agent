from typing import Dict, Any, Tuple, List
from src.agents.base_agent import AgentMessageBus
from src.agents.router_agent import RouterAgent
from src.agents.worker_agents import RAGSearchWorker, RouteBudgetWorker, ItineraryGeneratorWorker
from src.agents.critic_agent import CriticAgent
from src.rag.vector_store import VectorStore
from src.tools.rag_tool import RAGRetrieverTool
from src.llm_factory import LLMFactory
from src.schemas import TravelPreferences, FinalItinerary, AgentMessage
import config

class MasterOrchestrator:
    """Master Orchestrator coordinating all multi-agent workflows and message bus traces."""

    def __init__(self, vector_store: VectorStore, provider: str = "groq", groq_key: str = "", openrouter_key: str = ""):
        self.bus = AgentMessageBus()
        self.vector_store = vector_store

        # Initialize LLM Factory
        self.llm_factory = LLMFactory(provider=provider, groq_api_key=groq_key, openrouter_api_key=openrouter_key)

        # Select model mapping depending on provider
        model_matrix = config.GROQ_MODELS if provider.lower() == "groq" else config.OPENROUTER_MODELS

        # Instantiate Agents with deliberate model selection matrix
        self.router = RouterAgent(self.llm_factory, self.bus, model_name=model_matrix["router"])
        self.rag_tool = RAGRetrieverTool(self.vector_store)
        self.rag_worker = RAGSearchWorker(self.rag_tool, self.llm_factory, self.bus, model_name=model_matrix["router"])
        self.route_budget_worker = RouteBudgetWorker(self.llm_factory, self.bus, model_name=model_matrix["router"])
        self.generator_worker = ItineraryGeneratorWorker(self.llm_factory, self.bus, model_name=model_matrix["generator"])
        self.critic_agent = CriticAgent(self.llm_factory, self.bus, model_name=model_matrix["critic"])

    def process_travel_request(self, preferences: TravelPreferences, user_prompt: str) -> Tuple[FinalItinerary, List[AgentMessage]]:
        self.bus.clear()

        # Step 1: Intent Routing
        route_info = self.router.route(preferences, user_prompt)

        # Step 2: RAG Knowledge Search Worker
        target_locs = route_info.get("target_locations", ["Sigiriya", "Kandy", "Ella", "Yala", "Galle"])
        rag_chunks = self.rag_worker.execute_search(target_locs, user_prompt)

        # Step 3: Distance & LKR Budget Calculation Worker
        route_cities = ["Colombo", "Kandy", "Ella", "Yala", "Mirissa"]
        budget_info = self.route_budget_worker.calculate(preferences, route_cities)

        # Step 4: Preliminary Itinerary Generation
        preliminary_plan = self.generator_worker.generate_itinerary(
            preferences=preferences,
            user_prompt=user_prompt,
            rag_chunks=rag_chunks,
            budget_info=budget_info.get("budget_breakdown_lkr", {})
        )

        # Step 5: Reflection & Self-Critique
        refined_plan = self.critic_agent.evaluate_and_refine(preliminary_plan, preferences)

        return refined_plan, self.bus.get_history()
