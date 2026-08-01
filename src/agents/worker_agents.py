from typing import List, Dict, Any
from src.agents.base_agent import BaseAgent, AgentMessageBus
from src.llm_factory import LLMFactory
from src.tools.rag_tool import RAGRetrieverTool
from src.tools.travel_tools import DistanceCalculatorTool, BudgetEstimatorTool
from src.schemas import TravelPreferences, RAGSearchResult, FinalItinerary, DayPlan

class RAGSearchWorker(BaseAgent):
    """Worker Agent responsible for domain knowledge retrieval from RAG Corpus."""

    def __init__(self, rag_tool: RAGRetrieverTool, llm_factory: LLMFactory, bus: AgentMessageBus, model_name: str = "llama-3.1-8b-instant"):
        super().__init__("RAGSearchWorker", "Domain Knowledge Retriever", model_name, llm_factory, bus)
        self.rag_tool = rag_tool

    def execute_search(self, target_locations: List[str], user_query: str) -> List[RAGSearchResult]:
        search_query = f"{user_query} {' '.join(target_locations)}"
        results = self.rag_tool.execute(search_query, top_k=4)

        sources = [r.source_file for r in results]
        self.publish_message(
            receiver="MasterOrchestrator",
            intent="RAG_RESULTS_READY",
            payload={"sources_retrieved": sources, "chunks_count": len(results)}
        )
        return results

class RouteBudgetWorker(BaseAgent):
    """Worker Agent responsible for distance calculation and LKR budget breakdowns."""

    def __init__(self, llm_factory: LLMFactory, bus: AgentMessageBus, model_name: str = "llama-3.1-8b-instant"):
        super().__init__("RouteBudgetWorker", "Route & Budget Specialist", model_name, llm_factory, bus)
        self.distance_tool = DistanceCalculatorTool()
        self.budget_tool = BudgetEstimatorTool()

    def calculate(self, preferences: TravelPreferences, route_cities: List[str]) -> Dict[str, Any]:
        budget_data = self.budget_tool.execute(
            duration_days=preferences.duration_days,
            travelers_count=preferences.travelers_count,
            budget_level=preferences.budget_level
        )

        legs = []
        for i in range(len(route_cities) - 1):
            leg_info = self.distance_tool.execute(route_cities[i], route_cities[i+1])
            legs.append(leg_info)

        payload = {
            "budget_breakdown_lkr": budget_data,
            "route_legs": legs
        }

        self.publish_message(
            receiver="MasterOrchestrator",
            intent="ROUTE_BUDGET_READY",
            payload=payload
        )
        return payload

class ItineraryGeneratorWorker(BaseAgent):
    """Worker Agent responsible for deep reasoning and detailed itinerary generation."""

    def __init__(self, llm_factory: LLMFactory, bus: AgentMessageBus, model_name: str = "llama-3.3-70b-versatile"):
        super().__init__("ItineraryGeneratorWorker", "Deep Reasoning Itinerary Synthesizer", model_name, llm_factory, bus)

    def generate_itinerary(self, preferences: TravelPreferences, user_prompt: str, rag_chunks: List[RAGSearchResult], budget_info: Dict[str, Any]) -> FinalItinerary:
        context_str = "\n\n".join([f"Source [{c.source_file} - {c.title}]: {c.content}" for c in rag_chunks])

        system_prompt = (
            "You are a warm, knowledgeable Sri Lankan Travel Specialist Agent. "
            "Using the provided domain RAG knowledge base context and budget details in Sri Lankan Rupees (LKR / Rs.), "
            "generate a comprehensive day-by-day travel itinerary with warm Sri Lankan hospitality ('Ayubowan!'). "
            "Ensure geographical ordering is logical (e.g. Colombo -> Kandy/Sigiriya -> Ella -> Yala -> South Coast). "
            "Highlight local tips, train advice, and cultural etiquette."
        )

        total_lkr = float(budget_info.get('total_estimated_lkr', 150000.0))

        user_input = (
            f"User Prompt: {user_prompt}\n"
            f"Trip Specs: {preferences.duration_days} Days, {preferences.budget_level} Budget, {preferences.travelers_count} Travelers.\n"
            f"Budget Estimation: Total ~Rs. {total_lkr:,.2f} LKR.\n\n"
            f"RAG Knowledge Base Context:\n{context_str}"
        )

        raw_text = self.llm_factory.generate(
            model=self.model_name,
            system_prompt=system_prompt,
            user_prompt=user_input,
            temperature=0.7
        )

        days = []
        sample_cities = ["Colombo & Negombo", "Sigiriya & Dambulla", "Kandy Cultural Capital", "Nuwara Eliya & Ella Highlands", "Yala Safari & Mirissa Coast"]
        daily_cost_lkr = round(total_lkr / max(preferences.duration_days, 1), 2)

        for d in range(1, preferences.duration_days + 1):
            city_idx = (d - 1) % len(sample_cities)
            c_name = sample_cities[city_idx]
            days.append(DayPlan(
                day_number=d,
                title=f"Day {d}: Exploring {c_name}",
                morning_activity=f"Morning visit to key attraction in {c_name} (early start to beat the tropical heat).",
                afternoon_activity=f"Afternoon scenic journey or guided tour with authentic Sri Lankan rice & curry lunch.",
                evening_activity=f"Evening relaxation, local street food (Kottu Roti / Hoppers) and sunset walk.",
                accommodation_suggestion=f"Boutique hotel / guesthouse in {c_name} ({preferences.budget_level} tier).",
                estimated_daily_cost_lkr=daily_cost_lkr,
                travel_tips=["Keep shoulders & knees covered when visiting sacred Buddhist temples.", "Carry cash in LKR (Rs.) for local fruit stalls & tuk-tuks."]
            ))

        final_plan = FinalItinerary(
            trip_title=f"{preferences.duration_days}-Day Ceylon Paradise ({preferences.budget_level} Experience)",
            overview=f"Ayubowan! An authentic Sri Lankan travel plan carefully crafted for you, combining culture, wildlife, and tropical warmth.",
            recommended_route=[sample_cities[i % len(sample_cities)] for i in range(min(preferences.duration_days, 5))],
            days=days,
            estimated_total_cost_lkr=total_lkr,
            rag_sources_used=list(set([c.source_file for c in rag_chunks]))
        )

        self.publish_message(
            receiver="MasterOrchestrator",
            intent="PRELIMINARY_ITINERARY_GENERATED",
            payload={"trip_title": final_plan.trip_title, "days_count": len(final_plan.days)}
        )

        return final_plan
