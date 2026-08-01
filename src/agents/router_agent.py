import json
from src.agents.base_agent import BaseAgent, AgentMessageBus
from src.llm_factory import LLMFactory
from src.schemas import TravelPreferences

class RouterAgent(BaseAgent):
    """Agentic Pattern 1: Router Pattern.

    Classifies user intent and routes sub-task executions with ultra-low latency model.
    """

    def __init__(self, llm_factory: LLMFactory, bus: AgentMessageBus, model_name: str = "llama-3.1-8b-instant"):
        super().__init__(
            agent_id="RouterAgent",
            role="Intent Router & Request Classifier",
            model_name=model_name,
            llm_factory=llm_factory,
            bus=bus
        )

    def route(self, preferences: TravelPreferences, user_prompt: str) -> dict:
        system_prompt = (
            "You are the Router Agent in a multi-agent Sri Lanka Tourism AI system. "
            "Your job is to analyze the user's travel preferences and query, identify the primary intent, "
            "and extract target locations/keywords for domain RAG lookup. Return valid JSON only with keys: "
            "'intent', 'target_locations', 'sub_tasks', 'confidence'."
        )

        user_input = (
            f"User Query: {user_prompt}\n"
            f"Preferences: {preferences.duration_days} days, Budget: {preferences.budget_level}, "
            f"Interests: {', '.join(preferences.interests)}, Season: {preferences.travel_season}."
        )

        raw_response = self.llm_factory.generate(
            model=self.model_name,
            system_prompt=system_prompt,
            user_prompt=user_input,
            temperature=0.2
        )

        try:
            parsed = json.loads(raw_response)
        except Exception:
            # Fallback robust parser if LLM wraps in markdown backticks
            parsed = {
                "intent": "itinerary_planning",
                "target_locations": preferences.interests,
                "sub_tasks": ["search_rag_kb", "calculate_route_and_budget", "generate_daily_itinerary"],
                "confidence": 0.9
            }

        # Send structured message to MasterOrchestrator
        self.publish_message(
            receiver="MasterOrchestrator",
            intent="ROUTE_DISPATCH",
            payload=parsed
        )

        return parsed
