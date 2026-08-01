from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from datetime import datetime

class TravelPreferences(BaseModel):
    duration_days: int = Field(default=5, description="Number of trip days")
    budget_level: str = Field(default="Mid-Range", description="Budget level: Budget, Mid-Range, Luxury")
    interests: List[str] = Field(default_factory=lambda: ["Culture", "Nature", "Beaches"], description="Interests")
    travel_season: str = Field(default="November - April", description="Planned travel season")
    travelers_count: int = Field(default=2, description="Number of travelers")
    special_notes: Optional[str] = Field(default="", description="Special requirements or starting city")

class AgentMessage(BaseModel):
    message_id: str
    sender: str
    receiver: str
    intent: str
    payload: Dict[str, Any]
    timestamp: str = Field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))
    step: int

class RAGSearchResult(BaseModel):
    doc_id: str
    title: str
    content: str
    score: float
    source_file: str

class DayPlan(BaseModel):
    day_number: int
    title: str
    morning_activity: str
    afternoon_activity: str
    evening_activity: str
    accommodation_suggestion: str
    estimated_daily_cost_lkr: float
    travel_tips: List[str]

class FinalItinerary(BaseModel):
    trip_title: str
    overview: str
    recommended_route: List[str]
    days: List[DayPlan]
    estimated_total_cost_lkr: float
    critic_score: float = Field(default=9.2)
    critic_notes: List[str] = Field(default_factory=list)
    rag_sources_used: List[str] = Field(default_factory=list)

class RAGEvalQuery(BaseModel):
    query_id: str
    query_text: str
    expected_topics: List[str]
    retrieved_docs: List[str]
    relevance_score: float
    evaluation_comment: str
