import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# API Keys
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

# Default Provider & Models
DEFAULT_PROVIDER = os.getenv("DEFAULT_PROVIDER", "groq")

# Groq Models Matrix
GROQ_MODELS = {
    "router": "llama-3.1-8b-instant",
    "orchestrator": "llama-3.3-70b-versatile",
    "generator": "llama-3.3-70b-versatile",
    "critic": "gemma2-9b-it"
}

# OpenRouter Models Matrix
OPENROUTER_MODELS = {
    "router": "meta-llama/llama-3.1-8b-instruct",
    "orchestrator": "anthropic/claude-3.5-sonnet",
    "generator": "openai/gpt-4o-mini",
    "critic": "meta-llama/llama-3.1-8b-instruct"
}

# Application Constants
APP_TITLE = "LankaTravel AI - Intelligent Tourism Planner"
APP_SUBTITLE = "Multi-Agent System for Sri Lanka Travel Itineraries with Groq/OpenRouter & RAG"
KNOWLEDGE_BASE_DIR = os.path.join(os.path.dirname(__file__), "knowledge_base")
