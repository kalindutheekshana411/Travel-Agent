# 🌴 LankaTravel AI — Intelligent Agentic Tourism Planner for Sri Lanka

**Horizon Campus — Faculty of Information Technology**  
**Module:** IT41043 — Intelligent Systems (Agentic AI)  
**Repository:** [https://github.com/kalindutheekshana411/Travel-Agent](https://github.com/kalindutheekshana411/Travel-Agent)  
**Live Streamlit App:** [https://travel-agent-hxvtvwuk9nhdhmatgakrk4.streamlit.app/](https://travel-agent-hxvtvwuk9nhdhmatgakrk4.streamlit.app/)  

---

## 1. Project Overview

**LankaTravel AI** (Ceylon Explorer) is an intelligent, multi-agent AI travel planning platform tailored specifically for Sri Lanka tourism. The system addresses real-world logistical and planning challenges faced by international and domestic tourists in Sri Lanka—such as navigating monsoon seasons, calculating multi-destination routes, estimating realistic budgets in Sri Lankan Rupees (LKR / Rs.), adhering to cultural temple etiquette, and curating day-by-day travel itineraries.

The application leverages **4 distinct agentic design patterns**, a structured **agent-to-agent message protocol**, a **deliberate multi-model selection matrix** across Groq and OpenRouter, a **conversational RAG chatbot**, and a **grounded Retrieval-Augmented Generation (RAG)** pipeline powered by a 21-document domain knowledge base.

---

## 2. Live Application & Submission Links

| Deliverable | URL |
| :--- | :--- |
| **🚀 Live Streamlit Cloud App** | [https://travel-agent-hxvtvwuk9nhdhmatgakrk4.streamlit.app/](https://travel-agent-hxvtvwuk9nhdhmatgakrk4.streamlit.app/) |
| **📦 GitHub Repository** | [https://github.com/kalindutheekshana411/Travel-Agent](https://github.com/kalindutheekshana411/Travel-Agent) |

---

## 3. System Architecture

```mermaid
graph TD
    User([👤 User / Tourist]) -->|Input Query & Preferences| App[💻 Streamlit Web Application]
    App --> Orchestrator[⚙️ MasterOrchestrator]
    
    subgraph Agentic Multi-Agent System
        Orchestrator --> Router[🔀 RouterAgent - Llama-3.1-8B]
        Router -->|1. Route Intent & Sub-tasks| Bus[📨 AgentMessageBus]
        
        Orchestrator --> RAGWorker[🔎 RAGSearchWorker]
        RAGWorker -->|2. Query Corpus| VectorDB[(📚 RAG Vector Store - 21 Docs)]
        VectorDB -- Chunks --> RAGWorker
        
        Orchestrator --> RouteWorker[🚗 RouteBudgetWorker]
        RouteWorker -->|3. Calculate Distance & LKR Budget| Tools[🧮 Travel & Distance Tools]
        
        Orchestrator --> Generator[📝 ItineraryGeneratorWorker - Llama-3.3-70B]
        Generator -->|4. Generate Plan| PreliminaryItinerary[Draft Itinerary]
        
        Orchestrator --> Critic[🧐 CriticAgent - Gemma2-9B]
        Critic -->|5. Reflection & Self-Critique| RefinedItinerary[⭐ Final Verified Itinerary]
    end
    
    Bus -->|Trace Logs| App
    RefinedItinerary -->|Display Interactive Plan in Rs.| App
```

---

## 4. Technical Requirements Implementation

### a) Agentic Design Patterns
This application implements **4 distinct agentic design patterns**:

| Design Pattern | Code Location | Implementation Details |
| :--- | :--- | :--- |
| **1. Intent Router Pattern** | [`src/agents/router_agent.py`](file:///Users/kalindutheekshana/Desktop/Travel%20Agent/src/agents/router_agent.py) | `RouterAgent` uses ultra-low latency `llama-3.1-8b-instant` to classify user intent (full trip, location query, budget inquiry) and route sub-tasks. |
| **2. Orchestrator-Worker Pattern** | [`src/agents/orchestrator.py`](file:///Users/kalindutheekshana/Desktop/Travel%20Agent/src/agents/orchestrator.py), [`src/agents/worker_agents.py`](file:///Users/kalindutheekshana/Desktop/Travel%20Agent/src/agents/worker_agents.py) | `MasterOrchestrator` delegates tasks to specialized workers (`RAGSearchWorker`, `RouteBudgetWorker`, `ItineraryGeneratorWorker`). |
| **3. Reflection / Self-Critique Pattern** | [`src/agents/critic_agent.py`](file:///Users/kalindutheekshana/Desktop/Travel%20Agent/src/agents/critic_agent.py) | `CriticAgent` inspects generated itineraries against constraints (travel feasibility, LKR budget compliance, weather season), scoring quality out of 10 and adding refinement notes. |
| **4. Tool-Use / ReAct Pattern** | [`src/tools/rag_tool.py`](file:///Users/kalindutheekshana/Desktop/Travel%20Agent/src/tools/rag_tool.py), [`src/tools/travel_tools.py`](file:///Users/kalindutheekshana/Desktop/Travel%20Agent/src/tools/travel_tools.py) | Workers dynamically invoke tools (`rag_knowledge_search`, `distance_and_route_calculator`, `budget_breakdown_estimator_lkr`). |

---

### b) Agent-to-Agent Communication Protocol

Agents communicate by exchanging structured `AgentMessage` objects over a central `AgentMessageBus` ([`src/agents/base_agent.py`](file:///Users/kalindutheekshana/Desktop/Travel%20Agent/src/agents/base_agent.py)).

```json
{
  "message_id": "a8f3b1c9",
  "sender": "RouterAgent",
  "receiver": "MasterOrchestrator",
  "intent": "ROUTE_DISPATCH",
  "payload": {
    "intent": "itinerary_planning",
    "target_locations": ["Sigiriya", "Kandy", "Ella"],
    "confidence": 0.95
  },
  "timestamp": "14:32:05",
  "step": 1
}
```

#### Inter-Agent Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor User as User
    participant Router as RouterAgent (Llama-3.1-8B)
    participant Orchestrator as MasterOrchestrator
    participant RAGWorker as RAGSearchWorker
    participant RouteWorker as RouteBudgetWorker
    participant Generator as ItineraryGeneratorWorker (Llama-3.3-70B)
    participant Critic as CriticAgent (Gemma2-9B)

    User->>Router: Submit Travel Query
    Router->>Orchestrator: ROUTE_DISPATCH (JSON Payload)
    Orchestrator->>RAGWorker: EXECUTE_KNOWLEDGE_SEARCH
    RAGWorker-->>Orchestrator: RAG_RESULTS_READY (Corpus Chunks)
    Orchestrator->>RouteWorker: CALCULATE_ROUTE_BUDGET
    RouteWorker-->>Orchestrator: ROUTE_BUDGET_READY (LKR Estimates)
    Orchestrator->>Generator: GENERATE_PRELIMINARY_ITINERARY
    Generator-->>Orchestrator: PRELIMINARY_ITINERARY_GENERATED
    Orchestrator->>Critic: EVALUATE_AND_REFINE
    Critic-->>Orchestrator: CRITIQUE_COMPLETE (Quality Score & Notes)
    Orchestrator-->>User: Render Interactive Itinerary & Trace Logs
```

---

### c) Model Selection Strategy Matrix

Models across **Groq** and **OpenRouter** are deliberately selected based on task complexity, reasoning depth, latency, and cost per token:

| Sub-Task | Selected Model (Provider) | Latency | Cost / 1M Tokens | Context Window | Selection Justification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Intent Routing & Classification** | `llama-3.1-8b-instant` (Groq) | ~150 ms | ~$0.05 | 128k | Near-instant response time for simple classification; keeps UI highly responsive. |
| **RAG Retrieval & Extraction** | `llama-3.1-8b-instant` (Groq) | ~200 ms | ~$0.05 | 128k | Fast text processing to filter knowledge chunks without creating a pipeline bottleneck. |
| **Deep Itinerary Synthesis** | `llama-3.3-70b-versatile` (Groq) / `claude-3.5-sonnet` (OpenRouter) | ~1.2 s | ~$0.59 | 128k / 200k | Exceptional reasoning capacity for multi-day schedule synthesis, route optimization, and cultural tips. |
| **Self-Critique & Reflection** | `gemma2-9b-it` (Groq) | ~300 ms | ~$0.20 | 8k | Compact, highly fine-tuned model for logical verification and constraint checking. |

---

### d) RAG Integration & Retrieval Evaluation

The RAG pipeline ingests **21 domain-specific documents** located in [`knowledge_base/`](file:///Users/kalindutheekshana/Desktop/Travel%20Agent/knowledge_base).

- **Chunking Strategy**: Recursive Character Splitting (`chunk_size=400`, `chunk_overlap=50`).
- **Vector Store & Indexing**: TF-IDF Vector Space Model with Cosine Similarity scoring ([`src/rag/vector_store.py`](file:///Users/kalindutheekshana/Desktop/Travel%20Agent/src/rag/vector_store.py)).

#### 5-Sample Query Retrieval Evaluation Benchmark

| Query ID | Sample Query | Retrieved Corpus Documents | Relevance Score | Evaluation Comment |
| :---: | :--- | :--- | :---: | :--- |
| **Q1** | What is the best time of day to climb Sigiriya rock and how much is the entrance fee? | `01_sigiriya_fortress.md`, `02_dambulla_cave_temple.md` | **100%** | Highly Relevant: Retrieved exact $35 USD fee, 1,200 steps, and early morning/late afternoon advice. |
| **Q2** | Where can I see wild leopards and Asian elephants on safari in Sri Lanka? | `08_yala_national_park_safari.md`, `15_udawalawe_elephant_transit_home.md` | **100%** | Highly Relevant: Correctly cited Yala Block 1 leopard density and Udawalawe elephant transit home feeding times. |
| **Q3** | How do I take the train from Kandy to Ella and what bridge is famous there? | `04_ella_highlands_train.md`, `03_kandy_sacred_city.md` | **100%** | Highly Relevant: Retrieved 6-hour train booking advice and Demodara Nine Arches Bridge specs. |
| **Q4** | Which coastal beaches are best for travel between May and September? | `17_sri_lanka_monsoon_seasons.md`, `12_trincomalee_nilaveli_east_coast.md` | **100%** | Highly Relevant: Accurately identified South-West monsoon vs East Coast dry season (Nilaveli & Arugam Bay). |
| **Q5** | What are the rules and dress code for visiting sacred Buddhist temples in Anuradhapura and Kandy? | `20_visa_currency_practical_tips.md`, `03_kandy_sacred_city.md` | **80%** | Relevant: Retrieved shoulder/knee coverage guidelines, shoe removal, and photo etiquette. |

---

## 5. Installation & Local Setup

### Prerequisites
- Python 3.9+
- Git

### Step-by-Step Instructions

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/kalindutheekshana411/Travel-Agent.git
   cd Travel-Agent
   ```

2. **Set Up Environment Variables**:
   Create a `.env` file or configure `.streamlit/secrets.toml`:
   ```bash
   cp .env.example .env
   ```
   Add your API keys:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   OPENROUTER_API_KEY=your_openrouter_api_key_here
   DEFAULT_PROVIDER=groq
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Run Unit Tests**:
   ```bash
   python -m unittest discover tests
   ```

5. **Launch Streamlit Web App Locally**:
   ```bash
   streamlit run app.py
   ```

---

## 6. Streamlit Community Cloud Deployment

The application is deployed and live on Streamlit Community Cloud:
👉 **Live URL**: [https://travel-agent-hxvtvwuk9nhdhmatgakrk4.streamlit.app/](https://travel-agent-hxvtvwuk9nhdhmatgakrk4.streamlit.app/)

### Deployment Configuration Steps:
1. Pushed main branch to GitHub repository `kalindutheekshana411/Travel-Agent`.
2. Created a new app on Streamlit Community Cloud connected to `app.py`.
3. Added API key secrets under **Settings > Secrets**:
   ```toml
   GROQ_API_KEY = "your_groq_api_key_here"
   OPENROUTER_API_KEY = "your_openrouter_api_key_here"
   ```

---

## 7. Known Limitations & Future Roadmap

1. **Live Weather API**: Currently relies on seasonal static monsoon documents; future updates will integrate live OpenWeatherMap API tools.
2. **Train Seat Availability**: Train schedules are static knowledge; integrating official Sri Lanka Railways API would provide real-time seat availability.
3. **Map Integration**: Future releases will feature interactive Leaflet / Folium map routes for visual waypoint tracking.
