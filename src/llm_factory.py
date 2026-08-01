import os
import requests
import json
from typing import Dict, Any, Optional, List

class LLMFactory:
    """Factory interface for multi-model LLM generation supporting Groq, OpenRouter, and intelligent Fallback Mode."""

    def __init__(self, provider: str = "groq", groq_api_key: str = "", openrouter_api_key: str = ""):
        self.provider = provider.lower()
        self.groq_api_key = groq_api_key or os.getenv("GROQ_API_KEY", "")
        self.openrouter_api_key = openrouter_api_key or os.getenv("OPENROUTER_API_KEY", "")

    def generate(self, model: str, system_prompt: str, user_prompt: str, temperature: float = 0.7) -> str:
        if self.provider == "groq" and self.groq_api_key:
            try:
                return self._call_groq(model, system_prompt, user_prompt, temperature)
            except Exception as e:
                print(f"[LLMFactory] Groq API call failed: {e}. Falling back to OpenRouter or Mock.")
                if self.openrouter_api_key:
                    return self._call_openrouter("meta-llama/llama-3.1-8b-instruct", system_prompt, user_prompt, temperature)
                return self._mock_llm_response(system_prompt, user_prompt)

        elif self.provider == "openrouter" and self.openrouter_api_key:
            try:
                return self._call_openrouter(model, system_prompt, user_prompt, temperature)
            except Exception as e:
                print(f"[LLMFactory] OpenRouter API call failed: {e}. Falling back to Mock.")
                return self._mock_llm_response(system_prompt, user_prompt)

        else:
            return self._mock_llm_response(system_prompt, user_prompt)

    def generate_chat(self, model: str, system_prompt: str, messages: List[Dict[str, str]], temperature: float = 0.7) -> str:
        """Conversational multi-turn chat generation with full message history."""
        if self.provider == "groq" and self.groq_api_key:
            try:
                return self._call_groq_chat(model, system_prompt, messages, temperature)
            except Exception as e:
                print(f"[LLMFactory] Groq Chat API failed: {e}.")
                if self.openrouter_api_key:
                    return self._call_openrouter_chat("meta-llama/llama-3.1-8b-instruct", system_prompt, messages, temperature)
                return self._mock_chat_response(messages[-1]["content"] if messages else "")

        elif self.provider == "openrouter" and self.openrouter_api_key:
            try:
                return self._call_openrouter_chat(model, system_prompt, messages, temperature)
            except Exception as e:
                print(f"[LLMFactory] OpenRouter Chat API failed: {e}.")
                return self._mock_chat_response(messages[-1]["content"] if messages else "")

        else:
            return self._mock_chat_response(messages[-1]["content"] if messages else "")

    def _call_groq(self, model: str, system_prompt: str, user_prompt: str, temperature: float) -> str:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.groq_api_key}", "Content-Type": "application/json"}
        payload = {
            "model": model or "llama-3.3-70b-versatile",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": temperature,
            "max_tokens": 2048
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    def _call_groq_chat(self, model: str, system_prompt: str, messages: List[Dict[str, str]], temperature: float) -> str:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.groq_api_key}", "Content-Type": "application/json"}
        payload = {
            "model": model or "llama-3.3-70b-versatile",
            "messages": [{"role": "system", "content": system_prompt}] + messages,
            "temperature": temperature,
            "max_tokens": 1024
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    def _call_openrouter(self, model: str, system_prompt: str, user_prompt: str, temperature: float) -> str:
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.openrouter_api_key}",
            "HTTP-Referer": "https://streamlit.io",
            "X-Title": "LankaTravel AI",
            "Content-Type": "application/json"
        }
        payload = {
            "model": model or "meta-llama/llama-3.1-8b-instruct",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": temperature,
            "max_tokens": 2048
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    def _call_openrouter_chat(self, model: str, system_prompt: str, messages: List[Dict[str, str]], temperature: float) -> str:
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.openrouter_api_key}",
            "HTTP-Referer": "https://streamlit.io",
            "X-Title": "LankaTravel AI",
            "Content-Type": "application/json"
        }
        payload = {
            "model": model or "meta-llama/llama-3.1-8b-instruct",
            "messages": [{"role": "system", "content": system_prompt}] + messages,
            "temperature": temperature,
            "max_tokens": 1024
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    def _mock_llm_response(self, system_prompt: str, user_prompt: str) -> str:
        lower_sys = system_prompt.lower()
        if "router" in lower_sys or "classifier" in lower_sys:
            return json.dumps({
                "intent": "itinerary_planning",
                "confidence": 0.95,
                "sub_tasks": ["retrieve_rag_knowledge", "calculate_route_and_budget", "generate_daily_itinerary", "self_critique_review"]
            })
        elif "critic" in lower_sys or "critique" in lower_sys:
            return json.dumps({
                "critic_score": 9.2,
                "is_approved": True,
                "feedback": [
                    "Excellent pace and logical geographical sequencing from Cultural Triangle down to Southern Beaches.",
                    "Budget allocation aligns well with mid-range accommodation guidelines.",
                    "Travel tips appropriately emphasize morning visits for Sigiriya and Horton Plains."
                ]
            })
        else:
            return "Mock Synthesis: Detailed travel recommendations synthesized based on domain RAG corpus."

    def _mock_chat_response(self, user_message: str) -> str:
        """Smart offline mock chat response grounded in Sri Lanka domain knowledge."""
        lower = user_message.lower()
        if "sigiriya" in lower or "lion rock" in lower:
            return ("🏔️ **Sigiriya (Lion Rock)** is one of Sri Lanka's most iconic UNESCO sites! It's best to start climbing at **6:30 AM** to avoid the midday heat. "
                    "The entrance fee for foreign visitors is approximately **$35 USD (Rs. ~10,500)**. "
                    "It takes about **1.5 - 2 hours** to reach the summit (around 1,200 steps). "
                    "Pro tip: Visit **Pidurangala Rock** for a great view of Sigiriya at a fraction of the cost (~Rs. 900)! 🌄")
        elif "train" in lower or "ella" in lower or "kandy" in lower:
            return ("🚂 The **Kandy to Ella scenic train** is one of the most beautiful rail journeys in the world! "
                    "The ride takes approximately **6-7 hours** through misty tea estates, waterfalls, and mountain gaps. "
                    "Book **2nd class reserved seats** at least 30 days in advance through the Sri Lanka Railways website. "
                    "Tickets cost approximately **Rs. 200-400 LKR**. The Nine Arches Bridge at Demodara is a must-see! 🌿")
        elif "yala" in lower or "leopard" in lower or "safari" in lower:
            return ("🐆 **Yala National Park** has one of the **highest leopard densities in the world**! "
                    "Safari jeeps run twice daily — morning at **6:00 AM** and afternoon at **2:30 PM**. "
                    "A half-day jeep safari costs approximately **Rs. 15,000-25,000** (including park fees and jeep hire). "
                    "Note: Block 1 closes from **September 1 - October 31** for habitat restoration. Base yourself in **Tissamaharama**. 🦁")
        elif "budget" in lower or "cost" in lower or "rs" in lower or "rupees" in lower:
            return ("💰 **Sri Lanka Travel Budget Guide**:\n\n"
                    "- 🎒 **Budget Traveler**: Rs. 5,000 - 8,000 / person / day (hostels + street food)\n"
                    "- 🏨 **Mid-Range**: Rs. 18,000 - 35,000 / person / day (3-star hotels + local restaurants)\n"
                    "- ✨ **Luxury**: Rs. 60,000+ / person / day (boutique villas + fine dining)\n\n"
                    "Use **PickMe** or **Uber** in Colombo & Kandy for affordable tuk-tuk rides. Carry cash in Rs. for local markets! 🛺")
        elif "beach" in lower or "mirissa" in lower or "galle" in lower:
            return ("🏖️ **Southern Coast Highlights**:\n\n"
                    "- **Mirissa**: Whale watching tours depart at **6:30 AM** (Nov–April). Blue whales are frequently spotted!\n"
                    "- **Galle Fort**: Walk the 3km colonial Dutch ramparts at sunset. UNESCO World Heritage Site.\n"
                    "- **Unawatuna & Weligama**: Calm turquoise waters perfect for swimming and learning to surf.\n\n"
                    "Best season for the South Coast: **November to April** (dry, sunny). Rs. 30,000–60,000/day est. 🌊")
        elif "weather" in lower or "monsoon" in lower or "rain" in lower or "season" in lower:
            return ("🌦️ **Sri Lanka Monsoon Guide**:\n\n"
                    "Sri Lanka has **two separate monsoons** affecting opposite coasts:\n\n"
                    "- 🌧️ **May–Sep (SW Monsoon)**: Rain on West & South coasts. Best for East Coast (Trinco, Arugam Bay).\n"
                    "- 🌞 **Nov–April (NE Monsoon)**: Rain on East coast. Best for South & West (Galle, Mirissa, Kandy, Yala).\n\n"
                    "Sri Lanka is a **year-round destination** — just plan by coast! 🗺️")
        else:
            return ("🌴 **Ayubowan! Welcome to Ceylon Explorer AI!**\n\n"
                    "I'm your RAG-powered Sri Lanka travel concierge! Ask me about:\n"
                    "- 🏛️ **Sigiriya, Dambulla, Anuradhapura** (Cultural Triangle)\n"
                    "- 🚂 **Kandy to Ella scenic train** & Nine Arches Bridge\n"
                    "- 🐆 **Yala Safari** (leopards & elephants)\n"
                    "- 🏖️ **Mirissa whale watching** & southern beaches\n"
                    "- 💰 **Budget in Rs.** & travel tips\n"
                    "- 🌦️ **Monsoon season guide**\n\n"
                    "What would you like to explore? 🇱🇰")
