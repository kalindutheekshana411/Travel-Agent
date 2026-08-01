import uuid
from typing import List, Dict, Any, Optional
from src.schemas import AgentMessage
from src.llm_factory import LLMFactory

class AgentMessageBus:
    """Central Agent-to-Agent Message Bus recording all structured inter-agent communication."""

    def __init__(self):
        self.message_history: List[AgentMessage] = []
        self.current_step = 1

    def send_message(self, sender: str, receiver: str, intent: str, payload: Dict[str, Any]) -> AgentMessage:
        msg = AgentMessage(
            message_id=str(uuid.uuid4())[:8],
            sender=sender,
            receiver=receiver,
            intent=intent,
            payload=payload,
            step=self.current_step
        )
        self.message_history.append(msg)
        self.current_step += 1
        print(f"[AgentBus Step {msg.step}] {sender} -> {receiver} [{intent}]")
        return msg

    def get_history(self) -> List[AgentMessage]:
        return self.message_history

    def clear(self):
        self.message_history = []
        self.current_step = 1

class BaseAgent:
    """Abstract Base Agent providing LLM access and message bus communication."""

    def __init__(self, agent_id: str, role: str, model_name: str, llm_factory: LLMFactory, bus: AgentMessageBus):
        self.agent_id = agent_id
        self.role = role
        self.model_name = model_name
        self.llm_factory = llm_factory
        self.bus = bus

    def publish_message(self, receiver: str, intent: str, payload: Dict[str, Any]) -> AgentMessage:
        return self.bus.send_message(
            sender=self.agent_id,
            receiver=receiver,
            intent=intent,
            payload=payload
        )
