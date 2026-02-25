# agents/base_agent.py
from abc import ABC, abstractmethod
from typing import Any, Dict

class BaseAgent(ABC):
    def __init__(self, name: str, config: Dict[str, Any]):
        self.name = name
        self.config = config

    @abstractmethod
    def step(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """
        Prend un état (observation) et renvoie une intention / action / plan.
        """
        pass

    def __repr__(self):
        return f"<Agent {self.name}>"
