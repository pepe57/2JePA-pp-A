# agents/reasoning_agent.py
from typing import Any, Dict
from .base_agent import BaseAgent

class ReasoningAgent(BaseAgent):
    def __init__(self, name: str, config: Dict[str, Any], llm=None):
        super().__init__(name, config)
        self.llm = llm

    def step(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """
        observation = {"goal": "...", "context": {...}}
        If no LLM client is provided, return a simple stub plan.
        """
        if not self.llm:
            return {"plan": {"steps": [{"skill": "read_repo", "args": {"url": observation.get("repo","")}},
                                       {"skill": "search_web", "args": {"query": observation.get("goal","")}}]}}
        prompt = self._build_prompt(observation)
        raw = self.llm.complete(prompt)
        plan = self._parse_plan(raw)
        return {"plan": plan}

    def _build_prompt(self, obs: Dict[str, Any]) -> str:
        goal = obs.get("goal", "")
        repo = obs.get("repo", "")
        return f"""
Tu es un agent de planification.
But: {goal}
Repo: {repo}

Produis STRICTEMENT un JSON avec la clé "steps" contenant une liste d'objets:
[{{"skill":"read_repo","args":{{"url":"..."}}}}, ...]
Réponds uniquement en JSON.
"""

    def _parse_plan(self, raw: str) -> Dict[str, Any]:
        import json
        try:
            return json.loads(raw)
        except Exception:
            return {"steps": []}
