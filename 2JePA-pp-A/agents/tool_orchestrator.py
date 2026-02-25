# agents/tool_orchestrator.py
from typing import Any, Dict, List
from .base_agent import BaseAgent
from ..openclaw_integration.openclaw_client import OpenClawClient

class ToolOrchestratorAgent(BaseAgent):
    def __init__(self, name: str, config: Dict[str, Any], oc_client: OpenClawClient):
        super().__init__(name, config)
        self.oc = oc_client

    def step(self, plan: Dict[str, Any]) -> Dict[str, Any]:
        """
        plan = {"steps":[{"skill":"read_repo","args":{...}}, ...]}
        """
        results: List[Dict[str, Any]] = []
        for step in plan.get("steps", []):
            skill = step.get("skill")
            args = step.get("args", {})
            try:
                res = self.oc.call_skill(skill, args)
            except Exception as e:
                res = {"error": str(e)}
            results.append({"skill": skill, "result": res})
        return {"results": results}
