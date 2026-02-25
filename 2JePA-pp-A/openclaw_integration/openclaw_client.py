# openclaw_integration/openclaw_client.py
from typing import Any, Dict

class OpenClawClient:
    def __init__(self, skill_registry: Dict[str, str]):
        """
        skill_registry: {"read_repo": "github.read_repository", ...}
        """
        self.skill_registry = skill_registry

    def call_skill(self, logical_name: str, args: Dict[str, Any]) -> Any:
        """
        Stub: remplace par l'appel réel à OpenClaw.
        """
        skill_id = self.skill_registry.get(logical_name)
        if not skill_id:
            raise ValueError(f"Unknown skill: {logical_name}")
        # Stubbed response
        return {"skill_id": skill_id, "args": args, "status": "stubbed"}
