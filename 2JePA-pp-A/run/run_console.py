# run/run_console.py
from openclaw_integration.openclaw_client import OpenClawClient
from agents.tool_orchestrator import ToolOrchestratorAgent

def main():
    skill_registry = {
        "read_repo": "github.read_repository",
        "search_web": "web.search",
    }
    oc = OpenClawClient(skill_registry)
    orchestrator = ToolOrchestratorAgent("orchestrator", {}, oc)
    plan = {
        "steps": [
            {"skill": "read_repo", "args": {"url": "https://github.com/VoltAgent/awesome-openclaw-skills"}},
            {"skill": "search_web", "args": {"query": "OpenClaw tutorial"}},
        ]
    }
    print(orchestrator.step(plan))

if __name__ == "__main__":
    main()
