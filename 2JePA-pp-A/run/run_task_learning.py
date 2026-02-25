# run/run_task_learning.py
from llm_backends.ollama_client import OllamaClient
from openclaw_integration.openclaw_client import OpenClawClient
from agents.reasoning_agent import ReasoningAgent
from agents.social_agent import SocialAgent
from agents.tool_orchestrator import ToolOrchestratorAgent

def main():
    ollama = OllamaClient(base_url="http://localhost:11434", model="claude-3-opus")
    oc = OpenClawClient({"read_repo":"github.read_repository","search_web":"web.search"})
    reasoner = ReasoningAgent("reasoner", {}, ollama)
    social = SocialAgent("social", ollama, db_path="data/social_events.db", dim=64)
    orchestrator = ToolOrchestratorAgent("orchestrator", {}, oc)

    obs = {"goal":"Analyse le repo et propose une nouvelle skill"}
    plan = reasoner.step(obs).get("plan", {"steps":[]})
    plan_adj = social.step(plan)
    results = orchestrator.step(plan_adj)
    logs = []
    for r in results["results"]:
        logs.append({
            "skill": r["skill"],
            "outcome": "success" if r["result"].get("status") == "stubbed" else "partial",
            "text": f"Executed {r['skill']} with args {r['result'].get('args')}",
            "latency": 0.1
        })
    for ev in logs:
        social.ingest_event(ev)
    print("Done. Results:", results)

if __name__ == "__main__":
    main()
