# create_2JePA_pp_A_zip.ps1
# Usage: Ouvrir PowerShell, se placer dans le dossier contenant ce script, puis:
#   powershell -ExecutionPolicy Bypass -File .\create_2JePA_pp_A_zip.ps1
# Le script crée le dossier 2JePA-pp-A, y écrit les fichiers, puis crée 2JePA-pp-A.zip sur le Bureau.

$ErrorActionPreference = "Stop"

# --- Destination
$desktop = [Environment]::GetFolderPath("Desktop")
$projectRoot = Join-Path $desktop "2JePA-pp-A"
$dataDir = Join-Path $projectRoot "data"

# Remove existing folder if present? (comment out if you prefer)
if (Test-Path $projectRoot) {
    Write-Host "Le dossier existe déjà. Suppression du dossier existant..."
    Remove-Item -Recurse -Force $projectRoot
}

# Create directories
$dirs = @(
    $projectRoot,
    (Join-Path $projectRoot "agents"),
    (Join-Path $projectRoot "llm_backends"),
    (Join-Path $projectRoot "openclaw_integration"),
    (Join-Path $projectRoot "tools"),
    (Join-Path $projectRoot "run"),
    (Join-Path $projectRoot "tests"),
    $dataDir
)
foreach ($d in $dirs) {
    New-Item -ItemType Directory -Path $d -Force | Out-Null
}

# Helper to write files
function Write-File($path, $content) {
    $dir = Split-Path $path -Parent
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    $content | Out-File -FilePath $path -Encoding UTF8 -Force
    Write-Host "Wrote $path"
}

# --- Files content (truncated lines kept exact as provided)
# agents/base_agent.py
Write-File (Join-Path $projectRoot "agents\base_agent.py") @'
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
'@

# agents/reasoning_agent.py
Write-File (Join-Path $projectRoot "agents\reasoning_agent.py") @'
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
'@

# agents/tool_orchestrator.py
Write-File (Join-Path $projectRoot "agents\tool_orchestrator.py") @'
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
'@

# agents/social_agent.py
Write-File (Join-Path $projectRoot "agents\social_agent.py") @'
# agents/social_agent.py
import sqlite3
import time
import json
import numpy as np
from typing import Any, Dict, List, Optional
from ..llm_backends.ollama_client import OllamaClient

class SocialAgent:
    def __init__(self, name: str, llm: OllamaClient, db_path: str = "data/social_events.db", dim: int = 64):
        self.name = name
        self.llm = llm
        self.db_path = db_path
        self.dim = dim
        self._ensure_db()
        self.culture_vector = self._load_culture_vector()  # zeros if none

    def _ensure_db(self):
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL,
                skill TEXT,
                outcome TEXT,
                user_rating REAL,
                latency REAL,
                text TEXT,
                embedding BLOB,
                reward REAL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        conn.commit()
        conn.close()

    def _save_embedding_blob(self, emb: List[float]) -> bytes:
        return json.dumps(emb).encode("utf-8")

    def _load_culture_vector(self) -> np.ndarray:
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT value FROM meta WHERE key = 'culture_vector'")
        row = cur.fetchone()
        conn.close()
        if row:
            arr = np.array(json.loads(row[0]), dtype=float)
            if arr.shape[0] == self.dim:
                return arr
            if arr.shape[0] > self.dim:
                return arr[:self.dim]
            pad = np.zeros(self.dim - arr.shape[0])
            return np.concatenate([arr, pad])
        return np.zeros(self.dim, dtype=float)

    def _persist_culture_vector(self):
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)", ("culture_vector", json.dumps(self.culture_vector.tolist())))
        conn.commit()
        conn.close()

    def ingest_event(self, event: Dict[str, Any]) -> None:
        text = event.get("text") or f"Skill {event.get('skill')} outcome {event.get('outcome')}"
        emb = self._embed_text(text)
        reward = self._compute_reward(event)
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO events(ts, skill, outcome, user_rating, latency, text, embedding, reward)
            VALUES(?,?,?,?,?,?,?,?)
        """, (time.time(), event.get("skill"), event.get("outcome"), event.get("user_feedback", {}).get("rating") if event.get("user_feedback") else None,
              event.get("latency", 0.0), text, self._save_embedding_blob(emb), reward))
        conn.commit()
        conn.close()
        self._update_culture_incremental(np.array(emb), reward)

    def _embed_text(self, text: str) -> List[float]:
        try:
            emb = self.llm.embed([text])[0]
            arr = np.array(emb, dtype=float)
            if arr.shape[0] >= self.dim:
                return arr[:self.dim].tolist()
            pad = np.zeros(self.dim - arr.shape[0], dtype=float)
            return np.concatenate([arr, pad]).tolist()
        except Exception:
            rng = np.random.RandomState(abs(hash(text)) % (2**32))
            return rng.normal(size=self.dim).tolist()

    def _compute_reward(self, ev: Dict[str, Any]) -> float:
        base = 0.0
        outcome = ev.get("outcome", "")
        if outcome == "success":
            base += 1.0
        elif outcome == "partial":
            base += 0.3
        elif outcome == "error":
            base -= 1.0
        rating = ev.get("user_feedback", {}).get("rating") if ev.get("user_feedback") else None
        if rating is not None:
            base += float(rating)
        latency = ev.get("latency", 0.0)
        base -= min(0.2, latency / 10.0)
        return base

    def _update_culture_incremental(self, emb: np.ndarray, reward: float, lr: float = 0.05):
        if reward == 0:
            return
        direction = emb / (np.linalg.norm(emb) + 1e-9)
        if reward < 0:
            direction = -direction
        self.culture_vector = (1 - lr) * self.culture_vector + lr * direction
        norm = np.linalg.norm(self.culture_vector)
        if norm > 0:
            self.culture_vector = self.culture_vector / norm
        self._persist_culture_vector()

    def skill_preference(self, skill_name: str, skill_meta_text: str) -> float:
        emb = np.array(self._embed_text(skill_meta_text))
        if np.linalg.norm(self.culture_vector) == 0 or np.linalg.norm(emb) == 0:
            return 0.5
        cos = float(np.dot(self.culture_vector, emb) / (np.linalg.norm(self.culture_vector) * np.linalg.norm(emb)))
        return (cos + 1) / 2

    def rank_skills(self, candidates: List[Dict[str, str]], k: int = 5) -> List[Dict[str, Any]]:
        scored = []
        for c in candidates:
            score = self.skill_preference(c["name"], c.get("meta", c["name"]))
            scored.append({"name": c["name"], "score": score})
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:k]
'@

# llm_backends/ollama_client.py
Write-File (Join-Path $projectRoot "llm_backends\ollama_client.py") @'
# llm_backends/ollama_client.py
import requests
import time
import json
from typing import Any, Dict, List, Optional

class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "claude-3-opus",
                 timeout: int = 60, max_retries: int = 3, backoff_factor: float = 0.5):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def _post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        attempt = 0
        while True:
            try:
                resp = requests.post(self._url(path), json=payload, timeout=self.timeout)
                resp.raise_for_status()
                return resp.json()
            except requests.RequestException as e:
                attempt += 1
                if attempt > self.max_retries:
                    raise
                sleep = self.backoff_factor * (2 ** (attempt - 1))
                time.sleep(sleep)

    def complete(self, prompt: str, temperature: float = 0.2, max_tokens: int = 1024,
                 stop: Optional[List[str]] = None) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if stop:
            payload["stop"] = stop
        data = self._post("/v1/completions", payload)
        if "choices" in data and len(data["choices"]) > 0:
            return data["choices"][0].get("text", "") or data["choices"][0].get("message", {}).get("content", "")
        return data.get("text", "")

    def stream_complete(self, prompt: str, temperature: float = 0.2, max_tokens: int = 1024):
        payload = {"model": self.model, "prompt": prompt, "temperature": temperature, "max_tokens": max_tokens, "stream": True}
        with requests.post(self._url("/v1/completions"), json=payload, stream=True, timeout=self.timeout) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                    text = chunk.get("choices", [{}])[0].get("delta", {}).get("content") or chunk.get("choices", [{}])[0].get("text")
                    if text:
                        yield text
                except Exception:
                    yield line

    def embed(self, texts: List[str]) -> List[List[float]]:
        payload = {"model": self.model, "input": texts, "task": "embeddings"}
        data = self._post("/v1/embeddings", payload)
        if "data" in data:
            return [item.get("embedding", []) for item in data["data"]]
        return data.get("embeddings", [])
'@

# openclaw_integration/openclaw_client.py
Write-File (Join-Path $projectRoot "openclaw_integration\openclaw_client.py") @'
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
'@

# tools/skill_vetter.py
Write-File (Join-Path $projectRoot "tools\skill_vetter.py") @'
# tools/skill_vetter.py
import argparse
import os
import re
import json
from typing import Dict

DANGEROUS_PATTERNS = [
    r"rm\s+-rf", r"curl\s+http", r"wget\s+http", r"ssh\s+", r"nc\s+", r"bash\s+-i", r"chmod\s+777"
]

def scan_file(path: str) -> Dict[str,Any]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    findings = []
    for p in DANGEROUS_PATTERNS:
        if re.search(p, text):
            findings.append({"pattern": p, "snippet": text[max(0, text.find(p)-40):text.find(p)+40]})
    return {"path": path, "findings": findings}

def vet_skill_folder(folder: str) -> Dict[str,Any]:
    report = {"folder": folder, "files": []}
    for root, _, files in os.walk(folder):
        for fn in files:
            if fn.endswith((".py", ".sh", ".md", ".yaml", ".yml")):
                path = os.path.join(root, fn)
                report["files"].append(scan_file(path))
    report["safe"] = all(len(f["findings"])==0 for f in report["files"])
    return report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", help="Path to skill folder to vet")
    parser.add_argument("--out", help="JSON output path", default="vet_report.json")
    args = parser.parse_args()
    report = vet_skill_folder(args.folder)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Vetting complete. Safe: {report['safe']}. Report saved to {args.out}")

if __name__ == "__main__":
    main()
'@

# run/run_console.py
Write-File (Join-Path $projectRoot "run\run_console.py") @'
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
'@

# run/run_task_learning.py
Write-File (Join-Path $projectRoot "run\run_task_learning.py") @'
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
'@

# tests/test_social_agent.py
Write-File (Join-Path $projectRoot "tests\test_social_agent.py") @'
# tests/test_social_agent.py
import os
import tempfile
from llm_backends.ollama_client import OllamaClient
from agents.social_agent import SocialAgent

def test_ingest_event_changes_culture_vector():
    tmpdb = tempfile.NamedTemporaryFile(delete=False).name
    client = OllamaClient(base_url="http://localhost:11434", model="claude-3-opus")
    sa = SocialAgent("test_social", client, db_path=tmpdb, dim=16)
    before = sa.culture_vector.copy()
    ev = {"skill":"read_repo","outcome":"success","text":"Read repo OK","latency":0.1}
    sa.ingest_event(ev)
    after = sa.culture_vector
    assert before.shape == after.shape
    assert not (before == after).all()
    os.remove(tmpdb)
'@

# requirements.txt
Write-File (Join-Path $projectRoot "requirements.txt") @'
requests>=2.28
numpy>=1.24
hnswlib
pytest
'@

# README.md
Write-File (Join-Path $projectRoot "README.md") @'
# 2JePA-pp-A

Prototype JEPA multimodal multi‑agents (squelette)

## Structure
- `agents/` : agents (reasoning, social, orchestrator)
- `llm_backends/` : client Ollama
- `openclaw_integration/` : client OpenClaw stub
- `tools/` : skill_vetter
- `run/` : scripts d'exécution
- `tests/` : tests unitaires
- `data/` : base SQLite (créée à la première exécution)

## Installation rapide (Windows 11)
1. Installer Python 3.10+.
2. Ouvrir PowerShell (ou Git Bash).
3. Créer un environnement virtuel:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
'@