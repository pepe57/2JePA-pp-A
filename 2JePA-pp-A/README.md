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
