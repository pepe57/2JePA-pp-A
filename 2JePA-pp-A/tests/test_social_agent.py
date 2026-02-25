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

    # ----
