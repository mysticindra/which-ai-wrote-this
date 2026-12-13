"""Run generate_gemini.main() against a fake client: one transient 429,
then normal answers, then a daily-quota 429."""
import os, sys, types as pytypes
sys.path.insert(0, "src")
from google import genai

class FakeErr(Exception):
    def __init__(self, code, msg): super().__init__(msg); self.code = code

calls = {"n": 0}
class FakeModels:
    def generate_content(self, model, contents, config):
        calls["n"] += 1
        if calls["n"] == 2: raise FakeErr(429, "Resource exhausted, retry")
        if calls["n"] == 7: raise FakeErr(429, "Quota exceeded for GenerateRequestsPerDayPerProjectPerModel")
        usage = pytypes.SimpleNamespace(candidates_token_count=42, thoughts_token_count=10)
        cand = pytypes.SimpleNamespace(finish_reason="STOP")
        return pytypes.SimpleNamespace(text=f" answer {calls['n']} ", candidates=[cand], usage_metadata=usage, model_version="fake-001")
class FakeClient:
    def __init__(self, api_key): self.models = FakeModels()
genai.Client = FakeClient

import generate_gemini, time
time.sleep = lambda s: None
os.environ["GEMINI_API_KEY"] = "x"
sys.argv = ["x", "--model", "fake-flash", "--prompts", "/tmp/t1/prompts.jsonl", "--out-dir", "/tmp/t1/closed", "--core-only", "--split", "test", "--limit", "8", "--rpm", "600"]
generate_gemini.main()
