import os

import requests
import yaml


class LLMClient:
    # pipeline ka baaki code sirf .generate() jaanta hai
    def __init__(self, cfg_path="config/model.yaml"):
        with open(cfg_path, encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        self.provider = self.cfg["provider"]

    def generate(self, prompt: str) -> str:
        if self.provider == "ollama":
            return self._ollama(prompt)
        raise ValueError(f"Unknown provider: {self.provider}")

    def _ollama(self, prompt):
        # local model, Ollama port 11434 pe chalta hai
        base_url = self.cfg.get("base_url", "http://localhost:11434")
        resp = requests.post(
            f"{base_url}/api/chat",
            json={
                "model": self.cfg["model_name"],
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"temperature": self.cfg["temperature"],
                            "num_ctx": self.cfg["num_ctx"],},
            },
            timeout=300,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]