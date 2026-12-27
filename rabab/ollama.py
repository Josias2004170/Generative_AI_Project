"""Client Ollama local pour « LLM seul » : aucune donnée ne quitte la machine.

    python main.py --llm rabab.ollama:complete --llm-scenarios 5

Variables d'environnement : OLLAMA_MODEL (défaut llama3.2:3b), OLLAMA_URL.
Chaque réponse est mise en cache : un calcul interrompu reprend où il s'était arrêté.
"""

import json
import os
import urllib.error
import urllib.request

from .llm_only import SCHEMA, cached


def _ask(body: dict) -> dict:
    url = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    request = urllib.request.Request(
        f"{url}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=600) as r:
            data = json.load(r)
    except urllib.error.HTTPError as err:
        raise RuntimeError(f"Ollama : {err.read().decode(errors='replace')}") from err
    except urllib.error.URLError as err:
        raise RuntimeError(f"Ollama injoignable sur {url} : lancez l'application Ollama") from err
    return {"ok": True, "model": body["model"], "response": data["message"]["content"]}


def complete(prompt: str) -> str:
    return cached({
        "model": os.environ.get("OLLAMA_MODEL", "llama3.2:3b"),
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "format": SCHEMA,
        "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 500},
    }, _ask)
