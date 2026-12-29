"""Cached OpenAI chat helpers. Every response is stored under llm_cache/, keyed by
(model, system, user, tag), so finished stages re-run without new API calls.
"""
from __future__ import annotations


import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from dotenv import load_dotenv

load_dotenv(REPO / ".env")

from openai import OpenAI

CACHE = HERE / "llm_cache"; CACHE.mkdir(exist_ok=True)
client = OpenAI(api_key=__import__("os").getenv("OPENAI_API_KEY"))
READER_MODEL = "gpt-5-mini"


def chat(system: str, user: str, tag: str, max_tokens=8000) -> str:
    key = hashlib.sha256(json.dumps([READER_MODEL, system, user, tag]).encode()).hexdigest()[:32]
    p = CACHE / f"{key}.json"
    if p.exists():
        c = json.loads(p.read_text())["response"]
        if c.strip():
            return c
    kw = dict(model=READER_MODEL, messages=[{"role": "system", "content": system},
                                            {"role": "user", "content": user}],
              response_format={"type": "json_object"})
    try:
        r = client.chat.completions.create(**kw, temperature=0.1, max_tokens=max_tokens)
    except Exception:
        r = client.chat.completions.create(**kw, max_completion_tokens=max(max_tokens, 12000),
                                           reasoning_effort="low")
    txt = r.choices[0].message.content or ""
    if txt.strip():
        p.write_text(json.dumps({"response": txt}))
    return txt


def parse_json(raw: str) -> dict:
    m = re.search(r"\{[\s\S]+\}", raw)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


def chat_model(model, system, user, tag, max_tokens=2000):
    """chat() with an explicit model; same cache key layout as chat()."""
    key = hashlib.sha256(json.dumps([model, system, user, tag]).encode()).hexdigest()[:32]
    p = CACHE / f"{key}.json"
    if p.exists():
        c = json.loads(p.read_text())["response"]
        if c.strip():
            return c
    kw = dict(model=model, messages=[{"role": "system", "content": system},
                                     {"role": "user", "content": user}],
              response_format={"type": "json_object"})
    try:
        r = client.chat.completions.create(**kw, temperature=0.1, max_tokens=max_tokens)
    except Exception:   # reasoning models reject temperature/max_tokens
        r = client.chat.completions.create(**kw, max_completion_tokens=max(max_tokens, 12000),
                                           reasoning_effort="low")
    txt = r.choices[0].message.content or ""
    if txt.strip():
        p.write_text(json.dumps({"response": txt}))
    return txt
