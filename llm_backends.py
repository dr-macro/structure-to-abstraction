"""Pluggable LLM backends for the Vester pipeline.

`vester_core.llm_json` expects an OpenAI-style client:

    client.chat.completions.create(model=, messages=, response_format=)
      -> resp.choices[0].message.content   (a JSON string)

`ClaudeClient` below is a thin shim that satisfies exactly that interface but
routes to the Anthropic Messages API, so you can do:

    import llm_backends as lb, vester_core as vc
    core = vc.build_core_ontology(headlines, client=lb.ClaudeClient(),
                                  model="claude-sonnet-5")

with no changes to vester_core. Embeddings have no Anthropic equivalent, so the
shim transparently delegates `.embeddings` to OpenAI (a neutral third-party
embedder — exactly what you want for cross-model comparison anyway).

Requires ANTHROPIC_API_KEY in the environment (or an `ant auth login` profile).
"""
from __future__ import annotations


import types
from typing import Optional

_JSON_NUDGE = ("\n\nReturn ONLY a single valid JSON object. No prose, no "
               "explanation, no markdown fences.")


class _Msg:
    def __init__(self, content: str):
        self.content = content


class _Choice:
    def __init__(self, content: str):
        self.message = _Msg(content)


class _Resp:
    def __init__(self, content: str):
        self.choices = [_Choice(content)]


class _ChatCompletions:
    def __init__(self, anthropic_client, max_tokens: int, effort: Optional[str]):
        self._c = anthropic_client
        self._max_tokens = max_tokens
        self._effort = effort

    def create(self, *, model, messages, response_format=None, **_ignored):
        # split OpenAI-style messages into an Anthropic system string + turns
        system_parts = [m["content"] for m in messages if m.get("role") == "system"]
        turns = [{"role": m["role"], "content": m["content"]}
                 for m in messages if m.get("role") in ("user", "assistant")]
        system = ("\n\n".join(system_parts)).strip() + _JSON_NUDGE

        kwargs = dict(model=model, max_tokens=self._max_tokens,
                      system=system, messages=turns)
        if self._effort:
            kwargs["output_config"] = {"effort": self._effort}
        # stream so large max_tokens don't trip the SDK's non-stream timeout guard
        with self._c.messages.stream(**kwargs) as stream:
            msg = stream.get_final_message()
        text = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")
        return _Resp(text)


class ClaudeClient:
    """OpenAI-client-shaped wrapper over the Anthropic Messages API.

    Parameters
    ----------
    max_tokens : output cap per call (thinking + text share it; 16k is plenty for
        the Vester JSON payloads).
    effort : optional "low"|"medium"|"high"|"xhigh"|"max" (Anthropic output_config).
        Leave None for the API default (high).
    embed_with_openai : if True (default), `.embeddings` delegates to OpenAI so
        `vester_core.embed_texts` keeps working with a neutral embedder.
    """

    def __init__(self, api_key: Optional[str] = None, *, max_tokens: int = 16000,
                 effort: Optional[str] = None, embed_with_openai: bool = True):
        import anthropic
        from pathlib import Path
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parent / ".env")  # pick up ANTHROPIC_API_KEY
        self._c = anthropic.Anthropic(api_key=api_key)  # reads ANTHROPIC_API_KEY
        self.chat = types.SimpleNamespace(
            completions=_ChatCompletions(self._c, max_tokens, effort))
        self._embed = None
        if embed_with_openai:
            from openai import OpenAI
            self._embed = OpenAI().embeddings

    @property
    def embeddings(self):
        if self._embed is None:
            raise RuntimeError("Anthropic has no embeddings endpoint; construct "
                               "ClaudeClient(embed_with_openai=True).")
        return self._embed
