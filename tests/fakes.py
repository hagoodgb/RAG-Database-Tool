"""Test doubles shared across test files."""

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Optional

import httpx

_REAL_ASYNC_CLIENT = httpx.AsyncClient  # captured once, so several FakeLLMs in one test don't stack


class FakeEmbedding:
    """Deterministic bag-of-words hashing embedder: similar words -> similar vectors."""

    DIM = 64
    fail = False

    def __call__(self, input):
        if FakeEmbedding.fail:
            raise RuntimeError("embedding service exploded")
        out = []
        for text in input:
            vec = [0.0] * self.DIM
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.DIM] += 1.0
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            out.append([v / norm for v in vec])
        return out


@dataclass
class Reply:
    """One scripted LLM reply, with the `usage` block a provider would attach."""

    text: str
    usage: Optional[dict] = None
    finish: str = "stop"


class FakeLLM:
    """
    Plays back replies in order, for both the non-streaming SQL call and the streamed
    answer. A reply may be a string, a (message, finish_reason) tuple, a Reply, a
    ready-made httpx.Response, or an Exception instance (raised instead).
    """

    def __init__(self, monkeypatch, *replies):
        self.replies = list(replies)
        self.requests: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content)
            self.requests.append(payload)
            reply = self.replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            if isinstance(reply, httpx.Response):
                return reply
            if isinstance(reply, Reply):
                text, finish, usage = reply.text, reply.finish, reply.usage
            else:
                message, finish = reply if isinstance(reply, tuple) else (reply, "stop")
                usage = None
                text = message
            if payload.get("stream"):
                return _sse_response(text, usage)
            message = text if isinstance(text, dict) else {"content": text}
            body = {"choices": [{"message": message, "finish_reason": finish}]}
            if usage is not None:
                body["usage"] = usage
            return httpx.Response(200, json=body)

        monkeypatch.setattr(
            httpx, "AsyncClient",
            lambda **kw: _REAL_ASYNC_CLIENT(transport=httpx.MockTransport(handler), **kw),
        )


def _sse_response(text, usage) -> httpx.Response:
    """An OpenAI-style event stream: word chunks, then (optionally) a usage-only chunk."""
    words = str(text).split(" ")
    lines = []
    for i, word in enumerate(words):
        piece = word if i == 0 else " " + word
        lines.append("data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}))
    if usage is not None:
        lines.append("data: " + json.dumps({"choices": [], "usage": usage}))
    lines.append("data: [DONE]")
    return httpx.Response(200, content=("\n\n".join(lines) + "\n\n").encode())
