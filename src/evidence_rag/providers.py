"""LLM adapters. A provider is selected explicitly, never by the presence of a key."""
import ipaddress
import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _validate_url(base_url: str, local: bool) -> str:
    parsed = urlsplit(base_url)
    if not parsed.hostname or parsed.username or parsed.password or parsed.fragment or parsed.query:
        raise ValueError("provide a base URL without credentials, query, or fragment")
    if local:
        try:
            loopback = ipaddress.ip_address(parsed.hostname).is_loopback
        except ValueError:
            loopback = parsed.hostname == "localhost"
        if not loopback or parsed.scheme not in {"http", "https"}:
            raise ValueError("local mode only accepts loopback")
    elif parsed.scheme != "https":
        raise ValueError("online provider requires HTTPS")
    return base_url.rstrip("/")


class HTTPGenerator:
    """One OpenAI-compatible protocol, two explicit trust modes."""
    def __init__(self, *, base_url: str, model: str, local: bool, token_env: str = "", timeout: int = 45):
        if not model.strip() or timeout <= 0:
            raise ValueError("provide a model name and positive timeout")
        self.base_url = _validate_url(base_url, local)
        self.model = model
        self.local = local
        self.token_env = token_env
        self.timeout = timeout
        self.identity = f"{'local' if local else 'online'}:{model}"

    def generate(self, prompt: str) -> dict:
        return self._post("/chat/completions", {"model": self.model, "temperature": 0,
                          "messages": [{"role": "user", "content": prompt}]})

    def _post(self, path: str, payload: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        token = os.environ.get(self.token_env) if self.token_env else None
        if not self.local and not token:
            raise ValueError("online provider token is missing; set the selected environment variable")
        if token:
            headers["Authorization"] = "Bearer " + token
        req = Request(self.base_url + path, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                      headers=headers, method="POST")
        opener = build_opener(ProxyHandler({}), NoRedirect())
        try:
            with opener.open(req, timeout=self.timeout) as response:
                body = response.read(2 * 1024 * 1024 + 1)
        except HTTPError as exc:
            raise RuntimeError(f"model endpoint returned HTTP {exc.code}") from None
        except (URLError, TimeoutError, OSError):
            raise RuntimeError("model endpoint unavailable or timed out") from None
        if len(body) > 2 * 1024 * 1024:
            raise RuntimeError("provider response is too large")
        try:
            wire = json.loads(body)
            content = wire["choices"][0]["message"]["content"]
            answer = json.loads(content)
            if not isinstance(answer, dict):
                raise TypeError
            return answer
        except (ValueError, TypeError, KeyError, IndexError):
            raise RuntimeError("model response must contain a JSON object") from None


def get_generator(mode: str, base_url: str | None, model: str | None, token_env: str | None,
                  enable_online: bool) -> HTTPGenerator | None:
    if mode == "demo":
        return None
    if mode == "local":
        return HTTPGenerator(base_url=base_url or "http://127.0.0.1:11434/v1", local=True,
                             model=model or "", token_env=token_env or "")
    if mode != "online":
        raise ValueError("unknown generation mode")
    if not enable_online:
        raise ValueError("online mode sends retrieved excerpts to the selected model; pass --enable-online")
    if not base_url:
        raise ValueError("provide an explicit online base URL")
    return HTTPGenerator(base_url=base_url, local=False, model=model or "",
                         token_env=token_env or "RAG_API_TOKEN")
