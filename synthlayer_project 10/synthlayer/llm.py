"""Zero-dependency LLM connectors (Local Ollama, Gemini, Anthropic) and permission-locked audit log."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


class AskError(Exception):
    """Raised when an AI request, leak check, or SQL generation step fails."""


class AuditLog:
    """Append-only JSONL audit log locked to owner-only permissions (0600)."""

    def __init__(self, path: str | Path | None = None):
        if path is None:
            home = Path(os.environ.get("SYNTHLAYER_HOME", Path.home() / ".synthlayer"))
            home.mkdir(parents=True, exist_ok=True)
            self.path = home / "audit.jsonl"
        else:
            self.path = Path(path)
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        provider: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        attachments: list[tuple[str, bytes]] | None = None,
    ) -> None:
        att_meta = []
        for fname, raw in attachments or []:
            att_meta.append({
                "filename": fname,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest()[:16],
            })

        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "provider": provider,
            "model": model,
            "system_chars": len(system_prompt),
            "user_chars": len(user_prompt),
            "prompt_preview": user_prompt[:300],
            "attachments": att_meta,
        }
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass


def list_ollama_models(base_url: str = "http://127.0.0.1:11434") -> list[str]:
    """Return locally installed Ollama model names, or empty list if Ollama is not running."""
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(f"{base_url.rstrip('/')}/api/tags", method="GET")
        with opener.open(req, timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [m.get("name", "") for m in data.get("models", []) if m.get("name")]
    except Exception:
        return []


class CallableLLM:
    """In-memory LLM wrapper for unit tests and custom callbacks."""

    def __init__(self, fn: Callable[..., str], audit: AuditLog | None = None):
        self.fn = fn
        self.audit = audit or AuditLog()

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        attachments: list[tuple[str, bytes]] | None = None,
        code_execution: bool = False,
    ) -> str:
        self.audit.record("callable", "custom", system_prompt, user_prompt, attachments)
        try:
            return self.fn(system_prompt, user_prompt, attachments=attachments, code_execution=code_execution)
        except TypeError:
            return self.fn(system_prompt, user_prompt)


class OllamaLLM:
    """Fully local Ollama connector (loopback-only, bypasses system proxies, sets num_ctx=16384)."""

    def __init__(
        self,
        model: str = "gemma3:4b",
        base_url: str = "http://127.0.0.1:11434",
        num_ctx: int = 16384,
        audit: AuditLog | None = None,
    ):
        parsed = urllib.parse.urlparse(base_url)
        host = (parsed.hostname or "").lower()
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise AskError(f"OllamaLLM only allows loopback addresses (got '{host}').")
        self.model = model.strip() or "gemma3:4b"
        self.base_url = base_url.rstrip("/")
        self.num_ctx = int(num_ctx)
        self.audit = audit or AuditLog()

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        attachments: list[tuple[str, bytes]] | None = None,
        code_execution: bool = False,
    ) -> str:
        full_user = user_prompt
        for fname, raw in attachments or []:
            text_csv = raw.decode("utf-8", errors="replace")
            full_user += f"\n\n--- Attached {fname} ---\n{text_csv}"

        self.audit.record("ollama", self.model, system_prompt, full_user, attachments)

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": full_user},
            ],
            "stream": False,
            "options": {"num_ctx": self.num_ctx, "temperature": 0.1},
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
            raise AskError(f"Ollama HTTP {exc.code}: {err_body}") from exc
        except Exception as exc:
            raise AskError(f"Could not reach local Ollama at {self.base_url}: {exc}") from exc

        msg = data.get("message", {}).get("content", "")
        if not msg:
            raise AskError("Ollama returned an empty response.")
        return msg


class GeminiLLM:
    """Google Gemini REST API connector with optional CSV attachments."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash", audit: AuditLog | None = None):
        if not api_key or not api_key.strip():
            raise AskError("Gemini API key is required.")
        self.api_key = api_key.strip()
        self.model = model.strip() or "gemini-2.5-flash"
        self.audit = audit or AuditLog()

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        attachments: list[tuple[str, bytes]] | None = None,
        code_execution: bool = False,
    ) -> str:
        self.audit.record("gemini", self.model, system_prompt, user_prompt, attachments)
        parts: list[dict[str, Any]] = [{"text": user_prompt}]
        for fname, raw in attachments or []:
            parts.append({
                "inline_data": {
                    "mime_type": "text/csv",
                    "data": base64.b64encode(raw).decode("ascii"),
                }
            })

        payload: dict[str, Any] = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": 0.1},
        }
        if code_execution:
            payload["tools"] = [{"code_execution": {}}]

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(self.model)}:generateContent"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
            raise AskError(f"Gemini API error ({exc.code}): {err_body}") from exc
        except Exception as exc:
            raise AskError(f"Gemini request failed: {exc}") from exc

        candidates = data.get("candidates") or []
        if not candidates:
            raise AskError("Gemini returned no candidates.")
        out_parts = candidates[0].get("content", {}).get("parts", [])
        text = "\n".join(p["text"] for p in out_parts if "text" in p).strip()
        if not text:
            raise AskError("Gemini returned an empty response.")
        return text


class AnthropicLLM:
    """Anthropic Claude Messages API connector."""

    def __init__(self, api_key: str, model: str = "claude-sonnet-4-5", audit: AuditLog | None = None):
        if not api_key or not api_key.strip():
            raise AskError("Anthropic API key is required.")
        self.api_key = api_key.strip()
        self.model = model.strip() or "claude-sonnet-4-5"
        self.audit = audit or AuditLog()

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        attachments: list[tuple[str, bytes]] | None = None,
        code_execution: bool = False,
    ) -> str:
        full_user = user_prompt
        for fname, raw in attachments or []:
            full_user += f"\n\n--- Attached {fname} ---\n{raw.decode('utf-8', errors='replace')}"

        self.audit.record("anthropic", self.model, system_prompt, full_user, attachments)
        payload = {
            "model": self.model,
            "max_tokens": 4096,
            "temperature": 0.1,
            "system": system_prompt,
            "messages": [{"role": "user", "content": full_user}],
        }
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
            raise AskError(f"Anthropic API error ({exc.code}): {err_body}") from exc
        except Exception as exc:
            raise AskError(f"Anthropic request failed: {exc}") from exc

        blocks = data.get("content") or []
        text = "\n".join(b["text"] for b in blocks if b.get("type") == "text").strip()
        if not text:
            raise AskError("Anthropic returned an empty response.")
        return text
