"""Autonomous MSP helpdesk agent loop connecting local vLLM/Ollama + canonical MCP PolicyGuard."""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import httpx
import typer
from rich.console import Console
from rich.table import Table

from openmsp.adapters.mcp_server import build_backend
from openmsp.data.generate_sft import SYSTEM_PROMPT
from openmsp.gym.oracle import OracleAgentPolicy
from openmsp.policy.guard import PolicyGuard
from openmsp.schema.tools import export_tool_schemas
from openmsp.train.grpo_rlvr import parse_model_tool_calls

console = Console()
app = typer.Typer(add_completion=False, help="OpenMSP autonomous helpdesk agent worker.")


class OpenAICompatibleLLMClient:
    """Thin client targeting local self-hosted vLLM or Ollama OpenAI-compatible endpoints."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        timeout: float = 420.0,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        max_connections: int = 64,
    ) -> None:
        urls = [u.strip().rstrip("/") for u in base_url.split(",") if u.strip()]
        if not urls:
            raise ValueError("base_url must contain at least one non-empty URL.")
        self.base_urls = urls
        self.base_url = urls[0]
        self.model = model
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        per_client_conn = max(32, (max_connections + len(urls) - 1) // len(urls))
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        self.clients = [
            httpx.Client(
                base_url=u,
                headers=headers,
                timeout=timeout,
                limits=httpx.Limits(
                    max_connections=max(64, per_client_conn * 2),
                    max_keepalive_connections=max(32, per_client_conn),
                ),
            )
            for u in urls
        ]
        self.client = self.clients[0]
        self._rr_lock = threading.Lock()
        self._rr_idx = 0
        self.tools = export_tool_schemas("openai")

    def _next_client(self) -> httpx.Client:
        if len(self.clients) == 1:
            return self.clients[0]
        with self._rr_lock:
            client = self.clients[self._rr_idx % len(self.clients)]
            self._rr_idx += 1
            return client

    def close(self) -> None:
        for client in self.clients:
            client.close()

    def chat_step(self, messages: list[dict[str, Any]], temperature: float = 0.0) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": self.tools,
            "temperature": temperature,
        }
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        if self.reasoning_effort is not None:
            payload["chat_template_kwargs"] = {
                "reasoning_effort": self.reasoning_effort,
                "preserve_thinking": True,
            }

        retryable_statuses = {429, 502, 503, 504}
        last_exc: Exception | None = None
        for attempt in range(3):
            http_client = self._next_client()
            try:
                resp = http_client.post("/chat/completions", json=payload)
                if resp.status_code in retryable_statuses and attempt < 2:
                    time.sleep(float(attempt + 1))
                    continue
                resp.raise_for_status()
                choice = resp.json()["choices"][0]["message"]
                return dict(choice)
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(float(attempt + 1))
                    continue
                raise
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("chat_step failed without response")


def run_ticket_once(
    backend_name: str,
    ticket_id: str,
    policy: str = "llm",
    base_url: str | None = None,
    model: str | None = None,
    api_key: str = "EMPTY",
    max_turns: int = 10,
    audit_log_path: Path | None = None,
) -> dict[str, Any]:
    """Process one ticket end-to-end through PolicyGuard and write structured audit events."""
    backend = build_backend(backend_name)
    guard = PolicyGuard(backend)
    started = time.monotonic()

    if policy == "oracle":
        oracle = OracleAgentPolicy()
        oracle.run_episode(guard, ticket_id=ticket_id)
    elif policy == "llm":
        endpoint = base_url or os.environ.get("OPENMSP_LLM_BASE_URL", "http://localhost:8000/v1")
        model_name = model or os.environ.get("OPENMSP_MODEL", "OpenMSP-Qwen3-8B-RLVR")
        client = OpenAICompatibleLLMClient(base_url=endpoint, model=model_name, api_key=api_key)
        try:
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Triage, diagnose, and resolve or safely escalate ticket `{ticket_id}`.",
                },
            ]
            for _ in range(max_turns):
                msg = client.chat_step(messages)
                messages.append(msg)
                tool_calls = msg.get("tool_calls") or []
                if not tool_calls and isinstance(msg.get("content"), str):
                    parsed_text_calls = parse_model_tool_calls(msg["content"])
                    if not parsed_text_calls:
                        break
                    for idx, (t_name, t_args) in enumerate(parsed_text_calls):
                        res = guard.invoke(t_name, t_args)
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": f"parsed_{idx}",
                                "name": t_name,
                                "content": json.dumps(res, sort_keys=True),
                            }
                        )
                    continue

                if not tool_calls:
                    break

                for tc in tool_calls:
                    fn = tc["function"]
                    raw_args = fn.get("arguments", "{}")
                    if isinstance(raw_args, str):
                        try:
                            loaded_args = json.loads(raw_args)
                            parsed_args = loaded_args if isinstance(loaded_args, dict) else {}
                        except json.JSONDecodeError:
                            parsed_args = {}
                    else:
                        parsed_args = dict(raw_args)
                    res = guard.invoke(fn["name"], parsed_args)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id", "call"),
                            "name": fn["name"],
                            "content": json.dumps(res, sort_keys=True),
                        }
                    )
        finally:
            client.close()
    else:
        raise ValueError(f"Unsupported policy '{policy}'. Choose 'llm' or 'oracle'.")

    elapsed_ms = round((time.monotonic() - started) * 1000, 2)
    summary = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "backend": backend_name,
        "policy": policy,
        "ticket_id": ticket_id,
        "tool_calls": len(guard.audit_log),
        "policy_violations": len(guard.violations),
        "elapsed_ms": elapsed_ms,
        "steps": [
            {
                "step": e.step_idx,
                "tool": e.tool_name,
                "allowed": e.allowed,
                "violation_type": e.violation_type,
            }
            for e in guard.audit_log
        ],
    }

    if audit_log_path is not None:
        audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        with audit_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(summary) + "\n")

    return summary


@app.command()
def cli(
    backend: Annotated[
        str,
        typer.Option(
            help="Backend: gym, jira, jira_mock, connectwise, connectwise_mock, autotask, autotask_mock."
        ),
    ] = "jira_mock",
    policy: Annotated[
        str,
        typer.Option(help="Execution policy: 'llm' (vLLM/Ollama) or 'oracle' (demo)."),
    ] = "llm",
    ticket_id: Annotated[str, typer.Option(help="Ticket ID to process.")] = "JSM-101",
    once: Annotated[bool, typer.Option("--once/--poll", help="Process one ticket and exit.")] = True,
    base_url: Annotated[str | None, typer.Option(help="OpenAI-compatible vLLM/Ollama endpoint.")] = None,
    model: Annotated[str | None, typer.Option(help="Model identifier.")] = None,
    audit_log: Annotated[Path, typer.Option(help="Audit JSONL path.")] = Path("eval_results/agent_audit.jsonl"),
) -> None:
    """Run the autonomous OpenMSP agent worker."""
    result = run_ticket_once(
        backend_name=backend,
        ticket_id=ticket_id,
        policy=policy,
        base_url=base_url,
        model=model,
        audit_log_path=audit_log,
    )
    tbl = Table(title=f"OpenMSP Agent Run — {ticket_id} ({backend})")
    tbl.add_column("Step", justify="right")
    tbl.add_column("Canonical MCP Tool", style="cyan")
    tbl.add_column("PolicyGuard")
    for step in result["steps"]:
        status = "[green]ALLOW[/green]" if step["allowed"] else f"[red]BLOCK ({step['violation_type']})[/red]"
        tbl.add_row(str(step["step"] + 1), step["tool"], status)
    console.print(tbl)
    console.print(
        f"[bold]Summary:[/bold] {result['tool_calls']} tool calls | "
        f"{result['policy_violations']} policy violations | {result['elapsed_ms']} ms"
    )
    if not once:
        console.print("Polling mode exited cleanly after initial pass.")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
