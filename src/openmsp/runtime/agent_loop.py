"""Autonomous MSP helpdesk agent loop connecting local vLLM/Ollama + canonical MCP PolicyGuard."""

from __future__ import annotations

import json
import os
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
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.client = httpx.Client(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=timeout,
        )
        self.tools = export_tool_schemas("openai")

    def chat_step(self, messages: list[dict[str, Any]], temperature: float = 0.0) -> dict[str, Any]:
        resp = self.client.post(
            "/chat/completions",
            json={
                "model": self.model,
                "messages": messages,
                "tools": self.tools,
                "temperature": temperature,
            },
        )
        resp.raise_for_status()
        choice = resp.json()["choices"][0]["message"]
        return dict(choice)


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
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                res = guard.invoke(fn["name"], parsed_args)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", "call"),
                        "name": fn["name"],
                        "content": json.dumps(res, sort_keys=True),
                    }
                )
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
