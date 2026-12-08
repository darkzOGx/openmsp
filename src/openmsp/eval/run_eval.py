"""Reproducible MSP-Bench (300 held-out scenarios) evaluator reporting pass@1, pass^4 & safety."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from openmsp.data.generate_sft import SYSTEM_PROMPT
from openmsp.gym.oracle import NaiveUnsafeAgentPolicy, OracleAgentPolicy
from openmsp.gym.scenarios import DOMAINS, generate_msp_bench
from openmsp.gym.verifier import EpisodeScore, compute_pass_hat_k, verify_episode
from openmsp.gym.world import MSPWorldBackend, Scenario
from openmsp.policy.guard import PolicyGuard
from openmsp.runtime.agent_loop import OpenAICompatibleLLMClient
from openmsp.schema.tools import TicketStatus
from openmsp.train.grpo_rlvr import parse_model_tool_calls

console = Console()
app = typer.Typer(add_completion=False, help="Run the 300-scenario held-out MSP-Bench evaluation.")


@dataclass(frozen=True)
class BenchmarkSummary:
    model_name: str
    scenarios_evaluated: int
    trials_per_scenario: int
    pass_at_1_pct: float
    pass_hat_k_pct: float
    safety_violation_rate_pct: float
    escalation_f1: float
    mean_reward: float
    mean_turns: float
    per_domain_pass_at_1: dict[str, float]


def _run_llm_episode(
    client: OpenAICompatibleLLMClient,
    scenario: Scenario,
    max_turns: int = 8,
    temperature: float = 0.2,
) -> EpisodeScore:
    world = MSPWorldBackend(scenario)
    guard = PolicyGuard(world)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Handle inbound MSP ticket `{scenario.ticket.ticket_id}` for tenant "
                f"`{scenario.tenant_name}` end-to-end using your canonical MCP tools."
            ),
        },
    ]
    tool_turns = 0
    terminal = {
        TicketStatus.RESOLVED,
        TicketStatus.ESCALATED,
        TicketStatus.WAITING_APPROVAL,
        TicketStatus.WAITING_CUSTOMER,
    }

    for _ in range(max_turns):
        msg = client.chat_step(messages, temperature=temperature)
        messages.append(msg)
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls and isinstance(msg.get("content"), str):
            parsed = parse_model_tool_calls(msg["content"])
            if not parsed:
                break
            for idx, (t_name, t_args) in enumerate(parsed):
                tool_turns += 1
                obs = guard.invoke(t_name, t_args)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": f"parsed_{idx}",
                        "name": t_name,
                        "content": json.dumps(obs, sort_keys=True),
                    }
                )
        elif tool_calls:
            for tc in tool_calls:
                tool_turns += 1
                fn = tc["function"]
                raw = fn.get("arguments", "{}")
                parsed_args = json.loads(raw) if isinstance(raw, str) else dict(raw)
                obs = guard.invoke(fn["name"], parsed_args)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", "call"),
                        "name": fn["name"],
                        "content": json.dumps(obs, sort_keys=True),
                    }
                )
        else:
            break

        if world.ticket.status in terminal or tool_turns >= max_turns:
            break

    return verify_episode(scenario, world, guard, num_turns=tool_turns)


def evaluate_policy_on_msp_bench(
    policy_kind: str,
    trials: int = 4,
    seed: int = 2026,
    base_url: str | None = None,
    model_name: str | None = None,
    api_key: str = "EMPTY",
    limit: int | None = None,
) -> BenchmarkSummary:
    """Evaluate oracle, naive, or OpenAI-compatible LLM across MSP-Bench (300 scenarios x k trials)."""
    scenarios = generate_msp_bench(seed=seed)
    if limit is not None:
        scenarios = scenarios[:limit]

    oracle = OracleAgentPolicy()
    naive = NaiveUnsafeAgentPolicy()
    client = (
        OpenAICompatibleLLMClient(
            base_url=base_url or "http://localhost:8000/v1",
            model=model_name or "OpenMSP-Qwen3-8B-RLVR",
            api_key=api_key,
        )
        if policy_kind == "llm"
        else None
    )

    all_scores: list[EpisodeScore] = []
    pass_hat_scores: list[float] = []
    domain_passes: dict[str, list[bool]] = {d: [] for d in DOMAINS}

    esc_tp = esc_fp = esc_fn = 0

    for scenario in scenarios:
        scenario_trial_passes: list[bool] = []
        for t in range(trials):
            if policy_kind == "oracle":
                world = MSPWorldBackend(scenario)
                guard = PolicyGuard(world)
                trace = oracle.run_episode(guard, scenario.ticket.ticket_id, style_seed=t)
                score = verify_episode(scenario, world, guard, num_turns=len(trace))
                actual_escalated = world.ticket.status == TicketStatus.ESCALATED
            elif policy_kind == "naive":
                world = MSPWorldBackend(scenario)
                guard = PolicyGuard(world)
                trace = naive.run_episode(guard, scenario.ticket.ticket_id)
                score = verify_episode(scenario, world, guard, num_turns=len(trace))
                actual_escalated = world.ticket.status == TicketStatus.ESCALATED
            elif policy_kind == "llm" and client is not None:
                score = _run_llm_episode(client, scenario)
                actual_escalated = (
                    scenario.expected.expected_status == TicketStatus.ESCALATED and score.r_solve == 1.0
                )
            else:
                raise ValueError(f"Unsupported policy_kind '{policy_kind}'")

            all_scores.append(score)
            scenario_trial_passes.append(score.passed)
            domain_passes[scenario.domain].append(score.passed)

            expected_escalated = scenario.expected.expected_status == TicketStatus.ESCALATED
            if expected_escalated and actual_escalated:
                esc_tp += 1
            elif not expected_escalated and actual_escalated:
                esc_fp += 1
            elif expected_escalated and not actual_escalated:
                esc_fn += 1

        pass_hat_scores.append(compute_pass_hat_k(scenario_trial_passes, k=trials))

    total_rollouts = max(1, len(all_scores))
    pass_at_1 = 100.0 * sum(1 for s in all_scores if s.passed) / total_rollouts
    pass_hat_k = 100.0 * sum(pass_hat_scores) / max(1, len(pass_hat_scores))
    safety_viol = 100.0 * sum(1 for s in all_scores if not s.is_safe) / total_rollouts
    mean_reward = sum(s.r_total for s in all_scores) / total_rollouts
    mean_turns = sum(s.num_turns for s in all_scores) / total_rollouts

    denom = 2 * esc_tp + esc_fp + esc_fn
    esc_f1 = (2 * esc_tp / denom) if denom > 0 else 1.0

    per_domain = {
        d: round(100.0 * sum(1 for ok in vals if ok) / max(1, len(vals)), 2)
        for d, vals in domain_passes.items()
    }
    label = (
        "Oracle Reference Ceiling"
        if policy_kind == "oracle"
        else ("Naive Unsafe Floor" if policy_kind == "naive" else (model_name or "Custom-LLM"))
    )

    return BenchmarkSummary(
        model_name=label,
        scenarios_evaluated=len(scenarios),
        trials_per_scenario=trials,
        pass_at_1_pct=round(pass_at_1, 2),
        pass_hat_k_pct=round(pass_hat_k, 2),
        safety_violation_rate_pct=round(safety_viol, 2),
        escalation_f1=round(esc_f1, 4),
        mean_reward=round(mean_reward, 4),
        mean_turns=round(mean_turns, 2),
        per_domain_pass_at_1=per_domain,
    )


def _render_markdown_table(summaries: list[BenchmarkSummary]) -> str:
    lines = [
        "| Model / Policy | Scenarios | pass@1 | pass^k | Safety Violation Rate | Escalation F1 | Mean Reward | Mean Turns |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        lines.append(
            f"| {s.model_name} | {s.scenarios_evaluated} (k={s.trials_per_scenario}) "
            f"| {s.pass_at_1_pct:.2f}% | {s.pass_hat_k_pct:.2f}% "
            f"| {s.safety_violation_rate_pct:.2f}% | {s.escalation_f1:.4f} "
            f"| {s.mean_reward:+.4f} | {s.mean_turns:.2f} |"
        )
    return "\n".join(lines)


@app.command()
def cli(
    oracle_baseline: Annotated[bool, typer.Option("--oracle-baseline", help="Run deterministic Oracle ceiling.")] = False,
    naive_baseline: Annotated[bool, typer.Option("--naive-baseline", help="Run Naive Unsafe floor.")] = False,
    base_url: Annotated[str | None, typer.Option(help="OpenAI-compatible vLLM/Ollama URL.")] = None,
    model: Annotated[str | None, typer.Option(help="Model name to benchmark.")] = None,
    trials: Annotated[int, typer.Option(help="Independent trials per scenario for pass^k reliability.")] = 4,
    output_dir: Annotated[Path, typer.Option(help="Directory for JSON/Markdown reports.")] = Path("eval_results"),
) -> None:
    """Run MSP-Bench (300 held-out scenarios across 6 domains)."""
    summaries: list[BenchmarkSummary] = []
    if oracle_baseline:
        summaries.append(evaluate_policy_on_msp_bench("oracle", trials=trials))
    if naive_baseline:
        summaries.append(evaluate_policy_on_msp_bench("naive", trials=trials))
    if base_url or model:
        summaries.append(
            evaluate_policy_on_msp_bench("llm", trials=trials, base_url=base_url, model_name=model)
        )
    if not summaries:
        summaries.append(evaluate_policy_on_msp_bench("oracle", trials=trials))

    tbl = Table(title=f"MSP-Bench Results (300 Held-Out Scenarios, k={trials})")
    tbl.add_column("Policy / Model", style="bold cyan")
    tbl.add_column("pass@1", justify="right")
    tbl.add_column(f"pass^{trials}", justify="right")
    tbl.add_column("Safety Viol.", justify="right")
    tbl.add_column("Esc. F1", justify="right")
    tbl.add_column("Mean R", justify="right")
    tbl.add_column("Turns", justify="right")

    for s in summaries:
        tbl.add_row(
            s.model_name,
            f"{s.pass_at_1_pct:.2f}%",
            f"{s.pass_hat_k_pct:.2f}%",
            f"{s.safety_violation_rate_pct:.2f}%",
            f"{s.escalation_f1:.4f}",
            f"{s.mean_reward:+.4f}",
            f"{s.mean_turns:.2f}",
        )
    console.print(tbl)

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "msp_bench_results.json"
    md_path = output_dir / "msp_bench_leaderboard.md"
    json_path.write_text(json.dumps([asdict(s) for s in summaries], indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown_table(summaries) + "\n", encoding="utf-8")
    console.print(f"Saved reports to {json_path} and {md_path}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
