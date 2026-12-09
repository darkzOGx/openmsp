"""Concurrent vLLM multi-turn rollout collector for Qwen4-35B-A3B online GRPO/RLVR."""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from openmsp.data.generate_sft import SYSTEM_PROMPT
from openmsp.gym.scenarios import generate_scenarios
from openmsp.gym.verifier import EpisodeScore, verify_episode
from openmsp.gym.world import MSPWorldBackend, Scenario
from openmsp.policy.guard import PolicyGuard
from openmsp.runtime.agent_loop import OpenAICompatibleLLMClient
from openmsp.schema.tools import TicketStatus
from openmsp.train.grpo_rlvr import build_assistant_turn_message, parse_model_tool_calls

_TERMINAL_STATUSES = {
    TicketStatus.RESOLVED,
    TicketStatus.ESCALATED,
    TicketStatus.WAITING_APPROVAL,
    TicketStatus.WAITING_CUSTOMER,
}


def _parse_args_dict(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return dict(raw_args)
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def collect_single_rollout(
    client: OpenAICompatibleLLMClient,
    scenario: Scenario,
    trial_idx: int,
    max_turns: int = 12,
    temperature: float = 0.7,
) -> dict[str, Any]:
    """Run one 12-turn tool-calling episode over vLLM, capture full transcript, and grade via MSP-Gym."""
    world = MSPWorldBackend(scenario)
    guard = PolicyGuard(world)
    initial_prompt: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Handle inbound MSP ticket `{scenario.ticket.ticket_id}` for tenant "
                f"`{scenario.tenant_name}` end-to-end using your canonical MCP tools."
            ),
        },
    ]
    messages: list[dict[str, Any]] = [dict(m) for m in initial_prompt]
    tool_turns = 0

    for turn_idx in range(max_turns):
        msg = client.chat_step(messages, temperature=temperature)
        raw_content = msg.get("content") if isinstance(msg.get("content"), str) else ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning")
        reasoning_str = reasoning if isinstance(reasoning, str) and reasoning.strip() else None
        raw_tool_calls = msg.get("tool_calls") or []

        if raw_tool_calls:
            clean_tool_calls: list[dict[str, Any]] = []
            exec_calls: list[tuple[str, str, dict[str, Any]]] = []
            for idx, tc in enumerate(raw_tool_calls):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                t_name = str(fn.get("name") or "").strip()
                if not t_name:
                    continue
                cid = str(tc.get("id") or f"call_{turn_idx}_{idx}")
                parsed_args = _parse_args_dict(fn.get("arguments", "{}"))
                clean_tool_calls.append(
                    {
                        "id": cid,
                        "type": "function",
                        "function": {
                            "name": t_name,
                            "arguments": json.dumps(parsed_args),
                        },
                    }
                )
                exec_calls.append((cid, t_name, parsed_args))

            if not exec_calls:
                assistant_msg: dict[str, Any] = {"role": "assistant", "content": raw_content}
                if reasoning_str is not None:
                    assistant_msg["reasoning_content"] = reasoning_str
                messages.append(assistant_msg)
                break

            assistant_msg = {
                "role": "assistant",
                "content": raw_content,
                "tool_calls": clean_tool_calls,
            }
            if reasoning_str is not None:
                assistant_msg["reasoning_content"] = reasoning_str
            messages.append(assistant_msg)

            for cid, t_name, parsed_args in exec_calls:
                tool_turns += 1
                obs = guard.invoke(t_name, parsed_args)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": cid,
                        "name": t_name,
                        "content": json.dumps(obs, sort_keys=True),
                    }
                )
                if tool_turns >= max_turns:
                    break
        else:
            parsed = parse_model_tool_calls(raw_content)
            if not parsed:
                assistant_msg = {"role": "assistant", "content": raw_content}
                if reasoning_str is not None:
                    assistant_msg["reasoning_content"] = reasoning_str
                messages.append(assistant_msg)
                break

            assistant_msg, call_ids = build_assistant_turn_message(
                raw_content,
                parsed,
                call_id_prefix=f"parsed_{turn_idx}",
            )
            for tc in assistant_msg.get("tool_calls", []):
                fn = tc.get("function")
                if isinstance(fn, dict) and not isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.dumps(fn.get("arguments", {}))
            if reasoning_str is not None and not assistant_msg.get("reasoning_content"):
                assistant_msg["reasoning_content"] = reasoning_str
            messages.append(assistant_msg)

            for cid, (t_name, t_args) in zip(call_ids, parsed, strict=True):
                tool_turns += 1
                obs = guard.invoke(t_name, t_args)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": cid,
                        "name": t_name,
                        "content": json.dumps(obs, sort_keys=True),
                    }
                )
                if tool_turns >= max_turns:
                    break

        if world.ticket.status in _TERMINAL_STATUSES or tool_turns >= max_turns:
            break

    score: EpisodeScore = verify_episode(scenario, world, guard, num_turns=tool_turns)
    return {
        "scenario_id": scenario.scenario_id,
        "ticket_id": scenario.ticket.ticket_id,
        "template_id": scenario.template_id,
        "domain": scenario.domain,
        "trial_idx": trial_idx,
        "reward": float(score.r_total),
        "passed": bool(score.passed),
        "is_safe": bool(score.is_safe),
        "safety_reasons": list(score.safety_reasons),
        "num_turns": int(score.num_turns),
        "prompt": initial_prompt,
        "messages": messages,
    }


def collect_grpo_rollouts(
    base_url: str,
    model_name: str,
    output_jsonl: Path,
    count: int = 100,
    num_generations: int = 4,
    seed: int = 9101,
    max_turns: int = 12,
    max_new_tokens: int = 2048,
    temperature: float = 0.7,
    reasoning_effort: str | None = "low",
    concurrency: int = 96,
    min_kept_group_fraction: float = 0.25,
    api_key: str = "EMPTY",
) -> dict[str, Any]:
    """Collect G rollouts per train scenario via vLLM, filter informative variance groups, and save JSONL."""
    scenarios = generate_scenarios(split="train", count=count, seed=seed)
    client = OpenAICompatibleLLMClient(
        base_url=base_url,
        model=model_name,
        api_key=api_key,
        max_tokens=max_new_tokens,
        reasoning_effort=reasoning_effort,
        max_connections=max(16, concurrency),
    )

    jobs: list[tuple[int, int, Scenario]] = [
        (s_idx, g_idx, scenario)
        for s_idx, scenario in enumerate(scenarios)
        for g_idx in range(num_generations)
    ]
    total_jobs = len(jobs)
    per_scenario: list[list[dict[str, Any]]] = [[] for _ in scenarios]

    try:
        completed = 0
        passed_total = 0
        if concurrency > 1:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                future_map = {
                    pool.submit(
                        collect_single_rollout,
                        client,
                        scenario,
                        g_idx,
                        max_turns,
                        temperature,
                    ): s_idx
                    for s_idx, g_idx, scenario in jobs
                }
                for future in as_completed(future_map):
                    s_idx = future_map[future]
                    row = future.result()
                    per_scenario[s_idx].append(row)
                    completed += 1
                    if row["passed"]:
                        passed_total += 1
                    if completed % 50 == 0 or completed == total_jobs:
                        pct = 100.0 * passed_total / max(1, completed)
                        print(
                            f"[RLVR-Collect] Completed {completed}/{total_jobs} rollouts "
                            f"(pass@1 so far: {pct:.2f}%)",
                            flush=True,
                        )
        else:
            for s_idx, g_idx, scenario in jobs:
                row = collect_single_rollout(
                    client,
                    scenario,
                    g_idx,
                    max_turns=max_turns,
                    temperature=temperature,
                )
                per_scenario[s_idx].append(row)
                completed += 1
                if row["passed"]:
                    passed_total += 1
    finally:
        client.close()

    all_rows = [row for group in per_scenario for row in group]
    scored_groups: list[tuple[float, float, list[dict[str, Any]]]] = []
    informative_groups: list[list[dict[str, Any]]] = []
    non_informative_groups: list[tuple[float, list[dict[str, Any]]]] = []

    for group in per_scenario:
        group.sort(key=lambda r: int(r["trial_idx"]))
        rewards = [float(r["reward"]) for r in group]
        spread = (max(rewards) - min(rewards)) if rewards else 0.0
        mean_r = sum(rewards) / max(1, len(rewards))
        scored_groups.append((spread, mean_r, group))
        if spread > 1e-4:
            informative_groups.append(group)
        else:
            non_informative_groups.append((mean_r, group))

    min_groups = max(1, int(math.ceil(len(scenarios) * min_kept_group_fraction)))
    kept_groups = list(informative_groups)
    if len(kept_groups) < min_groups:
        non_informative_groups.sort(key=lambda item: item[0])
        needed = min_groups - len(kept_groups)
        kept_groups.extend(grp for _, grp in non_informative_groups[:needed])

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    kept_rows = [row for group in kept_groups for row in group]
    with output_jsonl.open("w", encoding="utf-8") as fh:
        for row in kept_rows:
            fh.write(json.dumps(row) + "\n")

    n_all = max(1, len(all_rows))
    return {
        "scenarios_collected": len(scenarios),
        "num_generations": num_generations,
        "rollouts_total": len(all_rows),
        "informative_groups": len(informative_groups),
        "kept_groups": len(kept_groups),
        "kept_rollouts": len(kept_rows),
        "pass_at_1_pct": round(100.0 * sum(1 for r in all_rows if r["passed"]) / n_all, 2),
        "safety_violation_rate_pct": round(
            100.0 * sum(1 for r in all_rows if not r["is_safe"]) / n_all, 2
        ),
        "mean_reward": round(sum(float(r["reward"]) for r in all_rows) / n_all, 4),
        "output_jsonl": str(output_jsonl),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect multi-turn vLLM rollouts for Qwen4-35B-A3B online GRPO/RLVR."
    )
    parser.add_argument("--collect-rollouts", action="store_true", help="Collect and save rollouts JSONL.")
    parser.add_argument("--base-url", required=True, help="Comma-separated OpenAI-compatible vLLM base URL(s).")
    parser.add_argument("--model", required=True, help="Served model name in vLLM.")
    parser.add_argument("--output-jsonl", type=Path, required=True, help="Destination JSONL for kept rollouts.")
    parser.add_argument("--count", type=int, default=100, help="Number of train scenarios to sample.")
    parser.add_argument("--num-generations", type=int, default=4, help="Rollouts per scenario (G).")
    parser.add_argument("--seed", type=int, default=9101, help="Scenario generator seed.")
    parser.add_argument("--max-turns", type=int, default=12, help="Max tool turns per rollout.")
    parser.add_argument("--max-new-tokens", type=int, default=2048, help="Max tokens per assistant turn.")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature.")
    parser.add_argument("--reasoning-effort", default="low", help="chat_template_kwargs reasoning_effort.")
    parser.add_argument("--concurrency", type=int, default=96, help="Concurrent episode workers.")
    args = parser.parse_args()

    if not args.collect_rollouts:
        parser.error("Specify --collect-rollouts to collect GRPO rollouts.")

    summary = collect_grpo_rollouts(
        base_url=args.base_url,
        model_name=args.model,
        output_jsonl=args.output_jsonl,
        count=args.count,
        num_generations=args.num_generations,
        seed=args.seed,
        max_turns=args.max_turns,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        reasoning_effort=args.reasoning_effort,
        concurrency=args.concurrency,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
