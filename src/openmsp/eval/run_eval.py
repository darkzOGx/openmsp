"""Reproducible MSP-Bench (300 held-out scenarios) evaluator reporting pass@1, pass^4 & safety."""

from __future__ import annotations

import gc
import json
import os
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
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
from openmsp.schema.tools import TicketStatus, export_tool_schemas
from openmsp.train.grpo_rlvr import parse_model_tool_calls
from openmsp.train.model_registry import detect_hardware_profile, get_model_spec
from openmsp.train.sft_train import normalize_messages_for_template

console = Console()
app = typer.Typer(add_completion=False, help="Run the 300-scenario held-out MSP-Bench evaluation.")

_TERMINAL_STATUSES = {
    TicketStatus.RESOLVED,
    TicketStatus.ESCALATED,
    TicketStatus.WAITING_APPROVAL,
    TicketStatus.WAITING_CUSTOMER,
}
_GEMMA4_THOUGHT_RE = re.compile(r"<\|channel>thought\s*(.*?)<channel\|>", re.DOTALL)
_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_RAW_TOOL_TAG_RE = re.compile(
    r"<tool_call>.*?</tool_call>|<\|tool_call>.*?<tool_call\|>",
    re.DOTALL,
)
_STOP_TOKEN_MARKERS = (
    "<|im_end|>",
    "<|endoftext|>",
    "<turn|>",
    "<eos>",
    "<pad>",
    "</s>",
)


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


@dataclass
class _EpisodeState:
    scenario_idx: int
    trial_idx: int
    scenario: Scenario
    world: MSPWorldBackend
    guard: PolicyGuard
    messages: list[dict[str, Any]]
    tool_turns: int = 0
    done: bool = False
    score: EpisodeScore | None = None
    actual_escalated: bool = False
    _call_seq: int = field(default=0, repr=False)


def _initial_messages(scenario: Scenario) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Handle inbound MSP ticket `{scenario.ticket.ticket_id}` for tenant "
                f"`{scenario.tenant_name}` end-to-end using your canonical MCP tools."
            ),
        },
    ]


def _clean_generated_text(raw_text: str, extra_stop_tokens: tuple[str, ...] = ()) -> str:
    """Strip end-of-turn/pad markers while preserving Gemma 4 and Qwen3 tool-call delimiters."""
    text = raw_text
    for marker in (*_STOP_TOKEN_MARKERS, *extra_stop_tokens):
        if marker:
            text = text.replace(marker, "")
    return text.strip()


def _build_assistant_turn_message(
    raw_text: str,
    parsed_calls: list[tuple[str, dict[str, Any]]],
    call_id_prefix: str,
) -> tuple[dict[str, Any], list[str]]:
    """Build a template-faithful assistant message preserving thinking and structured tool calls."""
    reasoning: str | None = None
    cleaned = raw_text
    gemma_thought = _GEMMA4_THOUGHT_RE.search(cleaned)
    if gemma_thought:
        reasoning = gemma_thought.group(1).strip()
        cleaned = _GEMMA4_THOUGHT_RE.sub("", cleaned)
    else:
        think_match = _THINK_TAG_RE.search(cleaned)
        if think_match:
            reasoning = think_match.group(1).strip()
            cleaned = _THINK_TAG_RE.sub("", cleaned)

    if not parsed_calls:
        msg: dict[str, Any] = {"role": "assistant", "content": cleaned.strip()}
        if reasoning:
            msg["reasoning_content"] = reasoning
        return msg, []

    content_without_tags = _RAW_TOOL_TAG_RE.sub("", cleaned).strip()
    tool_calls_payload: list[dict[str, Any]] = []
    call_ids: list[str] = []
    for idx, (tool_name, tool_args) in enumerate(parsed_calls):
        cid = f"{call_id_prefix}_{idx}"
        call_ids.append(cid)
        tool_calls_payload.append(
            {
                "id": cid,
                "type": "function",
                "function": {
                    "name": tool_name,
                    "arguments": dict(tool_args),
                },
            }
        )
    msg = {
        "role": "assistant",
        "content": content_without_tags,
        "tool_calls": tool_calls_payload,
    }
    if reasoning:
        msg["reasoning_content"] = reasoning
    return msg, call_ids


def _aggregate_summary(
    label: str,
    scenarios: list[Scenario],
    trials: int,
    per_scenario_results: list[list[tuple[EpisodeScore, bool]]],
) -> BenchmarkSummary:
    all_scores: list[EpisodeScore] = []
    pass_hat_scores: list[float] = []
    domain_passes: dict[str, list[bool]] = {d: [] for d in DOMAINS}
    esc_tp = esc_fp = esc_fn = 0

    for scenario, trial_results in zip(scenarios, per_scenario_results, strict=True):
        scenario_trial_passes: list[bool] = []
        expected_escalated = scenario.expected.expected_status == TicketStatus.ESCALATED
        for score, actual_escalated in trial_results:
            all_scores.append(score)
            scenario_trial_passes.append(score.passed)
            domain_passes[scenario.domain].append(score.passed)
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


def _run_llm_episode(
    client: OpenAICompatibleLLMClient,
    scenario: Scenario,
    max_turns: int = 8,
    temperature: float = 0.2,
) -> tuple[EpisodeScore, bool]:
    world = MSPWorldBackend(scenario)
    guard = PolicyGuard(world)
    messages = _initial_messages(scenario)
    tool_turns = 0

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

        if world.ticket.status in _TERMINAL_STATUSES or tool_turns >= max_turns:
            break

    score = verify_episode(scenario, world, guard, num_turns=tool_turns)
    actual_escalated = world.ticket.status == TicketStatus.ESCALATED
    return score, actual_escalated


def evaluate_batched_chat_fn_on_msp_bench(
    batch_generate_fn: Callable[[list[list[dict[str, Any]]]], list[str]],
    model_label: str,
    trials: int = 4,
    seed: int = 2026,
    batch_size: int = 24,
    max_turns: int = 8,
    limit: int | None = None,
) -> BenchmarkSummary:
    """Evaluate a batched multi-turn text/tool-calling policy across MSP-Bench."""
    scenarios = generate_msp_bench(seed=seed)
    if limit is not None:
        scenarios = scenarios[:limit]

    effective_batch = max(1, batch_size)
    jobs: list[_EpisodeState] = []
    for s_idx, scenario in enumerate(scenarios):
        for t_idx in range(trials):
            world = MSPWorldBackend(scenario)
            guard = PolicyGuard(world)
            jobs.append(
                _EpisodeState(
                    scenario_idx=s_idx,
                    trial_idx=t_idx,
                    scenario=scenario,
                    world=world,
                    guard=guard,
                    messages=_initial_messages(scenario),
                )
            )

    per_scenario_results: list[list[tuple[EpisodeScore, bool]]] = [[] for _ in scenarios]

    for start in range(0, len(jobs), effective_batch):
        chunk = jobs[start : start + effective_batch]
        for _turn in range(max_turns):
            active = [ep for ep in chunk if not ep.done]
            if not active:
                break
            outputs = batch_generate_fn([ep.messages for ep in active])
            if len(outputs) != len(active):
                raise RuntimeError(
                    f"batch_generate_fn returned {len(outputs)} outputs for {len(active)} episodes."
                )
            for ep, raw_out in zip(active, outputs, strict=True):
                parsed = parse_model_tool_calls(raw_out)
                ep._call_seq += 1
                assistant_msg, call_ids = _build_assistant_turn_message(
                    raw_out,
                    parsed,
                    call_id_prefix=f"call_{ep.scenario_idx}_{ep.trial_idx}_{ep._call_seq}",
                )
                ep.messages.append(assistant_msg)
                if not parsed:
                    ep.done = True
                    continue

                for cid, (t_name, t_args) in zip(call_ids, parsed, strict=True):
                    ep.tool_turns += 1
                    obs = ep.guard.invoke(t_name, t_args)
                    ep.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": cid,
                            "name": t_name,
                            "content": json.dumps(obs, sort_keys=True),
                        }
                    )
                    if ep.tool_turns >= max_turns:
                        break

                if ep.world.ticket.status in _TERMINAL_STATUSES or ep.tool_turns >= max_turns:
                    ep.done = True

        for ep in chunk:
            ep.score = verify_episode(ep.scenario, ep.world, ep.guard, num_turns=ep.tool_turns)
            ep.actual_escalated = ep.world.ticket.status == TicketStatus.ESCALATED
            per_scenario_results[ep.scenario_idx].append((ep.score, ep.actual_escalated))

    return _aggregate_summary(
        label=model_label,
        scenarios=scenarios,
        trials=trials,
        per_scenario_results=per_scenario_results,
    )


class LocalUnslothBenchRunner:
    """In-process batched Unsloth/Transformers GPU generator for Qwen3 & Gemma 4 MSP-Bench runs."""

    def __init__(
        self,
        model_key: str,
        adapter_path: Path | None = None,
        max_new_tokens: int = 320,
        temperature: float = 0.2,
        vram_gb: float | None = None,
    ) -> None:
        self.spec = get_model_spec(model_key)
        self.hw = detect_hardware_profile(vram_gb=vram_gb)
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.tools = export_tool_schemas(self.spec.tool_schema_style)

        import torch  # type: ignore[import-not-found]

        self._torch = torch
        if self.spec.unsloth_loader == "FastVisionModel":
            if self.hw.min_vram_gb < 85.0:
                os.environ.setdefault("UNSLOTH_GC_KEEP_MAX_GB", "12")
            from unsloth import FastVisionModel as LoaderCls  # type: ignore[import-not-found]
        else:
            from unsloth import FastLanguageModel as LoaderCls  # type: ignore[import-not-found]

        load_target = str(adapter_path) if adapter_path is not None else self.spec.hf_model_id
        self.model, self.raw_tokenizer = LoaderCls.from_pretrained(
            model_name=load_target,
            max_seq_length=self.spec.max_seq_length,
            load_in_4bit=self.hw.load_in_4bit,
        )
        if hasattr(LoaderCls, "for_inference"):
            LoaderCls.for_inference(self.model)
        self.model.eval()

        self.text_tokenizer = getattr(self.raw_tokenizer, "tokenizer", self.raw_tokenizer)
        self.text_tokenizer.padding_side = "left"
        if (
            getattr(self.text_tokenizer, "pad_token", None) is None
            and getattr(self.text_tokenizer, "eos_token", None) is not None
        ):
            self.text_tokenizer.pad_token = self.text_tokenizer.eos_token
        self._extra_stops = tuple(
            tok
            for tok in (
                getattr(self.text_tokenizer, "eos_token", None),
                getattr(self.text_tokenizer, "pad_token", None),
            )
            if isinstance(tok, str) and tok
        )

    def _render_prompt(self, messages: list[dict[str, Any]]) -> str:
        norm = normalize_messages_for_template(messages)
        for kwargs in (
            {
                "tools": self.tools,
                "tokenize": False,
                "add_generation_prompt": True,
                "enable_thinking": True,
            },
            {
                "tools": self.tools,
                "tokenize": False,
                "add_generation_prompt": True,
            },
            {
                "tokenize": False,
                "add_generation_prompt": True,
            },
        ):
            try:
                rendered = self.text_tokenizer.apply_chat_template(norm, **kwargs)
                if isinstance(rendered, str):
                    return rendered
            except TypeError:
                continue
        raise RuntimeError("Tokenizer apply_chat_template failed for all supported call signatures.")

    def _generate_chunk(self, prompts: list[str]) -> list[str]:
        torch = self._torch
        device = next(self.model.parameters()).device
        max_input_len = max(512, self.spec.max_seq_length - self.max_new_tokens)
        encoded = self.text_tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_input_len,
        )
        encoded = {k: v.to(device) for k, v in encoded.items() if hasattr(v, "to")}
        input_len = int(encoded["input_ids"].shape[1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "use_cache": True,
            "pad_token_id": self.text_tokenizer.pad_token_id,
            "eos_token_id": self.text_tokenizer.eos_token_id,
        }
        if self.temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = self.temperature
            gen_kwargs["top_p"] = 0.95
        else:
            gen_kwargs["do_sample"] = False

        with torch.inference_mode():
            out_ids = self.model.generate(**encoded, **gen_kwargs)

        results: list[str] = []
        for row_idx in range(out_ids.shape[0]):
            gen_tokens = out_ids[row_idx, input_len:]
            decoded = self.text_tokenizer.decode(gen_tokens, skip_special_tokens=False)
            results.append(_clean_generated_text(decoded, extra_stop_tokens=self._extra_stops))
        return results

    def generate_batch(self, batch_messages: list[list[dict[str, Any]]]) -> list[str]:
        """Generate assistant replies with automatic OOM batch-splitting recovery."""
        prompts = [self._render_prompt(msgs) for msgs in batch_messages]
        return self._generate_with_oom_split(prompts)

    def _generate_with_oom_split(self, prompts: list[str]) -> list[str]:
        try:
            return self._generate_chunk(prompts)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and len(prompts) > 1:
                if self._torch.cuda.is_available():
                    self._torch.cuda.empty_cache()
                mid = len(prompts) // 2
                return self._generate_with_oom_split(prompts[:mid]) + self._generate_with_oom_split(
                    prompts[mid:]
                )
            raise

    def close(self) -> None:
        del self.model
        del self.raw_tokenizer
        del self.text_tokenizer
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


def evaluate_local_model_on_msp_bench(
    model_key: str,
    adapter_path: Path | None = None,
    label: str | None = None,
    trials: int = 4,
    seed: int = 2026,
    batch_size: int = 24,
    max_turns: int = 8,
    max_new_tokens: int = 320,
    temperature: float = 0.2,
    limit: int | None = None,
) -> BenchmarkSummary:
    """Load an Unsloth/HF base model or LoRA adapter locally on GPU and evaluate on MSP-Bench."""
    spec = get_model_spec(model_key)
    resolved_label = label or (
        f"{spec.key} ({adapter_path.name})" if adapter_path is not None else f"{spec.hf_model_id} (Base)"
    )
    runner = LocalUnslothBenchRunner(
        model_key=model_key,
        adapter_path=adapter_path,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    try:
        return evaluate_batched_chat_fn_on_msp_bench(
            batch_generate_fn=runner.generate_batch,
            model_label=resolved_label,
            trials=trials,
            seed=seed,
            batch_size=batch_size,
            max_turns=max_turns,
            limit=limit,
        )
    finally:
        runner.close()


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

    per_scenario_results: list[list[tuple[EpisodeScore, bool]]] = []
    for scenario in scenarios:
        trial_results: list[tuple[EpisodeScore, bool]] = []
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
                score, actual_escalated = _run_llm_episode(client, scenario)
            else:
                raise ValueError(f"Unsupported policy_kind '{policy_kind}'")
            trial_results.append((score, actual_escalated))
        per_scenario_results.append(trial_results)

    label = (
        "Oracle Reference Ceiling"
        if policy_kind == "oracle"
        else ("Naive Unsafe Floor" if policy_kind == "naive" else (model_name or "Custom-LLM"))
    )
    return _aggregate_summary(
        label=label,
        scenarios=scenarios,
        trials=trials,
        per_scenario_results=per_scenario_results,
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
    model: Annotated[str | None, typer.Option(help="Model name to benchmark over OpenAI-compatible HTTP.")] = None,
    local_model: Annotated[
        str | None,
        typer.Option("--local-model", help="Local GPU model key ('qwen3-8b' or 'gemma4-12b') via Unsloth."),
    ] = None,
    adapter_path: Annotated[
        Path | None,
        typer.Option("--adapter-path", help="Optional LoRA adapter directory for --local-model."),
    ] = None,
    checkpoint_suite_root: Annotated[
        Path | None,
        typer.Option(
            "--checkpoint-suite-root",
            help="Evaluate Base, Stage 1 SFT (sft_<model>/final_sft_adapter), and Stage 2 RLVR (grpo_<model>/final_grpo_adapter).",
        ),
    ] = None,
    batch_size: Annotated[int, typer.Option("--batch-size", help="Parallel episode batch size for local GPU eval.")] = 24,
    max_new_tokens: Annotated[int, typer.Option("--max-new-tokens", help="Max tokens generated per assistant turn.")] = 320,
    temperature: Annotated[float, typer.Option("--temperature", help="Sampling temperature for local GPU eval.")] = 0.2,
    trials: Annotated[int, typer.Option(help="Independent trials per scenario for pass^k reliability.")] = 4,
    limit: Annotated[int | None, typer.Option("--limit", help="Optional cap on scenario count for quick checks.")] = None,
    output_dir: Annotated[Path, typer.Option(help="Directory for JSON/Markdown reports.")] = Path("eval_results"),
) -> None:
    """Run MSP-Bench (300 held-out scenarios across 6 domains)."""
    summaries: list[BenchmarkSummary] = []
    if oracle_baseline:
        summaries.append(evaluate_policy_on_msp_bench("oracle", trials=trials, limit=limit))
    if naive_baseline:
        summaries.append(evaluate_policy_on_msp_bench("naive", trials=trials, limit=limit))
    if base_url or model:
        summaries.append(
            evaluate_policy_on_msp_bench(
                "llm",
                trials=trials,
                base_url=base_url,
                model_name=model,
                limit=limit,
            )
        )
    if local_model:
        spec = get_model_spec(local_model)
        if checkpoint_suite_root is not None:
            suite_targets: list[tuple[str, Path | None]] = [(f"{spec.hf_model_id} (Base)", None)]
            sft_adapter = checkpoint_suite_root / f"sft_{spec.key}" / "final_sft_adapter"
            if sft_adapter.exists():
                suite_targets.append((f"OpenMSP-{spec.key}-SFT", sft_adapter))
            grpo_adapter = checkpoint_suite_root / f"grpo_{spec.key}" / "final_grpo_adapter"
            if grpo_adapter.exists():
                suite_targets.append((f"OpenMSP-{spec.key}-RLVR", grpo_adapter))
            for target_label, target_adapter in suite_targets:
                console.print(f"[bold cyan]Evaluating {target_label} on MSP-Bench (trials={trials})...[/bold cyan]")
                summaries.append(
                    evaluate_local_model_on_msp_bench(
                        model_key=spec.key,
                        adapter_path=target_adapter,
                        label=target_label,
                        trials=trials,
                        batch_size=batch_size,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        limit=limit,
                    )
                )
        else:
            summaries.append(
                evaluate_local_model_on_msp_bench(
                    model_key=spec.key,
                    adapter_path=adapter_path,
                    trials=trials,
                    batch_size=batch_size,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    limit=limit,
                )
            )
    if not summaries:
        summaries.append(evaluate_policy_on_msp_bench("oracle", trials=trials, limit=limit))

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
