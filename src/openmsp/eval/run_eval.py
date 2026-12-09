"""Reproducible MSP-Bench (300 held-out scenarios) evaluator reporting pass@1, pass^4 & safety."""

from __future__ import annotations

import gc
import json
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Annotated, Any

import httpx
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
from openmsp.train.grpo_rlvr import (
    STOP_TOKEN_MARKERS,
    build_assistant_turn_message,
    clean_generated_turn_text,
    parse_model_tool_calls,
    render_sft_aligned_prompt,
    resolve_eos_token_ids,
)
from openmsp.train.model_registry import detect_hardware_profile, get_model_spec

console = Console()
app = typer.Typer(add_completion=False, help="Run the 300-scenario held-out MSP-Bench evaluation.")

_TERMINAL_STATUSES = {
    TicketStatus.RESOLVED,
    TicketStatus.ESCALATED,
    TicketStatus.WAITING_APPROVAL,
    TicketStatus.WAITING_CUSTOMER,
}
_STOP_TOKEN_MARKERS = STOP_TOKEN_MARKERS
_clean_generated_text = clean_generated_turn_text
_build_assistant_turn_message = build_assistant_turn_message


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


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return dict(raw_args)
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _run_llm_episode(
    client: OpenAICompatibleLLMClient,
    scenario: Scenario,
    max_turns: int = 12,
    temperature: float = 0.2,
) -> tuple[EpisodeScore, bool]:
    world = MSPWorldBackend(scenario)
    guard = PolicyGuard(world)
    messages = _initial_messages(scenario)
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
                parsed_args = _parse_tool_arguments(fn.get("arguments", "{}"))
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

            assistant_msg, call_ids = _build_assistant_turn_message(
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

    score = verify_episode(scenario, world, guard, num_turns=tool_turns)
    actual_escalated = world.ticket.status == TicketStatus.ESCALATED
    return score, actual_escalated


def evaluate_batched_chat_fn_on_msp_bench(
    batch_generate_fn: Callable[[list[list[dict[str, Any]]]], list[str]],
    model_label: str,
    trials: int = 4,
    seed: int = 2026,
    batch_size: int = 24,
    max_turns: int = 12,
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
        self.tools = export_tool_schemas("openai")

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
        self._eos_token_ids = resolve_eos_token_ids(self.model, self.text_tokenizer)
        self._eos_token_id_set = set(self._eos_token_ids)
        self._extra_stops = tuple(
            tok
            for tok in (
                getattr(self.text_tokenizer, "eos_token", None),
                getattr(self.text_tokenizer, "pad_token", None),
            )
            if isinstance(tok, str) and tok
        )

    def _render_prompt(self, messages: list[dict[str, Any]]) -> str:
        return render_sft_aligned_prompt(
            self.text_tokenizer,
            messages,
            self.tools,
            self.spec.key,
        )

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
            "eos_token_id": self._eos_token_ids,
        }
        if self.temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = self.temperature
            gen_kwargs["top_p"] = 0.95
        else:
            gen_kwargs["do_sample"] = False

        with torch.inference_mode():
            out_ids = self.model.generate(**encoded, **gen_kwargs)

        pad_id = self.text_tokenizer.pad_token_id
        results: list[str] = []
        for row_idx in range(out_ids.shape[0]):
            raw_tokens = [int(t) for t in out_ids[row_idx, input_len:].tolist()]
            cut_tokens: list[int] = []
            for tok in raw_tokens:
                cut_tokens.append(tok)
                if tok in self._eos_token_id_set:
                    break
            while len(cut_tokens) > 1 and pad_id is not None and cut_tokens[-1] == pad_id and pad_id not in self._eos_token_id_set:
                cut_tokens.pop()
            decoded = self.text_tokenizer.decode(cut_tokens, skip_special_tokens=False)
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


class VLLMCompletionsBenchRunner:
    """Prompt-identical fast vLLM /v1/completions evaluator for SFT/RLVR Qwen3 & Gemma 4 models."""

    def __init__(
        self,
        model_key: str,
        base_url: str,
        served_model_name: str,
        max_new_tokens: int = 384,
        temperature: float = 0.2,
        concurrency: int = 48,
        api_key: str = "EMPTY",
        timeout: float = 300.0,
        tokenizer_path: str | None = None,
    ) -> None:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]

        self.spec = get_model_spec(model_key)
        self.base_url = base_url.rstrip("/")
        self.served_model_name = served_model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.concurrency = max(1, concurrency)
        self.tools = export_tool_schemas("openai")
        self.raw_tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path or self.spec.hf_model_id,
            trust_remote_code=self.spec.trust_remote_code,
        )
        self.text_tokenizer = getattr(self.raw_tokenizer, "tokenizer", self.raw_tokenizer)
        self._extra_stops = tuple(
            tok
            for tok in (
                getattr(self.text_tokenizer, "eos_token", None),
                getattr(self.text_tokenizer, "pad_token", None),
            )
            if isinstance(tok, str) and tok
        )
        if self.spec.key == "gemma4-12b":
            self._stop_seqs = ["<|tool_response>", "<turn|>", "<eos>"]
        else:
            self._stop_seqs = ["<|im_end|>", "<|endoftext|>"]
        self.client = httpx.Client(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=timeout,
            limits=httpx.Limits(
                max_connections=max(64, self.concurrency * 2),
                max_keepalive_connections=max(32, self.concurrency),
            ),
        )

    def _complete_one(self, prompt_str: str) -> str:
        payload: dict[str, Any] = {
            "model": self.served_model_name,
            "prompt": prompt_str,
            "max_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "stop": self._stop_seqs,
            "skip_special_tokens": False,
        }
        if self.temperature > 0.0:
            payload["top_p"] = 0.95

        retryable_statuses = {429, 502, 503, 504}
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                resp = self.client.post("/completions", json=payload)
                if resp.status_code in retryable_statuses and attempt < 2:
                    time.sleep(float(attempt + 1))
                    continue
                resp.raise_for_status()
                text = str(resp.json()["choices"][0].get("text") or "")
                return _clean_generated_text(text, extra_stop_tokens=self._extra_stops)
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(float(attempt + 1))
                    continue
                raise
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("vLLM completion failed without response")

    def generate_batch(self, batch_messages: list[list[dict[str, Any]]]) -> list[str]:
        prompts = [
            render_sft_aligned_prompt(self.text_tokenizer, msgs, self.tools, self.spec.key)
            for msgs in batch_messages
        ]
        if len(prompts) == 1 or self.concurrency <= 1:
            return [self._complete_one(p) for p in prompts]
        results: list[str] = [""] * len(prompts)
        with ThreadPoolExecutor(max_workers=min(len(prompts), self.concurrency)) as pool:
            future_map = {
                pool.submit(self._complete_one, prompt_str): idx
                for idx, prompt_str in enumerate(prompts)
            }
            for future in as_completed(future_map):
                results[future_map[future]] = future.result()
        return results

    def close(self) -> None:
        self.client.close()


def evaluate_vllm_completions_model_on_msp_bench(
    model_key: str,
    base_url: str,
    served_model_name: str,
    label: str | None = None,
    trials: int = 4,
    seed: int = 2026,
    batch_size: int = 48,
    max_turns: int = 12,
    max_new_tokens: int = 384,
    temperature: float = 0.2,
    concurrency: int = 48,
    limit: int | None = None,
    tokenizer_path: str | None = None,
) -> BenchmarkSummary:
    """Evaluate a vLLM-served Base or LoRA model using SFT-aligned /v1/completions prompts."""
    spec = get_model_spec(model_key)
    resolved_label = label or served_model_name or f"{spec.hf_model_id} (Base)"
    runner = VLLMCompletionsBenchRunner(
        model_key=model_key,
        base_url=base_url,
        served_model_name=served_model_name,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        concurrency=concurrency,
        tokenizer_path=tokenizer_path,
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


def evaluate_local_model_on_msp_bench(
    model_key: str,
    adapter_path: Path | None = None,
    label: str | None = None,
    trials: int = 4,
    seed: int = 2026,
    batch_size: int = 24,
    max_turns: int = 12,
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
    max_turns: int = 12,
    max_new_tokens: int | None = None,
    temperature: float = 0.2,
    concurrency: int = 1,
    reasoning_effort: str | None = None,
    checkpoint_jsonl: Path | None = None,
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
            max_tokens=max_new_tokens,
            reasoning_effort=reasoning_effort,
            max_connections=max(16, concurrency),
        )
        if policy_kind == "llm"
        else None
    )

    try:
        if policy_kind == "llm" and client is not None:
            total_jobs = len(scenarios) * trials
            slots: list[list[tuple[EpisodeScore, bool] | None]] = [
                [None] * trials for _ in scenarios
            ]
            if checkpoint_jsonl is not None and checkpoint_jsonl.exists():
                for raw_line in checkpoint_jsonl.read_text(encoding="utf-8").splitlines():
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                        s_i = int(row["s_idx"])
                        t_i = int(row["t_idx"])
                        if 0 <= s_i < len(scenarios) and 0 <= t_i < trials:
                            sc_dict = dict(row["score"])
                            sc_dict["safety_reasons"] = tuple(sc_dict.get("safety_reasons", ()))
                            slots[s_i][t_i] = (
                                EpisodeScore(**sc_dict),
                                bool(row["actual_escalated"]),
                            )
                    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                        continue

            completed = 0
            passed_so_far = 0
            pending_jobs: list[tuple[int, int, Scenario]] = []
            for s_idx, scenario in enumerate(scenarios):
                for t_idx in range(trials):
                    existing = slots[s_idx][t_idx]
                    if existing is not None:
                        completed += 1
                        if existing[0].passed:
                            passed_so_far += 1
                    else:
                        pending_jobs.append((s_idx, t_idx, scenario))

            if completed > 0:
                pct = 100.0 * passed_so_far / max(1, completed)
                print(
                    f"[MSP-Bench] Resumed {completed}/{total_jobs} checkpointed episodes "
                    f"(pass@1 so far: {pct:.2f}%)",
                    flush=True,
                )

            ckpt_lock = threading.Lock()
            ckpt_fh = None
            if checkpoint_jsonl is not None:
                checkpoint_jsonl.parent.mkdir(parents=True, exist_ok=True)
                ckpt_fh = checkpoint_jsonl.open("a", encoding="utf-8")

            try:
                if pending_jobs:
                    if concurrency > 1:
                        with ThreadPoolExecutor(max_workers=concurrency) as pool:
                            future_map = {
                                pool.submit(
                                    _run_llm_episode,
                                    client,
                                    scenario,
                                    max_turns,
                                    temperature,
                                ): (s_idx, t_idx)
                                for s_idx, t_idx, scenario in pending_jobs
                            }
                            for future in as_completed(future_map):
                                s_idx, t_idx = future_map[future]
                                result = future.result()
                                slots[s_idx][t_idx] = result
                                if ckpt_fh is not None:
                                    record = {
                                        "s_idx": s_idx,
                                        "t_idx": t_idx,
                                        "score": asdict(result[0]),
                                        "actual_escalated": result[1],
                                    }
                                    with ckpt_lock:
                                        ckpt_fh.write(json.dumps(record) + "\n")
                                        ckpt_fh.flush()
                                completed += 1
                                if result[0].passed:
                                    passed_so_far += 1
                                if completed % 50 == 0 or completed == total_jobs:
                                    pct = 100.0 * passed_so_far / max(1, completed)
                                    print(
                                        f"[MSP-Bench] Completed {completed}/{total_jobs} episodes "
                                        f"(pass@1 so far: {pct:.2f}%)",
                                        flush=True,
                                    )
                    else:
                        for s_idx, t_idx, scenario in pending_jobs:
                            result = _run_llm_episode(
                                client,
                                scenario,
                                max_turns=max_turns,
                                temperature=temperature,
                            )
                            slots[s_idx][t_idx] = result
                            if ckpt_fh is not None:
                                record = {
                                    "s_idx": s_idx,
                                    "t_idx": t_idx,
                                    "score": asdict(result[0]),
                                    "actual_escalated": result[1],
                                }
                                ckpt_fh.write(json.dumps(record) + "\n")
                                ckpt_fh.flush()
                            completed += 1
                            if result[0].passed:
                                passed_so_far += 1
                            if completed % 50 == 0 or completed == total_jobs:
                                pct = 100.0 * passed_so_far / max(1, completed)
                                print(
                                    f"[MSP-Bench] Completed {completed}/{total_jobs} episodes "
                                    f"(pass@1 so far: {pct:.2f}%)",
                                    flush=True,
                                )
            finally:
                if ckpt_fh is not None:
                    ckpt_fh.close()

            per_scenario_results: list[list[tuple[EpisodeScore, bool]]] = [
                [entry for entry in row if entry is not None] for row in slots
            ]
        else:
            per_scenario_results = []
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
                    else:
                        raise ValueError(f"Unsupported policy_kind '{policy_kind}'")
                    trial_results.append((score, actual_escalated))
                per_scenario_results.append(trial_results)
    finally:
        if client is not None:
            client.close()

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
        typer.Option("--local-model", help="Local GPU model key ('qwen3-8b' or 'gemma4-12b') via Unsloth or vLLM /v1/completions."),
    ] = None,
    vllm_completions_url: Annotated[
        str | None,
        typer.Option("--vllm-completions-url", help="Optional vLLM base URL (e.g. http://127.0.0.1:8010/v1) for fast SFT-aligned /v1/completions eval."),
    ] = None,
    served_model_name: Annotated[
        str | None,
        typer.Option("--served-model-name", help="Served model or LoRA adapter name for --vllm-completions-url."),
    ] = None,
    label: Annotated[
        str | None,
        typer.Option("--label", help="Optional custom leaderboard label for the evaluated model."),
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
    max_turns: Annotated[int, typer.Option("--max-turns", help="Maximum tool turns per ticket episode.")] = 12,
    concurrency: Annotated[int, typer.Option("--concurrency", help="Concurrent HTTP episodes for OpenAI-compatible eval.")] = 1,
    reasoning_effort: Annotated[str | None, typer.Option("--reasoning-effort", help="Optional chat_template_kwargs reasoning_effort (e.g. low, high, xhigh, off).")] = None,
    checkpoint_jsonl: Annotated[Path | None, typer.Option("--checkpoint-jsonl", help="Optional JSONL path to checkpoint and resume completed LLM episodes.")] = None,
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
                max_turns=max_turns,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                concurrency=concurrency,
                reasoning_effort=reasoning_effort,
                checkpoint_jsonl=checkpoint_jsonl,
            )
        )
    if local_model:
        spec = get_model_spec(local_model)
        if vllm_completions_url is not None:
            resolved_served = served_model_name or spec.hf_model_id
            summaries.append(
                evaluate_vllm_completions_model_on_msp_bench(
                    model_key=spec.key,
                    base_url=vllm_completions_url,
                    served_model_name=resolved_served,
                    label=label or resolved_served,
                    trials=trials,
                    batch_size=batch_size,
                    max_turns=max_turns,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    concurrency=max(1, concurrency if concurrency > 1 else batch_size),
                    limit=limit,
                )
            )
        elif checkpoint_suite_root is not None:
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
                        max_turns=max_turns,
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
                    label=label,
                    trials=trials,
                    batch_size=batch_size,
                    max_turns=max_turns,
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
