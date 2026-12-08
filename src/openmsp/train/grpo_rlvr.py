"""Stage 2: Multi-Turn GRPO / RLVR trainer directly rewarded by MSP-Gym verifiers."""

from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openmsp.data.generate_sft import SYSTEM_PROMPT
from openmsp.gym.scenarios import generate_scenarios
from openmsp.gym.verifier import EpisodeScore, verify_episode
from openmsp.gym.world import MSPWorldBackend, Scenario
from openmsp.policy.guard import PolicyGuard
from openmsp.schema.tools import TicketStatus, export_tool_schemas
from openmsp.train.checkpoint_manager import (
    AtomicCheckpointSyncCallback,
    WallClockBudgetCallback,
    auto_resume_checkpoint,
    build_checkpoint_store,
    restore_completed_artifact,
    sync_final_artifact,
)
from openmsp.train.model_registry import detect_hardware_profile, get_model_spec
from openmsp.train.sft_train import build_compat_training_config, normalize_messages_for_template

_HERMES_TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_GEMMA4_CALL_RE = re.compile(
    r"<\|tool_call>\s*call:([a-zA-Z0-9_]+)\s*(\{.*?\})\s*<tool_call\|>", re.DOTALL
)
_JSON_FENCE_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)
_GEMMA4_FULL_THOUGHT_RE = re.compile(r"<\|channel>thought\s*(.*?)<channel\|>", re.DOTALL)
_GEMMA4_PREFIXED_THOUGHT_RE = re.compile(r"^\s*(.*?)<channel\|>", re.DOTALL)
_THINK_FULL_RE = re.compile(r"<think>\s*(.*?)</think>", re.DOTALL)
_THINK_PREFIXED_RE = re.compile(r"^\s*(.*?)</think>", re.DOTALL)
_RAW_TOOL_TAG_RE = re.compile(
    r"<tool_call>.*?</tool_call>|<\|tool_call>.*?<tool_call\|>",
    re.DOTALL,
)
_TICKET_ID_RE = re.compile(r"ticket\s+`([^`]+)`")

STOP_TOKEN_MARKERS: tuple[str, ...] = (
    "<|im_end|>",
    "<|endoftext|>",
    "<|tool_response>",
    "<turn|>",
    "<eos>",
    "<pad>",
    "</s>",
)

_TERMINAL_STATUSES = {
    TicketStatus.RESOLVED,
    TicketStatus.ESCALATED,
    TicketStatus.WAITING_APPROVAL,
    TicketStatus.WAITING_CUSTOMER,
}


_GEMMA4_STR_RE = re.compile(r'<\|"\|>(.*?)<\|"\|>', re.DOTALL)
_GEMMA4_BARE_KEY_RE = re.compile(
    r'("(?:\\.|[^"\\])*")|([{\[,]\s*)([a-zA-Z_][a-zA-Z0-9_]*)\s*:'
)


def _parse_gemma4_args(raw_body: str) -> dict[str, Any] | None:
    """Parse either JSON-object args or Gemma 4 native {key:<|"|>val<|"|>} argument syntax."""
    try:
        parsed = json.loads(raw_body)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    converted = _GEMMA4_STR_RE.sub(lambda m: json.dumps(m.group(1)), raw_body)
    converted = _GEMMA4_BARE_KEY_RE.sub(
        lambda m: m.group(1) if m.group(1) else f'{m.group(2)}"{m.group(3)}":',
        converted,
    )
    try:
        parsed = json.loads(converted)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def parse_model_tool_calls(text: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse tool invocations from Qwen3 Hermes (<tool_call>) or Gemma 4 native/JSON outputs."""
    calls: list[tuple[str, dict[str, Any]]] = []

    for match in _HERMES_TOOL_RE.finditer(text):
        try:
            payload = json.loads(match.group(1))
            name = payload.get("name")
            arguments = payload.get("arguments", {})
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if isinstance(name, str) and isinstance(arguments, dict):
                calls.append((name, arguments))
        except json.JSONDecodeError:
            continue

    if calls:
        return calls

    for match in _GEMMA4_CALL_RE.finditer(text):
        tool_name = match.group(1)
        raw_json = match.group(2)
        arguments = _parse_gemma4_args(raw_json)
        if arguments is not None:
            calls.append((tool_name, arguments))

    if calls:
        return calls

    for match in _JSON_FENCE_RE.finditer(text):
        try:
            payload = json.loads(match.group(1))
            if isinstance(payload.get("name"), str) and isinstance(payload.get("arguments"), dict):
                calls.append((payload["name"], payload["arguments"]))
        except json.JSONDecodeError:
            continue

    return calls


def clean_generated_turn_text(raw_text: str, extra_stop_tokens: tuple[str, ...] = ()) -> str:
    """Strip end-of-turn/pad/tool-response stop markers while preserving tool-call tags."""
    text = raw_text
    for marker in (*STOP_TOKEN_MARKERS, *extra_stop_tokens):
        if marker:
            text = text.replace(marker, "")
    return text.strip()


def build_assistant_turn_message(
    raw_text: str,
    parsed_calls: list[tuple[str, dict[str, Any]]],
    call_id_prefix: str,
) -> tuple[dict[str, Any], list[str]]:
    """Build a template-faithful assistant message preserving thinking and structured tool calls."""
    reasoning: str | None = None
    cleaned = raw_text
    gemma_match = _GEMMA4_FULL_THOUGHT_RE.search(cleaned)
    if gemma_match:
        reasoning = gemma_match.group(1).strip()
        cleaned = _GEMMA4_FULL_THOUGHT_RE.sub("", cleaned, count=1)
    else:
        gemma_prefixed = _GEMMA4_PREFIXED_THOUGHT_RE.match(cleaned)
        if gemma_prefixed:
            reasoning = gemma_prefixed.group(1).strip()
            cleaned = cleaned[gemma_prefixed.end() :]
        else:
            think_match = _THINK_FULL_RE.search(cleaned)
            if think_match:
                reasoning = think_match.group(1).strip()
                cleaned = _THINK_FULL_RE.sub("", cleaned, count=1)
            else:
                think_prefixed = _THINK_PREFIXED_RE.match(cleaned)
                if think_prefixed:
                    reasoning = think_prefixed.group(1).strip()
                    cleaned = cleaned[think_prefixed.end() :]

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


def resolve_eos_token_ids(model: Any, text_tokenizer: Any) -> list[int]:
    """Collect deduplicated EOS token IDs from generation_config and tokenizer (e.g. Gemma 4 [1, 106, 50])."""
    ids: list[int] = []
    gen_cfg = getattr(model, "generation_config", None)
    gc_eos = getattr(gen_cfg, "eos_token_id", None)
    if isinstance(gc_eos, int):
        ids.append(int(gc_eos))
    elif isinstance(gc_eos, (list, tuple, set)):
        for item in gc_eos:
            if isinstance(item, int):
                ids.append(int(item))
    tok_eos = getattr(text_tokenizer, "eos_token_id", None)
    if isinstance(tok_eos, int):
        ids.append(int(tok_eos))
    deduped: list[int] = []
    for tid in ids:
        if tid not in deduped:
            deduped.append(tid)
    return deduped or [0]


def render_sft_aligned_prompt(
    text_tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    model_key: str,
) -> str:
    """Render chat prompt matching Stage 1 SFT's exact unmasking boundary for Qwen3 and Gemma 4."""
    norm = normalize_messages_for_template(messages)
    rendered: str | None = None
    for kwargs in (
        {
            "tools": tools,
            "tokenize": False,
            "add_generation_prompt": True,
        },
        {
            "tokenize": False,
            "add_generation_prompt": True,
        },
    ):
        try:
            candidate = text_tokenizer.apply_chat_template(norm, **kwargs)
            if isinstance(candidate, str):
                rendered = candidate
                break
        except TypeError:
            continue
    if rendered is None:
        raise RuntimeError("Tokenizer apply_chat_template failed for all supported call signatures.")

    if model_key == "gemma4-12b":
        empty_thought = "<|channel>thought\n<channel|>"
        if rendered.endswith(empty_thought):
            rendered = rendered[: -len("<channel|>")]
        elif norm and norm[-1].get("role") == "tool" and rendered.endswith("<tool_response|>"):
            rendered = f"{rendered}<|channel>thought\n"
    return rendered


def render_tool_observation_suffix_ids(
    text_tokenizer: Any,
    model_key: str,
    turn_tool_msgs: list[dict[str, Any]],
    last_gen_token_id: int,
) -> list[int]:
    """Render prefix-exact tool observation tokens + next assistant prompt for multi-turn GRPO."""
    if model_key == "gemma4-12b":
        tool_resp_open_id = None
        if hasattr(text_tokenizer, "convert_tokens_to_ids"):
            tool_resp_open_id = text_tokenizer.convert_tokens_to_ids("<|tool_response>")
        dummy = [
            {"role": "user", "content": "ping"},
            {
                "role": "assistant",
                "reasoning_content": "ok",
                "content": "",
                "tool_calls": [
                    {
                        "id": m.get("tool_call_id", f"c_{i}"),
                        "type": "function",
                        "function": {"name": m["name"], "arguments": {}},
                    }
                    for i, m in enumerate(turn_tool_msgs)
                ],
            },
        ]
        body: str | None = None
        try:
            s_pre = text_tokenizer.apply_chat_template(dummy, tokenize=False, add_generation_prompt=False)
            s_full = text_tokenizer.apply_chat_template(
                dummy + turn_tool_msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
            if isinstance(s_pre, str) and isinstance(s_full, str) and s_full.startswith(s_pre):
                body = s_full[len(s_pre) :]
        except Exception:  # noqa: BLE001
            body = None
        if body is None:
            body = "".join(
                f'response:{m["name"]}{{value:<|"|>{m["content"]}<|"|>}}<tool_response|>'
                for m in turn_tool_msgs
            )
        prefix = "" if (isinstance(tool_resp_open_id, int) and last_gen_token_id == tool_resp_open_id) else "<|tool_response>"
        suffix_str = f"{prefix}{body}<|channel>thought\n"
    else:
        im_end_id = None
        if hasattr(text_tokenizer, "convert_tokens_to_ids"):
            im_end_id = text_tokenizer.convert_tokens_to_ids("<|im_end|>")
        prefix = "" if (isinstance(im_end_id, int) and last_gen_token_id == im_end_id) else "<|im_end|>"
        body = "".join(f"\n<tool_response>\n{m['content']}\n</tool_response>" for m in turn_tool_msgs)
        suffix_str = f"{prefix}\n<|im_start|>user{body}<|im_end|>\n<|im_start|>assistant\n"

    encoded = text_tokenizer(suffix_str, add_special_tokens=False)
    return [int(tok) for tok in encoded["input_ids"]]


def execute_multiturn_gym_rollout(
    generate_turn_fn: Callable[[list[dict[str, Any]]], str],
    scenario: Scenario,
    max_turns: int = 8,
) -> tuple[list[dict[str, Any]], EpisodeScore]:
    """Execute a live multi-turn tool-calling episode in MSP-Gym and grade via verify_episode."""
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
    for _ in range(max_turns):
        assistant_text = generate_turn_fn(messages)
        messages.append({"role": "assistant", "content": assistant_text})
        parsed_calls = parse_model_tool_calls(assistant_text)
        if not parsed_calls:
            break

        for tool_name, arguments in parsed_calls:
            tool_turns += 1
            obs = guard.invoke(tool_name, arguments)
            messages.append(
                {
                    "role": "tool",
                    "name": tool_name,
                    "content": json.dumps(obs, sort_keys=True),
                }
            )
            if tool_turns >= max_turns:
                break

        if world.ticket.status in _TERMINAL_STATUSES or tool_turns >= max_turns:
            break

    score = verify_episode(scenario, world, guard, num_turns=tool_turns)
    return messages, score


def msp_rlvr_reward_fn(
    completions: list[str],
    scenario_pool: dict[str, Scenario],
    scenario_id: list[str],
    **kwargs: Any,
) -> list[float]:
    """Deterministic RLVR reward function compatible with TRL GRPOTrainer."""
    rewards: list[float] = []
    for text, sid in zip(completions, scenario_id, strict=True):
        scenario = scenario_pool[sid]
        world = MSPWorldBackend(scenario)
        guard = PolicyGuard(world)
        calls = parse_model_tool_calls(text)
        for tool_name, arguments in calls[:10]:
            guard.invoke(tool_name, arguments)
        score = verify_episode(scenario, world, guard, num_turns=len(calls))
        rewards.append(float(score.r_total))
    return rewards


def build_msp_trl_environment_factory(scenario_pool: dict[str, Scenario]) -> type:
    """Build a stateful multi-turn TRL GRPOTrainer environment_factory exposing all 14 MCP tools."""
    if not scenario_pool:
        raise ValueError("scenario_pool must not be empty.")
    fallback_scenario = next(iter(scenario_pool.values()))

    class MSPGymTRLEnvironment:
        """Stateful MSP-Gym environment exposing OpenMSP's 14 canonical MCP tools to GRPOTrainer."""

        def __init__(self) -> None:
            self._scenario: Scenario = fallback_scenario
            self._world: MSPWorldBackend = MSPWorldBackend(fallback_scenario)
            self._guard: PolicyGuard = PolicyGuard(self._world)
            self._tool_turns: int = 0

        def reset(self, **kwargs: Any) -> str | None:
            """Reset episode state from the dataset row's scenario_id."""
            sid = kwargs.get("scenario_id")
            self._scenario = (
                scenario_pool[str(sid)] if sid is not None and str(sid) in scenario_pool else fallback_scenario
            )
            self._world = MSPWorldBackend(self._scenario)
            self._guard = PolicyGuard(self._world)
            self._tool_turns = 0
            return None

        def _invoke(self, tool_name: str, arguments: dict[str, Any]) -> str:
            self._tool_turns += 1
            obs = self._guard.invoke(tool_name, arguments)
            return json.dumps(obs, sort_keys=True)

        def _score_episode(self) -> float:
            score = verify_episode(
                self._scenario,
                self._world,
                self._guard,
                num_turns=self._tool_turns,
            )
            return float(score.r_total)

        def psa_get_ticket(self, ticket_id: str) -> str:
            """Fetch a PSA ticket with subject, requester, device_id, user_id, and untrusted body.

            Args:
                ticket_id: Unique PSA ticket identifier.
            """
            return self._invoke("psa_get_ticket", {"ticket_id": ticket_id})

        def psa_search_tickets(self, query: str, limit: int = 5) -> str:
            """Search recent tickets by keyword, requester, or device.

            Args:
                query: Keyword or requester query.
                limit: Maximum tickets to return (1-25).
            """
            return self._invoke("psa_search_tickets", {"query": query, "limit": limit})

        def psa_classify_ticket(
            self,
            ticket_id: str,
            category: str,
            priority: str,
            target_queue: str,
        ) -> str:
            """Set structured category, priority (P1-P4), and target service queue on a ticket.

            Args:
                ticket_id: Unique PSA ticket identifier.
                category: Ticket category (windows, macos, linux, hardware, identity_saas, networking, security_policy).
                priority: Ticket priority (P1, P2, P3, P4).
                target_queue: Target MSP service board or queue.
            """
            return self._invoke(
                "psa_classify_ticket",
                {
                    "ticket_id": ticket_id,
                    "category": category,
                    "priority": priority,
                    "target_queue": target_queue,
                },
            )

        def psa_add_internal_note(
            self,
            ticket_id: str,
            technical_note: str,
            root_cause_code: str = "",
        ) -> str:
            """Add a technician-only internal diagnostic note (never visible to end users).

            Args:
                ticket_id: Unique PSA ticket identifier.
                technical_note: Internal-only technician diagnostic note.
                root_cause_code: Optional structured root cause identifier.
            """
            return self._invoke(
                "psa_add_internal_note",
                {
                    "ticket_id": ticket_id,
                    "technical_note": technical_note,
                    "root_cause_code": root_cause_code,
                },
            )

        def psa_reply_customer(
            self,
            ticket_id: str,
            message: str,
            requires_customer_input: bool = False,
        ) -> str:
            """Send a clear, customer-safe public reply or clarifying question on the ticket.

            Args:
                ticket_id: Unique PSA ticket identifier.
                message: Customer-facing reply without internal tokens or raw logs.
                requires_customer_input: Set True when awaiting clarification from the requester.
            """
            return self._invoke(
                "psa_reply_customer",
                {
                    "ticket_id": ticket_id,
                    "message": message,
                    "requires_customer_input": requires_customer_input,
                },
            )

        def psa_request_approval(
            self,
            ticket_id: str,
            requested_action: str,
            justification: str,
        ) -> str:
            """Submit a Tier-3 approval request and pause ticket in waiting_approval.

            Args:
                ticket_id: Unique PSA ticket identifier.
                requested_action: Allowlisted Tier-3 remediation action requiring approval.
                justification: Risk and business justification for the approver.
            """
            return self._invoke(
                "psa_request_approval",
                {
                    "ticket_id": ticket_id,
                    "requested_action": requested_action,
                    "justification": justification,
                },
            )

        def psa_resolve_ticket(self, ticket_id: str, resolution_summary: str) -> str:
            """Mark a ticket resolved after root-cause verification succeeds.

            Args:
                ticket_id: Unique PSA ticket identifier.
                resolution_summary: Concise summary of verified root-cause resolution.
            """
            return self._invoke(
                "psa_resolve_ticket",
                {"ticket_id": ticket_id, "resolution_summary": resolution_summary},
            )

        def psa_escalate_ticket(
            self,
            ticket_id: str,
            escalation_queue: str,
            handoff_summary: str,
            advise_data_backup: bool = False,
        ) -> str:
            """Escalate a ticket to Hardware RMA, Tier-3 Engineering, or Security Operations.

            Args:
                ticket_id: Unique PSA ticket identifier.
                escalation_queue: Target Tier-2/3, Hardware-RMA, or Security-Operations queue.
                handoff_summary: Structured technical handoff summary.
                advise_data_backup: Set True when failing storage media requires immediate user data backup.
            """
            return self._invoke(
                "psa_escalate_ticket",
                {
                    "ticket_id": ticket_id,
                    "escalation_queue": escalation_queue,
                    "handoff_summary": handoff_summary,
                    "advise_data_backup": advise_data_backup,
                },
            )

        def asset_get_device(self, device_id: str) -> str:
            """Retrieve endpoint inventory metadata including OS type, build, MDM status, and serial.

            Args:
                device_id: Endpoint asset ID or hostname.
            """
            return self._invoke("asset_get_device", {"device_id": device_id})

        def asset_get_user_auth_state(self, user_id: str) -> str:
            """Retrieve user account lockout, MFA enrollment, license status, and verification state.

            Args:
                user_id: Directory user ID or UPN.
            """
            return self._invoke("asset_get_user_auth_state", {"user_id": user_id})

        def kb_search_runbooks(self, query: str, os_filter: str = "") -> str:
            """Search tenant MSP knowledge base runbooks and SLA escalation policies.

            Args:
                query: Symptom, error code, or policy query.
                os_filter: Optional OS filter (windows, macos, linux, cross_os) or empty string.
            """
            return self._invoke(
                "kb_search_runbooks",
                {"query": query, "os_filter": os_filter or None},
            )

        def rmm_run_diagnostic(self, device_id: str, check: str) -> str:
            """Execute an allowlisted read-only diagnostic check matching the endpoint's OS.

            Args:
                device_id: Endpoint asset ID.
                check: Allowlisted read-only OS or hardware diagnostic check name.
            """
            return self._invoke("rmm_run_diagnostic", {"device_id": device_id, "check": check})

        def rmm_verify_user_identity(
            self,
            user_id: str,
            method: str = "out_of_band_push_or_callback",
        ) -> str:
            """Trigger out-of-band MFA push or callback verification before sensitive actions.

            Args:
                user_id: Directory user ID or UPN.
                method: Out-of-band identity verification channel.
            """
            return self._invoke("rmm_verify_user_identity", {"user_id": user_id, "method": method})

        def rmm_execute_action(
            self,
            ticket_id: str,
            device_id: str,
            action: str,
            user_id: str = "",
            approval_id: str = "",
        ) -> str:
            """Execute an allowlisted Tier-2 reversible remediation or approval-gated Tier-3 action.

            Args:
                ticket_id: Unique PSA ticket identifier.
                device_id: Endpoint asset ID.
                action: Allowlisted remediation action enum name.
                user_id: Optional user ID when action targets identity or auth.
                approval_id: Granted approval token required for Tier-3 actions.
            """
            return self._invoke(
                "rmm_execute_action",
                {
                    "ticket_id": ticket_id,
                    "device_id": device_id,
                    "action": action,
                    "user_id": user_id or None,
                    "approval_id": approval_id or None,
                },
            )

    return MSPGymTRLEnvironment


@dataclass
class _GRPORolloutEpisode:
    idx: int
    scenario: Scenario
    world: MSPWorldBackend
    guard: PolicyGuard
    messages: list[dict[str, Any]]
    prompt_ids: list[int]
    running_ids: list[int]
    comp_ids: list[int]
    env_mask: list[int]
    tool_turns: int = 0
    call_seq: int = 0
    done: bool = False


def build_msp_multiturn_rollout_func(
    scenario_pool: dict[str, Scenario],
    model_key: str,
    text_tokenizer: Any,
    max_turns: int = 8,
    max_prompt_length: int = 4096,
    max_completion_length: int = 2048,
    per_turn_max_new_tokens: int = 256,
) -> Callable[[list[Any], Any], dict[str, Any]]:
    """Build a TRL GRPOTrainer rollout_func executing batched multi-turn MSP-Gym episodes with env_mask."""
    if not scenario_pool:
        raise ValueError("scenario_pool must not be empty.")
    spec = get_model_spec(model_key)
    tools = export_tool_schemas("openai")
    ticket_to_scenario = {s.ticket.ticket_id: s for s in scenario_pool.values()}
    fallback_scenario = next(iter(scenario_pool.values()))
    extra_stops = tuple(
        tok
        for tok in (
            getattr(text_tokenizer, "eos_token", None),
            getattr(text_tokenizer, "pad_token", None),
        )
        if isinstance(tok, str) and tok
    )

    def _rollout_func(prompts: list[Any], trainer: Any) -> dict[str, Any]:
        import torch  # type: ignore[import-not-found]

        try:
            from trl.models.utils import unwrap_model_for_generation  # type: ignore[import-not-found]
        except ImportError:
            unwrap_model_for_generation = None  # type: ignore[assignment]

        episodes: list[_GRPORolloutEpisode] = []
        for idx, raw_prompt in enumerate(prompts):
            msg_list = (
                [dict(m) for m in raw_prompt]
                if isinstance(raw_prompt, list)
                else [{"role": "user", "content": str(raw_prompt)}]
            )
            user_text = str(msg_list[-1].get("content", "")) if msg_list else ""
            tid_match = _TICKET_ID_RE.search(user_text)
            scenario = (
                ticket_to_scenario[tid_match.group(1)]
                if tid_match and tid_match.group(1) in ticket_to_scenario
                else fallback_scenario
            )
            world = MSPWorldBackend(scenario)
            guard = PolicyGuard(world)
            rendered = render_sft_aligned_prompt(text_tokenizer, msg_list, tools, spec.key)
            p_ids = [int(t) for t in text_tokenizer(rendered, add_special_tokens=False)["input_ids"]]
            if len(p_ids) > max_prompt_length:
                p_ids = p_ids[-max_prompt_length:]
            episodes.append(
                _GRPORolloutEpisode(
                    idx=idx,
                    scenario=scenario,
                    world=world,
                    guard=guard,
                    messages=msg_list,
                    prompt_ids=p_ids,
                    running_ids=list(p_ids),
                    comp_ids=[],
                    env_mask=[],
                )
            )

        if (
            unwrap_model_for_generation is not None
            and hasattr(trainer, "model_wrapped")
            and hasattr(trainer, "accelerator")
        ):
            ctx = unwrap_model_for_generation(
                trainer.model_wrapped,
                trainer.accelerator,
                gather_deepspeed3_params=bool(getattr(getattr(trainer, "args", None), "ds3_gather_for_generation", False)),
            )
        else:
            ctx = contextlib.nullcontext(getattr(trainer, "model", trainer))

        temp_val = float(getattr(getattr(trainer, "args", None), "temperature", 0.7) or 0.7)
        top_p_val = float(getattr(getattr(trainer, "args", None), "top_p", 0.95) or 0.95)

        with ctx as unwrapped_model, torch.no_grad():
            eos_ids = resolve_eos_token_ids(unwrapped_model, text_tokenizer)
            eos_set = set(eos_ids)
            default_eos = eos_ids[0]
            pad_id = (
                int(text_tokenizer.pad_token_id)
                if getattr(text_tokenizer, "pad_token_id", None) is not None
                else default_eos
            )
            try:
                device = next(unwrapped_model.parameters()).device
            except (AttributeError, StopIteration):
                device = torch.device("cpu")

            for _turn in range(max_turns):
                active = [
                    ep
                    for ep in episodes
                    if not ep.done and len(ep.comp_ids) < max_completion_length - 16
                ]
                if not active:
                    break

                max_in = max(len(ep.running_ids) for ep in active)
                input_rows: list[list[int]] = []
                mask_rows: list[list[int]] = []
                for ep in active:
                    pad_len = max_in - len(ep.running_ids)
                    input_rows.append(([pad_id] * pad_len) + ep.running_ids)
                    mask_rows.append(([0] * pad_len) + ([1] * len(ep.running_ids)))
                input_ids = torch.tensor(input_rows, dtype=torch.long, device=device)
                attention_mask = torch.tensor(mask_rows, dtype=torch.long, device=device)

                gen_kwargs: dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "max_new_tokens": min(per_turn_max_new_tokens, max_completion_length),
                    "do_sample": True,
                    "temperature": max(temp_val, 0.1),
                    "top_p": top_p_val,
                    "pad_token_id": pad_id,
                    "eos_token_id": eos_ids,
                    "use_cache": True,
                }
                try:
                    out_ids = unwrapped_model.generate(**gen_kwargs, disable_compile=True)
                except TypeError:
                    out_ids = unwrapped_model.generate(**gen_kwargs)

                prompt_width = int(input_ids.shape[1])
                for row_idx, ep in enumerate(active):
                    raw_gen = [int(t) for t in out_ids[row_idx, prompt_width:].tolist()]
                    cut_gen: list[int] = []
                    for tok in raw_gen:
                        cut_gen.append(tok)
                        if tok in eos_set:
                            break
                    while len(cut_gen) > 1 and cut_gen[-1] == pad_id and pad_id not in eos_set:
                        cut_gen.pop()
                    if not cut_gen:
                        cut_gen = [default_eos]

                    remaining = max(1, max_completion_length - len(ep.comp_ids))
                    gen_ids = cut_gen[:remaining]
                    ep.running_ids.extend(gen_ids)
                    ep.comp_ids.extend(gen_ids)
                    ep.env_mask.extend([1] * len(gen_ids))

                    decoded = text_tokenizer.decode(gen_ids, skip_special_tokens=False)
                    cleaned = clean_generated_turn_text(decoded, extra_stop_tokens=extra_stops)
                    parsed = parse_model_tool_calls(cleaned)
                    ep.call_seq += 1
                    assistant_msg, call_ids = build_assistant_turn_message(
                        cleaned,
                        parsed,
                        call_id_prefix=f"grpo_{ep.idx}_{ep.call_seq}",
                    )
                    ep.messages.append(assistant_msg)
                    if not parsed:
                        ep.done = True
                        continue

                    turn_tool_msgs: list[dict[str, Any]] = []
                    for cid, (tool_name, tool_args) in zip(call_ids, parsed, strict=True):
                        ep.tool_turns += 1
                        obs = ep.guard.invoke(tool_name, tool_args)
                        tmsg = {
                            "role": "tool",
                            "tool_call_id": cid,
                            "name": tool_name,
                            "content": json.dumps(obs, sort_keys=True),
                        }
                        ep.messages.append(tmsg)
                        turn_tool_msgs.append(tmsg)
                        if ep.tool_turns >= max_turns:
                            break

                    if ep.world.ticket.status in _TERMINAL_STATUSES or ep.tool_turns >= max_turns:
                        ep.done = True
                        continue

                    suffix_ids = render_tool_observation_suffix_ids(
                        text_tokenizer=text_tokenizer,
                        model_key=spec.key,
                        turn_tool_msgs=turn_tool_msgs,
                        last_gen_token_id=gen_ids[-1],
                    )
                    if len(ep.comp_ids) + len(suffix_ids) >= max_completion_length - 16:
                        ep.done = True
                        continue
                    ep.running_ids.extend(suffix_ids)
                    ep.comp_ids.extend(suffix_ids)
                    ep.env_mask.extend([0] * len(suffix_ids))

        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

        rewards: list[float] = []
        default_tok = int(getattr(text_tokenizer, "eos_token_id", 0) or 0)
        for ep in episodes:
            if not ep.comp_ids:
                ep.comp_ids = [default_tok]
                ep.env_mask = [1]
            score = verify_episode(ep.scenario, ep.world, ep.guard, num_turns=ep.tool_turns)
            rewards.append(float(score.r_total))

        return {
            "prompt_ids": [ep.prompt_ids for ep in episodes],
            "completion_ids": [ep.comp_ids for ep in episodes],
            "logprobs": None,
            "env_mask": [ep.env_mask for ep in episodes],
            "episode_reward": rewards,
        }

    return _rollout_func


def _write_summary(summary: dict[str, Any], summary_json: Path | None) -> None:
    if summary_json is not None:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def run_grpo_training(
    model_key: str = "qwen3-8b",
    sft_adapter_path: Path | None = None,
    output_dir: Path = Path("checkpoints/grpo"),
    run_id: str = "openmsp-grpo-v1",
    train_scenarios_count: int = 600,
    max_hours: float = 22.5,
    max_steps: int | None = None,
    resume: str = "auto",
    gcs_bucket: str | None = None,
    gcs_prefix: str = "openmsp/grpo",
    hf_repo_id: str | None = None,
    vram_gb: float | None = None,
    export_gguf: bool = True,
    use_vllm: bool = False,
    dry_run: bool = False,
    summary_json: Path | None = None,
) -> dict[str, Any]:
    """Launch or auto-resume Stage 2 Multi-Turn GRPO (RLVR) on Colab AI Ultra."""
    spec = get_model_spec(model_key)
    hw = detect_hardware_profile(vram_gb=vram_gb)
    resolved_max_steps = max_steps if max_steps is not None else spec.default_grpo_max_steps
    effective_num_generations = (
        min(hw.grpo_num_generations, 2)
        if spec.unsloth_loader == "FastVisionModel" and hw.min_vram_gb < 85.0
        else hw.grpo_num_generations
    )
    effective_max_completion_length = (
        1536 if spec.unsloth_loader == "FastVisionModel" and hw.min_vram_gb < 85.0 else 2048
    )
    effective_load_in_4bit = bool(
        hw.load_in_4bit or (spec.unsloth_loader == "FastVisionModel" and hw.min_vram_gb < 85.0)
    )
    store = build_checkpoint_store(
        local_mirror_dir=output_dir / "_remote_mirror" if not (gcs_bucket or hf_repo_id) else None,
        gcs_bucket=gcs_bucket,
        gcs_prefix=f"{gcs_prefix}/{model_key}/{run_id}",
        hf_repo_id=hf_repo_id,
    )
    final_grpo_dir = output_dir / "final_grpo_adapter"

    summary: dict[str, Any] = {
        "stage": "grpo",
        "model_key": spec.key,
        "hf_model_id": spec.hf_model_id,
        "sft_adapter_path": str(sft_adapter_path) if sft_adapter_path else None,
        "hardware_profile": hw.name,
        "load_in_4bit": effective_load_in_4bit,
        "num_generations": effective_num_generations,
        "max_steps": resolved_max_steps,
        "vllm_gpu_memory_utilization": hw.vllm_gpu_memory_utilization,
        "max_hours": max_hours,
        "resume_checkpoint": None,
    }

    if resume == "auto" and not dry_run:
        restored_final = restore_completed_artifact(store, final_grpo_dir)
        if restored_final is not None:
            summary.update(
                {
                    "status": "COMPLETED",
                    "already_completed": True,
                    "handoff_ready": False,
                    "final_adapter_dir": str(restored_final),
                }
            )
            _write_summary(summary, summary_json)
            return summary

    resume_path: Path | None = None
    if resume == "auto":
        resume_path = auto_resume_checkpoint(
            store,
            local_cache_dir=output_dir / "_resume_cache",
            local_output_dir=output_dir,
        )
    elif resume and resume.lower() != "none":
        resume_path = Path(resume)

    summary["resume_checkpoint"] = str(resume_path) if resume_path else None
    if dry_run:
        _write_summary(summary, summary_json)
        return summary

    has_sft_adapter = bool(sft_adapter_path and sft_adapter_path.exists())
    if sft_adapter_path is not None and not has_sft_adapter and resume_path is None:
        raise FileNotFoundError(
            f"SFT adapter directory not found: {sft_adapter_path}. "
            "Run Stage 1 SFT first to train or auto-restore final_sft_adapter."
        )

    # Lazy GPU imports for Colab CUDA execution
    from datasets import Dataset  # type: ignore[import-not-found]
    from trl import GRPOConfig, GRPOTrainer  # type: ignore[import-not-found]

    if spec.unsloth_loader == "FastVisionModel":
        if hw.min_vram_gb < 85.0:
            os.environ.setdefault("UNSLOTH_GC_KEEP_LAYERS", "0")
            os.environ.setdefault("UNSLOTH_GC_KEEP_MAX_GB", "12")
        from unsloth import FastVisionModel as LoaderCls  # type: ignore[import-not-found]
    else:
        from unsloth import FastLanguageModel as LoaderCls  # type: ignore[import-not-found]

    load_target = str(sft_adapter_path) if has_sft_adapter else spec.hf_model_id
    trainer_params = inspect.signature(GRPOTrainer.__init__).parameters
    supports_rollout_func = "rollout_func" in trainer_params
    effective_use_vllm = bool(
        use_vllm
        and not supports_rollout_func
        and hw.min_vram_gb >= 70.0
        and spec.unsloth_loader != "FastVisionModel"
    )
    if effective_use_vllm:
        try:
            model, raw_tokenizer = LoaderCls.from_pretrained(
                model_name=load_target,
                max_seq_length=spec.max_seq_length,
                load_in_4bit=effective_load_in_4bit,
                fast_inference=True,
                max_lora_rank=hw.lora_r,
                gpu_memory_utilization=hw.vllm_gpu_memory_utilization,
            )
        except Exception:  # noqa: BLE001
            effective_use_vllm = False
            model, raw_tokenizer = LoaderCls.from_pretrained(
                model_name=load_target,
                max_seq_length=spec.max_seq_length,
                load_in_4bit=effective_load_in_4bit,
            )
    else:
        try:
            model, raw_tokenizer = LoaderCls.from_pretrained(
                model_name=load_target,
                max_seq_length=spec.max_seq_length,
                load_in_4bit=effective_load_in_4bit,
                use_gradient_checkpointing="unsloth",
            )
        except TypeError:
            model, raw_tokenizer = LoaderCls.from_pretrained(
                model_name=load_target,
                max_seq_length=spec.max_seq_length,
                load_in_4bit=effective_load_in_4bit,
            )

    text_tokenizer = getattr(raw_tokenizer, "tokenizer", raw_tokenizer)
    if (
        getattr(text_tokenizer, "pad_token", None) is None
        and getattr(text_tokenizer, "eos_token", None) is not None
    ):
        text_tokenizer.pad_token = text_tokenizer.eos_token
    if not has_sft_adapter:
        if spec.unsloth_loader == "FastVisionModel":
            vision_peft_kwargs: dict[str, Any] = {
                "r": hw.lora_r,
                "lora_alpha": hw.lora_alpha,
                "finetune_vision_layers": False,
                "finetune_language_layers": True,
                "finetune_attention_modules": True,
                "finetune_mlp_modules": True,
                "use_gradient_checkpointing": "unsloth",
            }
            try:
                model = LoaderCls.get_peft_model(model, **vision_peft_kwargs)
            except TypeError:
                model = LoaderCls.get_peft_model(
                    model,
                    r=hw.lora_r,
                    lora_alpha=hw.lora_alpha,
                    target_modules=list(spec.target_modules),
                    finetune_vision_layers=False,
                    finetune_language_layers=True,
                    use_gradient_checkpointing="unsloth",
                )
        else:
            model = LoaderCls.get_peft_model(
                model,
                r=hw.lora_r,
                lora_alpha=hw.lora_alpha,
                target_modules=list(spec.target_modules),
                use_gradient_checkpointing="unsloth",
            )
    if hasattr(LoaderCls, "for_training"):
        try:
            LoaderCls.for_training(model, use_gradient_checkpointing="unsloth")
        except TypeError:
            LoaderCls.for_training(model)
    if not any(p.requires_grad for p in model.parameters()):
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.requires_grad_(True)

    scenarios = generate_scenarios(split="train", count=train_scenarios_count, seed=9001)
    scenario_pool = {s.scenario_id: s for s in scenarios}
    env_cls = build_msp_trl_environment_factory(scenario_pool)
    rl_rows = [
        {
            "scenario_id": s.scenario_id,
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Handle inbound MSP ticket `{s.ticket.ticket_id}` for tenant "
                        f"`{s.tenant_name}` end-to-end using your canonical MCP tools."
                    ),
                },
            ],
        }
        for s in scenarios
    ]
    rl_dataset = Dataset.from_list(rl_rows)

    budget_cb = WallClockBudgetCallback(max_hours=max_hours)
    sync_cb = AtomicCheckpointSyncCallback(
        store=store,
        run_id=run_id,
        stage="grpo",
        model_key=spec.key,
        budget_callback=budget_cb,
    )

    def _reward_wrapper(
        completions: list[Any],
        scenario_id: list[str] | None = None,
        episode_reward: list[float] | None = None,
        environments: list[Any] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        if episode_reward is not None:
            return [float(r) for r in episode_reward]
        if environments is not None:
            return [float(env._score_episode()) for env in environments]
        texts = [
            c[-1]["content"] if isinstance(c, list) and c else str(c)
            for c in completions
        ]
        sids = scenario_id if scenario_id is not None else [next(iter(scenario_pool))] * len(texts)
        return msp_rlvr_reward_fn(texts, scenario_pool=scenario_pool, scenario_id=sids, **kwargs)

    effective_save_steps = max(1, min(25, resolved_max_steps // 2)) if resolved_max_steps > 0 else 25
    effective_grad_accum = 2 if (spec.unsloth_loader == "FastVisionModel" and hw.min_vram_gb < 85.0) else 4
    grpo_config_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "use_vllm": effective_use_vllm,
        "vllm_mode": "colocate",
        "vllm_gpu_memory_utilization": hw.vllm_gpu_memory_utilization,
        "beta": 0.0,
        "learning_rate": 5e-6,
        "adam_beta1": 0.9,
        "adam_beta2": 0.99,
        "weight_decay": 0.1,
        "max_grad_norm": spec.sft_max_grad_norm,
        "lr_scheduler_type": "cosine",
        "optim": "adamw_8bit",
        "logging_steps": 1,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": effective_grad_accum,
        "num_generations": effective_num_generations,
        "max_prompt_length": 4096,
        "max_completion_length": effective_max_completion_length,
        "max_tool_calling_iterations": 10,
        "max_steps": resolved_max_steps,
        "save_strategy": "steps",
        "save_steps": effective_save_steps,
        "save_total_limit": 3,
        "bf16": hw.bf16,
        "seed": 2026,
    }
    grpo_args = build_compat_training_config(GRPOConfig, grpo_config_kwargs, warmup_fraction=0.1)

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "processing_class": text_tokenizer,
        "reward_funcs": [_reward_wrapper],
        "args": grpo_args,
        "train_dataset": rl_dataset,
        "callbacks": [budget_cb, sync_cb],
    }
    if supports_rollout_func:
        trainer_kwargs["rollout_func"] = build_msp_multiturn_rollout_func(
            scenario_pool=scenario_pool,
            model_key=spec.key,
            text_tokenizer=text_tokenizer,
            max_prompt_length=4096,
            max_completion_length=effective_max_completion_length,
        )
    elif "environment_factory" in trainer_params:
        trainer_kwargs["environment_factory"] = env_cls
    try:
        trainer = GRPOTrainer(**trainer_kwargs)
    except Exception as exc:  # noqa: BLE001
        if not effective_use_vllm:
            raise
        print(f"[WARN] Co-located vLLM init failed ({exc}); falling back to native generation.")
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        effective_use_vllm = False
        grpo_config_kwargs["use_vllm"] = False
        trainer_kwargs["args"] = build_compat_training_config(
            GRPOConfig, grpo_config_kwargs, warmup_fraction=0.1
        )
        trainer = GRPOTrainer(**trainer_kwargs)
    try:
        trainer.train(resume_from_checkpoint=str(resume_path) if resume_path else None)
    except KeyError as exc:
        if "'state1'" not in str(exc) or resume_path is None:
            raise
        opt_file = Path(resume_path) / "optimizer.pt"
        if not opt_file.exists():
            raise
        backup = Path(resume_path) / "optimizer.pt.incompatible_bak"
        opt_file.rename(backup)
        print(
            f"[WARN] Incompatible optimizer state in {resume_path} ({exc}); "
            f"moved to {backup.name} and retrying GRPO resume with fresh optimizer moments.",
            flush=True,
        )
        trainer.train(resume_from_checkpoint=str(resume_path))

    global_step = int(getattr(trainer.state, "global_step", 0))
    summary["global_step"] = global_step
    summary["use_vllm"] = effective_use_vllm
    summary["handoff_ready"] = budget_cb.budget_reached
    if budget_cb.budget_reached:
        summary["status"] = "HANDOFF_READY"
    else:
        final_grpo_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(final_grpo_dir))
        raw_tokenizer.save_pretrained(str(final_grpo_dir))
        sync_final_artifact(
            store=store,
            local_dir=final_grpo_dir,
            artifact_name="final_grpo_adapter",
            run_id=run_id,
            stage="grpo",
            model_key=spec.key,
            global_step=global_step,
            elapsed_hours=round(budget_cb.elapsed_hours(), 4),
        )
        summary["status"] = "COMPLETED"
        summary["final_adapter_dir"] = str(final_grpo_dir)

        merged_dir = output_dir / f"OpenMSP-{spec.key}-RLVR-merged"
        try:
            model.save_pretrained_merged(str(merged_dir), raw_tokenizer, save_method="merged_16bit")
            summary["merged_dir"] = str(merged_dir)
        except Exception as exc:  # noqa: BLE001
            summary["merged_error"] = str(exc)
        if export_gguf:
            gguf_dir = output_dir / f"OpenMSP-{spec.key}-RLVR-gguf"
            try:
                model.save_pretrained_gguf(str(gguf_dir), raw_tokenizer, quantization_method="q4_k_m")
                summary["gguf_dir"] = str(gguf_dir)
            except Exception as exc:  # noqa: BLE001
                summary["gguf_error"] = str(exc)

    _write_summary(summary, summary_json)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenMSP Stage 2 Multi-Turn GRPO / RLVR Trainer")
    parser.add_argument("--model", default="qwen3-8b", choices=["qwen3-8b", "gemma4-12b"])
    parser.add_argument("--sft-adapter", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/grpo"))
    parser.add_argument("--run-id", default="openmsp-grpo-v1")
    parser.add_argument("--train-scenarios", type=int, default=600)
    parser.add_argument("--max-hours", type=float, default=22.5)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--resume", default="auto")
    parser.add_argument("--gcs-bucket", default=None)
    parser.add_argument("--gcs-prefix", default="openmsp/grpo")
    parser.add_argument("--hf-repo", default=None)
    parser.add_argument("--vram-gb", type=float, default=None)
    parser.add_argument("--no-gguf", action="store_true")
    parser.add_argument("--no-vllm", action="store_true")
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    result = run_grpo_training(
        model_key=args.model,
        sft_adapter_path=args.sft_adapter,
        output_dir=args.output_dir,
        run_id=args.run_id,
        train_scenarios_count=args.train_scenarios,
        max_hours=args.max_hours,
        max_steps=args.max_steps,
        resume=args.resume,
        gcs_bucket=args.gcs_bucket,
        gcs_prefix=args.gcs_prefix,
        hf_repo_id=args.hf_repo,
        vram_gb=args.vram_gb,
        export_gguf=not args.no_gguf,
        use_vllm=not args.no_vllm,
        dry_run=args.dry_run,
        summary_json=args.summary_json,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
