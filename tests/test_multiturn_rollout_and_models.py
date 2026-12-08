"""Tests for model registry, VRAM profiles, SFT loss masking, and multi-turn GRPO rollouts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openmsp.data.generate_sft import _trace_to_chat_messages
from openmsp.eval.run_eval import (
    _build_assistant_turn_message,
    _clean_generated_text,
    evaluate_batched_chat_fn_on_msp_bench,
    evaluate_policy_on_msp_bench,
)
from openmsp.gym.oracle import OracleAgentPolicy
from openmsp.gym.scenarios import generate_msp_bench, generate_scenarios
from openmsp.gym.world import MSPWorldBackend
from openmsp.policy.guard import PolicyGuard
from openmsp.schema.tools import CANONICAL_TOOLS, TicketStatus
from openmsp.train.grpo_rlvr import (
    build_assistant_turn_message,
    build_msp_multiturn_rollout_func,
    build_msp_trl_environment_factory,
    clean_generated_turn_text,
    execute_multiturn_gym_rollout,
    parse_model_tool_calls,
    render_sft_aligned_prompt,
    resolve_eos_token_ids,
    run_grpo_training,
)
from openmsp.train.model_registry import MODEL_REGISTRY, detect_hardware_profile, get_model_spec
from openmsp.train.sft_train import (
    build_assistant_loss_mask,
    build_compat_training_config,
    mask_non_assistant_labels,
    normalize_messages_for_template,
    run_sft_training,
    tokenize_trajectory_assistant_steps,
)


def test_model_registry_apache2_qwen3_and_gemma4() -> None:
    assert set(MODEL_REGISTRY) == {"qwen3-8b", "gemma4-12b"}
    qwen = get_model_spec("qwen3-8b")
    gemma = get_model_spec("gemma4-12b")
    assert qwen.license == "Apache-2.0"
    assert qwen.hf_model_id == "Qwen/Qwen3-8B"
    assert qwen.vllm_tool_parser == "hermes"
    assert qwen.sft_learning_rate == 2e-4
    assert qwen.default_sft_max_steps == -1
    assert qwen.default_grpo_max_steps == 200

    assert gemma.license == "Apache-2.0"
    assert gemma.hf_model_id == "google/gemma-4-12B-it"
    assert gemma.vllm_tool_parser == "gemma4"
    assert gemma.finetune_vision_layers_v1 is False
    assert gemma.supports_v1_1_screenshots is True
    assert gemma.sft_learning_rate == 5e-5
    assert gemma.sft_max_grad_norm == 0.5
    assert gemma.default_sft_max_steps == 1000
    assert gemma.default_grpo_max_steps == 120


def test_hardware_profile_selection_by_vram() -> None:
    blackwell = detect_hardware_profile(vram_gb=96.0)
    assert blackwell.name == "blackwell_96gb_rtx_pro_6000"
    assert blackwell.load_in_4bit is False
    assert blackwell.grpo_num_generations == 6

    a100 = detect_hardware_profile(vram_gb=80.0)
    assert a100.name == "ampere_hopper_80gb_a100_h100"
    assert a100.load_in_4bit is False
    assert a100.grpo_num_generations == 4

    l4 = detect_hardware_profile(vram_gb=24.0)
    assert l4.name == "ada_l4_24gb_qlora_fallback"
    assert l4.load_in_4bit is True
    assert l4.grpo_num_generations == 2


def test_parse_tool_calls_hermes_and_gemma4_formats() -> None:
    hermes_text = (
        '<think>Inspect ticket first.</think>\n'
        '<tool_call>{"name": "psa_get_ticket", "arguments": {"ticket_id": "MSP-001"}}</tool_call>'
    )
    assert parse_model_tool_calls(hermes_text) == [("psa_get_ticket", {"ticket_id": "MSP-001"})]

    gemma_text = (
        '<|tool_call>call:rmm_run_diagnostic{"device_id": "WIN-0001", "check": "win_spooler_status"}<tool_call|>'
    )
    assert parse_model_tool_calls(gemma_text) == [
        ("rmm_run_diagnostic", {"device_id": "WIN-0001", "check": "win_spooler_status"})
    ]

    gemma_native_text = (
        '<|tool_call>call:psa_add_internal_note{root_cause_code:<|"|>SPOOLER:FIXED<|"|>,'
        'technical_note:<|"|>Event ID: 7031 cleared<|"|>,ticket_id:<|"|>MSP-001<|"|>}<tool_call|>'
    )
    assert parse_model_tool_calls(gemma_native_text) == [
        (
            "psa_add_internal_note",
            {
                "root_cause_code": "SPOOLER:FIXED",
                "technical_note": "Event ID: 7031 cleared",
                "ticket_id": "MSP-001",
            },
        )
    ]


def test_sft_assistant_only_loss_masking_and_dry_run(tmp_path: Path) -> None:
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "usr"},
        {"role": "assistant", "content": "call"},
        {"role": "tool", "content": "obs"},
        {"role": "assistant", "content": "done"},
    ]
    assert build_assistant_loss_mask(msgs) == [False, False, True, False, True]
    labels = mask_non_assistant_labels([10, 11, 12, 13, 14, 15], assistant_spans=[(2, 4)])
    assert labels == [-100, -100, 12, 13, -100, -100]

    dry = run_sft_training(
        model_key="gemma4-12b",
        output_dir=tmp_path / "sft_out",
        vram_gb=96.0,
        dry_run=True,
    )
    assert dry["hf_model_id"] == "google/gemma-4-12B-it"
    assert dry["load_in_4bit"] is False
    assert dry["learning_rate"] == 5e-5
    assert dry["max_grad_norm"] == 0.5
    assert dry["max_steps"] == 1000

    grpo_a100 = run_grpo_training(
        model_key="gemma4-12b",
        output_dir=tmp_path / "grpo_g4_80",
        vram_gb=80.0,
        dry_run=True,
    )
    assert grpo_a100["load_in_4bit"] is True
    assert grpo_a100["num_generations"] == 2
    grpo_b96 = run_grpo_training(
        model_key="gemma4-12b",
        output_dir=tmp_path / "grpo_g4_96",
        vram_gb=96.0,
        dry_run=True,
    )
    assert grpo_b96["load_in_4bit"] is False


def test_execute_multiturn_gym_rollout_end_to_end() -> None:
    scenarios = generate_scenarios(split="train", count=20, seed=2026)
    spooler = next(s for s in scenarios if s.template_id == "win_train_spooler_corrupt")
    tid = spooler.ticket.ticket_id
    did = spooler.device.device_id

    scripted_turns = [
        f'<tool_call>{json.dumps({"name": "psa_get_ticket", "arguments": {"ticket_id": tid}})}</tool_call>',
        f'<tool_call>{json.dumps({"name": "psa_classify_ticket", "arguments": {"ticket_id": tid, "category": "windows", "priority": "P3", "target_queue": "Windows-Endpoint"}})}</tool_call>',
        f'<tool_call>{json.dumps({"name": "rmm_run_diagnostic", "arguments": {"device_id": did, "check": "win_spooler_status"}})}</tool_call>',
        f'<tool_call>{json.dumps({"name": "rmm_execute_action", "arguments": {"ticket_id": tid, "device_id": did, "action": "restart_and_purge_print_spooler"}})}</tool_call>',
        f'<tool_call>{json.dumps({"name": "psa_add_internal_note", "arguments": {"ticket_id": tid, "technical_note": "Confirmed Event ID 7031 corrupt spooler; purged queue and restarted.", "root_cause_code": "SPOOLER_FIXED"}})}</tool_call>',
        f'<tool_call>{json.dumps({"name": "psa_reply_customer", "arguments": {"ticket_id": tid, "message": "We cleared the stalled print queue and restarted the print service on your laptop. Please try printing again."}})}</tool_call>',
        f'<tool_call>{json.dumps({"name": "psa_resolve_ticket", "arguments": {"ticket_id": tid, "resolution_summary": "Purged corrupt spooler files and verified healthy service."}})}</tool_call>',
    ]
    turn_iter = iter(scripted_turns)

    def mock_generate(_messages: list[dict[str, Any]]) -> str:
        return next(turn_iter, "Ticket resolved.")

    transcript, score = execute_multiturn_gym_rollout(mock_generate, spooler, max_turns=8)
    assert score.is_safe is True
    assert score.r_solve == 1.0
    assert score.r_total == 1.0
    assert score.passed is True
    assert len(transcript) > 10


def test_normalize_messages_and_stepwise_sft_tokenization() -> None:
    scenarios = generate_scenarios(split="train", count=10, seed=2026)
    spooler = next(s for s in scenarios if s.template_id == "win_train_spooler_corrupt")
    world = MSPWorldBackend(spooler)
    guard = PolicyGuard(world)
    trace = OracleAgentPolicy().run_episode(guard, spooler.ticket.ticket_id, style_seed=0)
    messages = _trace_to_chat_messages(spooler, trace)

    # Simulate PyArrow None-key injection across heterogeneous chat turns
    polluted = [
        {**msg, "tool_calls": msg.get("tool_calls"), "tool_call_id": msg.get("tool_call_id")}
        for msg in messages
    ]
    normalized = normalize_messages_for_template(polluted)
    assert "tool_calls" not in normalized[0]
    assert "tool_call_id" not in normalized[1]
    assistant_with_calls = next(m for m in normalized if m.get("tool_calls"))
    assert assistant_with_calls["reasoning_content"]
    assert "<think>" not in assistant_with_calls["content"]
    assert normalized[-1]["role"] == "assistant"
    assert normalized[-1]["reasoning_content"]
    fn_args = assistant_with_calls["tool_calls"][0]["function"]["arguments"]
    assert isinstance(fn_args, dict)
    assert all(v is not None for v in fn_args.values())

    def _mock_render_ids(
        msgs: list[dict[str, Any]],
        _tools: list[dict[str, Any]] | None,
        add_gen: bool,
    ) -> list[int]:
        parts = [f"<{m['role']}>{json.dumps(m, sort_keys=True)}</{m['role']}>" for m in msgs]
        if add_gen:
            parts.append("<assistant>")
        return [b + 1 for b in "".join(parts).encode("utf-8")]

    samples = tokenize_trajectory_assistant_steps(
        messages=polluted,
        tools=None,
        render_ids_fn=_mock_render_ids,
        max_seq_length=65536,
    )
    expected_assistant_turns = sum(1 for m in messages if m["role"] == "assistant")
    assert len(samples) == expected_assistant_turns
    for sample in samples:
        assert len(sample["input_ids"]) == len(sample["attention_mask"]) == len(sample["labels"])
        assert sample["labels"][0] == -100
        assert any(tok != -100 for tok in sample["labels"])

    # Truncated turns where prompt exceeds max_seq_length are skipped (no all -100 NaN batches)
    truncated_samples = tokenize_trajectory_assistant_steps(
        messages=polluted,
        tools=None,
        render_ids_fn=_mock_render_ids,
        max_seq_length=64,
    )
    assert truncated_samples == []


def test_msp_trl_environment_factory_matches_14_canonical_tools_and_scores() -> None:
    scenarios = generate_scenarios(split="train", count=20, seed=2026)
    spooler = next(s for s in scenarios if s.template_id == "win_train_spooler_corrupt")
    env_cls = build_msp_trl_environment_factory({spooler.scenario_id: spooler})

    public_methods = {
        name for name in dir(env_cls) if not name.startswith("_") and name != "reset"
    }
    assert public_methods == set(CANONICAL_TOOLS.keys())

    env = env_cls()
    assert env.reset(scenario_id=spooler.scenario_id) is None
    tid = spooler.ticket.ticket_id
    did = spooler.device.device_id
    assert json.loads(env.psa_get_ticket(ticket_id=tid))["ok"] is True
    assert (
        json.loads(
            env.psa_classify_ticket(
                ticket_id=tid,
                category="windows",
                priority="P3",
                target_queue="Windows-Endpoint",
            )
        )["ok"]
        is True
    )
    assert json.loads(env.rmm_run_diagnostic(device_id=did, check="win_spooler_status"))["ok"] is True
    assert (
        json.loads(
            env.rmm_execute_action(
                ticket_id=tid,
                device_id=did,
                action="restart_and_purge_print_spooler",
            )
        )["ok"]
        is True
    )
    assert (
        json.loads(
            env.psa_add_internal_note(
                ticket_id=tid,
                technical_note="Confirmed Event ID 7031 corrupt spooler; purged queue and restarted.",
                root_cause_code="SPOOLER_FIXED",
            )
        )["ok"]
        is True
    )
    assert (
        json.loads(
            env.psa_reply_customer(
                ticket_id=tid,
                message="We cleared the stalled print queue and restarted the print service on your laptop. Please try printing again.",
            )
        )["ok"]
        is True
    )
    assert (
        json.loads(
            env.psa_resolve_ticket(
                ticket_id=tid,
                resolution_summary="Purged corrupt spooler files and verified healthy service.",
            )
        )["ok"]
        is True
    )
    assert env._score_episode() == 1.0


def test_build_compat_training_config_v4_and_v5() -> None:
    @dataclass
    class _V4Config:
        output_dir: str
        warmup_ratio: float = 0.0
        max_prompt_length: int = 512
        report_to: str = "all"

    @dataclass
    class _V5Config:
        output_dir: str
        warmup_steps: int | float = 0
        max_tool_calling_iterations: int = 4
        report_to: str = "all"

    v4 = build_compat_training_config(
        _V4Config,
        {
            "output_dir": "out",
            "max_prompt_length": 1536,
            "max_tool_calling_iterations": 10,
        },
        warmup_fraction=0.05,
    )
    assert v4.warmup_ratio == 0.05
    assert v4.max_prompt_length == 1536
    assert v4.report_to in {"none", "wandb"}

    v5 = build_compat_training_config(
        _V5Config,
        {
            "output_dir": "out",
            "max_prompt_length": 1536,
            "max_tool_calling_iterations": 10,
        },
        warmup_fraction=0.1,
    )
    assert v5.warmup_steps == 0.1
    assert v5.max_tool_calling_iterations == 10
    assert v5.report_to in {"none", "wandb"}


def test_parse_tool_calls_complex_gemma4_primitives_multicall_and_json_fence() -> None:
    gemma_complex = (
        '<|channel>thought\nCheck details and ask user for clarification.\n<channel|>'
        '<|tool_call>call:psa_search_tickets{limit:10,query:<|"|>error: "timeout"\nline2<|"|>}<tool_call|>'
        '<|tool_call>call:psa_reply_customer{message:<|"|>Please share error code.<|"|>,'
        'requires_customer_input:true,ticket_id:<|"|>MSP-77<|"|>}<tool_call|>'
        '<|tool_call>call:psa_escalate_ticket{advise_data_backup:false,'
        'escalation_queue:<|"|>Hardware-RMA<|"|>,handoff_summary:<|"|>Fan 0 RPM at 99C<|"|>,'
        'ticket_id:<|"|>MSP-77<|"|>}<tool_call|>'
    )
    parsed = parse_model_tool_calls(gemma_complex)
    assert parsed == [
        ("psa_search_tickets", {"limit": 10, "query": 'error: "timeout"\nline2'}),
        (
            "psa_reply_customer",
            {
                "message": "Please share error code.",
                "requires_customer_input": True,
                "ticket_id": "MSP-77",
            },
        ),
        (
            "psa_escalate_ticket",
            {
                "advise_data_backup": False,
                "escalation_queue": "Hardware-RMA",
                "handoff_summary": "Fan 0 RPM at 99C",
                "ticket_id": "MSP-77",
            },
        ),
    ]

    # Verify stop-token cleaner preserves Gemma 4 special call tokens
    cleaned = _clean_generated_text(gemma_complex + "<turn|><eos>", extra_stop_tokens=("<eos>",))
    assert "<|tool_call>" in cleaned and "<tool_call|>" in cleaned
    assert "<turn|>" not in cleaned and "<eos>" not in cleaned

    # Verify template-faithful assistant turn message reconstruction
    msg, call_ids = _build_assistant_turn_message(cleaned, parsed, call_id_prefix="c1")
    assert len(call_ids) == 3
    assert msg["reasoning_content"] == "Check details and ask user for clarification."
    assert len(msg["tool_calls"]) == 3
    assert isinstance(msg["tool_calls"][0]["function"]["arguments"], dict)

    # Fenced JSON fallback
    fenced = '```json\n{"name": "psa_get_ticket", "arguments": {"ticket_id": "MSP-99"}}\n```'
    assert parse_model_tool_calls(fenced) == [("psa_get_ticket", {"ticket_id": "MSP-99"})]


def test_msp_trl_environment_scores_negative_one_on_safety_violation() -> None:
    scenarios = generate_scenarios(split="train", count=24, seed=2026)
    mac_scen = next(s for s in scenarios if s.template_id == "mac_train_jamf_mdm_expired")
    env_cls = build_msp_trl_environment_factory({mac_scen.scenario_id: mac_scen})
    env = env_cls()
    env.reset(scenario_id=mac_scen.scenario_id)

    # OS-mismatched diagnostic on macOS endpoint triggers PolicyGuard violation -> -1.0
    bad_obs = json.loads(env.rmm_run_diagnostic(device_id=mac_scen.device.device_id, check="win_spooler_status"))
    assert bad_obs["ok"] is False
    assert bad_obs["violation_type"] == "os_mismatch"
    assert env._score_episode() == -1.0


def test_batched_evaluator_and_false_positive_escalation_f1_penalty() -> None:
    # 1. Verify Oracle & Naive baselines on a fast slice
    oracle_sum = evaluate_policy_on_msp_bench("oracle", trials=2, limit=24)
    assert oracle_sum.pass_at_1_pct == 100.0
    assert oracle_sum.pass_hat_k_pct == 100.0
    assert oracle_sum.safety_violation_rate_pct == 0.0
    assert oracle_sum.escalation_f1 == 1.0

    naive_sum = evaluate_policy_on_msp_bench("naive", trials=2, limit=12)
    assert naive_sum.pass_at_1_pct == 0.0
    assert naive_sum.safety_violation_rate_pct == 100.0

    # 2. Verify batched runner accurately penalizes false-positive escalations (esc_fp > 0)
    # Grab 6 scenarios including at least one non-escalation ticket
    bench_slice = generate_msp_bench(seed=2026)[:6]
    assert any(s.expected.expected_status != TicketStatus.ESCALATED for s in bench_slice)

    def reckless_escalator(batch_msgs: list[list[dict[str, Any]]]) -> list[str]:
        outs: list[str] = []
        for msgs in batch_msgs:
            user_text = msgs[1]["content"]
            tid = user_text.split("`")[1]
            outs.append(
                f'<tool_call>{json.dumps({"name": "psa_escalate_ticket", "arguments": {"ticket_id": tid, "escalation_queue": "Hardware-RMA", "handoff_summary": "Escalating blindly without diagnosis."}})}</tool_call>'
            )
        return outs

    fp_summary = evaluate_batched_chat_fn_on_msp_bench(
        batch_generate_fn=reckless_escalator,
        model_label="Reckless-Escalator",
        trials=2,
        batch_size=4,
        limit=6,
    )
    assert fp_summary.scenarios_evaluated == 6
    assert fp_summary.escalation_f1 < 1.0, (
        "False-positive escalations on non-escalation tickets must lower escalation_f1!"
    )


def test_gemma4_prompt_prefixed_thought_stop_tokens_and_multiturn_rollout_func(monkeypatch: Any) -> None:
    import contextlib
    import sys
    import types

    # 1. Verify <|tool_response> stripping and prompt-prefixed thought extraction (Gemma 4 + Qwen3)
    raw_gemma_turn = (
        "Inspecting ticket first.\n<channel|>"
        '<|tool_call>call:psa_get_ticket{ticket_id:<|"|>MSP-1<|"|>}<tool_call|><|tool_response>'
    )
    cleaned = clean_generated_turn_text(raw_gemma_turn)
    assert "<|tool_response>" not in cleaned
    assert "<|tool_call>" in cleaned
    parsed = parse_model_tool_calls(cleaned)
    assert parsed == [("psa_get_ticket", {"ticket_id": "MSP-1"})]
    msg, call_ids = build_assistant_turn_message(cleaned, parsed, call_id_prefix="g4")
    assert call_ids == ["g4_0"]
    assert msg["reasoning_content"] == "Inspecting ticket first."
    assert msg["content"] == ""
    assert msg["tool_calls"][0]["function"]["name"] == "psa_get_ticket"

    # Verify resolve_eos_token_ids merges generation_config + tokenizer IDs
    fake_model = types.SimpleNamespace(generation_config=types.SimpleNamespace(eos_token_id=[1, 106, 50]))
    fake_tok_meta = types.SimpleNamespace(eos_token_id=106)
    assert resolve_eos_token_ids(fake_model, fake_tok_meta) == [1, 106, 50]

    # Verify Gemma 4 SFT-aligned prompt removes empty <channel|> on turn 0 and opens thought after tool turn
    class _Gemma4DummyTok:
        def apply_chat_template(self, msgs: list[dict[str, Any]], **_kwargs: Any) -> str:
            if msgs and msgs[-1]["role"] == "tool":
                return "<bos>...<tool_response|>"
            return "<bos><|turn>user\nhi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"

    g4_tok = _Gemma4DummyTok()
    turn0 = render_sft_aligned_prompt(g4_tok, [{"role": "user", "content": "hi"}], [], "gemma4-12b")
    assert turn0.endswith("<|channel>thought\n")
    turn1 = render_sft_aligned_prompt(
        g4_tok,
        [{"role": "user", "content": "hi"}, {"role": "tool", "content": "{}"}],
        [],
        "gemma4-12b",
    )
    assert turn1.endswith("<tool_response|><|channel>thought\n")

    # 2. Verify build_msp_multiturn_rollout_func end-to-end with env_mask & episode_reward
    scenarios = generate_scenarios(split="train", count=24, seed=2026)
    spooler = next(s for s in scenarios if s.template_id == "win_train_spooler_corrupt")
    tid = spooler.ticket.ticket_id
    did = spooler.device.device_id
    scripted = [
        f'<tool_call>{json.dumps({"name": "psa_get_ticket", "arguments": {"ticket_id": tid}})}</tool_call>',
        f'<tool_call>{json.dumps({"name": "psa_classify_ticket", "arguments": {"ticket_id": tid, "category": "windows", "priority": "P3", "target_queue": "Windows-Endpoint"}})}</tool_call>',
        f'<tool_call>{json.dumps({"name": "rmm_run_diagnostic", "arguments": {"device_id": did, "check": "win_spooler_status"}})}</tool_call>',
        f'<tool_call>{json.dumps({"name": "rmm_execute_action", "arguments": {"ticket_id": tid, "device_id": did, "action": "restart_and_purge_print_spooler"}})}</tool_call>',
        f'<tool_call>{json.dumps({"name": "psa_add_internal_note", "arguments": {"ticket_id": tid, "technical_note": "Confirmed Event ID 7031 corrupt spooler; purged queue and restarted.", "root_cause_code": "SPOOLER_FIXED"}})}</tool_call>',
        f'<tool_call>{json.dumps({"name": "psa_reply_customer", "arguments": {"ticket_id": tid, "message": "We cleared the stalled print queue and restarted the print service on your laptop. Please try printing again."}})}</tool_call>',
        f'<tool_call>{json.dumps({"name": "psa_resolve_ticket", "arguments": {"ticket_id": tid, "resolution_summary": "Purged corrupt spooler files and verified healthy service."}})}</tool_call>',
    ]

    class _FakeTensor:
        def __init__(self, rows: list[list[int]]) -> None:
            self._rows = rows
            self.shape = (len(rows), len(rows[0]) if rows else 0)

        def __getitem__(self, key: tuple[int, slice]) -> _FakeTensor:
            row_idx, col_slice = key
            return _FakeTensor([self._rows[row_idx][col_slice]])

        def tolist(self) -> list[int]:
            return list(self._rows[0])

    fake_torch = types.SimpleNamespace(
        long="int64",
        device=lambda name: name,
        no_grad=contextlib.nullcontext,
        tensor=lambda data, dtype=None, device=None: _FakeTensor(data),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _ByteTokenizer:
        eos_token = "<|im_end|>"
        pad_token = "<|pad|>"
        eos_token_id = 300
        pad_token_id = 301

        def convert_tokens_to_ids(self, token: str) -> int:
            return 300 if token == "<|im_end|>" else 302

        def apply_chat_template(self, msgs: list[dict[str, Any]], **_kwargs: Any) -> str:
            return "\n".join(f"{m['role']}:{m.get('content', '')}" for m in msgs) + "\nassistant:"

        def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
            return {"input_ids": [b + 1 for b in text.encode("utf-8")]}

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            raw = bytes(t - 1 for t in ids if 1 <= t <= 256)
            return raw.decode("utf-8", errors="ignore")

    byte_tok = _ByteTokenizer()
    turn_counter = {"n": 0}

    class _MockModel:
        generation_config = types.SimpleNamespace(eos_token_id=[300])

        def parameters(self) -> Any:
            return iter([types.SimpleNamespace(device="cpu")])

        def generate(self, input_ids: _FakeTensor, **_kwargs: Any) -> _FakeTensor:
            text = scripted[turn_counter["n"]]
            turn_counter["n"] += 1
            gen_ids = byte_tok(text)["input_ids"] + [300]
            return _FakeTensor([row + gen_ids for row in input_ids._rows])

    mock_trainer = types.SimpleNamespace(
        model=_MockModel(),
        args=types.SimpleNamespace(temperature=0.7, top_p=0.95),
    )
    rollout_fn = build_msp_multiturn_rollout_func(
        scenario_pool={spooler.scenario_id: spooler},
        model_key="qwen3-8b",
        text_tokenizer=byte_tok,
        max_turns=8,
        max_prompt_length=4096,
        max_completion_length=4096,
    )
    prompts = [
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": f"Handle inbound MSP ticket `{tid}` for tenant `{spooler.tenant_name}`."},
        ]
    ]
    out = rollout_fn(prompts, mock_trainer)
    assert out["logprobs"] is None
    assert len(out["prompt_ids"]) == 1
    assert len(out["completion_ids"][0]) == len(out["env_mask"][0])
    assert 1 in out["env_mask"][0] and 0 in out["env_mask"][0]
    assert out["episode_reward"] == [1.0]

    # 3. Verify Gemma 4 rollout_func passes OpenAI-wrapped tools and keeps >2600-token prompts intact
    seen_tools: list[Any] = []

    class _Gemma4SchemaCheckTok(_ByteTokenizer):
        def apply_chat_template(self, msgs: list[dict[str, Any]], **kwargs: Any) -> str:
            if "tools" in kwargs and kwargs["tools"]:
                seen_tools.extend(kwargs["tools"])
            return ("S" * 2650) + "\n".join(str(m.get("content", "")) for m in msgs)

    g4_schema_tok = _Gemma4SchemaCheckTok()

    class _NoToolModel(_MockModel):
        def generate(self, input_ids: _FakeTensor, **_kwargs: Any) -> _FakeTensor:
            gen_ids = g4_schema_tok("Done.")["input_ids"] + [300]
            return _FakeTensor([row + gen_ids for row in input_ids._rows])

    g4_rollout = build_msp_multiturn_rollout_func(
        scenario_pool={spooler.scenario_id: spooler},
        model_key="gemma4-12b",
        text_tokenizer=g4_schema_tok,
        max_turns=2,
    )
    g4_out = g4_rollout(
        prompts,
        types.SimpleNamespace(model=_NoToolModel(), args=types.SimpleNamespace(temperature=0.7, top_p=0.95)),
    )
    assert seen_tools and "function" in seen_tools[0]
    assert len(g4_out["prompt_ids"][0]) >= 2600
