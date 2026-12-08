"""Stage 1: Rejection-sampled SFT cold-start trainer for Qwen3-8B and Gemma-4-12B-it."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from openmsp.train.checkpoint_manager import (
    AtomicCheckpointSyncCallback,
    WallClockBudgetCallback,
    auto_resume_checkpoint,
    build_checkpoint_store,
    restore_completed_artifact,
    sync_final_artifact,
)
from openmsp.train.model_registry import detect_hardware_profile, get_model_spec


def build_assistant_loss_mask(messages: list[dict[str, Any]]) -> list[bool]:
    """Return per-turn boolean mask selecting ONLY assistant reasoning/tool turns for SFT loss."""
    return [msg.get("role") == "assistant" for msg in messages]


def mask_non_assistant_labels(
    input_ids: list[int],
    assistant_spans: list[tuple[int, int]],
    ignore_index: int = -100,
) -> list[int]:
    """Mask system, user, and MCP tool-output token spans to -100 so loss trains assistant turns only."""
    labels = [ignore_index] * len(input_ids)
    for start, end in assistant_spans:
        for idx in range(max(0, start), min(len(input_ids), end)):
            labels[idx] = input_ids[idx]
    return labels


def _normalize_tool_arguments(raw_args: Any) -> dict[str, Any]:
    """Normalize tool-call arguments to a clean Python dict without None-valued Arrow artifacts."""
    parsed: Any = raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError:
            parsed = {}
    if not isinstance(parsed, dict):
        return {}
    return {k: v for k, v in parsed.items() if v is not None}


_THINK_BLOCK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.DOTALL)
_DEFAULT_CLOSING_REASONING = "All required diagnostics, notes, and policy checks complete."


def normalize_messages_for_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip None fields, normalize thinking channels, and decode tool args for Qwen3 & Gemma 4."""
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        clean: dict[str, Any] = {k: v for k, v in msg.items() if v is not None}
        if "content" not in clean:
            clean["content"] = ""
        if clean.get("role") == "assistant" and isinstance(clean.get("content"), str):
            match = _THINK_BLOCK_RE.match(clean["content"])
            if match and "reasoning_content" not in clean:
                clean["reasoning_content"] = match.group(1).strip()
                clean["content"] = match.group(2).strip()
            if not clean.get("reasoning_content"):
                clean["reasoning_content"] = _DEFAULT_CLOSING_REASONING
        raw_calls = clean.get("tool_calls")
        if isinstance(raw_calls, list):
            clean_calls: list[dict[str, Any]] = []
            for tc in raw_calls:
                if not isinstance(tc, dict):
                    continue
                tc_clean: dict[str, Any] = {k: v for k, v in tc.items() if v is not None}
                fn = tc_clean.get("function")
                if isinstance(fn, dict):
                    fn_clean: dict[str, Any] = {k: v for k, v in fn.items() if v is not None}
                    fn_clean["arguments"] = _normalize_tool_arguments(fn_clean.get("arguments", {}))
                    tc_clean["function"] = fn_clean
                clean_calls.append(tc_clean)
            clean["tool_calls"] = clean_calls
        normalized.append(clean)
    return normalized


def tokenize_trajectory_assistant_steps(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    render_ids_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]] | None, bool], list[int]],
    max_seq_length: int,
) -> list[dict[str, list[int]]]:
    """Expand a multi-turn trajectory into step-wise assistant-only masked training samples."""
    norm_msgs = normalize_messages_for_template(messages)
    samples: list[dict[str, list[int]]] = []
    for idx, msg in enumerate(norm_msgs):
        if msg.get("role") != "assistant":
            continue
        prompt_ids = render_ids_fn(norm_msgs[:idx], tools, True)
        full_ids = render_ids_fn(norm_msgs[: idx + 1], tools, False)
        prefix_len = 0
        limit = min(len(prompt_ids), len(full_ids))
        while prefix_len < limit and prompt_ids[prefix_len] == full_ids[prefix_len]:
            prefix_len += 1
        if prefix_len == 0 and len(prompt_ids) < len(full_ids):
            prefix_len = len(prompt_ids)

        truncated_ids = full_ids[:max_seq_length]
        if prefix_len >= len(truncated_ids):
            continue
        labels = mask_non_assistant_labels(
            truncated_ids,
            assistant_spans=[(prefix_len, len(truncated_ids))],
        )
        samples.append(
            {
                "input_ids": truncated_ids,
                "attention_mask": [1] * len(truncated_ids),
                "labels": labels,
            }
        )
    return samples


def _write_summary(summary: dict[str, Any], summary_json: Path | None) -> None:
    if summary_json is not None:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def build_compat_training_config(
    config_cls: type[Any],
    base_kwargs: dict[str, Any],
    warmup_fraction: float,
) -> Any:
    """Build SFTConfig/GRPOConfig compatibly across Transformers v4 & v5 and TRL releases."""
    params = inspect.signature(config_cls.__init__).parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    resolved = dict(base_kwargs)
    resolved.setdefault("report_to", "wandb" if os.environ.get("WANDB_API_KEY") else "none")
    if "warmup_ratio" in params:
        resolved["warmup_ratio"] = warmup_fraction
    elif "warmup_steps" in params or has_var_kw:
        resolved["warmup_steps"] = warmup_fraction

    if not has_var_kw:
        resolved = {k: v for k, v in resolved.items() if k in params}
    return config_cls(**resolved)


def run_sft_training(
    model_key: str = "qwen3-8b",
    dataset_path: Path = Path("data/artifacts/sft_train.jsonl"),
    output_dir: Path = Path("checkpoints/sft"),
    run_id: str = "openmsp-sft-v1",
    max_hours: float = 22.5,
    max_steps: int = -1,
    num_train_epochs: float = 2.0,
    learning_rate: float | None = None,
    max_grad_norm: float | None = None,
    resume: str = "auto",
    gcs_bucket: str | None = None,
    gcs_prefix: str = "openmsp/sft",
    hf_repo_id: str | None = None,
    vram_gb: float | None = None,
    enable_v1_1_screenshots: bool = False,
    dry_run: bool = False,
    summary_json: Path | None = None,
) -> dict[str, Any]:
    """Launch or seamlessly resume Stage 1 SFT with 22.5h graceful Colab cutoff protection."""
    spec = get_model_spec(model_key)
    hw = detect_hardware_profile(vram_gb=vram_gb)
    resolved_lr = learning_rate if learning_rate is not None else spec.sft_learning_rate
    resolved_grad_norm = max_grad_norm if max_grad_norm is not None else spec.sft_max_grad_norm
    resolved_max_steps = max_steps if max_steps > 0 else spec.default_sft_max_steps
    store = build_checkpoint_store(
        local_mirror_dir=output_dir / "_remote_mirror" if not (gcs_bucket or hf_repo_id) else None,
        gcs_bucket=gcs_bucket,
        gcs_prefix=f"{gcs_prefix}/{model_key}/{run_id}",
        hf_repo_id=hf_repo_id,
    )
    final_adapter_dir = output_dir / "final_sft_adapter"

    summary: dict[str, Any] = {
        "stage": "sft",
        "model_key": spec.key,
        "hf_model_id": spec.hf_model_id,
        "license": spec.license,
        "hardware_profile": hw.name,
        "load_in_4bit": hw.load_in_4bit,
        "lora_r": hw.lora_r,
        "learning_rate": resolved_lr,
        "max_grad_norm": resolved_grad_norm,
        "max_steps": resolved_max_steps,
        "max_hours": max_hours,
        "resume_checkpoint": None,
        "dataset_path": str(dataset_path),
    }

    if resume == "auto" and not dry_run:
        restored_final = restore_completed_artifact(store, final_adapter_dir)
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

    # Lazy GPU imports so local Windows CPU environments can import/test config & callbacks
    from datasets import Dataset  # type: ignore[import-not-found]
    from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]

    if spec.unsloth_loader == "FastVisionModel":
        if hw.min_vram_gb < 85.0:
            os.environ.setdefault("UNSLOTH_GC_KEEP_MAX_GB", "12")
        from unsloth import FastVisionModel as LoaderCls  # type: ignore[import-not-found]
    else:
        from unsloth import FastLanguageModel as LoaderCls  # type: ignore[import-not-found]

    model, raw_tokenizer = LoaderCls.from_pretrained(
        model_name=spec.hf_model_id,
        max_seq_length=spec.max_seq_length,
        load_in_4bit=hw.load_in_4bit,
    )
    text_tokenizer = getattr(raw_tokenizer, "tokenizer", raw_tokenizer)
    if (
        getattr(text_tokenizer, "pad_token", None) is None
        and getattr(text_tokenizer, "eos_token", None) is not None
    ):
        text_tokenizer.pad_token = text_tokenizer.eos_token

    if spec.unsloth_loader == "FastVisionModel":
        vision_peft_kwargs: dict[str, Any] = {
            "r": hw.lora_r,
            "lora_alpha": hw.lora_alpha,
            "finetune_vision_layers": bool(enable_v1_1_screenshots),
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
                finetune_vision_layers=bool(enable_v1_1_screenshots),
                finetune_language_layers=True,
                use_gradient_checkpointing="unsloth",
            )
        if hasattr(LoaderCls, "for_training"):
            LoaderCls.for_training(model)
    else:
        model = LoaderCls.get_peft_model(
            model,
            r=hw.lora_r,
            lora_alpha=hw.lora_alpha,
            target_modules=list(spec.target_modules),
            use_gradient_checkpointing="unsloth",
        )

    tmpl_owner = text_tokenizer if getattr(text_tokenizer, "chat_template", None) else raw_tokenizer

    def _render_ids(
        msgs: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        add_gen: bool,
    ) -> list[int]:
        try:
            rendered = tmpl_owner.apply_chat_template(
                msgs,
                tools=tools,
                tokenize=False,
                add_generation_prompt=add_gen,
                enable_thinking=True,
            )
        except TypeError:
            try:
                rendered = tmpl_owner.apply_chat_template(
                    msgs,
                    tools=tools,
                    tokenize=False,
                    add_generation_prompt=add_gen,
                )
            except TypeError:
                rendered = tmpl_owner.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=add_gen,
                )
        encoded = text_tokenizer(rendered, add_special_tokens=False)
        return [int(tok) for tok in encoded["input_ids"]]

    tokenized_rows: list[dict[str, list[int]]] = []
    with dataset_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            record = json.loads(line)
            tokenized_rows.extend(
                tokenize_trajectory_assistant_steps(
                    messages=record["messages"],
                    tools=record.get("tools"),
                    render_ids_fn=_render_ids,
                    max_seq_length=spec.max_seq_length,
                )
            )
    if not tokenized_rows:
        raise ValueError(f"No valid SFT assistant steps produced from {dataset_path}.")
    tokenized_ds = Dataset.from_list(tokenized_rows)

    budget_cb = WallClockBudgetCallback(max_hours=max_hours)
    sync_cb = AtomicCheckpointSyncCallback(
        store=store,
        run_id=run_id,
        stage="sft",
        model_key=spec.key,
        budget_callback=budget_cb,
    )

    effective_save_steps = max(1, min(100, resolved_max_steps // 2)) if resolved_max_steps > 0 else 200
    sft_args = build_compat_training_config(
        SFTConfig,
        {
            "output_dir": str(output_dir),
            "per_device_train_batch_size": hw.sft_batch_size,
            "gradient_accumulation_steps": hw.sft_grad_accum,
            "num_train_epochs": num_train_epochs,
            "max_steps": resolved_max_steps,
            "learning_rate": resolved_lr,
            "max_grad_norm": resolved_grad_norm,
            "weight_decay": 0.01,
            "lr_scheduler_type": "cosine",
            "optim": "adamw_8bit",
            "bf16": hw.bf16,
            "logging_steps": 5,
            "save_strategy": "steps",
            "save_steps": effective_save_steps,
            "save_total_limit": 3,
            "max_length": spec.max_seq_length,
            "seed": 2026,
        },
        warmup_fraction=0.05,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=text_tokenizer,
        train_dataset=tokenized_ds,
        args=sft_args,
        callbacks=[budget_cb, sync_cb],
    )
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
            f"moved to {backup.name} and retrying checkpoint resume with fresh optimizer moments.",
            flush=True,
        )
        trainer.train(resume_from_checkpoint=str(resume_path))

    global_step = int(getattr(trainer.state, "global_step", 0))
    summary["global_step"] = global_step
    summary["handoff_ready"] = budget_cb.budget_reached
    if budget_cb.budget_reached:
        summary["status"] = "HANDOFF_READY"
    else:
        final_adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(final_adapter_dir))
        raw_tokenizer.save_pretrained(str(final_adapter_dir))
        sync_final_artifact(
            store=store,
            local_dir=final_adapter_dir,
            artifact_name="final_sft_adapter",
            run_id=run_id,
            stage="sft",
            model_key=spec.key,
            global_step=global_step,
            elapsed_hours=round(budget_cb.elapsed_hours(), 4),
        )
        summary["status"] = "COMPLETED"
        summary["final_adapter_dir"] = str(final_adapter_dir)

    _write_summary(summary, summary_json)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenMSP Stage 1 SFT Cold-Start Trainer")
    parser.add_argument("--model", default="qwen3-8b", choices=["qwen3-8b", "gemma4-12b"])
    parser.add_argument("--dataset", type=Path, default=Path("data/artifacts/sft_train.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/sft"))
    parser.add_argument("--run-id", default="openmsp-sft-v1")
    parser.add_argument("--max-hours", type=float, default=22.5)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--max-grad-norm", type=float, default=None)
    parser.add_argument("--resume", default="auto")
    parser.add_argument("--gcs-bucket", default=None)
    parser.add_argument("--gcs-prefix", default="openmsp/sft")
    parser.add_argument("--hf-repo", default=None)
    parser.add_argument("--vram-gb", type=float, default=None)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    result = run_sft_training(
        model_key=args.model,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        run_id=args.run_id,
        max_hours=args.max_hours,
        max_steps=args.max_steps,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        max_grad_norm=args.max_grad_norm,
        resume=args.resume,
        gcs_bucket=args.gcs_bucket,
        gcs_prefix=args.gcs_prefix,
        hf_repo_id=args.hf_repo,
        vram_gb=args.vram_gb,
        dry_run=args.dry_run,
        summary_json=args.summary_json,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
