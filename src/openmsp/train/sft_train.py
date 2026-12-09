"""Stage 1: Rejection-sampled SFT cold-start trainer for Qwen3-8B and Gemma-4-12B-it."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import sys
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
from openmsp.train.model_registry import (
    MODEL_REGISTRY,
    ModelSpec,
    detect_hardware_profile,
    get_model_spec,
)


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


def get_qwen4_chat_encoder(text_tokenizer: Any) -> Any:
    """Resolve Qwen4ChatEncoder from the trust_remote_code tokenizer module."""
    direct = getattr(text_tokenizer, "_chat_encoder", None)
    if direct is not None:
        return direct
    if hasattr(text_tokenizer, "render_tokens_and_labels") and hasattr(
        text_tokenizer, "render_tokens"
    ):
        return text_tokenizer
    tok_mod = sys.modules.get(text_tokenizer.__class__.__module__)
    encoder_cls = getattr(tok_mod, "Qwen4ChatEncoder", None) if tok_mod is not None else None
    if encoder_cls is not None:
        return encoder_cls(text_tokenizer)
    raise RuntimeError(
        "Could not locate Qwen4ChatEncoder from tokenizer module "
        f"'{text_tokenizer.__class__.__module__}'. Ensure trust_remote_code=True."
    )


def tokenize_qwen4_trajectory_full(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    text_tokenizer: Any,
    max_seq_length: int,
    reasoning_effort: str = "low",
) -> dict[str, list[int]] | None:
    """Tokenize a full multi-turn trajectory via Qwen4ChatEncoder with exact assistant-only labels."""
    norm_msgs = normalize_messages_for_template(messages)
    encoder = get_qwen4_chat_encoder(text_tokenizer)
    input_ids, labels = encoder.render_tokens_and_labels(
        norm_msgs,
        tools=tools,
        reasoning_effort=reasoning_effort,
        preserve_thinking=True,
    )
    trunc_ids = [int(tok) for tok in input_ids[:max_seq_length]]
    trunc_labels = [int(tok) for tok in labels[:max_seq_length]]
    if not trunc_ids or not any(lbl != -100 for lbl in trunc_labels):
        return None
    return {
        "input_ids": trunc_ids,
        "attention_mask": [1] * len(trunc_ids),
        "labels": trunc_labels,
    }


def pad_pretokenized_sft_batch(
    features: list[dict[str, Any]],
    pad_token_id: int,
) -> dict[str, Any]:
    """Right-pad pretokenized SFT samples while preserving exact -100 non-assistant label masks."""
    import torch  # type: ignore[import-not-found]

    max_len = max(len(feat["input_ids"]) for feat in features)
    batch_ids: list[list[int]] = []
    batch_mask: list[list[int]] = []
    batch_labels: list[list[int]] = []
    for feat in features:
        ids = [int(t) for t in feat["input_ids"]]
        mask = [int(m) for m in feat.get("attention_mask", [1] * len(ids))]
        labels = [int(lbl) for lbl in feat["labels"]]
        pad_n = max_len - len(ids)
        batch_ids.append(ids + ([pad_token_id] * pad_n))
        batch_mask.append(mask + ([0] * pad_n))
        batch_labels.append(labels + ([-100] * pad_n))
    return {
        "input_ids": torch.tensor(batch_ids, dtype=torch.long),
        "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
        "labels": torch.tensor(batch_labels, dtype=torch.long),
    }


def load_auto_peft_model_and_tokenizer(
    spec: ModelSpec,
    lora_r: int,
    lora_alpha: int,
    adapter_path: Path | None = None,
    model_path_override: str | None = None,
) -> tuple[Any, Any]:
    """Load a BF16 HF Transformers model across available GPUs via device_map='auto' + PEFT LoRA."""
    import torch  # type: ignore[import-not-found]
    import transformers  # type: ignore[import-not-found]
    from peft import LoraConfig, PeftModel, get_peft_model  # type: ignore[import-not-found]
    from transformers import AutoTokenizer  # type: ignore[import-not-found]

    model_source = model_path_override or spec.hf_model_id
    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if gpu_count >= 2:
        per_gpu_mem = os.environ.get("OPENMSP_MAX_MEMORY_GIB", "56GiB")
        max_memory: dict[int, str] | None = {idx: per_gpu_mem for idx in range(gpu_count)}
    else:
        max_memory = None

    load_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "trust_remote_code": spec.trust_remote_code,
        "attn_implementation": "sdpa",
    }
    if max_memory is not None:
        load_kwargs["max_memory"] = max_memory

    loader_candidates: list[Any] = []
    if spec.key == "qwen4-35b-a3b":
        qwen4_cls = getattr(transformers, "Qwen4MoeForConditionalGeneration", None)
        if qwen4_cls is not None:
            loader_candidates.append(qwen4_cls)
    for attr_name in ("AutoModelForImageTextToText", "AutoModelForCausalLM"):
        cls = getattr(transformers, attr_name, None)
        if cls is not None and cls not in loader_candidates:
            loader_candidates.append(cls)

    base_model = None
    last_err: Exception | None = None
    for cls in loader_candidates:
        for dtype_key in ("dtype", "torch_dtype"):
            try:
                base_model = cls.from_pretrained(
                    model_source,
                    **{**load_kwargs, dtype_key: torch.bfloat16},
                )
                break
            except TypeError as exc:
                last_err = exc
                continue
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                break
        if base_model is not None:
            break
    if base_model is None:
        raise RuntimeError(
            f"Failed to load auto_peft model '{model_source}' with candidates "
            f"{[c.__name__ for c in loader_candidates]}: {last_err}"
        )

    raw_tokenizer = AutoTokenizer.from_pretrained(
        model_source,
        trust_remote_code=spec.trust_remote_code,
    )
    if getattr(base_model, "config", None) is not None:
        base_model.config.use_cache = False
    if hasattr(base_model, "gradient_checkpointing_enable"):
        try:
            base_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            base_model.gradient_checkpointing_enable()
    if hasattr(base_model, "enable_input_require_grads"):
        base_model.enable_input_require_grads()

    if adapter_path is not None:
        model = PeftModel.from_pretrained(base_model, str(adapter_path), is_trainable=True)
    else:
        target_modules_arg: str | list[str] = (
            spec.target_modules[0]
            if (len(spec.target_modules) == 1 and spec.target_modules[0].startswith("^"))
            else list(spec.target_modules)
        )
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules_arg,
        )
        model = get_peft_model(base_model, lora_cfg)

    device_map = getattr(base_model, "hf_device_map", None) or getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict) and len(set(device_map.values())) > 1:
        model.is_parallelizable = True
        model.model_parallel = True

    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()
    return model, raw_tokenizer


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
    effective_lora_r = spec.lora_r_override if spec.lora_r_override is not None else hw.lora_r
    effective_lora_alpha = (
        spec.lora_alpha_override if spec.lora_alpha_override is not None else hw.lora_alpha
    )
    effective_load_in_4bit = False if spec.loader_backend == "auto_peft" else hw.load_in_4bit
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
        "loader_backend": spec.loader_backend,
        "hardware_profile": hw.name,
        "load_in_4bit": effective_load_in_4bit,
        "lora_r": effective_lora_r,
        "lora_alpha": effective_lora_alpha,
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

    if spec.loader_backend == "auto_peft":
        model, raw_tokenizer = load_auto_peft_model_and_tokenizer(
            spec=spec,
            lora_r=effective_lora_r,
            lora_alpha=effective_lora_alpha,
        )
        text_tokenizer = getattr(raw_tokenizer, "tokenizer", raw_tokenizer)
        if (
            getattr(text_tokenizer, "pad_token", None) is None
            and getattr(text_tokenizer, "eos_token", None) is not None
        ):
            text_tokenizer.pad_token = text_tokenizer.eos_token
    else:
        if spec.unsloth_loader == "FastVisionModel":
            if hw.min_vram_gb < 85.0:
                os.environ.setdefault("UNSLOTH_GC_KEEP_MAX_GB", "12")
            from unsloth import FastVisionModel as LoaderCls  # type: ignore[import-not-found]
        else:
            from unsloth import FastLanguageModel as LoaderCls  # type: ignore[import-not-found]

        model, raw_tokenizer = LoaderCls.from_pretrained(
            model_name=spec.hf_model_id,
            max_seq_length=spec.max_seq_length,
            load_in_4bit=effective_load_in_4bit,
        )
        text_tokenizer = getattr(raw_tokenizer, "tokenizer", raw_tokenizer)
        if (
            getattr(text_tokenizer, "pad_token", None) is None
            and getattr(text_tokenizer, "eos_token", None) is not None
        ):
            text_tokenizer.pad_token = text_tokenizer.eos_token

        if spec.unsloth_loader == "FastVisionModel":
            vision_peft_kwargs: dict[str, Any] = {
                "r": effective_lora_r,
                "lora_alpha": effective_lora_alpha,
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
                    r=effective_lora_r,
                    lora_alpha=effective_lora_alpha,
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
                r=effective_lora_r,
                lora_alpha=effective_lora_alpha,
                target_modules=list(spec.target_modules),
                use_gradient_checkpointing="unsloth",
            )

    tokenized_rows: list[dict[str, list[int]]] = []
    if spec.key == "qwen4-35b-a3b":
        effort = spec.reasoning_effort or "low"
        with dataset_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                record = json.loads(line)
                packed = tokenize_qwen4_trajectory_full(
                    messages=record["messages"],
                    tools=record.get("tools"),
                    text_tokenizer=text_tokenizer,
                    max_seq_length=spec.max_seq_length,
                    reasoning_effort=effort,
                )
                if packed is not None:
                    tokenized_rows.append(packed)
    else:
        tmpl_owner = (
            text_tokenizer if getattr(text_tokenizer, "chat_template", None) else raw_tokenizer
        )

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
    pad_id = (
        int(text_tokenizer.pad_token_id)
        if getattr(text_tokenizer, "pad_token_id", None) is not None
        else int(getattr(text_tokenizer, "eos_token_id", 0) or 0)
    )

    def _collate_pretokenized(features: list[dict[str, Any]]) -> dict[str, Any]:
        return pad_pretokenized_sft_batch(features, pad_token_id=pad_id)

    base_train_kwargs: dict[str, Any] = {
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
        "remove_unused_columns": False,
        "seed": 2026,
    }

    if spec.loader_backend == "auto_peft":
        from transformers import Trainer, TrainingArguments  # type: ignore[import-not-found]

        train_args = build_compat_training_config(
            TrainingArguments,
            base_train_kwargs,
            warmup_fraction=0.05,
        )
        trainer_kwargs: dict[str, Any] = {
            "model": model,
            "args": train_args,
            "train_dataset": tokenized_ds,
            "data_collator": _collate_pretokenized,
            "callbacks": [budget_cb, sync_cb],
        }
        if "processing_class" in inspect.signature(Trainer.__init__).parameters:
            trainer_kwargs["processing_class"] = text_tokenizer
        else:
            trainer_kwargs["tokenizer"] = text_tokenizer
        trainer = Trainer(**trainer_kwargs)
    else:
        from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]

        base_train_kwargs["max_length"] = spec.max_seq_length
        sft_args = build_compat_training_config(
            SFTConfig,
            base_train_kwargs,
            warmup_fraction=0.05,
        )
        trainer = SFTTrainer(
            model=model,
            processing_class=text_tokenizer,
            train_dataset=tokenized_ds,
            data_collator=_collate_pretokenized,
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
    parser.add_argument("--model", default="qwen3-8b", choices=sorted(MODEL_REGISTRY))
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
