"""Unified Apache 2.0 model registry and Colab AI Ultra GPU VRAM profile detector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

QWEN4_LORA_TARGET_REGEX = (
    r"^model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
    r"|mlp\.shared_expert\.(gate_proj|up_proj|down_proj))$"
)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_model_id: str
    license: str
    unsloth_loader: Literal["FastLanguageModel", "FastVisionModel"]
    vllm_tool_parser: str
    tool_schema_style: Literal["openai", "gemma4"]
    max_seq_length: int
    target_modules: tuple[str, ...]
    finetune_vision_layers_v1: bool = False
    finetune_language_layers: bool = True
    supports_v1_1_screenshots: bool = False
    sft_learning_rate: float = 2e-4
    sft_max_grad_norm: float = 1.0
    default_sft_max_steps: int = -1
    default_grpo_max_steps: int = 200
    loader_backend: Literal["unsloth", "auto_peft"] = "unsloth"
    trust_remote_code: bool = False
    reasoning_effort: str | None = None
    fp8_eval_model_id: str | None = None
    lora_r_override: int | None = None
    lora_alpha_override: int | None = None
    grpo_learning_rate: float = 5e-6
    grpo_beta: float = 0.0
    grpo_per_turn_max_new_tokens: int = 256


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    min_vram_gb: float
    load_in_4bit: bool
    bf16: bool
    lora_r: int
    lora_alpha: int
    sft_batch_size: int
    sft_grad_accum: int
    grpo_num_generations: int
    vllm_gpu_memory_utilization: float
    est_colab_cu_per_hour: float


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "qwen3-8b": ModelSpec(
        key="qwen3-8b",
        hf_model_id="Qwen/Qwen3-8B",
        license="Apache-2.0",
        unsloth_loader="FastLanguageModel",
        vllm_tool_parser="hermes",
        tool_schema_style="openai",
        max_seq_length=8192,
        target_modules=(
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
        finetune_vision_layers_v1=False,
        finetune_language_layers=True,
        supports_v1_1_screenshots=False,
    ),
    "gemma4-12b": ModelSpec(
        key="gemma4-12b",
        hf_model_id="google/gemma-4-12B-it",
        license="Apache-2.0",
        unsloth_loader="FastVisionModel",
        vllm_tool_parser="gemma4",
        tool_schema_style="gemma4",
        max_seq_length=8192,
        target_modules=(
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
        finetune_vision_layers_v1=False,
        finetune_language_layers=True,
        supports_v1_1_screenshots=True,
        sft_learning_rate=5e-5,
        sft_max_grad_norm=0.5,
        default_sft_max_steps=1000,
        default_grpo_max_steps=120,
    ),
    "qwen4-35b-a3b": ModelSpec(
        key="qwen4-35b-a3b",
        hf_model_id="Qwen/Qwen4-35B-A3B",
        license="Apache-2.0",
        unsloth_loader="FastLanguageModel",
        vllm_tool_parser="qwen4",
        tool_schema_style="openai",
        max_seq_length=8192,
        target_modules=(QWEN4_LORA_TARGET_REGEX,),
        finetune_vision_layers_v1=False,
        finetune_language_layers=True,
        supports_v1_1_screenshots=True,
        sft_learning_rate=2e-5,
        sft_max_grad_norm=0.5,
        default_sft_max_steps=300,
        default_grpo_max_steps=60,
        loader_backend="auto_peft",
        trust_remote_code=True,
        reasoning_effort="low",
        fp8_eval_model_id="Qwen/Qwen4-35B-A3B-FP8",
        lora_r_override=16,
        lora_alpha_override=32,
        grpo_learning_rate=2e-6,
        grpo_beta=0.02,
        grpo_per_turn_max_new_tokens=512,
    ),
}


def get_model_spec(model_key: str) -> ModelSpec:
    key = model_key.strip().lower()
    if key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model key '{model_key}'. Choose from: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[key]


def detect_hardware_profile(vram_gb: float | None = None) -> HardwareProfile:
    """Select optimal Colab AI Ultra precision, LoRA rank, and GRPO group size by GPU VRAM."""
    detected_gb = vram_gb
    if detected_gb is None:
        try:
            import torch

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                detected_gb = props.total_memory / (1024**3)
            else:
                detected_gb = 24.0
        except ImportError:
            detected_gb = 24.0

    if detected_gb >= 85.0:
        return HardwareProfile(
            name="blackwell_96gb_rtx_pro_6000",
            min_vram_gb=85.0,
            load_in_4bit=False,
            bf16=True,
            lora_r=32,
            lora_alpha=64,
            sft_batch_size=2,
            sft_grad_accum=4,
            grpo_num_generations=6,
            vllm_gpu_memory_utilization=0.45,
            est_colab_cu_per_hour=9.5,
        )
    if detected_gb >= 70.0:
        return HardwareProfile(
            name="ampere_hopper_80gb_a100_h100",
            min_vram_gb=70.0,
            load_in_4bit=False,
            bf16=True,
            lora_r=32,
            lora_alpha=64,
            sft_batch_size=1,
            sft_grad_accum=8,
            grpo_num_generations=4,
            vllm_gpu_memory_utilization=0.40,
            est_colab_cu_per_hour=8.8,
        )
    return HardwareProfile(
        name="ada_l4_24gb_qlora_fallback",
        min_vram_gb=16.0,
        load_in_4bit=True,
        bf16=True,
        lora_r=16,
        lora_alpha=32,
        sft_batch_size=1,
        sft_grad_accum=8,
        grpo_num_generations=2,
        vllm_gpu_memory_utilization=0.35,
        est_colab_cu_per_hour=1.6,
    )
