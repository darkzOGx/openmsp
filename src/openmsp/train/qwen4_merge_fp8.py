"""Lossless LoRA-into-FP8 shard merger for Qwen4-35B-A3B unquantized BF16 attention/shared-MLP weights."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
from pathlib import Path
from typing import Any

_LORA_KEY_RE = re.compile(r"^(?:base_model\.model\.)?(.+)\.(lora_[AB])(?:\.[^.]+)?\.weight$")


def _extract_lora_pairs(adapter_tensors: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Pair PEFT lora_A / lora_B tensors keyed by canonical base checkpoint weight name."""
    a_tensors: dict[str, Any] = {}
    b_tensors: dict[str, Any] = {}
    for raw_key, tensor in adapter_tensors.items():
        match = _LORA_KEY_RE.match(raw_key)
        if not match:
            continue
        module_path, side = match.group(1), match.group(2)
        weight_key = f"{module_path}.weight"
        if side == "lora_A":
            a_tensors[weight_key] = tensor
        else:
            b_tensors[weight_key] = tensor

    if not a_tensors or set(a_tensors) != set(b_tensors):
        missing_b = sorted(set(a_tensors) - set(b_tensors))
        missing_a = sorted(set(b_tensors) - set(a_tensors))
        raise ValueError(
            f"Incomplete LoRA A/B pairs in adapter: total_A={len(a_tensors)}, total_B={len(b_tensors)}, "
            f"missing_B={missing_b[:5]}, missing_A={missing_a[:5]}"
        )
    return {k: (a_tensors[k], b_tensors[k]) for k in sorted(a_tensors)}


def merge_qwen4_lora_into_fp8(
    fp8_snapshot_dir: Path,
    adapter_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Merge a Qwen4 LoRA adapter losslessly into unquantized BF16 tensors of an FP8 snapshot.

    Untouched shards are hardlinked (zero extra disk); only shards containing matched BF16 weights
    are rewritten with `W_new = (W.float() + (B.float() @ A.float()) * scale).to(W.dtype)`.
    """
    import torch  # type: ignore[import-not-found]
    from safetensors import safe_open  # type: ignore[import-not-found]
    from safetensors.torch import save_file  # type: ignore[import-not-found]

    fp8_dir = Path(fp8_snapshot_dir).resolve()
    adp_dir = Path(adapter_dir).resolve()
    out_dir = Path(output_dir).resolve()

    if out_dir == fp8_dir:
        raise ValueError("output_dir must be distinct from fp8_snapshot_dir to avoid mutating source cache.")
    if not fp8_dir.is_dir():
        raise FileNotFoundError(f"FP8 snapshot directory not found: {fp8_dir}")

    cfg_path = adp_dir / "adapter_config.json"
    weights_path = adp_dir / "adapter_model.safetensors"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Adapter config not found: {cfg_path}")
    if not weights_path.exists():
        raise FileNotFoundError(f"Adapter safetensors not found: {weights_path}")

    adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    lora_r = int(adapter_cfg["r"])
    lora_alpha = float(adapter_cfg["lora_alpha"])
    use_rslora = bool(adapter_cfg.get("use_rslora", False))
    scale = (lora_alpha / math.sqrt(float(lora_r))) if use_rslora else (lora_alpha / float(lora_r))

    adapter_tensors: dict[str, Any] = {}
    with safe_open(str(weights_path), framework="pt", device="cpu") as fh:
        for key in fh.keys():  # noqa: SIM118
            adapter_tensors[key] = fh.get_tensor(key)

    lora_pairs = _extract_lora_pairs(adapter_tensors)

    index_path = fp8_dir / "model.safetensors.index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Expected sharded safetensors index at {index_path}")
    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = dict(index_data["weight_map"])

    shard_to_keys: dict[str, list[str]] = {}
    for weight_key in lora_pairs:
        if weight_key not in weight_map:
            raise KeyError(
                f"LoRA target weight '{weight_key}' was not found in {index_path.name}."
            )
        scale_key_1 = f"{weight_key}_scale_inv"
        scale_key_2 = weight_key.removesuffix(".weight") + ".weight_scale_inv"
        if scale_key_1 in weight_map or scale_key_2 in weight_map:
            raise ValueError(
                f"Refusing to merge LoRA into FP8-quantized tensor '{weight_key}' "
                "(found associated weight_scale_inv)."
            )
        shard_name = weight_map[weight_key]
        shard_to_keys.setdefault(shard_name, []).append(weight_key)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    touched_shards = set(shard_to_keys)
    hardlinked_shards = 0
    copied_shards = 0

    for entry in sorted(fp8_dir.iterdir()):
        if entry.name.startswith("."):
            continue
        dst = out_dir / entry.name
        if entry.is_dir():
            shutil.copytree(entry, dst)
            continue
        if entry.suffix == ".safetensors":
            if entry.name in touched_shards:
                continue
            real_target = entry.resolve()
            try:
                os.link(real_target, dst)
                hardlinked_shards += 1
            except OSError:
                shutil.copy2(real_target, dst)
                copied_shards += 1
        else:
            shutil.copy2(entry.resolve(), dst)

    allowed_dtypes = tuple(
        dt
        for dt in (
            getattr(torch, "bfloat16", None),
            getattr(torch, "float16", None),
            getattr(torch, "float32", None),
        )
        if dt is not None
    )
    float32_dtype = getattr(torch, "float32", None)

    merged_count = 0
    for shard_name in sorted(shard_to_keys):
        src_shard = fp8_dir / shard_name
        dst_shard = out_dir / shard_name
        tensors: dict[str, Any] = {}
        with safe_open(str(src_shard), framework="pt", device="cpu") as fh:
            metadata = fh.metadata()
            for key in fh.keys():  # noqa: SIM118
                tensors[key] = fh.get_tensor(key)

        for weight_key in shard_to_keys[shard_name]:
            base_w = tensors[weight_key]
            if allowed_dtypes and base_w.dtype not in allowed_dtypes:
                raise ValueError(
                    f"Target tensor '{weight_key}' has unsupported dtype {base_w.dtype}; "
                    "expected unquantized BF16/FP16/FP32."
                )
            lora_a, lora_b = lora_pairs[weight_key]
            a_f32 = lora_a.to(float32_dtype) if float32_dtype is not None else lora_a
            b_f32 = lora_b.to(float32_dtype) if float32_dtype is not None else lora_b
            w_f32 = base_w.to(float32_dtype) if float32_dtype is not None else base_w
            delta = (b_f32 @ a_f32) * scale
            if tuple(delta.shape) != tuple(base_w.shape):
                raise ValueError(
                    f"Shape mismatch merging '{weight_key}': base={tuple(base_w.shape)}, "
                    f"delta={tuple(delta.shape)}"
                )
            merged_w = w_f32 + delta
            tensors[weight_key] = merged_w.to(base_w.dtype) if hasattr(merged_w, "to") else merged_w
            merged_count += 1

        save_file(tensors, str(dst_shard), metadata=metadata)

    if merged_count != len(lora_pairs) or merged_count == 0:
        raise RuntimeError(
            f"Expected to merge {len(lora_pairs)} LoRA tensors, actually merged {merged_count}."
        )

    return {
        "fp8_snapshot_dir": str(fp8_dir),
        "adapter_dir": str(adp_dir),
        "output_dir": str(out_dir),
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "scale": scale,
        "merged_tensors": merged_count,
        "touched_shards": sorted(shard_to_keys),
        "hardlinked_shards": hardlinked_shards,
        "copied_shards": copied_shards,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Losslessly merge a Qwen4-35B-A3B LoRA adapter into an FP8 snapshot."
    )
    parser.add_argument("--fp8-dir", type=Path, required=True, help="Local HF snapshot of Qwen/Qwen4-35B-A3B-FP8.")
    parser.add_argument("--adapter-dir", type=Path, required=True, help="PEFT LoRA adapter directory.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for merged FP8 model.")
    args = parser.parse_args()

    result = merge_qwen4_lora_into_fp8(
        fp8_snapshot_dir=args.fp8_dir,
        adapter_dir=args.adapter_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
