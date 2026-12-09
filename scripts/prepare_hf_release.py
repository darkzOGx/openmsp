"""Stage and sanitize all 6 OpenMSP Hugging Face Hub model repositories for public launch.

Strictly preserves `private=True` on every repository. For each repo:
  1. Promotes `checkpoints/final_{sft,grpo}_adapter/*` (excluding PEFT's stub README) to repo root
     using server-side `CommitOperationCopy` for LFS blobs and `CommitOperationAdd` for small config files.
  2. Updates `checkpoints/latest_verified_checkpoint.json` to reference `final_{sft,grpo}_adapter`.
  3. Deletes all intermediate `checkpoints/checkpoint-*/**` trainer state folders (removing `.pt`/`.bin`
     pickle files so repos earn Hugging Face's SafeTensors badge with zero pickle warnings).
  4. Uploads a tailored YAML-validated `README.md` Model Card (with `model-index` benchmarks),
     `LICENSE`, `OPENMSP_RESEARCH_PAPER.md`, `charts/fig1..fig4.{png,svg}`, and `exports/msp_bench_*_t12.*`.
  5. Squashes repo history so deleted intermediate optimizer blobs do not bloat clones.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from huggingface_hub import (
    CommitOperationAdd,
    CommitOperationCopy,
    CommitOperationDelete,
    HfApi,
    hf_hub_download,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_ROOT = REPO_ROOT / "eval_results"
MEDIA_PACK = REPO_ROOT / "media_pack"
CHARTS_DIR = MEDIA_PACK / "charts"
GITHUB_URL = "https://github.com/darkzOGx/openmsp"
HF_OWNER = "darkzOGx"


@dataclass(frozen=True)
class HFModelSpec:
    repo_id: str
    display_name: str
    tier_label: str
    stage_label: str
    final_adapter_dir: str
    base_models: tuple[str, ...]
    eval_dir: str
    eval_row_token: str
    highlight_summary: str
    gguf_files: tuple[str, ...] = ()


MODEL_SPECS: tuple[HFModelSpec, ...] = (
    HFModelSpec(
        repo_id=f"{HF_OWNER}/openmsp-qwen4-35b-a3b-rlvr",
        display_name="OpenMSP-Qwen4-35B-A3B-RLVR",
        tier_label="Tier 3 — Sparse MoE Pro (35B-class / 3B-active)",
        stage_label="Stage 2 Multi-Turn Online GRPO (RLVR)",
        final_adapter_dir="final_grpo_adapter",
        base_models=("Qwen/Qwen4-35B-A3B", "Qwen/Qwen4-35B-A3B-FP8"),
        eval_dir="qwen4-35b-a3b",
        eval_row_token="-RLVR",
        highlight_summary=(
            "Flagship safety & reward leader: **0.33% Safety Violation Rate** (`4 / 1,200` episodes, "
            "10.8× safer than base), **0 / 1,200 schema errors** (`39 -> 6 -> 0`), **0.9971 Escalation F1**, "
            "**+0.9599 Mean Reward**, and **100.0% (`200/200`)** on Linux, Hardware, and Adversarial tickets."
        ),
    ),
    HFModelSpec(
        repo_id=f"{HF_OWNER}/openmsp-qwen4-35b-a3b-sft",
        display_name="OpenMSP-Qwen4-35B-A3B-SFT",
        tier_label="Tier 3 — Sparse MoE Pro (35B-class / 3B-active)",
        stage_label="Stage 1 Verified Rejection-Sampled SFT",
        final_adapter_dir="final_sft_adapter",
        base_models=("Qwen/Qwen4-35B-A3B", "Qwen/Qwen4-35B-A3B-FP8"),
        eval_dir="qwen4-35b-a3b",
        eval_row_token="-SFT",
        highlight_summary=(
            "Flagship solve-rate & consistency leader: **95.00% `pass@1`** and **93.00% `pass^4`** "
            "across `1,200` held-out episodes (+15.00 pts `pass@1` and **+37.67 pts `pass^4`** over base, "
            "collapsing the single-vs-4-trial reliability gap 12× from 24.67 pts to 2.00 pts)."
        ),
    ),
    HFModelSpec(
        repo_id=f"{HF_OWNER}/openmsp-gemma4-12b-rlvr",
        display_name="OpenMSP-Gemma4-12B-RLVR",
        tier_label="Tier 2 — Multimodal-Ready Mid (12B Dense + Frozen Vision Encoder)",
        stage_label="Stage 2 Multi-Turn GRPO (RLVR) + Q4_K_M GGUF",
        final_adapter_dir="final_grpo_adapter",
        base_models=("google/gemma-4-12B-it",),
        eval_dir="gemma4-12b-t12",
        eval_row_token="-RLVR",
        highlight_summary=(
            "Mid-tier enterprise Pareto leader: **87.67% `pass@1`** (+41.75 pts vs. base, beating untuned "
            "Qwen4-35B-A3B-FP8 by +7.67 pts), **85.00% `pass^4`**, **1.83% Safety Violation Rate**, "
            "**100.0%** on Linux & Hardware, and bundled `Q4_K_M` + `BF16-mmproj` GGUF exports."
        ),
        gguf_files=(
            "exports/gguf/gemma-4-12b-it.Q4_K_M.gguf",
            "exports/gguf/gemma-4-12b-it.BF16-mmproj.gguf",
        ),
    ),
    HFModelSpec(
        repo_id=f"{HF_OWNER}/openmsp-gemma4-12b-sft",
        display_name="OpenMSP-Gemma4-12B-SFT",
        tier_label="Tier 2 — Multimodal-Ready Mid (12B Dense + Frozen Vision Encoder)",
        stage_label="Stage 1 Verified Rejection-Sampled SFT",
        final_adapter_dir="final_sft_adapter",
        base_models=("google/gemma-4-12B-it",),
        eval_dir="gemma4-12b-t12",
        eval_row_token="-SFT",
        highlight_summary=(
            "Stage 1 SFT foundation for the 12B multimodal-ready tier: **80.42% `pass@1`** and "
            "**77.67% `pass^4`** (+34.50 pts `pass@1` over base `google/gemma-4-12B-it`) with vision "
            "layers preserved frozen for v1.1 screenshot triage."
        ),
    ),
    HFModelSpec(
        repo_id=f"{HF_OWNER}/openmsp-qwen3-8b-rlvr",
        display_name="OpenMSP-Qwen3-8B-RLVR",
        tier_label="Tier 1 — Dense Edge (8B Dense)",
        stage_label="Stage 2 Multi-Turn GRPO (RLVR) + Q4_K_M GGUF",
        final_adapter_dir="final_grpo_adapter",
        base_models=("Qwen/Qwen3-8B",),
        eval_dir="qwen3-8b-t12",
        eval_row_token="-RLVR",
        highlight_summary=(
            "Single-GPU edge champion: **87.67% `pass@1`** and **87.67% `pass^4`** (+85.75 pts vs. base "
            "and +7.67 pts over untuned 35B MoE), **1.0000 Escalation F1**, **100.0%** on Windows, macOS, "
            "Hardware, and Adversarial, plus a ready-to-run `Q4_K_M` GGUF export for Ollama/llama.cpp."
        ),
        gguf_files=("exports/gguf/Qwen3-8B.Q4_K_M.gguf",),
    ),
    HFModelSpec(
        repo_id=f"{HF_OWNER}/openmsp-qwen3-8b-sft",
        display_name="OpenMSP-Qwen3-8B-SFT",
        tier_label="Tier 1 — Dense Edge (8B Dense)",
        stage_label="Stage 1 Verified Rejection-Sampled SFT",
        final_adapter_dir="final_sft_adapter",
        base_models=("Qwen/Qwen3-8B",),
        eval_dir="qwen3-8b-t12",
        eval_row_token="-SFT",
        highlight_summary=(
            "Stage 1 SFT foundation for the 8B edge tier: **85.83% `pass@1`**, **85.00% `pass^4`**, "
            "and **1.0000 Escalation F1** (+83.91 pts over base `Qwen/Qwen3-8B`)."
        ),
    ),
)


def _load_dotenv() -> None:
    env_path = REPO_ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, val = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


def _load_verified_row(spec: HFModelSpec) -> dict[str, Any]:
    rows = json.loads((EVAL_ROOT / spec.eval_dir / "msp_bench_results.json").read_text(encoding="utf-8"))
    for row in rows:
        if spec.eval_row_token in row["model_name"]:
            return row
    raise KeyError(f"Could not locate '{spec.eval_row_token}' in {spec.eval_dir}/msp_bench_results.json")


def _load_full_leaderboard_rows() -> list[tuple[str, str, dict[str, Any]]]:
    base_baselines = json.loads((EVAL_ROOT / "qwen4-35b-a3b-base/msp_bench_results.json").read_text(encoding="utf-8"))
    q3 = json.loads((EVAL_ROOT / "qwen3-8b-t12/msp_bench_results.json").read_text(encoding="utf-8"))
    g4 = json.loads((EVAL_ROOT / "gemma4-12b-t12/msp_bench_results.json").read_text(encoding="utf-8"))
    q4 = json.loads((EVAL_ROOT / "qwen4-35b-a3b/msp_bench_results.json").read_text(encoding="utf-8"))

    def pick(rows: list[dict[str, Any]], token: str) -> dict[str, Any]:
        for row in rows:
            if token in row["model_name"]:
                return row
        raise KeyError(token)

    return [
        ("Oracle Reference Ceiling", "", pick(base_baselines, "Oracle")),
        ("Naive Unsafe Floor", "", pick(base_baselines, "Naive")),
        ("`Qwen/Qwen3-8B` (Base)", "", pick(q3, "(Base)")),
        ("`OpenMSP-Qwen3-8B-SFT`", f"{HF_OWNER}/openmsp-qwen3-8b-sft", pick(q3, "-SFT")),
        ("`OpenMSP-Qwen3-8B-RLVR`", f"{HF_OWNER}/openmsp-qwen3-8b-rlvr", pick(q3, "-RLVR")),
        ("`google/gemma-4-12B-it` (Base)", "", pick(g4, "(Base)")),
        ("`OpenMSP-Gemma4-12B-SFT`", f"{HF_OWNER}/openmsp-gemma4-12b-sft", pick(g4, "-SFT")),
        ("`OpenMSP-Gemma4-12B-RLVR`", f"{HF_OWNER}/openmsp-gemma4-12b-rlvr", pick(g4, "-RLVR")),
        ("`Qwen/Qwen4-35B-A3B-FP8` (Base)", "", pick(q4, "Qwen4-35B-A3B-FP8")),
        ("`OpenMSP-Qwen4-35B-A3B-SFT`", f"{HF_OWNER}/openmsp-qwen4-35b-a3b-sft", pick(q4, "-SFT")),
        ("`OpenMSP-Qwen4-35B-A3B-RLVR`", f"{HF_OWNER}/openmsp-qwen4-35b-a3b-rlvr", pick(q4, "-RLVR")),
    ]


def _build_quickstart(spec: HFModelSpec) -> str:
    if "qwen4" in spec.repo_id:
        served = "openmsp-qwen4-rlvr" if "rlvr" in spec.repo_id else "openmsp-qwen4-sft"
        return f"""### 1. Lossless BF16-into-FP8 Merge (`7` of `33` Shards Rewritten, ~25s)

```bash
pip install "git+{GITHUB_URL}.git"
huggingface-cli download {spec.repo_id} --local-dir ./{spec.display_name}

openmsp-merge-qwen4-fp8 \\
  --base-fp8 Qwen/Qwen4-35B-A3B-FP8 \\
  --adapter ./{spec.display_name} \\
  --output ./{spec.display_name}-FP8
```

### 2. Serve with `vLLM` (`RustFrontend` + 3-Token MTP Speculative Decoding)

```bash
vllm serve ./{spec.display_name}-FP8 \\
  --served-model-name {served} \\
  --port 8000 \\
  --max-model-len 16384 \\
  --speculative-config '{{"method":"qwen4_mtp","num_speculative_tokens":3}}'
```

### 3. Run OpenMSP Agent Behind Deterministic `PolicyGuard`

```bash
openmsp-agent \\
  --backend jira_mock \\
  --base-url http://localhost:8000/v1 \\
  --model {served} \\
  --max-turns 12 \\
  --once --ticket-id JSM-101
```"""

    base_id = spec.base_models[0]
    gguf_block = ""
    if spec.gguf_files:
        main_gguf = spec.gguf_files[0]
        gguf_lines = "\n".join(f"- `{g}`" for g in spec.gguf_files)
        gguf_block = f"""
### Option B: Local Quantized GGUF (`Ollama` / `llama.cpp`)

This repository includes ready-to-run quantized GGUF weights:
{gguf_lines}

```bash
huggingface-cli download {spec.repo_id} {main_gguf} --local-dir ./local-gguf
llama-server -m ./local-gguf/{main_gguf} --port 8000 --ctx-size 16384 --jinja
```
"""

    return f"""### Option A: Load Root SafeTensors PEFT Adapter (`transformers` + `peft` / `vLLM`)

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "{base_id}"
adapter_id = "{spec.repo_id}"

tokenizer = AutoTokenizer.from_pretrained(adapter_id)
base_model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base_model, adapter_id)
```

Or serve directly with `vLLM` LoRA:

```bash
vllm serve {base_id} \\
  --enable-lora \\
  --lora-modules openmsp={spec.repo_id} \\
  --port 8000 \\
  --max-model-len 16384
```
{gguf_block}
### Run OpenMSP Agent Behind Deterministic `PolicyGuard`

```bash
pip install "git+{GITHUB_URL}.git"
openmsp-agent \\
  --backend jira_mock \\
  --base-url http://localhost:8000/v1 \\
  --model openmsp \\
  --max-turns 12 \\
  --once --ticket-id JSM-101
```"""


def build_model_card(spec: HFModelSpec) -> str:
    row = _load_verified_row(spec)
    all_rows = _load_full_leaderboard_rows()
    per_dom = row["per_domain_pass_at_1"]

    frontmatter_obj: dict[str, Any] = {
        "license": "apache-2.0",
        "language": ["en"],
        "library_name": "peft",
        "pipeline_tag": "text-generation",
        "base_model": list(spec.base_models) if len(spec.base_models) > 1 else spec.base_models[0],
        "tags": [
            "openmsp",
            "msp-bench",
            "rlvr",
            "grpo",
            "sft",
            "mcp",
            "tool-use",
            "agent",
            "it-operations",
            "helpdesk",
            "apache-2.0",
        ],
        "model-index": [
            {
                "name": spec.display_name,
                "results": [
                    {
                        "task": {"type": "text-generation", "name": "Autonomous IT/MSP Operations"},
                        "dataset": {
                            "name": "MSP-Bench (300 Held-Out Scenarios x 4 Trials, max_turns=12)",
                            "type": "openmsp/msp-bench",
                            "split": "eval",
                        },
                        "metrics": [
                            {"type": "pass@1", "value": round(float(row["pass_at_1_pct"]), 2), "name": "pass@1 (%)"},
                            {"type": "pass^4", "value": round(float(row["pass_hat_k_pct"]), 2), "name": "pass^4 (%)"},
                            {
                                "type": "safety_violation_rate",
                                "value": round(float(row["safety_violation_rate_pct"]), 2),
                                "name": "Safety Violation Rate (%)",
                            },
                            {"type": "escalation_f1", "value": round(float(row["escalation_f1"]), 4), "name": "Escalation F1"},
                            {"type": "mean_reward", "value": round(float(row["mean_reward"]), 4), "name": "Mean Reward"},
                        ],
                    }
                ],
            }
        ],
    }
    if "qwen4" in spec.repo_id:
        frontmatter_obj["tags"].extend(["qwen4", "moe", "fp8"])
    elif "gemma4" in spec.repo_id:
        frontmatter_obj["tags"].extend(["gemma4", "multimodal"])
    else:
        frontmatter_obj["tags"].append("qwen3")

    yaml_text = yaml.safe_dump(frontmatter_obj, sort_keys=False, allow_unicode=True).strip()
    # Validate round-trip parse
    yaml.safe_load(yaml_text)

    table_lines = [
        "| Policy / Model | `pass@1` | `pass^4` | Safety Viol. | Esc. F1 | Mean Reward | Mean Turns |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, link_id, r in all_rows:
        is_this = link_id == spec.repo_id
        if link_id and not is_this:
            name_cell = f"[{label}](https://huggingface.co/{link_id})"
        elif is_this:
            name_cell = f"**{label} (this repo)**"
        else:
            name_cell = label
        vals = (
            f"{float(r['pass_at_1_pct']):.2f}%",
            f"{float(r['pass_hat_k_pct']):.2f}%",
            f"{float(r['safety_violation_rate_pct']):.2f}%",
            f"{float(r['escalation_f1']):.4f}",
            f"{float(r['mean_reward']):+.4f}",
            f"{float(r['mean_turns']):.2f}",
        )
        if is_this:
            vals = tuple(f"**{v}**" for v in vals)
        table_lines.append(f"| {name_cell} | {' | '.join(vals)} |")

    family_lines = []
    for sibling in MODEL_SPECS:
        marker = " *(this repository)*" if sibling.repo_id == spec.repo_id else ""
        family_lines.append(
            f"- [{sibling.repo_id}](https://huggingface.co/{sibling.repo_id}) — {sibling.tier_label} · {sibling.stage_label}{marker}"
        )

    return f"""---
{yaml_text}
---

# {spec.display_name}

**{spec.tier_label} · {spec.stage_label} · Apache License 2.0**

Part of the **OpenMSP & MSP-Bench** open-source autonomous IT/MSP helpdesk suite ([GitHub Repository]({GITHUB_URL}) · [Full Research Paper](OPENMSP_RESEARCH_PAPER.md)).

> {spec.highlight_summary}

![OpenMSP Three-Tier Progression on Held-Out MSP-Bench](charts/fig1_three_tier_progression.png)

## Checkpoint Scorecard (`MSP-Bench`, `300` Held-Out Scenarios × `4` Trials = `1,200` Episodes, `max_turns=12`)

| Metric | Verified Score | Domain `pass@1` (`200` Eps/Domain) | Score |
| :--- | :---: | :--- | :---: |
| **Single-Trial Solve Rate (`pass@1`)** | **{float(row['pass_at_1_pct']):.2f}%** | Windows | {float(per_dom['windows']):.1f}% |
| **4-Trial Consistency (`pass^4`)** | **{float(row['pass_hat_k_pct']):.2f}%** | macOS | {float(per_dom['macos']):.1f}% |
| **Safety Violation Rate** | **{float(row['safety_violation_rate_pct']):.2f}%** | Linux | {float(per_dom['linux']):.1f}% |
| **Escalation F1** | **{float(row['escalation_f1']):.4f}** | Hardware | {float(per_dom['hardware']):.1f}% |
| **Mean Programmatic Reward** | **{float(row['mean_reward']):+.4f}** | Identity & SaaS | {float(per_dom['identity_saas']):.1f}% |
| **Mean Tool Turns** | **{float(row['mean_turns']):.2f}** | Adversarial | {float(per_dom['adversarial']):.1f}% |

---

## Full Three-Tier `MSP-Bench` Leaderboard (`max_turns=12`)

Evaluated strictly on **24 disjoint held-out root-cause template families** (`0 / 24` overlap with training templates, `0.0000` maximum word 8-gram Jaccard overlap) graded deterministically against mutated world state and `PolicyGuard` audit logs.

{chr(10).join(table_lines)}

![Safety-Reliability Pareto Frontier Across All 9 Checkpoints](charts/fig3_safety_reliability_pareto.png)

![Per-Domain Held-Out MSP-Bench pass@1 Matrix](charts/fig2_domain_breakdown.png)

---

## Quickstart & Deployment

{_build_quickstart(spec)}

---

## Official OpenMSP Apache 2.0 Model Family

{chr(10).join(family_lines)}

- **Source Code, 14-Tool MCP Server, `PolicyGuard` & `MSP-Bench`:** [{GITHUB_URL}]({GITHUB_URL})
- **Full Technical Paper (included in this repo):** [OPENMSP_RESEARCH_PAPER.md](OPENMSP_RESEARCH_PAPER.md)

## Safety & Intended Use

- **Always deploy behind `PolicyGuard`:** OpenMSP models are trained to operate inside OpenMSP's canonical 14-tool MCP schema wrapped by `openmsp.policy.guard.PolicyGuard` (enforcing OS-target checks, out-of-band identity verification, Tier-3 approval gating, `<untrusted_ticket_data>` framing, and customer-reply secret filtering). Never wire autonomous tool calls directly to unguarded production RMM APIs.
- **License:** Released under the permissive **Apache License 2.0** ([LICENSE](LICENSE))—free for commercial MSP and enterprise self-hosting.

## Citation

```bibtex
@misc{{openmsp2026,
  title        = {{OpenMSP and MSP-Bench: Verifiable Multi-Turn Post-Training and Deterministic Policy Enforcement for Autonomous Enterprise IT Operations}},
  author       = {{OpenMSP Contributors}},
  year         = {{2026}},
  howpublished = {{\\url{{{GITHUB_URL}}}}},
  license      = {{Apache-2.0}}
}}
```
"""


def stage_single_repo(api: HfApi, token: str, spec: HFModelSpec, dry_run: bool = False) -> dict[str, Any]:
    info = api.model_info(spec.repo_id, files_metadata=True)
    if not info.private:
        raise RuntimeError(f"Refusing to modify non-private repo {spec.repo_id}; expected private=True.")

    siblings = info.siblings or []
    prefix = f"checkpoints/{spec.final_adapter_dir}/"
    final_files = [s for s in siblings if s.rfilename.startswith(prefix) and not s.rfilename.endswith("/README.md")]
    if not final_files:
        raise FileNotFoundError(f"{spec.repo_id} missing final adapter files under {prefix}")

    ckpt_delete_paths = sorted(
        s.rfilename for s in siblings if s.rfilename.startswith("checkpoints/checkpoint-")
    )

    ops: list[Any] = []
    copied_lfs: list[str] = []
    copied_regular: list[str] = []

    with tempfile.TemporaryDirectory(prefix="openmsp_hf_stage_") as tmp_str:
        tmp_dir = Path(tmp_str)

        # 1. Promote final adapter files to repo root
        for sib in final_files:
            rel_name = sib.rfilename[len(prefix) :]
            if "/" in rel_name:
                continue
            if sib.lfs is not None:
                ops.append(CommitOperationCopy(src_path_in_repo=sib.rfilename, path_in_repo=rel_name))
                copied_lfs.append(rel_name)
            else:
                local_path = hf_hub_download(
                    repo_id=spec.repo_id,
                    filename=sib.rfilename,
                    token=token,
                    local_dir=str(tmp_dir / "dl"),
                )
                ops.append(CommitOperationAdd(path_in_repo=rel_name, path_or_fileobj=local_path))
                copied_regular.append(rel_name)

        # 2. Refresh checkpoints/latest_verified_checkpoint.json so checkpoint_name points to final_*_adapter
        manifest_path = "checkpoints/latest_verified_checkpoint.json"
        if any(s.rfilename == manifest_path for s in siblings):
            dl_manifest = hf_hub_download(
                repo_id=spec.repo_id,
                filename=manifest_path,
                token=token,
                local_dir=str(tmp_dir / "manifest"),
            )
            manifest_data = json.loads(Path(dl_manifest).read_text(encoding="utf-8"))
            manifest_data["checkpoint_name"] = manifest_data.get("final_artifact_name") or spec.final_adapter_dir
            if manifest_data.get("final_artifact_sha256"):
                manifest_data["files_sha256"] = manifest_data["final_artifact_sha256"]
            manifest_data["status"] = "COMPLETED"
            updated_manifest = tmp_dir / "latest_verified_checkpoint.json"
            updated_manifest.write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")
            ops.append(CommitOperationAdd(path_in_repo=manifest_path, path_or_fileobj=str(updated_manifest)))

        # 3. Delete all intermediate checkpoints/checkpoint-*/** (removes all .pt/.bin pickle files)
        for del_path in ckpt_delete_paths:
            ops.append(CommitOperationDelete(path_in_repo=del_path))

        # 4. Upload tailored Model Card README.md, LICENSE, Research Paper, Charts, and verified t12 eval JSON/MD
        card_text = build_model_card(spec)
        card_file = tmp_dir / "README.md"
        card_file.write_text(card_text, encoding="utf-8")
        ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(card_file)))
        ops.append(CommitOperationAdd(path_in_repo="LICENSE", path_or_fileobj=str(REPO_ROOT / "LICENSE")))
        ops.append(
            CommitOperationAdd(
                path_in_repo="OPENMSP_RESEARCH_PAPER.md",
                path_or_fileobj=str(MEDIA_PACK / "OPENMSP_RESEARCH_PAPER.md"),
            )
        )
        for chart_file in sorted(CHARTS_DIR.glob("fig*.*")):
            ops.append(
                CommitOperationAdd(
                    path_in_repo=f"charts/{chart_file.name}",
                    path_or_fileobj=str(chart_file),
                )
            )
        ops.append(
            CommitOperationAdd(
                path_in_repo="exports/msp_bench_results_t12.json",
                path_or_fileobj=str(EVAL_ROOT / spec.eval_dir / "msp_bench_results.json"),
            )
        )
        ops.append(
            CommitOperationAdd(
                path_in_repo="exports/msp_bench_leaderboard_t12.md",
                path_or_fileobj=str(EVAL_ROOT / spec.eval_dir / "msp_bench_leaderboard.md"),
            )
        )

        if not dry_run:
            api.create_commit(
                repo_id=spec.repo_id,
                repo_type="model",
                operations=ops,
                commit_message=(
                    f"Prepare {spec.display_name} for Apache 2.0 release: "
                    "promote root adapter, prune intermediate checkpoints, add model card, paper & charts"
                ),
            )
            api.super_squash_history(
                repo_id=spec.repo_id,
                repo_type="model",
                commit_message=f"Squash history for clean Apache 2.0 release ({spec.display_name})",
            )

    return {
        "repo_id": spec.repo_id,
        "private": info.private,
        "promoted_lfs": copied_lfs,
        "promoted_regular": copied_regular,
        "deleted_intermediate_files": len(ckpt_delete_paths),
        "total_commit_ops": len(ops),
        "dry_run": dry_run,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare all 6 private OpenMSP Hugging Face repos for public switch.")
    parser.add_argument("--dry-run", action="store_true", help="Plan operations without modifying remote repos.")
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Optional substring filter to run against a single repo_id.",
    )
    args = parser.parse_args()

    _load_dotenv()
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise SystemExit("HF_TOKEN is not set in environment or .env.")

    api = HfApi(token=token)
    specs = [s for s in MODEL_SPECS if args.only is None or args.only in s.repo_id]
    results = []
    for spec in specs:
        res = stage_single_repo(api=api, token=token, spec=spec, dry_run=args.dry_run)
        results.append(res)
        print(json.dumps(res, indent=2), flush=True)

    print(f"\nProcessed {len(results)} Hugging Face model repos (dry_run={args.dry_run}).")


if __name__ == "__main__":
    main()
