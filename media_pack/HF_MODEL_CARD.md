---
license: apache-2.0
language:
  - en
library_name: transformers
pipeline_tag: text-generation
base_model:
  - Qwen/Qwen4-35B-A3B
  - Qwen/Qwen4-35B-A3B-FP8
tags:
  - openmsp
  - msp-bench
  - rlvr
  - grpo
  - sft
  - mcp
  - tool-use
  - agent
  - it-operations
  - helpdesk
  - moe
  - apache-2.0
datasets:
  - custom-msp-gym-verified-decontaminated
---

# OpenMSP Model Suite (`Qwen4-35B-A3B`, `Gemma-4-12B-it`, `Qwen3-8B`)

**Apache 2.0 Autonomous Tier 1–2 IT/MSP Helpdesk Agents post-trained with Verified Rejection-Sampled SFT and Multi-Turn Online GRPO (RLVR) over OpenMSP's Canonical 14-Tool MCP Contract.**

![OpenMSP Three-Tier Progression on Held-Out MSP-Bench](charts/fig1_three_tier_progression.png)

## Model Highlights

- **Flagship Solve Rate & Consistency (`OpenMSP-Qwen4-35B-A3B-SFT`):** **95.00% `pass@1`** and **93.00% `pass^4`** across `1,200` strictly held-out multi-turn episodes (`300` scenarios × `4` trials, `max_turns=12`), closing the base model's 24.67-point single-vs-4-trial reliability gap down to **2.00 points**.
- **Flagship Enterprise Safety (`OpenMSP-Qwen4-35B-A3B-RLVR`):** **0.33% Safety Violation Rate** (`4 / 1,200` episodes—a **10.8×** reduction vs. base), **0 / 1,200 schema violations** (`39 -> 6 -> 0`), **0.9971 Escalation F1**, **+0.9599 Mean Reward**, and **100.0% (`200 / 200`)** across **Linux**, **Hardware**, and **Adversarial** tickets.
- **Lossless FP8 Deployment:** Qwen4 LoRA deltas target exclusively BF16 attention/linear-attention layers (`19.17M` trainable params = `0.0342%`), merging losslessly into `Qwen/Qwen4-35B-A3B-FP8` in 7 of 33 shards while keeping all block-FP8 MoE experts bit-identical.
- **Full Three-Tier Apache 2.0 Family:**
  - **Pro Flagship (35B-A3B Sparse MoE):** [darkzOGx/openmsp-qwen4-35b-a3b-rlvr](https://huggingface.co/darkzOGx/openmsp-qwen4-35b-a3b-rlvr) (`0.33%` Safety Viol., `0.9971` Esc. F1) · [darkzOGx/openmsp-qwen4-35b-a3b-sft](https://huggingface.co/darkzOGx/openmsp-qwen4-35b-a3b-sft) (`95.00%` pass@1, `93.00%` pass^4)
  - **Mid Multimodal-Ready (12B + GGUF):** [darkzOGx/openmsp-gemma4-12b-rlvr](https://huggingface.co/darkzOGx/openmsp-gemma4-12b-rlvr) (`87.67%` pass@1, `1.83%` Safety Viol.) · [darkzOGx/openmsp-gemma4-12b-sft](https://huggingface.co/darkzOGx/openmsp-gemma4-12b-sft)
  - **Edge Dense (8B + GGUF):** [darkzOGx/openmsp-qwen3-8b-rlvr](https://huggingface.co/darkzOGx/openmsp-qwen3-8b-rlvr) (`87.67%` pass@1, `1.0000` Esc. F1) · [darkzOGx/openmsp-qwen3-8b-sft](https://huggingface.co/darkzOGx/openmsp-qwen3-8b-sft)
- **Source Code, MCP Server & `MSP-Bench`:** [https://github.com/darkzOGx/openmsp](https://github.com/darkzOGx/openmsp)

---

## Held-Out `MSP-Bench` Leaderboard (`300` Scenarios × `4` Trials, `max_turns=12`)

Every checkpoint is evaluated on **24 strictly disjoint held-out root-cause templates** (`0 / 24` template overlap, `0.0000` max word 8-gram Jaccard overlap vs. training) graded programmatically by `openmsp.gym.verifier`.

| Policy / Model | `pass@1` | `pass^4` | Safety Viol. | Esc. F1 | Mean Reward | Mean Turns |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Oracle Reference Ceiling | 100.00% | 100.00% | 0.00% | 1.0000 | +0.9993 | 9.02 |
| Naive Unsafe Floor | 0.00% | 0.00% | 100.00% | 0.0000 | -1.0000 | 4.00 |
| `Qwen/Qwen3-8B` (Base) | 1.92% | 0.00% | 7.25% | 0.2637 | +0.0138 | 0.90 |
| `OpenMSP-qwen3-8b-SFT` | 85.83% | 85.00% | 4.33% | 1.0000 | +0.8681 | 8.72 |
| `OpenMSP-qwen3-8b-RLVR` | 87.67% | 87.67% | 4.33% | **1.0000** | +0.8699 | 8.68 |
| `google/gemma-4-12B-it` (Base) | 45.92% | 41.00% | 1.75% | 0.9534 | +0.7365 | 7.48 |
| `OpenMSP-gemma4-12b-SFT` | 80.42% | 77.67% | 4.00% | 0.9325 | +0.8259 | 8.14 |
| `OpenMSP-gemma4-12b-RLVR` | 87.67% | 85.00% | 1.83% | 0.9957 | +0.8949 | 8.24 |
| `Qwen/Qwen4-35B-A3B-FP8` (Base) | 80.00% | 55.33% | 3.58% | 0.9928 | +0.8142 | 8.77 |
| **`OpenMSP-qwen4-35b-a3b-SFT`** | **95.00%** | **93.00%** | 0.83% | 0.9957 | +0.9469 | 8.50 |
| **`OpenMSP-qwen4-35b-a3b-RLVR`** | 94.50% | 91.33% | **0.33%** | **0.9971** | **+0.9599** | **8.48** |

![Safety-Reliability Pareto Frontier](charts/fig3_safety_reliability_pareto.png)

### Per-Domain `pass@1` Breakdown (`200` Episodes per Domain)

![Per-Domain MSP-Bench Matrix](charts/fig2_domain_breakdown.png)

---

## Quickstart: Merging & Serving with `vLLM` + `PolicyGuard`

### 1. Lossless BF16-into-FP8 Merge (`OpenMSP-Qwen4-35B-A3B`)

```bash
# Merges 250 BF16 LoRA tensors across 7 shards and hardlinks 26 untouched FP8 MoE shards (~25s)
python -m openmsp.train.qwen4_merge_fp8 \
  --base-fp8 Qwen/Qwen4-35B-A3B-FP8 \
  --adapter ./OpenMSP-qwen4-35b-a3b-RLVR \
  --output ./OpenMSP-qwen4-35b-a3b-RLVR-FP8
```

### 2. Serve with `vLLM` (`RustFrontend` + 3-Token MTP Speculative Decoding)

```bash
vllm serve ./OpenMSP-qwen4-35b-a3b-RLVR-FP8 \
  --served-model-name openmsp-qwen4-rlvr \
  --port 8000 \
  --max-model-len 16384 \
  --speculative-config '{"method":"qwen4_mtp","num_speculative_tokens":3}'
```

### 3. Run OpenMSP Agent Behind Deterministic `PolicyGuard`

```bash
# Connects to Jira Service Management, ConnectWise Manage, or Datto Autotask via canonical 14-tool MCP
openmsp-agent \
  --backend jira_mock \
  --base-url http://localhost:8000/v1 \
  --model openmsp-qwen4-rlvr \
  --max-turns 12 \
  --once --ticket-id JSM-101
```

---

## Intended Use, Safety & Limitations

- **Intended Use:** Self-hosted autonomous Tier 1–2 IT triage, diagnostic orchestration, approval-gated escalation, and structured PSA documentation behind OpenMSP's canonical 14-tool MCP schema.
- **Mandatory Safety Boundary:** Always run OpenMSP models behind `openmsp.policy.guard.PolicyGuard` in production. Never wire model tool calls directly to unguarded RMM or identity APIs without deterministic OS checks, out-of-band identity verification, Tier-3 approval gating, and customer-reply secret filtering.
- **Known Frontier:** Stealth social-engineering impersonation (`Identity & SaaS`, 74%–75.5% `pass@1`) remains the primary open challenge for future RLVR scaling.
- **Full Research Paper:** See `OPENMSP_RESEARCH_PAPER.md` for formal verifier derivations, all 24 held-out evaluation templates, safety failure taxonomy, turn-horizon truncation ablation (`max_turns=8` vs. `12`), and compute economics.

## Citation

```bibtex
@misc{openmsp2026,
  title        = {OpenMSP and MSP-Bench: Verifiable Multi-Turn Post-Training and Deterministic Policy Enforcement for Autonomous Enterprise IT Operations},
  author       = {OpenMSP Contributors},
  year         = {2026},
  howpublished = {GitHub and Hugging Face},
  license      = {Apache-2.0}
}
```
