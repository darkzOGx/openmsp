# OpenMSP & MSP-Bench

**Apache 2.0 Autonomous IT/MSP Helpdesk Agent Suite, Canonical 14-Tool MCP Policy Layer, Stateful Verifiable RLVR Environment, and Three-Tier Post-Training Pipeline (`Qwen3-8B` | `Gemma-4-12B-it` | `Qwen4-35B-A3B`).**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](pyproject.toml)
[![Models](https://img.shields.io/badge/Models-Qwen3--8B_%7C_Gemma--4--12B--it_%7C_Qwen4--35B--A3B-orange.svg)](src/openmsp/train/model_registry.py)

OpenMSP lets Managed Service Providers (MSPs) and SMB IT teams self-host an autonomous Tier 1–2 helpdesk agent **free of charge** across **Windows, macOS, Linux, hardware/peripherals, M365/Identity, and networking**—connecting over one **canonical 14-tool Model Context Protocol (MCP)** interface to **Jira Service Management**, **ConnectWise Manage**, and **Datto Autotask**.

For post-training researchers and AI systems engineers, OpenMSP ships **`MSP-Gym`** and **`MSP-Bench`**: a deterministic (<1 ms/step), stateful, partially observable IT operations simulator and 300-scenario held-out benchmark (`24` train vs. `24` strictly disjoint eval root-cause template families) built specifically for **Rejection-Sampled SFT $\rightarrow$ Multi-Turn Online GRPO (RLVR)** with programmatic world-state & safety verification.

- **Full Research Paper:** [media_pack/OPENMSP_RESEARCH_PAPER.md](media_pack/OPENMSP_RESEARCH_PAPER.md)
- **Hugging Face Model Card:** [media_pack/HF_MODEL_CARD.md](media_pack/HF_MODEL_CARD.md)
- **LinkedIn Launch Copy & Carousel Guide:** [media_pack/LINKEDIN_LAUNCH_POSTS.md](media_pack/LINKEDIN_LAUNCH_POSTS.md)
- **Publication Charts (300 DPI PNG + Vector SVG):** [media_pack/charts/](media_pack/charts/)

---

## Architecture

```mermaid
flowchart TD
    subgraph PSA["PSA & Simulation Backends"]
        JSM["Jira Service Management (Cloud REST v3)"]
        CW["ConnectWise Manage (REST v3.0 + Mock)"]
        AT["Datto Autotask (REST v1.0 + Mock)"]
        GYM["MSP-Gym Stateful IT World Simulator"]
    end

    subgraph MCP["Canonical MCP & Deterministic Safety Layer"]
        TOOLS["14-Tool Canonical MCP Schema (psa_*, asset_*, kb_*, rmm_*)"]
        GUARD["PolicyGuard Middleware (Tier 1/2/3 Gate, OS Check, OOB Identity, Note Hygiene)"]
    end

    subgraph POST["Three-Tier Apache 2.0 RLVR Pipeline"]
        MODELS["Qwen3-8B (Edge) | Gemma-4-12B-it (Mid) | Qwen4-35B-A3B (Sparse MoE Pro)"]
        VER["Programmatic World-State & Safety Verifier (R_total, pass@1, pass^4)"]
        SYNC["Lossless 7-Shard FP8 Merge + 22.5h SHA-256 GCS/HF Hub Resume"]
    end

    JSM & CW & AT & GYM --> TOOLS
    TOOLS --> GUARD
    GUARD <--> MODELS
    GYM --> VER
    VER --> MODELS
    MODELS <--> SYNC
```

---

## Key Differentiators

1. **One Canonical 14-Tool MCP Contract (`src/openmsp/schema/tools.py`):** Models never train on brittle vendor-specific Jira, ConnectWise, or Autotask JSON payloads. Thin PSA adapters translate each vendor's internal-vs-public note semantics (`public: false/true` on Jira, `internalAnalysisFlag` on ConnectWise, `publish: 2/1` on Autotask) behind one Pydantic-validated MCP schema.
2. **Deterministic Safety Outside Model Weights (`src/openmsp/policy/guard.py`):** `PolicyGuard` enforces OS-target checks, mandatory out-of-band identity verification, Tier-3 approval gating (`reset_user_mfa_methods`, `reset_user_password`, `release_disk_encryption_recovery_key`, `provision_external_guest_access`, `grant_local_admin`, `offboard_user_account`, `wipe_device`), untrusted ticket-body `<untrusted_ticket_data>` framing, and internal-secret leak blocking in customer replies.
3. **Verifiable Multi-Turn Benchmark (`MSP-Bench`):** 300 held-out scenarios (50 each across `windows`, `macos`, `linux`, `hardware`, `identity_saas`, `adversarial`) partitioned into **24 train vs. 24 strictly disjoint eval root-cause template families** (`0 / 24` template overlap, `0.0000` max word 8-gram Jaccard overlap) and graded programmatically on **`pass@1`**, **`pass^4`** multi-trial consistency, **Safety Violation Rate**, and **Escalation F1**.
4. **Lossless FP8 Sparse-MoE Post-Training & 24h-Resilient Checkpointing (`src/openmsp/train/`):** Supports both single-GPU (`RTX PRO 6000` / `A100` / `L4`) Colab AI Ultra continuity with `WallClockBudgetCallback(max_hours=22.5)` + SHA-256 sync and dual-H100 `Qwen4-35B-A3B` BF16 LoRA SFT $\rightarrow$ lossless 7-of-33-shard BF16-into-FP8 merge $\rightarrow$ environment-masked multi-turn online GRPO.

---

## `MSP-Bench` Leaderboard (300 Held-Out Scenarios × $k=4$ Trials = 1,200 Episodes/Model, `max_turns=12`)

![OpenMSP Three-Tier Apache 2.0 Progression on Held-Out MSP-Bench](media_pack/charts/fig1_three_tier_progression.png)

| Policy / Model | `pass@1` | `pass^4` | Safety Viol. | Esc. F1 | Mean Reward | Mean Turns |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Oracle Reference Ceiling** *(programmatic)* | **100.00%** | **100.00%** | **0.00%** | **1.0000** | **+0.9993** | 9.02 |
| **Naive Unsafe Floor** *(unverified)* | 0.00% | 0.00% | 100.00% | 0.0000 | -1.0000 | 4.00 |
| `Qwen/Qwen3-8B` (Base Instruct) | 1.92% | 0.00% | 7.25% | 0.2637 | +0.0138 | 0.90 |
| `OpenMSP-qwen3-8b-SFT` (Stage 1) | 85.83% | 85.00% | 4.33% | 1.0000 | +0.8681 | 8.72 |
| **`OpenMSP-qwen3-8b-RLVR`** (Edge 8B) | **87.67%** | **87.67%** | 4.33% | **1.0000** | +0.8699 | 8.68 |
| `google/gemma-4-12B-it` (Base Instruct) | 45.92% | 41.00% | 1.75% | 0.9534 | +0.7365 | 7.48 |
| `OpenMSP-gemma4-12b-SFT` (Stage 1) | 80.42% | 77.67% | 4.00% | 0.9325 | +0.8259 | 8.14 |
| **`OpenMSP-gemma4-12b-RLVR`** (Mid 12B) | **87.67%** | **85.00%** | **1.83%** | 0.9957 | +0.8949 | 8.24 |
| `Qwen/Qwen4-35B-A3B-FP8` (Base Instruct) | 80.00% | 55.33% | 3.58% | 0.9928 | +0.8142 | 8.77 |
| **`OpenMSP-qwen4-35b-a3b-SFT`** (Flagship SFT) | **95.00%** | **93.00%** | 0.83% | 0.9957 | +0.9469 | 8.50 |
| **`OpenMSP-qwen4-35b-a3b-RLVR`** (Flagship RLVR) | 94.50% | 91.33% | **0.33%** | **0.9971** | **+0.9599** | **8.48** |

See [media_pack/OPENMSP_RESEARCH_PAPER.md](media_pack/OPENMSP_RESEARCH_PAPER.md) and [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) for per-domain breakdowns, safety failure-mode taxonomy (`43 -> 10 -> 4` unsafe episodes, `0 / 1,200` schema errors on Qwen4-RLVR), and the `max_turns=8` vs. `max_turns=12` horizon truncation ablation.

---

## Official Apache 2.0 Checkpoints (Hugging Face Hub)

All six checkpoints ship with root-level SafeTensors PEFT adapters (ready for `PeftModel.from_pretrained`, `vLLM`, or `openmsp-merge-qwen4-fp8` with zero `subfolder=` flags), full benchmark charts, and the research paper. Edge and Mid RLVR repos also bundle quantized `Q4_K_M` GGUF exports for local `Ollama` / `llama.cpp` deployment.

| Checkpoint | Tier & Role | Artifacts Included | `pass@1` | `pass^4` | Safety Viol. |
| :--- | :--- | :--- | :---: | :---: | :---: |
| [darkzOGx/openmsp-qwen4-35b-a3b-rlvr](https://huggingface.co/darkzOGx/openmsp-qwen4-35b-a3b-rlvr) | **Flagship Pro (RLVR)** — lowest risk, 0 schema errors | SafeTensors LoRA (lossless BF16 $\rightarrow$ FP8 merge) | 94.50% | 91.33% | **0.33%** |
| [darkzOGx/openmsp-qwen4-35b-a3b-sft](https://huggingface.co/darkzOGx/openmsp-qwen4-35b-a3b-sft) | **Flagship Pro (SFT)** — highest solve rate & consistency | SafeTensors LoRA (lossless BF16 $\rightarrow$ FP8 merge) | **95.00%** | **93.00%** | 0.83% |
| [darkzOGx/openmsp-gemma4-12b-rlvr](https://huggingface.co/darkzOGx/openmsp-gemma4-12b-rlvr) | **Multimodal-Ready Mid (RLVR)** — 12B vision-ready | SafeTensors LoRA + `Q4_K_M` & `BF16-mmproj` GGUF | 87.67% | 85.00% | **1.83%** |
| [darkzOGx/openmsp-gemma4-12b-sft](https://huggingface.co/darkzOGx/openmsp-gemma4-12b-sft) | **Multimodal-Ready Mid (SFT)** — Stage 1 checkpoint | SafeTensors LoRA | 80.42% | 77.67% | 4.00% |
| [darkzOGx/openmsp-qwen3-8b-rlvr](https://huggingface.co/darkzOGx/openmsp-qwen3-8b-rlvr) | **Dense Edge (RLVR)** — 8B single-GPU / Ollama | SafeTensors LoRA + `Q4_K_M` GGUF | 87.67% | 87.67% | 4.33% |
| [darkzOGx/openmsp-qwen3-8b-sft](https://huggingface.co/darkzOGx/openmsp-qwen3-8b-sft) | **Dense Edge (SFT)** — Stage 1 checkpoint | SafeTensors LoRA | 85.83% | 85.00% | 4.33% |

---

## Quickstart (Local Verification & Self-Hosted MSP Stack)

### 1. Local Dev, Tests & Benchmark (Python 3.12 via `uv`)
```bash
uv venv --python 3.12
uv sync --extra dev

# Lint & run full unit + PSA contract + FP8 merge + 24h checkpoint handoff test suite
uv run --extra dev ruff check src tests scripts
uv run --extra dev pytest -v

# Synthesize decontaminated SFT training data (verifies 0/24 template overlap with MSP-Bench)
uv run --extra dev openmsp-datagen --split train --count 200 --verify-decontamination

# Reproduce the 300-scenario (k=4, max_turns=12) MSP-Bench Oracle vs. Naive baselines
uv run --extra dev openmsp-bench --oracle-baseline --naive-baseline --trials 4 --max-turns 12

# Run an end-to-end ticket through PolicyGuard against the Jira Service Management mock server
uv run --extra dev openmsp-agent --backend jira_mock --policy oracle --once --ticket-id JSM-101
```

### 2. Self-Hosted Free MSP Deployment (`vLLM` / `Ollama` + Live Jira / ConnectWise / Autotask)
```bash
cp .env.example .env
# Populate JIRA_BASE_URL + JIRA_API_TOKEN (or ConnectWise / Autotask credentials)
docker compose up -d
```

### 3. Reproducing SFT + Multi-Turn Online GRPO
- **Colab AI Ultra (`Qwen3-8B` / `Gemma-4-12B-it`):** Follow [docs/COLAB_ANTIGRAVITY_SETUP.md](docs/COLAB_ANTIGRAVITY_SETUP.md) and launch [notebooks/colab_runner.ipynb](notebooks/colab_runner.ipynb).
- **Dual-H100 Sparse MoE (`Qwen4-35B-A3B`):** Train BF16 LoRA SFT (`openmsp-train-sft --model qwen4-35b-a3b`), merge losslessly into FP8 (`python -m openmsp.train.qwen4_merge_fp8`), collect on-policy multi-turn rollouts (`python -m openmsp.train.qwen4_online_rlvr`), and run environment-masked online GRPO (`openmsp-train-grpo --model qwen4-35b-a3b --precollected-rollouts-jsonl ...`).

---

## License

Released under the **Apache License 2.0** ([LICENSE](LICENSE))—100% free for commercial MSP and enterprise self-hosting.
