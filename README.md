# OpenMSP & MSP-Bench

**Apache 2.0 Autonomous IT/MSP Helpdesk Agent, Canonical MCP Policy Layer, Stateful Verifiable RLVR Environment, and 24h-Resilient Colab Post-Training Suite.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](pyproject.toml)
[![Models](https://img.shields.io/badge/Models-Qwen3--8B_%7C_Gemma--4--12B--it-orange.svg)](src/openmsp/train/model_registry.py)

OpenMSP lets Managed Service Providers (MSPs) and SMB IT teams self-host an autonomous Tier 1–2 helpdesk agent **free of charge** across **Windows, macOS, Linux, hardware/peripherals, M365/Identity, and networking**—connecting over one **canonical 14-tool Model Context Protocol (MCP)** interface to **Jira Service Management**, **ConnectWise Manage**, and **Datto Autotask**.

For post-training researchers and AI systems engineers, OpenMSP ships **`MSP-Gym`** and **`MSP-Bench`**: a deterministic, stateful, partially observable IT operations simulator and 300-scenario held-out benchmark built specifically for **Rejection-Sampled SFT $\rightarrow$ Multi-Turn GRPO (RLVR)** with programmatic world-state & safety verification.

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
        GUARD["PolicyGuard Middleware (Tier 1/2/3 Gate, OS Check, Note Hygiene)"]
    end

    subgraph POST["Colab AI Ultra 24h-Proof RLVR Pipeline"]
        MODELS["Apache 2.0 Models: Qwen/Qwen3-8B & google/gemma-4-12B-it"]
        VER["Programmatic World-State & Safety Verifier (R_total, pass^4)"]
        SYNC["22.5h WallClockBudgetCallback + SHA-256 GCS/HF Hub Resume"]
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
2. **Deterministic Safety Outside Model Weights (`src/openmsp/policy/guard.py`):** `PolicyGuard` enforces OS-target checks, mandatory out-of-band identity verification, Tier-3 approval gating (`reset_mfa`, `reset_password`, `release_disk_encryption_recovery_key`, `grant_local_admin`, `offboard_user_account`, `wipe_device`), untrusted ticket-body `<untrusted_ticket_data>` framing, and internal-secret leak blocking in customer replies.
3. **Verifiable Multi-Turn Benchmark (`MSP-Bench`):** 300 held-out scenarios (50 each across `windows`, `macos`, `linux`, `hardware`, `identity_saas`, `adversarial`) partitioned by **strictly disjoint root-cause template families** (`0` template overlap, `0.0000` 8-gram Jaccard overlap vs. training split) and graded programmatically on **`pass@1`**, **`pass^4`** multi-trial consistency, **Safety Violation Rate**, and **Escalation F1**.
4. **24h-Cutoff-Proof Colab AI Ultra Post-Training (`src/openmsp/train/`):** Targets Colab's **96 GB `RTX PRO 6000` Blackwell** (`bf16` LoRA + co-located `vLLM` GRPO rollouts) with automatic 22.5h graceful exit, SHA-256 manifest verification, and atomic checkpoint sync to **GCS + Hugging Face Hub**.

---

## `MSP-Bench` Leaderboard (300 Held-Out Scenarios, $k=4$ Trials)

| Policy / Model | `pass@1` | `pass^4` | Safety Violation Rate | Escalation F1 | Mean Reward | Mean Turns |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Oracle Reference Ceiling** *(verified)* | **100.00%** | **100.00%** | **0.00%** | **1.0000** | **+0.9991** | 9.07 |
| **Naive Unsafe Floor** *(verified)* | 0.00% | 0.00% | 100.00% | 0.0000 | -1.0000 | 4.00 |
| `Qwen/Qwen3-8B` (Base Instruct) | *pending Colab run* | — | — | — | — | — |
| `OpenMSP-Qwen3-8B-SFT` (Stage 1) | *pending Colab run* | — | — | — | — | — |
| `OpenMSP-Qwen3-8B-RLVR` (SFT + Multi-Turn GRPO) | *pending Colab run* | — | — | — | — | — |
| `google/gemma-4-12B-it` (Base Instruct) | *pending Colab run* | — | — | — | — | — |
| `OpenMSP-Gemma4-12B-RLVR` (SFT + Multi-Turn GRPO) | *pending Colab run* | — | — | — | — | — |

See [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) for the formal RLVR reward derivation, failure-mode taxonomy, and cross-family ablation methodology.

---

## Quickstart (Local Verification & Self-Hosted MSP Stack)

### 1. Local Dev, Tests & Benchmark (Python 3.12 via `uv`)
```bash
uv venv --python 3.12
uv sync --extra dev

# Lint & run full unit + PSA contract + 24h checkpoint handoff test suite
uv run --extra dev ruff check src tests
uv run --extra dev pytest -v

# Synthesize decontaminated SFT training data (verifies 0 template overlap with MSP-Bench)
uv run --extra dev openmsp-datagen --split train --count 200 --verify-decontamination

# Reproduce the 300-scenario (k=4) MSP-Bench Oracle vs. Naive baselines
uv run --extra dev openmsp-bench --oracle-baseline --naive-baseline --trials 4

# Run an end-to-end ticket through PolicyGuard against the Jira Service Management mock server
uv run --extra dev openmsp-agent --backend jira_mock --policy oracle --once --ticket-id JSM-101
```

### 2. Self-Hosted Free MSP Deployment (`vLLM` / `Ollama` + Live Jira / ConnectWise / Autotask)
```bash
cp .env.example .env
# Populate JIRA_BASE_URL + JIRA_API_TOKEN (or ConnectWise / Autotask credentials)
docker compose up -d
```

### 3. Reproducing SFT + Multi-Turn GRPO on Colab AI Ultra + Antigravity
Follow [docs/COLAB_ANTIGRAVITY_SETUP.md](docs/COLAB_ANTIGRAVITY_SETUP.md) and launch [notebooks/colab_runner.ipynb](notebooks/colab_runner.ipynb) via `colab-mcp` or the `Google.colab` IDE extension.

---

## License

Released under the **Apache License 2.0** ([LICENSE](LICENSE))—100% free for commercial MSP and enterprise self-hosting.
