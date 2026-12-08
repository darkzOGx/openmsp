# Setting Up OpenMSP on Colab AI Ultra + Antigravity (Zero-Interruption 24h Handoffs)

This runbook connects your local Antigravity environment to your **Google AI Ultra** Colab GPU pool (2,000 CU/month, 24h background execution) so long SFT and Multi-Turn GRPO runs survive session resets with zero lost steps.

---

## 1. Connect Antigravity to Google Colab

You can use either (or both) official integrations:

### Option A: Official Google Colab MCP Server (`googlecolab/colab-mcp`)
`colab-mcp` is configured in your global Antigravity MCP config (`C:/Users/haithem/.gemini/config/mcp_config.json`):

```json
{
  "mcpServers": {
    "colab-mcp": {
      "command": "C:/Users/haithem/AppData/Local/hermes/bin/uvx.exe",
      "args": [
        "git+https://github.com/googlecolab/colab-mcp"
      ]
    }
  }
}
```

Reload MCP servers in Antigravity via **Additional Options (...) > MCP Servers** so `colab-mcp` tools appear in your agent toolset.

### Option B: Official Google Colab Extension (`Google.colab`) in Antigravity IDE
1. Open `C:/Users/haithem/projects/openMSP` as your active workspace in Antigravity IDE.
2. Install the **Google Colab** (`Google.colab`) extension from Open VSX / VS Marketplace.
3. Open `notebooks/colab_runner.ipynb`, click **Select Kernel → Colab**, sign in with your **Google AI Ultra** account, and select **RTX PRO 6000 (96 GB)** (best CU/VRAM ratio at ~9.5 CU/hr) or **A100 (80 GB)**.

---

## 2. Configure Off-VM Checkpoint Storage (GCS + Hugging Face Hub Dual Mirror)

Colab VM disks (`/content`) are wiped at the 24h limit. OpenMSP syncs full trainer state (`adapter_model.safetensors`, `optimizer.pt`, `scheduler.pt`, `rng_state.pth`, `trainer_state.json`), final adapters (`final_sft_adapter`, `final_grpo_adapter`), and a SHA-256 `latest_verified_checkpoint.json` manifest using pure-Python SDKs (no local `gcloud` CLI required):

1. Create a private GCS bucket (e.g., `openmsp-checkpoints-<your-id>`).
2. Create a Hugging Face **write** token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
3. In Colab's **Secrets** sidebar (toggle **Notebook access** ON for each key so values persist across 24h runtime resets without editing cells):
   - `HF_TOKEN`: your Hugging Face write token
   - `OPENMSP_GCS_BUCKET`: `openmsp-checkpoints-<your-id>`
   - `OPENMSP_HF_REPO`: `<your-hf-handle>/openmsp`
   - `GITHUB_TOKEN` *(while `darkzOGx/openmsp` is private during training)*: a fine-grained GitHub PAT scoped strictly to `darkzOGx/openmsp` (**Contents: Read-only**). Cell 2 injects it ephemerally via `GIT_CONFIG_*` `http.https://github.com/.extraheader` (never saved in `.git/config` or logged in command tracebacks), and continues working unchanged once the repo is made public.
   - Optional: `OPENMSP_MODEL_KEY` (`"qwen3-8b"` or `"gemma4-12b"`), `OPENMSP_MAX_HOURS` (`"22.5"`)
4. Cell 2 automatically clones `https://github.com/darkzOGx/openmsp.git` (override via `OPENMSP_REPO_URL` if needed).

> **Why dual-mirror (GCS + Hugging Face Hub)?** Colab writes atomically to both stores, while a local Windows Antigravity `/schedule` watcher can poll `latest_verified_checkpoint.json` from Hugging Face Hub using `HF_TOKEN` without needing local `gcloud` credentials.

---

## 3. Run the 15-Minute `L4` Smoke Test & Handoff Drill (~1 CU)

Before burning high-end GPU units, verify live end-to-end resume on a cheap `L4` (24 GB, ~1.6 CU/hr).

### Option 1: Directly in `notebooks/colab_runner.ipynb`
- **Session 1 (Force Handoff):** Set `OPENMSP_SMOKE_TEST="1"` and `OPENMSP_SMOKE_FORCE_HANDOFF="1"` in Colab Secrets (or Cell 1), then click **Run All**. Cell 3 pauses at `0.02h` (~72s), syncs `HANDOFF_READY` to GCS + HF Hub, and Cell 4 cleanly skips.
- **Session 2 (Fresh Runtime Resume):** Disconnect and delete the Colab runtime, attach a fresh `L4` runtime, unset `OPENMSP_SMOKE_FORCE_HANDOFF` (keep `OPENMSP_SMOKE_TEST="1"`), and click **Run All**. Cell 3 SHA-256-verifies and resumes `step N -> 40`, uploads `final_sft_adapter` with `status: "COMPLETED"`, and hands off cleanly to Cell 4 (`--max-steps 10 --no-gguf`).

### Option 2: CLI Smoke Drill in a Colab Terminal / Cell
*(Recommended: run Cells 1–2 of `notebooks/colab_runner.ipynb` first so `GITHUB_TOKEN` private cloning and `[train]` installation are handled safely without exposing tokens in shell history, or set `GIT_CONFIG_*` auth when cloning while private.)*
```bash
# While darkzOGx/openmsp is private, pass a read-only fine-grained PAT via GIT_CONFIG_*:
B64=$(printf 'x-access-token:%s' "$GITHUB_TOKEN" | base64 -w0)
GIT_TERMINAL_PROMPT=0 GIT_CONFIG_COUNT=1 \
  GIT_CONFIG_KEY_0=http.https://github.com/.extraheader \
  GIT_CONFIG_VALUE_0="AUTHORIZATION: basic $B64" \
  git clone https://github.com/darkzOGx/openmsp.git /content/openmsp
pip install -q uv && uv pip install --system -e "/content/openmsp[train]"
openmsp-datagen --split train --count 60 --verify-decontamination --output /content/openmsp/data/artifacts/sft_smoke.jsonl

# Session 1: Forces a graceful stop after ~1.2 minutes (0.02h) and syncs HANDOFF_READY
python -m openmsp.train.sft_train \
  --model qwen3-8b \
  --dataset /content/openmsp/data/artifacts/sft_smoke.jsonl \
  --output-dir /content/checkpoints/sft_smoke \
  --run-id openmsp-sft-smoke \
  --max-steps 40 \
  --max-hours 0.02 \
  --gcs-bucket "$OPENMSP_GCS_BUCKET" \
  --hf-repo "$OPENMSP_HF_REPO-smoke" \
  --resume auto
```

Disconnect and delete the Colab runtime, attach a fresh runtime, and run the **exact same command** with `--max-hours 22.5`:
- `auto_resume_checkpoint()` downloads the latest checkpoint, verifies every file's SHA-256 hash against `latest_verified_checkpoint.json`, resumes from `step N -> 40`, uploads `final_sft_adapter`, and marks `status: "COMPLETED"`.
- Running the command a third time on a fresh VM detects `status: "COMPLETED"` and restores `final_sft_adapter` in seconds without re-training.

---

## 4. Monitor Multi-Session Runs from Antigravity with `/schedule`

Use Antigravity's `/schedule` slash command to set a recurring check (e.g., every 4 hours) that inspects `latest_verified_checkpoint.json` in Hugging Face Hub or GCS:
- While `status == "IN_PROGRESS"`: logs current `global_step` and `elapsed_hours`.
- When `status == "HANDOFF_READY"` (triggered cleanly at hour 22.5): notifies you immediately so you can re-attach a fresh Colab runtime and click **Run All** on `notebooks/colab_runner.ipynb` (or trigger via `colab-mcp`).
- When `status == "COMPLETED"`: runs `openmsp-bench --trials 4` against the exported checkpoint to populate the leaderboard in `README.md` and `docs/TECHNICAL_REPORT.md`.
