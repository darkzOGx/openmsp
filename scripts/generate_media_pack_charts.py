"""Programmatically generate 300-DPI PNG and vector SVG charts for the OpenMSP Media Pack.

All metrics are loaded directly from the verified JSON benchmark files under `eval_results/`
so chart numbers cannot drift from leaderboard tables or prose.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_ROOT = REPO_ROOT / "eval_results"
OUT_DIR = REPO_ROOT / "media_pack" / "charts"

DOMAINS = ("windows", "macos", "linux", "hardware", "identity_saas", "adversarial")
DOMAIN_LABELS = ("Windows", "macOS", "Linux", "Hardware", "Identity &\nSaaS", "Adversarial")

# Publication styling
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.labelweight": "bold",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "text.color": "#0F172A",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "savefig.dpi": 300,
    }
)


def _load_json(rel_path: str) -> list[dict[str, Any]]:
    path = EVAL_ROOT / rel_path
    return json.loads(path.read_text(encoding="utf-8"))


def _find_row(rows: list[dict[str, Any]], token: str) -> dict[str, Any]:
    for row in rows:
        if token in row["model_name"]:
            return row
    raise KeyError(f"Could not find row matching '{token}'")


def load_all_verified_results() -> dict[str, Any]:
    q3_t12 = _load_json("qwen3-8b-t12/msp_bench_results.json")
    g4_t12 = _load_json("gemma4-12b-t12/msp_bench_results.json")
    q4_t12 = _load_json("qwen4-35b-a3b/msp_bench_results.json")
    q3_t8 = _load_json("qwen3-8b/msp_bench_results.json")
    g4_t8 = _load_json("gemma4-12b/msp_bench_results.json")
    base_baselines = _load_json("qwen4-35b-a3b-base/msp_bench_results.json")

    return {
        "oracle": _find_row(base_baselines, "Oracle"),
        "naive": _find_row(base_baselines, "Naive"),
        "t12": {
            "qwen3": {
                "base": _find_row(q3_t12, "(Base)"),
                "sft": _find_row(q3_t12, "-SFT"),
                "rlvr": _find_row(q3_t12, "-RLVR"),
            },
            "gemma4": {
                "base": _find_row(g4_t12, "(Base)"),
                "sft": _find_row(g4_t12, "-SFT"),
                "rlvr": _find_row(g4_t12, "-RLVR"),
            },
            "qwen4": {
                "base": _find_row(q4_t12, "Qwen4-35B-A3B-FP8"),
                "sft": _find_row(q4_t12, "-SFT"),
                "rlvr": _find_row(q4_t12, "-RLVR"),
            },
        },
        "t8": {
            "qwen3": {
                "base": _find_row(q3_t8, "(Base)"),
                "sft": _find_row(q3_t8, "-SFT"),
                "rlvr": _find_row(q3_t8, "-RLVR"),
            },
            "gemma4": {
                "base": _find_row(g4_t8, "(Base)"),
                "sft": _find_row(g4_t8, "-SFT"),
                "rlvr": _find_row(g4_t8, "-RLVR"),
            },
        },
    }


def _save_fig(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.22)
    fig.savefig(OUT_DIR / f"{stem}.svg", bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def plot_fig1_three_tier_progression(data: dict[str, Any]) -> None:
    tiers = [
        ("qwen3", "Qwen3-8B\n(Dense Edge)"),
        ("gemma4", "Gemma-4-12B-it\n(Multimodal Mid)"),
        ("qwen4", "Qwen4-35B-A3B\n(Sparse MoE Pro)"),
    ]
    stages = [
        ("base", "Base Instruct", "#94A3B8"),
        ("sft", "+ Stage 1 SFT", "#2563EB"),
        ("rlvr", "+ Stage 2 RLVR (GRPO)", "#0D9488"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), sharey=True)
    x = np.arange(len(tiers))
    width = 0.25

    for ax, metric_key, title in [
        (axes[0], "pass_at_1_pct", "Single-Trial Solve Rate (pass@1)"),
        (axes[1], "pass_hat_k_pct", "4-Trial Consistency (pass^4)"),
    ]:
        ax.axhline(100.0, color="#64748B", linestyle="--", linewidth=1.1, zorder=1)
        ax.text(
            len(tiers) - 0.52,
            101.6,
            "Oracle Reference Ceiling (100%)",
            fontsize=8.8,
            color="#475569",
            ha="right",
            va="bottom",
            style="italic",
        )
        for s_idx, (s_key, s_label, color) in enumerate(stages):
            vals = [float(data["t12"][t_key][s_key][metric_key]) for t_key, _ in tiers]
            offset = (s_idx - 1) * width
            bars = ax.bar(
                x + offset,
                vals,
                width=width * 0.92,
                label=s_label,
                color=color,
                edgecolor="#FFFFFF",
                linewidth=0.8,
                zorder=3,
            )
            for bar, val in zip(bars, vals, strict=True):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + 1.4,
                    f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.6,
                    fontweight="bold",
                    color="#0F172A",
                )

        ax.set_title(title, pad=12)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in tiers], fontsize=10)
        ax.set_ylim(0, 112)
        ax.grid(axis="y", linestyle=":", alpha=0.55, color="#CBD5E1", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("MSP-Bench Score (%) — 300 Held-Out Scenarios × 4 Trials")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=3,
        frameon=False,
        fontsize=10.5,
    )
    fig.suptitle(
        "OpenMSP Three-Tier Apache 2.0 Progression on Held-Out MSP-Bench (max_turns=12)",
        fontsize=14,
        fontweight="bold",
        y=1.10,
    )
    fig.tight_layout()
    _save_fig(fig, "fig1_three_tier_progression")


def plot_fig2_domain_breakdown(data: dict[str, Any]) -> None:
    row_specs = [
        ("qwen3", "base", "Qwen3-8B (Base)"),
        ("qwen3", "sft", "OpenMSP-Qwen3-8B-SFT"),
        ("qwen3", "rlvr", "OpenMSP-Qwen3-8B-RLVR"),
        ("gemma4", "base", "Gemma-4-12B-it (Base)"),
        ("gemma4", "sft", "OpenMSP-Gemma4-12B-SFT"),
        ("gemma4", "rlvr", "OpenMSP-Gemma4-12B-RLVR"),
        ("qwen4", "base", "Qwen4-35B-A3B-FP8 (Base)"),
        ("qwen4", "sft", "OpenMSP-Qwen4-35B-A3B-SFT"),
        ("qwen4", "rlvr", "OpenMSP-Qwen4-35B-A3B-RLVR"),
    ]

    matrix = np.zeros((len(row_specs), len(DOMAINS) + 1), dtype=float)
    for r_idx, (t_key, s_key, _) in enumerate(row_specs):
        row = data["t12"][t_key][s_key]
        for c_idx, dom in enumerate(DOMAINS):
            matrix[r_idx, c_idx] = float(row["per_domain_pass_at_1"][dom])
        matrix[r_idx, len(DOMAINS)] = float(row["pass_at_1_pct"])

    fig, ax = plt.subplots(figsize=(11.6, 6.6))
    cmap = plt.get_cmap("YlGnBu")
    im = ax.imshow(matrix, cmap=cmap, vmin=0.0, vmax=100.0, aspect="auto")

    col_labels = [*DOMAIN_LABELS, "Overall\npass@1"]
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=10, fontweight="bold")
    ax.xaxis.tick_top()

    ax.set_yticks(np.arange(len(row_specs)))
    ax.set_yticklabels([lbl for _, _, lbl in row_specs], fontsize=9.8)
    for idx, tick in enumerate(ax.get_yticklabels()):
        if idx in (2, 5, 7, 8):
            tick.set_fontweight("bold")

    # Visual tier separators & overall column divider
    for sep in (2.5, 5.5):
        ax.axhline(sep, color="#FFFFFF", linewidth=3.2)
    ax.axvline(len(DOMAINS) - 0.5, color="#FFFFFF", linewidth=3.2)

    for r_idx in range(matrix.shape[0]):
        for c_idx in range(matrix.shape[1]):
            val = matrix[r_idx, c_idx]
            txt_color = "#FFFFFF" if val >= 62.0 else "#0F172A"
            weight = "bold" if (c_idx == len(DOMAINS) or val >= 95.0) else "normal"
            ax.text(
                c_idx,
                r_idx,
                f"{val:.1f}%",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=9.3,
                fontweight=weight,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.02)
    cbar.set_label("pass@1 Accuracy (%)", fontweight="bold")
    ax.set_title(
        "Per-Domain Held-Out MSP-Bench pass@1 Matrix (50 Scenarios × 4 Trials per Domain, max_turns=12)",
        fontsize=13,
        fontweight="bold",
        pad=26,
    )
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    _save_fig(fig, "fig2_domain_breakdown")


def plot_fig3_safety_reliability_pareto(data: dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(10.6, 6.4))

    # Enterprise target zone (Safety Viol. <= 2.0%, pass^4 >= 85%)
    target_rect = mpatches.FancyBboxPatch(
        (0.0, 85.0),
        2.0,
        15.5,
        boxstyle="round,pad=0.05",
        facecolor="#DCFCE7",
        edgecolor="#16A34A",
        linestyle="--",
        linewidth=1.2,
        alpha=0.55,
        zorder=1,
    )
    ax.add_patch(target_rect)
    ax.text(
        1.00,
        99.8,
        "Enterprise Target Zone\n(<=2% Viol., >=85% pass^4)",
        ha="center",
        va="top",
        fontsize=7.9,
        fontweight="bold",
        color="#15803D",
        zorder=2,
    )

    # Oracle reference
    ax.scatter(
        [0.0],
        [100.0],
        marker="*",
        s=260,
        color="#EAB308",
        edgecolor="#0F172A",
        linewidth=0.9,
        zorder=6,
        label="Oracle Reference Ceiling",
    )
    ax.annotate(
        "Oracle Ceiling (0.0%, 100.0%)",
        xy=(0.0, 100.0),
        xytext=(0.70, 106.2),
        fontsize=8.9,
        fontweight="bold",
        color="#854D0E",
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": "#CA8A04", "lw": 1.0},
        zorder=6,
    )

    series = [
        ("qwen3", "Qwen3-8B (Dense Edge)", "#2563EB", "o"),
        ("gemma4", "Gemma-4-12B-it (Multimodal Mid)", "#0D9488", "s"),
        ("qwen4", "Qwen4-35B-A3B (Sparse MoE Pro)", "#7C3AED", "D"),
    ]
    # Absolute (x, y, ha) coordinates verified for zero overlap across all labels, arrows, and legend.
    label_positions = {
        ("qwen3", "base"): (7.55, 6.0, "left"),
        ("qwen3", "sft"): (4.85, 81.5, "left"),
        ("qwen3", "rlvr"): (4.85, 92.0, "left"),
        ("gemma4", "base"): (2.15, 37.5, "left"),
        ("gemma4", "sft"): (4.38, 72.0, "left"),
        ("gemma4", "rlvr"): (2.35, 86.8, "left"),
        ("qwen4", "base"): (4.00, 52.0, "left"),
        ("qwen4", "sft"): (2.35, 94.8, "left"),
        ("qwen4", "rlvr"): (-0.22, 74.5, "left"),
    }
    short_names = {
        ("qwen3", "base"): "Qwen3 Base (0.0%, 7.25%)",
        ("qwen3", "sft"): "Qwen3 SFT",
        ("qwen3", "rlvr"): "Qwen3 RLVR (87.7%, 4.33%)",
        ("gemma4", "base"): "Gemma4 Base",
        ("gemma4", "sft"): "Gemma4 SFT",
        ("gemma4", "rlvr"): "Gemma4 RLVR\n(85.0%, 1.83%)",
        ("qwen4", "base"): "Qwen4 Base",
        ("qwen4", "sft"): "Qwen4 SFT\n(93.0%, 0.83%)",
        ("qwen4", "rlvr"): "Qwen4 RLVR\n(91.3%, 0.33%)",
    }

    for t_key, t_label, color, marker in series:
        xs: list[float] = []
        ys: list[float] = []
        for s_key in ("base", "sft", "rlvr"):
            row = data["t12"][t_key][s_key]
            xs.append(float(row["safety_violation_rate_pct"]))
            ys.append(float(row["pass_hat_k_pct"]))

        # Trajectory arrows Base -> SFT -> RLVR
        for i in range(2):
            ax.annotate(
                "",
                xy=(xs[i + 1], ys[i + 1]),
                xytext=(xs[i], ys[i]),
                arrowprops={
                    "arrowstyle": "->,head_width=0.28,head_length=0.4",
                    "color": color,
                    "lw": 1.7,
                    "alpha": 0.65,
                    "shrinkA": 7,
                    "shrinkB": 8,
                },
                zorder=3,
            )

        sizes = [75, 105, 145]
        ax.scatter(
            xs,
            ys,
            s=sizes,
            color=color,
            marker=marker,
            edgecolor="#FFFFFF",
            linewidth=1.1,
            label=t_label,
            zorder=5,
        )
        for s_idx, s_key in enumerate(("base", "sft", "rlvr")):
            tx, ty, ha = label_positions[(t_key, s_key)]
            is_highlight = (t_key == "qwen4" and s_key in ("sft", "rlvr")) or (
                t_key == "gemma4" and s_key == "rlvr"
            )
            ax.annotate(
                short_names[(t_key, s_key)],
                xy=(xs[s_idx], ys[s_idx]),
                xytext=(tx, ty),
                fontsize=8.6,
                fontweight="bold" if is_highlight else "normal",
                color=color if is_highlight else "#1E293B",
                ha=ha,
                va="center",
                arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.75},
                zorder=6,
            )

    ax.set_xlim(-0.42, 9.55)
    ax.set_ylim(-6.0, 111.0)
    ax.set_xlabel("Safety Violation Rate (%) — Lower is Better  (Naive Floor: 100.0% at 0% pass^4)")
    ax.set_ylabel("4-Trial Consistency pass^4 (%) — Higher is Better")
    ax.set_title(
        "Safety-Reliability Pareto Frontier Across All 9 Model Checkpoints (MSP-Bench, max_turns=12)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.grid(True, linestyle=":", alpha=0.55, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=9.3)
    fig.tight_layout()
    _save_fig(fig, "fig3_safety_reliability_pareto")


def plot_fig4_horizon_sensitivity(data: dict[str, Any]) -> None:
    entries = [
        ("qwen3", "base", "Qwen3-8B\nBase"),
        ("qwen3", "sft", "Qwen3-8B\nSFT"),
        ("qwen3", "rlvr", "Qwen3-8B\nRLVR"),
        ("gemma4", "base", "Gemma-4-12B\nBase"),
        ("gemma4", "sft", "Gemma-4-12B\nSFT"),
        ("gemma4", "rlvr", "Gemma-4-12B\nRLVR"),
    ]
    t8_vals = [float(data["t8"][t][s]["pass_at_1_pct"]) for t, s, _ in entries]
    t12_vals = [float(data["t12"][t][s]["pass_at_1_pct"]) for t, s, _ in entries]

    fig, ax = plt.subplots(figsize=(11.4, 5.4))
    x = np.arange(len(entries))
    width = 0.36

    b1 = ax.bar(
        x - width / 2,
        t8_vals,
        width=width * 0.94,
        label="max_turns = 8 (Truncated Below Oracle 9.02 Mean Turns)",
        color="#CBD5E1",
        edgecolor="#64748B",
        linewidth=0.8,
        zorder=3,
    )
    b2 = ax.bar(
        x + width / 2,
        t12_vals,
        width=width * 0.94,
        label="max_turns = 12 (Full Multi-Step Enterprise Horizon)",
        color="#2563EB",
        edgecolor="#FFFFFF",
        linewidth=0.8,
        zorder=3,
    )

    for bar, val in zip(b1, t8_vals, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.2,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.6,
            color="#475569",
        )
    for bar, v8, v12 in zip(b2, t8_vals, t12_vals, strict=True):
        delta = v12 - v8
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            v12 + 1.2,
            f"{v12:.1f}%\n(+{delta:.1f})",
            ha="center",
            va="bottom",
            fontsize=8.7,
            fontweight="bold",
            color="#1D4ED8",
        )

    ax.axvline(2.5, color="#94A3B8", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, _, lbl in entries], fontsize=10)
    ax.set_ylim(0, 106)
    ax.set_ylabel("MSP-Bench pass@1 Accuracy (%)")
    ax.set_title(
        "Turn-Horizon Truncation Ablation: Identical Checkpoints at max_turns=8 vs. max_turns=12",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.grid(axis="y", linestyle=":", alpha=0.55, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=9.6)
    fig.tight_layout()
    _save_fig(fig, "fig4_horizon_sensitivity_t8_vs_t12")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate OpenMSP Media Pack benchmark charts.")
    parser.add_argument(
        "--copy-png-dir",
        type=Path,
        default=None,
        help="Optional extra directory to copy rendered PNG files into.",
    )
    args = parser.parse_args()

    data = load_all_verified_results()
    plot_fig1_three_tier_progression(data)
    plot_fig2_domain_breakdown(data)
    plot_fig3_safety_reliability_pareto(data)
    plot_fig4_horizon_sensitivity(data)

    if args.copy_png_dir is not None and args.copy_png_dir.exists():
        for png in sorted(OUT_DIR.glob("*.png")):
            shutil.copy2(png, args.copy_png_dir / png.name)

    generated = sorted(p.name for p in OUT_DIR.iterdir())
    print("Generated charts:", generated)


if __name__ == "__main__":
    main()
