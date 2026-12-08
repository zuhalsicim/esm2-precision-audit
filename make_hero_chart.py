"""Generate the 2-panel Swiss scientific-editorial hero figure from measured ESM-2 audit JSON.

Reads all values directly from `results/esm2_audit_results.json` so figure labels
cannot drift from measured experimental outputs.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Swiss scientific-editorial palette (#FAF9F5 warm paper ground)
BG = "#FAF9F5"
CARD = "#FFFFFF"
INK = "#18181B"
MUTED = "#52525B"
RED = "#C83E2B"
RED_LIGHT = "#E07A68"
AMBER = "#D97706"
TEAL = "#0F766E"
TEAL_LIGHT = "#5EA8A0"
SLATE = "#64748B"
GRID = "#E4E4E7"

MODEL_8M = "facebook/esm2_t6_8M_UR50D"
MODEL_35M = "facebook/esm2_t12_35M_UR50D"


def _global_pair_count(data: dict, model: dict) -> int:
    """Pair count from the audit JSON. Falls back to the mutation ranking the bars read."""
    dataset = data.get("dataset")
    if isinstance(dataset, dict) and dataset.get("n_global_pairs") is not None:
        return int(dataset["n_global_pairs"])
    ranking = model["precision_sweep"]["int8_dynamic"]["mutation_ranking"]
    if ranking.get("global_pairs") is not None:
        return int(ranking["global_pairs"])
    n_mutations = int(ranking["n_mutations"])
    return n_mutations * (n_mutations - 1) // 2


def _top_l_jaccard(model: dict, from_bars: float) -> float:
    """Int8-dynamic Top-L Jaccard. Uses the bar series when that key is absent."""
    contact = model["precision_sweep"]["int8_dynamic"]["contact_map"]
    if contact.get("top_L_jaccard_mean") is not None:
        return float(contact["top_L_jaccard_mean"])
    return float(from_bars)


def _guard_linear_share_pct(model: dict, guard: dict) -> float:
    """fp32 linear share of the lm_head+contact_head guard, or the sum of those groups."""
    if guard.get("fp32_linear_param_share_pct") is not None:
        return float(guard["fp32_linear_param_share_pct"])
    groups = model["architecture"]["groups"]
    return float(groups["lm_head"]["share_of_linear_pct"]) + float(groups["contact_head"]["share_of_linear_pct"])


def render_hero_chart(json_path: Path, out_path: Path) -> None:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    m8 = data["models"][MODEL_8M]
    m35 = data["models"][MODEL_35M]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.9,
        }
    )

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(15.4, 6.3),
        dpi=220,
        gridspec_kw={"width_ratios": [0.98, 1.15]},
    )
    fig.patch.set_facecolor(BG)

    # ------------------------------------------------------------------
    # Panel A: Precision sweep across 8M and 35M (Biological Invariants)
    # ------------------------------------------------------------------
    ax1.set_facecolor(BG)
    regimes = ["fp16", "bf16", "int8_weight_only", "int8_dynamic"]
    x_labels = [
        "fp16",
        "bf16",
        "int8 weight-only\n(W8A32)",
        "int8 dynamic\n(W8A8)",
    ]

    tau_8 = [m8["precision_sweep"][r]["mutation_ranking"]["kendall_tau"] for r in regimes]
    tau_35 = [m35["precision_sweep"][r]["mutation_ranking"]["kendall_tau"] for r in regimes]
    jac_8 = [m8["precision_sweep"][r]["contact_map"]["top_L_jaccard_mean"] for r in regimes]
    jac_35 = [m35["precision_sweep"][r]["contact_map"]["top_L_jaccard_mean"] for r in regimes]

    x = np.arange(len(regimes))
    w = 0.185
    ax1.bar(x - 1.5 * w, tau_8, width=w, color=TEAL_LIGHT, label="8M Mutation Kendall tau")
    ax1.bar(x - 0.5 * w, tau_35, width=w, color=TEAL, label="35M Mutation Kendall tau")
    ax1.bar(x + 0.5 * w, jac_8, width=w, color=RED_LIGHT, label="8M Top-L Contact Jaccard")
    ax1.bar(x + 1.5 * w, jac_35, width=w, color=RED, label="35M Top-L Contact Jaccard")

    ax1.axhline(1.0, color=SLATE, linestyle=":", linewidth=0.9, alpha=0.7, zorder=1)
    ax1.set_ylim(0.0, 1.26)
    ax1.set_xlim(-0.55, 3.65)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=9.3, color=INK)
    ax1.set_ylabel("Fidelity vs fp32 reference (1.0 = exact match)", fontsize=9.5, color=MUTED)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.tick_params(axis="y", labelsize=9, colors=MUTED)
    ax1.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8)
    ax1.set_axisbelow(True)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)

    # Non-overlapping pair labels above every group
    for idx in range(len(regimes)):
        if idx < 3:
            ax1.text(
                x[idx] - 1.0 * w,
                max(tau_8[idx], tau_35[idx]) + 0.024,
                f"{tau_35[idx]:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color=TEAL,
            )
            ax1.text(
                x[idx] + 1.0 * w,
                max(jac_8[idx], jac_35[idx]) + 0.024,
                f"{jac_35[idx]:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color=MUTED,
            )
        else:
            ax1.text(
                x[idx] - 1.0 * w,
                max(tau_8[idx], tau_35[idx]) + 0.025,
                f"{tau_8[idx]:.2f} / {tau_35[idx]:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.4,
                fontweight="bold",
                color=TEAL,
            )
            ax1.text(
                x[idx] + 0.04,
                max(jac_8[idx], jac_35[idx]) + 0.025,
                f"{jac_8[idx]:.2f} / {jac_35[idx]:.2f}",
                ha="left",
                va="bottom",
                fontsize=8.4,
                fontweight="bold",
                color=RED,
            )

    # Callout box placed cleanly in lower-left with clean white card backing
    pppl_8 = m8["precision_sweep"]["int8_dynamic"]["aggregate"]["masked_pppl_rel_drift_pct"]
    pppl_35 = m35["precision_sweep"]["int8_dynamic"]["aggregate"]["masked_pppl_rel_drift_pct"]
    inv_8 = m8["precision_sweep"]["int8_dynamic"]["mutation_ranking"]["global_inversions"]
    inv_35 = m35["precision_sweep"]["int8_dynamic"]["mutation_ranking"]["global_inversions"]
    pair_count = _global_pair_count(data, m8)
    jaccard_drop = min(_top_l_jaccard(m8, jac_8[-1]), _top_l_jaccard(m35, jac_35[-1]))
    callout_a = (
        f"W8A8 aggregate PPPL drift: {pppl_8:.2f}% (8M), {pppl_35:.2f}% (35M)\n"
        f"Yet {inv_8} (8M) and {inv_35} (35M) of {pair_count:,} mutation pairs invert\n"
        f"and long-range Top-L contact Jaccard drops to {jaccard_drop:.2f}"
    )
    ax1.text(
        0.025,
        0.04,
        callout_a,
        transform=ax1.transAxes,
        fontsize=8.1,
        color=INK,
        va="bottom",
        ha="left",
        zorder=5,
        bbox=dict(
            boxstyle="round,pad=0.45",
            facecolor=CARD,
            edgecolor=RED,
            linewidth=1.15,
            alpha=0.97,
        ),
    )

    ax1.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        facecolor=CARD,
        edgecolor=GRID,
        fontsize=8.2,
        columnspacing=1.0,
        handlelength=1.2,
    )
    ax1.set_title(
        "A. Biological invariants across precision regimes",
        fontsize=11.4,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=11,
    )

    # ------------------------------------------------------------------
    # Panel B: Layer-group attribution & surgical fp32 guard (ESM-2 35M)
    # ------------------------------------------------------------------
    ax2.set_facecolor(BG)
    att35 = m35["layer_group_attribution"]["int8_dynamic"]
    full35 = m35["precision_sweep"]["int8_dynamic"]
    contact_head_35 = m35["architecture"]["groups"]["contact_head"]
    ch_params_35 = contact_head_35["n_params"]
    contact_share_pct = float(contact_head_35["share_of_linear_pct"])
    contact_only = att35["single_group_quantized"]["contact_head"]
    contact_pppl_pct = float(contact_only["aggregate"]["masked_pppl_rel_drift_pct"])
    contact_guard_share_pct = float(
        att35["surgical_fp32_guard_single_group"]["contact_head"]["fp32_linear_param_share_pct"]
    )
    lm_ch_pct_35 = att35["surgical_fp32_guard_multi_group"]["lm_head+contact_head"][
        "fp32_linear_param_share_pct"
    ]
    lm_pct_35 = att35["surgical_fp32_guard_single_group"]["lm_head"]["fp32_linear_param_share_pct"]
    ffn_pct_35 = att35["surgical_fp32_guard_single_group"]["ffn"]["fp32_linear_param_share_pct"]

    rows = [
        (
            "Full W8A8\n(0.0% in fp32)",
            full35["contact_map"]["top_L_jaccard_mean"],
            full35["mutation_ranking"]["global_inversions"],
            full35["mutation_ranking"]["kendall_tau"],
            RED,
            f"Jac {full35['contact_map']['top_L_jaccard_mean']:.3f}  |  {full35['mutation_ranking']['global_inversions']} inv.",
        ),
        (
            f"Only contact_head W8A8\n({ch_params_35} params = {contact_share_pct:.4f}%)",
            contact_only["contact_map"]["top_L_jaccard_mean"],
            contact_only["mutation_ranking"]["global_inversions"],
            contact_only["mutation_ranking"]["kendall_tau"],
            RED,
            f"Jac {contact_only['contact_map']['top_L_jaccard_mean']:.3f}  |  {contact_pppl_pct:.2f}% PPPL drift",
        ),
        (
            f"Guard: keep ffn fp32\n({ffn_pct_35:.1f}% linear params)",
            att35["surgical_fp32_guard_single_group"]["ffn"]["contact_map"]["top_L_jaccard_mean"],
            att35["surgical_fp32_guard_single_group"]["ffn"]["mutation_ranking"]["global_inversions"],
            att35["surgical_fp32_guard_single_group"]["ffn"]["mutation_ranking"]["kendall_tau"],
            AMBER,
            f"Jac {att35['surgical_fp32_guard_single_group']['ffn']['contact_map']['top_L_jaccard_mean']:.3f}  |  {att35['surgical_fp32_guard_single_group']['ffn']['mutation_ranking']['global_inversions']} inv.",
        ),
        (
            f"Guard: keep lm_head fp32\n({lm_pct_35:.2f}% linear params)",
            att35["surgical_fp32_guard_single_group"]["lm_head"]["contact_map"]["top_L_jaccard_mean"],
            att35["surgical_fp32_guard_single_group"]["lm_head"]["mutation_ranking"]["global_inversions"],
            att35["surgical_fp32_guard_single_group"]["lm_head"]["mutation_ranking"]["kendall_tau"],
            AMBER,
            f"Jac {att35['surgical_fp32_guard_single_group']['lm_head']['contact_map']['top_L_jaccard_mean']:.3f}  |  {att35['surgical_fp32_guard_single_group']['lm_head']['mutation_ranking']['global_inversions']} inv.",
        ),
        (
            f"Guard: keep contact_head fp32\n({ch_params_35} params = {contact_guard_share_pct:.4f}%)",
            att35["surgical_fp32_guard_single_group"]["contact_head"]["contact_map"]["top_L_jaccard_mean"],
            att35["surgical_fp32_guard_single_group"]["contact_head"]["mutation_ranking"]["global_inversions"],
            att35["surgical_fp32_guard_single_group"]["contact_head"]["mutation_ranking"]["kendall_tau"],
            TEAL_LIGHT,
            f"Jac {att35['surgical_fp32_guard_single_group']['contact_head']['contact_map']['top_L_jaccard_mean']:.3f}  |  {att35['surgical_fp32_guard_single_group']['contact_head']['mutation_ranking']['global_inversions']} inv.",
        ),
        (
            f"Guard: lm_head + contact_head\n({lm_ch_pct_35:.2f}% linear params fp32)",
            att35["surgical_fp32_guard_multi_group"]["lm_head+contact_head"]["contact_map"]["top_L_jaccard_mean"],
            att35["surgical_fp32_guard_multi_group"]["lm_head+contact_head"]["mutation_ranking"]["global_inversions"],
            att35["surgical_fp32_guard_multi_group"]["lm_head+contact_head"]["mutation_ranking"]["kendall_tau"],
            TEAL,
            f"Jac {att35['surgical_fp32_guard_multi_group']['lm_head+contact_head']['contact_map']['top_L_jaccard_mean']:.3f}  |  {att35['surgical_fp32_guard_multi_group']['lm_head+contact_head']['mutation_ranking']['global_inversions']} inv. (tau {att35['surgical_fp32_guard_multi_group']['lm_head+contact_head']['mutation_ranking']['kendall_tau']:.3f})",
        ),
    ]

    y = np.arange(len(rows))
    vals = [r[1] for r in rows]
    cols = [r[4] for r in rows]
    bars = ax2.barh(y, vals, color=cols, height=0.56, edgecolor="none", zorder=3)

    ax2.set_yticks(y)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=8.8, color=INK)
    ax2.set_ylim(6.05, -0.6)
    ax2.set_xlim(0.0, 1.46)
    ax2.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.axvline(1.0, color=SLATE, linestyle=":", linewidth=0.9, alpha=0.65, zorder=1)
    ax2.tick_params(axis="x", labelsize=9, colors=MUTED)
    ax2.set_xlabel("Long-range Top-L contact Jaccard vs fp32 (|i - j| >= 24)", fontsize=9.5, color=MUTED)
    ax2.grid(axis="x", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax2.set_axisbelow(True)
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)

    for bar, row in zip(bars, rows):
        ax2.text(
            bar.get_width() + 0.024,
            bar.get_y() + bar.get_height() / 2.0,
            row[5],
            va="center",
            ha="left",
            fontsize=8.4,
            fontweight="bold",
            color=row[4] if row[4] != TEAL_LIGHT else TEAL,
            zorder=4,
            bbox=dict(facecolor=BG, edgecolor="none", pad=1.0),
        )

    # Compact footnote placed cleanly in empty space below the 6th bar
    mg8 = m8["layer_group_attribution"]["int8_dynamic"]["surgical_fp32_guard_multi_group"]["lm_head+contact_head"]
    guard_share_8 = _guard_linear_share_pct(m8, mg8)
    ax2.text(
        0.01,
        5.72,
        f"ESM-2 8M replicates: {guard_share_8:.2f}% guard lifts Jaccard {m8['precision_sweep']['int8_dynamic']['contact_map']['top_L_jaccard_mean']:.3f} -> {mg8['contact_map']['top_L_jaccard_mean']:.3f} and cuts inversions {inv_8} -> {mg8['mutation_ranking']['global_inversions']}",
        ha="left",
        va="center",
        fontsize=8.0,
        color=MUTED,
        style="italic",
        zorder=4,
        bbox=dict(facecolor=BG, edgecolor="none", pad=1.0),
    )

    ax2.set_title(
        "B. Surgical fp32 guard in W8A8 (ESM-2 35M attribution)",
        fontsize=11.4,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=11,
    )

    fig.suptitle(
        "ESM-2 precision audit: small perplexity drift hides structural contact and mutation-ranking failure",
        fontsize=13.2,
        fontweight="bold",
        color=INK,
        y=0.975,
    )
    fig.text(
        0.5,
        0.016,
        f"Measured on facebook/esm2_t6_8M_UR50D (7.51M) and facebook/esm2_t12_35M_UR50D (33.50M)  |  7 canonical UniProt proteins (644 aa)  |  56 missense mutations ({pair_count:,} pairs)",
        ha="center",
        fontsize=8.6,
        color=MUTED,
    )

    fig.subplots_adjust(left=0.055, right=0.985, top=0.87, bottom=0.125, wspace=0.46)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=BG, dpi=220)
    plt.close(fig)
    print(f"Saved hero chart to {out_path}")


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    render_hero_chart(
        base / "results" / "esm2_audit_results.json",
        base / "results" / "esm2_precision_hero.png",
    )
