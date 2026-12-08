"""Lock committed layer-group attribution rows to results/esm2_audit_results.json.

Checks two saved-result invariants without loading model weights:
1. Quantizing only contact_head leaves masked PPPL drift and mutation inversions
   at zero while long-range Top-L Jaccard collapses, and keeping contact_head in
   fp32 lifts the Jaccard.
2. Keeping only attention in fp32 regresses past unguarded int8_dynamic on both
   checkpoints (higher PPPL drift and more mutation-ranking inversions, plus
   lower top-5 overlap on 35M), and quantizing only ffn on 35M exceeds the
   full-model PPPL drift.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parent.parent / "results" / "esm2_audit_results.json"
MODELS = ("facebook/esm2_t6_8M_UR50D", "facebook/esm2_t12_35M_UR50D")


def test_contact_head_collapse_and_fp32_guard_match_saved_results() -> None:
    report = json.loads(RESULTS.read_text(encoding="utf-8"))
    for model_id in MODELS:
        attribution = report["models"][model_id]["layer_group_attribution"]["int8_dynamic"]
        full = report["models"][model_id]["precision_sweep"]["int8_dynamic"]
        only_contact = attribution["single_group_quantized"]["contact_head"]
        contact_guard = attribution["surgical_fp32_guard_single_group"]["contact_head"]

        assert only_contact["aggregate"]["masked_pppl_rel_drift_pct"] == pytest.approx(0.0, abs=1e-8)
        assert only_contact["aggregate"]["masked_logit_rel_l2_global"] == pytest.approx(0.0, abs=1e-8)
        assert only_contact["mutation_ranking"]["global_inversions"] == 0
        assert only_contact["contact_map"]["top_L_jaccard_mean"] < 0.50

        assert (
            contact_guard["contact_map"]["top_L_jaccard_mean"]
            > full["contact_map"]["top_L_jaccard_mean"] + 0.25
        )


def test_attention_fp32_guard_regresses_past_full_int8_dynamic() -> None:
    report = json.loads(RESULTS.read_text(encoding="utf-8"))

    # ESM-2 35M: guarding only attention pushes PPPL past 5.0%, adds inversions,
    # and drops top-5 overlap below full int8_dynamic; quantizing only FFN also
    # exceeds full-model PPPL drift.
    m35 = report["models"]["facebook/esm2_t12_35M_UR50D"]
    full35 = m35["precision_sweep"]["int8_dynamic"]
    att35 = m35["layer_group_attribution"]["int8_dynamic"]
    attn_guard35 = att35["surgical_fp32_guard_single_group"]["attention"]
    ffn_only35 = att35["single_group_quantized"]["ffn"]

    assert attn_guard35["aggregate"]["masked_pppl_rel_drift_pct"] > full35["aggregate"]["masked_pppl_rel_drift_pct"]
    assert attn_guard35["aggregate"]["masked_pppl_rel_drift_pct"] > 5.0
    assert attn_guard35["aggregate"]["masked_pppl_rel_drift_pct"] == pytest.approx(5.8006745593727915, abs=1e-6)
    assert attn_guard35["mutation_ranking"]["global_inversions"] > full35["mutation_ranking"]["global_inversions"]
    assert attn_guard35["mutation_ranking"]["global_inversions"] == 79
    assert full35["mutation_ranking"]["global_inversions"] == 64
    assert (
        attn_guard35["mutation_ranking"]["top5_destabilizing_overlap"]
        < full35["mutation_ranking"]["top5_destabilizing_overlap"]
    )
    assert attn_guard35["mutation_ranking"]["top5_destabilizing_overlap"] == 4
    assert full35["mutation_ranking"]["top5_destabilizing_overlap"] == 5

    assert ffn_only35["aggregate"]["masked_pppl_rel_drift_pct"] > full35["aggregate"]["masked_pppl_rel_drift_pct"]
    assert ffn_only35["aggregate"]["masked_pppl_rel_drift_pct"] > 5.0
    assert ffn_only35["aggregate"]["masked_pppl_rel_drift_pct"] == pytest.approx(5.256842004058487, abs=1e-6)
    assert ffn_only35["mutation_ranking"]["global_inversions"] == 57
    assert ffn_only35["mutation_ranking"]["global_inversions"] < full35["mutation_ranking"]["global_inversions"]

    # ESM-2 8M: guarding only attention increases both inversions and PPPL drift
    # compared with unguarded int8_dynamic.
    m8 = report["models"]["facebook/esm2_t6_8M_UR50D"]
    full8 = m8["precision_sweep"]["int8_dynamic"]
    attn_guard8 = m8["layer_group_attribution"]["int8_dynamic"]["surgical_fp32_guard_single_group"]["attention"]

    assert attn_guard8["mutation_ranking"]["global_inversions"] > full8["mutation_ranking"]["global_inversions"]
    assert attn_guard8["mutation_ranking"]["global_inversions"] == 99
    assert full8["mutation_ranking"]["global_inversions"] == 89
    assert attn_guard8["aggregate"]["masked_pppl_rel_drift_pct"] > full8["aggregate"]["masked_pppl_rel_drift_pct"]
    assert attn_guard8["aggregate"]["masked_pppl_rel_drift_pct"] == pytest.approx(1.8406610923087838, abs=1e-6)
    assert full8["aggregate"]["masked_pppl_rel_drift_pct"] == pytest.approx(1.7646908333632412, abs=1e-6)
