"""Verification suite for the ESM-2 precision and biological invariant audit.

Checks:
1. Protein panel and mutation coordinate validity.
2. Pure metric functions on exact analytic cases.
3. Saved JSON report schema, biological sanity, and surgical guard invariants.
4. Live reproducibility against `facebook/esm2_t6_8M_UR50D` weights on CPU.
5. Output hygiene (zero em-dashes and zero exclamation marks in Markdown deliverables).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import audit_esm2 as ae  # noqa: E402

README_MD = ROOT / "README.md"
RESULTS_JSON = ROOT / "results" / "esm2_audit_results.json"
SUMMARY_MD = ROOT / "results" / "esm2_audit_summary.md"
HERO_PNG = ROOT / "results" / "esm2_precision_hero.png"
ADDENDUM_MD = ROOT / "paper2_compbio_addendum.md"


def test_protein_panel_is_valid_and_complete() -> None:
    ae.validate_protein_panel(ae.PROTEIN_PANEL)
    assert len(ae.PROTEIN_PANEL) == 7
    total_muts = sum(len(p.mutations) for p in ae.PROTEIN_PANEL)
    assert total_muts == 56
    for entry in ae.PROTEIN_PANEL:
        assert 50 <= len(entry.sequence) <= 120
        assert len(entry.mutations) == 8


def test_classify_esm_linear_covers_four_disjoint_groups() -> None:
    samples = {
        "esm.encoder.layer.0.attention.self.query": "attention",
        "esm.encoder.layer.0.attention.output.dense": "attention",
        "esm.encoder.layer.0.intermediate.dense": "ffn",
        "esm.encoder.layer.0.output.dense": "ffn",
        "lm_head.dense": "lm_head",
        "lm_head.decoder": "lm_head",
        "esm.contact_head.regression": "contact_head",
    }
    for name, expected in samples.items():
        assert ae.classify_esm_linear(name) == expected
    with pytest.raises(ValueError):
        ae.classify_esm_linear("unknown.projection")


def test_mutation_ranking_metrics_exact_identity_and_reversal() -> None:
    ref = np.array([-5.0, -3.0, -1.0, 0.5, 1.2, -4.0, -2.0, 0.1])
    prots = ["P1"] * 4 + ["P2"] * 4

    same = ae.compute_mutation_ranking_metrics(ref, ref, prots)
    assert same["kendall_tau"] == pytest.approx(1.0)
    assert same["global_inversions"] == 0
    assert same["within_protein_inversions"] == 0
    assert same["top5_destabilizing_overlap"] == 5
    assert same["sign_flips"] == 0

    rev = -ref
    flipped = ae.compute_mutation_ranking_metrics(rev, ref, prots)
    assert flipped["kendall_tau"] == pytest.approx(-1.0)
    assert flipped["global_inversions"] == flipped["global_pairs"]
    assert flipped["within_protein_inversions"] == flipped["within_protein_pairs"]


def test_contact_map_metrics_exact_identity_and_disjoint() -> None:
    L = 40
    rng = np.random.default_rng(7)
    ref = rng.uniform(0.0, 0.4, size=(L, L))
    ref = 0.5 * (ref + ref.T)
    same = ae.compute_contact_map_metrics([ref], [ref], ["P1"], min_sep=24)
    assert same["top_L_precision_mean"] == pytest.approx(1.0)
    assert same["top_L_jaccard_mean"] == pytest.approx(1.0)
    assert same["prob_mae_mean"] == pytest.approx(0.0)

    # Invert probabilities so top-L pairs move to bottom
    inv_mat = 1.0 - ref
    diff = ae.compute_contact_map_metrics([inv_mat], [ref], ["P1"], min_sep=24)
    assert diff["top_L_jaccard_mean"] < 0.5


def test_results_json_integrity_and_invariants() -> None:
    assert RESULTS_JSON.exists(), "Run audit_esm2.py to produce results/esm2_audit_results.json"
    assert SUMMARY_MD.exists()
    assert HERO_PNG.exists() and HERO_PNG.stat().st_size > 10_000
    assert ADDENDUM_MD.exists()

    report = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    assert report["dataset"]["n_proteins"] == 7
    assert report["dataset"]["n_mutations"] == 56
    assert report["dataset"]["n_global_pairs"] == 1540

    expected_models = ["facebook/esm2_t6_8M_UR50D", "facebook/esm2_t12_35M_UR50D"]
    for mid in expected_models:
        assert mid in report["models"]
        m = report["models"][mid]
        assert m["contact_helper_max_diff_vs_official"] < 1e-5

        # Linear group parameter shares must sum to 100%
        share_sum = sum(g["share_of_linear_pct"] for g in m["architecture"]["groups"].values())
        assert share_sum == pytest.approx(100.0, abs=1e-4)

        # Biological sanity: conserved/hotspot mutations must be more deleterious than surface ones
        sanity = m["fp32_biological_sanity"]
        assert sanity["conserved_mean_delta_log_p"] < sanity["surface_mean_delta_log_p"]

        # All five precision modes present and finite
        sweep = m["precision_sweep"]
        for mode in ae.PRECISION_MODES:
            assert mode in sweep
            assert sweep[mode]["all_finite"] is True

        # fp32 self-comparison must be exact
        fp32 = sweep["fp32"]
        assert fp32["aggregate"]["masked_logit_rel_l2_global"] == pytest.approx(0.0)
        assert fp32["mutation_ranking"]["kendall_tau"] == pytest.approx(1.0)
        assert fp32["mutation_ranking"]["global_inversions"] == 0
        assert fp32["contact_map"]["top_L_jaccard_mean"] == pytest.approx(1.0)

        # Core cross-scale findings verified in saved measurements:
        # 1. int8_dynamic collapses long-range contact Jaccard below 0.5 despite small PPPL drift
        w8a8 = sweep["int8_dynamic"]
        assert w8a8["aggregate"]["masked_pppl_rel_drift_pct"] < 5.0
        assert w8a8["contact_map"]["top_L_jaccard_mean"] < 0.50
        assert w8a8["mutation_ranking"]["global_inversions"] >= 50

        # 2. Surgical fp32 guard on lm_head + contact_head (<2% linear params) improves both invariants
        att = m["layer_group_attribution"]["int8_dynamic"]
        guard = att["surgical_fp32_guard_multi_group"]["lm_head+contact_head"]
        assert guard["fp32_linear_param_share_pct"] < 2.0
        assert guard["contact_map"]["top_L_jaccard_mean"] > w8a8["contact_map"]["top_L_jaccard_mean"] + 0.25
        assert guard["mutation_ranking"]["global_inversions"] < w8a8["mutation_ranking"]["global_inversions"]

        # 3. Guarding only attention regresses past full int8_dynamic on both PPPL drift and inversions
        attn_guard = att["surgical_fp32_guard_single_group"]["attention"]
        assert attn_guard["aggregate"]["masked_pppl_rel_drift_pct"] > w8a8["aggregate"]["masked_pppl_rel_drift_pct"]
        assert attn_guard["mutation_ranking"]["global_inversions"] > w8a8["mutation_ranking"]["global_inversions"]


def test_live_reproducibility_esm2_8m() -> None:
    """Re-run fp32, W8A32, W8A8, and surgical guard on facebook/esm2_t6_8M_UR50D on CPU.

    fp32 and int8_weight_only use ISA-independent PyTorch arithmetic and are
    checked directly against the saved JSON report. PyTorch's FBGEMM/oneDNN
    int8_dynamic kernel dispatches different SIMD paths across AVX2 and
    AVX-512 VNNI CPUs, so for int8_dynamic we assert the core failure mode and
    surgical fp32 guard recovery live on the host CPU.
    """
    from transformers import AutoTokenizer, EsmForMaskedLM

    report = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    saved = report["models"]["facebook/esm2_t6_8M_UR50D"]

    tok = AutoTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D")
    base = EsmForMaskedLM.from_pretrained("facebook/esm2_t6_8M_UR50D", attn_implementation="eager").eval()

    ref_out = ae.evaluate_model_outputs(ae.build_precision_model(base, "fp32"), tok, ae.PROTEIN_PANEL)

    # 1. Exact cross-platform reproducibility for fp32 and weight-only int8 (W8A32)
    wo_out = ae.evaluate_model_outputs(ae.build_precision_model(base, "int8_weight_only"), tok, ae.PROTEIN_PANEL)
    live_wo = ae.compare_against_fp32(wo_out, ref_out, ae.PROTEIN_PANEL)
    saved_wo = saved["precision_sweep"]["int8_weight_only"]
    assert live_wo["aggregate"]["fp32_masked_pppl"] == pytest.approx(
        saved_wo["aggregate"]["fp32_masked_pppl"], rel=1e-5
    )
    assert live_wo["aggregate"]["masked_pppl_rel_drift_pct"] == pytest.approx(
        saved_wo["aggregate"]["masked_pppl_rel_drift_pct"], abs=1e-2
    )
    assert abs(live_wo["mutation_ranking"]["global_inversions"] - saved_wo["mutation_ranking"]["global_inversions"]) <= 1
    assert live_wo["contact_map"]["top_L_jaccard_mean"] == pytest.approx(
        saved_wo["contact_map"]["top_L_jaccard_mean"], abs=1e-3
    )

    # 2. Live verification of the 121-param contact_head bottleneck (0.00% PPPL drift, contact collapse)
    ch_only_model = ae.quantize_dynamic_int8_selective(
        base,
        name_filter=lambda n: ae.classify_esm_linear(n) == "contact_head",
    )
    ch_only_out = ae.evaluate_model_outputs(ch_only_model, tok, ae.PROTEIN_PANEL)
    live_ch = ae.compare_against_fp32(ch_only_out, ref_out, ae.PROTEIN_PANEL)
    assert live_ch["aggregate"]["masked_pppl_rel_drift_pct"] == pytest.approx(0.0, abs=1e-6)
    assert live_ch["mutation_ranking"]["global_inversions"] == 0
    assert live_ch["contact_map"]["top_L_jaccard_mean"] < 0.50

    # 3. Live cross-ISA verification of int8_dynamic collapse and surgical fp32 guard recovery
    dyn_out = ae.evaluate_model_outputs(ae.build_precision_model(base, "int8_dynamic"), tok, ae.PROTEIN_PANEL)
    live_dyn = ae.compare_against_fp32(dyn_out, ref_out, ae.PROTEIN_PANEL)
    assert live_dyn["aggregate"]["masked_pppl_rel_drift_pct"] < 5.0
    assert live_dyn["mutation_ranking"]["global_inversions"] >= 50
    assert live_dyn["contact_map"]["top_L_jaccard_mean"] < 0.50

    guard_model = ae.quantize_dynamic_int8_selective(
        base,
        name_filter=lambda n: ae.classify_esm_linear(n) not in {"lm_head", "contact_head"},
    )
    guard_out = ae.evaluate_model_outputs(guard_model, tok, ae.PROTEIN_PANEL)
    live_guard = ae.compare_against_fp32(guard_out, ref_out, ae.PROTEIN_PANEL)
    assert live_guard["contact_map"]["top_L_jaccard_mean"] > live_dyn["contact_map"]["top_L_jaccard_mean"] + 0.25
    assert live_guard["contact_map"]["top_L_jaccard_mean"] > 0.70


def test_markdown_outputs_have_no_em_dash_or_exclamation() -> None:
    for path in (README_MD, SUMMARY_MD, ADDENDUM_MD):
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Found em-dash in {path.name}"
        assert "!" not in text, f"Found exclamation mark in {path.name}"
