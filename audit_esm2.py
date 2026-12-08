"""Cross-Domain Computational Biology Precision Audit for ESM-2 Protein Language Models.

Evaluates official pre-trained Hugging Face ESM-2 checkpoints
(`facebook/esm2_t6_8M_UR50D` and `facebook/esm2_t12_35M_UR50D`) on 7 canonical
UniProt protein sequences (644 residues total) and 56 curated single-point
missense mutations across five numeric precision regimes:
`fp32`, `fp16`, `bf16`, `int8_weight_only` (W8A32), and `int8_dynamic` (W8A8).

Measurements:
1. Aggregate metrics: masked-site and full-sequence logit relative L2 drift,
   masked pseudo-perplexity (PPPL) relative drift, and top-1 argmax agreement vs fp32.
2. Biological invariant 1 (zero-shot missense mutation effect ranking):
   masked marginal log-likelihood delta_log_p = log P(mut) - log P(wt),
   Kendall tau, Spearman rho, exact pairwise ranking inversions (global and
   within-protein), top-5 and top-10 destabilizing overlap, and sign flips vs fp32.
3. Biological invariant 2 (structural residue contact-map fidelity):
   official ESM-2 EsmContactPredictionHead long-range (|i - j| >= 24) Top-L and
   Top-L/5 contact precision and Jaccard overlap, contact probability MAE, and
   p=0.5 decision flips vs fp32.
4. Layer-group attribution and surgical fp32 guard:
   quantizing one Linear submodule group at a time (`attention`, `ffn`,
   `lm_head`, `contact_head`) and keeping only the most sensitive group(s) in fp32.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import socket
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import kendalltau, spearmanr

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning, module=r"torch\.ao")

# Prefer IPv4 on Windows hosts where IPv6 routes to huggingface.co time out.
_ORIG_GETADDRINFO = socket.getaddrinfo


def _ipv4_preferred_getaddrinfo(*args: Any, **kwargs: Any) -> Any:
    res = _ORIG_GETADDRINFO(*args, **kwargs)
    v4 = [r for r in res if r[0] == socket.AF_INET]
    return v4 if v4 else res


socket.getaddrinfo = _ipv4_preferred_getaddrinfo


# ---------------------------------------------------------------------------
# Verified Canonical UniProt Protein Panel (fetched from rest.uniprot.org)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProteinEntry:
    name: str
    uniprot_acc: str
    uniprot_range: str
    sequence: str
    mutations: Tuple[Tuple[int, str, str, str], ...]  # (1-based pos, wt, mut, role)


PROTEIN_PANEL: Tuple[ProteinEntry, ...] = (
    ProteinEntry(
        name="Human_Ubiquitin",
        uniprot_acc="P0CG48",
        uniprot_range="1-76",
        sequence="MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
        mutations=(
            (44, "I", "A", "conserved_hydrophobic_patch"),
            (8, "L", "P", "conserved_core_strand"),
            (70, "V", "D", "conserved_hydrophobic_core"),
            (76, "G", "A", "conserved_diglycine_tail"),
            (48, "K", "R", "conservative_surface"),
            (21, "D", "E", "conservative_surface"),
            (24, "E", "D", "conservative_surface"),
            (31, "Q", "K", "variable_surface"),
        ),
    ),
    ProteinEntry(
        name="Human_Proinsulin",
        uniprot_acc="P01308",
        uniprot_range="25-110",
        sequence="FVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN",
        mutations=(
            (7, "C", "S", "conserved_disulfide_B7"),
            (19, "C", "S", "conserved_disulfide_B19"),
            (23, "G", "V", "conserved_turn_B23"),
            (76, "C", "S", "conserved_disulfide_A11"),
            (35, "E", "D", "conservative_c_peptide"),
            (50, "A", "S", "variable_c_peptide"),
            (56, "L", "V", "conservative_c_peptide"),
            (63, "Q", "E", "variable_c_peptide"),
        ),
    ),
    ProteinEntry(
        name="Human_Cytochrome_C",
        uniprot_acc="P99999",
        uniprot_range="1-105",
        sequence="MGDVEKGKKIFIMKCSQCHTVEKGGKHKTGPNLHGLFGRKTGQAPGYSYTAANKNKGIIWGEDTLMEYLENPKKYIPGTKMIFVGIKKKEERADLIAYLKKATNE",
        mutations=(
            (15, "C", "S", "conserved_heme_cys"),
            (18, "C", "S", "conserved_heme_cys"),
            (19, "H", "A", "conserved_heme_ligand"),
            (81, "M", "A", "conserved_heme_ligand"),
            (8, "K", "R", "conservative_surface"),
            (22, "E", "D", "conservative_surface"),
            (90, "E", "D", "conservative_surface"),
            (103, "T", "S", "conservative_surface"),
        ),
    ),
    ProteinEntry(
        name="Human_Lysozyme_C_Core",
        uniprot_acc="P61626",
        uniprot_range="19-108",
        sequence="KVFERCELARTLKRLGMDGYRGISLANWMCLAKWESGYNTRATNYNAGDRSTDYGIFQINSRYWCNDGKTPGAVNACHLSCSALLQDNIA",
        mutations=(
            (35, "E", "Q", "conserved_catalytic_acid"),
            (53, "D", "N", "conserved_catalytic_nucleophile"),
            (6, "C", "A", "conserved_disulfide"),
            (64, "W", "A", "conserved_active_cleft"),
            (1, "K", "R", "conservative_surface"),
            (40, "T", "S", "conservative_surface"),
            (73, "A", "G", "variable_loop"),
            (87, "D", "E", "conservative_surface"),
        ),
    ),
    ProteinEntry(
        name="Human_p53_DBD_Hotspot",
        uniprot_acc="P04637",
        uniprot_range="160-260",
        sequence="MAIYKQSQHMTEVVRRCPHHERCSDSDGLAPPQHLIRVEGNLRVEYLDDRNTFRHSVVVPYEPPEVGSDCTTIHYNYMCNSSCMGGMNRRPILTIITLEDS",
        mutations=(
            (16, "R", "H", "cancer_hotspot_R175H"),
            (86, "G", "S", "cancer_hotspot_G245S"),
            (89, "R", "Q", "cancer_hotspot_R248Q"),
            (90, "R", "S", "cancer_hotspot_R249S"),
            (7, "S", "T", "conservative_surface"),
            (65, "E", "D", "conservative_surface"),
            (25, "D", "E", "conservative_surface"),
            (71, "T", "S", "conservative_surface"),
        ),
    ),
    ProteinEntry(
        name="Human_Hemoglobin_Alpha",
        uniprot_acc="P69905",
        uniprot_range="2-101",
        sequence="VLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKL",
        mutations=(
            (58, "H", "A", "conserved_distal_his"),
            (87, "H", "A", "conserved_proximal_his"),
            (43, "F", "V", "conserved_heme_phe"),
            (83, "L", "P", "conserved_helix_core"),
            (12, "A", "S", "conservative_surface"),
            (16, "K", "R", "conservative_surface"),
            (74, "D", "E", "conservative_surface"),
            (81, "S", "T", "conservative_surface"),
        ),
    ),
    ProteinEntry(
        name="GFP_Chromophore_Core",
        uniprot_acc="P42212",
        uniprot_range="40-125",
        sequence="GKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIEL",
        mutations=(
            (26, "S", "A", "conserved_chromophore_S65"),
            (27, "Y", "F", "conserved_chromophore_Y66"),
            (28, "G", "A", "conserved_chromophore_G67"),
            (18, "W", "A", "conserved_buried_trp"),
            (2, "K", "R", "conservative_surface"),
            (4, "T", "S", "conservative_surface"),
            (76, "E", "D", "conservative_surface"),
            (63, "D", "E", "conservative_surface"),
        ),
    ),
)

STANDARD_AAS = set("ACDEFGHIKLMNPQRSTVWY")
PRECISION_MODES = ("fp32", "fp16", "bf16", "int8_weight_only", "int8_dynamic")
LAYER_GROUPS = ("attention", "ffn", "lm_head", "contact_head")


def validate_protein_panel(panel: Sequence[ProteinEntry] = PROTEIN_PANEL) -> None:
    """Verify every sequence uses canonical amino acids and every mutation matches WT."""
    for entry in panel:
        if not entry.sequence or any(aa not in STANDARD_AAS for aa in entry.sequence):
            raise ValueError(f"Non-canonical residue in {entry.name}")
        seen_positions = set()
        for pos, wt, mut, _role in entry.mutations:
            if pos < 1 or pos > len(entry.sequence):
                raise ValueError(f"{entry.name}: position {pos} out of range 1..{len(entry.sequence)}")
            actual = entry.sequence[pos - 1]
            if actual != wt:
                raise ValueError(f"{entry.name}: pos {pos} is {actual}, expected {wt}")
            if mut not in STANDARD_AAS or mut == wt:
                raise ValueError(f"{entry.name}: invalid substitution {wt}{pos}{mut}")
            if pos in seen_positions:
                raise ValueError(f"{entry.name}: duplicate masked position {pos}")
            seen_positions.add(pos)


# ---------------------------------------------------------------------------
# Submodule Classification and Precision / Quantization Wrappers
# ---------------------------------------------------------------------------

def classify_esm_linear(name: str) -> str:
    """Partition every nn.Linear in EsmForMaskedLM into one of four disjoint groups."""
    if ".attention." in name:
        return "attention"
    if ".encoder.layer." in name:
        return "ffn"
    if name.startswith("lm_head."):
        return "lm_head"
    if ".contact_head." in name:
        return "contact_head"
    raise ValueError(f"Unclassified Linear submodule in EsmForMaskedLM: {name}")


def summarize_linear_groups(model: nn.Module) -> Dict[str, Any]:
    """Compute exact parameter counts and shares for all four Linear submodule groups."""
    total_params = sum(p.numel() for p in model.parameters())
    group_counts: Dict[str, int] = {g: 0 for g in LAYER_GROUPS}
    group_layers: Dict[str, int] = {g: 0 for g in LAYER_GROUPS}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            g = classify_esm_linear(name)
            # Count linear weight + bias explicitly (note decoder weight is tied in base model)
            n_p = mod.weight.numel() + (mod.bias.numel() if mod.bias is not None else 0)
            group_counts[g] += n_p
            group_layers[g] += 1
    total_linear_params = sum(group_counts.values())
    return {
        "total_model_params": int(total_params),
        "total_linear_params": int(total_linear_params),
        "groups": {
            g: {
                "n_linear_modules": int(group_layers[g]),
                "n_params": int(group_counts[g]),
                "share_of_linear_pct": float(100.0 * group_counts[g] / max(total_linear_params, 1)),
                "share_of_model_pct": float(100.0 * group_counts[g] / max(total_params, 1)),
            }
            for g in LAYER_GROUPS
        },
    }


def _untie_lm_head_decoder(model: nn.Module) -> None:
    """Clone lm_head.decoder.weight if tied to word_embeddings so Linear edits stay isolated."""
    dec = getattr(getattr(model, "lm_head", None), "decoder", None)
    emb = getattr(getattr(getattr(model, "esm", None), "embeddings", None), "word_embeddings", None)
    if dec is not None and emb is not None and dec.weight.data_ptr() == emb.weight.data_ptr():
        dec.weight = nn.Parameter(dec.weight.detach().clone())


def _replace_module_by_name(root: nn.Module, name: str, replacement: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], replacement)


class CastLinear(nn.Module):
    """Wrap an nn.Linear to execute in a reduced floating-point dtype while keeping callers in fp32."""

    def __init__(self, linear: nn.Linear, cast_dtype: torch.dtype) -> None:
        super().__init__()
        self.cast_dtype = cast_dtype
        self.linear = copy.deepcopy(linear).to(dtype=cast_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x.to(dtype=self.cast_dtype))
        return out.to(dtype=x.dtype)


def quantize_weight_only_int8(
    model: nn.Module,
    name_filter: Optional[Callable[[str], bool]] = None,
) -> nn.Module:
    """Per-output-channel symmetric int8 weight-only quantization (W8A32) for nn.Linear."""
    m = copy.deepcopy(model).to(device="cpu", dtype=torch.float32).eval()
    _untie_lm_head_decoder(m)
    with torch.no_grad():
        for name, mod in m.named_modules():
            if isinstance(mod, nn.Linear):
                if name_filter is not None and not name_filter(name):
                    continue
                w = mod.weight.data
                max_abs = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
                scale = max_abs / 127.0
                q = torch.clamp(torch.round(w / scale), -127, 127)
                mod.weight.data.copy_(q * scale)
    return m


def quantize_dynamic_int8_selective(
    model: nn.Module,
    name_filter: Optional[Callable[[str], bool]] = None,
) -> nn.Module:
    """PyTorch dynamic int8 quantization (W8A8) for nn.Linear, optionally filtered by name."""
    m = copy.deepcopy(model).to(device="cpu", dtype=torch.float32).eval()
    _untie_lm_head_decoder(m)
    if name_filter is None:
        return torch.ao.quantization.quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8)

    for name, mod in list(m.named_modules()):
        if isinstance(mod, nn.Linear) and name_filter(name):
            q_mod = torch.ao.quantization.quantize_dynamic(
                nn.Sequential(mod), {nn.Linear}, dtype=torch.qint8
            )[0]
            _replace_module_by_name(m, name, q_mod)
    return m


def cast_linear_selective(
    model: nn.Module,
    cast_dtype: torch.dtype,
    name_filter: Callable[[str], bool],
) -> nn.Module:
    """Wrap selected nn.Linear submodules to run in cast_dtype while keeping other layers in fp32."""
    m = copy.deepcopy(model).to(device="cpu", dtype=torch.float32).eval()
    _untie_lm_head_decoder(m)
    for name, mod in list(m.named_modules()):
        if isinstance(mod, nn.Linear) and name_filter(name):
            _replace_module_by_name(m, name, CastLinear(mod, cast_dtype))
    return m


def build_precision_model(base_model: nn.Module, precision: str) -> nn.Module:
    """Return a CPU eval copy of base_model configured for the requested precision regime."""
    if precision == "fp32":
        return copy.deepcopy(base_model).to(device="cpu", dtype=torch.float32).eval()
    if precision == "fp16":
        return copy.deepcopy(base_model).to(device="cpu", dtype=torch.float16).eval()
    if precision == "bf16":
        return copy.deepcopy(base_model).to(device="cpu", dtype=torch.bfloat16).eval()
    if precision == "int8_weight_only":
        return quantize_weight_only_int8(base_model)
    if precision == "int8_dynamic":
        return quantize_dynamic_int8_selective(base_model)
    raise ValueError(f"Unsupported precision mode: {precision}")


def build_selective_regime(
    base_model: nn.Module,
    regime: str,
    name_filter: Callable[[str], bool],
) -> nn.Module:
    """Quantize or cast only the linear layers selected by name_filter.

    ``bf16`` is an explicit regime. An unknown name is not treated as bfloat16.
    """
    if regime == "int8_dynamic":
        return quantize_dynamic_int8_selective(base_model, name_filter)
    if regime == "int8_weight_only":
        return quantize_weight_only_int8(base_model, name_filter)
    if regime == "bf16":
        return cast_linear_selective(base_model, torch.bfloat16, name_filter)
    raise ValueError(f"Unknown precision regime: {regime}")


# ---------------------------------------------------------------------------
# Contact Prediction Helper (exact EsmContactPredictionHead, quantized-safe)
# ---------------------------------------------------------------------------

def compute_contacts_from_attentions(
    model: nn.Module,
    input_ids: torch.Tensor,
    attentions: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Compute ESM-2 contact probabilities from forward attentions (fp32/fp16/bf16/int8 safe).

    Matches `EsmContactPredictionHead.forward` exactly while avoiding the PyTorch
    DynamicQuantizedLinear `.weight.device` attribute error (where `.weight` is a method).
    """
    from transformers.models.esm.modeling_esm import average_product_correct, symmetrize

    contact_head = model.esm.contact_head
    stacked = torch.stack(list(attentions), dim=1)  # (B, n_layers, n_heads, T, T)
    eos_mask = input_ids.ne(contact_head.eos_idx).to(stacked)
    eos_mask = eos_mask.unsqueeze(1) * eos_mask.unsqueeze(2)
    stacked = stacked * eos_mask[:, None, None, :, :]
    stacked = stacked[..., :-1, :-1]  # strip EOS
    stacked = stacked[..., 1:, 1:]    # strip BOS
    batch_size, n_layers, n_heads, seqlen, _ = stacked.size()
    feats = stacked.reshape(batch_size, n_layers * n_heads, seqlen, seqlen)
    feats = average_product_correct(symmetrize(feats))
    feats = feats.permute(0, 2, 3, 1)  # (B, L, L, n_layers * n_heads)

    reg = contact_head.regression
    if isinstance(reg, CastLinear):
        target_dtype = torch.float32
    elif hasattr(reg, "weight") and isinstance(reg.weight, torch.Tensor):
        target_dtype = reg.weight.dtype
    else:
        target_dtype = torch.float32

    logits = reg(feats.to(dtype=target_dtype)).squeeze(3)
    probs = contact_head.activation(logits)
    return probs.detach().cpu().float()


# ---------------------------------------------------------------------------
# Pure Metric Functions (unit-tested independently of checkpoints)
# ---------------------------------------------------------------------------

def compute_mutation_ranking_metrics(
    scores: np.ndarray,
    ref_scores: np.ndarray,
    protein_ids: Sequence[str],
) -> Dict[str, Any]:
    """Compare zero-shot missense mutation delta_log_p rankings against fp32 reference."""
    scores = np.asarray(scores, dtype=np.float64)
    ref_scores = np.asarray(ref_scores, dtype=np.float64)
    n = len(scores)
    if n < 2 or len(ref_scores) != n:
        raise ValueError("scores and ref_scores must have matching length >= 2")

    tau_res = kendalltau(scores, ref_scores)
    rho_res = spearmanr(scores, ref_scores)

    # Exact global pairwise inversions
    n_pairs = 0
    n_inv = 0
    for i in range(n):
        for j in range(i + 1, n):
            diff_ref = ref_scores[i] - ref_scores[j]
            if abs(diff_ref) < 1e-12:
                continue
            n_pairs += 1
            diff_cur = scores[i] - scores[j]
            if diff_cur * diff_ref < 0.0:
                n_inv += 1

    # Within-protein pairwise inversions and mean Kendall tau
    within_pairs = 0
    within_inv = 0
    within_taus: List[float] = []
    unique_prots = list(dict.fromkeys(protein_ids))
    per_protein_inversions: Dict[str, Dict[str, Any]] = {}
    for pname in unique_prots:
        idx = [k for k, p in enumerate(protein_ids) if p == pname]
        sub_s = scores[idx]
        sub_r = ref_scores[idx]
        t_p = float(kendalltau(sub_s, sub_r).statistic)
        within_taus.append(t_p)
        p_pairs = 0
        p_inv = 0
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                dr = sub_r[a] - sub_r[b]
                if abs(dr) < 1e-12:
                    continue
                p_pairs += 1
                if (sub_s[a] - sub_s[b]) * dr < 0.0:
                    p_inv += 1
        within_pairs += p_pairs
        within_inv += p_inv
        per_protein_inversions[pname] = {
            "n_mutations": len(idx),
            "kendall_tau": t_p,
            "n_pairs": p_pairs,
            "n_inversions": p_inv,
            "inversion_rate": float(p_inv / max(p_pairs, 1)),
        }

    # Most destabilizing mutations have the most negative delta_log_p
    order_ref = np.argsort(ref_scores)
    order_cur = np.argsort(scores)
    top5_ref = set(order_ref[:5].tolist())
    top5_cur = set(order_cur[:5].tolist())
    top10_ref = set(order_ref[:10].tolist())
    top10_cur = set(order_cur[:10].tolist())

    abs_err = np.abs(scores - ref_scores)
    sign_flips = int(np.sum((scores < 0.0) != (ref_scores < 0.0)))

    return {
        "n_mutations": int(n),
        "kendall_tau": float(tau_res.statistic),
        "spearman_rho": float(rho_res.statistic),
        "global_pairs": int(n_pairs),
        "global_inversions": int(n_inv),
        "global_inversion_rate": float(n_inv / max(n_pairs, 1)),
        "within_protein_pairs": int(within_pairs),
        "within_protein_inversions": int(within_inv),
        "within_protein_inversion_rate": float(within_inv / max(within_pairs, 1)),
        "within_protein_kendall_tau_mean": float(np.mean(within_taus)),
        "within_protein_kendall_tau_min": float(np.min(within_taus)),
        "top5_destabilizing_overlap": int(len(top5_ref & top5_cur)),
        "top5_destabilizing_jaccard": float(len(top5_ref & top5_cur) / len(top5_ref | top5_cur)),
        "top10_destabilizing_overlap": int(len(top10_ref & top10_cur)),
        "top10_destabilizing_jaccard": float(len(top10_ref & top10_cur) / len(top10_ref | top10_cur)),
        "delta_logp_mae": float(np.mean(abs_err)),
        "delta_logp_max_abs_err": float(np.max(abs_err)),
        "sign_flips": sign_flips,
        "per_protein": per_protein_inversions,
    }


def compute_contact_map_metrics(
    contacts_list: Sequence[np.ndarray],
    ref_contacts_list: Sequence[np.ndarray],
    protein_names: Sequence[str],
    min_sep: int = 24,
) -> Dict[str, Any]:
    """Evaluate long-range (|i - j| >= min_sep) Top-L and Top-L/5 contact fidelity vs fp32."""
    top_l_precisions: List[float] = []
    top_l_jaccards: List[float] = []
    top_l5_precisions: List[float] = []
    top_l5_jaccards: List[float] = []
    prob_maes: List[float] = []
    prob_rel_l2s: List[float] = []
    flip_rates: List[float] = []
    per_protein: Dict[str, Dict[str, Any]] = {}

    for pname, mat, ref in zip(protein_names, contacts_list, ref_contacts_list):
        mat = np.asarray(mat, dtype=np.float64)
        ref = np.asarray(ref, dtype=np.float64)
        L = mat.shape[0]
        iu, ju = np.triu_indices(L, k=min_sep)
        v_cur = mat[iu, ju]
        v_ref = ref[iu, ju]

        k_l = min(L, len(v_ref))
        k_l5 = max(1, min(L // 5, len(v_ref)))

        top_l_ref = set(np.argsort(-v_ref)[:k_l].tolist())
        top_l_cur = set(np.argsort(-v_cur)[:k_l].tolist())
        top_l5_ref = set(np.argsort(-v_ref)[:k_l5].tolist())
        top_l5_cur = set(np.argsort(-v_cur)[:k_l5].tolist())

        p_l = float(len(top_l_ref & top_l_cur) / k_l)
        j_l = float(len(top_l_ref & top_l_cur) / len(top_l_ref | top_l_cur))
        p_l5 = float(len(top_l5_ref & top_l5_cur) / k_l5)
        j_l5 = float(len(top_l5_ref & top_l5_cur) / len(top_l5_ref | top_l5_cur))
        mae = float(np.mean(np.abs(v_cur - v_ref)))
        rel_l2 = float(np.linalg.norm(v_cur - v_ref) / max(np.linalg.norm(v_ref), 1e-12))
        flips = float(np.mean((v_cur >= 0.5) != (v_ref >= 0.5)))

        top_l_precisions.append(p_l)
        top_l_jaccards.append(j_l)
        top_l5_precisions.append(p_l5)
        top_l5_jaccards.append(j_l5)
        prob_maes.append(mae)
        prob_rel_l2s.append(rel_l2)
        flip_rates.append(flips)

        per_protein[pname] = {
            "length": int(L),
            "n_long_range_pairs": int(len(v_ref)),
            "top_L_precision": p_l,
            "top_L_jaccard": j_l,
            "top_L5_precision": p_l5,
            "top_L5_jaccard": j_l5,
            "prob_mae": mae,
            "prob_rel_l2": rel_l2,
            "threshold_05_flip_rate": flips,
        }

    return {
        "min_sequence_separation": int(min_sep),
        "top_L_precision_mean": float(np.mean(top_l_precisions)),
        "top_L_precision_min": float(np.min(top_l_precisions)),
        "top_L_jaccard_mean": float(np.mean(top_l_jaccards)),
        "top_L_jaccard_min": float(np.min(top_l_jaccards)),
        "top_L5_precision_mean": float(np.mean(top_l5_precisions)),
        "top_L5_jaccard_mean": float(np.mean(top_l5_jaccards)),
        "prob_mae_mean": float(np.mean(prob_maes)),
        "prob_rel_l2_mean": float(np.mean(prob_rel_l2s)),
        "threshold_05_flip_rate_mean": float(np.mean(flip_rates)),
        "per_protein": per_protein,
    }


def compute_aggregate_logit_metrics(
    masked_logits: np.ndarray,
    ref_masked_logits: np.ndarray,
    unmasked_logits_list: Sequence[np.ndarray],
    ref_unmasked_logits_list: Sequence[np.ndarray],
    wt_token_ids: np.ndarray,
) -> Dict[str, Any]:
    """Compute masked/unmasked logit relative L2 drift, pseudo-perplexity drift, and argmax match."""
    finite = bool(
        np.all(np.isfinite(masked_logits))
        and all(np.all(np.isfinite(x)) for x in unmasked_logits_list)
    )
    if not finite:
        return {"all_finite": False}

    # Masked-site logit relative L2 drift
    diff_m = masked_logits - ref_masked_logits
    per_site_rel_l2 = np.linalg.norm(diff_m, axis=1) / np.maximum(
        np.linalg.norm(ref_masked_logits, axis=1), 1e-12
    )
    global_masked_rel_l2 = float(
        np.linalg.norm(diff_m) / max(np.linalg.norm(ref_masked_logits), 1e-12)
    )

    # Unmasked full-sequence logit relative L2 drift
    unmasked_rels = [
        float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))
        for a, b in zip(unmasked_logits_list, ref_unmasked_logits_list)
    ]

    # Masked-site pseudo-perplexity: exp(-mean(log P(wt_i | x_{\i})))
    def _log_softmax(x: np.ndarray) -> np.ndarray:
        m = np.max(x, axis=-1, keepdims=True)
        e = np.exp(x - m)
        return (x - m) - np.log(np.sum(e, axis=-1, keepdims=True))

    lsm_cur = _log_softmax(masked_logits)
    lsm_ref = _log_softmax(ref_masked_logits)
    idx = np.arange(len(wt_token_ids))
    wt_lp_cur = lsm_cur[idx, wt_token_ids]
    wt_lp_ref = lsm_ref[idx, wt_token_ids]

    pppl_cur = float(math.exp(-float(np.mean(wt_lp_cur))))
    pppl_ref = float(math.exp(-float(np.mean(wt_lp_ref))))
    pppl_rel_drift = float(abs(pppl_cur - pppl_ref) / max(pppl_ref, 1e-12))
    pppl_signed_pct = float(100.0 * (pppl_cur - pppl_ref) / max(pppl_ref, 1e-12))

    # Top-1 token prediction agreement vs fp32 and vs true WT
    pred_cur = np.argmax(masked_logits, axis=-1)
    pred_ref = np.argmax(ref_masked_logits, axis=-1)
    argmax_match_fp32 = float(np.mean(pred_cur == pred_ref))
    wt_recovery_cur = float(np.mean(pred_cur == wt_token_ids))
    wt_recovery_ref = float(np.mean(pred_ref == wt_token_ids))

    return {
        "all_finite": True,
        "masked_logit_rel_l2_global": global_masked_rel_l2,
        "masked_logit_rel_l2_mean": float(np.mean(per_site_rel_l2)),
        "masked_logit_rel_l2_p95": float(np.percentile(per_site_rel_l2, 95)),
        "masked_logit_rel_l2_max": float(np.max(per_site_rel_l2)),
        "unmasked_logit_rel_l2_mean": float(np.mean(unmasked_rels)),
        "masked_pppl": pppl_cur,
        "fp32_masked_pppl": pppl_ref,
        "masked_pppl_rel_drift": pppl_rel_drift,
        "masked_pppl_rel_drift_pct": float(100.0 * pppl_rel_drift),
        "masked_pppl_signed_drift_pct": pppl_signed_pct,
        "masked_top1_match_vs_fp32": argmax_match_fp32,
        "masked_wt_recovery_rate": wt_recovery_cur,
        "fp32_masked_wt_recovery_rate": wt_recovery_ref,
    }


# ---------------------------------------------------------------------------
# End-to-End Model Evaluation Helper
# ---------------------------------------------------------------------------

def evaluate_model_outputs(
    model: nn.Module,
    tokenizer: Any,
    panel: Sequence[ProteinEntry] = PROTEIN_PANEL,
) -> Dict[str, Any]:
    """Run real inference on all 7 proteins (unmasked + batched masked sites)."""
    t0 = time.perf_counter()
    mask_id = int(tokenizer.mask_token_id)

    unmasked_logits_list: List[np.ndarray] = []
    contacts_list: List[np.ndarray] = []
    masked_site_logits_rows: List[np.ndarray] = []
    delta_logp_scores: List[float] = []
    wt_token_ids: List[int] = []
    mutation_records: List[Dict[str, Any]] = []

    with torch.no_grad():
        for entry in panel:
            enc = tokenizer(entry.sequence, return_tensors="pt")
            input_ids = enc["input_ids"]
            attn_mask = enc["attention_mask"]

            # 1. Unmasked pass for full-sequence logits and structural contacts
            out_wt = model(input_ids=input_ids, attention_mask=attn_mask, output_attentions=True)
            logits_wt = out_wt.logits[0, 1:-1, :].detach().cpu().float().numpy()  # (L, V)
            contacts = compute_contacts_from_attentions(model, input_ids, out_wt.attentions)[0].numpy()
            unmasked_logits_list.append(logits_wt)
            contacts_list.append(contacts)

            # 2. Batched masked marginal pass (one masked sequence per mutation site)
            n_mut = len(entry.mutations)
            batch_ids = input_ids.repeat(n_mut, 1)
            batch_mask = attn_mask.repeat(n_mut, 1)
            site_token_positions: List[int] = []
            for row_idx, (pos, wt_aa, mut_aa, _role) in enumerate(entry.mutations):
                tok_pos = pos  # index 0 is <cls>, so 1-based residue pos maps to tok_pos
                wt_id = int(tokenizer.convert_tokens_to_ids(wt_aa))
                if int(batch_ids[row_idx, tok_pos].item()) != wt_id:
                    raise ValueError(
                        f"Tokenizer alignment mismatch in {entry.name} pos {pos}: "
                        f"got {int(batch_ids[row_idx, tok_pos].item())}, expected {wt_id}"
                    )
                batch_ids[row_idx, tok_pos] = mask_id
                site_token_positions.append(tok_pos)
                wt_token_ids.append(wt_id)

            out_masked = model(input_ids=batch_ids, attention_mask=batch_mask, output_attentions=False)
            logits_m = out_masked.logits.detach().cpu().float()  # (n_mut, T, V)

            for row_idx, (pos, wt_aa, mut_aa, role) in enumerate(entry.mutations):
                tok_pos = site_token_positions[row_idx]
                site_logits = logits_m[row_idx, tok_pos, :]  # (V,)
                log_probs = torch.log_softmax(site_logits, dim=-1)
                wt_id = int(tokenizer.convert_tokens_to_ids(wt_aa))
                mut_id = int(tokenizer.convert_tokens_to_ids(mut_aa))
                dlp = float((log_probs[mut_id] - log_probs[wt_id]).item())
                masked_site_logits_rows.append(site_logits.numpy())
                delta_logp_scores.append(dlp)
                mutation_records.append(
                    {
                        "protein": entry.name,
                        "uniprot_acc": entry.uniprot_acc,
                        "mutation": f"{wt_aa}{pos}{mut_aa}",
                        "role": role,
                        "delta_log_p": dlp,
                    }
                )

    elapsed = time.perf_counter() - t0
    return {
        "elapsed_sec": float(elapsed),
        "unmasked_logits": unmasked_logits_list,
        "contacts": contacts_list,
        "masked_site_logits": np.stack(masked_site_logits_rows, axis=0),
        "delta_log_p": np.asarray(delta_logp_scores, dtype=np.float64),
        "wt_token_ids": np.asarray(wt_token_ids, dtype=np.int64),
        "mutation_records": mutation_records,
    }


def compare_against_fp32(
    cur: Dict[str, Any],
    ref: Dict[str, Any],
    panel: Sequence[ProteinEntry] = PROTEIN_PANEL,
) -> Dict[str, Any]:
    """Bundle aggregate, mutation-ranking, and contact-map metrics against fp32."""
    protein_names = [p.name for p in panel]
    protein_ids = [r["protein"] for r in cur["mutation_records"]]
    agg = compute_aggregate_logit_metrics(
        masked_logits=cur["masked_site_logits"],
        ref_masked_logits=ref["masked_site_logits"],
        unmasked_logits_list=cur["unmasked_logits"],
        ref_unmasked_logits_list=ref["unmasked_logits"],
        wt_token_ids=ref["wt_token_ids"],
    )
    if not agg.get("all_finite", False):
        return {"all_finite": False, "elapsed_sec": cur["elapsed_sec"]}

    mut_metrics = compute_mutation_ranking_metrics(
        scores=cur["delta_log_p"],
        ref_scores=ref["delta_log_p"],
        protein_ids=protein_ids,
    )
    contact_metrics = compute_contact_map_metrics(
        contacts_list=cur["contacts"],
        ref_contacts_list=ref["contacts"],
        protein_names=protein_names,
        min_sep=24,
    )
    return {
        "all_finite": True,
        "elapsed_sec": float(cur["elapsed_sec"]),
        "aggregate": agg,
        "mutation_ranking": mut_metrics,
        "contact_map": contact_metrics,
    }


# ---------------------------------------------------------------------------
# Full Model Audit (Precision Sweep + Layer-Group Attribution + Surgical Guard)
# ---------------------------------------------------------------------------

def audit_single_model(model_id: str, panel: Sequence[ProteinEntry] = PROTEIN_PANEL) -> Dict[str, Any]:
    """Run the full precision, mutation, contact, attribution, and guard audit for one ESM-2 model."""
    from transformers import AutoTokenizer, EsmForMaskedLM

    print(f"\n=== Auditing {model_id} ===", flush=True)
    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    base_model = EsmForMaskedLM.from_pretrained(model_id, attn_implementation="eager").eval()
    load_sec = time.perf_counter() - t_load
    arch_summary = summarize_linear_groups(base_model)
    print(
        f"  Loaded in {load_sec:.2f}s | params={arch_summary['total_model_params']:,} | "
        f"linear_params={arch_summary['total_linear_params']:,}",
        flush=True,
    )

    # Sanity-check our quantized-safe contact helper against official model.esm.predict_contacts
    with torch.no_grad():
        sample_enc = tokenizer(panel[0].sequence, return_tensors="pt")
        out_chk = base_model(**sample_enc, output_attentions=True)
        c_helper = compute_contacts_from_attentions(base_model, sample_enc["input_ids"], out_chk.attentions)
        c_official = base_model.esm.predict_contacts(sample_enc["input_ids"], sample_enc["attention_mask"]).cpu().float()
        contact_helper_max_diff = float((c_helper - c_official).abs().max().item())
    if contact_helper_max_diff > 1e-5:
        raise RuntimeError(f"Contact helper mismatch vs predict_contacts: {contact_helper_max_diff}")
    print(f"  Verified contact helper vs official predict_contacts: max_abs_diff={contact_helper_max_diff:.2e}", flush=True)

    # 1. Precision sweep across fp32, fp16, bf16, int8_weight_only, int8_dynamic
    precision_results: Dict[str, Any] = {}
    ref_out = evaluate_model_outputs(build_precision_model(base_model, "fp32"), tokenizer, panel)
    precision_results["fp32"] = compare_against_fp32(ref_out, ref_out, panel)
    print(
        f"  [fp32]             time={ref_out['elapsed_sec']:.2f}s "
        f"pppl={precision_results['fp32']['aggregate']['masked_pppl']:.3f} "
        f"wt_rec={precision_results['fp32']['aggregate']['masked_wt_recovery_rate']*100:.1f}%",
        flush=True,
    )

    # Biological sanity check on fp32: conserved vs surface mutation delta_log_p separation
    conserved_scores = [
        r["delta_log_p"]
        for r in ref_out["mutation_records"]
        if r["role"].startswith("conserved") or r["role"].startswith("cancer_hotspot")
    ]
    surface_scores = [
        r["delta_log_p"]
        for r in ref_out["mutation_records"]
        if r["role"].startswith("conservative") or r["role"].startswith("variable")
    ]
    fp32_bio_sanity = {
        "n_conserved_or_hotspot": len(conserved_scores),
        "n_conservative_or_variable": len(surface_scores),
        "conserved_mean_delta_log_p": float(np.mean(conserved_scores)),
        "surface_mean_delta_log_p": float(np.mean(surface_scores)),
        "separation_nats": float(np.mean(surface_scores) - np.mean(conserved_scores)),
        "top5_destabilizing_fp32": sorted(
            ref_out["mutation_records"], key=lambda r: r["delta_log_p"]
        )[:5],
    }

    for prec in PRECISION_MODES[1:]:
        m_prec = build_precision_model(base_model, prec)
        out_prec = evaluate_model_outputs(m_prec, tokenizer, panel)
        res = compare_against_fp32(out_prec, ref_out, panel)
        precision_results[prec] = res
        agg = res["aggregate"]
        mut = res["mutation_ranking"]
        con = res["contact_map"]
        print(
            f"  [{prec:16s}] time={res['elapsed_sec']:.2f}s "
            f"logit_L2={agg['masked_logit_rel_l2_global']*100:.2f}% "
            f"pppl_drift={agg['masked_pppl_rel_drift_pct']:.2f}% "
            f"tau={mut['kendall_tau']:.4f} inv={mut['global_inversions']}/{mut['global_pairs']} "
            f"top5={mut['top5_destabilizing_overlap']}/5 "
            f"topL_jac={con['top_L_jaccard_mean']:.3f}",
            flush=True,
        )

    # 2. Layer-group attribution and surgical fp32 guard
    # Run for both int8_dynamic (W8A8) and bf16 (mixed-precision) so we capture both quantization and low-precision float behavior
    attribution_results: Dict[str, Any] = {}
    for target_regime in ("int8_dynamic", "bf16", "int8_weight_only"):
        print(f"  -- Layer-group attribution ({target_regime}) --", flush=True)
        single_group: Dict[str, Any] = {}
        keep_only_fp32: Dict[str, Any] = {}

        for g in LAYER_GROUPS:
            # Quantize / cast ONLY group g
            only_g = lambda name, grp=g: classify_esm_linear(name) == grp
            m_only = build_selective_regime(base_model, target_regime, only_g)
            res_only = compare_against_fp32(evaluate_model_outputs(m_only, tokenizer, panel), ref_out, panel)
            single_group[g] = res_only
            print(
                f"    only {g:12s}: logit_L2={res_only['aggregate']['masked_logit_rel_l2_global']*100:.2f}% "
                f"tau={res_only['mutation_ranking']['kendall_tau']:.4f} "
                f"inv={res_only['mutation_ranking']['global_inversions']} "
                f"topL_jac={res_only['contact_map']['top_L_jaccard_mean']:.3f}",
                flush=True,
            )

            # Surgical guard: quantize / cast ALL groups EXCEPT group g (keep ONLY group g in fp32)
            except_g = lambda name, grp=g: classify_esm_linear(name) != grp
            m_guard = build_selective_regime(base_model, target_regime, except_g)
            res_guard = compare_against_fp32(evaluate_model_outputs(m_guard, tokenizer, panel), ref_out, panel)
            res_guard["fp32_kept_group"] = g
            res_guard["fp32_linear_param_share_pct"] = arch_summary["groups"][g]["share_of_linear_pct"]
            res_guard["fp32_model_param_share_pct"] = arch_summary["groups"][g]["share_of_model_pct"]
            keep_only_fp32[g] = res_guard
            print(
                f"    guard keep {g:12s} fp32 ({res_guard['fp32_linear_param_share_pct']:5.1f}% lin): "
                f"logit_L2={res_guard['aggregate']['masked_logit_rel_l2_global']*100:.2f}% "
                f"tau={res_guard['mutation_ranking']['kendall_tau']:.4f} "
                f"inv={res_guard['mutation_ranking']['global_inversions']} "
                f"topL_jac={res_guard['contact_map']['top_L_jaccard_mean']:.3f}",
                flush=True,
            )

        # Rank groups by logit drift and mutation inversions when quantized alone
        top_logit_driver = max(
            LAYER_GROUPS,
            key=lambda grp: single_group[grp]["aggregate"]["masked_logit_rel_l2_global"],
        )
        top_ranking_driver = max(
            LAYER_GROUPS,
            key=lambda grp: single_group[grp]["mutation_ranking"]["global_inversions"],
        )
        top_contact_driver = min(
            LAYER_GROUPS,
            key=lambda grp: single_group[grp]["contact_map"]["top_L_jaccard_mean"],
        )

        # Also test a compact surgical guard keeping top-2 sensitive groups (e.g. attention + lm_head) if helpful
        # Specifically test keeping (attention + lm_head) and (ffn + lm_head) in fp32
        multi_guards: Dict[str, Any] = {}
        for guard_label, keep_set in (
            ("lm_head+contact_head", {"lm_head", "contact_head"}),
            ("attention+lm_head", {"attention", "lm_head"}),
            ("ffn+lm_head", {"ffn", "lm_head"}),
        ):
            except_set = lambda name, ks=keep_set: classify_esm_linear(name) not in ks
            m_mg = build_selective_regime(base_model, target_regime, except_set)
            res_mg = compare_against_fp32(evaluate_model_outputs(m_mg, tokenizer, panel), ref_out, panel)
            lin_share = sum(arch_summary["groups"][k]["share_of_linear_pct"] for k in keep_set)
            mod_share = sum(arch_summary["groups"][k]["share_of_model_pct"] for k in keep_set)
            res_mg["fp32_kept_groups"] = sorted(keep_set)
            res_mg["fp32_linear_param_share_pct"] = float(lin_share)
            res_mg["fp32_model_param_share_pct"] = float(mod_share)
            multi_guards[guard_label] = res_mg

        attribution_results[target_regime] = {
            "single_group_quantized": single_group,
            "surgical_fp32_guard_single_group": keep_only_fp32,
            "surgical_fp32_guard_multi_group": multi_guards,
            "top_logit_driver": top_logit_driver,
            "top_ranking_driver": top_ranking_driver,
            "top_contact_driver": top_contact_driver,
        }

    return {
        "model_id": model_id,
        "load_sec": float(load_sec),
        "contact_helper_max_diff_vs_official": contact_helper_max_diff,
        "architecture": arch_summary,
        "fp32_biological_sanity": fp32_bio_sanity,
        "precision_sweep": precision_results,
        "layer_group_attribution": attribution_results,
    }


# ---------------------------------------------------------------------------
# Markdown Summary Writer
# ---------------------------------------------------------------------------

def render_markdown_summary(report: Dict[str, Any]) -> str:
    """Render a clean, em-dash-free, exclamation-free Markdown report from measured JSON."""
    lines: List[str] = []
    n_global_pairs = int(report["dataset"]["n_global_pairs"])
    n_within_protein_pairs = int(report["dataset"]["n_within_protein_pairs"])
    lines.append("# ESM-2 Protein Language Model Precision Audit")
    lines.append("")
    lines.append(
        f"Measured on {report['dataset']['n_proteins']} canonical UniProt protein sequences "
        f"({report['dataset']['total_residues']} residues) and "
        f"{report['dataset']['n_mutations']} single-point missense mutations "
        f"({n_global_pairs} global mutation pairs, "
        f"{n_within_protein_pairs} within-protein pairs) "
        f"on CPU (`torch {report['environment']['torch_version']}`, "
        f"`transformers {report['environment']['transformers_version']}`)."
    )
    lines.append("")

    for model_id, mdata in report["models"].items():
        arch = mdata["architecture"]
        sanity = mdata["fp32_biological_sanity"]
        lines.append(f"## {model_id} ({arch['total_model_params']:,} parameters)")
        lines.append("")
        lines.append(
            f"Baseline `fp32` biological sanity check: conserved/hotspot mutations score "
            f"{sanity['conserved_mean_delta_log_p']:.2f} nats mean delta-log-P vs "
            f"{sanity['surface_mean_delta_log_p']:.2f} nats for conservative/variable surface mutations "
            f"(separation: {sanity['separation_nats']:.2f} nats). "
            f"Contact helper verified against `esm.predict_contacts` "
            f"(max abs diff: {mdata['contact_helper_max_diff_vs_official']:.2e})."
        )
        lines.append("")
        lines.append("### 1. Precision Sweep: Aggregate vs Biological Invariants")
        lines.append("")
        lines.append(
            "| Precision | Masked Logit Rel L2 (%) | PPPL Rel Drift (%) | Top-1 vs fp32 (%) | "
            f"Mutation Kendall tau | Global Inv. (of {n_global_pairs:,}) | "
            f"Within-Prot Inv. (of {n_within_protein_pairs:,}) | "
            "Top-5 Destab. Overlap | Long-Range Top-L Jaccard | Top-L/5 Jaccard |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for prec in PRECISION_MODES:
            r = mdata["precision_sweep"][prec]
            agg = r["aggregate"]
            mut = r["mutation_ranking"]
            con = r["contact_map"]
            lines.append(
                f"| `{prec}` | {agg['masked_logit_rel_l2_global']*100:.2f}% | "
                f"{agg['masked_pppl_rel_drift_pct']:.2f}% | "
                f"{agg['masked_top1_match_vs_fp32']*100:.1f}% | "
                f"{mut['kendall_tau']:.4f} | "
                f"{mut['global_inversions']} ({mut['global_inversion_rate']*100:.2f}%) | "
                f"{mut['within_protein_inversions']} ({mut['within_protein_inversion_rate']*100:.2f}%) | "
                f"{mut['top5_destabilizing_overlap']}/5 | "
                f"{con['top_L_jaccard_mean']:.3f} | "
                f"{con['top_L5_jaccard_mean']:.3f} |"
            )
        lines.append("")

        for regime in ("int8_dynamic", "bf16"):
            att = mdata["layer_group_attribution"][regime]
            lines.append(f"### 2. Layer-Group Attribution and Surgical `fp32` Guard (`{regime}`)")
            lines.append("")
            lines.append(
                f"Top logit driver: `{att['top_logit_driver']}`; "
                f"top ranking-inversion driver: `{att['top_ranking_driver']}`; "
                f"top contact-drift driver: `{att['top_contact_driver']}`."
            )
            lines.append("")
            lines.append(
                "| Submodule Configuration | Linear Params in fp32 (%) | Masked Logit Rel L2 (%) | "
                "PPPL Drift (%) | Kendall tau | Global Inv. | Top-5 Overlap | Top-L Contact Jaccard |"
            )
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            full_r = mdata["precision_sweep"][regime]
            lines.append(
                f"| Full `{regime}` (no guard) | 0.0% | "
                f"{full_r['aggregate']['masked_logit_rel_l2_global']*100:.2f}% | "
                f"{full_r['aggregate']['masked_pppl_rel_drift_pct']:.2f}% | "
                f"{full_r['mutation_ranking']['kendall_tau']:.4f} | "
                f"{full_r['mutation_ranking']['global_inversions']} | "
                f"{full_r['mutation_ranking']['top5_destabilizing_overlap']}/5 | "
                f"{full_r['contact_map']['top_L_jaccard_mean']:.3f} |"
            )
            for g in LAYER_GROUPS:
                sg = att["single_group_quantized"][g]
                fp32_pct = 100.0 - arch["groups"][g]["share_of_linear_pct"]
                lines.append(
                    f"| Only `{g}` in `{regime}` | {fp32_pct:.1f}% | "
                    f"{sg['aggregate']['masked_logit_rel_l2_global']*100:.2f}% | "
                    f"{sg['aggregate']['masked_pppl_rel_drift_pct']:.2f}% | "
                    f"{sg['mutation_ranking']['kendall_tau']:.4f} | "
                    f"{sg['mutation_ranking']['global_inversions']} | "
                    f"{sg['mutation_ranking']['top5_destabilizing_overlap']}/5 | "
                    f"{sg['contact_map']['top_L_jaccard_mean']:.3f} |"
                )
            for g in LAYER_GROUPS:
                gd = att["surgical_fp32_guard_single_group"][g]
                lines.append(
                    f"| Surgical guard: keep `{g}` in `fp32` | {gd['fp32_linear_param_share_pct']:.1f}% | "
                    f"{gd['aggregate']['masked_logit_rel_l2_global']*100:.2f}% | "
                    f"{gd['aggregate']['masked_pppl_rel_drift_pct']:.2f}% | "
                    f"{gd['mutation_ranking']['kendall_tau']:.4f} | "
                    f"{gd['mutation_ranking']['global_inversions']} | "
                    f"{gd['mutation_ranking']['top5_destabilizing_overlap']}/5 | "
                    f"{gd['contact_map']['top_L_jaccard_mean']:.3f} |"
                )
            for label, mg in att["surgical_fp32_guard_multi_group"].items():
                lines.append(
                    f"| Surgical guard: keep `{label}` in `fp32` | {mg['fp32_linear_param_share_pct']:.1f}% | "
                    f"{mg['aggregate']['masked_logit_rel_l2_global']*100:.2f}% | "
                    f"{mg['aggregate']['masked_pppl_rel_drift_pct']:.2f}% | "
                    f"{mg['mutation_ranking']['kendall_tau']:.4f} | "
                    f"{mg['mutation_ranking']['global_inversions']} | "
                    f"{mg['mutation_ranking']['top5_destabilizing_overlap']}/5 | "
                    f"{mg['contact_map']['top_L_jaccard_mean']:.3f} |"
                )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_audit(
    model_ids: Sequence[str],
    out_dir: Path,
) -> Dict[str, Any]:
    """Run the complete verified ESM-2 precision audit and write JSON + Markdown outputs."""
    import transformers

    validate_protein_panel(PROTEIN_PANEL)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    models_report: Dict[str, Any] = {}
    for mid in model_ids:
        models_report[mid] = audit_single_model(mid, PROTEIN_PANEL)

    n_muts = sum(len(p.mutations) for p in PROTEIN_PANEL)
    n_within_pairs = sum(len(p.mutations) * (len(p.mutations) - 1) // 2 for p in PROTEIN_PANEL)

    report: Dict[str, Any] = {
        "audit_name": "esm2_precision_audit",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_runtime_sec": float(time.perf_counter() - t_start),
        "environment": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "device": "cpu",
            "platform": platform.platform(),
        },
        "dataset": {
            "source": "Canonical UniProt sequences (rest.uniprot.org)",
            "n_proteins": len(PROTEIN_PANEL),
            "total_residues": int(sum(len(p.sequence) for p in PROTEIN_PANEL)),
            "n_mutations": int(n_muts),
            "n_global_pairs": int(n_muts * (n_muts - 1) // 2),
            "n_within_protein_pairs": int(n_within_pairs),
            "proteins": [
                {
                    "name": p.name,
                    "uniprot_acc": p.uniprot_acc,
                    "uniprot_range": p.uniprot_range,
                    "length": len(p.sequence),
                    "n_mutations": len(p.mutations),
                }
                for p in PROTEIN_PANEL
            ],
        },
        "models": models_report,
    }

    json_path = out_dir / "esm2_audit_results.json"
    md_path = out_dir / "esm2_audit_summary.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_summary(report), encoding="utf-8")
    print(f"\nSaved JSON to {json_path}", flush=True)
    print(f"Saved summary to {md_path}", flush=True)
    print(f"Total runtime: {report['total_runtime_sec']:.2f}s", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real ESM-2 precision and biological invariant audit.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["facebook/esm2_t6_8M_UR50D", "facebook/esm2_t12_35M_UR50D"],
        help="Hugging Face ESM-2 model IDs to audit.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
        help="Directory for JSON and Markdown outputs.",
    )
    args = parser.parse_args()
    run_audit(args.models, args.out_dir)


if __name__ == "__main__":
    main()
