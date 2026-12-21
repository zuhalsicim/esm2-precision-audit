> **Archived note:** Active development moved into [invaria v1.1.0](https://github.com/zuhalsicim/invaria) (`precision.quantization_collapse` and `bio.structure_stereochemistry`).

# esm2-precision-audit

<p>
  <a href="https://github.com/marketplace/actions/protein-geometry-audit-gate"><img src="https://img.shields.io/badge/GitHub%20Marketplace-Protein%20Geometry%20Audit%20Gate-blue?logo=github" alt="GitHub Marketplace"></a>
  <a href="https://github.com/zuhalsicim/esm2-precision-audit/actions/workflows/ci.yml"><img src="https://github.com/zuhalsicim/esm2-precision-audit/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://doi.org/10.5281/zenodo.24952003"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24952003.svg" alt="DOI"></a>
  <a href="https://doi.org/10.5281/zenodo.24952062"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24952062.svg" alt="Preprint DOI"></a>
  <a href="https://huggingface.co/spaces/ZuhalSicim/esm2-precision-explorer"><img src="https://img.shields.io/badge/HF%20Space-esm2--precision--explorer-0F766E.svg" alt="HF Space: ZuhalSicim/esm2-precision-explorer"></a>
  <a href="https://huggingface.co/collections/ZuhalSicim/silent-failures-in-scientific-ml-6b17000a07f893ece435e6a7"><img src="https://img.shields.io/badge/HF%20Collection-Silent%20Failures%20in%20SciML-1B6B73.svg" alt="HF Collection: Silent Failures in Scientific ML"></a>
  <a href="https://zuhalsicimkaradavut.com/blog/esm2-precision-audit/"><img src="https://img.shields.io/badge/Write--Up-zuhalsicimkaradavut.com-2C3E50.svg" alt="Canonical Write-Up"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-52525B.svg" alt="License: Apache-2.0"></a>
</p>

Numerical precision audit of Meta ESM-2 protein language models (`facebook/esm2_t6_8M_UR50D` and `facebook/esm2_t12_35M_UR50D`) measuring when small aggregate perplexity drift hides broken biological invariants.

Under dynamic `int8` quantization (`W8A8`), masked pseudo-perplexity (PPPL) moves by only `1.76%` on 8M and `2.01%` on 35M. Behind that small aggregate shift, long-range residue contact maps (`|i - j| >= 24`) drop to `0.416` and `0.422` Top-L Jaccard, and `89` (8M) and `64` (35M) of 1,540 single-point missense mutation pairs invert their zero-shot rank order. Keeping `lm_head` and `contact_head` in `fp32` protects `0.74%` of linear parameters on 35M (`1.51%` on 8M) while recovering both invariants better than keeping all feed-forward blocks (`66.2%` of linear parameters) in `fp32`.

<p>
  <img src="results/esm2_precision_hero.png" alt="ESM-2 precision audit: biological invariants across precision regimes and surgical fp32 guard attribution">
</p>

## Audit Setup

Both official checkpoints (`7,512,474` parameters for `esm2_t6_8M_UR50D` and `33,501,394` parameters for `esm2_t12_35M_UR50D`) are audited in `fp32`, `fp16`, `bf16`, weight-only `int8` (`W8A32`), and dynamic `int8` (`W8A8`) on:

- **7 canonical UniProt protein sequences (644 residues total):** Human Ubiquitin (`P0CG48`), Proinsulin (`P01308`), Cytochrome c (`P99999`), Lysozyme C core (`P61626`), p53 DNA-binding domain hotspots (`P04637`), Hemoglobin Alpha (`P69905`), and GFP chromophore core (`P42212`).
- **56 curated single-point missense mutations** (8 per protein, split evenly between conserved or active-site hotspots and conservative or surface substitutions), giving 1,540 global mutation pairs and 196 within-protein pairs.
- **Long-range structural contacts (`|i - j| >= 24`)** predicted by `EsmContactPredictionHead`, verified to `0.00e+00` maximum absolute difference against `esm.predict_contacts`.

In `fp32`, conserved and hotspot mutations score more negatively than conservative surface substitutions by `0.70` nats on 8M (`-0.89` vs `-0.19`) and `1.60` nats on 35M (`-1.97` vs `-0.37`).

## Precision Sweep Results (8M and 35M)

### `facebook/esm2_t6_8M_UR50D` (7.51M parameters)

| Precision | Masked Logit Rel L2 | PPPL Rel Drift | Top-1 vs fp32 | Mutation Kendall tau | Global Inv. (/1,540) | Within-Prot Inv. (/196) | Top-5 Overlap | Long-Range Top-L Jaccard | Top-L/5 Jaccard |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp32` | 0.00% | 0.00% | 100.0% | 1.0000 | 0 (0.00%) | 0 (0.00%) | 5/5 | 1.000 | 1.000 |
| `fp16` | 0.05% | 0.03% | 96.4% | 1.0000 | 0 (0.00%) | 0 (0.00%) | 5/5 | 0.988 | 1.000 |
| `bf16` | 0.39% | 0.78% | 92.9% | 0.9873 | 9 (0.58%) | 2 (1.02%) | 5/5 | 0.945 | 0.925 |
| `int8_weight_only` (W8A32) | 0.46% | 0.19% | 91.1% | 0.9766 | 18 (1.17%) | 5 (2.55%) | 4/5 | 0.955 | 0.906 |
| `int8_dynamic` (W8A8) | 2.44% | 1.76% | 91.1% | 0.8844 | 89 (5.78%) | 9 (4.59%) | 4/5 | 0.416 | 0.455 |

### `facebook/esm2_t12_35M_UR50D` (33.50M parameters)

| Precision | Masked Logit Rel L2 | PPPL Rel Drift | Top-1 vs fp32 | Mutation Kendall tau | Global Inv. (/1,540) | Within-Prot Inv. (/196) | Top-5 Overlap | Long-Range Top-L Jaccard | Top-L/5 Jaccard |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp32` | 0.00% | 0.00% | 100.0% | 1.0000 | 0 (0.00%) | 0 (0.00%) | 5/5 | 1.000 | 1.000 |
| `fp16` | 0.05% | 0.00% | 100.0% | 1.0000 | 0 (0.00%) | 0 (0.00%) | 5/5 | 0.988 | 1.000 |
| `bf16` | 0.42% | 0.05% | 98.2% | 0.9948 | 4 (0.26%) | 1 (0.51%) | 5/5 | 0.949 | 0.940 |
| `int8_weight_only` (W8A32) | 0.46% | 0.19% | 96.4% | 0.9883 | 9 (0.58%) | 2 (1.02%) | 5/5 | 0.950 | 0.962 |
| `int8_dynamic` (W8A8) | 3.46% | 2.01% | 87.5% | 0.9169 | 64 (4.16%) | 11 (5.61%) | 5/5 | 0.422 | 0.512 |

## The 241-Parameter `contact_head` Bottleneck

Layer-group attribution quantizes one linear submodule group at a time (`attention`, `ffn`, `lm_head`, `contact_head`) while leaving the rest of the network in `fp32`.

In `esm2_t12_35M_UR50D`, `contact_head` is a single logistic regression projection with **241 parameters** (`0.0007%` of linear weights; 121 parameters or `0.0016%` on 8M). Because it reads symmetrized attention maps on a side branch, quantizing only `contact_head` leaves masked logit L2 drift at `0.00%`, masked PPPL drift at `0.00%`, and mutation inversions at `0`, while collapsing long-range Top-L contact Jaccard to `0.444` (35M) and `0.464` (8M). Any evaluation suite that checks only masked-token loss or perplexity cannot see that failure.

## Sub-1% Surgical `fp32` Guard (`lm_head + contact_head`)

Keeping only `lm_head` and `contact_head` in `fp32` protects `0.74%` of linear parameters on 35M (`1.51%` on 8M) while leaving over `98%` of linear weights in `int8_dynamic`. By contrast, keeping only `attention` in `fp32` (`33.10%` of linear parameters on 35M, `32.86%` on 8M) regresses past full unguarded `int8_dynamic` on both checkpoints: masked PPPL drift rises from `2.01%` to `5.80%` on 35M (`1.76%` to `1.84%` on 8M), global mutation inversions rise from `64` to `79` on 35M (`89` to `99` on 8M), and top-5 destabilizing overlap on 35M drops from `5/5` to `4/5`:

### `facebook/esm2_t12_35M_UR50D` (`int8_dynamic` attribution and guards)

| Configuration | Linear Params in fp32 | Masked Logit Rel L2 | PPPL Drift | Kendall tau | Global Inv. (/1,540) | Top-L Contact Jaccard |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full `int8_dynamic` (no guard) | 0.00% | 3.46% | 2.01% | 0.9169 | 64 | 0.422 |
| Only `contact_head` quantized (241 params) | 99.9993% | 0.00% | 0.00% | 1.0000 | 0 | 0.444 |
| Guard: keep `attention` in `fp32` | 33.10% | 2.89% | 5.80% | 0.8974 | 79 | 0.451 |
| Guard: keep `ffn` in `fp32` | 66.16% | 1.65% | 1.18% | 0.9338 | 51 | 0.434 |
| Guard: keep `lm_head` in `fp32` | 0.74% | 3.07% | 1.87% | 0.9416 | 45 | 0.422 |
| Guard: keep `contact_head` in `fp32` | 0.0007% | 3.46% | 2.01% | 0.9169 | 64 | 0.740 |
| Guard: keep `lm_head + contact_head` in `fp32` | **0.74%** | 3.07% | 1.87% | **0.9416** | **45** | **0.740** |

### `facebook/esm2_t6_8M_UR50D` (`int8_dynamic` attribution and guards)

| Configuration | Linear Params in fp32 | Masked Logit Rel L2 | PPPL Drift | Kendall tau | Global Inv. (/1,540) | Top-L Contact Jaccard |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full `int8_dynamic` (no guard) | 0.00% | 2.44% | 1.76% | 0.8844 | 89 | 0.416 |
| Only `contact_head` quantized (121 params) | 99.9984% | 0.00% | 0.00% | 1.0000 | 0 | 0.464 |
| Guard: keep `attention` in `fp32` | 32.86% | 2.59% | 1.84% | 0.8714 | 99 | 0.464 |
| Guard: keep `ffn` in `fp32` | 65.63% | 1.63% | 1.07% | 0.9286 | 55 | 0.465 |
| Guard: keep `lm_head` in `fp32` | 1.51% | 2.38% | 1.55% | 0.9260 | 57 | 0.416 |
| Guard: keep `contact_head` in `fp32` | 0.0016% | 2.44% | 1.76% | 0.8844 | 89 | 0.776 |
| Guard: keep `lm_head + contact_head` in `fp32` | **1.51%** | 2.38% | 1.55% | **0.9260** | **57** | **0.776** |

## Protein Geometry Audit Gate

`structure_geometry_gate.py` is a pure-Python physical geometry checker for PDB and mmCIF protein and ligand structures. It uses only the Python 3 standard library (`python3 -I`) and runs four checks on model 1 coordinates:

- **Heavy-atom steric clashes:** O(N) 3D spatial cell hash grid flagging non-hydrogen atom pairs closer than `2.2 A` by default, while excluding intra-residue pairs, adjacent polymer residues, and covalent `CYS` `SG`-`SG` disulfide bridges (`>= 1.8 A`).
- **Backbone C-alpha spacing:** checks consecutive residue `CA`-`CA` distances against `[2.8, 4.2] A`.
- **Peptide C-N bond length:** checks consecutive `C(i)`-`N(i+1)` distances against `[1.15, 1.55] A`.
- **L-amino-acid chirality:** checks the signed improper volume `dot(cross(N - CA, C - CA), CB - CA) > 0` for all 19 standard non-glycine amino acids to catch D-enantiomer inversions.

Run the gate directly on a structure file or try the built-in L-peptide vs mutant demo:

```bash
python3 -I structure_geometry_gate.py --structure path/to/structure.cif --json
python3 -I structure_geometry_gate.py --demo
```

Or install the package to expose the `protein-geometry-audit` command:

```bash
pip install --no-deps .
protein-geometry-audit --structure tests/fixtures/valid_l_peptide.pdb
```

Use it as a GitHub Action in CI workflows:

```yaml
- name: Check predicted protein geometry
  uses: zuhalsicim/esm2-precision-audit@v0
  with:
    structure-file: path/to/predicted.cif
    clash-cutoff: "2.2"
    max-clashes: "0"
    fail-on-violation: "true"
```

## Repository Structure

- `structure_geometry_gate.py`: pure-Python PDB and mmCIF physical geometry checker and CLI (`protein-geometry-audit`).
- `action.yml`: composite GitHub Action wrapping `structure_geometry_gate.py` with zero external downloads.
- `audit_esm2.py`: complete precision sweep, mutation-ranking and contact-map evaluators, and layer-group attribution script.
- `make_hero_chart.py`: generates `results/esm2_precision_hero.png` directly from `results/esm2_audit_results.json`.
- `results/esm2_audit_results.json`: full measured JSON output for both ESM-2 checkpoints (`torch 2.8.0+cpu`).
- `results/esm2_audit_summary.md`: generated Markdown tables for all precision modes, `int8_dynamic`, and `bf16` attributions.
- `results/esm2_precision_hero.png`: two-panel figure summarizing precision regimes and the surgical `fp32` guard.
- `paper2_compbio_addendum.md`: LaTeX-ready paragraph and table snippet grounded in `results/esm2_audit_results.json`.
- `tests/test_esm2_audit.py`: verification suite covering protein panel integrity, metric identities, saved JSON invariants, and live CPU reproducibility against `facebook/esm2_t6_8M_UR50D`.
- `tests/test_structure_geometry_gate.py`: unit and CLI tests for PDB and mmCIF parsing, steric clashes, disulfide exemptions, backbone spacing, peptide bonds, L vs D chirality, and isolated `python3 -I` execution.

## Reproduction

Install CPU PyTorch and project dependencies (Python 3.12):

```bash
pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.8.0"
pip install -r requirements.txt
```

Run the checks that use the saved results and do not download weights:

```bash
pytest -q --deselect tests/test_esm2_audit.py::test_live_reproducibility_esm2_8m
```

Run the live check on its own (downloads `facebook/esm2_t6_8M_UR50D` and runs it on CPU):

```bash
pytest -q tests/test_esm2_audit.py::test_live_reproducibility_esm2_8m
```

Run the full test suite, including the live check (the command CI runs):

```bash
pytest -v
```

Re-run the full 8M and 35M precision audit and regenerate the hero figure:

```bash
python audit_esm2.py
python make_hero_chart.py
```

## Related Links

- Interactive Explorer Space: [ZuhalSicim/esm2-precision-explorer](https://huggingface.co/spaces/ZuhalSicim/esm2-precision-explorer)
- Technical Write-Up: [zuhalsicimkaradavut.com/blog/esm2-precision-audit/](https://zuhalsicimkaradavut.com/blog/esm2-precision-audit/)
- Hugging Face Collection: [Silent Failures in Scientific ML](https://huggingface.co/collections/ZuhalSicim/silent-failures-in-scientific-ml-6b17000a07f893ece435e6a7)
- Audited Checkpoints: [facebook/esm2_t6_8M_UR50D](https://huggingface.co/facebook/esm2_t6_8M_UR50D) and [facebook/esm2_t12_35M_UR50D](https://huggingface.co/facebook/esm2_t12_35M_UR50D)
- Software Archive (`v0.1.0`): [10.5281/zenodo.24952003](https://doi.org/10.5281/zenodo.24952003)
- Companion 5-Domain Preprint: [10.5281/zenodo.24952062](https://doi.org/10.5281/zenodo.24952062)
- Citation metadata: [CITATION.cff](CITATION.cff)
