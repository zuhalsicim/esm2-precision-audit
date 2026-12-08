"""Verification suite for the pure-Python protein and ligand geometry gate.

Covers:
1. PDB parsing (ATOM/HETATM, altLoc filtering, model 1 selection, error handling).
2. mmCIF parsing (_atom_site loops, quoted tokens, multiline blocks, auth/label fallback, model 1).
3. Heavy-atom steric clash detection via 3D cell hash grid, hydrogen exclusion, and CYS SG-SG disulfide exemption.
4. Backbone C-alpha spacing and peptide C-N bond checks.
5. Exact L-amino-acid vs D-amino-acid chirality sign verification (including SO(3) rotation invariance).
6. CLI flags, JSON output, GITHUB_OUTPUT, GITHUB_STEP_SUMMARY, exit codes, and isolated `python -I` execution.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import structure_geometry_gate as sgg  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"
VALID_PDB = FIXTURES / "valid_l_peptide.pdb"
FAILING_PDB = FIXTURES / "failing_clash_d_ala.pdb"
FAILING_CIF = FIXTURES / "failing_clash_d_ala.cif"


def _make_atom(
    serial: int,
    name: str,
    resname: str,
    chain_id: str,
    resseq: int,
    coords: tuple[float, float, float],
    element: str = "C",
    record_type: str = "ATOM",
    icode: str = "",
) -> sgg.Atom:
    return sgg.Atom(
        record_type=record_type,
        serial=serial,
        name=name,
        resname=resname,
        chain_id=chain_id,
        resseq=resseq,
        icode=icode,
        x=coords[0],
        y=coords[1],
        z=coords[2],
        element=element,
    )


def test_fixtures_audit_pass_and_fail() -> None:
    valid = sgg.audit_structure_file(VALID_PDB)
    assert valid["format"] == "pdb"
    assert valid["passed"] is True
    assert valid["status"] == "pass"
    assert valid["atom_count"] == 20
    assert valid["residue_count"] == 4
    assert valid["clash_count"] == 0
    assert valid["ca_spacing_violations"] == 0
    assert valid["peptide_bond_violations"] == 0
    assert valid["chirality_violations"] == 0

    for path, expected_fmt in ((FAILING_PDB, "pdb"), (FAILING_CIF, "mmcif")):
        failed = sgg.audit_structure_file(path)
        assert failed["format"] == expected_fmt
        assert failed["passed"] is False
        assert failed["status"] == "fail"
        assert failed["atom_count"] == 21
        assert failed["residue_count"] == 5
        assert failed["clash_count"] >= 1
        assert failed["ca_spacing_violations"] == 0
        assert failed["peptide_bond_violations"] == 0
        assert failed["chirality_violations"] == 1


def test_pdb_altloc_and_multimodel_filtering() -> None:
    pdb_text = "\n".join(
        [
            "MODEL        1",
            "ATOM      1  N   ALA A   1      -1.458   0.000   0.000  1.00 20.00           N",
            "ATOM      2  CA AALA A   1       0.000   0.000   0.000  0.50 20.00           C",
            "ATOM      3  CA BALA A   1       0.100   0.100   0.100  0.50 20.00           C",
            "ATOM      4  C   ALA A   1       0.551   1.420   0.000  1.00 20.00           C",
            "ATOM      5  CB  ALA A   1       0.529  -0.774  -1.205  1.00 20.00           C",
            "ENDMDL",
            "MODEL        2",
            "ATOM      6  CB  ALA A   1       0.529  -0.774   1.205  1.00 20.00           C",
            "ENDMDL",
        ]
    )
    atoms = sgg.parse_pdb(pdb_text)
    assert len(atoms) == 4
    assert [a.serial for a in atoms] == [1, 2, 4, 5]
    report = sgg.audit_atoms(atoms)
    assert report["passed"] is True
    assert report["chirality_violations"] == 0


def test_mmcif_quoted_tokens_multiline_and_model_selection() -> None:
    cif_text = """data_test_struct
_entry.id TEST
_struct.title
;
Multiline description
with _atom_site.fake text inside
;
# Comment line
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.auth_atom_id
_atom_site.label_alt_id
_atom_site.auth_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.pdbx_PDB_model_num
ATOM   1 N  N     . ALA A 1 -1.458  0.000  0.000 1
ATOM   2 C  CA    A ALA A 1  0.000  0.000  0.000 1
ATOM   3 C  CA    B ALA A 1  0.200  0.200  0.200 1
ATOM   4 C  C     . ALA A 1  0.551  1.420  0.000 1
ATOM   5 C  CB    . ALA A 1  0.529 -0.774 -1.205 1
HETATM 6 O  'O5'' . LIG B . 10.000 10.000 10.000 1
ATOM   7 C  CB    . ALA A 1  0.529 -0.774  1.205 2
"""
    atoms = sgg.parse_mmcif(cif_text)
    assert len(atoms) == 5
    assert atoms[-1].name == "O5'"
    assert atoms[-1].record_type == "HETATM"
    assert atoms[-1].resseq == 0
    report = sgg.audit_atoms(atoms)
    assert report["passed"] is True


def test_malformed_pdb_and_mmcif_raise_value_error() -> None:
    with pytest.raises(ValueError, match="too short"):
        sgg.parse_pdb("ATOM      1  CA  ALA A   1   0.000")
    with pytest.raises(ValueError, match="Non-finite"):
        sgg.parse_pdb("ATOM      1  CA  ALA A   1         nan   0.000   0.000  1.00 20.00           C")
    with pytest.raises(ValueError, match="No valid"):
        sgg.parse_pdb("REMARK empty file\nEND\n")

    with pytest.raises(ValueError, match="not divisible"):
        sgg.parse_mmcif("loop_\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n1.0 2.0\n")
    with pytest.raises(ValueError, match="Missing required"):
        sgg.parse_mmcif("loop_\n_atom_site.label_atom_id\n_atom_site.Cartn_x\nCA 1.0\n")
    with pytest.raises(ValueError, match="Unterminated quoted"):
        sgg.parse_mmcif("data_x\n_struct.title 'unterminated\n")
    with pytest.raises(ValueError, match="No valid _atom_site"):
        sgg.parse_mmcif("data_empty\n_entry.id EMPTY\n")


def test_steric_clashes_hydrogens_and_disulfide_exemption() -> None:
    atoms = [
        _make_atom(1, "CA", "ALA", "A", 1, (0.0, 0.0, 0.0), "C"),
        # Hydrogen right on top of CA (explicit H element and blank-element H name)
        _make_atom(2, "H", "ALA", "A", 5, (0.5, 0.0, 0.0), "H"),
        _make_atom(3, "1HB", "ALA", "A", 6, (0.6, 0.0, 0.0), ""),
        # Adjacent polymer residue heavy atom close to residue 1 (exempted)
        _make_atom(4, "CA", "ALA", "A", 2, (1.5, 0.0, 0.0), "C"),
        # Valid disulfide bridge CYS SG-SG at 2.03 A (exempted)
        _make_atom(5, "SG", "CYS", "A", 10, (10.0, 0.0, 0.0), "S"),
        _make_atom(6, "SG", "CYS", "A", 30, (12.03, 0.0, 0.0), "S"),
        # Mercury HETATM with explicit element HG must NOT be treated as hydrogen
        _make_atom(7, "HG", "HG", "B", 200, (-1.5, 0.0, 0.0), "HG", record_type="HETATM"),
    ]
    clashes = sgg.find_steric_clashes(atoms, clash_cutoff=2.2)
    assert len(clashes) == 1
    assert clashes[0]["serial_a"] == 1
    assert clashes[0]["serial_b"] == 7
    assert clashes[0]["distance_angstrom"] == pytest.approx(1.5, abs=1e-4)

    # Disulfide SG-SG crushed below 1.8 A must still be flagged as a clash
    crushed_disulfide = [
        _make_atom(1, "SG", "CYS", "A", 10, (0.0, 0.0, 0.0), "S"),
        _make_atom(2, "SG", "CYS", "A", 30, (1.2, 0.0, 0.0), "S"),
    ]
    crushed = sgg.find_steric_clashes(crushed_disulfide, clash_cutoff=2.2)
    assert len(crushed) == 1
    assert crushed[0]["distance_angstrom"] == pytest.approx(1.2, abs=1e-4)


def test_spatial_grid_matches_bruteforce_on_large_coordinate_set() -> None:
    atoms: list[sgg.Atom] = []
    serial = 1
    for i in range(150):
        # Deterministic spiral with controlled close contacts across spatial grid cells
        angle = i * 0.7
        radius = 3.0 + (i % 5) * 0.35
        z = (i // 5) * 1.4
        atoms.append(
            _make_atom(
                serial,
                "CA",
                "ALA",
                "A",
                i + 1,
                (radius * math.cos(angle), radius * math.sin(angle), z),
                "C",
            )
        )
        serial += 1

    cutoff = 2.2
    grid_clashes = sgg.find_steric_clashes(atoms, clash_cutoff=cutoff)
    grid_pairs = {(c["serial_a"], c["serial_b"]) for c in grid_clashes}

    brute_pairs: set[tuple[int, int]] = set()
    for i, a in enumerate(atoms):
        for j in range(i + 1, len(atoms)):
            b = atoms[j]
            if a.chain_id == b.chain_id and abs(a.resseq - b.resseq) <= 1:
                continue
            d = math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))
            if d < cutoff:
                brute_pairs.add((a.serial, b.serial))

    assert grid_pairs == brute_pairs
    assert len(grid_pairs) > 0


def test_ca_spacing_and_peptide_bond_violations() -> None:
    atoms = [
        # Residue 1 -> 2: valid cis-proline-like CA-CA (2.95 A) and ideal C-N (1.33 A)
        _make_atom(1, "CA", "ALA", "A", 1, (0.0, 0.0, 0.0), "C"),
        _make_atom(2, "C", "ALA", "A", 1, (1.2, 0.0, 0.0), "C"),
        _make_atom(3, "N", "PRO", "A", 2, (2.53, 0.0, 0.0), "N"),
        _make_atom(4, "CA", "PRO", "A", 2, (2.95, 0.0, 0.0), "C"),
        _make_atom(5, "C", "PRO", "A", 2, (4.0, 0.0, 0.0), "C"),
        # Residue 2 -> 3: broken CA-CA (5.5 A) and broken peptide C-N (2.1 A)
        _make_atom(6, "N", "ALA", "A", 3, (6.1, 0.0, 0.0), "N"),
        _make_atom(7, "CA", "ALA", "A", 3, (8.45, 0.0, 0.0), "C"),
        _make_atom(8, "C", "ALA", "A", 3, (9.5, 0.0, 0.0), "C"),
        # Chain gap 3 -> 10: must NOT trigger consecutive bond violation
        _make_atom(9, "N", "ALA", "A", 10, (25.0, 0.0, 0.0), "N"),
        _make_atom(10, "CA", "ALA", "A", 10, (26.4, 0.0, 0.0), "C"),
    ]
    report = sgg.audit_atoms(atoms)
    assert report["passed"] is False
    assert report["ca_spacing_violations"] == 1
    assert report["peptide_bond_violations"] == 1
    assert report["violations"]["ca_spacing"][0]["residue_a"] == "A:PRO2"
    assert report["violations"]["ca_spacing"][0]["residue_b"] == "A:ALA3"
    assert report["violations"]["peptide_bonds"][0]["distance_angstrom"] == pytest.approx(2.1, abs=1e-4)


def test_chirality_canonical_l_vs_d_and_rotation_invariance() -> None:
    # Exact canonical L-alanine coordinates
    l_coords = {
        "N": (-1.458, 0.0, 0.0),
        "CA": (0.0, 0.0, 0.0),
        "C": (0.551, 1.420, 0.0),
        "CB": (0.529, -0.774, -1.205),
    }
    l_atoms = [_make_atom(i, name, "ALA", "A", 1, xyz, name[0]) for i, (name, xyz) in enumerate(l_coords.items(), 1)]
    l_report = sgg.audit_atoms(l_atoms)
    assert l_report["chirality_violations"] == 0

    # Apply proper SO(3) rotation (90 deg about x then 60 deg about z) + translation
    theta = math.radians(60.0)
    cos_t, sin_t = math.cos(theta), math.sin(theta)

    def rot_trans(p: tuple[float, float, float]) -> tuple[float, float, float]:
        x1, y1, z1 = p[0], -p[2], p[1]
        return (cos_t * x1 - sin_t * y1 + 12.5, sin_t * x1 + cos_t * y1 - 4.2, z1 + 7.8)

    rot_atoms = [
        _make_atom(i, name, "ALA", "A", 1, rot_trans(xyz), name[0])
        for i, (name, xyz) in enumerate(l_coords.items(), 1)
    ]
    assert sgg.audit_atoms(rot_atoms)["chirality_violations"] == 0

    # Mirrored D-alanine (z -> -z on CB) must fail with negative volume ~ -2.4948
    d_coords = dict(l_coords, CB=(0.529, -0.774, 1.205))
    d_atoms = [_make_atom(i, name, "ALA", "A", 1, xyz, name[0]) for i, (name, xyz) in enumerate(d_coords.items(), 1)]
    d_report = sgg.audit_atoms(d_atoms)
    assert d_report["chirality_violations"] == 1
    assert d_report["violations"]["chirality"][0]["signed_volume"] == pytest.approx(-2.4948, abs=1e-3)

    # Glycine has no chirality requirement even if a stray CB-like record is absent
    gly_atoms = [
        _make_atom(1, "N", "GLY", "A", 1, (-1.458, 0.0, 0.0), "N"),
        _make_atom(2, "CA", "GLY", "A", 1, (0.0, 0.0, 0.0), "C"),
        _make_atom(3, "C", "GLY", "A", 1, (0.551, 1.420, 0.0), "C"),
    ]
    assert sgg.audit_atoms(gly_atoms)["chirality_violations"] == 0


def test_cli_exit_codes_github_outputs_and_isolated_stdlib_execution(tmp_path: Path) -> None:
    gh_out = tmp_path / "github_output.txt"
    gh_sum = tmp_path / "github_summary.md"

    # 1. Valid PDB via isolated python -I (proves zero third-party imports)
    proc_ok = subprocess.run(
        [
            sys.executable,
            "-I",
            str(ROOT / "structure_geometry_gate.py"),
            "--structure",
            str(VALID_PDB),
            "--json",
            "--github-output",
            str(gh_out),
            "--github-step-summary",
            str(gh_sum),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    payload = json.loads(proc_ok.stdout)
    assert payload["passed"] is True
    assert payload["status"] == "pass"

    out_kv = dict(line.split("=", 1) for line in gh_out.read_text(encoding="utf-8").splitlines())
    expected_keys = {
        "status",
        "passed",
        "atom_count",
        "residue_count",
        "clash_count",
        "ca_spacing_violations",
        "peptide_bond_violations",
        "chirality_violations",
        "summary",
    }
    assert set(out_kv.keys()) == expected_keys
    assert out_kv["status"] == "pass"
    assert out_kv["passed"] == "true"

    summary_text = gh_sum.read_text(encoding="utf-8")
    assert "Protein Geometry Audit Gate" in summary_text
    assert "\u2014" not in summary_text
    assert "!" not in summary_text

    # 2. Failing mmCIF exits 1 by default and 0 with --warn-only
    assert sgg.main(["--structure", str(FAILING_CIF)]) == 1
    assert sgg.main(["--structure", str(FAILING_CIF), "--warn-only"]) == 0

    # 3. Demo mode exits 0 by default and 1 with --fail-on-violation
    assert sgg.main(["--demo"]) == 0
    assert sgg.main(["--demo", "--fail-on-violation"]) == 1

    # 4. --github-output without explicit path reads $GITHUB_OUTPUT env var
    env_out = tmp_path / "env_gh_out.txt"
    env = dict(os.environ, GITHUB_OUTPUT=str(env_out))
    proc_env = subprocess.run(
        [
            sys.executable,
            "-I",
            str(ROOT / "structure_geometry_gate.py"),
            "--demo",
            "--github-output",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc_env.returncode == 0
    env_kv = dict(line.split("=", 1) for line in env_out.read_text(encoding="utf-8").splitlines())
    assert env_kv["status"] == "fail"
    assert int(env_kv["clash_count"]) >= 1
    assert int(env_kv["chirality_violations"]) == 1

    # 5. Missing file or invalid threshold exits 2
    assert sgg.main(["--structure", str(tmp_path / "missing.pdb")]) == 2
    assert sgg.main(["--demo", "--clash-cutoff", "-1.0"]) == 2


def test_mmcif_uses_label_seq_id_over_nonsequential_or_alphanumeric_auth_seq_id() -> None:
    cif_text = """data_antibody_numbering
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.pdbx_PDB_model_num
ATOM 1  N N  . ALA A 1 10A H -1.458 0.000  0.000 1
ATOM 2  C CA . ALA A 1 10A H  0.000 0.000  0.000 1
ATOM 3  C C  . ALA A 1 10A H  0.551 1.420  0.000 1
ATOM 4  O O  . ALA A 1 10A H  0.082 2.278 -0.748 1
ATOM 5  C CB . ALA A 1 10A H  0.529 -0.774 -1.205 1
ATOM 6  N N  . ALA A 2 20  H  1.549 1.662  0.843 1
ATOM 7  C CA . ALA A 2 20  H  2.166 2.979  0.942 1
ATOM 8  C C  . ALA A 2 20  H  3.687 2.875  0.976 1
ATOM 9  O O  . ALA A 2 20  H  4.246 2.040  1.688 1
ATOM 10 C CB . ALA A 2 20  H  1.663 3.709  2.178 1
"""
    report = sgg.audit_atoms(sgg.parse_mmcif(cif_text))
    assert report["passed"] is True
    assert report["clash_count"] == 0
    assert report["ca_spacing_violations"] == 0
    assert report["peptide_bond_violations"] == 0
    assert report["chirality_violations"] == 0


def test_insertion_code_nonadjacent_clash_and_successor_backbone_checks() -> None:
    # 10, 10A, 10B: valid adjacent CA steps (3.8 A and 3.3 A), but 10 and 10B clash at 0.5 A
    clash_atoms = [
        _make_atom(1, "CA", "ALA", "A", 10, (0.0, 0.0, 0.0), "C", icode=""),
        _make_atom(2, "CA", "ALA", "A", 10, (3.8, 0.0, 0.0), "C", icode="A"),
        _make_atom(3, "CA", "ALA", "A", 10, (0.5, 0.0, 0.0), "C", icode="B"),
    ]
    clash_report = sgg.audit_atoms(clash_atoms)
    assert clash_report["passed"] is False
    assert clash_report["clash_count"] == 1
    assert clash_report["violations"]["clashes"][0]["serial_a"] == 1
    assert clash_report["violations"]["clashes"][0]["serial_b"] == 3

    # 10 -> 10A with broken CA-CA (20 A) and broken peptide C-N (18 A) must be flagged
    broken_ins_atoms = [
        _make_atom(1, "CA", "ALA", "A", 10, (0.0, 0.0, 0.0), "C", icode=""),
        _make_atom(2, "C", "ALA", "A", 10, (1.5, 0.0, 0.0), "C", icode=""),
        _make_atom(3, "N", "ALA", "A", 10, (19.5, 0.0, 0.0), "N", icode="A"),
        _make_atom(4, "CA", "ALA", "A", 10, (20.0, 0.0, 0.0), "C", icode="A"),
    ]
    broken_report = sgg.audit_atoms(broken_ins_atoms)
    assert broken_report["passed"] is False
    assert broken_report["ca_spacing_violations"] == 1
    assert broken_report["peptide_bond_violations"] == 1
    assert broken_report["violations"]["ca_spacing"][0]["residue_a"] == "A:ALA10"
    assert broken_report["violations"]["ca_spacing"][0]["residue_b"] == "A:ALA10A"
