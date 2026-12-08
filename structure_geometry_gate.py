"""Pure-Python physical geometry gate for PDB and mmCIF protein and ligand structures.

Checks atomic coordinates using only the Python 3 standard library:
1. Heavy-atom steric clashes via a 3D spatial cell hash grid (O(N)), excluding
   intra-residue pairs, adjacent polymer residues, and covalent CYS SG-SG disulfides.
2. Consecutive backbone C-alpha spacing on each polymer chain.
3. Consecutive peptide C(i)-N(i+1) bond lengths on each polymer chain.
4. Non-glycine L-amino-acid chirality via signed improper volume
   v = dot(cross(N - CA, C - CA), CB - CA) > 0.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Sequence

CHIRAL_AMINO_ACIDS = frozenset(
    {
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "GLN",
        "GLU",
        "HIS",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
    }
)

CIF_MISSING_VALUES = frozenset({".", "?", ""})
CIF_RESERVED_PREFIXES = ("data_", "save_")
CIF_RESERVED_KEYWORDS = frozenset({"loop_", "stop_", "global_"})
DISULFIDE_MIN_DIST = 1.8
DEFAULT_CLASH_CUTOFF = 2.2
DEFAULT_MIN_CA_DIST = 2.8
DEFAULT_MAX_CA_DIST = 4.2
DEFAULT_MIN_PEPTIDE_DIST = 1.15
DEFAULT_MAX_PEPTIDE_DIST = 1.55
ENV_SENTINEL = "__ENV__"


@dataclass(frozen=True)
class Atom:
    """Single parsed ATOM or HETATM coordinate record."""

    record_type: str
    serial: int
    name: str
    resname: str
    chain_id: str
    resseq: int
    icode: str
    x: float
    y: float
    z: float
    element: str


@dataclass(frozen=True)
class GeometryThresholds:
    """Physical distance bounds and allowed violation counts for the gate."""

    clash_cutoff: float = DEFAULT_CLASH_CUTOFF
    min_ca_dist: float = DEFAULT_MIN_CA_DIST
    max_ca_dist: float = DEFAULT_MAX_CA_DIST
    min_peptide_dist: float = DEFAULT_MIN_PEPTIDE_DIST
    max_peptide_dist: float = DEFAULT_MAX_PEPTIDE_DIST
    max_clashes: int = 0
    max_ca_violations: int = 0
    max_peptide_violations: int = 0
    max_chirality_violations: int = 0

    def validate(self) -> None:
        """Verify distance bounds are finite and non-negative thresholds are valid."""
        for label, value in (
            ("clash_cutoff", self.clash_cutoff),
            ("min_ca_dist", self.min_ca_dist),
            ("max_ca_dist", self.max_ca_dist),
            ("min_peptide_dist", self.min_peptide_dist),
            ("max_peptide_dist", self.max_peptide_dist),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{label} must be a positive finite number (got {value})")
        if self.max_ca_dist < self.min_ca_dist:
            raise ValueError("max_ca_dist must be >= min_ca_dist")
        if self.max_peptide_dist < self.min_peptide_dist:
            raise ValueError("max_peptide_dist must be >= min_peptide_dist")
        for label, count in (
            ("max_clashes", self.max_clashes),
            ("max_ca_violations", self.max_ca_violations),
            ("max_peptide_violations", self.max_peptide_violations),
            ("max_chirality_violations", self.max_chirality_violations),
        ):
            if count < 0:
                raise ValueError(f"{label} must be >= 0 (got {count})")


@dataclass
class _ResidueRecord:
    """Polymer residue grouping backbone and side-chain atoms by atom name."""

    chain_id: str
    resseq: int
    icode: str
    resname: str
    atoms: dict[str, Atom]


def _parse_finite_float(raw: str, context: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid float in {context}: {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Non-finite coordinate in {context}: {raw!r}")
    return value


def _parse_int(raw: str, context: str) -> int:
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid integer in {context}: {raw!r}") from exc


def parse_pdb(text: str) -> list[Atom]:
    """Parse ATOM and HETATM records from model 1 of a PDB file."""
    atoms: list[Atom] = []
    saw_model = False
    for line_no, line in enumerate(text.splitlines(), start=1):
        record_type = line[:6].strip().upper()
        if record_type == "MODEL":
            if saw_model:
                break
            saw_model = True
            continue
        if record_type == "ENDMDL":
            if saw_model or atoms:
                break
            continue
        if record_type not in ("ATOM", "HETATM"):
            continue
        if len(line) < 54:
            raise ValueError(f"Malformed PDB {record_type} record at line {line_no}: line too short")
        altloc = line[16:17].strip().upper()
        if altloc not in ("", "A"):
            continue
        serial = _parse_int(line[6:11].strip(), f"PDB line {line_no} serial")
        name = line[12:16].strip().upper()
        resname = line[17:20].strip().upper()
        if not name or not resname:
            raise ValueError(f"Missing atom or residue name at PDB line {line_no}")
        chain_id = line[21:22].strip()
        resseq = _parse_int(line[22:26].strip(), f"PDB line {line_no} resseq")
        icode = line[26:27].strip().upper()
        x = _parse_finite_float(line[30:38].strip(), f"PDB line {line_no} x")
        y = _parse_finite_float(line[38:46].strip(), f"PDB line {line_no} y")
        z = _parse_finite_float(line[46:54].strip(), f"PDB line {line_no} z")
        element = line[76:78].strip().upper() if len(line) >= 77 else ""
        atoms.append(Atom(record_type, serial, name, resname, chain_id, resseq, icode, x, y, z, element))
    if not atoms:
        raise ValueError("No valid ATOM or HETATM records found in PDB input")
    return atoms


def _tokenize_mmcif(text: str) -> list[tuple[str, bool]]:
    """Tokenize mmCIF text into (token, is_quoted) pairs handling quotes and multiline blocks."""
    tokens: list[tuple[str, bool]] = []
    lines = text.splitlines()
    idx = 0
    n_lines = len(lines)

    while idx < n_lines:
        line = lines[idx]
        if line.startswith(";"):
            block_lines = [line[1:]]
            idx += 1
            while idx < n_lines and not lines[idx].startswith(";"):
                block_lines.append(lines[idx])
                idx += 1
            if idx >= n_lines:
                raise ValueError("Unterminated semicolon text block in mmCIF input")
            tokens.append(("\n".join(block_lines), True))
            idx += 1
            continue

        pos = 0
        line_len = len(line)
        while pos < line_len:
            ch = line[pos]
            if ch.isspace():
                pos += 1
                continue
            if ch == "#":
                break
            if ch in ("'", '"'):
                quote = ch
                pos += 1
                start = pos
                closed = False
                while pos < line_len:
                    if line[pos] == quote and (pos + 1 == line_len or line[pos + 1].isspace()):
                        tokens.append((line[start:pos], True))
                        pos += 1
                        closed = True
                        break
                    pos += 1
                if not closed:
                    raise ValueError(f"Unterminated quoted string at mmCIF line {idx + 1}")
                continue
            start = pos
            while pos < line_len and not line[pos].isspace():
                pos += 1
            tokens.append((line[start:pos], False))
        idx += 1

    return tokens


def _is_cif_loop_terminator(token: str, is_quoted: bool) -> bool:
    if is_quoted:
        return False
    lower = token.lower()
    if token.startswith("_"):
        return True
    if lower in CIF_RESERVED_KEYWORDS:
        return True
    return lower.startswith(CIF_RESERVED_PREFIXES)


def _cif_field(row: Sequence[str], col_map: dict[str, int], *names: str, default: str = "") -> str:
    for name in names:
        col_idx = col_map.get(name.lower())
        if col_idx is not None:
            value = row[col_idx].strip()
            if value not in CIF_MISSING_VALUES:
                return value
    return default


def parse_mmcif(text: str) -> list[Atom]:
    """Parse model 1 ATOM and HETATM records from the _atom_site loop of an mmCIF file."""
    tokens = _tokenize_mmcif(text)
    atoms: list[Atom] = []
    pos = 0
    n_tokens = len(tokens)

    while pos < n_tokens:
        tok, is_quoted = tokens[pos]
        if is_quoted or tok.lower() != "loop_":
            pos += 1
            continue
        pos += 1
        tags: list[str] = []
        while pos < n_tokens and not tokens[pos][1] and tokens[pos][0].startswith("_"):
            tags.append(tokens[pos][0])
            pos += 1
        if not tags:
            continue

        is_atom_site = all(tag.lower().startswith("_atom_site.") for tag in tags)
        values: list[str] = []
        while pos < n_tokens and not _is_cif_loop_terminator(tokens[pos][0], tokens[pos][1]):
            values.append(tokens[pos][0])
            pos += 1

        if not is_atom_site:
            continue
        n_cols = len(tags)
        if len(values) % n_cols != 0:
            raise ValueError(
                f"Malformed _atom_site loop in mmCIF: {len(values)} values is not divisible by {n_cols} columns"
            )

        col_map = {tag.split(".", 1)[1].lower(): idx for idx, tag in enumerate(tags)}
        for req_col in ("cartn_x", "cartn_y", "cartn_z"):
            if req_col not in col_map:
                raise ValueError(f"Missing required _atom_site.{req_col} column in mmCIF")

        first_model: str | None = None
        for row_idx in range(0, len(values), n_cols):
            row = values[row_idx : row_idx + n_cols]
            row_num = (row_idx // n_cols) + 1
            model_num = _cif_field(row, col_map, "pdbx_PDB_model_num")
            if model_num:
                if first_model is None:
                    first_model = model_num
                elif model_num != first_model:
                    continue

            alt_id = _cif_field(row, col_map, "label_alt_id").upper()
            if alt_id not in ("", "A"):
                continue

            record_type = _cif_field(row, col_map, "group_PDB", default="ATOM").upper()
            if record_type not in ("ATOM", "HETATM"):
                continue

            name = _cif_field(row, col_map, "label_atom_id", "auth_atom_id").upper()
            resname = _cif_field(row, col_map, "label_comp_id", "auth_comp_id").upper()
            if not name or not resname:
                raise ValueError(f"Missing atom or residue identifier at mmCIF _atom_site row {row_num}")

            label_seq = _cif_field(row, col_map, "label_seq_id")
            auth_seq = _cif_field(row, col_map, "auth_seq_id")
            if record_type == "ATOM" and label_seq:
                chain_id = _cif_field(row, col_map, "label_asym_id", "auth_asym_id")
                resseq = _parse_int(label_seq, f"mmCIF row {row_num} label_seq_id")
                icode = ""
            elif auth_seq:
                chain_id = _cif_field(row, col_map, "auth_asym_id", "label_asym_id")
                if record_type == "ATOM":
                    resseq = _parse_int(auth_seq, f"mmCIF row {row_num} auth_seq_id")
                    icode = _cif_field(row, col_map, "pdbx_PDB_ins_code").upper()
                else:
                    try:
                        resseq = int(auth_seq)
                        icode = _cif_field(row, col_map, "pdbx_PDB_ins_code").upper()
                    except ValueError:
                        resseq = 0
                        icode = auth_seq.upper()
            elif record_type == "HETATM":
                chain_id = _cif_field(row, col_map, "label_asym_id", "auth_asym_id")
                resseq = 0
                icode = _cif_field(row, col_map, "pdbx_PDB_ins_code").upper()
            else:
                raise ValueError(f"Missing sequence number for polymer ATOM at mmCIF row {row_num}")
            serial_raw = _cif_field(row, col_map, "id")
            serial = _parse_int(serial_raw, f"mmCIF row {row_num} id") if serial_raw else row_num
            x = _parse_finite_float(_cif_field(row, col_map, "Cartn_x"), f"mmCIF row {row_num} Cartn_x")
            y = _parse_finite_float(_cif_field(row, col_map, "Cartn_y"), f"mmCIF row {row_num} Cartn_y")
            z = _parse_finite_float(_cif_field(row, col_map, "Cartn_z"), f"mmCIF row {row_num} Cartn_z")
            element = _cif_field(row, col_map, "type_symbol").upper()

            atoms.append(Atom(record_type, serial, name, resname, chain_id, resseq, icode, x, y, z, element))
        break

    if not atoms:
        raise ValueError("No valid _atom_site ATOM or HETATM records found in mmCIF input")
    return atoms


def detect_structure_format(path: Path, explicit_format: str | None = None) -> str:
    """Determine structure format ('pdb' or 'mmcif') from explicit option or file extension."""
    if explicit_format is not None:
        fmt = explicit_format.strip().lower()
        if fmt in ("pdb", "mmcif"):
            return fmt
        raise ValueError(f"Unsupported format: {explicit_format!r} (expected 'pdb' or 'mmcif')")
    suffix = path.suffix.lower()
    if suffix in (".pdb", ".ent"):
        return "pdb"
    if suffix in (".cif", ".mmcif"):
        return "mmcif"
    raise ValueError(f"Cannot infer structure format from extension {suffix!r}; pass --format pdb|mmcif")


def load_structure(path: Path, explicit_format: str | None = None) -> tuple[str, list[Atom]]:
    """Read and parse a PDB or mmCIF structure file."""
    fmt = detect_structure_format(path, explicit_format)
    text = path.read_text(encoding="utf-8")
    atoms = parse_pdb(text) if fmt == "pdb" else parse_mmcif(text)
    return fmt, atoms


def is_hydrogen(atom: Atom) -> bool:
    """Return True for hydrogen atoms based on element column or blank-element atom name."""
    if atom.element == "H":
        return True
    if not atom.element:
        if atom.name.startswith("H"):
            return True
        if len(atom.name) >= 2 and atom.name[0].isdigit() and atom.name[1] == "H":
            return True
    return False


def _distance(a: Atom, b: Atom) -> float:
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


def _residue_label(chain_id: str, resname: str, resseq: int, icode: str) -> str:
    chain = chain_id if chain_id else "_"
    return f"{chain}:{resname}{resseq}{icode}"


def _atom_label(atom: Atom) -> str:
    return f"{_residue_label(atom.chain_id, atom.resname, atom.resseq, atom.icode)}:{atom.name}"


def _is_disulfide_bond(a: Atom, b: Atom, dist: float) -> bool:
    return (
        a.resname == "CYS"
        and b.resname == "CYS"
        and a.name == "SG"
        and b.name == "SG"
        and dist >= DISULFIDE_MIN_DIST
    )


def _is_consecutive_polymer_pair(res_a: _ResidueRecord, res_b: _ResidueRecord) -> bool:
    """Return True when res_b immediately follows res_a along a polymer chain."""
    if res_b.resseq == res_a.resseq + 1 and not res_b.icode:
        return True
    if res_b.resseq == res_a.resseq:
        if not res_a.icode and res_b.icode == "A":
            return True
        if len(res_a.icode) == 1 and len(res_b.icode) == 1 and ord(res_b.icode) == ord(res_a.icode) + 1:
            return True
    return False


def _adjacent_polymer_pairs(
    chains: dict[str, list[_ResidueRecord]],
) -> set[tuple[tuple[str, int, str], tuple[str, int, str]]]:
    """Collect symmetric residue-key pairs for covalently consecutive polymer residues."""
    pairs: set[tuple[tuple[str, int, str], tuple[str, int, str]]] = set()
    for residues in chains.values():
        for idx in range(len(residues) - 1):
            res_a = residues[idx]
            res_b = residues[idx + 1]
            if _is_consecutive_polymer_pair(res_a, res_b):
                key_a = (res_a.chain_id, res_a.resseq, res_a.icode)
                key_b = (res_b.chain_id, res_b.resseq, res_b.icode)
                pairs.add((key_a, key_b))
                pairs.add((key_b, key_a))
    return pairs


def find_steric_clashes(
    atoms: Sequence[Atom],
    clash_cutoff: float = DEFAULT_CLASH_CUTOFF,
    adjacent_pairs: set[tuple[tuple[str, int, str], tuple[str, int, str]]] | None = None,
) -> list[dict[str, Any]]:
    """Find heavy-atom steric clashes using a 3D spatial cell hash grid (O(N) expected)."""
    if not math.isfinite(clash_cutoff) or clash_cutoff <= 0.0:
        raise ValueError(f"clash_cutoff must be positive and finite (got {clash_cutoff})")

    adj = adjacent_pairs if adjacent_pairs is not None else _adjacent_polymer_pairs(_group_polymer_residues(atoms))
    heavy = [atom for atom in atoms if not is_hydrogen(atom)]
    cutoff_sq = clash_cutoff * clash_cutoff
    inv_cell = 1.0 / clash_cutoff
    grid: dict[tuple[int, int, int], list[int]] = defaultdict(list)

    for idx, atom in enumerate(heavy):
        key = (
            math.floor(atom.x * inv_cell),
            math.floor(atom.y * inv_cell),
            math.floor(atom.z * inv_cell),
        )
        grid[key].append(idx)

    clashes: list[dict[str, Any]] = []
    for (cx, cy, cz), bucket in grid.items():
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    neighbors = grid.get((cx + dx, cy + dy, cz + dz))
                    if neighbors is None:
                        continue
                    for i in bucket:
                        a = heavy[i]
                        key_a = (a.chain_id, a.resseq, a.icode)
                        for j in neighbors:
                            if j <= i:
                                continue
                            b = heavy[j]
                            if a.record_type == b.record_type and a.chain_id == b.chain_id:
                                if a.resseq == b.resseq and a.icode == b.icode:
                                    continue
                                if a.record_type == "ATOM" and (key_a, (b.chain_id, b.resseq, b.icode)) in adj:
                                    continue
                            rx = a.x - b.x
                            ry = a.y - b.y
                            rz = a.z - b.z
                            d2 = rx * rx + ry * ry + rz * rz
                            if d2 >= cutoff_sq:
                                continue
                            dist = math.sqrt(d2)
                            if _is_disulfide_bond(a, b, dist):
                                continue
                            clashes.append(
                                {
                                    "atom_a": _atom_label(a),
                                    "atom_b": _atom_label(b),
                                    "serial_a": a.serial,
                                    "serial_b": b.serial,
                                    "distance_angstrom": round(dist, 4),
                                }
                            )

    clashes.sort(key=lambda item: (item["distance_angstrom"], item["serial_a"], item["serial_b"]))
    return clashes


def _group_polymer_residues(atoms: Sequence[Atom]) -> dict[str, list[_ResidueRecord]]:
    residues_by_key: dict[tuple[str, int, str], _ResidueRecord] = {}
    for atom in atoms:
        if atom.record_type != "ATOM":
            continue
        key = (atom.chain_id, atom.resseq, atom.icode)
        rec = residues_by_key.get(key)
        if rec is None:
            rec = _ResidueRecord(
                chain_id=atom.chain_id,
                resseq=atom.resseq,
                icode=atom.icode,
                resname=atom.resname,
                atoms={},
            )
            residues_by_key[key] = rec
        rec.atoms.setdefault(atom.name, atom)

    chains: dict[str, list[_ResidueRecord]] = defaultdict(list)
    for rec in residues_by_key.values():
        chains[rec.chain_id].append(rec)
    for chain_residues in chains.values():
        chain_residues.sort(key=lambda r: (r.resseq, r.icode))
    return chains


def _signed_chirality_volume(n_atom: Atom, ca_atom: Atom, c_atom: Atom, cb_atom: Atom) -> float:
    """Compute signed improper volume dot(cross(N - CA, C - CA), CB - CA).

    Positive for standard L-amino acids (~ +2.5 A^3), negative for D-amino acids (~ -2.5 A^3).
    """
    nx, ny, nz = n_atom.x - ca_atom.x, n_atom.y - ca_atom.y, n_atom.z - ca_atom.z
    cx, cy, cz = c_atom.x - ca_atom.x, c_atom.y - ca_atom.y, c_atom.z - ca_atom.z
    bx, by, bz = cb_atom.x - ca_atom.x, cb_atom.y - ca_atom.y, cb_atom.z - ca_atom.z
    cross_x = ny * cz - nz * cy
    cross_y = nz * cx - nx * cz
    cross_z = nx * cy - ny * cx
    return cross_x * bx + cross_y * by + cross_z * bz


def _check_backbone_and_chirality(
    chains: dict[str, list[_ResidueRecord]],
    thresholds: GeometryThresholds,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    ca_violations: list[dict[str, Any]] = []
    peptide_violations: list[dict[str, Any]] = []
    chirality_violations: list[dict[str, Any]] = []

    for chain_id in sorted(chains):
        residues = chains[chain_id]
        for idx, res in enumerate(residues):
            if res.resname in CHIRAL_AMINO_ACIDS and all(k in res.atoms for k in ("N", "CA", "C", "CB")):
                vol = _signed_chirality_volume(
                    res.atoms["N"],
                    res.atoms["CA"],
                    res.atoms["C"],
                    res.atoms["CB"],
                )
                if vol <= 0.0:
                    chirality_violations.append(
                        {
                            "residue": _residue_label(res.chain_id, res.resname, res.resseq, res.icode),
                            "signed_volume": round(vol, 4),
                        }
                    )

            if idx + 1 >= len(residues):
                continue
            nxt = residues[idx + 1]
            if not _is_consecutive_polymer_pair(res, nxt):
                continue

            res_a = _residue_label(res.chain_id, res.resname, res.resseq, res.icode)
            res_b = _residue_label(nxt.chain_id, nxt.resname, nxt.resseq, nxt.icode)

            if "CA" in res.atoms and "CA" in nxt.atoms:
                ca_dist = _distance(res.atoms["CA"], nxt.atoms["CA"])
                if ca_dist < thresholds.min_ca_dist or ca_dist > thresholds.max_ca_dist:
                    ca_violations.append(
                        {
                            "residue_a": res_a,
                            "residue_b": res_b,
                            "distance_angstrom": round(ca_dist, 4),
                            "allowed_range": [thresholds.min_ca_dist, thresholds.max_ca_dist],
                        }
                    )

            if "C" in res.atoms and "N" in nxt.atoms:
                cn_dist = _distance(res.atoms["C"], nxt.atoms["N"])
                if cn_dist < thresholds.min_peptide_dist or cn_dist > thresholds.max_peptide_dist:
                    peptide_violations.append(
                        {
                            "residue_a": res_a,
                            "residue_b": res_b,
                            "distance_angstrom": round(cn_dist, 4),
                            "allowed_range": [thresholds.min_peptide_dist, thresholds.max_peptide_dist],
                        }
                    )

    return ca_violations, peptide_violations, chirality_violations


def audit_atoms(
    atoms: Sequence[Atom],
    thresholds: GeometryThresholds | None = None,
    source_label: str = "structure",
) -> dict[str, Any]:
    """Run all physical geometry checks on parsed atoms and return a structured report."""
    cfg = thresholds if thresholds is not None else GeometryThresholds()
    cfg.validate()
    if not atoms:
        raise ValueError("Cannot audit an empty atom list")

    heavy_count = sum(1 for atom in atoms if not is_hydrogen(atom))
    unique_residues = {(a.record_type, a.chain_id, a.resseq, a.icode) for a in atoms}
    chains = _group_polymer_residues(atoms)
    clashes = find_steric_clashes(
        atoms,
        clash_cutoff=cfg.clash_cutoff,
        adjacent_pairs=_adjacent_polymer_pairs(chains),
    )
    ca_violations, peptide_violations, chirality_violations = _check_backbone_and_chirality(chains, cfg)

    passed = (
        len(clashes) <= cfg.max_clashes
        and len(ca_violations) <= cfg.max_ca_violations
        and len(peptide_violations) <= cfg.max_peptide_violations
        and len(chirality_violations) <= cfg.max_chirality_violations
    )
    status = "pass" if passed else "fail"
    summary = (
        f"{status.upper()}: {source_label} "
        f"(atoms={len(atoms)}, residues={len(unique_residues)}, "
        f"clashes={len(clashes)}, ca_violations={len(ca_violations)}, "
        f"peptide_violations={len(peptide_violations)}, chirality_violations={len(chirality_violations)})"
    )

    return {
        "source": source_label,
        "status": status,
        "passed": passed,
        "atom_count": len(atoms),
        "heavy_atom_count": heavy_count,
        "residue_count": len(unique_residues),
        "clash_count": len(clashes),
        "ca_spacing_violations": len(ca_violations),
        "peptide_bond_violations": len(peptide_violations),
        "chirality_violations": len(chirality_violations),
        "summary": summary,
        "thresholds": {
            "clash_cutoff": cfg.clash_cutoff,
            "min_ca_dist": cfg.min_ca_dist,
            "max_ca_dist": cfg.max_ca_dist,
            "min_peptide_dist": cfg.min_peptide_dist,
            "max_peptide_dist": cfg.max_peptide_dist,
            "max_clashes": cfg.max_clashes,
            "max_ca_violations": cfg.max_ca_violations,
            "max_peptide_violations": cfg.max_peptide_violations,
            "max_chirality_violations": cfg.max_chirality_violations,
        },
        "violations": {
            "clashes": clashes,
            "ca_spacing": ca_violations,
            "peptide_bonds": peptide_violations,
            "chirality": chirality_violations,
        },
    }


def audit_structure_file(
    path: Path,
    thresholds: GeometryThresholds | None = None,
    explicit_format: str | None = None,
) -> dict[str, Any]:
    """Load a PDB or mmCIF file and run all physical geometry checks."""
    fmt, atoms = load_structure(path, explicit_format=explicit_format)
    report = audit_atoms(atoms, thresholds=thresholds, source_label=path.name)
    report["format"] = fmt
    return report


def _format_pdb_atom(
    record_type: str,
    serial: int,
    name: str,
    resname: str,
    chain_id: str,
    resseq: int,
    coords: tuple[float, float, float],
    element: str,
) -> str:
    atom_field = f" {name:<3s}" if len(name) < 4 else f"{name[:4]:4s}"
    x, y, z = coords
    return (
        f"{record_type:<6s}{serial:5d} {atom_field} {resname:>3s} {chain_id:1s}{resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {element:>2s}"
    )


def build_demo_structures() -> tuple[str, str]:
    """Build a physically valid 4-residue L-peptide and a clashing D-inverted mutant in PDB format."""
    valid_residues: tuple[tuple[int, str, tuple[tuple[str, str, tuple[float, float, float]], ...]], ...] = (
        (
            1,
            "ALA",
            (
                ("N", "N", (-1.458, 0.000, 0.000)),
                ("CA", "C", (0.000, 0.000, 0.000)),
                ("C", "C", (0.551, 1.420, 0.000)),
                ("O", "O", (0.082, 2.278, -0.748)),
                ("CB", "C", (0.529, -0.774, -1.205)),
            ),
        ),
        (
            2,
            "ALA",
            (
                ("N", "N", (1.549, 1.662, 0.843)),
                ("CA", "C", (2.166, 2.979, 0.942)),
                ("C", "C", (3.687, 2.875, 0.976)),
                ("O", "O", (4.246, 2.040, 1.688)),
                ("CB", "C", (1.663, 3.709, 2.178)),
            ),
        ),
        (
            3,
            "ALA",
            (
                ("N", "N", (4.352, 3.726, 0.202)),
                ("CA", "C", (5.809, 3.731, 0.142)),
                ("C", "C", (6.359, 5.152, 0.211)),
                ("O", "O", (5.859, 6.055, -0.459)),
                ("CB", "C", (6.289, 3.044, -1.127)),
            ),
        ),
        (
            4,
            "ALA",
            (
                ("N", "N", (7.391, 5.342, 1.027)),
                ("CA", "C", (8.010, 6.653, 1.185)),
                ("C", "C", (9.531, 6.551, 1.150)),
                ("O", "O", (10.119, 5.675, 1.783)),
                ("CB", "C", (7.558, 7.299, 2.485)),
            ),
        ),
    )

    valid_lines: list[str] = ["REMARK   1 Built-in valid extended L-ALA tetrapeptide"]
    mutant_lines: list[str] = ["REMARK   1 Built-in failing mutant (D-ALA2 inversion and clashing ligand)"]
    serial = 1
    for resseq, resname, atom_specs in valid_residues:
        for atom_name, element, coords in atom_specs:
            valid_lines.append(_format_pdb_atom("ATOM", serial, atom_name, resname, "A", resseq, coords, element))
            mutant_coords = (1.727, 3.859, -0.219) if (resseq == 2 and atom_name == "CB") else coords
            mutant_lines.append(
                _format_pdb_atom("ATOM", serial, atom_name, resname, "A", resseq, mutant_coords, element)
            )
            serial += 1

    mutant_lines.append(_format_pdb_atom("HETATM", serial, "C1", "LIG", "B", 101, (0.400, 0.300, 0.500), "C"))
    valid_lines.append("END")
    mutant_lines.append("END")
    return "\n".join(valid_lines) + "\n", "\n".join(mutant_lines) + "\n"


def run_demo_audit(thresholds: GeometryThresholds | None = None) -> dict[str, Any]:
    """Run the built-in demonstration comparing a valid L-peptide against a failing mutant."""
    valid_pdb, mutant_pdb = build_demo_structures()
    valid_report = audit_atoms(parse_pdb(valid_pdb), thresholds=thresholds, source_label="demo_valid_l_peptide")
    mutant_report = audit_atoms(parse_pdb(mutant_pdb), thresholds=thresholds, source_label="demo_clashing_d_mutant")

    summary = (
        f"DEMO: valid={valid_report['status'].upper()} (0 violations) | "
        f"mutant={mutant_report['status'].upper()} "
        f"(clashes={mutant_report['clash_count']}, "
        f"ca_violations={mutant_report['ca_spacing_violations']}, "
        f"peptide_violations={mutant_report['peptide_bond_violations']}, "
        f"chirality_violations={mutant_report['chirality_violations']})"
    )
    return {
        "mode": "demo",
        "source": "demo",
        "status": mutant_report["status"],
        "passed": mutant_report["passed"],
        "atom_count": mutant_report["atom_count"],
        "heavy_atom_count": mutant_report["heavy_atom_count"],
        "residue_count": mutant_report["residue_count"],
        "clash_count": mutant_report["clash_count"],
        "ca_spacing_violations": mutant_report["ca_spacing_violations"],
        "peptide_bond_violations": mutant_report["peptide_bond_violations"],
        "chirality_violations": mutant_report["chirality_violations"],
        "summary": summary,
        "thresholds": mutant_report["thresholds"],
        "valid_case": valid_report,
        "mutant_case": mutant_report,
    }


def _sanitize_output_value(value: Any) -> str:
    return str(value).replace("\r", " ").replace("\n", " ").strip()


def write_github_output(report: dict[str, Any], output_path: Path) -> None:
    """Append the nine structured gate outputs to the GITHUB_OUTPUT file."""
    pairs = (
        ("status", report["status"]),
        ("passed", "true" if report["passed"] else "false"),
        ("atom_count", report["atom_count"]),
        ("residue_count", report["residue_count"]),
        ("clash_count", report["clash_count"]),
        ("ca_spacing_violations", report["ca_spacing_violations"]),
        ("peptide_bond_violations", report["peptide_bond_violations"]),
        ("chirality_violations", report["chirality_violations"]),
        ("summary", report["summary"]),
    )
    lines = [f"{key}={_sanitize_output_value(val)}\n" for key, val in pairs]
    with output_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.writelines(lines)


def write_github_step_summary(report: dict[str, Any], summary_path: Path) -> None:
    """Append a plain Markdown summary table to the GITHUB_STEP_SUMMARY file."""
    lines = [
        "### Protein Geometry Audit Gate\n",
        "\n",
        f"- **Source:** `{report['source']}`\n",
        f"- **Status:** `{report['status']}`\n",
        f"- **Summary:** {report['summary']}\n",
        "\n",
        "| Check | Count | Threshold |\n",
        "| :--- | ---: | ---: |\n",
        f"| Atoms parsed | {report['atom_count']} | model 1 |\n",
        f"| Residues parsed | {report['residue_count']} | model 1 |\n",
        f"| Steric clashes (< {report['thresholds']['clash_cutoff']} A) | {report['clash_count']} | "
        f"<= {report['thresholds']['max_clashes']} |\n",
        f"| C-alpha spacing violations | {report['ca_spacing_violations']} | "
        f"<= {report['thresholds']['max_ca_violations']} |\n",
        f"| Peptide C-N bond violations | {report['peptide_bond_violations']} | "
        f"<= {report['thresholds']['max_peptide_violations']} |\n",
        f"| L-chirality inversions | {report['chirality_violations']} | "
        f"<= {report['thresholds']['max_chirality_violations']} |\n",
        "\n",
    ]
    with summary_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.writelines(lines)


def format_human_summary(report: dict[str, Any]) -> str:
    """Render a plain-text terminal report."""
    lines = [report["summary"]]
    if report.get("mode") == "demo":
        lines.append(f"  valid_case:  {report['valid_case']['summary']}")
        lines.append(f"  mutant_case: {report['mutant_case']['summary']}")
    return "\n".join(lines)


def _resolve_optional_path(arg_value: str | None, env_var: str) -> Path | None:
    if arg_value is None:
        return None
    raw = os.environ.get(env_var, "") if arg_value == ENV_SENTINEL else arg_value
    if not raw.strip():
        raise ValueError(f"Expected a file path or non-empty {env_var} environment variable")
    return Path(raw)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="protein-geometry-audit",
        description="Check PDB and mmCIF structures for steric clashes, backbone geometry, and L-chirality.",
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--structure", type=Path, help="Path to a .pdb/.ent or .cif/.mmcif file.")
    target.add_argument("--demo", action="store_true", help="Run built-in valid L-peptide vs failing mutant demo.")

    parser.add_argument("--format", choices=("pdb", "mmcif"), default=None, help="Explicit structure file format.")
    parser.add_argument("--clash-cutoff", type=float, default=DEFAULT_CLASH_CUTOFF, help="Heavy-atom clash cutoff (A).")
    parser.add_argument("--max-clashes", type=int, default=0, help="Maximum allowed steric clashes.")
    parser.add_argument("--max-ca-violations", type=int, default=0, help="Maximum allowed C-alpha spacing violations.")
    parser.add_argument(
        "--max-peptide-violations",
        type=int,
        default=0,
        help="Maximum allowed peptide C-N bond violations.",
    )
    parser.add_argument(
        "--max-chirality-violations",
        type=int,
        default=0,
        help="Maximum allowed L-chirality inversions.",
    )
    parser.add_argument("--json", action="store_true", help="Emit full JSON report on stdout.")
    parser.add_argument(
        "--github-output",
        nargs="?",
        const=ENV_SENTINEL,
        default=None,
        help="Write action outputs to PATH (or $GITHUB_OUTPUT when omitted).",
    )
    parser.add_argument(
        "--github-step-summary",
        nargs="?",
        const=ENV_SENTINEL,
        default=None,
        help="Write Markdown step summary to PATH (or $GITHUB_STEP_SUMMARY when omitted).",
    )

    policy = parser.add_mutually_exclusive_group()
    policy.add_argument(
        "--fail-on-violation",
        action="store_true",
        help="Exit with code 1 when thresholds are exceeded (default for --structure, opt-in for --demo).",
    )
    policy.add_argument(
        "--warn-only",
        action="store_true",
        help="Always exit with code 0 even when geometry violations are found.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning 0 on pass/warn-only, 1 on gate violation, or 2 on input error."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    thresholds = GeometryThresholds(
        clash_cutoff=args.clash_cutoff,
        max_clashes=args.max_clashes,
        max_ca_violations=args.max_ca_violations,
        max_peptide_violations=args.max_peptide_violations,
        max_chirality_violations=args.max_chirality_violations,
    )

    try:
        thresholds.validate()
        if args.demo:
            report = run_demo_audit(thresholds=thresholds)
        else:
            report = audit_structure_file(args.structure, thresholds=thresholds, explicit_format=args.format)

        gh_output = _resolve_optional_path(args.github_output, "GITHUB_OUTPUT")
        if gh_output is not None:
            write_github_output(report, gh_output)

        gh_summary = _resolve_optional_path(args.github_step_summary, "GITHUB_STEP_SUMMARY")
        if gh_summary is not None:
            write_github_step_summary(report, gh_summary)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_human_summary(report))

    if args.warn_only:
        return 0
    if args.demo:
        return 1 if (args.fail_on_violation and not report["passed"]) else 0
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
