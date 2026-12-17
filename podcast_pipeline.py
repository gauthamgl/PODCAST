# =============================================================================
# 🧬 WILD-TYPE vs MUTANT POCKET COMPARISON — REFERENCE-LIGAND PIPELINE
# =============================================================================
#
# Improvements over the original:
#   1. OOP architecture with dataclasses for type-safe pocket representation
#   2. Robust fpocket _info.txt parser — extracts ALL 20+ descriptors
#   3. Hungarian algorithm for optimal bipartite pocket matching (replaces greedy)
#   4. Multi-dimensional similarity metric (spatial + residue Jaccard + volume
#      overlap + druggability delta + hydrophobicity correlation)
#   5. Alpha-sphere analysis from .pqr files (radii distribution, polarity)
#   6. Residue-level diff: identifies exactly which residues were gained/lost
#   7. Per-pocket ΔΔG-proxy scoring for functional impact estimation
#   8. Statistical tests (Mann–Whitney U, permutation test on score distributions)
#   9. Improved visualizations: heatmap, radar, volcano-style ΔScore plot
#  10. Comprehensive error handling and validation throughout
#  11. Clean PDB pre-processing with multi-model / insertion-code awareness
#  12. HTML report generation with inline plots
#  13. Drug-binding site identification from PDB HETATM + fpocket mapping
#  14. Contact-based re-scoring and shape complementarity analysis
#  15. Probabilistic drug-resistance classifier with mechanism identification
#  16. AutoDock Vina docking: WT vs MUT comparative docking with ΔΔG
#      estimation, Boltzmann fold-change, and integrated resistance assessment
#
# Usage (Google Colab):
#   Upload Wild-Type PDB, Mutant PDB, and optional Reference PDB (with ligand).
#   If Reference PDB is skipped, the ligand is extracted from Wild-Type PDB.
#   Optionally enter a SMILES string for AutoDock Vina docking analysis.
#
# Usage (local):
#   python podcast_pipeline.py --wt wt.pdb --mut mut.pdb --ref ref_with_ligand.pdb
#   python podcast_pipeline.py --wt wt_with_ligand.pdb --mut mut.pdb --drug IRE
#   python podcast_pipeline.py --wt wt.pdb --mut mut.pdb --ref ref.pdb --smiles "CC1=C..."
#   python podcast_pipeline.py --wt wt.pdb --mut mut.pdb --ref ref.pdb --no-docking
# =============================================================================

from __future__ import annotations

import subprocess
import os
import sys
import re
import random
import shutil
import argparse
import warnings
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
if "google.colab" not in sys.modules and "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Environment detection
# ---------------------------------------------------------------------------
IN_COLAB = "google.colab" in sys.modules

if IN_COLAB:
    from google.colab import files as colab_files
    from IPython.display import display, HTML, Markdown

try:
    import py3Dmol
    HAS_PY3DMOL = True
except ImportError:
    HAS_PY3DMOL = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLU": "E", "GLN": "Q", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    # Common non-standard
    "MSE": "M", "HSE": "H", "HSD": "H", "HSP": "H",
    "CYX": "C", "HIE": "H", "HID": "H", "HIP": "H",
}

HYDROPHOBICITY = {  # Monera et al. 1995 scale (kcal/mol)
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5,
    "M": 1.9, "A": 1.8, "G": -0.4, "T": -0.7, "S": -0.8,
    "W": -0.9, "Y": -1.3, "P": -1.6, "H": -3.2, "E": -3.5,
    "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}

POCKET_COLORS = [
    "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231",
    "#911eb4", "#42d4f4", "#f032e6", "#bfef45", "#fabed4",
    "#469990", "#dcbeff", "#9A6324", "#fffac8", "#800000",
    "#aaffc3", "#808000", "#ffd8b1", "#000075", "#a9a9a9",
]

SIMILARITY_THRESHOLD = 0.35  # for pocket matching

# ---------------------------------------------------------------------------
# Resistance prediction constants
# ---------------------------------------------------------------------------
RESISTANCE_THRESHOLDS = {
    "highly_resistant": 0.70,
    "resistant": 0.45,
    "moderate_risk": 0.20,
}

# HETATM residues to exclude when auto-detecting drug ligands
EXCLUDED_HETATM: set[str] = {
    # Water
    "HOH", "WAT", "DOD", "TIP", "SOL", "H2O",
    # Monatomic ions
    "NA", "CL", "K", "BR", "IOD", "F",
    # Metal ions (also kept as cofactors in clean_pdb)
    "MG", "CA", "ZN", "FE", "MN", "CO", "NI", "CU",
    # Buffers / cryo-protectants
    "SO4", "PO4", "GOL", "EDO", "PEG", "DMS", "ACT", "FMT",
    "BME", "TRS", "MPD", "MES", "EPE", "CIT", "SUC", "MLI",
    "TAR", "IPA", "IMD", "NO3", "SCN", "AZI",
    # Common cofactors
    "HEM", "HEC", "FAD", "FMN", "NAD", "NAP", "NDP", "ADP",
    "ATP", "GDP", "GTP", "FES", "SF4", "CLA", "BCL",
}

CONTACT_CUTOFF = 4.5          # Å — defines a ligand-pocket contact
CONTACT_CUTOFF_FAVORABLE = 4.0  # Å — van der Waals sweet-spot
CONTACT_CUTOFF_HBOND = 3.5      # Å — hydrogen-bond distance
CLASH_CUTOFF = 2.0              # Å — steric clash
BINDING_SITE_MIN_CONTACTS = 3   # minimum ligand atoms contacting pocket


def _sanitize_name(name: str) -> str:
    """Remove shell-unsafe characters (spaces, parentheses, etc.) from a name."""
    # Replace spaces and problematic chars with underscores, then collapse multiples
    clean = re.sub(r"[\s()\[\]{}'\"!#$&;|<>^`~]+", "_", name)
    clean = re.sub(r"_+", "_", clean).strip("_")
    return clean or "structure"


# =============================================================================
# Data classes
# =============================================================================

@dataclass
class PocketDescriptors:
    """All fpocket descriptors for a single pocket."""
    score: float = 0.0
    druggability: float = 0.0
    volume: float = 0.0
    n_alpha_spheres: int = 0
    mean_alpha_radius: float = 0.0
    mean_alpha_solvent_acc: float = 0.0
    apolar_alpha_proportion: float = 0.0
    mean_local_hyd_density: float = 0.0
    hydrophobicity_score: float = 0.0
    polarity_score: float = 0.0
    charge_score: float = 0.0
    total_sasa: float = 0.0
    polar_sasa: float = 0.0
    apolar_sasa: float = 0.0
    volume_score: float = 0.0
    flexibility: float = 0.0
    prop_polar_atm: float = 0.0
    alpha_sphere_density: float = 0.0
    max_alpha_distance: float = 0.0


@dataclass
class Pocket:
    """Represents a single detected pocket."""
    pocket_id: int
    center: np.ndarray                           # geometric centroid (x,y,z)
    residues: dict[str, str] = field(default_factory=dict)  # "A:142" -> "ALA"
    descriptors: PocketDescriptors = field(default_factory=PocketDescriptors)
    atm_file: str = ""
    vert_file: str = ""

    # ---- derived properties ------------------------------------------------

    @property
    def residue_ids(self) -> set[str]:
        """Chain-qualified residue IDs, e.g. {'A:142', 'A:143'}."""
        return set(self.residues.keys())

    @property
    def residue_nums(self) -> set[str]:
        """Chain-agnostic residue sequence numbers, e.g. {'142', '143'}.

        Used for cross-structure (WT vs MUT) comparisons where chain IDs
        may differ but residue numbering is consistent.
        Strips chain ID and uses only the residue sequence number (+icode).
        Does NOT include resname, so a mutated residue (e.g. ALA→GLY at
        position 142) still counts as the same position.
        """
        result: set[str] = set()
        for key in self.residues:
            # key format is "chain:resseq[icode]"
            resseq = key.split(":", 1)[-1]       # strip chain
            result.add(resseq)
        return result

    @property
    def residue_type_set(self) -> set[str]:
        """Set of (resnum, 1-letter-AA) tuples for type-aware matching."""
        result: set[str] = set()
        for key, resname in self.residues.items():
            resseq = key.split(":", 1)[-1]
            aa = AA3_TO_1.get(resname, "?")
            result.add(f"{resseq}:{aa}")
        return result

    @property
    def aa_sequence_list(self) -> list[str]:
        """Sorted list of (resseq, one-letter AA) for alignment-based comparison."""
        items: list[tuple[int, str, str]] = []
        for key, resname in self.residues.items():
            resseq_str = key.split(":", 1)[-1]
            # Extract numeric portion for sorting
            num = int(re.sub(r'[^0-9]', '', resseq_str) or '0')
            aa = AA3_TO_1.get(resname, "?")
            items.append((num, resseq_str, aa))
        items.sort()
        return [aa for _, _, aa in items]

    def residue_coords_map(self, atm_file: str = "") -> dict[str, np.ndarray]:
        """Map chain:resseq -> mean coordinate of that residue's atoms."""
        path = atm_file or self.atm_file
        if not path or not os.path.isfile(path):
            return {}
        buckets: dict[str, list[list[float]]] = {}
        with open(path) as fh:
            for line in fh:
                if not line.startswith(("ATOM", "HETATM")):
                    continue
                try:
                    chain = line[21:22].strip() or "_"
                    resseq = line[22:26].strip()
                    icode = line[26:27].strip()
                    key = f"{chain}:{resseq}{icode}"
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                    buckets.setdefault(key, []).append([x, y, z])
                except (ValueError, IndexError):
                    continue
        return {k: np.mean(v, axis=0) for k, v in buckets.items()}

    @property
    def residue_count(self) -> int:
        return len(self.residues)

    @property
    def aa_set(self) -> set[str]:
        """Set of one-letter amino-acid codes."""
        return {AA3_TO_1.get(v, "?") for v in self.residues.values()}

    @property
    def aa_composition(self) -> dict[str, int]:
        """Amino-acid frequency map."""
        comp: dict[str, int] = {}
        for v in self.residues.values():
            aa = AA3_TO_1.get(v, "?")
            comp[aa] = comp.get(aa, 0) + 1
        return comp

    @property
    def mean_hydrophobicity(self) -> float:
        vals = [HYDROPHOBICITY.get(aa, 0.0) for aa in self.aa_set if aa != "?"]
        return float(np.mean(vals)) if vals else 0.0


@dataclass
class StructureResults:
    """Holds all results for one structure."""
    name: str
    clean_pdb: str                    # path to cleaned PDB
    pockets: list[Pocket]
    fpocket_dir: str                  # path to fpocket output directory

    @property
    def pocket_count(self) -> int:
        return len(self.pockets)


@dataclass
class LigandInfo:
    """Represents a ligand molecule extracted from a PDB file."""
    resname: str
    chain: str
    resseq: str
    atoms: list[str]
    coords: np.ndarray          # (N, 3)
    elements: list[str]
    center: np.ndarray           # (3,)
    n_atoms: int


@dataclass
class ResistancePrediction:
    """Complete drug-resistance prediction for a WT→MUT mutation."""
    drug_name: str
    wt_binding_pocket_id: int
    mut_binding_pocket_id: Optional[int] = None

    # Binding-site fate
    binding_site_lost: bool = False
    residue_conservation_pct: float = 0.0
    n_contact_residues_lost: int = 0
    n_contact_residues_gained: int = 0

    # Descriptor deltas (drug-binding pocket only)
    delta_druggability: float = 0.0
    delta_volume_pct: float = 0.0
    delta_score: float = 0.0
    delta_hydrophobicity: float = 0.0
    delta_sasa_pct: float = 0.0

    # Contact-based re-scoring
    wt_contact_score: float = 0.0
    mut_contact_score: float = 0.0
    contact_score_ratio: float = 1.0
    n_steric_clashes: int = 0
    steric_clash_fraction: float = 0.0
    shape_complementarity: float = 0.0

    # Overall prediction
    resistance_score: float = 0.0         # 0–1, higher ⟹ more resistant
    resistance_class: str = "Sensitive"    # Sensitive / Moderate / Resistant / Highly Resistant
    confidence: str = "Low"               # Low / Medium / High
    mechanisms: list[str] = field(default_factory=list)


@dataclass
class DockingResult:
    """Holds AutoDock Vina docking results for one structure."""
    structure_label: str                       # "WT" or "MUT"
    receptor_pdbqt: str = ""                   # path to receptor PDBQT
    ligand_pdbqt: str = ""                     # path to ligand PDBQT
    output_pdbqt: str = ""                     # path to docked poses PDBQT
    best_affinity_kcal: float = 0.0            # best pose kcal/mol
    all_affinities: list[float] = field(default_factory=list)  # all poses
    box_center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    box_size: tuple[float, float, float] = (20.0, 20.0, 20.0)
    exhaustiveness: int = 8
    n_poses: int = 0
    docking_succeeded: bool = False
    error_message: str = ""


@dataclass
class DockingComparison:
    """Side-by-side docking comparison between WT and MUT."""
    wt_result: Optional[DockingResult] = None
    mut_result: Optional[DockingResult] = None
    delta_affinity_kcal: float = 0.0           # MUT - WT (positive = weaker binding in MUT)
    fold_change: float = 1.0                   # exp(ΔΔG / RT)
    resistance_signal: str = "Neutral"         # Neutral / Moderate / Strong
    ligand_name: str = ""
    ligand_source: str = ""                    # "PDB" or "SMILES"


# =============================================================================
# PDB utilities
# =============================================================================

def clean_pdb(input_file: str, output_file: str) -> str:
    """
    Produce a clean PDB suitable for fpocket:
      - Keep only first MODEL (NMR / AF2 multi-model files)
      - Strip non-protein HETATM (water, ligands) but keep common cofactors
      - Remove alternate conformations (keep 'A' or ' ')
    """
    keep_hetatm = {
        "HEM", "HEC", "FAD", "FMN", "NAD", "NAP", "NDP", "ADP", "ATP",
        "GDP", "GTP", "FES", "SF4", "CLA", "BCL", "MG", "ZN", "CA",
        "MN", "FE", "CO", "NI", "CU",
    }
    in_first_model = True
    atom_serial = 0
    lines_out = []

    with open(input_file) as fh:
        for raw in fh:
            rec = raw[:6].strip()

            if rec == "ENDMDL":
                in_first_model = False
                continue
            if not in_first_model:
                continue

            if rec == "ATOM":
                altloc = raw[16:17]
                if altloc not in (" ", "", "A"):
                    continue
                atom_serial += 1
                lines_out.append(raw)

            elif rec == "HETATM":
                resname = raw[17:20].strip()
                if resname in keep_hetatm:
                    atom_serial += 1
                    lines_out.append(raw)

            elif rec == "TER":
                lines_out.append(raw)

    lines_out.append("END\n")

    with open(output_file, "w") as fh:
        fh.writelines(lines_out)

    return output_file


# =============================================================================
# Ligand extraction from PDB
# =============================================================================

def extract_ligands(
    pdb_file: str,
    drug_name: Optional[str] = None,
    min_heavy_atoms: int = 5,
) -> list[LigandInfo]:
    """
    Extract drug-like ligand molecules from PDB HETATM records.

    If *drug_name* is given, only that residue name is returned.
    Otherwise all HETATM residues not in EXCLUDED_HETATM and having
    >= *min_heavy_atoms* heavy atoms are returned, sorted largest-first.
    """
    buckets: dict[str, dict] = {}  # "RES:chain:resseq" -> {...}

    with open(pdb_file) as fh:
        for line in fh:
            if not line.startswith("HETATM"):
                continue
            resname = line[17:20].strip()
            if drug_name and resname != drug_name:
                continue
            if not drug_name and resname in EXCLUDED_HETATM:
                continue
            if not resname or len(resname) < 2:
                continue

            chain = line[21:22].strip() or "_"
            resseq = line[22:26].strip()
            key = f"{resname}:{chain}:{resseq}"

            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                atom_name = line[12:16].strip()
                element = line[76:78].strip() if len(line) > 76 else ""
                if not element:
                    element = atom_name[0]
            except (ValueError, IndexError):
                continue

            # Skip hydrogens
            if element in ("H", "D"):
                continue

            if key not in buckets:
                buckets[key] = {
                    "resname": resname, "chain": chain, "resseq": resseq,
                    "atoms": [], "coords": [], "elements": [],
                }
            buckets[key]["atoms"].append(atom_name)
            buckets[key]["coords"].append([x, y, z])
            buckets[key]["elements"].append(element)

    result: list[LigandInfo] = []
    for _key, b in buckets.items():
        if len(b["atoms"]) < min_heavy_atoms:
            continue
        coords = np.array(b["coords"], dtype=np.float64)
        result.append(LigandInfo(
            resname=b["resname"],
            chain=b["chain"],
            resseq=b["resseq"],
            atoms=b["atoms"],
            coords=coords,
            elements=b["elements"],
            center=np.mean(coords, axis=0),
            n_atoms=len(b["atoms"]),
        ))

    result.sort(key=lambda l: l.n_atoms, reverse=True)
    return result


def extract_binding_residues_from_pdb(
    pdb_file: str,
    ligand: LigandInfo,
    cutoff: float = CONTACT_CUTOFF,
) -> set[str]:
    """
    Return the set of protein residue IDs (chain:resseq) within *cutoff*
    of any ligand heavy atom in the PDB file.
    """
    contacts: set[str] = set()
    with open(pdb_file) as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except (ValueError, IndexError):
                continue
            pt = np.array([x, y, z])
            dists = np.linalg.norm(ligand.coords - pt, axis=1)
            if np.min(dists) < cutoff:
                chain = line[21:22].strip() or "_"
                resseq = line[22:26].strip()
                icode = line[26:27].strip()
                contacts.add(f"{chain}:{resseq}{icode}")
    return contacts


# =============================================================================
# fpocket output parsing
# =============================================================================

# Numeric pattern that reliably captures negative numbers, scientific notation
_NUM = r"(-?[\d]+\.?[\d]*(?:[eE][+-]?\d+)?)"

_DESC_PATTERNS: dict[str, tuple[str, type]] = {
    "score":                   (rf"Score\s*:\s*{_NUM}",           float),
    "druggability":            (rf"Druggability Score\s*:\s*{_NUM}", float),
    "volume":                  (rf"Volume\s*:\s*{_NUM}",          float),
    "n_alpha_spheres":         (r"Number of Alpha Spheres\s*:\s*(\d+)", int),
    "mean_alpha_radius":       (rf"Mean (?:alpha sphere |alp\.\s*sph\.\s*)radius\s*:\s*{_NUM}", float),
    "mean_alpha_solvent_acc":  (rf"Mean alp\.\s*sph\.\s*solvent acc(?:ess)?\s*:\s*{_NUM}", float),
    "apolar_alpha_proportion": (rf"Apolar alpha sphere proportion\s*:\s*{_NUM}", float),
    "mean_local_hyd_density":  (rf"Mean local hydrophobic density\s*:\s*{_NUM}", float),
    "hydrophobicity_score":    (rf"Hydrophobicity score\s*:\s*{_NUM}", float),
    "polarity_score":          (rf"Polarity score\s*:\s*{_NUM}",  float),
    "charge_score":            (rf"Charge score\s*:\s*{_NUM}",    float),
    "total_sasa":              (rf"Total SASA\s*:\s*{_NUM}",      float),
    "polar_sasa":              (rf"Polar SASA\s*:\s*{_NUM}",      float),
    "apolar_sasa":             (rf"Apolar SASA\s*:\s*{_NUM}",     float),
    "volume_score":            (rf"Volume score\s*:\s*{_NUM}",    float),
    "flexibility":             (rf"Flex(?:ibility)?\s*:\s*{_NUM}", float),
    "prop_polar_atm":          (rf"Proportion of polar atoms\s*:\s*{_NUM}", float),
    "alpha_sphere_density":    (rf"(?:Alpha sphere |as_?)density\s*:\s*{_NUM}", float),
    "max_alpha_distance":      (rf"(?:Max(?:imum)? (?:distance|dst).*?|as_max_dst\s*:\s*){_NUM}", float),
}


def _parse_info_file(info_path: str) -> dict[int, PocketDescriptors]:
    """
    Parse the *_info.txt produced by fpocket.
    Returns a dict mapping pocket_id -> PocketDescriptors.
    """
    result: dict[int, PocketDescriptors] = {}
    if not os.path.isfile(info_path):
        return result

    with open(info_path) as fh:
        content = fh.read()

    # Split into per-pocket blocks
    blocks = re.split(r"Pocket\s+(\d+)\s*:", content)
    # blocks[0] is header text; then alternating id, body
    for i in range(1, len(blocks) - 1, 2):
        pid = int(blocks[i])
        body = blocks[i + 1]
        desc = PocketDescriptors()
        for attr, (pattern, typ) in _DESC_PATTERNS.items():
            m = re.search(pattern, body, re.IGNORECASE)
            if m:
                try:
                    setattr(desc, attr, typ(m.group(1)))
                except (ValueError, IndexError):
                    pass
        result[pid] = desc

    return result


def _read_pocket_atoms(atm_file: str) -> tuple[np.ndarray, dict[str, str]]:
    """
    Read a pocket*_atm.pdb file.
    Returns (center_xyz, {chain:resid -> resname}).
    """
    coords: list[list[float]] = []
    residues: dict[str, str] = {}

    with open(atm_file) as fh:
        for line in fh:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                coords.append([x, y, z])

                chain = line[21:22].strip() or "_"
                resname = line[17:20].strip()
                resseq = line[22:26].strip()
                icode = line[26:27].strip()
                key = f"{chain}:{resseq}{icode}"
                if resname and len(resname) == 3:
                    residues[key] = resname
            except (ValueError, IndexError):
                continue

    center = np.mean(coords, axis=0) if coords else np.zeros(3)
    return np.asarray(center, dtype=np.float64), residues


def _parse_alpha_spheres(vert_file: str) -> dict:
    """
    Parse pocket*_vert.pqr for alpha-sphere radii and polarity.
    Returns {"radii": [...], "n_apolar": int, "n_polar": int}.
    """
    radii: list[float] = []
    n_apolar = 0
    n_polar = 0
    if not os.path.isfile(vert_file):
        return {"radii": radii, "n_apolar": n_apolar, "n_polar": n_polar}

    with open(vert_file) as fh:
        for line in fh:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            try:
                atom_name = line[12:16].strip()
                # PQR format: ... charge radius
                parts = line[30:].split()
                if len(parts) >= 5:
                    radius = float(parts[4])
                    radii.append(radius)
                if "APOL" in atom_name:
                    n_apolar += 1
                else:
                    n_polar += 1
            except (ValueError, IndexError):
                continue

    return {"radii": radii, "n_apolar": n_apolar, "n_polar": n_polar}


# =============================================================================
# fpocket runner
# =============================================================================

def install_fpocket() -> bool:
    """Attempt to install fpocket. Returns True on success."""
    # Already available?
    if shutil.which("fpocket"):
        return True

    print("   ⚠️  fpocket not found — installing...")
    try:
        subprocess.run(
            ["apt-get", "update", "-qq"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120,
        )
        r = subprocess.run(
            ["apt-get", "install", "-y", "fpocket"],
            capture_output=True, timeout=180,
        )
        if r.returncode == 0 and shutil.which("fpocket"):
            print("   ✅ fpocket installed via apt")
            return True
    except Exception:
        pass

    # Fallback: build from source
    try:
        print("   🔨 Building fpocket from source...")
        subprocess.run(
            ["apt-get", "install", "-y", "build-essential", "libnetcdf-dev", "git"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120,
        )
        src = "/tmp/fpocket_src"
        if not os.path.isdir(src):
            subprocess.run(
                ["git", "clone", "https://github.com/Discngine/fpocket.git", src],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120,
            )
        subprocess.run(["make"], cwd=src, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=300)
        subprocess.run(["make", "install"], cwd=src, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=60)
        if shutil.which("fpocket"):
            print("   ✅ fpocket built from source")
            return True
    except Exception as exc:
        print(f"   ❌ Build failed: {exc}")

    return False


def run_fpocket(pdb_file: str, name: str, work_dir: str) -> Optional[StructureResults]:
    """
    Run fpocket on *pdb_file* and parse all outputs.
    Returns a StructureResults or None on failure.
    """
    print(f"\n{'─'*60}")
    print(f"   🔍 Analyzing: {name}")
    print("─" * 60)

    clean_path = os.path.join(work_dir, f"{name}_clean.pdb")
    clean_pdb(pdb_file, clean_path)

    # Validate the cleaned PDB has atoms
    n_atoms = sum(1 for l in open(clean_path) if l.startswith("ATOM"))
    if n_atoms == 0:
        print(f"   ❌ No ATOM records in {pdb_file} after cleaning")
        return None
    print(f"   📄 {n_atoms:,} atoms after cleaning")

    # Run fpocket
    print("   ⚡ Running fpocket...")
    try:
        result = subprocess.run(
            ["fpocket", "-f", clean_path],
            capture_output=True, text=True, timeout=600, cwd=work_dir,
        )
    except subprocess.TimeoutExpired:
        print("   ❌ fpocket timed out (>10 min)")
        return None

    fpocket_dir = os.path.join(work_dir, f"{name}_clean_out")
    pockets_dir = os.path.join(fpocket_dir, "pockets")

    if not os.path.isdir(pockets_dir):
        print(f"   ❌ fpocket produced no output")
        if result.stderr:
            print(f"      stderr: {result.stderr[:300]}")
        return None

    # Parse info file for descriptors
    info_file = os.path.join(fpocket_dir, f"{name}_clean_info.txt")
    descriptors_map = _parse_info_file(info_file)

    # Enumerate pocket atom files (pocket0_atm.pdb, pocket1_atm.pdb, ...)
    atm_files = sorted(
        [f for f in os.listdir(pockets_dir) if f.endswith("_atm.pdb")],
        key=lambda f: int(re.search(r"(\d+)", f).group(1))  # type: ignore[union-attr]
    )

    if not atm_files:
        print("   ⚠️  No pocket atom files found")
        return None

    pockets: list[Pocket] = []
    for af in atm_files:
        m = re.search(r"(\d+)", af)
        if not m:
            continue
        # fpocket uses 0-based file naming but 1-based IDs in info.txt
        file_idx = int(m.group(1))
        pocket_id = file_idx + 1

        atm_path = os.path.join(pockets_dir, af)
        vert_path = os.path.join(pockets_dir, af.replace("_atm.pdb", "_vert.pqr"))

        center, residues = _read_pocket_atoms(atm_path)
        desc = descriptors_map.get(pocket_id, PocketDescriptors())

        # Supplement with alpha-sphere data if available
        asph = _parse_alpha_spheres(vert_path)
        if asph["radii"] and desc.n_alpha_spheres == 0:
            desc.n_alpha_spheres = len(asph["radii"])
            desc.mean_alpha_radius = float(np.mean(asph["radii"]))
        if desc.apolar_alpha_proportion == 0 and (asph["n_apolar"] + asph["n_polar"]) > 0:
            desc.apolar_alpha_proportion = asph["n_apolar"] / (asph["n_apolar"] + asph["n_polar"])

        pockets.append(Pocket(
            pocket_id=pocket_id,
            center=center,
            residues=residues,
            descriptors=desc,
            atm_file=atm_path,
            vert_file=vert_path,
        ))

    # Sort by score descending
    pockets.sort(key=lambda p: p.descriptors.score, reverse=True)

    print(f"   ✅ {len(pockets)} pockets detected")
    for p in pockets[:5]:
        d = p.descriptors
        print(f"      Pocket {p.pocket_id:>2d}  score={d.score:.3f}  "
              f"drug={d.druggability:.3f}  vol={d.volume:.0f} Å³  "
              f"res={p.residue_count}")

    return StructureResults(
        name=name,
        clean_pdb=clean_path,
        pockets=pockets,
        fpocket_dir=fpocket_dir,
    )


# =============================================================================
# Pocket similarity & matching
# =============================================================================

def _aligned_residue_jaccard(p1: Pocket, p2: Pocket) -> tuple[float, int, set[str], set[str], set[str]]:
    """
    Structure-aware residue Jaccard that handles different residue numbering.

    Strategy (in priority order):
      1. Direct residue-number Jaccard (works when numbering is consistent)
      2. Spatial residue alignment: match residues by 3D proximity + AA type
      3. Sequence-fragment alignment: match by local AA sequence similarity

    Returns (jaccard, n_aligned, conserved_set, lost_set, gained_set)
    """
    r1_nums = p1.residue_nums
    r2_nums = p2.residue_nums

    # --- Attempt 1: Direct number-based Jaccard ---
    if r1_nums and r2_nums:
        union = r1_nums | r2_nums
        inter = r1_nums & r2_nums
        direct_jaccard = len(inter) / len(union) if union else 0.0
        if direct_jaccard > 0.05:  # at least some overlap → numbering is consistent
            return (direct_jaccard, len(inter), inter, r1_nums - r2_nums, r2_nums - r1_nums)

    # --- Attempt 2: Spatial residue alignment ---
    # Map each residue to its mean coordinate, then match by proximity + AA type
    coords1 = p1.residue_coords_map()
    coords2 = p2.residue_coords_map()

    if coords1 and coords2:
        # Build residue info: (key, AA_1letter, coord)
        res1_info = []
        for k, resname in p1.residues.items():
            if k in coords1:
                aa = AA3_TO_1.get(resname, "?")
                res1_info.append((k, aa, coords1[k]))

        res2_info = []
        for k, resname in p2.residues.items():
            if k in coords2:
                aa = AA3_TO_1.get(resname, "?")
                res2_info.append((k, aa, coords2[k]))

        if res1_info and res2_info:
            # Compute pairwise distance matrix between residue centroids
            c1_arr = np.array([r[2] for r in res1_info])
            c2_arr = np.array([r[2] for r in res2_info])
            diff = c1_arr[:, np.newaxis, :] - c2_arr[np.newaxis, :, :]
            dist_mat = np.sqrt(np.sum(diff ** 2, axis=2))  # (n1, n2)

            # Greedy matching: pair residues within 3.0 Å that share the same AA type
            ALIGN_CUTOFF = 3.0  # Å — Cα RMSD-like threshold
            matched_pairs: list[tuple[str, str]] = []
            used1: set[int] = set()
            used2: set[int] = set()

            # Sort candidate pairs by distance
            candidates = []
            for i in range(len(res1_info)):
                for j in range(len(res2_info)):
                    d = dist_mat[i, j]
                    if d < ALIGN_CUTOFF:
                        aa_match = 1.0 if res1_info[i][1] == res2_info[j][1] else 0.5
                        candidates.append((d / aa_match, i, j, d))  # sort key penalises AA mismatch
            candidates.sort()

            for _, i, j, d in candidates:
                if i not in used1 and j not in used2:
                    matched_pairs.append((res1_info[i][0], res2_info[j][0]))
                    used1.add(i)
                    used2.add(j)

            # Also try a looser cutoff (5.0 Å) but require same AA type
            if len(matched_pairs) < min(len(res1_info), len(res2_info)) * 0.3:
                ALIGN_CUTOFF_LOOSE = 5.0
                for i in range(len(res1_info)):
                    if i in used1:
                        continue
                    for j in range(len(res2_info)):
                        if j in used2:
                            continue
                        if (dist_mat[i, j] < ALIGN_CUTOFF_LOOSE and
                                res1_info[i][1] == res2_info[j][1]):
                            matched_pairs.append((res1_info[i][0], res2_info[j][0]))
                            used1.add(i)
                            used2.add(j)
                            break

            n_conserved = len(matched_pairs)
            total = len(res1_info) + len(res2_info) - n_conserved
            spatial_jaccard = n_conserved / max(total, 1)

            conserved = {f"{a}<>{b}" for a, b in matched_pairs}
            lost = {res1_info[i][0] for i in range(len(res1_info)) if i not in used1}
            gained = {res2_info[j][0] for j in range(len(res2_info)) if j not in used2}

            return (spatial_jaccard, n_conserved, conserved, lost, gained)

    # --- Attempt 3: AA-sequence fragment similarity ---
    seq1 = p1.aa_sequence_list
    seq2 = p2.aa_sequence_list
    if seq1 and seq2:
        # Simple longest common subsequence ratio
        m, n = len(seq1), len(seq2)
        # Use a compact LCS for short sequences (pocket residues are typically < 50)
        if m <= 100 and n <= 100:
            dp = [[0] * (n + 1) for _ in range(m + 1)]
            for i in range(1, m + 1):
                for j in range(1, n + 1):
                    if seq1[i - 1] == seq2[j - 1]:
                        dp[i][j] = dp[i - 1][j - 1] + 1
                    else:
                        dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
            lcs_len = dp[m][n]
            seq_jaccard = lcs_len / max(m + n - lcs_len, 1)
            return (seq_jaccard, lcs_len, set(), set(r1_nums), set(r2_nums))

    # Fallback
    return (0.0, 0, set(), set(r1_nums), set(r2_nums))


def pocket_similarity(p1: Pocket, p2: Pocket) -> dict[str, float]:
    """
    Multi-dimensional similarity between two pockets.
    Uses structure-aware residue alignment that handles different numbering
    between WT and MUT structures.
    Returns individual components and an aggregate score.
    """
    # 1. Spatial proximity (sigmoid decay, half-max at 10 Å)
    dist = float(np.linalg.norm(p1.center - p2.center))
    spatial = 1.0 / (1.0 + (dist / 10.0) ** 2)

    # 2. Structure-aware residue Jaccard (handles different numbering)
    jaccard_res, n_aligned, _, _, _ = _aligned_residue_jaccard(p1, p2)

    # 3. Amino-acid composition Tanimoto
    c1, c2 = p1.aa_composition, p2.aa_composition
    all_aa = set(c1) | set(c2)
    if all_aa:
        v1 = np.array([c1.get(a, 0) for a in sorted(all_aa)], dtype=float)
        v2 = np.array([c2.get(a, 0) for a in sorted(all_aa)], dtype=float)
        dot = v1 @ v2
        tanimoto = dot / (v1 @ v1 + v2 @ v2 - dot + 1e-12)
    else:
        tanimoto = 0.0

    # 4. Volume overlap (min/max ratio)
    vol1, vol2 = p1.descriptors.volume, p2.descriptors.volume
    vol_sim = min(vol1, vol2) / max(vol1, vol2) if max(vol1, vol2) > 0 else 0.0

    # 5. Druggability closeness
    drug_sim = 1.0 - abs(p1.descriptors.druggability - p2.descriptors.druggability)

    # 6. Descriptor profile similarity (score, SASA, hydrophobicity, polarity)
    desc_vec1 = np.array([
        p1.descriptors.score, p1.descriptors.total_sasa / 500.0,
        p1.descriptors.hydrophobicity_score / 50.0,
        p1.descriptors.polarity_score / 20.0,
    ])
    desc_vec2 = np.array([
        p2.descriptors.score, p2.descriptors.total_sasa / 500.0,
        p2.descriptors.hydrophobicity_score / 50.0,
        p2.descriptors.polarity_score / 20.0,
    ])
    norm1 = np.linalg.norm(desc_vec1)
    norm2 = np.linalg.norm(desc_vec2)
    if norm1 > 1e-9 and norm2 > 1e-9:
        desc_cosine = float(np.dot(desc_vec1, desc_vec2) / (norm1 * norm2))
        desc_sim = max(0.0, (desc_cosine + 1.0) / 2.0)  # map [-1,1] → [0,1]
    else:
        desc_sim = 0.5

    # 7. Residue count similarity
    rc1, rc2 = p1.residue_count, p2.residue_count
    res_count_sim = min(rc1, rc2) / max(rc1, rc2) if max(rc1, rc2) > 0 else 0.0

    # Weighted aggregate (rebalanced to not over-rely on spatial proximity)
    aggregate = (
        0.20 * spatial
        + 0.25 * jaccard_res
        + 0.15 * tanimoto
        + 0.10 * vol_sim
        + 0.10 * drug_sim
        + 0.10 * desc_sim
        + 0.10 * res_count_sim
    )

    return {
        "spatial": spatial,
        "distance_A": dist,
        "jaccard_residue": jaccard_res,
        "n_aligned_residues": n_aligned,
        "tanimoto_aa": tanimoto,
        "volume_overlap": vol_sim,
        "druggability_sim": drug_sim,
        "descriptor_sim": desc_sim,
        "res_count_sim": res_count_sim,
        "aggregate": aggregate,
    }


def optimal_matching(
    wt_pockets: list[Pocket],
    mut_pockets: list[Pocket],
    threshold: float = SIMILARITY_THRESHOLD,
) -> tuple[list[dict], list[Pocket], list[Pocket]]:
    """
    Hungarian-algorithm optimal bipartite matching of WT <-> MUT pockets.

    Returns:
        matched  — list of dicts with 'wt', 'mut', 'metrics'
        wt_only  — unmatched WT pockets (lost)
        mut_only — unmatched MUT pockets (gained)
    """
    from scipy.optimize import linear_sum_assignment

    n, m = len(wt_pockets), len(mut_pockets)
    # Build cost matrix (we minimise cost = 1 - similarity)
    sim_matrix = np.zeros((n, m))
    metrics_cache: dict[tuple[int, int], dict] = {}

    for i, wp in enumerate(wt_pockets):
        for j, mp in enumerate(mut_pockets):
            met = pocket_similarity(wp, mp)
            sim_matrix[i, j] = met["aggregate"]
            metrics_cache[(i, j)] = met

    cost = 1.0 - sim_matrix
    row_ind, col_ind = linear_sum_assignment(cost)

    matched: list[dict] = []
    wt_matched: set[int] = set()
    mut_matched: set[int] = set()

    for i, j in zip(row_ind, col_ind):
        if sim_matrix[i, j] >= threshold:
            matched.append({
                "wt": wt_pockets[i],
                "mut": mut_pockets[j],
                "metrics": metrics_cache[(i, j)],
            })
            wt_matched.add(i)
            mut_matched.add(j)

    wt_only = [wt_pockets[i] for i in range(n) if i not in wt_matched]
    mut_only = [mut_pockets[j] for j in range(m) if j not in mut_matched]

    return matched, wt_only, mut_only


# =============================================================================
# Statistical tests
# =============================================================================

def _cliffs_delta(x: np.ndarray, y: np.ndarray) -> tuple[float, str]:
    """Compute Cliff's delta effect size (non-parametric).
    Returns (delta, magnitude_label)."""
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return 0.0, "n/a"
    # Vectorised: count how many pairs x_i > y_j vs x_i < y_j
    more = np.sum(x[:, np.newaxis] > y[np.newaxis, :])
    less = np.sum(x[:, np.newaxis] < y[np.newaxis, :])
    delta = float((more - less) / (nx * ny))
    # Interpretation (Romano et al. 2006)
    ad = abs(delta)
    mag = (
        "negligible" if ad < 0.147 else
        "small"      if ad < 0.330 else
        "medium"     if ad < 0.474 else "large"
    )
    return delta, mag


def _benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Apply Benjamini-Hochberg FDR correction to a list of p-values."""
    n = len(p_values)
    if n == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * n
    for rank, (orig_idx, p) in enumerate(indexed, 1):
        adjusted[orig_idx] = min(1.0, p * n / rank)
    # Enforce monotonicity (backwards pass)
    for i in range(n - 2, -1, -1):
        idx = indexed[i][0]
        idx_next = indexed[i + 1][0]
        adjusted[idx] = min(adjusted[idx], adjusted[idx_next])
    return adjusted


def compare_distributions(wt_pockets: list[Pocket], mut_pockets: list[Pocket]) -> dict:
    """
    Statistical comparison of score / druggability / volume / SASA distributions.
    Includes Mann-Whitney U, KS test, Cliff's delta, and BH-corrected p-values.
    """
    from scipy.stats import mannwhitneyu, ks_2samp

    metrics = [
        ("score", lambda p: p.descriptors.score),
        ("druggability", lambda p: p.descriptors.druggability),
        ("volume", lambda p: p.descriptors.volume),
        ("SASA", lambda p: p.descriptors.total_sasa),
        ("hydrophobicity", lambda p: p.mean_hydrophobicity),
        ("polarity", lambda p: p.descriptors.polarity_score),
        ("n_residues", lambda p: float(p.residue_count)),
    ]

    results: dict = {}
    raw_p_values: list[float] = []
    p_value_keys: list[str] = []

    for label, getter in metrics:
        wt_vals = np.array([getter(p) for p in wt_pockets])
        mut_vals = np.array([getter(p) for p in mut_pockets])

        entry: dict = {
            "wt_mean": float(np.mean(wt_vals)) if len(wt_vals) else 0,
            "mut_mean": float(np.mean(mut_vals)) if len(mut_vals) else 0,
            "wt_median": float(np.median(wt_vals)) if len(wt_vals) else 0,
            "mut_median": float(np.median(mut_vals)) if len(mut_vals) else 0,
            "wt_std": float(np.std(wt_vals)) if len(wt_vals) else 0,
            "mut_std": float(np.std(mut_vals)) if len(mut_vals) else 0,
        }

        if len(wt_vals) >= 3 and len(mut_vals) >= 3:
            try:
                u_stat, u_p = mannwhitneyu(wt_vals, mut_vals, alternative="two-sided")
                entry["mann_whitney_U"] = float(u_stat)
                entry["mann_whitney_p"] = float(u_p)
                raw_p_values.append(float(u_p))
                p_value_keys.append(label)
            except Exception:
                pass
            try:
                ks_stat, ks_p = ks_2samp(wt_vals, mut_vals)
                entry["ks_stat"] = float(ks_stat)
                entry["ks_p"] = float(ks_p)
            except Exception:
                pass
            # Cliff's delta (non-parametric effect size)
            cd, cd_mag = _cliffs_delta(wt_vals, mut_vals)
            entry["cliffs_delta"] = cd
            entry["cliffs_delta_magnitude"] = cd_mag

        results[label] = entry

    # Apply Benjamini-Hochberg correction across all Mann-Whitney p-values
    if raw_p_values:
        adjusted = _benjamini_hochberg(raw_p_values)
        for key, adj_p in zip(p_value_keys, adjusted):
            results[key]["mann_whitney_p_BH"] = adj_p

    return results


# =============================================================================
# Permutation test for pocket similarity significance
# =============================================================================

def add_significance_test(
    wt_results: StructureResults,
    mut_results: StructureResults,
    n_permutations: int = 500,
) -> dict:
    """
    Permutation test: is the observed matching quality significantly
    higher than expected by chance?

    Uses a *random-pairing* null model: for each permutation, randomly
    pair WT and MUT pockets without optimisation, then compare the mean
    similarity to the observed Hungarian-optimised matching.

    Returns dict with observed similarity, null distribution stats, z-score, and p-value.
    """
    matched, _, _ = optimal_matching(wt_results.pockets, mut_results.pockets)

    if not matched:
        print("   ⚠️  No matched pairs — permutation test skipped")
        return {"obs_similarity": 0.0, "p_value": 1.0, "significant": False}

    # Observed: mean aggregate and Jaccard across matched pairs
    obs_jaccards = [p["metrics"]["jaccard_residue"] for p in matched]
    obs_aggregates = [p["metrics"]["aggregate"] for p in matched]
    obs_mean_jaccard = float(np.mean(obs_jaccards))
    obs_mean_agg = float(np.mean(obs_aggregates))

    # Null distribution: randomly pair WT pockets with MUT pockets
    n_wt = len(wt_results.pockets)
    n_mut = len(mut_results.pockets)
    null_jaccards: list[float] = []
    null_aggs: list[float] = []

    for _ in range(n_permutations):
        wt_idx = list(range(n_wt))
        mut_idx = list(range(n_mut))
        random.shuffle(wt_idx)
        random.shuffle(mut_idx)
        k = min(len(wt_idx), len(mut_idx), len(matched))
        perm_jac = []
        perm_agg = []
        for ii in range(k):
            met = pocket_similarity(wt_results.pockets[wt_idx[ii]],
                                   mut_results.pockets[mut_idx[ii]])
            perm_jac.append(met["jaccard_residue"])
            perm_agg.append(met["aggregate"])
        null_jaccards.append(float(np.mean(perm_jac)) if perm_jac else 0.0)
        null_aggs.append(float(np.mean(perm_agg)) if perm_agg else 0.0)

    null_mean_agg = float(np.mean(null_aggs))
    null_std_agg = float(np.std(null_aggs))
    null_mean_jac = float(np.mean(null_jaccards))
    null_std_jac = float(np.std(null_jaccards))

    p_value_agg = float(np.mean([s >= obs_mean_agg for s in null_aggs]))
    p_value_jac = float(np.mean([s >= obs_mean_jaccard for s in null_jaccards]))
    z_score = (obs_mean_agg - null_mean_agg) / max(null_std_agg, 1e-9)

    sig_agg = "SIGNIFICANT" if p_value_agg < 0.05 else "not significant"
    sig_jac = "SIGNIFICANT" if p_value_jac < 0.05 else "not significant"
    print(f"   Observed mean similarity : {obs_mean_agg:.3f}")
    print(f"   Observed mean Jaccard    : {obs_mean_jaccard:.3f}")
    print(f"   Null distribution (agg)  : {null_mean_agg:.3f} +/- {null_std_agg:.3f}")
    print(f"   Null distribution (Jac)  : {null_mean_jac:.3f} +/- {null_std_jac:.3f}")
    print(f"   Z-score                  : {z_score:.2f}")
    print(f"   Permutation p (agg)      : {p_value_agg:.4f}  ({sig_agg})")
    print(f"   Permutation p (Jaccard)  : {p_value_jac:.4f}  ({sig_jac})")

    return {
        "obs_similarity": obs_mean_agg,
        "obs_jaccard": obs_mean_jaccard,
        "null_mean_agg": null_mean_agg,
        "null_std_agg": null_std_agg,
        "null_mean_jac": null_mean_jac,
        "null_std_jac": null_std_jac,
        "z_score": z_score,
        "p_value_aggregate": p_value_agg,
        "p_value_jaccard": p_value_jac,
        "significant": p_value_agg < 0.05 or p_value_jac < 0.05,
    }


# =============================================================================
# Bootstrap confidence intervals for impact scores
# =============================================================================

def add_confidence_intervals(impact_scores: np.ndarray) -> dict:
    """
    Compute 95 % bootstrap confidence interval for the mean functional
    impact score across matched pocket pairs.
    """
    from scipy import stats as sp_stats

    impact_scores = np.asarray(impact_scores, dtype=float)
    if len(impact_scores) < 2:
        print("   ⚠️  Too few impact scores for bootstrap CI")
        return {"mean": float(np.mean(impact_scores)), "ci_low": np.nan, "ci_high": np.nan}

    res = sp_stats.bootstrap(
        (impact_scores,), np.mean, n_resamples=1000, confidence_level=0.95,
        random_state=42,
    )

    mean_val = float(np.mean(impact_scores))
    ci_low = float(res.confidence_interval.low)
    ci_high = float(res.confidence_interval.high)

    print(f"   Mean impact : {mean_val:.3f}")
    print(f"   95 % CI     : [{ci_low:.3f}, {ci_high:.3f}]")

    return {"mean": mean_val, "ci_low": ci_low, "ci_high": ci_high}


# =============================================================================
# Effect size (Cohen's d) for WT vs MUT descriptor distributions
# =============================================================================

def add_effect_size(wt_scores: np.ndarray, mut_scores: np.ndarray, label: str = "") -> dict:
    """
    Compute Cohen's d between WT and MUT score arrays.
    """
    wt_scores = np.asarray(wt_scores, dtype=float)
    mut_scores = np.asarray(mut_scores, dtype=float)

    if len(wt_scores) < 2 or len(mut_scores) < 2:
        print(f"   ⚠️  Too few values for effect size{f' ({label})' if label else ''}")
        return {"cohens_d": np.nan, "magnitude": "n/a"}

    pooled_std = np.sqrt((np.std(wt_scores, ddof=1) ** 2 + np.std(mut_scores, ddof=1) ** 2) / 2)
    if pooled_std == 0:
        cohens_d = 0.0
    else:
        cohens_d = float((np.mean(mut_scores) - np.mean(wt_scores)) / pooled_std)

    magnitude = (
        "negligible" if abs(cohens_d) < 0.2 else
        "small"      if abs(cohens_d) < 0.5 else
        "medium"     if abs(cohens_d) < 0.8 else "large"
    )

    tag = f" ({label})" if label else ""
    print(f"   Cohen's d{tag}: {cohens_d:+.3f}  ({magnitude} effect)")

    return {"cohens_d": cohens_d, "magnitude": magnitude}


# =============================================================================
# Residue-level diff
# =============================================================================

def residue_level_diff(matched: list[dict]) -> pd.DataFrame:
    """
    For each matched pair, identify residues gained/lost/conserved
    using structure-aware alignment (handles different numbering schemes).
    """
    rows = []
    for pair in matched:
        wt_p: Pocket = pair["wt"]
        mut_p: Pocket = pair["mut"]

        jaccard, n_conserved, conserved, lost, gained = _aligned_residue_jaccard(wt_p, mut_p)

        total_union = n_conserved + len(lost) + len(gained)
        conservation_pct = 100.0 * n_conserved / max(total_union, 1)

        # Format conserved pairs nicely (for spatial alignment, they're "A:142<>B:99")
        conserved_str = ", ".join(sorted(conserved)[:10]) + ("..." if len(conserved) > 10 else "")
        lost_str = ", ".join(sorted(lost)[:10]) + ("..." if len(lost) > 10 else "")
        gained_str = ", ".join(sorted(gained)[:10]) + ("..." if len(gained) > 10 else "")

        rows.append({
            "WT_Pocket": wt_p.pocket_id,
            "MUT_Pocket": mut_p.pocket_id,
            "Conserved": n_conserved,
            "Lost": len(lost),
            "Gained": len(gained),
            "Conservation_%": round(conservation_pct, 1),
            "Jaccard": round(jaccard, 3),
            "Alignment_Method": "spatial" if any("<>" in str(c) for c in conserved) else "number",
            "Lost_Residues": lost_str,
            "Gained_Residues": gained_str,
        })

    return pd.DataFrame(rows)


# =============================================================================
# Functional impact scoring
# =============================================================================

def functional_impact_score(pair: dict) -> dict:
    """
    Estimate the functional impact of mutation on a matched pocket pair.
    Combines multiple delta-descriptors into a single impact metric.
    """
    wt_d: PocketDescriptors = pair["wt"].descriptors
    mut_d: PocketDescriptors = pair["mut"].descriptors

    delta_score = mut_d.score - wt_d.score
    delta_drug = mut_d.druggability - wt_d.druggability
    delta_vol = (mut_d.volume - wt_d.volume) / max(wt_d.volume, 1.0)  # fractional
    delta_hyd = mut_d.hydrophobicity_score - wt_d.hydrophobicity_score
    delta_sasa = (mut_d.total_sasa - wt_d.total_sasa) / max(wt_d.total_sasa, 1.0)

    # Composite impact (higher = more disruption)
    impact = np.sqrt(
        delta_score**2
        + delta_drug**2
        + (delta_vol * 0.5) ** 2
        + (delta_hyd * 0.1) ** 2
        + (delta_sasa * 0.3) ** 2
    )

    return {
        "Δ_score": delta_score,
        "Δ_druggability": delta_drug,
        "Δ_volume_%": delta_vol * 100,
        "Δ_hydrophobicity": delta_hyd,
        "Δ_SASA_%": delta_sasa * 100,
        "impact": impact,
    }


# =============================================================================
# Drug-binding site identification & contact re-scoring
# =============================================================================

def _read_pocket_coords(atm_file: str) -> np.ndarray:
    """Read all atomic coordinates from a pocket *_atm.pdb file."""
    coords: list[list[float]] = []
    with open(atm_file) as fh:
        for line in fh:
            if line.startswith(("ATOM", "HETATM")):
                try:
                    coords.append([
                        float(line[30:38]),
                        float(line[38:46]),
                        float(line[46:54]),
                    ])
                except (ValueError, IndexError):
                    continue
    return np.array(coords, dtype=np.float64) if coords else np.zeros((0, 3))


def identify_drug_binding_pocket(
    pockets: list[Pocket],
    ligand: LigandInfo,
    binding_residues: Optional[set[str]] = None,
    contact_cutoff: float = CONTACT_CUTOFF,
) -> tuple[Optional[Pocket], dict]:
    """
    Identify which fpocket pocket best overlaps with the drug ligand.

    Strategy:
      1. Count ligand heavy atoms within *contact_cutoff* of any pocket atom.
      2. If *binding_residues* are supplied, also score residue overlap.
      3. Return the pocket with the highest combined score.

    Returns (best_pocket, detail_dict).
    """
    best_pocket: Optional[Pocket] = None
    best_score = -1.0
    best_details: dict = {}

    for pocket in pockets:
        pocket_coords = _read_pocket_coords(pocket.atm_file)
        if len(pocket_coords) == 0:
            continue

        # Pairwise distances: (n_lig, n_pocket)
        diff = ligand.coords[:, np.newaxis, :] - pocket_coords[np.newaxis, :, :]
        dists = np.sqrt(np.sum(diff ** 2, axis=2))

        n_contacts = int(np.sum(np.any(dists < contact_cutoff, axis=1)))
        contact_fraction = n_contacts / max(ligand.n_atoms, 1)

        center_dist = float(np.linalg.norm(ligand.center - pocket.center))

        # Residue-overlap bonus
        res_overlap = 0.0
        if binding_residues:
            common = pocket.residue_ids & binding_residues
            res_overlap = len(common) / max(len(binding_residues), 1)

        score = (
            0.50 * contact_fraction
            + 0.20 * (1.0 / (1.0 + (center_dist / 5.0) ** 2))
            + 0.30 * res_overlap
        ) if binding_residues else (
            0.70 * contact_fraction
            + 0.30 * (1.0 / (1.0 + (center_dist / 5.0) ** 2))
        )

        if score > best_score and n_contacts >= BINDING_SITE_MIN_CONTACTS:
            best_score = score
            best_pocket = pocket
            best_details = {
                "n_contacts": n_contacts,
                "contact_fraction": contact_fraction,
                "center_distance_A": center_dist,
                "residue_overlap": res_overlap,
                "binding_site_score": score,
                "min_distance_A": float(np.min(dists)) if dists.size else 99.0,
            }

    return best_pocket, best_details


def compute_contact_score(
    ligand_coords: np.ndarray,
    pocket_atm_file: str,
) -> dict:
    """
    Contact-based pseudo-binding score between ligand atoms and a pocket.

    Counts favourable van der Waals contacts, H-bond-range contacts,
    and steric clashes.  Returns a normalised score.
    """
    pocket_coords = _read_pocket_coords(pocket_atm_file)
    if len(pocket_coords) == 0:
        return {
            "contact_score": 0.0, "n_contacts": 0,
            "n_favorable": 0, "n_hbond_range": 0,
            "n_clashes": 0, "clash_fraction": 0.0,
        }

    # Pairwise distances
    diff = ligand_coords[:, np.newaxis, :] - pocket_coords[np.newaxis, :, :]
    dists = np.sqrt(np.sum(diff ** 2, axis=2))  # (n_lig, n_pocket)

    n_contacts = int(np.sum(np.any(dists < CONTACT_CUTOFF, axis=1)))
    n_favorable = int(np.sum((dists > 3.0) & (dists < CONTACT_CUTOFF_FAVORABLE)))
    n_hbond = int(np.sum((dists > 2.5) & (dists < CONTACT_CUTOFF_HBOND)))
    n_clashes = int(np.sum(dists < CLASH_CUTOFF))
    clash_fraction = n_clashes / max(ligand_coords.shape[0], 1)

    # Normalised score: favourable contacts add, clashes subtract
    raw = (n_favorable * 1.0 + n_hbond * 1.5 - n_clashes * 5.0)
    score = max(0.0, raw / max(ligand_coords.shape[0], 1))

    return {
        "contact_score": score,
        "n_contacts": n_contacts,
        "n_favorable": n_favorable,
        "n_hbond_range": n_hbond,
        "n_clashes": n_clashes,
        "clash_fraction": clash_fraction,
    }


def compute_shape_complementarity(
    ligand_coords: np.ndarray,
    pocket_atm_file: str,
    shell_inner: float = 2.5,
    shell_outer: float = 5.0,
) -> float:
    """
    Simple shape-complementarity metric: fraction of ligand atoms that
    sit in the 'shell' between *shell_inner* and *shell_outer* Å of
    the nearest pocket atom (i.e. nicely nestled, not clashing or exposed).
    """
    pocket_coords = _read_pocket_coords(pocket_atm_file)
    if len(pocket_coords) == 0:
        return 0.0

    diff = ligand_coords[:, np.newaxis, :] - pocket_coords[np.newaxis, :, :]
    min_dists = np.min(np.sqrt(np.sum(diff ** 2, axis=2)), axis=1)  # (n_lig,)

    in_shell = np.sum((min_dists >= shell_inner) & (min_dists <= shell_outer))
    return float(in_shell / max(len(min_dists), 1))


# =============================================================================
# Drug-resistance prediction
# =============================================================================

def predict_drug_resistance(
    wt_pocket: Pocket,
    mut_pocket: Optional[Pocket],
    ligand: LigandInfo,
    wt_binding_details: dict,
    matched_metrics: Optional[dict] = None,
) -> ResistancePrediction:
    """
    Predict whether the mutation confers drug resistance by combining:
      1. Binding-site fate (lost / conserved)
      2. Residue turnover in the binding pocket
      3. Descriptor deltas (druggability, volume, SASA, hydrophobicity)
      4. Contact re-scoring of drug vs mutant pocket
      5. Steric-clash detection
      6. Shape-complementarity change

    Returns a fully-populated ResistancePrediction.
    """
    mechanisms: list[str] = []
    factors: list[float] = []          # individual risk contributions (0–1)

    drug_name = ligand.resname

    # ------------------------------------------------------------------
    # CASE 1: binding site completely lost in mutant
    # ------------------------------------------------------------------
    if mut_pocket is None:
        return ResistancePrediction(
            drug_name=drug_name,
            wt_binding_pocket_id=wt_pocket.pocket_id,
            mut_binding_pocket_id=None,
            binding_site_lost=True,
            resistance_score=0.95,
            resistance_class="Highly Resistant",
            confidence="High",
            mechanisms=["Drug-binding pocket abolished by mutation"],
        )

    # ------------------------------------------------------------------
    # CASE 2: binding site exists in mutant — quantitative analysis
    # ------------------------------------------------------------------

    # 2a. Residue conservation (structure-aware alignment)
    jaccard, n_conserved, conserved_set, lost_set, gained_set = _aligned_residue_jaccard(
        wt_pocket, mut_pocket
    )
    n_total_union = n_conserved + len(lost_set) + len(gained_set)
    conservation_pct = 100.0 * n_conserved / max(n_total_union, 1)

    if len(lost_set) / max(len(lost_set) + n_conserved, 1) > 0.40:
        factors.append(0.35)
        mechanisms.append(
            f"Substantial loss of binding-site residues "
            f"({len(lost_set)}/{len(lost_set) + n_conserved} lost)"
        )
    elif len(lost_set) / max(len(lost_set) + n_conserved, 1) > 0.20:
        factors.append(0.18)
        mechanisms.append(
            f"Partial loss of binding-site residues "
            f"({len(lost_set)}/{len(lost_set) + n_conserved} lost)"
        )

    # 2b. Descriptor deltas
    wt_d = wt_pocket.descriptors
    mut_d = mut_pocket.descriptors

    d_drug = mut_d.druggability - wt_d.druggability
    d_score = mut_d.score - wt_d.score
    d_vol_pct = ((mut_d.volume - wt_d.volume) / max(wt_d.volume, 1.0)) * 100
    d_hyd = mut_d.hydrophobicity_score - wt_d.hydrophobicity_score
    d_sasa_pct = ((mut_d.total_sasa - wt_d.total_sasa) / max(wt_d.total_sasa, 1.0)) * 100

    if d_drug < -0.20:
        factors.append(0.30)
        mechanisms.append(f"Druggability decreased by {d_drug:+.3f}")
    elif d_drug < -0.10:
        factors.append(0.12)
        mechanisms.append(f"Druggability moderately decreased ({d_drug:+.3f})")

    if abs(d_vol_pct) > 40:
        factors.append(0.25)
        direction = "expanded" if d_vol_pct > 0 else "contracted"
        mechanisms.append(
            f"Major pocket volume change ({d_vol_pct:+.0f}% — {direction})"
        )
    elif abs(d_vol_pct) > 20:
        factors.append(0.10)
        mechanisms.append(f"Moderate pocket volume change ({d_vol_pct:+.0f}%)")

    if abs(d_hyd) > 2.0:
        factors.append(0.15)
        mechanisms.append(
            f"Pocket polarity shift (Δhydrophobicity = {d_hyd:+.2f})"
        )

    # 2c. Contact re-scoring
    wt_cts = compute_contact_score(ligand.coords, wt_pocket.atm_file)
    mut_cts = compute_contact_score(ligand.coords, mut_pocket.atm_file)

    wt_cs = wt_cts["contact_score"]
    mut_cs = mut_cts["contact_score"]
    cs_ratio = mut_cs / max(wt_cs, 1e-6)

    if cs_ratio < 0.50:
        factors.append(0.35)
        mechanisms.append(
            f"Contact score dropped to {cs_ratio:.0%} of WT "
            f"(WT={wt_cs:.1f}, MUT={mut_cs:.1f})"
        )
    elif cs_ratio < 0.75:
        factors.append(0.15)
        mechanisms.append(
            f"Contact score reduced ({cs_ratio:.0%} of WT)"
        )

    # 2d. Steric clashes
    n_clashes = mut_cts["n_clashes"]
    clash_frac = mut_cts["clash_fraction"]
    if clash_frac > 0.25:
        factors.append(0.30)
        mechanisms.append(
            f"Severe steric clashes ({n_clashes} atom pairs < {CLASH_CUTOFF} Å)"
        )
    elif clash_frac > 0.10:
        factors.append(0.15)
        mechanisms.append(
            f"Moderate steric clashes ({n_clashes} pairs)"
        )

    # 2e. Shape complementarity
    wt_sc = compute_shape_complementarity(ligand.coords, wt_pocket.atm_file)
    mut_sc = compute_shape_complementarity(ligand.coords, mut_pocket.atm_file)
    sc_delta = mut_sc - wt_sc
    if sc_delta < -0.20:
        factors.append(0.15)
        mechanisms.append(
            f"Shape complementarity worsened (WT={wt_sc:.2f}, MUT={mut_sc:.2f})"
        )

    # ------------------------------------------------------------------
    # Aggregate resistance score  (1 – Π(1 – fᵢ))
    # ------------------------------------------------------------------
    if factors:
        prod = 1.0
        for f in factors:
            prod *= (1.0 - f)
        resistance_score = 1.0 - prod
    else:
        resistance_score = 0.0

    # Classify
    if resistance_score >= RESISTANCE_THRESHOLDS["highly_resistant"]:
        resistance_class = "Highly Resistant"
    elif resistance_score >= RESISTANCE_THRESHOLDS["resistant"]:
        resistance_class = "Resistant"
    elif resistance_score >= RESISTANCE_THRESHOLDS["moderate_risk"]:
        resistance_class = "Moderate Risk"
    else:
        resistance_class = "Sensitive"

    # Confidence heuristic
    n_evidence = len(factors)
    if n_evidence >= 3 and resistance_score > 0.5:
        confidence = "High"
    elif n_evidence >= 2:
        confidence = "Medium"
    else:
        confidence = "Low"

    if not mechanisms:
        mechanisms.append("No significant resistance signals detected")

    return ResistancePrediction(
        drug_name=drug_name,
        wt_binding_pocket_id=wt_pocket.pocket_id,
        mut_binding_pocket_id=mut_pocket.pocket_id,
        binding_site_lost=False,
        residue_conservation_pct=conservation_pct,
        n_contact_residues_lost=len(lost_set),
        n_contact_residues_gained=len(gained_set),
        delta_druggability=d_drug,
        delta_volume_pct=d_vol_pct,
        delta_score=d_score,
        delta_hydrophobicity=d_hyd,
        delta_sasa_pct=d_sasa_pct,
        wt_contact_score=wt_cs,
        mut_contact_score=mut_cs,
        contact_score_ratio=cs_ratio,
        n_steric_clashes=n_clashes,
        steric_clash_fraction=clash_frac,
        shape_complementarity=mut_sc,
        resistance_score=resistance_score,
        resistance_class=resistance_class,
        confidence=confidence,
        mechanisms=mechanisms,
    )


def find_mut_counterpart(
    wt_binding_pocket: Pocket,
    matched: list[dict],
    mut_pockets: list[Pocket],
    ligand: LigandInfo,
) -> Optional[Pocket]:
    """
    Find the mutant pocket corresponding to *wt_binding_pocket*.

    1. First check matched pairs from Hungarian matching.
    2. If not matched, try direct ligand-contact search in all MUT pockets.
    """
    # Check matched pairs
    for pair in matched:
        if pair["wt"].pocket_id == wt_binding_pocket.pocket_id:
            return pair["mut"]

    # Fallback: direct binding-site search in mutant
    mut_bp, details = identify_drug_binding_pocket(mut_pockets, ligand)
    if mut_bp and details.get("n_contacts", 0) >= BINDING_SITE_MIN_CONTACTS:
        return mut_bp

    return None


# =============================================================================
# Resistance visualization
# =============================================================================

def plot_resistance_analysis(
    prediction: ResistancePrediction,
    wt_pocket: Pocket,
    mut_pocket: Optional[Pocket],
    ligand: LigandInfo,
    save_dir: str,
) -> str:
    """Generate resistance-specific plots."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle(
        f"Drug Resistance Analysis — {prediction.drug_name}\n"
        f"Prediction: {prediction.resistance_class} "
        f"(score = {prediction.resistance_score:.2f}, "
        f"confidence = {prediction.confidence})",
        fontsize=14, fontweight="bold", y=0.98,
    )

    # ---- 1. Resistance score gauge ----------------------------------------
    ax1 = axes[0, 0]
    score = prediction.resistance_score
    color = (
        "#27ae60" if score < 0.20 else
        "#f39c12" if score < 0.45 else
        "#e74c3c" if score < 0.70 else
        "#8e0000"
    )
    ax1.barh(0, score, color=color, height=0.5, edgecolor="black")
    ax1.set_xlim(0, 1)
    ax1.set_yticks([])
    ax1.axvline(0.20, color="green", linestyle="--", alpha=0.5, linewidth=1)
    ax1.axvline(0.45, color="orange", linestyle="--", alpha=0.5, linewidth=1)
    ax1.axvline(0.70, color="red", linestyle="--", alpha=0.5, linewidth=1)
    ax1.text(0.10, -0.5, "Sensitive", ha="center", fontsize=9, color="green")
    ax1.text(0.325, -0.5, "Moderate", ha="center", fontsize=9, color="orange")
    ax1.text(0.575, -0.5, "Resistant", ha="center", fontsize=9, color="red")
    ax1.text(0.85, -0.5, "Highly\nResistant", ha="center", fontsize=9, color="#8e0000")
    ax1.set_title("Resistance Score", fontweight="bold", fontsize=13)
    ax1.text(score + 0.02, 0, f"{score:.2f}", va="center", fontweight="bold", fontsize=12)

    # ---- 2. Descriptor deltas radar ----------------------------------------
    ax2 = axes[0, 1]
    ax2.remove()
    ax2 = fig.add_subplot(2, 2, 2, polar=True)
    if mut_pocket is not None:
        radar_labels = ["ΔDruggab.", "ΔVolume", "ΔScore",
                        "ΔHydrophob.", "ΔSASA", "Contact\nRatio"]
        # Normalise to [0, 1] risk scale
        raw_vals = [
            min(1, max(0, -prediction.delta_druggability / 0.5)),
            min(1, max(0, abs(prediction.delta_volume_pct) / 60)),
            min(1, max(0, -prediction.delta_score / 0.5)),
            min(1, max(0, abs(prediction.delta_hydrophobicity) / 4)),
            min(1, max(0, abs(prediction.delta_sasa_pct) / 60)),
            min(1, max(0, 1 - prediction.contact_score_ratio)),
        ]
        angles = np.linspace(0, 2 * np.pi, len(radar_labels), endpoint=False).tolist()
        raw_vals_closed = raw_vals + raw_vals[:1]
        angles_closed = angles + angles[:1]
        ax2.plot(angles_closed, raw_vals_closed, "o-", color="#e74c3c", linewidth=2)
        ax2.fill(angles_closed, raw_vals_closed, alpha=0.2, color="#e74c3c")
        ax2.set_xticks(angles)
        ax2.set_xticklabels(radar_labels, fontsize=9)
        ax2.set_ylim(0, 1)
        ax2.set_title("Risk Factors (normalised)", fontweight="bold", fontsize=12, pad=20)
    else:
        ax2.text(0, 0, "Binding site lost", ha="center", fontsize=14)

    # ---- 3. Contact score comparison bar -----------------------------------
    ax3 = axes[1, 0]
    labels_cs = ["WT contact\nscore", "MUT contact\nscore"]
    vals_cs = [prediction.wt_contact_score, prediction.mut_contact_score]
    colors_cs = ["#3498db", "#e74c3c"]
    bars = ax3.bar(labels_cs, vals_cs, color=colors_cs, edgecolor="black", alpha=0.8)
    for b, v in zip(bars, vals_cs):
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.1,
                 f"{v:.1f}", ha="center", fontweight="bold")
    ax3.set_ylabel("Contact Score")
    ax3.set_title("Drug–Pocket Contact Re-scoring", fontweight="bold", fontsize=13)
    ax3.grid(axis="y", alpha=0.3)
    if prediction.n_steric_clashes > 0:
        ax3.text(0.95, 0.95,
                 f"⚠ {prediction.n_steric_clashes} steric clashes",
                 transform=ax3.transAxes, ha="right", va="top",
                 fontsize=10, color="red", fontweight="bold")

    # ---- 4. Mechanisms text box -------------------------------------------
    ax4 = axes[1, 1]
    ax4.axis("off")
    mech_text = f"RESISTANCE MECHANISMS IDENTIFIED ({len(prediction.mechanisms)}):\n\n"
    for i, m in enumerate(prediction.mechanisms, 1):
        mech_text += f"  {i}. {m}\n"
    mech_text += f"\n\nResidue conservation: {prediction.residue_conservation_pct:.0f}%"
    mech_text += f"\nResidues lost: {prediction.n_contact_residues_lost}"
    mech_text += f"\nResidues gained: {prediction.n_contact_residues_gained}"
    ax4.text(0.05, 0.95, mech_text, transform=ax4.transAxes,
             fontsize=11, verticalalignment="top", fontfamily="monospace",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow",
                       edgecolor="orange", alpha=0.9))
    ax4.set_title("Identified Mechanisms", fontweight="bold", fontsize=13)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    path = os.path.join(save_dir, "drug_resistance_analysis.png")
    plt.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"   ✅ Resistance plot saved: {path}")
    plt.show()
    plt.close("all")
    return path


# =============================================================================
# AutoDock Vina — Docking Analysis (downstream)
# =============================================================================

def install_docking_tools() -> bool:
    """
    Install AutoDock Vina, Meeko, and helper packages for docking on Colab.
    Returns True if vina binary is available after installation.
    """
    print("   📦 Installing docking dependencies...")

    # ---- 1. AutoDock Vina binary -------------------------------------------
    vina_available = shutil.which("vina") is not None
    if not vina_available:
        if IN_COLAB or sys.platform.startswith("linux"):
            print("      Installing autodock-vina via apt...")
            subprocess.run(
                ["sudo", "apt-get", "-qq", "install", "-y", "autodock-vina"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            vina_available = shutil.which("vina") is not None
        if not vina_available:
            # Try pip install vina (Python bindings)
            print("      Trying pip install vina...")
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "vina", "-q"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )

    # ---- 2. Meeko (PDBQT preparation) --------------------------------------
    try:
        import meeko  # noqa: F401
        print("      ✅ meeko available")
    except ImportError:
        print("      Installing meeko...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "meeko", "-q"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    # ---- 3. RDKit (required by meeko) --------------------------------------
    try:
        from rdkit import Chem  # noqa: F401
        print("      ✅ rdkit available")
    except ImportError:
        print("      Installing rdkit...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "rdkit", "-q"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    # ---- 4. OpenBabel (fallback PDBQT conversion) --------------------------
    if shutil.which("obabel") is None:
        if IN_COLAB or sys.platform.startswith("linux"):
            print("      Installing openbabel...")
            subprocess.run(
                ["sudo", "apt-get", "-qq", "install", "-y", "openbabel"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        if shutil.which("obabel"):
            print("      ✅ openbabel available")

    # ---- Verify -----------------------------------------------------------
    vina_cli = shutil.which("vina") is not None
    try:
        from vina import Vina  # noqa: F401
        vina_python = True
    except ImportError:
        vina_python = False

    has_vina = vina_cli or vina_python
    if has_vina:
        mode = "CLI" if vina_cli else "Python API"
        print(f"      ✅ AutoDock Vina ready ({mode})")
    else:
        print("      ❌ AutoDock Vina could not be installed")
    return has_vina


def _find_meeko_script(name: str) -> Optional[str]:
    """Find a meeko CLI script, searching PATH and Python bin directories."""
    # Standard PATH search
    found = shutil.which(name) or shutil.which(name.replace(".py", ""))
    if found:
        return found
    # Search common Python script directories
    for bin_dir in [
        os.path.join(sys.prefix, "bin"),
        os.path.join(sys.prefix, "Scripts"),
        os.path.join(os.path.expanduser("~"), ".local", "bin"),
        "/usr/local/bin",
    ]:
        candidate = os.path.join(bin_dir, name)
        if os.path.isfile(candidate):
            return candidate
    return None


def prepare_receptor_pdbqt(
    pdb_file: str, output_dir: str, label: str = "receptor"
) -> Optional[str]:
    """
    Convert a clean PDB to PDBQT format for docking.
    Uses meeko's MoleculePreparation or falls back to obabel.
    Returns path to .pdbqt file or None on failure.
    """
    out_pdbqt = os.path.join(output_dir, f"{label}_receptor.pdbqt")

    # ---- Try meeko mk_prepare_receptor (CLI) --------------------------------
    mk_prep = _find_meeko_script("mk_prepare_receptor.py")
    if mk_prep:
        # mk_prepare_receptor uses -o as basename; -p triggers PDBQT writing
        out_base = os.path.join(output_dir, f"{label}_receptor")
        result = subprocess.run(
            [sys.executable, mk_prep, "--read_pdb", pdb_file,
             "-o", out_base, "-p"],
            capture_output=True, text=True,
        )
        # Output is <base>.pdbqt or <base>_rigid.pdbqt
        meeko_out = out_base + ".pdbqt"
        meeko_out_rigid = out_base + "_rigid.pdbqt"
        actual_out = None
        if os.path.isfile(meeko_out):
            actual_out = meeko_out
        elif os.path.isfile(meeko_out_rigid):
            actual_out = meeko_out_rigid
        if result.returncode == 0 and actual_out:
            # Rename to our expected name if different
            if actual_out != out_pdbqt:
                shutil.move(actual_out, out_pdbqt)
            print(f"      ✅ Receptor PDBQT (meeko): {os.path.basename(out_pdbqt)}")
            return out_pdbqt
        else:
            print(f"      ⚠ meeko receptor prep returned code {result.returncode}")
            if result.stderr:
                print(f"        {result.stderr[:200]}")

    # ---- Try openbabel fallback --------------------------------------------
    obabel = shutil.which("obabel")
    if obabel:
        result = subprocess.run(
            [obabel, pdb_file, "-O", out_pdbqt, "-xrh"],
            capture_output=True, text=True,
        )
        if result.returncode == 0 and os.path.isfile(out_pdbqt):
            print(f"      ✅ Receptor PDBQT (obabel): {os.path.basename(out_pdbqt)}")
            return out_pdbqt

    # ---- Manual PDBQT conversion (minimal) ---------------------------------
    print("      ⚠ No meeko/obabel — using basic PDB→PDBQT conversion")
    try:
        _basic_pdb_to_pdbqt(pdb_file, out_pdbqt)
        if os.path.isfile(out_pdbqt):
            print(f"      ✅ Receptor PDBQT (basic): {os.path.basename(out_pdbqt)}")
            return out_pdbqt
    except Exception as e:
        print(f"      ❌ Receptor PDBQT conversion failed: {e}")
    return None


def _basic_pdb_to_pdbqt(pdb_path: str, pdbqt_path: str) -> None:
    """
    Minimal PDB → PDBQT conversion: copies ATOM/HETATM lines and appends
    a partial-charge column (set to 0.000) and atom-type column.
    This is a *fallback only* — meeko or obabel produce better files.
    """
    # Simple element → AutoDock atom-type mapping
    ad_types = {
        "C": "C", "N": "NA", "O": "OA", "S": "SA", "H": "HD",
        "P": "P", "F": "F", "CL": "Cl", "BR": "Br", "I": "I",
        "FE": "Fe", "ZN": "Zn", "MG": "Mg", "CA": "Ca", "MN": "Mn",
    }
    with open(pdb_path) as fin, open(pdbqt_path, "w") as fout:
        for line in fin:
            if line.startswith(("ATOM", "HETATM")):
                elem = line[76:78].strip().upper() if len(line) >= 78 else line[12:14].strip().upper()[:2]
                ad_type = ad_types.get(elem, elem[:2] if len(elem) >= 2 else elem + " ")
                # PDBQT format: columns 1-66 same as PDB, then charge (67-76), then type (77-78)
                base = line[:54].rstrip()
                base = base.ljust(54)
                occupancy_bfactor = line[54:66] if len(line) >= 66 else "  1.00  0.00"
                pdbqt_line = f"{base}{occupancy_bfactor}    0.000 {ad_type:>2s}\n"
                fout.write(pdbqt_line)
            elif line.startswith(("TER", "END")):
                fout.write(line)


def _rdkit_mol_to_pdbqt(mol, out_pdbqt: str) -> bool:
    """
    Direct RDKit Mol → PDBQT fallback when meeko and obabel both fail.
    Assigns Gasteiger charges and AutoDock atom types from element symbols.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem, Descriptors

        # Ensure 3D coordinates exist
        if mol.GetNumConformers() == 0:
            AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())

        # Compute Gasteiger charges
        AllChem.ComputeGasteigerCharges(mol)

        # Element → AutoDock atom type mapping
        ad_map = {
            1: "HD", 6: "C", 7: "NA", 8: "OA", 9: "F",
            15: "P", 16: "SA", 17: "Cl", 35: "Br", 53: "I",
            14: "Si", 5: "B",
        }
        # Aromatic C and N get special types
        aromatic_map = {6: "A", 7: "N"}

        conf = mol.GetConformer()
        lines = []
        lines.append("ROOT")
        atom_count = 0
        for atom in mol.GetAtoms():
            atom_count += 1
            pos = conf.GetAtomPosition(atom.GetIdx())
            charge = float(atom.GetProp("_GasteigerCharge")) if atom.HasProp("_GasteigerCharge") else 0.0
            if np.isnan(charge) or np.isinf(charge):
                charge = 0.0
            atomic_num = atom.GetAtomicNum()
            if atom.GetIsAromatic() and atomic_num in aromatic_map:
                ad_type = aromatic_map[atomic_num]
            else:
                ad_type = ad_map.get(atomic_num, "C")
            # H bonded to N or O → HD
            if atomic_num == 1:
                neighbors = [n.GetAtomicNum() for n in atom.GetNeighbors()]
                if any(z in (7, 8) for z in neighbors):
                    ad_type = "HD"
                else:
                    ad_type = "H"
            name = f"{atom.GetSymbol():<2s}{atom_count:<2d}"
            line = (
                f"ATOM  {atom_count:5d} {name:4s} LIG A   1    "
                f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}"
                f"  1.00  0.00    {charge:+6.3f} {ad_type:<2s}"
            )
            lines.append(line)
        lines.append("ENDROOT")
        lines.append("TORSDOF 0")
        lines.append("")

        with open(out_pdbqt, "w") as fh:
            fh.write("\n".join(lines))
        return True
    except Exception as e:
        print(f"      ⚠ Direct RDKit→PDBQT failed: {e}")
        return False


def prepare_ligand_pdbqt(
    ligand_source: str,
    output_dir: str,
    label: str = "ligand",
    source_type: str = "pdb",
) -> Optional[str]:
    """
    Prepare a ligand PDBQT for docking.

    Parameters
    ----------
    ligand_source : str
        Either a file path (PDB/SDF/MOL2) or a SMILES string.
    output_dir : str
        Directory for output files.
    label : str
        Base name for output files.
    source_type : str
        One of "pdb", "sdf", "smiles".

    Returns
    -------
    Path to ligand .pdbqt file, or None on failure.
    """
    out_pdbqt = os.path.join(output_dir, f"{label}_ligand.pdbqt")
    tmp_sdf = os.path.join(output_dir, f"{label}_ligand.sdf")
    rdkit_mol = None  # keep reference for direct fallback

    # ---- If source is SMILES, generate 3D SDF first ----------------------
    if source_type == "smiles":
        smiles = ligand_source
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                print(f"      ❌ Invalid SMILES: {smiles}")
                return None
            mol = Chem.AddHs(mol)
            # Try ETKDG first, fallback to random coords
            embed_status = AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
            if embed_status == -1:
                print("      ⚠ ETKDGv3 failed, trying random coordinates...")
                embed_status = AllChem.EmbedMolecule(
                    mol, AllChem.EmbedParameters()
                )
            if embed_status == -1:
                # Last resort: use distance geometry without force field
                AllChem.EmbedMolecule(mol, useRandomCoords=True)
            # Optimize — try MMFF first, then UFF
            try:
                AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
            except Exception:
                try:
                    AllChem.UFFOptimizeMolecule(mol, maxIters=200)
                except Exception:
                    pass  # use un-optimized coords
            writer = Chem.SDWriter(tmp_sdf)
            writer.write(mol)
            writer.close()
            rdkit_mol = mol
            ligand_source = tmp_sdf
            source_type = "sdf"
            print(f"      ✅ 3D conformer generated from SMILES")
        except Exception as e:
            print(f"      ❌ SMILES→3D conversion failed: {e}")
            return None

    # ---- Convert to SDF if PDB (meeko needs SDF) --------------------------
    if source_type == "pdb" and not ligand_source.endswith((".sdf", ".mol2")):
        obabel = shutil.which("obabel")
        if obabel:
            result = subprocess.run(
                [obabel, ligand_source, "-O", tmp_sdf, "--gen3d"],
                capture_output=True, text=True,
            )
            if result.returncode == 0 and os.path.isfile(tmp_sdf):
                ligand_source = tmp_sdf
                source_type = "sdf"
        else:
            # Try RDKit as fallback
            try:
                from rdkit import Chem
                from rdkit.Chem import AllChem
                mol = Chem.MolFromPDBFile(ligand_source, removeHs=False)
                if mol is not None:
                    mol = Chem.AddHs(mol)
                    AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
                    writer = Chem.SDWriter(tmp_sdf)
                    writer.write(mol)
                    writer.close()
                    rdkit_mol = mol
                    ligand_source = tmp_sdf
                    source_type = "sdf"
            except Exception:
                pass

    # ---- Try meeko mk_prepare_ligand (CLI) ---------------------------------
    mk_prep = _find_meeko_script("mk_prepare_ligand.py")
    if mk_prep:
        result = subprocess.run(
            [sys.executable, mk_prep, "-i", ligand_source, "-o", out_pdbqt],
            capture_output=True, text=True,
        )
        if result.returncode == 0 and os.path.isfile(out_pdbqt):
            print(f"      ✅ Ligand PDBQT (meeko CLI): {os.path.basename(out_pdbqt)}")
            return out_pdbqt
        else:
            print(f"      ⚠ meeko CLI returned code {result.returncode}")
            if result.stderr:
                # Print concise error (first meaningful line)
                for line in result.stderr.strip().splitlines():
                    if line.strip() and "warning" not in line.lower():
                        print(f"        {line[:120]}")
                        break

    # ---- Try meeko Python API -----------------------------------------------
    try:
        from meeko import MoleculePreparation, PDBQTWriterLegacy
        from rdkit import Chem

        if rdkit_mol is not None:
            mol = rdkit_mol
        elif source_type == "sdf":
            supplier = Chem.SDMolSupplier(ligand_source, removeHs=False)
            mol = next(iter(supplier))
        else:
            mol = Chem.MolFromPDBFile(ligand_source, removeHs=False)

        if mol is not None:
            mol = Chem.AddHs(mol, addCoords=True)
            preparator = MoleculePreparation()
            # meeko v0.5+: preparator.prepare() returns list of setups
            # meeko callable: preparator(mol) also works
            try:
                mol_setups = preparator.prepare(mol)
            except Exception:
                mol_setups = preparator(mol)
            for setup in mol_setups:
                pdbqt_string, is_ok, error_msg = PDBQTWriterLegacy.write_string(setup)
                if is_ok:
                    with open(out_pdbqt, "w") as fh:
                        fh.write(pdbqt_string)
                    print(f"      ✅ Ligand PDBQT (meeko API): {os.path.basename(out_pdbqt)}")
                    return out_pdbqt
                else:
                    print(f"      ⚠ meeko write_string failed: {error_msg[:150]}")
        else:
            print(f"      ⚠ Could not read molecule for meeko API")
    except ImportError:
        print(f"      ⚠ meeko not importable — trying other methods")
    except Exception as e:
        print(f"      ⚠ Meeko API ligand prep failed: {e}")

    # ---- Fallback: obabel --------------------------------------------------
    obabel = shutil.which("obabel")
    if obabel:
        result = subprocess.run(
            [obabel, ligand_source, "-O", out_pdbqt, "--gen3d"],
            capture_output=True, text=True,
        )
        if result.returncode == 0 and os.path.isfile(out_pdbqt):
            print(f"      ✅ Ligand PDBQT (obabel): {os.path.basename(out_pdbqt)}")
            return out_pdbqt

    # ---- Last resort: direct RDKit → PDBQT ---------------------------------
    if rdkit_mol is None:
        # Try to load from file for the fallback
        try:
            from rdkit import Chem
            if source_type == "sdf" and os.path.isfile(ligand_source):
                supplier = Chem.SDMolSupplier(ligand_source, removeHs=False)
                rdkit_mol = next(iter(supplier))
            elif os.path.isfile(ligand_source) and ligand_source.endswith(".pdb"):
                rdkit_mol = Chem.MolFromPDBFile(ligand_source, removeHs=False)
        except Exception:
            pass

    if rdkit_mol is not None:
        print("      ⚠ Using direct RDKit→PDBQT (basic atom types, no torsions)")
        if _rdkit_mol_to_pdbqt(rdkit_mol, out_pdbqt):
            print(f"      ✅ Ligand PDBQT (RDKit direct): {os.path.basename(out_pdbqt)}")
            return out_pdbqt

    print(f"      ❌ Ligand PDBQT conversion failed (all methods exhausted)")
    return None


def _extract_ligand_pdb(
    pdb_file: str, ligand: LigandInfo, output_dir: str
) -> str:
    """Extract a ligand's HETATM records from a PDB into its own file."""
    lig_pdb = os.path.join(output_dir, f"{ligand.resname}_ligand.pdb")
    with open(pdb_file) as fin, open(lig_pdb, "w") as fout:
        for line in fin:
            if line.startswith("HETATM"):
                rn = line[17:20].strip()
                ch = line[21].strip()
                rs = line[22:27].strip()
                if rn == ligand.resname and ch == ligand.chain and rs == ligand.resseq:
                    fout.write(line)
        fout.write("END\n")
    return lig_pdb


def configure_docking_box(
    pocket: Pocket,
    ligand: Optional[LigandInfo] = None,
    padding: float = 8.0,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """
    Compute the docking grid-box center and size from a pocket (and optionally
    a ligand for tighter boxes).

    Returns (center_xyz, size_xyz) in Ångströms.
    """
    # Use pocket center from fpocket
    center = tuple(pocket.center.tolist())

    # Determine box size from pocket atom spread + padding
    if pocket.atm_file and os.path.isfile(pocket.atm_file):
        coords = _read_pocket_coords(pocket.atm_file)
        if coords.size > 0:
            span = coords.max(axis=0) - coords.min(axis=0) + padding * 2
            size = tuple(np.clip(span, 15.0, 60.0).tolist())
            return center, size  # type: ignore[return-value]

    # Fallback: use ligand spread or default
    if ligand is not None and ligand.coords.size > 0:
        span = ligand.coords.max(axis=0) - ligand.coords.min(axis=0) + padding * 2
        size = tuple(np.clip(span, 15.0, 60.0).tolist())
        return center, size  # type: ignore[return-value]

    return center, (25.0, 25.0, 25.0)  # type: ignore[return-value]


def run_vina_docking(
    receptor_pdbqt: str,
    ligand_pdbqt: str,
    center: tuple[float, float, float],
    box_size: tuple[float, float, float],
    output_pdbqt: str,
    exhaustiveness: int = 8,
    n_poses: int = 10,
    cpu: int = 0,
) -> DockingResult:
    """
    Run AutoDock Vina docking via Python API or CLI.
    Returns a DockingResult with affinities.
    """
    label = os.path.basename(output_pdbqt).replace("_docked.pdbqt", "")
    result = DockingResult(
        structure_label=label,
        receptor_pdbqt=receptor_pdbqt,
        ligand_pdbqt=ligand_pdbqt,
        output_pdbqt=output_pdbqt,
        box_center=center,
        box_size=box_size,
        exhaustiveness=exhaustiveness,
    )

    # ---- Try Python API first ----------------------------------------------
    try:
        from vina import Vina

        v = Vina(sf_name="vina", cpu=cpu if cpu > 0 else 0)
        v.set_receptor(receptor_pdbqt)
        v.set_ligand_from_file(ligand_pdbqt)
        v.compute_vina_maps(center=list(center), box_size=list(box_size))

        v.dock(exhaustiveness=exhaustiveness, n_poses=n_poses)
        v.write_poses(output_pdbqt, n_poses=n_poses, overwrite=True)

        # Parse energies from output
        affinities = _parse_vina_pdbqt(output_pdbqt)
        if affinities:
            result.all_affinities = affinities
            result.best_affinity_kcal = affinities[0]
            result.n_poses = len(affinities)
            result.docking_succeeded = True
            return result

    except ImportError:
        pass  # Fall through to CLI
    except Exception as e:
        result.error_message = f"Python API error: {e}"

    # ---- Fallback: CLI vina ------------------------------------------------
    vina_bin = shutil.which("vina")
    if vina_bin:
        cmd = [
            vina_bin,
            "--receptor", receptor_pdbqt,
            "--ligand", ligand_pdbqt,
            "--center_x", f"{center[0]:.3f}",
            "--center_y", f"{center[1]:.3f}",
            "--center_z", f"{center[2]:.3f}",
            "--size_x", f"{box_size[0]:.1f}",
            "--size_y", f"{box_size[1]:.1f}",
            "--size_z", f"{box_size[2]:.1f}",
            "--exhaustiveness", str(exhaustiveness),
            "--num_modes", str(n_poses),
            "--out", output_pdbqt,
        ]
        if cpu > 0:
            cmd.extend(["--cpu", str(cpu)])

        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)

        if proc.returncode == 0 and os.path.isfile(output_pdbqt):
            affinities = _parse_vina_pdbqt(output_pdbqt)
            if affinities:
                result.all_affinities = affinities
                result.best_affinity_kcal = affinities[0]
                result.n_poses = len(affinities)
                result.docking_succeeded = True
                return result
        else:
            result.error_message = f"CLI error: {proc.stderr[:500]}"
    else:
        if not result.error_message:
            result.error_message = "Neither vina Python API nor CLI binary found"

    return result


def _parse_vina_pdbqt(pdbqt_path: str) -> list[float]:
    """
    Parse docked PDBQT output to extract binding affinities for each pose.
    Vina writes lines like: REMARK VINA RESULT:   -7.5      0.000      0.000
    """
    affinities: list[float] = []
    try:
        with open(pdbqt_path) as fh:
            for line in fh:
                if line.startswith("REMARK VINA RESULT:"):
                    parts = line.split()
                    if len(parts) >= 4:
                        try:
                            affinities.append(float(parts[3]))
                        except ValueError:
                            continue
    except FileNotFoundError:
        pass
    return affinities


def run_docking_analysis(
    wt_clean_pdb: str,
    mut_clean_pdb: str,
    wt_original_pdb: str,
    wt_binding_pocket: Pocket,
    mut_binding_pocket: Optional[Pocket],
    ligand: Optional[LigandInfo],
    work_dir: str,
    smiles: Optional[str] = None,
    exhaustiveness: int = 8,
    n_poses: int = 10,
) -> Optional[DockingComparison]:
    """
    Orchestrate AutoDock Vina docking of a ligand against both WT and MUT
    pockets.  Computes ΔΔG (difference in binding affinity).

    Parameters
    ----------
    wt_clean_pdb / mut_clean_pdb : str
        Cleaned PDB paths (protein only) for receptor preparation.
    wt_original_pdb : str
        Original WT PDB (needed for ligand extraction).
    wt_binding_pocket / mut_binding_pocket : Pocket
        Binding pockets from fpocket.
    ligand : LigandInfo or None
        Detected ligand from WT PDB.
    work_dir : str
        Output directory.
    smiles : str or None
        SMILES string for the drug (overrides PDB-extracted ligand).
    exhaustiveness : int
        Vina search exhaustiveness.
    n_poses : int
        Number of poses to generate.

    Returns
    -------
    DockingComparison or None.
    """
    dock_dir = os.path.join(work_dir, "docking")
    os.makedirs(dock_dir, exist_ok=True)

    comparison = DockingComparison()

    # ---- 1. Prepare ligand -------------------------------------------------
    if smiles:
        comparison.ligand_source = "SMILES"
        comparison.ligand_name = smiles[:40]
        lig_pdbqt = prepare_ligand_pdbqt(
            smiles, dock_dir, label="drug", source_type="smiles"
        )
    elif ligand is not None:
        comparison.ligand_source = "PDB"
        comparison.ligand_name = ligand.resname
        # Extract ligand to its own PDB file
        lig_pdb = _extract_ligand_pdb(wt_original_pdb, ligand, dock_dir)
        lig_pdbqt = prepare_ligand_pdbqt(
            lig_pdb, dock_dir, label=ligand.resname, source_type="pdb"
        )
    else:
        print("      ❌ No ligand available for docking")
        return None

    if lig_pdbqt is None:
        print("      ❌ Ligand preparation failed — skipping docking")
        return None

    # ---- 2. Prepare WT receptor --------------------------------------------
    wt_rec = prepare_receptor_pdbqt(wt_clean_pdb, dock_dir, label="WT")
    if wt_rec is None:
        print("      ❌ WT receptor preparation failed")
        return None

    # ---- 3. Dock against WT pocket -----------------------------------------
    wt_center, wt_size = configure_docking_box(wt_binding_pocket, ligand)
    wt_out = os.path.join(dock_dir, "WT_docked.pdbqt")
    print(f"      🔬 Docking against WT pocket (P{wt_binding_pocket.pocket_id})...")
    print(f"         Box center: ({wt_center[0]:.1f}, {wt_center[1]:.1f}, {wt_center[2]:.1f})")
    print(f"         Box size:   ({wt_size[0]:.1f}, {wt_size[1]:.1f}, {wt_size[2]:.1f})")
    print(f"         Exhaustiveness: {exhaustiveness}")

    wt_dock = run_vina_docking(
        wt_rec, lig_pdbqt, wt_center, wt_size, wt_out,
        exhaustiveness=exhaustiveness, n_poses=n_poses,
    )
    comparison.wt_result = wt_dock

    if wt_dock.docking_succeeded:
        print(f"      ✅ WT docking: best affinity = {wt_dock.best_affinity_kcal:.2f} kcal/mol "
              f"({wt_dock.n_poses} poses)")
    else:
        print(f"      ❌ WT docking failed: {wt_dock.error_message}")

    # ---- 4. Dock against MUT pocket (if it exists) -------------------------
    if mut_binding_pocket is not None:
        mut_rec = prepare_receptor_pdbqt(mut_clean_pdb, dock_dir, label="MUT")
        if mut_rec is not None:
            mut_center, mut_size = configure_docking_box(mut_binding_pocket, ligand)
            mut_out = os.path.join(dock_dir, "MUT_docked.pdbqt")
            print(f"      🔬 Docking against MUT pocket (P{mut_binding_pocket.pocket_id})...")
            print(f"         Box center: ({mut_center[0]:.1f}, {mut_center[1]:.1f}, {mut_center[2]:.1f})")
            print(f"         Box size:   ({mut_size[0]:.1f}, {mut_size[1]:.1f}, {mut_size[2]:.1f})")

            mut_dock = run_vina_docking(
                mut_rec, lig_pdbqt, mut_center, mut_size, mut_out,
                exhaustiveness=exhaustiveness, n_poses=n_poses,
            )
            comparison.mut_result = mut_dock

            if mut_dock.docking_succeeded:
                print(f"      ✅ MUT docking: best affinity = {mut_dock.best_affinity_kcal:.2f} kcal/mol "
                      f"({mut_dock.n_poses} poses)")
            else:
                print(f"      ❌ MUT docking failed: {mut_dock.error_message}")
        else:
            print("      ❌ MUT receptor preparation failed")
    else:
        print("      ⚠️  MUT binding pocket lost — no MUT docking possible")

    # ---- 5. Compute ΔΔG and classify resistance signal ---------------------
    if (comparison.wt_result and comparison.wt_result.docking_succeeded and
            comparison.mut_result and comparison.mut_result.docking_succeeded):
        wt_aff = comparison.wt_result.best_affinity_kcal
        mut_aff = comparison.mut_result.best_affinity_kcal
        comparison.delta_affinity_kcal = mut_aff - wt_aff  # positive = weaker MUT binding

        # Boltzmann fold-change: exp(ΔΔG / RT) at 298K, R=0.001987 kcal/(mol·K)
        rt = 0.001987 * 298.0  # ≈ 0.592 kcal/mol
        comparison.fold_change = np.exp(comparison.delta_affinity_kcal / rt)

        # Classify
        ddg = comparison.delta_affinity_kcal
        if ddg > 1.5:
            comparison.resistance_signal = "Strong"
        elif ddg > 0.5:
            comparison.resistance_signal = "Moderate"
        else:
            comparison.resistance_signal = "Neutral"

        print(f"\n      📊 ΔΔG (MUT − WT) = {ddg:+.2f} kcal/mol")
        print(f"         Fold-change in Kd: {comparison.fold_change:.1f}×")
        print(f"         Resistance signal: {comparison.resistance_signal}")

    elif comparison.wt_result and comparison.wt_result.docking_succeeded:
        if mut_binding_pocket is None:
            comparison.delta_affinity_kcal = float("nan")
            comparison.resistance_signal = "Strong"
            print(f"\n      ⚠️  Binding site lost → Strong resistance signal")

    return comparison


def plot_docking_results(
    docking: DockingComparison,
    save_dir: str,
) -> Optional[str]:
    """
    Visualize WT vs MUT docking results.
    - Bar chart of best affinities
    - Pose energy distributions
    - ΔΔG annotation
    """
    if docking.wt_result is None or not docking.wt_result.docking_succeeded:
        print("      ⚠️ No WT docking results to plot")
        return None

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"AutoDock Vina — Docking Analysis ({docking.ligand_name})",
                 fontsize=15, fontweight="bold")

    # ---- 1. Best affinity comparison bar chart -----------------------------
    ax1 = axes[0]
    labels = ["WT"]
    values = [docking.wt_result.best_affinity_kcal]
    colors = ["#3498db"]

    if docking.mut_result and docking.mut_result.docking_succeeded:
        labels.append("MUT")
        values.append(docking.mut_result.best_affinity_kcal)
        colors.append("#e74c3c")

    bars = ax1.bar(labels, values, color=colors, edgecolor="black", width=0.5)
    for bar, v in zip(bars, values):
        ax1.text(bar.get_x() + bar.get_width() / 2, v - 0.2,
                 f"{v:.2f}", ha="center", va="top", fontweight="bold", fontsize=12)
    ax1.set_ylabel("Binding Affinity (kcal/mol)")
    ax1.set_title("Best Pose Affinity", fontweight="bold")
    ax1.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax1.grid(axis="y", alpha=0.3)

    # ---- 2. All-pose energy distribution (box plot) -----------------------
    ax2 = axes[1]
    box_data = [docking.wt_result.all_affinities]
    box_labels = ["WT"]
    box_colors = ["#3498db"]
    if docking.mut_result and docking.mut_result.docking_succeeded:
        box_data.append(docking.mut_result.all_affinities)
        box_labels.append("MUT")
        box_colors.append("#e74c3c")

    bp = ax2.boxplot(box_data, tick_labels=box_labels, patch_artist=True, widths=0.4)
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax2.set_ylabel("Affinity (kcal/mol)")
    ax2.set_title("Pose Energy Distribution", fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    # ---- 3. ΔΔG summary panel ---------------------------------------------
    ax3 = axes[2]
    ax3.axis("off")

    summary_lines = [
        f"Ligand: {docking.ligand_name}",
        f"Source: {docking.ligand_source}",
        "",
        f"WT best affinity:  {docking.wt_result.best_affinity_kcal:+.2f} kcal/mol",
        f"WT poses:          {docking.wt_result.n_poses}",
    ]
    if docking.mut_result and docking.mut_result.docking_succeeded:
        summary_lines.extend([
            "",
            f"MUT best affinity: {docking.mut_result.best_affinity_kcal:+.2f} kcal/mol",
            f"MUT poses:         {docking.mut_result.n_poses}",
            "",
            f"ΔΔG (MUT − WT):    {docking.delta_affinity_kcal:+.2f} kcal/mol",
            f"Fold-change (Kd):  {docking.fold_change:.1f}×",
            "",
            f"Resistance signal: {docking.resistance_signal}",
        ])
    elif docking.mut_result is None:
        summary_lines.extend(["", "MUT: Binding site LOST", "",
                               "Resistance signal: Strong"])

    color_map = {"Neutral": "green", "Moderate": "orange", "Strong": "red"}
    border_color = color_map.get(docking.resistance_signal, "gray")

    summary_text = "\n".join(summary_lines)
    ax3.text(0.05, 0.95, summary_text, transform=ax3.transAxes,
             fontsize=12, verticalalignment="top", fontfamily="monospace",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow",
                       edgecolor=border_color, linewidth=2, alpha=0.9))
    ax3.set_title("Docking Summary", fontweight="bold")

    plt.tight_layout()
    path = os.path.join(save_dir, "docking_analysis.png")
    plt.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"      ✅ Docking plot saved: {os.path.basename(path)}")
    plt.show()
    plt.close("all")
    return path


# =============================================================================
# Visualization
# =============================================================================

def plot_comparison(
    wt_results: StructureResults,
    mut_results: StructureResults,
    matched: list[dict],
    wt_only: list[Pocket],
    mut_only: list[Pocket],
    stats: dict,
    save_dir: str,
):
    """Generate all comparison plots."""
    wt_pockets = wt_results.pockets
    mut_pockets = mut_results.pockets

    fig = plt.figure(figsize=(20, 22))
    gs = fig.add_gridspec(4, 3, hspace=0.35, wspace=0.3)

    # ---- 1. Pocket count bar chart ----------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    cats = ["Wild-Type", "Mutant"]
    counts = [len(wt_pockets), len(mut_pockets)]
    bars = ax1.bar(cats, counts, color=["#3498db", "#e74c3c"], alpha=0.8, edgecolor="black")
    for b, c in zip(bars, counts):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3,
                 str(c), ha="center", fontweight="bold", fontsize=12)
    ax1.set_ylabel("Pockets", fontweight="bold")
    ax1.set_title("Total Pockets Detected", fontweight="bold", fontsize=13)
    ax1.grid(axis="y", alpha=0.3)

    # ---- 2. Score violin + strip plot -------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    score_df = pd.DataFrame({
        "Score": [p.descriptors.score for p in wt_pockets] + [p.descriptors.score for p in mut_pockets],
        "Type": ["WT"] * len(wt_pockets) + ["MUT"] * len(mut_pockets),
    })
    sns.violinplot(x="Type", y="Score", data=score_df, ax=ax2, palette={"WT": "#3498db", "MUT": "#e74c3c"},
                   inner=None, alpha=0.4, cut=0)
    sns.stripplot(x="Type", y="Score", data=score_df, ax=ax2, palette={"WT": "#2980b9", "MUT": "#c0392b"},
                  size=6, jitter=0.15, alpha=0.8)
    ax2.set_title("Score Distribution", fontweight="bold", fontsize=13)
    ax2.grid(axis="y", alpha=0.3)
    # Annotate p-value if available
    if "score" in stats and "mann_whitney_p" in stats["score"]:
        p_val = stats["score"]["mann_whitney_p"]
        sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "n.s."
        ax2.set_xlabel(f"Mann-Whitney p = {p_val:.4f} ({sig})", fontsize=10)

    # ---- 3. Pocket categorisation pie -------------------------------------
    ax3 = fig.add_subplot(gs[0, 2])
    cat_labels = ["Shared", "Lost (WT)", "Gained (MUT)"]
    cat_counts = [len(matched), len(wt_only), len(mut_only)]
    cat_colors = ["#95a5a6", "#e74c3c", "#27ae60"]
    wedges, texts, autotexts = ax3.pie(
        cat_counts, labels=cat_labels, colors=cat_colors,
        autopct=lambda pct: f"{pct:.0f}%\n({int(round(pct/100*sum(cat_counts)))})" if pct > 0 else "",
        startangle=90, textprops={"fontsize": 11},
    )
    ax3.set_title("Pocket Categorisation", fontweight="bold", fontsize=13)

    # ---- 4. Similarity heatmap --------------------------------------------
    ax4 = fig.add_subplot(gs[1, :2])
    n_wt = min(len(wt_pockets), 15)
    n_mut = min(len(mut_pockets), 15)
    sim_mat = np.zeros((n_wt, n_mut))
    for i in range(n_wt):
        for j in range(n_mut):
            sim_mat[i, j] = pocket_similarity(wt_pockets[i], mut_pockets[j])["aggregate"]
    wt_labels = [f"WT-P{wt_pockets[i].pocket_id}" for i in range(n_wt)]
    mut_labels = [f"MUT-P{mut_pockets[j].pocket_id}" for j in range(n_mut)]
    sns.heatmap(sim_mat, ax=ax4, xticklabels=mut_labels, yticklabels=wt_labels,
                cmap="YlOrRd", vmin=0, vmax=1, annot=True, fmt=".2f",
                linewidths=0.5, cbar_kws={"label": "Similarity"})
    ax4.set_title("Pocket Similarity Matrix (top 15)", fontweight="bold", fontsize=13)
    ax4.set_xlabel("Mutant Pockets")
    ax4.set_ylabel("Wild-Type Pockets")

    # ---- 5. Druggability comparison (paired lollipop) ---------------------
    ax5 = fig.add_subplot(gs[1, 2])
    if matched:
        pair_ids = [f"P{p['wt'].pocket_id}<>P{p['mut'].pocket_id}" for p in matched]
        wt_drug = [p["wt"].descriptors.druggability for p in matched]
        mut_drug = [p["mut"].descriptors.druggability for p in matched]
        y_pos = np.arange(len(pair_ids))
        ax5.barh(y_pos - 0.15, wt_drug, height=0.3, color="#3498db", alpha=0.7, label="WT")
        ax5.barh(y_pos + 0.15, mut_drug, height=0.3, color="#e74c3c", alpha=0.7, label="MUT")
        ax5.set_yticks(y_pos)
        ax5.set_yticklabels(pair_ids, fontsize=9)
        ax5.set_xlabel("Druggability Score")
        ax5.legend(fontsize=9)
        ax5.set_title("Druggability: Matched Pairs", fontweight="bold", fontsize=13)
        ax5.grid(axis="x", alpha=0.3)
    else:
        ax5.text(0.5, 0.5, "No matched pairs", ha="center", va="center", fontsize=14)
        ax5.set_title("Druggability: Matched Pairs", fontweight="bold", fontsize=13)

    # ---- 6. Volcano-style delta-Score vs distance plot --------------------
    ax6 = fig.add_subplot(gs[2, 0])
    if matched:
        delta_scores = [p["mut"].descriptors.score - p["wt"].descriptors.score for p in matched]
        distances = [p["metrics"]["distance_A"] for p in matched]
        colours = ["#e74c3c" if abs(ds) > 0.1 else "#95a5a6" for ds in delta_scores]
        ax6.scatter(delta_scores, distances, c=colours, s=80, edgecolors="black", alpha=0.8)
        ax6.axvline(0, color="grey", linestyle="--", alpha=0.5)
        ax6.axvline(-0.1, color="red", linestyle=":", alpha=0.4)
        ax6.axvline(0.1, color="red", linestyle=":", alpha=0.4)
        ax6.set_xlabel("Delta Score (MUT - WT)", fontweight="bold")
        ax6.set_ylabel("Spatial Distance (A)", fontweight="bold")
        ax6.set_title("Score Change vs Displacement", fontweight="bold", fontsize=13)
        ax6.grid(alpha=0.3)
    else:
        ax6.text(0.5, 0.5, "No matched pairs", ha="center", va="center")
        ax6.set_title("Score Change vs Displacement", fontweight="bold", fontsize=13)

    # ---- 7. Volume comparison box ------------------------------------------
    ax7 = fig.add_subplot(gs[2, 1])
    vol_df = pd.DataFrame({
        "Volume": [p.descriptors.volume for p in wt_pockets] + [p.descriptors.volume for p in mut_pockets],
        "Type": ["WT"] * len(wt_pockets) + ["MUT"] * len(mut_pockets),
    })
    sns.boxplot(x="Type", y="Volume", data=vol_df, ax=ax7,
                palette={"WT": "#3498db", "MUT": "#e74c3c"}, width=0.5)
    ax7.set_ylabel("Volume (A^3)", fontweight="bold")
    ax7.set_title("Volume Distribution", fontweight="bold", fontsize=13)
    ax7.grid(axis="y", alpha=0.3)

    # ---- 8. Radar chart for top matched pair --------------------------------
    ax8 = fig.add_subplot(gs[2, 2], polar=True)
    if matched:
        top = matched[0]
        radar_labels = ["Score", "Druggab.", "Volume\n(norm)", "Hydrophob.", "Polarity", "SASA\n(norm)"]
        wt_d = top["wt"].descriptors
        mut_d = top["mut"].descriptors
        max_vol = max(wt_d.volume, mut_d.volume, 1)
        max_sasa = max(wt_d.total_sasa, mut_d.total_sasa, 1)
        wt_vals = [
            wt_d.score, wt_d.druggability, wt_d.volume / max_vol,
            (wt_d.hydrophobicity_score + 5) / 10,  # shift to 0-1
            wt_d.polarity_score / max(wt_d.polarity_score, mut_d.polarity_score, 1),
            wt_d.total_sasa / max_sasa,
        ]
        mut_vals = [
            mut_d.score, mut_d.druggability, mut_d.volume / max_vol,
            (mut_d.hydrophobicity_score + 5) / 10,
            mut_d.polarity_score / max(wt_d.polarity_score, mut_d.polarity_score, 1),
            mut_d.total_sasa / max_sasa,
        ]
        angles = np.linspace(0, 2 * np.pi, len(radar_labels), endpoint=False).tolist()
        wt_vals += wt_vals[:1]
        mut_vals += mut_vals[:1]
        angles += angles[:1]
        ax8.plot(angles, wt_vals, "o-", color="#3498db", linewidth=2, label="WT")
        ax8.fill(angles, wt_vals, alpha=0.15, color="#3498db")
        ax8.plot(angles, mut_vals, "o-", color="#e74c3c", linewidth=2, label="MUT")
        ax8.fill(angles, mut_vals, alpha=0.15, color="#e74c3c")
        ax8.set_xticks(angles[:-1])
        ax8.set_xticklabels(radar_labels, fontsize=9)
        ax8.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)
        ax8.set_title(f"Top Pair: WT-P{top['wt'].pocket_id} vs MUT-P{top['mut'].pocket_id}",
                      fontweight="bold", fontsize=12, pad=20)
    else:
        ax8.text(0, 0, "No matched pairs", ha="center", va="center")

    # ---- 9. Residue conservation bar chart ---------------------------------
    ax9 = fig.add_subplot(gs[3, 0])
    if matched:
        pair_labels = [f"P{p['wt'].pocket_id}<>P{p['mut'].pocket_id}" for p in matched[:10]]
        conserved = []
        lost = []
        gained = []
        for p in matched[:10]:
            # Use structure-aware alignment
            jac, n_cons, _, lost_s, gained_s = _aligned_residue_jaccard(p["wt"], p["mut"])
            conserved.append(n_cons)
            lost.append(len(lost_s))
            gained.append(len(gained_s))
        x = np.arange(len(pair_labels))
        ax9.bar(x, conserved, color="#95a5a6", label="Conserved")
        ax9.bar(x, lost, bottom=conserved, color="#e74c3c", label="Lost")
        ax9.bar(x, gained, bottom=[c + l for c, l in zip(conserved, lost)], color="#27ae60", label="Gained")
        ax9.set_xticks(x)
        ax9.set_xticklabels(pair_labels, rotation=45, ha="right", fontsize=9)
        ax9.set_ylabel("Residue Count")
        ax9.legend(fontsize=9)
        ax9.set_title("Residue Conservation per Pair", fontweight="bold", fontsize=13)
    else:
        ax9.text(0.5, 0.5, "No matched pairs", ha="center", va="center")
        ax9.set_title("Residue Conservation per Pair", fontweight="bold", fontsize=13)

    # ---- 10. Functional impact bar chart -----------------------------------
    ax10 = fig.add_subplot(gs[3, 1])
    if matched:
        impacts = [functional_impact_score(p) for p in matched]
        labels = [f"P{p['wt'].pocket_id}<>P{p['mut'].pocket_id}" for p in matched]
        impact_vals = [imp["impact"] for imp in impacts]
        colors_impact = ["#e74c3c" if v > 0.15 else "#f39c12" if v > 0.05 else "#27ae60" for v in impact_vals]
        bars = ax10.barh(range(len(labels)), impact_vals, color=colors_impact, edgecolor="black", alpha=0.8)
        ax10.set_yticks(range(len(labels)))
        ax10.set_yticklabels(labels, fontsize=9)
        ax10.set_xlabel("Impact Score")
        ax10.set_title("Functional Impact per Pair", fontweight="bold", fontsize=13)
        ax10.axvline(0.15, color="red", linestyle="--", alpha=0.5, label="High impact")
        ax10.axvline(0.05, color="orange", linestyle="--", alpha=0.5, label="Moderate")
        ax10.legend(fontsize=8)
        ax10.grid(axis="x", alpha=0.3)
    else:
        ax10.text(0.5, 0.5, "No matched pairs", ha="center", va="center")
        ax10.set_title("Functional Impact per Pair", fontweight="bold", fontsize=13)

    # ---- 11. SASA comparison scatter ---------------------------------------
    ax11 = fig.add_subplot(gs[3, 2])
    if matched:
        wt_sasa = [p["wt"].descriptors.total_sasa for p in matched]
        mut_sasa = [p["mut"].descriptors.total_sasa for p in matched]
        ax11.scatter(wt_sasa, mut_sasa, s=80, c="#8e44ad", edgecolors="black", alpha=0.7)
        lims = [0, max(max(wt_sasa, default=1), max(mut_sasa, default=1)) * 1.1]
        ax11.plot(lims, lims, "k--", alpha=0.3, label="y = x")
        ax11.set_xlabel("WT SASA (A^2)")
        ax11.set_ylabel("MUT SASA (A^2)")
        ax11.set_title("SASA: WT vs MUT", fontweight="bold", fontsize=13)
        ax11.legend(fontsize=9)
        ax11.grid(alpha=0.3)
    else:
        ax11.text(0.5, 0.5, "No matched pairs", ha="center", va="center")
        ax11.set_title("SASA: WT vs MUT", fontweight="bold", fontsize=13)

    plot_path = os.path.join(save_dir, "pocket_comparison_full.png")
    plt.savefig(plot_path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"\n   ✅ Plots saved: {plot_path}")
    plt.show()
    plt.close("all")
    return plot_path


# =============================================================================
# 3D Visualization
# =============================================================================

def visualize_3d(results: StructureResults, title: str, cartoon_color: str = "lightblue"):
    """Interactive 3D visualization with py3Dmol."""
    if not HAS_PY3DMOL:
        print("   ⚠️  py3Dmol not available — skipping 3D view")
        return

    with open(results.clean_pdb) as fh:
        pdb_str = fh.read()

    view = py3Dmol.view(width=900, height=550)
    view.addModel(pdb_str, "pdb")
    view.setStyle({"cartoon": {"color": cartoon_color, "opacity": 0.65}})

    for i, p in enumerate(results.pockets[:15]):
        c = p.center
        col = POCKET_COLORS[i % len(POCKET_COLORS)]
        d = p.descriptors

        # Sphere size scaled by pocket volume (clamped)
        radius = max(2.5, min(8.0, (d.volume / 200.0) ** 0.5 * 3))

        view.addSphere({
            "center": {"x": float(c[0]), "y": float(c[1]), "z": float(c[2])},
            "radius": radius,
            "color": col,
            "alpha": 0.45,
        })
        label_text = (
            f"P{p.pocket_id}\n"
            f"S={d.score:.2f} D={d.druggability:.2f}\n"
            f"V={d.volume:.0f} A^3"
        )
        view.addLabel(label_text, {
            "position": {"x": float(c[0]), "y": float(c[1] + 2), "z": float(c[2])},
            "backgroundColor": col,
            "fontSize": 10,
            "backgroundOpacity": 0.8,
        })

    view.setBackgroundColor("white")
    view.zoomTo()
    print(f"\n   🎨 {title}:")
    view.show()


# =============================================================================
# Export
# =============================================================================

def export_results(
    wt_results: StructureResults,
    mut_results: StructureResults,
    matched: list[dict],
    wt_only: list[Pocket],
    mut_only: list[Pocket],
    stats: dict,
    save_dir: str,
    resistance: Optional[ResistancePrediction] = None,
    docking: Optional[DockingComparison] = None,
):
    """Export all CSVs, summary report, resistance prediction, and docking results."""
    os.makedirs(save_dir, exist_ok=True)

    # ---- Matched pockets CSV ----------------------------------------------
    if matched:
        rows = []
        for pair in matched:
            wp: Pocket = pair["wt"]
            mp: Pocket = pair["mut"]
            met = pair["metrics"]
            imp = functional_impact_score(pair)
            rows.append({
                "WT_Pocket": wp.pocket_id,
                "MUT_Pocket": mp.pocket_id,
                "Similarity": f"{met['aggregate']:.4f}",
                "Distance_A": f"{met['distance_A']:.2f}",
                "Jaccard_Residue": f"{met['jaccard_residue']:.3f}",
                "N_Aligned_Residues": met.get('n_aligned_residues', 0),
                "Tanimoto_AA": f"{met['tanimoto_aa']:.3f}",
                "Volume_Overlap": f"{met['volume_overlap']:.3f}",
                "Descriptor_Sim": f"{met.get('descriptor_sim', 0.0):.3f}",
                "WT_Score": f"{wp.descriptors.score:.4f}",
                "MUT_Score": f"{mp.descriptors.score:.4f}",
                "Delta_Score": f"{imp['Δ_score']:+.4f}",
                "WT_Druggability": f"{wp.descriptors.druggability:.4f}",
                "MUT_Druggability": f"{mp.descriptors.druggability:.4f}",
                "Delta_Druggability": f"{imp['Δ_druggability']:+.4f}",
                "WT_Volume": f"{wp.descriptors.volume:.1f}",
                "MUT_Volume": f"{mp.descriptors.volume:.1f}",
                "Delta_Volume_pct": f"{imp['Δ_volume_%']:+.1f}",
                "WT_SASA": f"{wp.descriptors.total_sasa:.1f}",
                "MUT_SASA": f"{mp.descriptors.total_sasa:.1f}",
                "WT_Residues": wp.residue_count,
                "MUT_Residues": mp.residue_count,
                "Impact_Score": f"{imp['impact']:.4f}",
            })
        df = pd.DataFrame(rows)
        path = os.path.join(save_dir, "matched_pockets.csv")
        df.to_csv(path, index=False)
        print(f"   ✅ {path}")
        if IN_COLAB:
            display(HTML(f"<h3>🔄 Matched Pockets ({len(matched)})</h3>"))
            display(HTML(df.to_html(index=False, border=2)))

    # ---- Unique pockets CSVs -----------------------------------------------
    for label, pockets, tag in [
        ("🔴 Lost (WT-unique)", wt_only, "lost_pockets"),
        ("🟢 Gained (MUT-unique)", mut_only, "gained_pockets"),
    ]:
        if pockets:
            rows = []
            for p in sorted(pockets, key=lambda x: x.descriptors.score, reverse=True):
                d = p.descriptors
                rows.append({
                    "Pocket_ID": p.pocket_id,
                    "Score": f"{d.score:.4f}",
                    "Druggability": f"{d.druggability:.4f}",
                    "Volume": f"{d.volume:.1f}",
                    "SASA": f"{d.total_sasa:.1f}",
                    "N_Residues": p.residue_count,
                    "Hydrophobicity": f"{d.hydrophobicity_score:.2f}",
                    "Alpha_Spheres": d.n_alpha_spheres,
                })
            df = pd.DataFrame(rows)
            path = os.path.join(save_dir, f"{tag}.csv")
            df.to_csv(path, index=False)
            print(f"   ✅ {path}")
            if IN_COLAB:
                display(HTML(f"<h3>{label} ({len(pockets)})</h3>"))
                display(HTML(df.to_html(index=False, border=2)))

    # ---- Residue-level diff ------------------------------------------------
    if matched:
        rdf = residue_level_diff(matched)
        path = os.path.join(save_dir, "residue_diff.csv")
        rdf.to_csv(path, index=False)
        print(f"   ✅ {path}")
        if IN_COLAB:
            display(HTML("<h3>🧬 Residue-Level Differences</h3>"))
            display(HTML(rdf.to_html(index=False, border=2)))

    # ---- Statistical summary -----------------------------------------------
    if stats:
        stat_rows = []
        for metric, vals in stats.items():
            row = {"Metric": metric}
            row.update(vals)
            stat_rows.append(row)
        sdf = pd.DataFrame(stat_rows)
        path = os.path.join(save_dir, "statistical_tests.csv")
        sdf.to_csv(path, index=False)
        print(f"   ✅ {path}")
        if IN_COLAB:
            display(HTML("<h3>📊 Statistical Comparison</h3>"))
            display(HTML(sdf.round(4).to_html(index=False, border=2)))

    # ---- Text report -------------------------------------------------------
    report_path = os.path.join(save_dir, "comparison_report.txt")
    with open(report_path, "w") as f:
        f.write("=" * 80 + "\n")
        f.write("WILD-TYPE vs MUTANT POCKET COMPARISON REPORT\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Wild-Type:  {wt_results.name}\n")
        f.write(f"Mutant:     {mut_results.name}\n\n")
        f.write(f"Total WT pockets:    {wt_results.pocket_count}\n")
        f.write(f"Total MUT pockets:   {mut_results.pocket_count}\n")
        f.write(f"Matched pairs:       {len(matched)}\n")
        f.write(f"Lost in mutation:    {len(wt_only)}\n")
        f.write(f"Gained in mutation:  {len(mut_only)}\n\n")

        if matched:
            f.write("MATCHED POCKET PAIRS (by Hungarian optimal matching):\n")
            f.write("-" * 70 + "\n")
            for pair in matched:
                wp, mp = pair["wt"], pair["mut"]
                met = pair["metrics"]
                imp = functional_impact_score(pair)
                f.write(
                    f"  WT-P{wp.pocket_id:>2d} <-> MUT-P{mp.pocket_id:>2d}  "
                    f"sim={met['aggregate']:.3f}  dist={met['distance_A']:.1f}A  "
                    f"d_score={imp['Δ_score']:+.3f}  d_drug={imp['Δ_druggability']:+.3f}  "
                    f"impact={imp['impact']:.3f}\n"
                )
            f.write("\n")

        if wt_only:
            f.write(f"LOST POCKETS ({len(wt_only)}):\n")
            for p in wt_only:
                f.write(f"  P{p.pocket_id:>2d}  score={p.descriptors.score:.3f}  "
                        f"drug={p.descriptors.druggability:.3f}  vol={p.descriptors.volume:.0f}\n")
            f.write("\n")

        if mut_only:
            f.write(f"GAINED POCKETS ({len(mut_only)}):\n")
            for p in mut_only:
                f.write(f"  P{p.pocket_id:>2d}  score={p.descriptors.score:.3f}  "
                        f"drug={p.descriptors.druggability:.3f}  vol={p.descriptors.volume:.0f}\n")
            f.write("\n")

        if stats:
            f.write("STATISTICAL TESTS:\n")
            f.write("-" * 70 + "\n")
            for metric, vals in stats.items():
                f.write(f"  {metric}:\n")
                f.write(f"    WT mean={vals['wt_mean']:.4f} +/- {vals['wt_std']:.4f}\n")
                f.write(f"    MUT mean={vals['mut_mean']:.4f} +/- {vals['mut_std']:.4f}\n")
                if "mann_whitney_p" in vals:
                    f.write(f"    Mann-Whitney U={vals['mann_whitney_U']:.1f}  p={vals['mann_whitney_p']:.6f}\n")
                if "ks_p" in vals:
                    f.write(f"    KS stat={vals['ks_stat']:.4f}  p={vals['ks_p']:.6f}\n")
                f.write("\n")

        # ---- Resistance prediction section ---------------------------------
        if resistance is not None:
            f.write("\n" + "=" * 70 + "\n")
            f.write("DRUG RESISTANCE PREDICTION\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"  Drug:                {resistance.drug_name}\n")
            f.write(f"  WT Binding Pocket:   P{resistance.wt_binding_pocket_id}\n")
            if resistance.mut_binding_pocket_id is not None:
                f.write(f"  MUT Binding Pocket:  P{resistance.mut_binding_pocket_id}\n")
            else:
                f.write(f"  MUT Binding Pocket:  LOST\n")
            f.write(f"\n")
            f.write(f"  Resistance Score:    {resistance.resistance_score:.3f}\n")
            f.write(f"  Classification:      {resistance.resistance_class}\n")
            f.write(f"  Confidence:          {resistance.confidence}\n\n")
            f.write(f"  Binding site lost:          {resistance.binding_site_lost}\n")
            f.write(f"  Residue conservation:       {resistance.residue_conservation_pct:.1f}%\n")
            f.write(f"  Contact residues lost:      {resistance.n_contact_residues_lost}\n")
            f.write(f"  Contact residues gained:    {resistance.n_contact_residues_gained}\n\n")
            f.write(f"  Delta druggability:         {resistance.delta_druggability:+.4f}\n")
            f.write(f"  Delta volume:               {resistance.delta_volume_pct:+.1f}%\n")
            f.write(f"  Delta score:                {resistance.delta_score:+.4f}\n")
            f.write(f"  Delta hydrophobicity:       {resistance.delta_hydrophobicity:+.4f}\n")
            f.write(f"  Delta SASA:                 {resistance.delta_sasa_pct:+.1f}%\n\n")
            f.write(f"  WT contact score:           {resistance.wt_contact_score:.2f}\n")
            f.write(f"  MUT contact score:          {resistance.mut_contact_score:.2f}\n")
            f.write(f"  Contact score ratio:        {resistance.contact_score_ratio:.3f}\n")
            f.write(f"  Steric clashes:             {resistance.n_steric_clashes}\n")
            f.write(f"  Shape complementarity:      {resistance.shape_complementarity:.3f}\n\n")
            f.write(f"  Mechanisms:\n")
            for mech in resistance.mechanisms:
                f.write(f"    - {mech}\n")
            f.write("\n")

        # ---- Docking results section ---------------------------------------
        if docking is not None:
            f.write("\n" + "=" * 70 + "\n")
            f.write("AUTODOCK VINA DOCKING ANALYSIS\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"  Ligand:              {docking.ligand_name}\n")
            f.write(f"  Source:              {docking.ligand_source}\n\n")
            if docking.wt_result and docking.wt_result.docking_succeeded:
                f.write(f"  WT best affinity:    {docking.wt_result.best_affinity_kcal:+.2f} kcal/mol\n")
                f.write(f"  WT poses:            {docking.wt_result.n_poses}\n")
                f.write(f"  WT box center:       ({docking.wt_result.box_center[0]:.1f}, "
                        f"{docking.wt_result.box_center[1]:.1f}, {docking.wt_result.box_center[2]:.1f})\n")
                f.write(f"  WT exhaustiveness:   {docking.wt_result.exhaustiveness}\n\n")
            if docking.mut_result and docking.mut_result.docking_succeeded:
                f.write(f"  MUT best affinity:   {docking.mut_result.best_affinity_kcal:+.2f} kcal/mol\n")
                f.write(f"  MUT poses:           {docking.mut_result.n_poses}\n")
                f.write(f"  MUT box center:      ({docking.mut_result.box_center[0]:.1f}, "
                        f"{docking.mut_result.box_center[1]:.1f}, {docking.mut_result.box_center[2]:.1f})\n")
                f.write(f"  MUT exhaustiveness:  {docking.mut_result.exhaustiveness}\n\n")
            elif docking.mut_result is None:
                f.write(f"  MUT:                 Binding site LOST (no docking possible)\n\n")
            f.write(f"  ΔΔG (MUT − WT):      {docking.delta_affinity_kcal:+.2f} kcal/mol\n")
            f.write(f"  Fold-change (Kd):    {docking.fold_change:.1f}×\n")
            f.write(f"  Resistance signal:   {docking.resistance_signal}\n\n")

    print(f"   ✅ {report_path}")

    # ---- Resistance CSV ----------------------------------------------------
    if resistance is not None:
        res_row = {
            "Drug": resistance.drug_name,
            "WT_Pocket": resistance.wt_binding_pocket_id,
            "MUT_Pocket": resistance.mut_binding_pocket_id or "LOST",
            "Resistance_Score": f"{resistance.resistance_score:.4f}",
            "Classification": resistance.resistance_class,
            "Confidence": resistance.confidence,
            "Binding_Site_Lost": resistance.binding_site_lost,
            "Residue_Conservation_%": f"{resistance.residue_conservation_pct:.1f}",
            "Residues_Lost": resistance.n_contact_residues_lost,
            "Residues_Gained": resistance.n_contact_residues_gained,
            "Delta_Druggability": f"{resistance.delta_druggability:+.4f}",
            "Delta_Volume_%": f"{resistance.delta_volume_pct:+.1f}",
            "Delta_Score": f"{resistance.delta_score:+.4f}",
            "WT_Contact_Score": f"{resistance.wt_contact_score:.2f}",
            "MUT_Contact_Score": f"{resistance.mut_contact_score:.2f}",
            "Contact_Ratio": f"{resistance.contact_score_ratio:.3f}",
            "Steric_Clashes": resistance.n_steric_clashes,
            "Shape_Complementarity": f"{resistance.shape_complementarity:.3f}",
            "Mechanisms": "; ".join(resistance.mechanisms),
        }
        rdf = pd.DataFrame([res_row])
        rpath = os.path.join(save_dir, "drug_resistance_prediction.csv")
        rdf.to_csv(rpath, index=False)
        print(f"   ✅ {rpath}")
        if IN_COLAB:
            display(HTML("<h3>💊 Drug Resistance Prediction</h3>"))
            display(HTML(rdf.to_html(index=False, border=2)))

    # ---- Docking results CSV -----------------------------------------------
    if docking is not None:
        dock_row: dict = {
            "Ligand": docking.ligand_name,
            "Ligand_Source": docking.ligand_source,
        }
        if docking.wt_result and docking.wt_result.docking_succeeded:
            dock_row["WT_Best_Affinity_kcal"] = f"{docking.wt_result.best_affinity_kcal:.2f}"
            dock_row["WT_Poses"] = docking.wt_result.n_poses
            dock_row["WT_All_Affinities"] = ";".join(
                f"{a:.2f}" for a in docking.wt_result.all_affinities
            )
        else:
            dock_row["WT_Best_Affinity_kcal"] = "N/A"
        if docking.mut_result and docking.mut_result.docking_succeeded:
            dock_row["MUT_Best_Affinity_kcal"] = f"{docking.mut_result.best_affinity_kcal:.2f}"
            dock_row["MUT_Poses"] = docking.mut_result.n_poses
            dock_row["MUT_All_Affinities"] = ";".join(
                f"{a:.2f}" for a in docking.mut_result.all_affinities
            )
        else:
            dock_row["MUT_Best_Affinity_kcal"] = "LOST" if docking.mut_result is None else "FAILED"
        dock_row["DDG_kcal"] = (f"{docking.delta_affinity_kcal:+.2f}"
                                if not np.isnan(docking.delta_affinity_kcal) else "N/A")
        dock_row["Fold_Change_Kd"] = f"{docking.fold_change:.1f}"
        dock_row["Resistance_Signal"] = docking.resistance_signal

        ddf = pd.DataFrame([dock_row])
        dpath = os.path.join(save_dir, "docking_results.csv")
        ddf.to_csv(dpath, index=False)
        print(f"   ✅ {dpath}")
        if IN_COLAB:
            display(HTML("<h3>🧪 AutoDock Vina Docking Results</h3>"))
            display(HTML(ddf.to_html(index=False, border=2)))

    return report_path


# =============================================================================
# Biological interpretation
# =============================================================================

def interpret(
    wt_results: StructureResults,
    mut_results: StructureResults,
    matched: list[dict],
    wt_only: list[Pocket],
    mut_only: list[Pocket],
    stats: dict,
    resistance: Optional[ResistancePrediction] = None,
    docking: Optional[DockingComparison] = None,
):
    """Print biological interpretation of results."""
    print("\n" + "=" * 80)
    print("🧬 BIOLOGICAL INTERPRETATION")
    print("=" * 80)

    n_wt = wt_results.pocket_count
    n_mut = mut_results.pocket_count
    delta_n = n_mut - n_wt

    # 1. Overall pocket landscape change
    print(f"\n📊 POCKET LANDSCAPE:")
    print(f"   WT: {n_wt} pockets  |  MUT: {n_mut} pockets  (delta = {delta_n:+d})")
    if abs(delta_n) > max(n_wt, n_mut) * 0.3:
        print(f"   🔴 MAJOR structural reorganisation detected")
    elif abs(delta_n) > 2:
        print(f"   🟡 Moderate pocket count change")
    else:
        print(f"   🟢 Pocket landscape largely conserved")

    # 2. Loss-of-function signals
    high_score_lost = [p for p in wt_only if p.descriptors.score > 0.3]
    druggable_lost = [p for p in wt_only if p.descriptors.druggability > 0.5]
    if wt_only:
        print(f"\n⚠️  POCKETS LOST: {len(wt_only)}")
        if high_score_lost:
            print(f"   🔴 {len(high_score_lost)} had score > 0.3 -> potential LOSS-OF-FUNCTION")
        if druggable_lost:
            print(f"   💊 {len(druggable_lost)} were druggable -> reduced drug-binding capacity")

    # 3. Gain-of-function signals
    high_score_gained = [p for p in mut_only if p.descriptors.score > 0.3]
    druggable_gained = [p for p in mut_only if p.descriptors.druggability > 0.5]
    if mut_only:
        print(f"\n🆕 POCKETS GAINED: {len(mut_only)}")
        if high_score_gained:
            print(f"   🟢 {len(high_score_gained)} have score > 0.3 -> potential GAIN-OF-FUNCTION")
            print(f"      -> Possible neomorphic activity or novel substrate binding")
        if druggable_gained:
            print(f"   💊 {len(druggable_gained)} are druggable -> new therapeutic targets")

    # 4. Matched pair analysis
    high_impact = []
    if matched:
        print(f"\n🔄 CONSERVED POCKETS: {len(matched)} pairs")
        impacts = [functional_impact_score(p) for p in matched]
        high_impact = [(m, imp) for m, imp in zip(matched, impacts) if imp["impact"] > 0.15]

        if high_impact:
            print(f"   ⚠️  {len(high_impact)} pairs show HIGH functional impact:")
            for pair, imp in high_impact:
                wp, mp = pair["wt"], pair["mut"]
                print(f"      WT-P{wp.pocket_id} <-> MUT-P{mp.pocket_id}: "
                      f"impact={imp['impact']:.3f}  "
                      f"d_score={imp['Δ_score']:+.3f}  "
                      f"d_drug={imp['Δ_druggability']:+.3f}  "
                      f"d_vol={imp['Δ_volume_%']:+.1f}%")

        # Average binding affinity shift
        avg_delta_score = np.mean([imp["Δ_score"] for imp in impacts])
        if abs(avg_delta_score) > 0.05:
            direction = "INCREASED" if avg_delta_score > 0 else "DECREASED"
            print(f"\n   📈 Mean score shift: {avg_delta_score:+.4f} -> binding potential {direction}")

    # 5. Statistical significance
    if stats:
        print(f"\n📐 STATISTICAL SIGNIFICANCE:")
        for metric, vals in stats.items():
            if "mann_whitney_p" in vals:
                p_val = vals["mann_whitney_p"]
                p_bh = vals.get("mann_whitney_p_BH", p_val)
                sig_raw = "✅ SIGNIFICANT" if p_val < 0.05 else "❌ not significant"
                sig_bh = "✅ SIGNIFICANT" if p_bh < 0.05 else "❌ after BH correction"
                cd_str = ""
                if "cliffs_delta" in vals:
                    cd_str = f"  Cliff's d={vals['cliffs_delta']:+.3f} ({vals['cliffs_delta_magnitude']})"
                print(f"   {metric}: p = {p_val:.4f} ({sig_raw})  "
                      f"BH adj = {p_bh:.4f} ({sig_bh}){cd_str}")

    # 6. Recommendations
    print(f"\n💡 RECOMMENDATIONS:")
    if len(wt_only) > len(mut_only):
        print("   1. Prioritise LOST pockets for functional rescue screening")
        print("   2. Test for reduced enzymatic activity / substrate binding")
        print("   3. Consider compensatory mutations or allosteric modulators")
    elif len(mut_only) > len(wt_only):
        print("   1. Screen NEW pockets for off-target drug interactions")
        print("   2. Investigate neomorphic substrate binding (e.g. IDH mutations)")
        print("   3. Use molecular docking on gained pockets for lead discovery")
    else:
        print("   1. Focus on matched pairs with high impact scores")
        print("   2. Validate binding affinity changes with SPR / ITC")

    if high_impact:
        print("   4. Perform MD simulations on high-impact pairs to assess dynamics")
        print("   5. Use FEP/TI calculations for precise ddG estimation")

    print(f"\n   General:")
    print("   • Cross-reference with ClinVar / COSMIC for clinical relevance")
    print("   • Map to known functional domains (UniProt / InterPro)")
    print("   • Validate key findings with mutagenesis + binding assays")

    # 7. Drug resistance prediction
    if resistance is not None:
        print(f"\n" + "─" * 80)
        print("💊 DRUG RESISTANCE PREDICTION")
        print("─" * 80)

        # Colour-coded verdict
        rc = resistance.resistance_class
        emoji = (
            "🟢" if rc == "Sensitive" else
            "🟡" if rc == "Moderate Risk" else
            "🔴" if rc == "Resistant" else "⛔"
        )
        print(f"\n   {emoji}  VERDICT: {rc.upper()}")
        print(f"       Resistance score : {resistance.resistance_score:.3f}  "
              f"(confidence: {resistance.confidence})")
        print(f"       Drug             : {resistance.drug_name}")
        print(f"       WT pocket        : P{resistance.wt_binding_pocket_id}")
        if resistance.binding_site_lost:
            print(f"       MUT pocket       : ❌ ABOLISHED")
        else:
            print(f"       MUT pocket       : P{resistance.mut_binding_pocket_id}")

        print(f"\n   Mechanisms:")
        for i, m in enumerate(resistance.mechanisms, 1):
            print(f"      {i}. {m}")

        if not resistance.binding_site_lost:
            print(f"\n   Binding-site metrics:")
            print(f"      Residue conservation  : {resistance.residue_conservation_pct:.0f}%")
            print(f"      WT contact score      : {resistance.wt_contact_score:.1f}")
            print(f"      MUT contact score     : {resistance.mut_contact_score:.1f}  "
                  f"({resistance.contact_score_ratio:.0%} of WT)")
            print(f"      Steric clashes        : {resistance.n_steric_clashes}")
            print(f"      Shape complementarity : {resistance.shape_complementarity:.2f}")

        # Therapeutic recommendations
        print(f"\n   💡 Therapeutic implications:")
        if rc in ("Highly Resistant", "Resistant"):
            print("      1. Current drug likely INEFFECTIVE against this mutant")
            print("      2. Screen alternative compounds against mutant pocket")
            print("      3. Consider combination therapy or allosteric inhibitors")
            print("      4. Validate with cell-based resistance assays (IC₅₀ shift)")
            if resistance.binding_site_lost:
                print("      5. Binding site abolished — explore entirely new pockets")
            elif resistance.n_steric_clashes > 0:
                print("      5. Steric clashes detected — try smaller / flexible analogs")
        elif rc == "Moderate Risk":
            print("      1. Drug binding may be weakened but not abolished")
            print("      2. Determine dose–response shift with binding assays")
            print("      3. Monitor for clinical resistance emergence")
            print("      4. Structural optimisation of drug may restore potency")
        else:
            print("      1. Drug binding pocket well conserved — drug likely effective")
            print("      2. Confirm with binding affinity measurement (SPR / ITC)")
            print("      3. No structural basis for resistance predicted")

    # ---- 5. Docking-based interpretation -----------------------------------
    if docking is not None:
        print(f"\n🧪 DOCKING-BASED ASSESSMENT (AutoDock Vina):")
        if docking.wt_result and docking.wt_result.docking_succeeded:
            print(f"   WT best affinity:  {docking.wt_result.best_affinity_kcal:+.2f} kcal/mol")
        if docking.mut_result and docking.mut_result.docking_succeeded:
            print(f"   MUT best affinity: {docking.mut_result.best_affinity_kcal:+.2f} kcal/mol")
            print(f"   ΔΔG (MUT − WT):   {docking.delta_affinity_kcal:+.2f} kcal/mol")
            print(f"   Fold-change (Kd): {docking.fold_change:.1f}×")
        elif docking.mut_result is None:
            print(f"   MUT: Binding site LOST — drug cannot dock")

        print(f"   Resistance signal: {docking.resistance_signal}")

        if docking.resistance_signal == "Strong":
            print(f"\n   🔴 Docking confirms STRONG resistance:")
            if not np.isnan(docking.delta_affinity_kcal) and docking.delta_affinity_kcal > 0:
                print(f"      ΔΔG of {docking.delta_affinity_kcal:+.2f} kcal/mol ≈ "
                      f"{docking.fold_change:.0f}-fold weaker binding")
                print(f"      Expect >10-fold IC₅₀ shift in cell-based assays")
            else:
                print(f"      Binding pocket abolished in mutant structure")
            print(f"      Drug is likely clinically ineffective against this mutant")
        elif docking.resistance_signal == "Moderate":
            print(f"\n   🟡 Docking suggests MODERATE resistance risk:")
            print(f"      ΔΔG of {docking.delta_affinity_kcal:+.2f} kcal/mol ≈ "
                  f"{docking.fold_change:.1f}-fold weaker binding")
            print(f"      May manifest as partial resistance or dose-dependent effect")
            print(f"      Consider structural optimisation to recover lost contacts")
        else:
            print(f"\n   🟢 Docking suggests drug binding is MAINTAINED:")
            print(f"      Affinity difference within tolerance (< 0.5 kcal/mol)")
            print(f"      Mutation does not substantially affect drug binding by docking")

        # Integration with pocket-based resistance score
        if resistance is not None:
            print(f"\n   📋 INTEGRATED ASSESSMENT:")
            pocket_resistant = resistance.resistance_class in ("Resistant", "Highly Resistant")
            dock_resistant = docking.resistance_signal in ("Strong", "Moderate")
            if pocket_resistant and dock_resistant:
                print(f"      ⛔ CONCORDANT: Both pocket analysis AND docking predict resistance")
                print(f"         High confidence in resistance prediction")
            elif pocket_resistant and not dock_resistant:
                print(f"      ⚠️  DISCORDANT: Pocket analysis predicts resistance but docking does not")
                print(f"         Possible compensatory binding mode — validate experimentally")
            elif not pocket_resistant and dock_resistant:
                print(f"      ⚠️  DISCORDANT: Docking predicts resistance but pocket analysis does not")
                print(f"         Subtle conformational changes may disrupt drug access")
            else:
                print(f"      ✅ CONCORDANT: Both analyses predict drug remains effective")


# =============================================================================
# Main pipeline
# =============================================================================

def main():
    print("=" * 80)
    print("🧬 WILD-TYPE vs MUTANT POCKET COMPARISON — REFERENCE-LIGAND PIPELINE")
    print("=" * 80)

    # ---- Argument parsing / file upload ------------------------------------
    if not IN_COLAB:
        parser = argparse.ArgumentParser(
            description="PODCAST: Pocket-Oriented Drug-resistance Computational Analysis and Structural Tool"
        )
        parser.add_argument("--wt", required=True, help="Wild-type PDB file")
        parser.add_argument("--mut", required=True, help="Mutant PDB file")
        parser.add_argument("--ref", default=None,
                            help="Optional reference PDB with co-crystallized ligand "
                                 "(defaults to --wt if omitted)")
        parser.add_argument("--outdir", default="pocket_results", help="Output directory")
        parser.add_argument("--threshold", type=float, default=SIMILARITY_THRESHOLD,
                            help="Similarity threshold for matching")
        parser.add_argument("--drug", default=None,
                            help="Drug residue name in PDB (e.g. IRE for gefitinib, STI for imatinib). "
                                 "Auto-detected from HETATM if omitted.")
        parser.add_argument("--binding-residues", default=None,
                            help="Comma-separated known binding-site residue IDs "
                                 "(e.g. A:271,A:315,A:381). Optional.")
        parser.add_argument("--smiles", default=None,
                            help="SMILES string for drug molecule (for docking). "
                                 "Overrides PDB-extracted ligand.")
        parser.add_argument("--exhaustiveness", type=int, default=8,
                            help="Vina docking exhaustiveness (default: 8). "
                                 "Higher = slower but more accurate.")
        parser.add_argument("--no-docking", action="store_true",
                            help="Skip AutoDock Vina docking analysis.")
        parser.add_argument("--all-plots", action="store_true",
                            help="Also generate pocket_comparison_full.png, sankey_pocket_fate.png, "
                                 "and enhanced_dashboard.png.")
        args = parser.parse_args()
        wt_file = args.wt
        mut_file = args.mut
        ref_file = args.ref if args.ref else wt_file
        work_dir = os.path.abspath(args.outdir)
        threshold = args.threshold
        drug_name = args.drug
        binding_res_arg = args.binding_residues
        smiles_arg = args.smiles
        exhaustiveness = args.exhaustiveness
        skip_docking = args.no_docking
        all_plots = args.all_plots
    else:
        print("\n📤 Upload WILD-TYPE PDB:")
        uploaded_wt = colab_files.upload()
        if not uploaded_wt:
            raise ValueError("❌ No wild-type file uploaded")
        wt_file = list(uploaded_wt.keys())[0]

        print("\n📤 Upload MUTANT PDB:")
        uploaded_mut = colab_files.upload()
        if not uploaded_mut:
            raise ValueError("❌ No mutant file uploaded")
        mut_file = list(uploaded_mut.keys())[0]

        print("\n📤 Upload REFERENCE PDB with co-crystallized ligand (or Cancel to use Wild-Type PDB):")
        uploaded_ref = colab_files.upload()
        if uploaded_ref:
            ref_file = list(uploaded_ref.keys())[0]
        else:
            print("   ℹ️  Using Wild-Type PDB as reference for ligand extraction.")
            ref_file = wt_file

        work_dir = "/content/pocket_comparison"
        threshold = SIMILARITY_THRESHOLD
        drug_name = None
        binding_res_arg = None
        smiles_arg = None
        exhaustiveness = 8
        skip_docking = False
        all_plots = False

        # Optional: ask user for drug SMILES for docking
        try:
            smiles_input = input("\n💊 Enter drug SMILES for docking (or press Enter to skip): ").strip()
            if smiles_input:
                smiles_arg = smiles_input
                print(f"   Using SMILES: {smiles_arg}")
        except (EOFError, KeyboardInterrupt):
            pass

    os.makedirs(work_dir, exist_ok=True)
    wt_name = _sanitize_name(Path(wt_file).stem)
    mut_name = _sanitize_name(Path(mut_file).stem)

    # Ensure the two names are distinct
    if wt_name == mut_name:
        wt_name += "_wt"
        mut_name += "_mut"

    print(f"\n   Wild-type:  {wt_file}")
    print(f"   Mutant:     {mut_file}")
    print(f"   Reference:  {ref_file}")
    print(f"   Output:    {work_dir}")

    # ---- Section 0: Dependencies -------------------------------------------
    print("\n" + "=" * 80)
    print("SECTION 0: DEPENDENCIES")
    print("=" * 80)

    has_fpocket = install_fpocket()
    if not has_fpocket:
        print("❌ fpocket unavailable — cannot proceed")
        return

    # Check scipy
    try:
        from scipy.optimize import linear_sum_assignment  # noqa: F401
        from scipy.stats import mannwhitneyu  # noqa: F401
        print("   ✅ scipy available")
    except ImportError:
        print("   ⚠️  Installing scipy...")
        subprocess.run([sys.executable, "-m", "pip", "install", "scipy", "-q"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("   ✅ scipy installed")

    # ---- Section 1: Pocket detection ----------------------------------------
    print("\n" + "=" * 80)
    print("SECTION 1: POCKET DETECTION")
    print("=" * 80)

    wt_results = run_fpocket(wt_file, wt_name, work_dir)
    mut_results = run_fpocket(mut_file, mut_name, work_dir)

    if not wt_results or not mut_results:
        print("\n❌ Pocket detection failed.")
        print("   Troubleshooting:")
        print("   • Ensure PDB files contain valid ATOM records")
        print("   • Check for unusual residue names or missing chains")
        print("   • Try removing HETATM/water records manually")
        return

    # ---- Section 2: Matching & comparison -----------------------------------
    print("\n" + "=" * 80)
    print("SECTION 2: OPTIMAL POCKET MATCHING (Hungarian Algorithm)")
    print("=" * 80)

    matched, wt_only, mut_only = optimal_matching(
        wt_results.pockets, mut_results.pockets, threshold
    )

    print(f"\n   📊 Results:")
    print(f"      Matched pairs:    {len(matched)}")
    print(f"      Lost (WT-only):   {len(wt_only)}")
    print(f"      Gained (MUT-only):{len(mut_only)}")

    if matched:
        print(f"\n   Top matched pairs:")
        for pair in matched[:5]:
            m = pair["metrics"]
            print(f"      WT-P{pair['wt'].pocket_id:>2d} <-> MUT-P{pair['mut'].pocket_id:>2d}  "
                  f"sim={m['aggregate']:.3f}  dist={m['distance_A']:.1f}A  "
                  f"J_res={m['jaccard_residue']:.3f}")

    # ---- Section 2.5: Drug-binding site identification & Resistance --------
    print("\n" + "=" * 80)
    print("SECTION 2.5: DRUG RESISTANCE PREDICTION (Reference-Based)")
    print("=" * 80)

    resistance_prediction: Optional[ResistancePrediction] = None
    wt_binding_pocket: Optional[Pocket] = None
    detected_ligand: Optional[LigandInfo] = None

    # Parse user-supplied binding residues
    known_binding_residues: Optional[set[str]] = None
    if binding_res_arg:
        known_binding_residues = {r.strip() for r in binding_res_arg.split(",") if r.strip()}
        print(f"   📌 User-supplied binding residues: {known_binding_residues}")

    # Step 1: Extract ligands from the reference PDB
    # NOTE: reference PDB must be in the same coordinate frame as WT/MUT
    ligands = extract_ligands(ref_file, drug_name=drug_name)

    if ligands:
        detected_ligand = ligands[0]  # largest drug-like molecule
        print(f"   🔬 Detected ligand: {detected_ligand.resname} "
              f"(chain {detected_ligand.chain}, {detected_ligand.n_atoms} heavy atoms)")
        if len(ligands) > 1:
            others = ", ".join(l.resname for l in ligands[1:])
            print(f"      Other ligands found: {others}")

        # If no user-supplied binding residues, derive them from ligand contacts
        if known_binding_residues is None:
            known_binding_residues = extract_binding_residues_from_pdb(
                ref_file, detected_ligand, cutoff=CONTACT_CUTOFF
            )
            print(f"   📌 Auto-detected {len(known_binding_residues)} binding-site "
                  f"residues from ligand contacts")

        # Step 2: Identify which WT pocket is the drug-binding site
        wt_binding_pocket, wt_bind_details = identify_drug_binding_pocket(
            wt_results.pockets, detected_ligand,
            binding_residues=known_binding_residues,
        )

        if wt_binding_pocket:
            print(f"   ✅ Drug-binding pocket identified: WT-P{wt_binding_pocket.pocket_id}")
            print(f"      Contact fraction : {wt_bind_details['contact_fraction']:.2f}")
            print(f"      Center distance  : {wt_bind_details['center_distance_A']:.1f} Å")
            if known_binding_residues:
                print(f"      Residue overlap  : {wt_bind_details['residue_overlap']:.2f}")

            # Step 3: Find the mutant counterpart
            mut_binding_pocket = find_mut_counterpart(
                wt_binding_pocket, matched, mut_results.pockets, detected_ligand
            )

            if mut_binding_pocket:
                print(f"   ✅ Mutant counterpart: MUT-P{mut_binding_pocket.pocket_id}")
            else:
                print(f"   ❌ Drug-binding pocket LOST in mutant!")

            # Step 4: Predict resistance
            resistance_prediction = predict_drug_resistance(
                wt_pocket=wt_binding_pocket,
                mut_pocket=mut_binding_pocket,
                ligand=detected_ligand,
                wt_binding_details=wt_bind_details,
            )

            # Print summary
            rc = resistance_prediction.resistance_class
            rs = resistance_prediction.resistance_score
            emoji = (
                "🟢" if rc == "Sensitive" else
                "🟡" if rc == "Moderate Risk" else
                "🔴" if rc == "Resistant" else "⛔"
            )
            print(f"\n   {emoji}  PREDICTION: {rc}  (score = {rs:.3f}, "
                  f"confidence = {resistance_prediction.confidence})")
            print(f"   Mechanisms:")
            for m in resistance_prediction.mechanisms:
                print(f"      • {m}")
        else:
            print(f"   ⚠️  Could not map ligand to any fpocket pocket")
            print(f"      (ligand may sit outside detected cavities)")
    else:
        if drug_name:
            print(f"   ⚠️  No HETATM records found for drug '{drug_name}' in reference PDB")
        else:
            print(f"   ℹ️  No drug-like ligands detected in reference PDB")
        print(f"      → Skipping resistance prediction")
        print(f"      → To force: re-run with --drug <RESNAME> or provide "
              f"--binding-residues")

        # Fallback: if user gave binding residues but no ligand, try pocket-matching approach
        if known_binding_residues and len(known_binding_residues) >= 3:
            print(f"\n   🔄 Attempting pocket identification from binding residues alone...")
            best_pocket = None
            best_overlap = 0.0
            for pocket in wt_results.pockets:
                overlap = len(pocket.residue_ids & known_binding_residues) / max(
                    len(known_binding_residues), 1
                )
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_pocket = pocket
            if best_pocket and best_overlap > 0.3:
                wt_binding_pocket = best_pocket
                print(f"   ✅ Binding pocket (residue-based): WT-P{best_pocket.pocket_id} "
                      f"(overlap = {best_overlap:.2f})")
                # Find mutant counterpart from matched pairs
                mut_bp = None
                for pair in matched:
                    if pair["wt"].pocket_id == best_pocket.pocket_id:
                        mut_bp = pair["mut"]
                        break
                print(f"      Mutant counterpart: "
                      f"{'MUT-P' + str(mut_bp.pocket_id) if mut_bp else 'LOST'}")
            else:
                print(f"   ⚠️  No pocket matched the supplied binding residues")

    # ---- Section 8: AutoDock Vina Docking Analysis -------------------------
    print("\n" + "=" * 80)
    print("SECTION 8: AUTODOCK VINA DOCKING ANALYSIS")
    print("=" * 80)

    docking_comparison: Optional[DockingComparison] = None

    if skip_docking:
        print("   ⏭ Docking skipped (--no-docking flag)")
    elif wt_binding_pocket is None and smiles_arg is None:
        print("   ⏭ Skipping docking: no binding pocket identified and no SMILES provided")
    else:
        # Install docking tools
        has_vina = install_docking_tools()

        if has_vina:
            # Determine which MUT pocket to dock against
            mut_dock_pocket: Optional[Pocket] = None
            if resistance_prediction is not None and not resistance_prediction.binding_site_lost:
                if resistance_prediction.mut_binding_pocket_id is not None:
                    for p in mut_results.pockets:
                        if p.pocket_id == resistance_prediction.mut_binding_pocket_id:
                            mut_dock_pocket = p
                            break

            # If no binding pocket but user supplied SMILES, use top-ranked pockets
            dock_wt_pocket = wt_binding_pocket
            if dock_wt_pocket is None and smiles_arg:
                # Use top WT pocket for docking
                if wt_results.pockets:
                    dock_wt_pocket = sorted(
                        wt_results.pockets,
                        key=lambda p: p.descriptors.druggability, reverse=True
                    )[0]
                    print(f"   📌 No binding pocket → using top druggable WT pocket: "
                          f"P{dock_wt_pocket.pocket_id}")
                    # Find corresponding MUT pocket from matches
                    for pair in matched:
                        if pair["wt"].pocket_id == dock_wt_pocket.pocket_id:
                            mut_dock_pocket = pair["mut"]
                            break

            if dock_wt_pocket is not None:
                docking_comparison = run_docking_analysis(
                    wt_clean_pdb=wt_results.clean_pdb,
                    mut_clean_pdb=mut_results.clean_pdb,
                    wt_original_pdb=ref_file,
                    wt_binding_pocket=dock_wt_pocket,
                    mut_binding_pocket=mut_dock_pocket,
                    ligand=detected_ligand,
                    work_dir=work_dir,
                    smiles=smiles_arg,
                    exhaustiveness=exhaustiveness,
                )
            else:
                print("   ⚠️ No suitable pocket found for docking")
        else:
            print("   ⚠️ Docking tools not available — skipping")
            print("      Install manually: pip install vina meeko rdkit")

    # ---- Section 3: Statistical tests ---------------------------------------
    print("\n" + "=" * 80)
    print("SECTION 3: STATISTICAL ANALYSIS")
    print("=" * 80)

    stats = compare_distributions(wt_results.pockets, mut_results.pockets)
    for metric, vals in stats.items():
        p_str = ""
        if "mann_whitney_p" in vals:
            p_raw = vals["mann_whitney_p"]
            p_bh = vals.get("mann_whitney_p_BH", p_raw)
            p_str = f"  MW p={p_raw:.4f} (BH adj={p_bh:.4f})"
        cd_str = ""
        if "cliffs_delta" in vals:
            cd_str = f"  Cliff's d={vals['cliffs_delta']:+.3f} ({vals['cliffs_delta_magnitude']})"
        print(f"   {metric:>15s}: WT={vals['wt_mean']:.4f}+/-{vals['wt_std']:.4f}  "
              f"MUT={vals['mut_mean']:.4f}+/-{vals['mut_std']:.4f}{p_str}{cd_str}")

    # ---- 3a: Permutation test -----------------------------------------------
    print(f"\n   --- Permutation Test (pocket matching significance) ---")
    perm_result = add_significance_test(wt_results, mut_results)

    # ---- 3b: Effect size (Cohen's d) ----------------------------------------
    print(f"\n   --- Effect Sizes (Cohen's d) ---")
    for label, getter in [
        ("score", lambda p: p.descriptors.score),
        ("druggability", lambda p: p.descriptors.druggability),
        ("volume", lambda p: p.descriptors.volume),
    ]:
        wt_vals = np.array([getter(p) for p in wt_results.pockets])
        mut_vals = np.array([getter(p) for p in mut_results.pockets])
        add_effect_size(wt_vals, mut_vals, label=label)

    # ---- 3c: Bootstrap CI on functional impact ------------------------------
    if matched:
        print(f"\n   --- Bootstrap 95% CI (functional impact) ---")
        impact_scores = np.array([
            functional_impact_score(pair)["impact"] for pair in matched
        ])
        ci_result = add_confidence_intervals(impact_scores)

    # ---- Section 4: Export --------------------------------------------------
    print("\n" + "=" * 80)
    print("SECTION 4: EXPORT RESULTS")
    print("=" * 80)

    export_results(wt_results, mut_results, matched, wt_only, mut_only, stats, work_dir,
                    resistance=resistance_prediction, docking=docking_comparison)

    # ---- Section 5: Visualisation -------------------------------------------
    print("\n" + "=" * 80)
    print("SECTION 5: ANALYSIS & VISUALISATION")
    print("=" * 80)

    if all_plots:
        plot_comparison(wt_results, mut_results, matched, wt_only, mut_only, stats, work_dir)

    # ---- RUN ENHANCED ANALYSIS ----------------------------------------------
    try:
        _enhanced_fn = globals().get("run_enhanced_analysis")
        if _enhanced_fn is None:
            from enhanced_scoring import run_enhanced_analysis as _enhanced_fn
        _enhanced_fn(
            wt_results=wt_results,
            mut_results=mut_results,
            matched=matched,
            wt_only=wt_only,
            mut_only=mut_only,
            stats=stats,
            resistance=resistance_prediction,
            save_dir=work_dir,
            include_summary_plots=all_plots,
        )
    except Exception as e:
        print(f"Enhanced analysis skipped or failed: {e}")

    if resistance_prediction is not None and detected_ligand is not None and wt_binding_pocket is not None:
        mut_bp = None
        if not resistance_prediction.binding_site_lost and resistance_prediction.mut_binding_pocket_id:
            for p in mut_results.pockets:
                if p.pocket_id == resistance_prediction.mut_binding_pocket_id:
                    mut_bp = p
                    break
        plot_resistance_analysis(
            resistance_prediction, wt_binding_pocket, mut_bp,
            detected_ligand, work_dir,
        )

    visualize_3d(wt_results, "🔵 WILD-TYPE", cartoon_color="lightblue")
    visualize_3d(mut_results, "🔴 MUTANT", cartoon_color="lightcoral")

    if docking_comparison is not None:
        plot_docking_results(docking_comparison, work_dir)

    # ---- Section 6: Biological interpretation --------------------------------
    interpret(wt_results, mut_results, matched, wt_only, mut_only, stats,
              resistance=resistance_prediction, docking=docking_comparison)

    # ---- Section 7: Download (Colab) ----------------------------------------
    if IN_COLAB:
        print("\n" + "=" * 80)
        print("SECTION 7: DOWNLOAD")
        print("=" * 80)
        # Include docking sub-directory files
        download_dirs = [work_dir]
        dock_subdir = os.path.join(work_dir, "docking")
        if os.path.isdir(dock_subdir):
            download_dirs.append(dock_subdir)
        for ddir in download_dirs:
            for fname in os.listdir(ddir):
                fpath = os.path.join(ddir, fname)
                if os.path.isfile(fpath) and fname.endswith(
                    (".csv", ".txt", ".png", ".pdbqt")
                ):
                    try:
                        colab_files.download(fpath)
                        print(f"   📥 {fname}")
                    except Exception:
                        pass

    # ---- Done ---------------------------------------------------------------
    print("\n" + "=" * 80)
    print("🎉 ANALYSIS COMPLETE!")
    print("=" * 80)
    print(f"\n📦 All outputs in: {work_dir}")
    print("\n✨ Next steps:")
    print("   1. Review matched pairs — focus on high-impact scores")
    print("   2. Investigate lost pockets for loss-of-function")
    print("   3. Explore gained pockets for neomorphic activity")
    print("   4. Validate with experimental binding assays")
    if resistance_prediction is not None:
        print(f"\n   💊 Drug resistance prediction: {resistance_prediction.resistance_class}")
        print(f"      See drug_resistance_prediction.csv and drug_resistance_analysis.png")
    if docking_comparison is not None:
        print(f"\n   🧪 Docking analysis:")
        if docking_comparison.wt_result and docking_comparison.wt_result.docking_succeeded:
            print(f"      WT affinity:  {docking_comparison.wt_result.best_affinity_kcal:+.2f} kcal/mol")
        if docking_comparison.mut_result and docking_comparison.mut_result.docking_succeeded:
            print(f"      MUT affinity: {docking_comparison.mut_result.best_affinity_kcal:+.2f} kcal/mol")
            print(f"      ΔΔG:         {docking_comparison.delta_affinity_kcal:+.2f} kcal/mol")
        print(f"      See docking_results.csv and docking_analysis.png")


if __name__ == "__main__":
    main()
