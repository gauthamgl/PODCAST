# =============================================================================
# 🧬 AMR PODCAST — ENHANCED SCORING, ANALYSIS & VISUALISATION MODULE
# =============================================================================
#
#  This module extends the base PODCAST pipeline (podcast_pipeline.py) with:
#
#   NEW SCORING:
#     1. Electrostatic complementarity (EC) proxy score
#     2. Shannon entropy of pocket residue composition
#     3. Residue interaction network (RIN) topology metrics
#     4. Bayesian-inspired resistance scoring (logistic aggregation)
#     5. Network disruption score for functional impact
#     6. Information-theoretic confidence estimation
#
#   NEW VISUALISATIONS:
#     7. Alluvial / Sankey pocket fate diagram
#     8. Waterfall chart — resistance factor decomposition
#     9. Residue interaction network graph
#    10. Pocket fingerprint clustered heatmap
#    11. PCA mutation landscape with direction vectors
#    12. Enhanced summary dashboard (composite 4×3 grid)
#
#  Usage:
#    from enhanced_scoring import run_enhanced_analysis
#
# =============================================================================

from __future__ import annotations

import os
import re
import time
import hashlib
import functools
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.path import Path as MplPath
from matplotlib.collections import LineCollection
import seaborn as sns
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import pdist, squareform

import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLU": "E", "GLN": "Q", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "HSE": "H", "HSD": "H", "HSP": "H",
    "CYX": "C", "HIE": "H", "HID": "H", "HIP": "H",
}

HYDROPHOBICITY = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5,
    "M": 1.9, "A": 1.8, "G": -0.4, "T": -0.7, "S": -0.8,
    "W": -0.9, "Y": -1.3, "P": -1.6, "H": -3.2, "E": -3.5,
    "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}

# Partial charges by element (simplified Gasteiger-like)
ELEMENT_PARTIAL_CHARGE = {
    "C": 0.0, "N": -0.35, "O": -0.40, "S": -0.10, "H": 0.15,
    "P": 0.25, "F": -0.20, "CL": -0.15, "BR": -0.10, "I": -0.05,
    "FE": 0.50, "ZN": 0.60, "MG": 0.40, "CA": 0.50, "MN": 0.45,
}

# Residue-level partial charge (net charge at pH 7)
RESIDUE_CHARGE = {
    "A": 0, "R": 1, "N": 0, "D": -1, "C": 0,
    "E": -1, "Q": 0, "G": 0, "H": 0.1, "I": 0,
    "L": 0, "K": 1, "M": 0, "F": 0, "P": 0,
    "S": 0, "T": 0, "W": 0, "Y": 0, "V": 0,
}

# Colour palette
PALETTE = {
    "wt": "#3498db", "mut": "#e74c3c", "conserved": "#95a5a6",
    "lost": "#e74c3c", "gained": "#27ae60", "neutral": "#f39c12",
    "bg_dark": "#1a1a2e", "bg_mid": "#16213e", "accent": "#e94560",
    "gold": "#f0c040", "teal": "#0f9b8e", "purple": "#9b59b6",
}


# =============================================================================
# Timing decorator
# =============================================================================

def timed(label: str = ""):
    """Decorator to print execution time."""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            tag = label or func.__name__
            t0 = time.perf_counter()
            result = func(*args, **kwargs)
            dt = time.perf_counter() - t0
            print(f"   ⏱  {tag}: {dt:.2f}s")
            return result
        return wrapper
    return decorator


# =============================================================================
# Input validation
# =============================================================================

def verify_pdb_integrity(pdb_path: str) -> dict:
    """
    Compute SHA256 hash and basic statistics for a PDB file.
    Returns dict with hash, n_atoms, n_residues, n_chains.
    """
    h = hashlib.sha256()
    n_atoms = 0
    residues = set()
    chains = set()

    with open(pdb_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)

    with open(pdb_path) as f:
        for line in f:
            if line.startswith(("ATOM", "HETATM")):
                n_atoms += 1
                chain = line[21:22].strip() or "_"
                resseq = line[22:27].strip()
                chains.add(chain)
                residues.add(f"{chain}:{resseq}")

    return {
        "sha256": h.hexdigest()[:16],
        "n_atoms": n_atoms,
        "n_residues": len(residues),
        "n_chains": len(chains),
        "path": pdb_path,
    }


# =============================================================================
# 1a. Electrostatic Complementarity Score
# =============================================================================

def compute_electrostatic_complementarity(
    pocket_atm_file: str,
    ligand_coords: Optional[np.ndarray] = None,
    ligand_elements: Optional[list[str]] = None,
    cutoff: float = 6.0,
) -> dict:
    """
    Compute a pocket-level electrostatic complementarity (EC) proxy.

    If ligand information is provided, computes charge complementarity
    between pocket atoms and ligand atoms within *cutoff* Å.
    Otherwise, computes the charge diversity and distribution of the pocket.

    The EC score ranges from 0 (poor complementarity) to 1 (excellent).

    Returns dict with ec_score, charge_balance, n_positive, n_negative, n_neutral.
    """
    charges: list[float] = []
    coords: list[list[float]] = []

    if not os.path.isfile(pocket_atm_file):
        return {
            "ec_score": 0.0, "charge_balance": 0.0,
            "n_positive": 0, "n_negative": 0, "n_neutral": 0,
            "charge_diversity": 0.0,
        }

    with open(pocket_atm_file) as fh:
        for line in fh:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            try:
                resname = line[17:20].strip()
                aa = AA3_TO_1.get(resname, "?")
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])

                # Use element-level charge if available, else residue-level
                element = line[76:78].strip().upper() if len(line) > 76 else ""
                if not element:
                    atom_name = line[12:16].strip()
                    element = atom_name[0] if atom_name else "C"

                charge = ELEMENT_PARTIAL_CHARGE.get(element, 0.0)
                # Modulate by residue net charge
                charge += RESIDUE_CHARGE.get(aa, 0.0) * 0.2

                charges.append(charge)
                coords.append([x, y, z])
            except (ValueError, IndexError):
                continue

    if not charges:
        return {
            "ec_score": 0.0, "charge_balance": 0.0,
            "n_positive": 0, "n_negative": 0, "n_neutral": 0,
            "charge_diversity": 0.0,
        }

    charges_arr = np.array(charges)
    coords_arr = np.array(coords)

    n_pos = int(np.sum(charges_arr > 0.05))
    n_neg = int(np.sum(charges_arr < -0.05))
    n_neut = len(charges_arr) - n_pos - n_neg

    # Charge balance: ideally a good binding pocket has mixed charges
    total = abs(np.sum(charges_arr))
    abs_sum = np.sum(np.abs(charges_arr))
    charge_balance = 1.0 - (total / max(abs_sum, 1e-9))

    # Charge diversity (normalised Shannon entropy of charge histogram)
    bins = np.histogram(charges_arr, bins=10, range=(-0.6, 0.6))[0]
    probs = bins / max(np.sum(bins), 1)
    probs = probs[probs > 0]
    max_entropy = np.log2(len(bins))
    charge_diversity = float(-np.sum(probs * np.log2(probs)) / max(max_entropy, 1e-9))

    # If ligand is provided, compute complementarity
    ec_score = 0.5  # default
    if ligand_coords is not None and ligand_elements is not None and len(ligand_coords) > 0:
        lig_charges = np.array([
            ELEMENT_PARTIAL_CHARGE.get(e.upper(), 0.0) for e in ligand_elements
        ])
        # Pairwise distances
        diff = coords_arr[:, np.newaxis, :] - ligand_coords[np.newaxis, :, :]
        dists = np.sqrt(np.sum(diff ** 2, axis=2))  # (n_pocket, n_lig)

        # For each ligand atom, find the closest pocket atom and check charge
        complementary_count = 0
        total_pairs = 0
        for j in range(len(ligand_coords)):
            mask = dists[:, j] < cutoff
            if np.any(mask):
                pocket_charges_near = charges_arr[mask]
                lig_charge = lig_charges[j]
                # Complementarity: opposite charges attract
                if abs(lig_charge) > 0.02:
                    total_pairs += 1
                    mean_pocket_charge = np.mean(pocket_charges_near)
                    if lig_charge * mean_pocket_charge < 0:  # opposite signs
                        complementary_count += 1

        ec_score = complementary_count / max(total_pairs, 1)
    else:
        # Without ligand, estimate from charge balance and diversity
        ec_score = 0.4 * charge_balance + 0.6 * charge_diversity

    return {
        "ec_score": float(np.clip(ec_score, 0.0, 1.0)),
        "charge_balance": float(charge_balance),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "n_neutral": n_neut,
        "charge_diversity": float(charge_diversity),
    }


# =============================================================================
# 1b. Pocket Entropy Score
# =============================================================================

def compute_pocket_entropy(residues: dict[str, str]) -> dict:
    """
    Compute Shannon entropy of the amino acid composition of a pocket.

    Low entropy → homogeneous pocket → selective binding.
    High entropy → diverse pocket → promiscuous binding.

    Returns dict with entropy (bits), normalised_entropy (0-1),
    dominant_aa, and composition.
    """
    if not residues:
        return {"entropy": 0.0, "normalised_entropy": 0.0,
                "dominant_aa": "?", "composition": {}}

    # Count amino acid frequencies
    aa_counts: dict[str, int] = {}
    for resname in residues.values():
        aa = AA3_TO_1.get(resname, "?")
        aa_counts[aa] = aa_counts.get(aa, 0) + 1

    total = sum(aa_counts.values())
    probs = np.array(list(aa_counts.values()), dtype=float) / total
    probs = probs[probs > 0]

    # Shannon entropy
    entropy = float(-np.sum(probs * np.log2(probs)))
    # Max possible entropy for 20 AA types
    max_entropy = np.log2(min(total, 20))
    normalised = float(entropy / max(max_entropy, 1e-9))

    # Dominant AA
    dominant_aa = max(aa_counts, key=aa_counts.get)

    return {
        "entropy": entropy,
        "normalised_entropy": np.clip(normalised, 0.0, 1.0),
        "dominant_aa": dominant_aa,
        "composition": aa_counts,
    }


# =============================================================================
# 1c. Residue Interaction Network (RIN)
# =============================================================================

def compute_residue_contact_network(
    atm_file: str,
    contact_cutoff: float = 8.0,
) -> dict:
    """
    Build a residue–residue contact network within a pocket.
    Uses Cα (or mean residue coordinate) distances.

    Returns dict with:
      - adjacency: (N, N) boolean matrix
      - density: edge density
      - clustering_coeff: average clustering coefficient
      - hub_residues: list of high-degree residue IDs
      - n_edges: total edges
      - degree_sequence: list of node degrees
      - residue_ids: list of residue keys
    """
    if not os.path.isfile(atm_file):
        return {
            "adjacency": np.zeros((0, 0), dtype=bool),
            "density": 0.0, "clustering_coeff": 0.0,
            "hub_residues": [], "n_edges": 0,
            "degree_sequence": [], "residue_ids": [],
        }

    # Read residue centroids
    buckets: dict[str, list[list[float]]] = {}
    with open(atm_file) as fh:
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

    if len(buckets) < 2:
        return {
            "adjacency": np.zeros((0, 0), dtype=bool),
            "density": 0.0, "clustering_coeff": 0.0,
            "hub_residues": [], "n_edges": 0,
            "degree_sequence": [], "residue_ids": list(buckets.keys()),
        }

    res_ids = sorted(buckets.keys())
    centroids = np.array([np.mean(buckets[k], axis=0) for k in res_ids])

    # Distance matrix
    n = len(res_ids)
    diff = centroids[:, np.newaxis, :] - centroids[np.newaxis, :, :]
    dist_mat = np.sqrt(np.sum(diff ** 2, axis=2))

    # Adjacency (no self-loops)
    adjacency = (dist_mat < contact_cutoff) & (dist_mat > 0.1)

    # Network metrics
    n_edges = int(np.sum(adjacency)) // 2  # undirected
    max_edges = n * (n - 1) / 2
    density = n_edges / max(max_edges, 1)

    degrees = np.sum(adjacency, axis=1)
    degree_sequence = degrees.tolist()

    # Clustering coefficient (per-node average)
    clustering_coeffs = []
    for i in range(n):
        neighbors = np.where(adjacency[i])[0]
        k_i = len(neighbors)
        if k_i < 2:
            clustering_coeffs.append(0.0)
            continue
        # Count edges among neighbors
        submat = adjacency[np.ix_(neighbors, neighbors)]
        n_triangles = np.sum(submat) / 2
        max_triangles = k_i * (k_i - 1) / 2
        clustering_coeffs.append(n_triangles / max(max_triangles, 1))

    avg_clustering = float(np.mean(clustering_coeffs)) if clustering_coeffs else 0.0

    # Hub residues (degree > mean + 1 std)
    mean_deg = np.mean(degrees)
    std_deg = np.std(degrees)
    hub_threshold = mean_deg + std_deg
    hub_residues = [res_ids[i] for i in range(n) if degrees[i] > hub_threshold]

    return {
        "adjacency": adjacency,
        "density": float(density),
        "clustering_coeff": float(avg_clustering),
        "hub_residues": hub_residues,
        "n_edges": n_edges,
        "degree_sequence": degree_sequence,
        "residue_ids": res_ids,
        "centroids": centroids,
    }


# =============================================================================
# 2a. Bayesian-Inspired Resistance Scoring
# =============================================================================

def bayesian_resistance_score(
    factors: dict[str, float],
    weights: Optional[dict[str, float]] = None,
) -> dict:
    """
    Compute drug resistance probability using a logistic aggregation model.

    Each factor is a risk value in [0, 1]. They are converted to log-odds,
    weighted, summed, and passed through a sigmoid to produce a final
    probability.

    Parameters
    ----------
    factors : dict
        Named risk factors and their values (0-1 scale).
    weights : dict, optional
        Per-factor weights. Defaults to literature-calibrated values.

    Returns dict with resistance_probability, log_odds, factor_contributions.
    """
    default_weights = {
        "residue_loss":       0.30,
        "druggability_loss":  0.25,
        "contact_loss":       0.20,
        "steric_clashes":     0.15,
        "volume_change":      0.12,
        "ec_change":          0.10,
        "hydrophobicity_shift": 0.08,
        "shape_loss":         0.10,
        "network_disruption": 0.12,
        "entropy_change":     0.05,
    }
    if weights is None:
        weights = default_weights

    # Convert each factor to log-odds contribution
    contributions = {}
    total_log_odds = 0.0

    for name, value in factors.items():
        w = weights.get(name, 0.10)
        # Clamp to avoid log(0)
        v = np.clip(value, 0.001, 0.999)
        # Log-odds: log(p / (1-p))
        log_odds = np.log(v / (1.0 - v))
        weighted_lo = w * log_odds
        contributions[name] = {
            "raw_value": float(value),
            "weight": float(w),
            "log_odds": float(log_odds),
            "weighted_log_odds": float(weighted_lo),
        }
        total_log_odds += weighted_lo

    # Sigmoid: P = 1 / (1 + exp(-total_log_odds))
    resistance_prob = float(1.0 / (1.0 + np.exp(-total_log_odds)))

    return {
        "resistance_probability": resistance_prob,
        "total_log_odds": float(total_log_odds),
        "factor_contributions": contributions,
    }


# =============================================================================
# 2c. Network Topology Disruption Score
# =============================================================================

def compute_network_disruption(
    wt_network: dict,
    mut_network: dict,
) -> dict:
    """
    Quantify how much the residue contact network is rewired between WT and MUT.

    Uses an approximation of graph edit distance based on:
    1. Change in network density
    2. Change in clustering coefficient
    3. Hub residue conservation
    4. Degree distribution shift (Jensen-Shannon divergence)

    Returns dict with disruption_score (0-1), component scores.
    """
    if (not wt_network.get("residue_ids") or
            not mut_network.get("residue_ids")):
        return {
            "disruption_score": 0.0,
            "density_change": 0.0,
            "clustering_change": 0.0,
            "hub_conservation": 0.0,
            "degree_jsd": 0.0,
        }

    # 1. Density change
    d_density = abs(wt_network["density"] - mut_network["density"])
    density_score = min(d_density / 0.3, 1.0)  # normalise

    # 2. Clustering change
    d_cluster = abs(wt_network["clustering_coeff"] - mut_network["clustering_coeff"])
    cluster_score = min(d_cluster / 0.3, 1.0)

    # 3. Hub conservation
    wt_hubs = set(wt_network.get("hub_residues", []))
    mut_hubs = set(mut_network.get("hub_residues", []))
    if wt_hubs:
        # How many WT hubs are still hubs? (by residue number)
        wt_hub_nums = {h.split(":", 1)[-1] for h in wt_hubs}
        mut_hub_nums = {h.split(":", 1)[-1] for h in mut_hubs}
        hub_conserved = len(wt_hub_nums & mut_hub_nums) / max(len(wt_hub_nums), 1)
        hub_score = 1.0 - hub_conserved
    else:
        hub_score = 0.0

    # 4. Degree distribution JSD
    wt_deg = np.array(wt_network.get("degree_sequence", [0]), dtype=float)
    mut_deg = np.array(mut_network.get("degree_sequence", [0]), dtype=float)

    def _normalised_hist(arr, bins=15):
        h, _ = np.histogram(arr, bins=bins, range=(0, max(15, max(arr) + 1)))
        h = h.astype(float) + 1e-10  # avoid zeros
        return h / h.sum()

    p = _normalised_hist(wt_deg)
    q = _normalised_hist(mut_deg)
    # Pad to same length
    max_len = max(len(p), len(q))
    p = np.pad(p, (0, max_len - len(p)), constant_values=1e-10)
    q = np.pad(q, (0, max_len - len(q)), constant_values=1e-10)
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    jsd = float(0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m)))
    jsd_score = min(jsd / 0.5, 1.0)

    # Aggregate
    disruption = (
        0.25 * density_score
        + 0.25 * cluster_score
        + 0.30 * hub_score
        + 0.20 * jsd_score
    )

    return {
        "disruption_score": float(np.clip(disruption, 0.0, 1.0)),
        "density_change": float(d_density),
        "clustering_change": float(d_cluster),
        "hub_conservation": float(1.0 - hub_score),
        "degree_jsd": float(jsd),
    }


# =============================================================================
# 2d. Information-Theoretic Confidence
# =============================================================================

def compute_evidence_confidence(
    evidence_streams: dict[str, float],
    noise_threshold: float = 0.05,
) -> dict:
    """
    Compute confidence in the resistance prediction based on the number
    and strength of independent evidence streams.

    Each stream contributes confidence only if its signal exceeds the
    noise threshold. Total confidence is the normalised mutual information.

    Parameters
    ----------
    evidence_streams : dict
        Named evidence streams and their signal strength (0-1).
    noise_threshold : float
        Minimum signal to count as informative.

    Returns dict with confidence_score, confidence_class, n_informative,
    informative_streams.
    """
    informative = {
        k: v for k, v in evidence_streams.items()
        if abs(v) > noise_threshold
    }
    n_informative = len(informative)
    n_total = len(evidence_streams)

    if n_informative == 0:
        return {
            "confidence_score": 0.0,
            "confidence_class": "Very Low",
            "n_informative": 0,
            "n_total_streams": n_total,
            "informative_streams": {},
        }

    # Normalised information content
    strengths = np.array(list(informative.values()))
    # Shannon info: higher strength → more information
    info_bits = -np.sum(np.log2(1.0 - np.clip(np.abs(strengths), 0.001, 0.999)))
    # Normalise by max possible info (all streams at max)
    max_bits = -n_total * np.log2(0.001)
    normalised_info = float(info_bits / max(max_bits, 1e-9))

    # Also weight by coverage (fraction of streams that are informative)
    coverage = n_informative / max(n_total, 1)
    confidence_score = float(np.clip(
        0.6 * normalised_info + 0.4 * coverage, 0.0, 1.0
    ))

    # Classify
    if confidence_score >= 0.7:
        conf_class = "High"
    elif confidence_score >= 0.4:
        conf_class = "Medium"
    elif confidence_score >= 0.2:
        conf_class = "Low"
    else:
        conf_class = "Very Low"

    return {
        "confidence_score": confidence_score,
        "confidence_class": conf_class,
        "n_informative": n_informative,
        "n_total_streams": n_total,
        "informative_streams": informative,
    }


# =============================================================================
# Helper: build pocket fingerprint vector
# =============================================================================

def pocket_fingerprint(pocket, ec_data: dict = None, entropy_data: dict = None,
                       network_data: dict = None) -> np.ndarray:
    """
    Build a normalised multi-dimensional fingerprint vector for a pocket.
    Features: [score, druggability, volume_norm, sasa_norm, hydrophobicity_norm,
               polarity_norm, ec_score, entropy, network_density, network_clustering]
    """
    d = pocket.descriptors
    vec = [
        d.score,
        d.druggability,
        min(d.volume / 2000.0, 1.0),        # normalise to ~[0,1]
        min(d.total_sasa / 500.0, 1.0),
        (d.hydrophobicity_score + 5) / 10.0,  # shift to ~[0,1]
        min(d.polarity_score / 20.0, 1.0),
        ec_data.get("ec_score", 0.5) if ec_data else 0.5,
        entropy_data.get("normalised_entropy", 0.5) if entropy_data else 0.5,
        network_data.get("density", 0.0) if network_data else 0.0,
        network_data.get("clustering_coeff", 0.0) if network_data else 0.0,
    ]
    return np.array(vec, dtype=float)


# =============================================================================
# Helper: PCA (no sklearn dependency)
# =============================================================================

def pca_2d(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Project data (N, D) into 2D using PCA.
    Returns (projected, explained_variance_ratio).
    """
    # Center
    mean = np.mean(data, axis=0)
    centered = data - mean

    # Covariance matrix
    cov = np.cov(centered, rowvar=False)
    if cov.ndim < 2:
        cov = np.array([[cov]])

    # Eigendecomposition
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    # Sort descending
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # Project onto top 2 PCs
    projection = centered @ eigenvectors[:, :2]
    total_var = np.sum(eigenvalues)
    explained = eigenvalues[:2] / max(total_var, 1e-12)

    return projection, explained


# =============================================================================
# 3a. Alluvial / Sankey Pocket Fate Diagram
# =============================================================================

def plot_sankey_pocket_fate(
    matched: list[dict],
    wt_only: list,
    mut_only: list,
    save_dir: str,
) -> str:
    """
    Visualize the 'fate' of each pocket: WT → Matched / Lost / Gained.

    Left column: WT pockets (blue) + Gained source (green)
    Right column: MUT pockets (red/gray) + Lost sink (red)
    Flows connect matched pairs (width ∝ similarity score).
    """
    fig, ax = plt.subplots(figsize=(14, max(8, len(matched) * 0.5 + 3)))
    fig.patch.set_facecolor("#fafafa")
    ax.set_facecolor("#fafafa")

    # Collect all elements
    # Left side: WT pockets + "Gained" label
    # Right side: MUT pockets + "Lost" label
    left_items = []
    right_items = []

    for pair in matched:
        left_items.append(("WT", pair["wt"], pair))
        right_items.append(("MUT", pair["mut"], pair))

    for p in wt_only:
        left_items.append(("WT_LOST", p, None))

    for p in mut_only:
        right_items.append(("MUT_GAINED", p, None))

    n_left = len(left_items)
    n_right = len(right_items)
    n_max = max(n_left, n_right, 1)

    # Positions
    left_x = 0.15
    right_x = 0.85
    y_spacing = 0.85 / max(n_max, 1)

    left_y = [0.9 - i * y_spacing for i in range(n_left)]
    right_y = [0.9 - i * y_spacing for i in range(n_right)]

    bar_height = y_spacing * 0.6
    bar_width = 0.08

    # Draw left bars (WT pockets)
    for i, (tag, pocket, pair) in enumerate(left_items):
        y = left_y[i]
        if tag == "WT":
            color = PALETTE["wt"]
            label = f"WT-P{pocket.pocket_id}"
            alpha = 0.85
        else:
            color = PALETTE["lost"]
            label = f"WT-P{pocket.pocket_id} ✕"
            alpha = 0.6

        rect = plt.Rectangle((left_x - bar_width / 2, y - bar_height / 2),
                              bar_width, bar_height, facecolor=color,
                              edgecolor="white", alpha=alpha, linewidth=1.5,
                              zorder=3)
        ax.add_patch(rect)
        ax.text(left_x - bar_width / 2 - 0.02, y, label,
                ha="right", va="center", fontsize=9, fontweight="bold",
                color=color)
        # Druggability indicator
        d = pocket.descriptors.druggability
        ax.text(left_x - bar_width / 2 - 0.02, y - 0.015,
                f"D={d:.2f}", ha="right", va="center", fontsize=7,
                color="#666")

    # Draw right bars (MUT pockets)
    for j, (tag, pocket, pair) in enumerate(right_items):
        y = right_y[j]
        if tag == "MUT":
            color = PALETTE["conserved"]
            label = f"MUT-P{pocket.pocket_id}"
            alpha = 0.85
        else:
            color = PALETTE["gained"]
            label = f"MUT-P{pocket.pocket_id} ★"
            alpha = 0.6

        rect = plt.Rectangle((right_x - bar_width / 2, y - bar_height / 2),
                              bar_width, bar_height, facecolor=color,
                              edgecolor="white", alpha=alpha, linewidth=1.5,
                              zorder=3)
        ax.add_patch(rect)
        ax.text(right_x + bar_width / 2 + 0.02, y, label,
                ha="left", va="center", fontsize=9, fontweight="bold",
                color=color)
        d = pocket.descriptors.druggability
        ax.text(right_x + bar_width / 2 + 0.02, y - 0.015,
                f"D={d:.2f}", ha="left", va="center", fontsize=7,
                color="#666")

    # Draw flows for matched pairs
    for pair in matched:
        wt_p = pair["wt"]
        mut_p = pair["mut"]
        sim = pair["metrics"]["aggregate"]

        # Find left and right y positions
        left_idx = next(i for i, (t, p, _) in enumerate(left_items)
                        if t == "WT" and p.pocket_id == wt_p.pocket_id)
        right_idx = next(j for j, (t, p, _) in enumerate(right_items)
                         if t == "MUT" and p.pocket_id == mut_p.pocket_id)

        ly = left_y[left_idx]
        ry = right_y[right_idx]

        # Bezier curve
        flow_width = max(1.5, sim * 8)
        alpha = max(0.15, min(0.6, sim))

        # Create smooth bezier
        verts = [
            (left_x + bar_width / 2, ly),
            (0.35, ly),
            (0.65, ry),
            (right_x - bar_width / 2, ry),
        ]
        codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]
        path = MplPath(verts, codes)

        patch = mpatches.FancyArrowPatch(
            path=path,
            arrowstyle="-",
            linewidth=flow_width,
            color=PALETTE["teal"],
            alpha=alpha,
            zorder=2,
        )
        ax.add_patch(patch)

        # Label similarity on the flow
        mid_x = 0.5
        mid_y = (ly + ry) / 2
        ax.text(mid_x, mid_y, f"{sim:.2f}",
                ha="center", va="center", fontsize=7,
                color=PALETTE["teal"], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8),
                zorder=4)

    # Draw "Lost" flows (WT → X)
    for i, (tag, pocket, _) in enumerate(left_items):
        if tag == "WT_LOST":
            ly = left_y[i]
            ax.annotate("", xy=(right_x - 0.15, ly),
                        xytext=(left_x + bar_width / 2, ly),
                        arrowprops=dict(arrowstyle="-|>", color=PALETTE["lost"],
                                        lw=2, alpha=0.4),
                        zorder=2)
            ax.text(0.5, ly, "LOST", ha="center", va="center", fontsize=8,
                    color=PALETTE["lost"], fontweight="bold", fontstyle="italic",
                    alpha=0.7)

    # Column headers
    ax.text(left_x, 0.97, "WILD-TYPE", ha="center", va="center",
            fontsize=14, fontweight="bold", color=PALETTE["wt"])
    ax.text(right_x, 0.97, "MUTANT", ha="center", va="center",
            fontsize=14, fontweight="bold", color=PALETTE["mut"])

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor=PALETTE["wt"], label="WT pocket"),
        mpatches.Patch(facecolor=PALETTE["conserved"], label="Matched MUT pocket"),
        mpatches.Patch(facecolor=PALETTE["lost"], label="Lost pocket", alpha=0.6),
        mpatches.Patch(facecolor=PALETTE["gained"], label="Gained pocket", alpha=0.6),
    ]
    ax.legend(handles=legend_elements, loc="lower center", ncol=4,
              fontsize=9, framealpha=0.9,
              bbox_to_anchor=(0.5, -0.02))

    ax.set_xlim(0, 1)
    ax.set_ylim(-0.05, 1.05)
    ax.axis("off")
    ax.set_title("Pocket Fate — Alluvial Diagram",
                 fontsize=16, fontweight="bold", pad=15)

    path = os.path.join(save_dir, "sankey_pocket_fate.png")
    plt.savefig(path, dpi=200, bbox_inches="tight", facecolor="#fafafa")
    plt.show()
    plt.close(fig)
    print(f"   ✅ Sankey pocket fate saved: {path}")
    return path


# =============================================================================
# 3c. Waterfall Chart — Resistance Factor Decomposition
# =============================================================================

def plot_waterfall_resistance(
    factor_contributions: dict[str, dict],
    final_score: float,
    save_dir: str,
) -> str:
    """
    Waterfall chart showing how each resistance factor cumulatively
    builds up to the final resistance score.

    Green bars for low-risk factors, red for high-risk.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("#fafafa")
    ax.set_facecolor("#fafafa")

    # Sort factors by absolute contribution (descending)
    sorted_factors = sorted(
        factor_contributions.items(),
        key=lambda x: abs(x[1].get("weighted_log_odds", 0)),
        reverse=True,
    )

    labels = []
    values = []
    for name, data in sorted_factors:
        raw = data.get("raw_value", 0)
        if raw > 0.01:  # only show meaningful contributions
            labels.append(name.replace("_", " ").title())
            values.append(raw * data.get("weight", 0.1))

    if not values:
        labels = ["No factors"]
        values = [0]

    # Cumulative computation
    cumulative = np.cumsum(values)
    starts = np.concatenate([[0], cumulative[:-1]])

    # Colors
    colors = []
    for v in values:
        if v > 0.08:
            colors.append("#c0392b")
        elif v > 0.04:
            colors.append("#e74c3c")
        elif v > 0.02:
            colors.append("#f39c12")
        else:
            colors.append("#27ae60")

    x = np.arange(len(labels))
    bars = ax.bar(x, values, bottom=starts, color=colors,
                  edgecolor="white", linewidth=1.5, alpha=0.85, width=0.6,
                  zorder=3)

    # Value labels on bars
    for i, (bar, val, start) in enumerate(zip(bars, values, starts)):
        y_pos = start + val / 2
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                f"{val:.3f}", ha="center", va="center",
                fontsize=9, fontweight="bold", color="white",
                zorder=4)

    # Connecting lines between bars
    for i in range(len(cumulative) - 1):
        ax.plot([x[i] + 0.3, x[i + 1] - 0.3],
                [cumulative[i], cumulative[i]],
                color="#333", linewidth=1, linestyle="--", alpha=0.4,
                zorder=2)

    # Final total bar
    total_x = len(labels)
    ax.bar(total_x, final_score, color=PALETTE["accent"],
           edgecolor="white", linewidth=2, alpha=0.9, width=0.6,
           zorder=3)
    ax.text(total_x, final_score + 0.01, f"{final_score:.3f}",
            ha="center", va="bottom", fontsize=11, fontweight="bold",
            color=PALETTE["accent"])

    all_labels = labels + ["TOTAL"]
    ax.set_xticks(range(len(all_labels)))
    ax.set_xticklabels(all_labels, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Cumulative Risk Contribution", fontweight="bold")
    ax.set_title("Resistance Score Decomposition — Waterfall Chart",
                 fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.set_xlim(-0.5, len(all_labels) - 0.5)

    # Threshold lines
    ax.axhline(0.20, color="green", linestyle=":", alpha=0.5, linewidth=1)
    ax.axhline(0.45, color="orange", linestyle=":", alpha=0.5, linewidth=1)
    ax.axhline(0.70, color="red", linestyle=":", alpha=0.5, linewidth=1)
    ax.text(len(all_labels) - 0.6, 0.21, "Sensitive", fontsize=7, color="green")
    ax.text(len(all_labels) - 0.6, 0.46, "Moderate", fontsize=7, color="orange")
    ax.text(len(all_labels) - 0.6, 0.71, "Resistant", fontsize=7, color="red")

    plt.tight_layout()
    path = os.path.join(save_dir, "waterfall_resistance.png")
    plt.savefig(path, dpi=200, bbox_inches="tight", facecolor="#fafafa")
    plt.show()
    plt.close(fig)
    print(f"   ✅ Waterfall resistance chart saved: {path}")
    return path


# =============================================================================
# 3b. Residue Interaction Network Graph
# =============================================================================

def plot_residue_network(
    wt_network: dict,
    mut_network: dict,
    save_dir: str,
    title: str = "Residue Interaction Network",
) -> str:
    """
    Visualize residue contact networks for WT and MUT side-by-side.

    Nodes: residues (colored by conservation status).
    Edges: contacts within cutoff.
    Hub nodes are highlighted with larger size.
    """
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    fig.patch.set_facecolor("#fafafa")
    fig.suptitle(title, fontsize=16, fontweight="bold")

    for ax_idx, (network, label, color_main) in enumerate([
        (wt_network, "Wild-Type", PALETTE["wt"]),
        (mut_network, "Mutant", PALETTE["mut"]),
    ]):
        ax = axes[ax_idx]
        ax.set_facecolor("#f5f5f5")

        res_ids = network.get("residue_ids", [])
        centroids = network.get("centroids", np.zeros((0, 3)))
        adjacency = network.get("adjacency", np.zeros((0, 0)))
        hub_residues = set(network.get("hub_residues", []))

        if len(res_ids) < 2:
            ax.text(0.5, 0.5, "Insufficient data", ha="center", va="center",
                    fontsize=14, transform=ax.transAxes)
            ax.set_title(label, fontsize=13, fontweight="bold")
            continue

        # Use 2D projection of 3D centroids (PCA)
        if centroids.shape[1] == 3:
            proj, _ = pca_2d(centroids)
            xy = proj
        else:
            xy = centroids[:, :2]

        # Scale to [0, 1]
        mins = xy.min(axis=0)
        maxs = xy.max(axis=0)
        ranges = maxs - mins
        ranges[ranges == 0] = 1
        xy_norm = (xy - mins) / ranges
        xy_norm = xy_norm * 0.8 + 0.1  # pad

        # Draw edges
        n = len(res_ids)
        edge_lines = []
        for i in range(n):
            for j in range(i + 1, n):
                if adjacency[i, j]:
                    edge_lines.append([xy_norm[i], xy_norm[j]])

        if edge_lines:
            lc = LineCollection(edge_lines, colors="#cccccc", linewidths=0.8,
                                alpha=0.5, zorder=1)
            ax.add_collection(lc)

        # Draw nodes
        degrees = np.sum(adjacency, axis=1)
        max_deg = max(degrees.max(), 1)

        for i, rid in enumerate(res_ids):
            is_hub = rid in hub_residues
            size = 80 + 200 * (degrees[i] / max_deg)
            if is_hub:
                size *= 1.5
                edgecolor = PALETTE["gold"]
                edgewidth = 2.5
            else:
                edgecolor = "white"
                edgewidth = 1

            ax.scatter(xy_norm[i, 0], xy_norm[i, 1],
                       s=size, c=color_main, alpha=0.75,
                       edgecolors=edgecolor, linewidths=edgewidth,
                       zorder=3)

            # Label hub residues
            if is_hub:
                resnum = rid.split(":", 1)[-1] if ":" in rid else rid
                ax.text(xy_norm[i, 0], xy_norm[i, 1] + 0.03,
                        resnum, ha="center", va="bottom",
                        fontsize=7, fontweight="bold",
                        color="#333", zorder=4)

        # Stats text
        stats_text = (
            f"Residues: {n}\n"
            f"Edges: {network.get('n_edges', 0)}\n"
            f"Density: {network.get('density', 0):.3f}\n"
            f"Clustering: {network.get('clustering_coeff', 0):.3f}\n"
            f"Hubs: {len(hub_residues)}"
        )
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                fontsize=8, va="top", fontfamily="monospace",
                bbox=dict(boxstyle="round,pad=0.3", fc="white",
                          ec="#ddd", alpha=0.9))

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(label, fontsize=13, fontweight="bold", color=color_main)
        ax.set_aspect("equal")
        ax.axis("off")

    # Legend
    legend_elements = [
        plt.scatter([], [], s=120, c="#999", edgecolors="white", label="Residue"),
        plt.scatter([], [], s=180, c="#999", edgecolors=PALETTE["gold"],
                    linewidths=2.5, label="Hub residue"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=2,
               fontsize=10, framealpha=0.9)

    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    path = os.path.join(save_dir, "residue_interaction_network.png")
    plt.savefig(path, dpi=200, bbox_inches="tight", facecolor="#fafafa")
    plt.show()
    plt.close(fig)
    print(f"   ✅ Residue interaction network saved: {path}")
    return path


# =============================================================================
# 3d. Pocket Fingerprint Clustered Heatmap
# =============================================================================

def plot_fingerprint_heatmap(
    wt_pockets: list,
    mut_pockets: list,
    wt_extras: Optional[list[dict]] = None,
    mut_extras: Optional[list[dict]] = None,
    save_dir: str = ".",
) -> str:
    """
    Clustered heatmap of multi-dimensional pocket fingerprints.

    Each row is a pocket, each column is a feature dimension.
    Hierarchical clustering on both axes reveals similar pockets.
    """
    feature_names = [
        "Score", "Druggability", "Volume\n(norm)", "SASA\n(norm)",
        "Hydrophob.\n(norm)", "Polarity\n(norm)", "EC Score",
        "Entropy", "Net Density", "Net Clustering"
    ]

    # Build fingerprint matrix
    labels = []
    fingerprints = []
    types = []

    for i, p in enumerate(wt_pockets[:20]):
        ec = wt_extras[i].get("ec", {}) if wt_extras and i < len(wt_extras) else {}
        ent = wt_extras[i].get("entropy", {}) if wt_extras and i < len(wt_extras) else {}
        net = wt_extras[i].get("network", {}) if wt_extras and i < len(wt_extras) else {}
        fp = pocket_fingerprint(p, ec, ent, net)
        fingerprints.append(fp)
        labels.append(f"WT-P{p.pocket_id}")
        types.append("WT")

    for i, p in enumerate(mut_pockets[:20]):
        ec = mut_extras[i].get("ec", {}) if mut_extras and i < len(mut_extras) else {}
        ent = mut_extras[i].get("entropy", {}) if mut_extras and i < len(mut_extras) else {}
        net = mut_extras[i].get("network", {}) if mut_extras and i < len(mut_extras) else {}
        fp = pocket_fingerprint(p, ec, ent, net)
        fingerprints.append(fp)
        labels.append(f"MUT-P{p.pocket_id}")
        types.append("MUT")

    if len(fingerprints) < 2:
        print("   ⚠️  Not enough pockets for fingerprint heatmap")
        return ""

    data = np.array(fingerprints)

    # Create figure with dendrogram space
    fig = plt.figure(figsize=(14, max(8, len(labels) * 0.35)))
    fig.patch.set_facecolor("#fafafa")

    # GridSpec for dendrogram + heatmap
    gs = gridspec.GridSpec(2, 2, width_ratios=[0.15, 1], height_ratios=[0.15, 1],
                           wspace=0.02, hspace=0.02)

    # Row dendrogram
    ax_dendro_row = fig.add_subplot(gs[1, 0])
    if data.shape[0] > 2:
        row_linkage = linkage(pdist(data, metric="euclidean"), method="ward")
        dend_row = dendrogram(row_linkage, orientation="left", ax=ax_dendro_row,
                              no_labels=True, color_threshold=0,
                              above_threshold_color="#999")
        row_order = dend_row["leaves"]
    else:
        row_order = list(range(data.shape[0]))
    ax_dendro_row.axis("off")

    # Col dendrogram
    ax_dendro_col = fig.add_subplot(gs[0, 1])
    if data.shape[1] > 2:
        col_linkage = linkage(pdist(data.T, metric="euclidean"), method="ward")
        dend_col = dendrogram(col_linkage, ax=ax_dendro_col, no_labels=True,
                              color_threshold=0, above_threshold_color="#999")
        col_order = dend_col["leaves"]
    else:
        col_order = list(range(data.shape[1]))
    ax_dendro_col.axis("off")

    # Reorder data
    data_ordered = data[np.ix_(row_order, col_order)]
    labels_ordered = [labels[i] for i in row_order]
    types_ordered = [types[i] for i in row_order]
    features_ordered = [feature_names[i] for i in col_order]

    # Main heatmap
    ax_heat = fig.add_subplot(gs[1, 1])
    im = ax_heat.imshow(data_ordered, aspect="auto", cmap="RdYlBu_r",
                        vmin=0, vmax=1, interpolation="nearest")

    ax_heat.set_xticks(range(len(features_ordered)))
    ax_heat.set_xticklabels(features_ordered, rotation=45, ha="right", fontsize=9)
    ax_heat.set_yticks(range(len(labels_ordered)))
    ax_heat.set_yticklabels(labels_ordered, fontsize=9)

    # Color y-tick labels by type
    for i, (label, ptype) in enumerate(zip(labels_ordered, types_ordered)):
        color = PALETTE["wt"] if ptype == "WT" else PALETTE["mut"]
        ax_heat.get_yticklabels()[i].set_color(color)
        ax_heat.get_yticklabels()[i].set_fontweight("bold")

    # Annotate cells
    for i in range(data_ordered.shape[0]):
        for j in range(data_ordered.shape[1]):
            val = data_ordered[i, j]
            color = "white" if val > 0.7 or val < 0.3 else "black"
            ax_heat.text(j, i, f"{val:.2f}", ha="center", va="center",
                         fontsize=7, color=color)

    # Colorbar
    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.02, pad=0.02)
    cbar.set_label("Feature Value (normalised)", fontsize=10)

    fig.suptitle("Pocket Fingerprint — Clustered Heatmap",
                 fontsize=15, fontweight="bold", y=0.98)

    path = os.path.join(save_dir, "pocket_fingerprint_heatmap.png")
    plt.savefig(path, dpi=200, bbox_inches="tight", facecolor="#fafafa")
    plt.show()
    plt.close(fig)
    print(f"   ✅ Fingerprint heatmap saved: {path}")
    return path


# =============================================================================
# 3e. PCA Mutation Landscape
# =============================================================================

def plot_pca_landscape(
    wt_pockets: list,
    mut_pockets: list,
    matched: list[dict],
    wt_extras: Optional[list[dict]] = None,
    mut_extras: Optional[list[dict]] = None,
    save_dir: str = ".",
) -> str:
    """
    Project pocket descriptors into 2D using PCA.

    Each pocket is a point, colored by WT/MUT.
    Matched pairs are connected by arrows showing mutation direction.
    Convex hulls around WT and MUT clusters.
    """
    # Build fingerprint vectors
    wt_fps = []
    mut_fps = []
    wt_ids = []
    mut_ids = []

    for i, p in enumerate(wt_pockets[:20]):
        ec = wt_extras[i].get("ec", {}) if wt_extras and i < len(wt_extras) else {}
        ent = wt_extras[i].get("entropy", {}) if wt_extras and i < len(wt_extras) else {}
        net = wt_extras[i].get("network", {}) if wt_extras and i < len(wt_extras) else {}
        wt_fps.append(pocket_fingerprint(p, ec, ent, net))
        wt_ids.append(p.pocket_id)

    for i, p in enumerate(mut_pockets[:20]):
        ec = mut_extras[i].get("ec", {}) if mut_extras and i < len(mut_extras) else {}
        ent = mut_extras[i].get("entropy", {}) if mut_extras and i < len(mut_extras) else {}
        net = mut_extras[i].get("network", {}) if mut_extras and i < len(mut_extras) else {}
        mut_fps.append(pocket_fingerprint(p, ec, ent, net))
        mut_ids.append(p.pocket_id)

    if len(wt_fps) < 2 and len(mut_fps) < 2:
        print("   ⚠️  Not enough pockets for PCA landscape")
        return ""

    all_fps = np.array(wt_fps + mut_fps)
    projected, explained = pca_2d(all_fps)

    wt_proj = projected[:len(wt_fps)]
    mut_proj = projected[len(wt_fps):]

    fig, ax = plt.subplots(figsize=(12, 9))
    fig.patch.set_facecolor("#fafafa")
    ax.set_facecolor("#f0f0f0")

    # Convex hulls
    from scipy.spatial import ConvexHull

    for pts, color, label in [
        (wt_proj, PALETTE["wt"], "WT"),
        (mut_proj, PALETTE["mut"], "MUT"),
    ]:
        if len(pts) >= 3:
            try:
                hull = ConvexHull(pts)
                hull_points = pts[hull.vertices]
                hull_points = np.vstack([hull_points, hull_points[0]])
                ax.fill(hull_points[:, 0], hull_points[:, 1],
                        alpha=0.08, color=color, zorder=1)
                ax.plot(hull_points[:, 0], hull_points[:, 1],
                        color=color, linewidth=1.5, alpha=0.3,
                        linestyle="--", zorder=1)
            except Exception:
                pass

    # Scatter WT
    ax.scatter(wt_proj[:, 0], wt_proj[:, 1], s=120,
               c=PALETTE["wt"], edgecolors="white", linewidths=1.5,
               alpha=0.8, zorder=3, label="Wild-Type")
    for i, pid in enumerate(wt_ids):
        ax.text(wt_proj[i, 0] + 0.02, wt_proj[i, 1] + 0.02,
                f"P{pid}", fontsize=8, color=PALETTE["wt"],
                fontweight="bold", zorder=4)

    # Scatter MUT
    ax.scatter(mut_proj[:, 0], mut_proj[:, 1], s=120,
               c=PALETTE["mut"], edgecolors="white", linewidths=1.5,
               alpha=0.8, zorder=3, marker="^", label="Mutant")
    for i, pid in enumerate(mut_ids):
        ax.text(mut_proj[i, 0] + 0.02, mut_proj[i, 1] + 0.02,
                f"P{pid}", fontsize=8, color=PALETTE["mut"],
                fontweight="bold", zorder=4)

    # Arrows connecting matched pairs
    for pair in matched:
        wt_pid = pair["wt"].pocket_id
        mut_pid = pair["mut"].pocket_id

        if wt_pid in wt_ids and mut_pid in mut_ids:
            wi = wt_ids.index(wt_pid)
            mi = mut_ids.index(mut_pid)
            sim = pair["metrics"]["aggregate"]

            ax.annotate(
                "", xy=mut_proj[mi], xytext=wt_proj[wi],
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=PALETTE["teal"],
                    lw=max(1, sim * 3),
                    alpha=max(0.3, sim * 0.7),
                    connectionstyle="arc3,rad=0.1",
                ),
                zorder=2,
            )

    ax.set_xlabel(f"PC1 ({explained[0] * 100:.1f}% variance)", fontsize=12)
    ax.set_ylabel(f"PC2 ({explained[1] * 100:.1f}% variance)", fontsize=12)
    ax.set_title("Mutation Impact Landscape — PCA Projection",
                 fontsize=15, fontweight="bold")
    ax.legend(fontsize=11, loc="best", framealpha=0.9)
    ax.grid(alpha=0.2, zorder=0)

    path = os.path.join(save_dir, "pca_mutation_landscape.png")
    plt.savefig(path, dpi=200, bbox_inches="tight", facecolor="#fafafa")
    plt.show()
    plt.close(fig)
    print(f"   ✅ PCA mutation landscape saved: {path}")
    return path


# =============================================================================
# 3f. Enhanced Summary Dashboard
# =============================================================================

def plot_enhanced_dashboard(
    wt_pockets: list,
    mut_pockets: list,
    matched: list[dict],
    wt_only: list,
    mut_only: list,
    stats: dict,
    resistance=None,
    bayesian_result: Optional[dict] = None,
    confidence_result: Optional[dict] = None,
    wt_extras: Optional[list[dict]] = None,
    mut_extras: Optional[list[dict]] = None,
    save_dir: str = ".",
) -> str:
    """
    Composite summary dashboard with multiple analysis panels.
    """
    fig = plt.figure(figsize=(24, 20))
    fig.patch.set_facecolor("#fafafa")

    gs = fig.add_gridspec(4, 3, hspace=0.4, wspace=0.35)
    fig.suptitle("🧬 AMR Analysis — Enhanced Dashboard",
                 fontsize=20, fontweight="bold", y=0.98,
                 color="#1a1a2e")

    # ---- Panel 1: Overview statistics (text) --------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axis("off")
    ax1.set_facecolor("#f5f5f5")

    overview_text = (
        f"POCKET OVERVIEW\n"
        f"{'─' * 30}\n"
        f"WT pockets:     {len(wt_pockets)}\n"
        f"MUT pockets:    {len(mut_pockets)}\n"
        f"Matched pairs:  {len(matched)}\n"
        f"Lost (WT only): {len(wt_only)}\n"
        f"Gained (MUT):   {len(mut_only)}\n"
    )
    if resistance:
        overview_text += (
            f"\n{'─' * 30}\n"
            f"RESISTANCE\n"
            f"Score:  {resistance.resistance_score:.3f}\n"
            f"Class:  {resistance.resistance_class}\n"
        )
    if confidence_result:
        overview_text += (
            f"Confidence: {confidence_result.get('confidence_class', 'N/A')}\n"
            f"  ({confidence_result.get('n_informative', 0)}/"
            f"{confidence_result.get('n_total_streams', 0)} streams)\n"
        )

    ax1.text(0.05, 0.95, overview_text, transform=ax1.transAxes,
             fontsize=10, va="top", fontfamily="monospace",
             bbox=dict(boxstyle="round,pad=0.5", fc="#eee",
                       ec="#bbb", alpha=0.95))
    ax1.set_title("Overview", fontsize=13, fontweight="bold")

    # ---- Panel 2: Score distribution violin ---------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    score_data = {
        "Score": ([p.descriptors.score for p in wt_pockets] +
                  [p.descriptors.score for p in mut_pockets]),
        "Type": (["WT"] * len(wt_pockets) + ["MUT"] * len(mut_pockets)),
    }
    if score_data["Score"]:
        df = pd.DataFrame(score_data)
        sns.violinplot(x="Type", y="Score", data=df, ax=ax2,
                       palette={"WT": PALETTE["wt"], "MUT": PALETTE["mut"]},
                       inner="box", alpha=0.7, cut=0)
        sns.stripplot(x="Type", y="Score", data=df, ax=ax2,
                      palette={"WT": "#1a5276", "MUT": "#922b21"},
                      size=5, jitter=0.15, alpha=0.6)
    ax2.set_title("Score Distribution", fontsize=13, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    # ---- Panel 3: Druggability comparison -----------------------------------
    ax3 = fig.add_subplot(gs[0, 2])
    if matched:
        pair_ids = [f"P{p['wt'].pocket_id}↔P{p['mut'].pocket_id}" for p in matched[:8]]
        wt_drug = [p["wt"].descriptors.druggability for p in matched[:8]]
        mut_drug = [p["mut"].descriptors.druggability for p in matched[:8]]
        y_pos = np.arange(len(pair_ids))
        ax3.barh(y_pos - 0.15, wt_drug, height=0.3, color=PALETTE["wt"],
                 alpha=0.8, label="WT")
        ax3.barh(y_pos + 0.15, mut_drug, height=0.3, color=PALETTE["mut"],
                 alpha=0.8, label="MUT")
        ax3.set_yticks(y_pos)
        ax3.set_yticklabels(pair_ids, fontsize=8)
        ax3.set_xlabel("Druggability")
        ax3.legend(fontsize=9)
    ax3.set_title("Druggability: Matched Pairs", fontsize=13, fontweight="bold")
    ax3.grid(axis="x", alpha=0.3)

    # ---- Panel 4: Pocket fate pie chart (enhanced) -------------------------
    ax4 = fig.add_subplot(gs[1, 0])
    cat_counts = [len(matched), len(wt_only), len(mut_only)]
    cat_labels = ["Shared", "Lost", "Gained"]
    cat_colors = [PALETTE["conserved"], PALETTE["lost"], PALETTE["gained"]]
    if sum(cat_counts) > 0:
        wedges, texts, autotexts = ax4.pie(
            cat_counts, labels=cat_labels, colors=cat_colors,
            autopct=lambda pct: f"{pct:.0f}%\n({int(round(pct/100*sum(cat_counts)))})"
            if pct > 0 else "",
            startangle=90, textprops={"fontsize": 10},
            pctdistance=0.75,
            wedgeprops=dict(linewidth=2, edgecolor="white"),
        )
        for at in autotexts:
            at.set_fontweight("bold")
    ax4.set_title("Pocket Fate", fontsize=13, fontweight="bold")

    # ---- Panel 5: Similarity heatmap (compact) ----------------------------
    ax5 = fig.add_subplot(gs[1, 1:])
    n_wt = min(len(wt_pockets), 10)
    n_mut = min(len(mut_pockets), 10)
    if n_wt > 0 and n_mut > 0:
        # Re-import pocket_similarity from the original module if available
        # Otherwise use aggregate from matched pairs
        sim_mat = np.zeros((n_wt, n_mut))
        for pair in matched:
            wi = next((i for i, p in enumerate(wt_pockets[:n_wt])
                       if p.pocket_id == pair["wt"].pocket_id), None)
            mi = next((i for i, p in enumerate(mut_pockets[:n_mut])
                       if p.pocket_id == pair["mut"].pocket_id), None)
            if wi is not None and mi is not None:
                sim_mat[wi, mi] = pair["metrics"]["aggregate"]

        wt_labels = [f"WT-P{wt_pockets[i].pocket_id}" for i in range(n_wt)]
        mut_labels = [f"MUT-P{mut_pockets[j].pocket_id}" for j in range(n_mut)]
        sns.heatmap(sim_mat, ax=ax5, xticklabels=mut_labels,
                    yticklabels=wt_labels, cmap="YlOrRd",
                    vmin=0, vmax=1, annot=True, fmt=".2f",
                    linewidths=0.5, cbar_kws={"label": "Similarity"})
    ax5.set_title("Pocket Similarity Matrix", fontsize=13, fontweight="bold")

    # ---- Panel 6: Functional impact bar chart --------------------------------
    ax6 = fig.add_subplot(gs[2, 0])
    if matched:
        try:
            fn = globals().get("functional_impact_score")
            if fn is None:
                from podcast_pipeline import functional_impact_score as fn
            impacts = [fn(p) for p in matched[:10]]
        except (ImportError, NameError):
            # Fallback: compute a simple impact
            impacts = []
            for p in matched[:10]:
                wt_d = p["wt"].descriptors
                mut_d = p["mut"].descriptors
                delta_s = mut_d.score - wt_d.score
                delta_d = mut_d.druggability - wt_d.druggability
                impact = np.sqrt(delta_s ** 2 + delta_d ** 2)
                impacts.append({"impact": impact, "Δ_score": delta_s})

        labels = [f"P{p['wt'].pocket_id}↔P{p['mut'].pocket_id}" for p in matched[:10]]
        impact_vals = [imp["impact"] for imp in impacts]
        colors_impact = [
            "#c0392b" if v > 0.15 else "#f39c12" if v > 0.05 else "#27ae60"
            for v in impact_vals
        ]
        ax6.barh(range(len(labels)), impact_vals, color=colors_impact,
                 edgecolor="white", alpha=0.85)
        ax6.set_yticks(range(len(labels)))
        ax6.set_yticklabels(labels, fontsize=8)
        ax6.set_xlabel("Impact Score")
        ax6.axvline(0.15, color="red", linestyle="--", alpha=0.5, label="High")
        ax6.axvline(0.05, color="orange", linestyle="--", alpha=0.5, label="Moderate")
        ax6.legend(fontsize=8)
    ax6.set_title("Functional Impact", fontsize=13, fontweight="bold")
    ax6.grid(axis="x", alpha=0.3)

    # ---- Panel 7: Volume comparison ----------------------------------------
    ax7 = fig.add_subplot(gs[2, 1])
    vol_data = {
        "Volume": ([p.descriptors.volume for p in wt_pockets] +
                   [p.descriptors.volume for p in mut_pockets]),
        "Type": ["WT"] * len(wt_pockets) + ["MUT"] * len(mut_pockets),
    }
    if vol_data["Volume"]:
        vdf = pd.DataFrame(vol_data)
        sns.boxplot(x="Type", y="Volume", data=vdf, ax=ax7,
                    palette={"WT": PALETTE["wt"], "MUT": PALETTE["mut"]},
                    width=0.5)
    ax7.set_ylabel("Volume (Å³)")
    ax7.set_title("Volume Distribution", fontsize=13, fontweight="bold")
    ax7.grid(axis="y", alpha=0.3)

    # ---- Panel 8: Resistance gauge (enhanced) --------------------------------
    ax8 = fig.add_subplot(gs[2, 2])
    if resistance:
        score = resistance.resistance_score
        # Create a semicircular gauge
        theta = np.linspace(np.pi, 0, 100)
        for r_inner, r_outer in [(0.6, 1.0)]:
            # Background segments
            segments = [
                (np.pi, np.pi * 0.6, "#27ae60"),      # Sensitive
                (np.pi * 0.6, np.pi * 0.35, "#f39c12"),  # Moderate
                (np.pi * 0.35, np.pi * 0.15, "#e74c3c"),  # Resistant
                (np.pi * 0.15, 0, "#8e0000"),            # Highly Resistant
            ]
            for start, end, color in segments:
                t = np.linspace(start, end, 50)
                x_inner = r_inner * np.cos(t)
                y_inner = r_inner * np.sin(t)
                x_outer = r_outer * np.cos(t)
                y_outer = r_outer * np.sin(t)
                ax8.fill(
                    np.concatenate([x_inner, x_outer[::-1]]),
                    np.concatenate([y_inner, y_outer[::-1]]),
                    color=color, alpha=0.3,
                )

        # Needle
        needle_angle = np.pi * (1 - score)
        ax8.plot([0, 0.55 * np.cos(needle_angle)],
                 [0, 0.55 * np.sin(needle_angle)],
                 color="#1a1a2e", linewidth=3, zorder=5)
        ax8.scatter([0], [0], s=100, c="#1a1a2e", zorder=6)

        ax8.text(0, -0.15, f"{score:.2f}", ha="center", fontsize=18,
                 fontweight="bold", color=PALETTE["accent"])
        ax8.text(0, -0.3, resistance.resistance_class, ha="center",
                 fontsize=12, fontweight="bold")

        ax8.set_xlim(-1.2, 1.2)
        ax8.set_ylim(-0.4, 1.2)
        ax8.set_aspect("equal")
    ax8.axis("off")
    ax8.set_title("Resistance Gauge", fontsize=13, fontweight="bold")

    # ---- Panel 9-10: SASA scatter + Radar for top pair ----------------------
    ax9 = fig.add_subplot(gs[3, 0])
    if matched:
        wt_sasa = [p["wt"].descriptors.total_sasa for p in matched]
        mut_sasa = [p["mut"].descriptors.total_sasa for p in matched]
        ax9.scatter(wt_sasa, mut_sasa, s=80, c=PALETTE["purple"],
                    edgecolors="white", alpha=0.7)
        lims = [0, max(max(wt_sasa, default=1), max(mut_sasa, default=1)) * 1.1]
        ax9.plot(lims, lims, "k--", alpha=0.3, label="y = x")
        ax9.set_xlabel("WT SASA (Å²)")
        ax9.set_ylabel("MUT SASA (Å²)")
        ax9.legend(fontsize=9)
    ax9.set_title("SASA: WT vs MUT", fontsize=13, fontweight="bold")
    ax9.grid(alpha=0.3)

    # Radar for top matched pair
    ax10 = fig.add_subplot(gs[3, 1], polar=True)
    if matched:
        top = matched[0]
        radar_labels = ["Score", "Druggab.", "Volume\n(norm)", "Hydrophob.",
                        "Polarity", "SASA\n(norm)", "Entropy", "EC"]
        wt_d = top["wt"].descriptors
        mut_d = top["mut"].descriptors
        max_vol = max(wt_d.volume, mut_d.volume, 1)
        max_sasa = max(wt_d.total_sasa, mut_d.total_sasa, 1)

        # Get extra data if available
        wt_ent = 0.5
        mut_ent = 0.5
        wt_ec = 0.5
        mut_ec = 0.5
        if wt_extras:
            wi = next((i for i, p in enumerate(wt_pockets)
                       if p.pocket_id == top["wt"].pocket_id), None)
            if wi is not None and wi < len(wt_extras):
                wt_ent = wt_extras[wi].get("entropy", {}).get("normalised_entropy", 0.5)
                wt_ec = wt_extras[wi].get("ec", {}).get("ec_score", 0.5)
        if mut_extras:
            mi = next((i for i, p in enumerate(mut_pockets)
                       if p.pocket_id == top["mut"].pocket_id), None)
            if mi is not None and mi < len(mut_extras):
                mut_ent = mut_extras[mi].get("entropy", {}).get("normalised_entropy", 0.5)
                mut_ec = mut_extras[mi].get("ec", {}).get("ec_score", 0.5)

        wt_vals = [
            wt_d.score, wt_d.druggability, wt_d.volume / max_vol,
            (wt_d.hydrophobicity_score + 5) / 10,
            wt_d.polarity_score / max(wt_d.polarity_score, mut_d.polarity_score, 1),
            wt_d.total_sasa / max_sasa,
            wt_ent, wt_ec,
        ]
        mut_vals = [
            mut_d.score, mut_d.druggability, mut_d.volume / max_vol,
            (mut_d.hydrophobicity_score + 5) / 10,
            mut_d.polarity_score / max(wt_d.polarity_score, mut_d.polarity_score, 1),
            mut_d.total_sasa / max_sasa,
            mut_ent, mut_ec,
        ]
        angles = np.linspace(0, 2 * np.pi, len(radar_labels), endpoint=False).tolist()
        wt_vals += wt_vals[:1]
        mut_vals += mut_vals[:1]
        angles += angles[:1]
        ax10.plot(angles, wt_vals, "o-", color=PALETTE["wt"], linewidth=2, label="WT")
        ax10.fill(angles, wt_vals, alpha=0.1, color=PALETTE["wt"])
        ax10.plot(angles, mut_vals, "o-", color=PALETTE["mut"], linewidth=2, label="MUT")
        ax10.fill(angles, mut_vals, alpha=0.1, color=PALETTE["mut"])
        ax10.set_xticks(angles[:-1])
        ax10.set_xticklabels(radar_labels, fontsize=8)
        ax10.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)
        ax10.set_title(f"Top Pair: P{top['wt'].pocket_id}↔P{top['mut'].pocket_id}",
                       fontsize=11, fontweight="bold", pad=20)

    # ---- Panel 11: Statistical significance summary -------------------------
    ax11 = fig.add_subplot(gs[3, 2])
    ax11.axis("off")
    if stats:
        stat_lines = ["STATISTICAL TESTS", "─" * 28]
        for metric, vals in list(stats.items())[:6]:
            p_str = ""
            if "mann_whitney_p" in vals:
                p = vals["mann_whitney_p"]
                sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
                p_str = f"  p={p:.4f} {sig}"
            cd_str = ""
            if "cliffs_delta" in vals:
                cd = vals["cliffs_delta"]
                cd_str = f"\n  Cliff's d={cd:+.3f}"
            stat_lines.append(f"{metric}: {p_str}{cd_str}")

        ax11.text(0.05, 0.95, "\n".join(stat_lines),
                  transform=ax11.transAxes, fontsize=9, va="top",
                  fontfamily="monospace",
                  bbox=dict(boxstyle="round,pad=0.5", fc="#eee",
                            ec="#bbb", alpha=0.95))
    ax11.set_title("Statistical Tests", fontsize=13, fontweight="bold")

    path = os.path.join(save_dir, "enhanced_dashboard.png")
    plt.savefig(path, dpi=200, bbox_inches="tight", facecolor="#fafafa")
    plt.show()
    plt.close(fig)
    print(f"   ✅ Enhanced dashboard saved: {path}")
    return path


# =============================================================================
# Integration helper — compute all enhanced metrics for a pocket list
# =============================================================================

def compute_enhanced_metrics(pockets: list, label: str = "") -> list[dict]:
    """
    Compute electrostatic complementarity, entropy, and residue interaction
    network for each pocket. Returns a list of dicts (one per pocket).
    """
    extras = []
    for i, p in enumerate(pockets):
        # EC
        ec = compute_electrostatic_complementarity(p.atm_file) if p.atm_file else {}

        # Entropy
        ent = compute_pocket_entropy(p.residues)

        # Network
        net = compute_residue_contact_network(p.atm_file) if p.atm_file else {}

        extras.append({"ec": ec, "entropy": ent, "network": net})

        if i < 3 and label:
            print(f"   {label} P{p.pocket_id}: "
                  f"EC={ec.get('ec_score', 0):.3f}  "
                  f"H={ent.get('normalised_entropy', 0):.3f}  "
                  f"net_dens={net.get('density', 0):.3f}")

    return extras


# =============================================================================
# Master enhanced analysis function
# =============================================================================

def run_enhanced_analysis(
    wt_results,
    mut_results,
    matched: list[dict],
    wt_only: list,
    mut_only: list,
    stats: dict,
    resistance=None,
    save_dir: str = ".",
    include_summary_plots: bool = False,
):
    """
    Run all enhanced analyses and generate novel visualizations.
    Call this after the base pipeline has completed.

    Parameters
    ----------
    wt_results, mut_results : StructureResults
        Results from the base pipeline.
    matched : list[dict]
        Matched pocket pairs.
    wt_only, mut_only : list[Pocket]
        Unmatched pockets.
    stats : dict
        Statistical test results.
    resistance : ResistancePrediction, optional
        Resistance prediction from base pipeline.
    save_dir : str
        Directory for output files.
    """
    os.makedirs(save_dir, exist_ok=True)

    print("\n" + "=" * 80)
    print("🧬 ENHANCED ANALYSIS MODULE")
    print("=" * 80)

    # ---- 1. Compute enhanced metrics ----------------------------------------
    print("\n📊 Computing enhanced pocket metrics...")
    wt_extras = compute_enhanced_metrics(wt_results.pockets, label="WT")
    mut_extras = compute_enhanced_metrics(mut_results.pockets, label="MUT")

    # ---- 2. Network disruption for matched pairs ----------------------------
    print("\n🔗 Computing network topology disruption...")
    disruption_scores = []
    for pair in matched[:10]:
        wt_pid = pair["wt"].pocket_id
        mut_pid = pair["mut"].pocket_id
        wi = next((i for i, p in enumerate(wt_results.pockets)
                    if p.pocket_id == wt_pid), None)
        mi = next((i for i, p in enumerate(mut_results.pockets)
                    if p.pocket_id == mut_pid), None)
        if wi is not None and mi is not None:
            wt_net = wt_extras[wi]["network"] if wi < len(wt_extras) else {}
            mut_net = mut_extras[mi]["network"] if mi < len(mut_extras) else {}
            disruption = compute_network_disruption(wt_net, mut_net)
            disruption_scores.append(disruption)
            print(f"   P{wt_pid}↔P{mut_pid}: disruption={disruption['disruption_score']:.3f}")

    # ---- 3. Bayesian resistance scoring ------------------------------------
    bayesian_result = None
    if resistance and not resistance.binding_site_lost:
        print("\n🎯 Computing Bayesian resistance score...")
        factors = {}
        if resistance.n_contact_residues_lost > 0:
            loss_frac = resistance.n_contact_residues_lost / max(
                resistance.n_contact_residues_lost +
                int(resistance.residue_conservation_pct), 1
            )
            factors["residue_loss"] = min(loss_frac * 2, 0.95)
        if resistance.delta_druggability < 0:
            factors["druggability_loss"] = min(abs(resistance.delta_druggability) * 2, 0.95)
        if resistance.contact_score_ratio < 1:
            factors["contact_loss"] = min(1 - resistance.contact_score_ratio, 0.95)
        if resistance.n_steric_clashes > 0:
            factors["steric_clashes"] = min(resistance.steric_clash_fraction * 3, 0.95)
        if abs(resistance.delta_volume_pct) > 10:
            factors["volume_change"] = min(abs(resistance.delta_volume_pct) / 100, 0.95)
        if abs(resistance.delta_hydrophobicity) > 0.5:
            factors["hydrophobicity_shift"] = min(
                abs(resistance.delta_hydrophobicity) / 5, 0.95
            )
        if disruption_scores:
            factors["network_disruption"] = disruption_scores[0]["disruption_score"]

        if factors:
            bayesian_result = bayesian_resistance_score(factors)
            print(f"   Bayesian resistance probability: "
                  f"{bayesian_result['resistance_probability']:.3f}")
        else:
            print("   No significant factors for Bayesian scoring")

    # ---- 4. Confidence estimation -------------------------------------------
    print("\n🎯 Computing evidence confidence...")
    evidence_streams = {}
    if resistance:
        evidence_streams["structural_change"] = abs(resistance.delta_score)
        evidence_streams["druggability_shift"] = abs(resistance.delta_druggability)
        evidence_streams["contact_disruption"] = abs(1 - resistance.contact_score_ratio)
        evidence_streams["volume_change"] = abs(resistance.delta_volume_pct) / 100
        evidence_streams["steric_clashes"] = resistance.steric_clash_fraction
        if disruption_scores:
            evidence_streams["network_disruption"] = disruption_scores[0]["disruption_score"]

    confidence_result = compute_evidence_confidence(evidence_streams)
    print(f"   Confidence: {confidence_result['confidence_class']} "
          f"({confidence_result['n_informative']}/{confidence_result['n_total_streams']} "
          f"informative streams)")

    # ---- 5. Novel Visualisations -------------------------------------------
    print("\n🎨 Generating novel visualisations...")

    # 5a. Sankey pocket fate (optional)
    if include_summary_plots:
        print("\n   --- Sankey Pocket Fate ---")
        plot_sankey_pocket_fate(matched, wt_only, mut_only, save_dir)

    # 5b. Waterfall resistance decomposition
    if bayesian_result and bayesian_result.get("factor_contributions"):
        print("\n   --- Waterfall Resistance Decomposition ---")
        plot_waterfall_resistance(
            bayesian_result["factor_contributions"],
            bayesian_result["resistance_probability"],
            save_dir,
        )

    # 5c. Residue interaction network
    if wt_extras and mut_extras:
        print("\n   --- Residue Interaction Network ---")
        # Use top matched pair's pockets
        if matched:
            wt_pid = matched[0]["wt"].pocket_id
            mut_pid = matched[0]["mut"].pocket_id
            wi = next((i for i, p in enumerate(wt_results.pockets)
                        if p.pocket_id == wt_pid), 0)
            mi = next((i for i, p in enumerate(mut_results.pockets)
                        if p.pocket_id == mut_pid), 0)
            wt_net = wt_extras[wi]["network"] if wi < len(wt_extras) else {}
            mut_net = mut_extras[mi]["network"] if mi < len(mut_extras) else {}
            plot_residue_network(
                wt_net, mut_net, save_dir,
                title=f"Residue Contact Network — P{wt_pid} (WT) vs P{mut_pid} (MUT)",
            )

    # 5d. Fingerprint heatmap
    print("\n   --- Pocket Fingerprint Heatmap ---")
    plot_fingerprint_heatmap(
        wt_results.pockets, mut_results.pockets,
        wt_extras=wt_extras, mut_extras=mut_extras,
        save_dir=save_dir,
    )

    # 5e. PCA landscape
    print("\n   --- PCA Mutation Landscape ---")
    plot_pca_landscape(
        wt_results.pockets, mut_results.pockets, matched,
        wt_extras=wt_extras, mut_extras=mut_extras,
        save_dir=save_dir,
    )

    # 5f. Enhanced dashboard (optional)
    if include_summary_plots:
        print("\n   --- Enhanced Summary Dashboard ---")
        plot_enhanced_dashboard(
            wt_results.pockets, mut_results.pockets,
            matched, wt_only, mut_only, stats,
            resistance=resistance,
            bayesian_result=bayesian_result,
            confidence_result=confidence_result,
            wt_extras=wt_extras, mut_extras=mut_extras,
            save_dir=save_dir,
        )

    print("\n" + "=" * 80)
    print("✅ ENHANCED ANALYSIS COMPLETE!")
    print("=" * 80)
    print(f"\n📁 Enhanced outputs saved to: {save_dir}")
    if include_summary_plots:
        print("   • sankey_pocket_fate.png")
    if bayesian_result:
        print("   • waterfall_resistance.png")
    print("   • residue_interaction_network.png")
    print("   • pocket_fingerprint_heatmap.png")
    print("   • pca_mutation_landscape.png")
    if include_summary_plots:
        print("   • enhanced_dashboard.png")

    return {
        "wt_extras": wt_extras,
        "mut_extras": mut_extras,
        "disruption_scores": disruption_scores,
        "bayesian_result": bayesian_result,
        "confidence_result": confidence_result,
    }
