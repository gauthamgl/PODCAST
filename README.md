# PODCAST

**Pocket-Oriented Drug-resistance Computational Analysis and Structural Tool** — an end-to-end structural bioinformatics pipeline that compares wild-type and mutant protein 3D structures, maps drug-binding cavities against a reference ligand, scores mutation-driven drug resistance, and optionally verifies affinity changes with AutoDock Vina docking.

[**Open in Google Colab**](https://colab.research.google.com/github/gauthamgl/PODCAST/blob/main/PODCAST_Colab_Pipeline.ipynb) · [**View the source**](https://github.com/gauthamgl/PODCAST) · [**Methodology & future directions**](docs/methodology_and_future_directions.md)

## What it does

- **3-structure reference-ligand workflow (and 2-structure fallback):** Accepts a wild-type PDB (`--wt`), a mutant PDB (`--mut`), and an optional co-crystallized reference PDB (`--ref`) so apo WT/mutant structures can be evaluated using a drug pose from a separate reference structure (or directly from WT when `--ref` is omitted).
- **Optimal pocket matching:** Detects surface cavities with `fpocket`, extracts 20+ cavity descriptors and `.pqr` alpha-sphere statistics, and solves global one-to-one WT-to-mutant pocket pairing using the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`) over a 7-component similarity metric.
- **Mechanistic drug-resistance prediction:** Auto-detects drug-like `HETATM` ligands, maps the drug-binding pocket via heavy-atom contacts, and evaluates pocket abolition vs. alteration across residue loss, druggability shifts, volume changes, contact score disruption, steric clashes, and shape complementarity.
- **Enhanced network & Bayesian scoring:** Computes pocket Shannon entropy, electrostatic complementarity proxies, residue interaction network (RIN) topology disruption, Bayesian log-odds resistance probabilities, and multi-stream evidence confidence (`enhanced_scoring.py`).
- **Comparative docking & statistics:** Optionally runs AutoDock Vina (`Meeko` / `RDKit` / `OpenBabel`) on WT vs. mutant binding pockets to compute $\Delta\Delta G$ and $K_d$ fold-change, paired with Benjamini–Hochberg-corrected Mann–Whitney U tests, Cliff's delta, Cohen's $d$, permutation tests, and bootstrap confidence intervals.

## How it is made

The pipeline is implemented as two pure-Python modules (`podcast_pipeline.py` and `enhanced_scoring.py`) packaged together in [`PODCAST_Colab_Pipeline.ipynb`](PODCAST_Colab_Pipeline.ipynb) for zero-setup Google Colab execution and runnable directly from the command line for local workflows.

`podcast_pipeline.py` handles PDB cleaning (retaining `ATOM` records, primary altlocs, and Model 1), `fpocket` subprocess execution, structure-aware residue alignment (handling shifted residue numbering between structures), weighted bipartite pocket matching (`0.20` spatial proximity, `0.25` aligned residue Jaccard, `0.15` amino-acid Tanimoto, `0.10` volume overlap, `0.10` druggability similarity, `0.10` descriptor cosine similarity, and `0.10` residue-count similarity), resistance classification, statistical testing, and optional AutoDock Vina re-docking.

`enhanced_scoring.py` computes per-pocket physicochemical and contact-graph topology descriptors, evaluates WT-vs-mutant network disruption using degree-distribution Jensen–Shannon divergence and hub conservation, performs Bayesian log-odds resistance aggregation, and generates publication-ready diagnostic figures.

## Run in Google Colab

1. Open [`PODCAST_Colab_Pipeline.ipynb`](PODCAST_Colab_Pipeline.ipynb) in Google Colab.
2. Run **Step 1: Install Dependencies** (`fpocket`, `openbabel`, `autodock-vina`, and Python packages).
3. Run **Step 2: Load Enhanced Scoring & Visualization Module**.
4. Run **Step 3: Run PODCAST Drug-Resistance Pipeline** and upload:
   - **Wild-Type PDB** (e.g., `examples/egfr_t790m_gefitinib/wt_egfr_aligned.pdb`)
   - **Mutant PDB** (e.g., `examples/egfr_t790m_gefitinib/mutant_egfr_aligned.pdb`)
   - **Reference PDB with ligand** (optional — e.g., `examples/egfr_t790m_gefitinib/reference_egfr_gefitinib.pdb`; cancel to extract the ligand from Wild-Type PDB)
   - **Optional SMILES string** for AutoDock Vina docking (or press Enter to use the PDB ligand / skip)

## Run locally

### Prerequisites

- **Python:** 3.10+
- **Required system binary:** `fpocket` (on Ubuntu/Debian: `sudo apt-get install -y fpocket`; on macOS/Linux via Conda: `conda install -c conda-forge fpocket`)
- **Optional docking binaries:** `autodock-vina` (`vina`) and `openbabel` (`obabel`)

Install Python dependencies:

```bash
pip install -r requirements.txt
```

### Example: EGFR T790M resistance to gefitinib (`2GS7` / `2JIT` / `2ITY`)

Pre-aligned Chain A structures are included in [`examples/egfr_t790m_gefitinib/`](examples/egfr_t790m_gefitinib/):

```bash
python podcast_pipeline.py \
  --wt examples/egfr_t790m_gefitinib/wt_egfr_aligned.pdb \
  --mut examples/egfr_t790m_gefitinib/mutant_egfr_aligned.pdb \
  --ref examples/egfr_t790m_gefitinib/reference_egfr_gefitinib.pdb \
  --drug IRE \
  --outdir pocket_results
```

To skip AutoDock Vina docking (faster pocket + network analysis only):

```bash
python podcast_pipeline.py \
  --wt examples/egfr_t790m_gefitinib/wt_egfr_aligned.pdb \
  --mut examples/egfr_t790m_gefitinib/mutant_egfr_aligned.pdb \
  --ref examples/egfr_t790m_gefitinib/reference_egfr_gefitinib.pdb \
  --drug IRE \
  --no-docking \
  --outdir pocket_results
```

If your wild-type PDB already contains the co-crystallized ligand, omit `--ref`:

```bash
python podcast_pipeline.py --wt wt_with_ligand.pdb --mut mutant.pdb --drug STI
```

To regenerate the EGFR example structures from RCSB PDB (requires network access to `files.rcsb.org`):

```bash
python examples/egfr_t790m_gefitinib/prepare_egfr_example.py
```

### Key CLI options

| Flag | Description |
|---|---|
| `--wt` | Wild-type protein `.pdb` file (required) |
| `--mut` | Mutant protein `.pdb` file (required) |
| `--ref` | Reference `.pdb` with co-crystallized ligand (optional; defaults to `--wt`) |
| `--drug` | 3-letter ligand residue name in `HETATM` records (e.g., `IRE`, `STI`; auto-detected if omitted) |
| `--binding-residues` | Comma-separated residue IDs (e.g., `A:790,A:793,A:855`) if no ligand is present |
| `--smiles` | Ligand SMILES string for AutoDock Vina docking (overrides PDB-extracted ligand) |
| `--exhaustiveness` | AutoDock Vina search exhaustiveness (default: `8`) |
| `--no-docking` | Skip AutoDock Vina docking |
| `--threshold` | Minimum aggregate similarity for Hungarian pocket matching (default: `0.35`) |
| `--outdir` | Output directory (default: `pocket_results`) |
| `--all-plots` | Also export `pocket_comparison_full.png`, `sankey_pocket_fate.png`, and `enhanced_dashboard.png` |

## Pipeline outputs

| File | Contents |
|---|---|
| `matched_pockets.csv` | Hungarian-matched WT/mutant pocket pairs, similarity components, and impact scores |
| `lost_pockets.csv` | Pockets detected in wild-type only |
| `gained_pockets.csv` | Pockets newly formed in mutant only |
| `residue_diff.csv` | Shared, lost, and gained lining residues for each matched pair |
| `statistical_tests.csv` | Mann–Whitney U (with Benjamini–Hochberg adjustment), KS tests, and Cliff's delta |
| `drug_resistance_prediction.csv` | Resistance score, class, confidence, and structural mechanisms |
| `docking_results.csv` | AutoDock Vina WT/mutant affinities, $\Delta\Delta G$, and $K_d$ fold-change (when docking runs) |
| `comparison_report.txt` | Full text summary across matching, statistics, resistance, and docking |
| `drug_resistance_analysis.png` | Resistance gauge, factor breakdown, contact ratio, and mechanisms |
| `waterfall_resistance.png` | Cumulative Bayesian resistance factor decomposition |
| `residue_interaction_network.png` | Side-by-side WT and mutant intra-pocket residue contact networks |
| `pocket_fingerprint_heatmap.png` | Hierarchically clustered 10-feature pocket fingerprints |
| `pca_mutation_landscape.png` | PCA projection of pocket space with WT-to-mutant shift vectors |
| `docking_analysis.png` | WT vs. mutant AutoDock Vina affinity comparison (when docking runs) |

## Network & external dependencies

- **Google Colab setup cell:** downloads `apt` packages (`fpocket`, `openbabel`, `autodock-vina`) and `pip` packages (`biopython`, `py3Dmol`, `rdkit`, `meeko`, `vina`, etc.) on first run.
- **Local `fpocket` fallback:** if `fpocket` is missing on Linux, `podcast_pipeline.py` can attempt `apt-get` or cloning `https://github.com/Discngine/fpocket.git` to build from source; on macOS, install `fpocket` manually (e.g., via Conda) before running.
- **Example preparation script:** `prepare_egfr_example.py` downloads `2ITY`, `2GS7`, and `2JIT` from `https://files.rcsb.org/download/`.

## Project structure

```text
PODCAST/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── PODCAST_Colab_Pipeline.ipynb            # 3-step Google Colab / Jupyter notebook
├── podcast_pipeline.py                     # Standalone CLI pipeline
├── enhanced_scoring.py                     # Network topology, Bayesian scoring & visualizations
├── docs/
│   └── methodology_and_future_directions.md
└── examples/
    └── egfr_t790m_gefitinib/
        ├── prepare_egfr_example.py         # Downloads & aligns 2ITY, 2GS7, 2JIT
        ├── wt_egfr_aligned.pdb             # Aligned wild-type EGFR kinase (2GS7, chain A)
        ├── mutant_egfr_aligned.pdb         # Aligned T790M mutant EGFR (2JIT, chain A)
        └── reference_egfr_gefitinib.pdb    # Aligned gefitinib-bound reference (2ITY, chain A)
```

## License & attribution

Released under the [MIT License](LICENSE). Built with [`fpocket`](https://github.com/Discngine/fpocket), [AutoDock Vina](https://vina.scripps.edu/), [Meeko](https://github.com/forlilab/Meeko), [RDKit](https://www.rdkit.org/), [BioPython](https://biopython.org/), [SciPy](https://scipy.org/), and [py3Dmol](https://3dmol.csb.pitt.edu/). Benchmark EGFR kinase structures (`2GS7`, `2ITY`, `2JIT`) originate from the [RCSB Protein Data Bank](https://www.rcsb.org/).
