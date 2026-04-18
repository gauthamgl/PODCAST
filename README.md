# PODCAST — Mutation-Driven Drug Resistance Analysis

## What it does
PODCAST is an end-to-end computational pipeline that compares 
wild-type and mutant protein structures to identify drug resistance 
mechanisms at atomic resolution. It detects druggable binding pockets, 
performs molecular docking, and statistically evaluates how mutations 
alter drug-binding capacity across matched pocket pairs.

## Key finding
Applied to fluoroquinolone resistance analysis:
- Detected 80% pocket collapse (185 → 36 pockets) in mutant structures
- Complete abolition of the primary drug-binding site confirmed
- Validated across 35 Hungarian-matched wild-type/mutant pocket pairs
- Dominant resistance mechanism identified at atomic resolution

## Pipeline overview
1. Pocket detection — fpocket
2. Molecular docking — AutoDock Vina
3. Pocket matching — Hungarian algorithm
4. Statistical testing — BH-corrected Mann-Whitney tests

## Input / Output
**Input:** Wild-type and mutant protein structures (.pdb files)

**Output:** 
- Ranked pocket comparison table
- Docking scores per pocket pair
- Statistical significance of pocket collapse
- Drug resistance prediction per mutation

## How to Run

The pipeline runs entirely in Google Colab across 2 cells.

### Cell 1 — Install Dependencies

Run this cell first. It automatically installs:
- **System tools:** fpocket, openbabel, build-essential
- **Core Python:** biopython, MDAnalysis, py3Dmol, numpy, pandas,
  matplotlib, seaborn, scipy, tqdm
- **Chemistry:** rdkit, openmm, pdbfixer

The cell verifies each installation and prints ✅/❌ for every package.
If openmm/pdbfixer fail via pip, it automatically falls back to conda.

> ⚠️ If installation fails: Runtime → Restart Runtime → re-run Cell 1

---

### Cell 2 — Run the Pipeline

**In Google Colab (interactive mode):**
1. Run Cell 2
2. When prompted, upload your **Wild-Type PDB file**
3. When prompted, upload your **Mutant PDB file**
4. Optionally enter a **SMILES string** for drug docking (or press
   Enter to skip)

The pipeline auto-detects drug ligands from HETATM records in the PDB.

**From command line (local use):**
```bash
# Basic comparison
python podcast.py --wt wild_type.pdb --mut mutant.pdb

# With known drug (e.g. imatinib = STI in PDB)
python podcast.py --wt wt.pdb --mut mut.pdb --drug STI

# With SMILES for docking
python podcast.py --wt wt.pdb --mut mut.pdb \
  --smiles "CC1=C(C=C(C=C1)NC2=NC=CC(=N2)..."

# With known binding residues
python podcast.py --wt wt.pdb --mut mut.pdb \
  --binding-residues "A:271,A:315,A:381"

# Skip docking (faster)
python podcast.py --wt wt.pdb --mut mut.pdb --no-docking

# All options
python podcast.py --wt wt.pdb --mut mut.pdb \
  --drug STI \
  --smiles "YOUR_SMILES_HERE" \
  --binding-residues "A:271,A:315" \
  --exhaustiveness 16 \
  --outdir my_results \
  --threshold 0.35
```



### What the pipeline outputs

| File | Contents |
|------|----------|
| `matched_pockets.csv` | All WT↔MUT matched pairs with similarity scores |
| `lost_pockets.csv` | Pockets present in WT but abolished in mutant |
| `gained_pockets.csv` | New pockets that appear only in mutant |
| `residue_diff.csv` | Residue-level conservation per matched pair |
| `statistical_tests.csv` | Mann-Whitney U, KS test, Cliff's delta, BH correction |
| `drug_resistance_prediction.csv` | Resistance score, class, and mechanisms |
| `docking_results.csv` | AutoDock Vina affinities, ΔΔG, fold-change |
| `comparison_report.txt` | Full text summary of all findings |
| `pocket_comparison_full.png` | 11-panel comparison figure |
| `drug_resistance_analysis.png` | Resistance gauge, radar, contact scores |
| `docking_analysis.png` | WT vs MUT docking affinity comparison |



### Pipeline sections (runs automatically)


Section 0 → Install/verify fpocket and scipy
Section 1 → Run fpocket on both structures
Section 2 → Hungarian algorithm pocket matching
Section 2.5 → Drug-binding site identification + resistance prediction
Section 3 → Statistical tests + permutation test + bootstrap CI
Section 4 → Export all CSVs and text report
Section 5 → Generate all figures + 3D visualisation
Section 6 → Biological interpretation (printed summary)
Section 7 → Auto-download all outputs (Colab only)

Full notebook: [link to your Colab here]

## Requirements
- Google Colab (free tier sufficient)
- fpocket
- AutoDock Vina
- Python 3.x
- pandas, numpy, scipy, matplotlib

## Status
Currently applied to fluoroquinolone resistance in [protein/organism name].
Generalisable to any wild-type/mutant protein pair.
