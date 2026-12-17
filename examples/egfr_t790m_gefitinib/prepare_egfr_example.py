"""Download and align the EGFR T790M gefitinib benchmark PDB structures.

Structures from RCSB PDB:
  - 2ITY (Chain A): EGFR kinase domain bound to gefitinib (drug reference)
  - 2GS7 (Chain A): Inactive wild-type EGFR kinase domain
  - 2JIT (Chain A): EGFR T790M resistance mutant kinase domain

Outputs aligned Chain A structures ready for PODCAST:
  - wt_egfr_aligned.pdb
  - mutant_egfr_aligned.pdb
  - reference_egfr_gefitinib.pdb
"""

from __future__ import annotations

import argparse
import os
import urllib.request
from Bio.PDB import PDBIO, PDBParser, Select, Superimposer


def download_pdb(pdb_id: str, download_dir: str) -> str:
    """Download a PDB file from RCSB if not already present."""
    filename = os.path.join(download_dir, f"{pdb_id}.pdb")
    if not os.path.exists(filename):
        print(f"Downloading {pdb_id} from RCSB PDB...")
        url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
        urllib.request.urlretrieve(url, filename)
    return filename


class ChainSelect(Select):
    """BioPython PDBIO selector retaining only a single chain."""

    def __init__(self, chain_id: str):
        self.chain_id = chain_id

    def accept_chain(self, chain) -> int:
        return 1 if chain.get_id() == self.chain_id else 0


def get_matched_atoms(ref_model, target_model, chain_id: str = "A"):
    """Collect matching C-alpha atoms across two PDB models on *chain_id*."""
    ref_atoms = []
    target_atoms = []

    ref_chain = ref_model[chain_id]
    target_chain = target_model[chain_id]

    for ref_res in ref_chain:
        res_id = ref_res.get_id()
        if target_chain.has_id(res_id):
            target_res = target_chain[res_id]
            if "CA" in ref_res and "CA" in target_res:
                ref_atoms.append(ref_res["CA"])
                target_atoms.append(target_res["CA"])

    return ref_atoms, target_atoms


def prepare_egfr_structures(outdir: str, keep_raw: bool = False) -> None:
    """Download, align, and export Chain A EGFR test structures."""
    os.makedirs(outdir, exist_ok=True)
    raw_dir = outdir if keep_raw else os.path.join(outdir, "_raw_pdb_cache")
    os.makedirs(raw_dir, exist_ok=True)

    parser = PDBParser(QUIET=True)
    io = PDBIO()

    ref_file = download_pdb("2ITY", raw_dir)
    wt_file = download_pdb("2GS7", raw_dir)
    mut_file = download_pdb("2JIT", raw_dir)

    print("Parsing structures...")
    ref_struct = parser.get_structure("2ITY", ref_file)
    wt_struct = parser.get_structure("2GS7", wt_file)
    mut_struct = parser.get_structure("2JIT", mut_file)

    ref_model = ref_struct[0]
    wt_model = wt_struct[0]
    mut_model = mut_struct[0]

    sup = Superimposer()

    print("Aligning Wild-Type (2GS7) to Reference (2ITY)...")
    ref_atoms, wt_atoms = get_matched_atoms(ref_model, wt_model, "A")
    sup.set_atoms(ref_atoms, wt_atoms)
    sup.apply(wt_model.get_atoms())
    print(f"  RMSD: {sup.rms:.3f} A over {len(wt_atoms)} CA atoms")

    print("Aligning Mutant T790M (2JIT) to Reference (2ITY)...")
    ref_atoms, mut_atoms = get_matched_atoms(ref_model, mut_model, "A")
    sup.set_atoms(ref_atoms, mut_atoms)
    sup.apply(mut_model.get_atoms())
    print(f"  RMSD: {sup.rms:.3f} A over {len(mut_atoms)} CA atoms")

    ref_out = os.path.join(outdir, "reference_egfr_gefitinib.pdb")
    wt_out = os.path.join(outdir, "wt_egfr_aligned.pdb")
    mut_out = os.path.join(outdir, "mutant_egfr_aligned.pdb")

    print("\nSaving aligned Chain A structures...")
    io.set_structure(ref_struct)
    io.save(ref_out, ChainSelect("A"))
    print(f"  Saved {ref_out}")

    io.set_structure(wt_struct)
    io.save(wt_out, ChainSelect("A"))
    print(f"  Saved {wt_out}")

    io.set_structure(mut_struct)
    io.save(mut_out, ChainSelect("A"))
    print(f"  Saved {mut_out}")

    if not keep_raw:
        for fpath in (ref_file, wt_file, mut_file):
            if os.path.exists(fpath):
                os.remove(fpath)
        if os.path.isdir(raw_dir) and not os.listdir(raw_dir):
            os.rmdir(raw_dir)

    print("\nDone! Run PODCAST locally with:")
    print(
        f"  python podcast_pipeline.py --wt {wt_out} --mut {mut_out} "
        f"--ref {ref_out} --drug IRE"
    )


def main() -> None:
    default_outdir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(
        description="Download and align EGFR T790M benchmark PDB structures."
    )
    parser.add_argument(
        "--outdir",
        default=default_outdir,
        help="Directory to write aligned PDB files (default: script directory)",
    )
    parser.add_argument(
        "--keep-raw",
        action="store_true",
        help="Keep raw downloaded 2ITY.pdb, 2GS7.pdb, and 2JIT.pdb files",
    )
    args = parser.parse_args()
    prepare_egfr_structures(outdir=os.path.abspath(args.outdir), keep_raw=args.keep_raw)


if __name__ == "__main__":
    main()
