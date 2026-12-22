"""Download the public inputs of the RPE1 sequencing analysis into seq-rpe1/data/.

* GEO GSE128365 (Battich et al. 2020, Science 367:1151): scEU-seq of RPE1-FUCCI cells,
  per-cell metadata with FACS index-sort FUCCI intensities, and labeled/unlabeled,
  spliced/unspliced UMI count tables.
* The 97 cell-cycle genes of Tirosh et al. 2016 (Science 352:189; 43 S-phase and 54
  G2/M genes in that order), regev_lab_cell_cycle_genes.txt inside the Seurat
  cell-cycle vignette archive that the scanpy cell-cycle how-to downloads. Only that
  member is extracted (to data/); the archive itself is kept for its checksum.

The archived data-checksums.csv records every input. The static files are verified
against it, while updates of the living HGNC table are reported separately.

    python -I fetch.py            # download (or verify) everything
    python -I fetch.py --verify   # only verify
"""
import argparse
import csv
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CHECKSUMS = HERE / "data-checksums.csv"
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE128nnn/GSE128365/suppl/"
FILES = {
    "GSE128365_SupplementaryData_RPE1_metadata.csv.gz": GEO,
    "GSE128365_SupplementaryData_RPE1_unlabeled_splicedUMI.csv.gz": GEO,
    "GSE128365_SupplementaryData_RPE1_unlabeled_unsplicedUMI.csv.gz": GEO,
    "GSE128365_SupplementaryData_RPE1_labeled_splicedUMI.csv.gz": GEO,
    "GSE128365_SupplementaryData_RPE1_labeled_unsplicedUMI.csv.gz": GEO,
    "cell_cycle_vignette_files.zip": "https://www.dropbox.com/s/3dby3bjsaf5arrw/",
    # HGNC complete set, used only to map the 97 symbols to Ensembl gene identifiers. It is
    # updated weekly, so a later download may differ; the mapping actually used is frozen
    # in derived/cell-cycle-genes.csv.
    "hgnc_complete_set.txt": "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/",
}
QUERY = {"cell_cycle_vignette_files.zip": "?dl=1"}
LIVING = {"hgnc_complete_set.txt"}
GENE_LIST = "regev_lab_cell_cycle_genes.txt"
AGENT = "Mozilla/5.0 (compatible; research-data-fetch/1.0)"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def recorded():
    with CHECKSUMS.open(newline="", encoding="utf-8") as stream:
        return {row["file"]: row for row in csv.DictReader(stream)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    known = recorded()
    if set(known) != set(FILES) | {GENE_LIST}:
        sys.exit("The RPE1 manifest does not match the expected input set.")
    for name, base in FILES.items():
        path = DATA / name
        url = base + name + QUERY.get(name, "")
        if not path.exists():
            if args.verify:
                sys.exit(f"missing {path}")
            request = urllib.request.Request(url, headers={"User-Agent": AGENT})
            with urllib.request.urlopen(request, timeout=300) as response:
                path.write_bytes(response.read())
        digest = sha256(path)
        if name in known and known[name]["sha256"] != digest:
            if name not in LIVING:
                sys.exit(f"checksum mismatch for {name}: {digest} != {known[name]['sha256']}")
            print(f"note: {name} differs from the recorded copy (a living file); "
                  "derived/cell-cycle-genes.csv keeps the mapping used in the paper")
        print(f"{name:66s} {path.stat().st_size:>10d}  {digest[:16]}")
    # Extract the gene list (one member, read as text only) from the vignette archive.
    genes = DATA / GENE_LIST
    if not genes.exists():
        if args.verify:
            sys.exit(f"missing {genes}")
        with zipfile.ZipFile(DATA / "cell_cycle_vignette_files.zip") as archive:
            member = next(m for m in archive.namelist() if m.rsplit("/", 1)[-1] == GENE_LIST)
            genes.write_bytes(archive.read(member))
    digest = sha256(genes)
    if GENE_LIST in known and known[GENE_LIST]["sha256"] != digest:
        sys.exit(f"checksum mismatch for {GENE_LIST}")
    print("RPE1 input check completed. The archived manifest is unchanged.")


if __name__ == "__main__":
    main()
