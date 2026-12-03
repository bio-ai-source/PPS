"""Step 1. Read the RPE1-FUCCI scEU-seq tables of GSE128365 and write compact inputs.

Pre-specified choices (fixed before any cell-cycle structure was examined):

* Expression is the TOTAL UMI count of a gene in a cell: labeled + unlabeled, spliced +
  unspliced. This is what an ordinary scRNA-seq assay records; the labeled/unlabeled
  split depends on the pulse length and is not used.
* Cells: all 5,422 cells of the deposited table (the authors' filtered set: >= 2,336
  UMIs and >= 1,094 detected genes per cell); no further filtering.
* Genes for the transcriptome-only plane: the 43 S-phase and 54 G2/M genes of Tirosh
  et al. (2016) as distributed with the Seurat/scanpy cell-cycle vignette, mapped to
  Ensembl identifiers through HGNC approved, previous and alias symbols. Genes absent
  from the deposited table are dropped (and listed).
* Halves for split-sample checks: cells ordered by SHA-256('pps-seq-rpe1:' + cell id)
  and cut in two.

Outputs (derived/, small, read by every later step):
  cells.csv.gz            one row per cell: plate, condition, well, total UMI, detected
                          genes, labeled fraction, the two index-sort FUCCI intensities,
                          the published cell-cycle position, half
  cell-cycle-genes.csv    list symbol -> HGNC symbol -> Ensembl id, set, present
  cc-counts.csv.gz        total UMI counts of the present cell-cycle genes (cells x genes)
  qc-summary.csv          totals by condition and plate

    python -I prepare.py
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
DERIVED = HERE / "derived"
RESULTS = HERE / "results"
KINDS = ("unlabeled_spliced", "unlabeled_unspliced", "labeled_spliced", "labeled_unspliced")
PREFIX = "GSE128365_SupplementaryData_RPE1_"


def read_table(kind):
    """Genes x cells sparse matrix of one deposited UMI table."""
    blocks, genes, cells = [], [], None
    for chunk in pd.read_csv(DATA / f"{PREFIX}{kind}UMI.csv.gz", index_col=0, chunksize=1500):
        blocks.append(sp.csr_matrix(chunk.to_numpy(np.float64)))
        genes += chunk.index.astype(str).tolist()
        cells = chunk.columns.tolist() if cells is None else cells
        if chunk.columns.tolist() != cells:
            raise ValueError(f"cell columns differ within {kind}")
    return sp.vstack(blocks).tocsr(), genes, cells


def map_symbols(symbols):
    hgnc = pd.read_csv(DATA / "hgnc_complete_set.txt", sep="\t", dtype=str,
                       usecols=["symbol", "prev_symbol", "alias_symbol", "ensembl_gene_id"])
    hgnc = hgnc.dropna(subset=["ensembl_gene_id"])
    exact = dict(zip(hgnc.symbol, zip(hgnc.symbol, hgnc.ensembl_gene_id)))
    previous, alias = {}, {}
    for symbol, ensembl, prev, ali in zip(hgnc.symbol, hgnc.ensembl_gene_id, hgnc.prev_symbol, hgnc.alias_symbol):
        for target, field in ((previous, prev), (alias, ali)):
            if isinstance(field, str):
                for name in field.split("|"):
                    target.setdefault(name.strip(), []).append((symbol, ensembl))
    out = []
    for s in symbols:
        if s in exact:
            out.append((s, *exact[s], "approved"))
        elif len(previous.get(s, [])) == 1:
            out.append((s, *previous[s][0], "previous"))
        elif len(alias.get(s, [])) == 1:
            out.append((s, *alias[s][0], "alias"))
        else:
            out.append((s, "", "", "unmapped"))
    return out


def half(cell):
    return "A" if int(hashlib.sha256(("pps-seq-rpe1:" + cell).encode()).hexdigest(), 16) % 2 == 0 else "B"


def main(remap=False):
    mapping_file = DERIVED / "cell-cycle-genes.csv"
    if not remap:
        canonical = mapping_file.read_text(encoding="utf-8").encode("utf-8")
        if hashlib.sha256(canonical).hexdigest() != "8bf6ae732d88bfb307a3af038f21edb0ad4ab78576c0d58a98c41307b8df3f5a":
            raise ValueError("Restore the published derived/cell-cycle-genes.csv before preparing the counts.")
    DERIVED.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    tables = {kind: read_table(kind) for kind in KINDS}
    _, genes, cells = tables[KINDS[0]]
    for kind, (_, g, c) in tables.items():
        if g != genes or c != cells:
            raise ValueError(f"{kind}: gene or cell order differs from {KINDS[0]}")
    total = sum(m for m, _, _ in tables.values()).tocsr()
    if np.any(np.abs(total.data - np.round(total.data)) > 1e-9):
        raise ValueError("non-integer UMI counts")
    labeled = (tables["labeled_spliced"][0] + tables["labeled_unspliced"][0]).tocsr()

    meta = pd.read_csv(DATA / f"{PREFIX}metadata.csv.gz", index_col=0).T
    if meta.index.tolist() != cells:
        raise ValueError("metadata cells differ from count-table cells")
    umi = np.asarray(total.sum(axis=0)).ravel()
    detected = np.asarray((total > 0).sum(axis=0)).ravel()
    lab = np.asarray(labeled.sum(axis=0)).ravel()
    frame = pd.DataFrame({
        "cell": cells,
        "plate": meta["Plate_Id"].to_numpy(),
        "condition": meta["Condition_Id"].to_numpy(),
        "well": meta["Well_Id"].astype(float).astype(int).to_numpy(),
        "umi": umi.astype(int),
        "genes": detected.astype(int),
        "labeled_fraction": np.round(lab / umi, 6),
        "rfp_log10": meta["RFP_log10_corrected"].astype(float).to_numpy(),
        "gfp_log10": meta["GFP_log10_corrected"].astype(float).to_numpy(),
        "position": meta["Cell_cycle_possition"].astype(float).astype(int).to_numpy(),
        "relative_position": meta["Cell_cycle_relativePos"].astype(float).to_numpy(),
        "half": [half(c) for c in cells],
    })
    if not np.allclose(frame.relative_position, frame.position / 300):
        raise ValueError("relative position is not position / 300")
    frame.to_csv(DERIVED / "cells.csv.gz", index=False)

    row_of = {g: i for i, g in enumerate(genes)}
    if remap:
        symbols = [s.strip() for s in (DATA / "regev_lab_cell_cycle_genes.txt").read_text().splitlines() if s.strip()]
        if len(symbols) != 97:
            raise ValueError("expected 97 cell-cycle genes")
        listing = pd.DataFrame([
            dict(listed_symbol=listed, hgnc_symbol=symbol, ensembl_gene_id=ensembl, mapping=how,
                 set="S" if k < 43 else "G2M", present=int(ensembl in row_of))
            for k, (listed, symbol, ensembl, how) in enumerate(map_symbols(symbols))
        ])
        listing.to_csv(mapping_file, index=False)
    else:
        listing = pd.read_csv(mapping_file, keep_default_na=False)
        if len(listing) != 97 or not np.array_equal(listing.present, listing.ensembl_gene_id.isin(row_of)):
            raise ValueError("The published 97-gene map does not match the raw GEO count tables.")
    present = listing[listing.present == 1]
    counts = total[[row_of[e] for e in present.ensembl_gene_id]].T.toarray().astype(int)
    cc = pd.DataFrame(counts, columns=present.hgnc_symbol.tolist())
    cc.insert(0, "cell", cells)
    cc.to_csv(DERIVED / "cc-counts.csv.gz", index=False)

    rows = []
    for key in ("condition", "plate"):
        for value, part in frame.groupby(key):
            rows.append(dict(grouping=key, value=value, cells=len(part), median_umi=float(part.umi.median()),
                             median_genes=float(part.genes.median()),
                             median_labeled_fraction=float(part.labeled_fraction.median())))
    rows.append(dict(grouping="all", value="all", cells=len(frame), median_umi=float(np.median(umi)),
                     median_genes=float(np.median(detected)), median_labeled_fraction=float(np.median(lab / umi))))
    pd.DataFrame(rows).to_csv(RESULTS / "qc-summary.csv", index=False)
    print(f"{len(cells)} cells, {len(genes)} genes; total UMI median {np.median(umi):.0f} "
          f"(range {umi.min():.0f}-{umi.max():.0f}); detected genes median {np.median(detected):.0f}")
    print(f"cell-cycle genes present: {int(listing.present.sum())} of 97 "
          f"(missing: {', '.join(listing.loc[listing.present == 0, 'listed_symbol'])})")
    print(f"halves: {dict(frame.half.value_counts())}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remap-annotations", action="store_true",
                        help="regenerate the gene map from the historical annotation files")
    main(parser.parse_args().remap_annotations)
