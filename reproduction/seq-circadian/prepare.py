"""Compact per-cell tables from the downloaded count matrices (needs data/; run once).

    python -I seq-circadian/prepare.py

Writes derived/scn-cells.csv.gz and derived/fly-cells.csv.gz: one row per cell passing
quality control, with sample, collection time, quality metrics, an a-priori marker class
and the raw counts of the pre-specified clock genes. Everything downstream starts here.

Pre-specified choices (fixed before any time-resolved statistic was computed)
------------------------------------------------------------------------------
Mouse SCN (Drop-seq, UMI counts, genes x cells):
  * quality control: >= 400 UMIs, >= 200 detected genes, mitochondrial fraction <= 10%;
  * marker class = the marker set with the largest mean log1p(CP10k) (ties or all zero:
    'unassigned'); neurons are the main analysis, all cells passing QC a sensitivity
    analysis;
  * clock genes: 18 core clock and clock-controlled genes listed in CLOCK_MOUSE.
Drosophila clock neurons (CEL-seq2, Clk856-GAL4 > EGFP sorted cells, one plate per sample):
  * ERCC spike-ins removed; quality control: >= 1,000 counts, >= 300 detected genes,
    mitochondrial fraction <= 30%; all cells passing QC are analysed;
  * clock genes: per, tim, vri, Pdp1, cwo, Clk, cry.
"""
import gzip
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
DERIVED = HERE / "derived"

CLOCK_MOUSE = ["Arntl", "Npas2", "Clock", "Cry1", "Cry2", "Per1", "Per2", "Per3", "Nr1d1", "Nr1d2",
               "Dbp", "Tef", "Hlf", "Nfil3", "Bhlhe40", "Bhlhe41", "Ciart", "Rorc"]
CLOCK_FLY = ["per", "tim", "vri", "Pdp1", "cwo", "Clk", "cry"]
MARKERS_MOUSE = {
    "neuron": ["Snap25", "Syt1", "Stmn2", "Syp", "Rbfox3"],
    "astrocyte": ["Gja1", "Aqp4", "Slc1a3", "Slc1a2", "Aldoc"],
    "oligodendrocyte": ["Mbp", "Plp1", "Mog", "Mobp", "Cldn11"],
    "OPC": ["Pdgfra", "Cspg4", "Vcan"],
    "microglia": ["Cx3cr1", "P2ry12", "Csf1r", "Hexb", "C1qa"],
    "endothelial": ["Cldn5", "Flt1", "Ly6c1", "Pecam1"],
    "ependymal": ["Foxj1", "Ccdc153", "Tmem212", "Rarres2"],
}
SCN_QC = dict(min_umi=400, min_genes=200, max_mito=0.10)
FLY_QC = dict(min_counts=1000, min_genes=300, max_mito=0.30)


def scn():
    rows = []
    for path in sorted((DATA / "scn").glob("GSM*_CT*.csv.gz")):
        gsm, ct = re.match(r"(GSM\d+)_CT(\d+)\.csv\.gz", path.name).groups()
        df = pd.read_csv(path, index_col=0)
        df.index = df.index.astype(str)
        counts = df.to_numpy(dtype=np.int32)
        total = counts.sum(axis=0)
        genes = (counts > 0).sum(axis=0)
        mito = counts[df.index.str.startswith("mt-")].sum(axis=0) / np.maximum(total, 1)
        keep = (total >= SCN_QC["min_umi"]) & (genes >= SCN_QC["min_genes"]) & (mito <= SCN_QC["max_mito"])
        position = {g: i for i, g in enumerate(df.index)}
        logcp = lambda g: np.log1p(counts[position[g]] / np.maximum(total, 1) * 1e4)  # noqa: E731
        scores = np.stack([np.mean([logcp(g) for g in genes_ if g in position], axis=0)
                           for genes_ in MARKERS_MOUSE.values()])
        best = scores.argmax(axis=0)
        top = scores.max(axis=0)
        tied = (scores == top).sum(axis=0) > 1
        names = np.array(list(MARKERS_MOUSE))
        klass = np.where((top > 0) & ~tied, names[best], "unassigned")
        missing = [g for g in CLOCK_MOUSE if g not in position]
        if missing:
            raise ValueError(f"{path.name}: clock genes missing {missing}")
        table = pd.DataFrame({"sample": gsm, "ct": int(ct), "barcode": df.columns, "total": total,
                              "genes": genes, "mito": mito.round(5), "cls": klass})
        for g in CLOCK_MOUSE:
            table[g] = counts[position[g]]
        table = table[keep]
        rows.append(table)
        print(f"{path.name}: {counts.shape[1]} barcodes, {keep.sum()} pass QC, "
              f"{(table.cls == 'neuron').sum()} neurons", flush=True)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(DERIVED / "scn-cells.csv.gz", index=False, compression="gzip")
    print(f"wrote scn-cells.csv.gz: {len(out)} cells; classes {out.cls.value_counts().to_dict()}")


def fly():
    rows = []
    for path in sorted((DATA / "fly" / "plates").glob("GSM*.csv.gz")):
        match = re.match(r"(GSM\d+)_(ZT|CT)(\d+)_(\d+)_(AR\d+)\.csv\.gz", path.name)
        gsm, kind, hour, date, plate = match.groups()
        df = pd.read_csv(path, index_col=0)
        df.index = df.index.astype(str)
        df = df[~df.index.str.startswith("ERCC") & (df.index != "nan")]
        counts = df.to_numpy(dtype=np.int64)
        total = counts.sum(axis=0)
        genes = (counts > 0).sum(axis=0)
        mito = counts[df.index.str.startswith("mt:")].sum(axis=0) / np.maximum(total, 1)
        keep = (total >= FLY_QC["min_counts"]) & (genes >= FLY_QC["min_genes"]) & (mito <= FLY_QC["max_mito"])
        position = {g: i for i, g in enumerate(df.index)}
        missing = [g for g in CLOCK_FLY if g not in position]
        if missing:
            raise ValueError(f"{path.name}: clock genes missing {missing}")
        table = pd.DataFrame({"sample": gsm, "condition": "LD" if kind == "ZT" else "DD", "time": int(hour),
                              "date": date, "plate": f"{date}_{plate}", "barcode": df.columns,
                              "total": total, "genes": genes, "mito": mito.round(5)})
        for g in CLOCK_FLY + ["Pdf"]:
            table[g] = counts[position[g]] if g in position else 0
        rows.append(table[keep])
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(DERIVED / "fly-cells.csv.gz", index=False, compression="gzip")
    print(f"wrote fly-cells.csv.gz: {len(out)} cells "
          f"({out.groupby('condition').size().to_dict()}), plates {out['plate'].nunique()}")


if __name__ == "__main__":
    DERIVED.mkdir(exist_ok=True)
    which = sys.argv[1:] or ["scn", "fly"]
    if "fly" in which:
        fly()
    if "scn" in which:
        scn()
