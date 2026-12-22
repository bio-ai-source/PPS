"""Extract total UMI sizes and the prespecified 18 clock genes from GSE145197."""
import argparse
import gzip
import hashlib
import io
from pathlib import Path
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.request

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "seq-circadian"))
from common import CLOCK_MOUSE

URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE145nnn/GSE145197/suppl/GSE145197_RAW.tar"
SHA256 = "5b35e9a21371943939acfde585dcde4e0c8e58793779a14b6eb30176ddf9b750"


def process(archive_path):
    with archive_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError(f"Unexpected GEO archive digest {digest}")
    symbols = {s.lower(): s for s in CLOCK_MOUSE}
    records, frames = [], []
    with tarfile.open(archive_path) as archive:
        for member in sorted(archive.getmembers(), key=lambda x: x.name):
            match = re.fullmatch(r"(GSM\d+)_UMI_tab_(ZT(\d\d)[A-Z])\.txt\.gz", member.name)
            if not match:
                continue
            accession, mouse, zt = match.groups()
            data = archive.extractfile(member).read()
            counts = {}
            with gzip.open(io.BytesIO(data), "rb") as table:
                barcodes = table.readline().decode().rstrip().split("\t")[1:]
                totals = np.zeros(len(barcodes), dtype=np.int64)
                for line in table:
                    gene, _, values = line.partition(b"\t")
                    column = np.fromstring(values.decode("ascii"), sep="\t", dtype=np.int64)
                    if len(column) != len(totals):
                        raise ValueError(f"Malformed row in {member.name}")
                    totals += column
                    token = gene.decode("utf-8").lower()
                    if token in symbols:
                        key = symbols[token]
                        if key in counts:
                            raise ValueError(f"Duplicate symbol {key}")
                        counts[key] = column
            if set(counts) != set(CLOCK_MOUSE) or min(totals) <= 0:
                raise ValueError(f"Unusable expression panel for {mouse}")
            frame = pd.DataFrame(dict(mouse=mouse, zt=int(zt), cell=barcodes, total=totals))
            for gene in CLOCK_MOUSE:
                frame[gene] = counts[gene]
            frames.append(frame)
            records.append(dict(gsm=accession, mouse=mouse, zt=int(zt), cells=len(frame),
                                min_umi=totals.min(), max_umi=totals.max(), missing_panel_symbols="",
                                member_sha256=hashlib.sha256(data).hexdigest()))
    result = pd.concat(frames, ignore_index=True)
    assert len(result) == 18378 and result.mouse.nunique() == 10 and result.cell.is_unique
    result.to_csv(HERE / "liver-clock-cells.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    pd.DataFrame(records).to_csv(HERE / "liver-manifest.csv", index=False)
    print(f"{len(result)} hepatocytes, {len(records)} mice, {len(CLOCK_MOUSE)} clock genes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path)
    args = cli.parse_args()
    if args.archive:
        process(args.archive)
    else:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "GSE145197_RAW.tar"
            with urllib.request.urlopen(URL, timeout=120) as source, path.open("wb") as out:
                shutil.copyfileobj(source, out)
            process(path)
