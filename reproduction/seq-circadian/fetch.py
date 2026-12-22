"""Download the two public single-cell time courses analysed in this folder.

    python -I seq-circadian/fetch.py            # verifies files against the bundled data-checksums.csv
    python -I seq-circadian/fetch.py --verify   # re-hashes the files in data/ against data-checksums.csv

* GSE117295 (Wen et al. 2020): mouse suprachiasmatic nucleus, Drop-seq, 12 circadian times
  (CT14 ... CT58, every 4 h) in constant darkness; one digital expression matrix per time
  (SCN of 5 mice pooled per time). The light-pulse sample is not used and not downloaded.
* GSE157504 (Ma et al. 2021): Drosophila Clk856-labelled clock neurons, CEL-seq2, six times of
  day in light-dark cycles (ZT02 ... ZT22) and on the third day of constant darkness
  (CT02 ... CT22); one count matrix per plate (GSE157504_RAW.tar).

The downloaded files are kept in data/ (excluded from the repository). Everything downstream
starts from the compact tables in derived/, written by prepare.py.
"""
import argparse
import csv
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHECKSUMS = HERE / "data-checksums.csv"
sys.path.insert(0, str(HERE.parent))
from verified_files import ensure


def fetch(*, verify_only=False):
    """Read the archived manifest without replacing it with new download digests."""
    with CHECKSUMS.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    outer = [row for row in rows if "#" not in row["url"]]
    plates = [row for row in rows if "#" in row["url"]]
    archives = [row for row in outer if row["file"].endswith(".tar")]
    if len(outer) != 13 or len(plates) != 84 or len(archives) != 1:
        raise ValueError("Expected 12 SCN tables, one fly archive and 84 plate records.")
    for row in outer:
        ensure(HERE / row["file"], row, verify_only=verify_only)
        print("verified", row["file"])
    with tarfile.open(HERE / archives[0]["file"]) as archive:
        for row in plates:
            url, member = row["url"].split("#", 1)
            if url != archives[0]["url"] or not archive.getmember(member).isfile():
                raise ValueError(f"Unexpected plate record {member}")
            ensure(HERE / row["file"], row, verify_only=verify_only,
                   source=lambda name=member: archive.extractfile(name))
    print(f"Verified {len(plates)} fly plates and all outer files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="verify local inputs without downloading")
    fetch(verify_only=parser.parse_args().verify)
