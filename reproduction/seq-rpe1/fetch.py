"""Fetch the five GEO inputs used with the published RPE1 gene map."""
import argparse
import csv
from pathlib import Path
import sys
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from verified_files import ensure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="verify without using the network")
    parser.add_argument("--annotations", action="store_true",
                        help="also verify the exact historical HGNC and cell-cycle vignette inputs")
    args = parser.parse_args()
    with (HERE / "data-checksums.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    selected = rows if args.annotations else [r for r in rows if r["file"].startswith("GSE128365_")]
    for row in selected:
        path = HERE / "data" / row["file"]
        if row["url"].startswith("member of "):
            source = HERE / "data" / row["url"].removeprefix("member of ")
            with zipfile.ZipFile(source) as archive:
                member, = [n for n in archive.namelist() if n.rsplit("/", 1)[-1] == path.name]
                ensure(path, row, verify_only=args.verify, source=lambda: archive.open(member))
        else:
            ensure(path, row, verify_only=args.verify)
    print(f"Verified {len(selected)} RPE1 sequencing inputs against data-checksums.csv.")


if __name__ == "__main__":
    main()
