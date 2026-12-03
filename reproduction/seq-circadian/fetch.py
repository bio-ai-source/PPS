"""Fetch the published SCN matrices and fly plates; --verify checks them offline."""
import argparse
import csv
from pathlib import Path
import sys
import tarfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from verified_files import ensure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    with (HERE / "data-checksums.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    plates = []
    for row in rows:
        if "#" in row["url"]:
            plates.append(row)
        else:
            ensure(HERE / row["file"], row, verify_only=args.verify)
    with tarfile.open(HERE / "data/fly/GSE157504_RAW.tar") as archive:
        for row in plates:
            name = row["url"].split("#", 1)[1]
            ensure(HERE / row["file"], row, verify_only=args.verify,
                   source=lambda: archive.extractfile(archive.getmember(name)))
    print(f"Verified {len(rows)} SCN inputs, fly archive and plate members against data-checksums.csv.")


if __name__ == "__main__":
    main()
