"""Verify all supplied FUCCI tracks, or rebuild a label subset from a Zenodo v3 ZIP."""

import argparse
import csv
import hashlib
from pathlib import Path
import tempfile
import zipfile
import zlib


PAPER = Path(__file__).resolve().parents[1] / "reproduction"
# Original archive, local directory, compact ZIP, published MD5, number of label members.
COHORTS = {
    "test": ("test.zip", "rpe1-reproduction", "test-fucci-labels.zip", "734352f2df732e3efce1b967110d506b", 358),
    "train": ("train.zip", "rpe1-reproduction", "train-fucci-labels.zip", "c9f44b10794bb796644838c27a35d820", 5188),
    "treated": ("test_drugged.zip", "rpe1-drugged", "test-drugged-fucci-labels.zip", "b64128abbdb155fadf362b68b2e0da5d", 73),
}


def check_payload(archive, row):
    name = row["member_name"]
    data = archive.read(name)
    if hashlib.sha256(data).hexdigest() != row["sha256"] or f"{zlib.crc32(data):08x}" != row["crc32"]:
        raise ValueError(f"FUCCI payload differs from the manuscript manifest: {name}")
    return data


def process(cohort, original=None, out=None):
    upstream, directory, name, md5, count = COHORTS[cohort]
    folder = PAPER / directory / "labels"
    with (folder / "label-checksums.csv").open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["upstream_archive"] == upstream]
    expected = {r["member_name"] for r in rows}
    if len(expected) != count or len(rows) != count:
        raise ValueError(f"Expected {count} distinct tracks in the {upstream} manifest.")
    if original is None:
        with zipfile.ZipFile(folder / name) as subset:
            if set(subset.namelist()) != expected or len(subset.namelist()) != count:
                raise ValueError(f"Unexpected members in {name}")
            for row in rows:
                check_payload(subset, row)
    else:
        with original.open("rb") as f:
            digest = hashlib.md5()
            for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != md5:
            raise ValueError(f"Expected Zenodo v3 {upstream} with MD5 {md5}.")
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out) as temp:
            target = Path(temp) / name
            with zipfile.ZipFile(original) as src, zipfile.ZipFile(target, "w") as dest:
                for row in rows:
                    info = zipfile.ZipInfo(row["member_name"], (2025, 3, 1 if cohort == "treated" else 7, 0, 0, 0))
                    info.create_system = 0 if cohort == "treated" else 3
                    info.compress_type = zipfile.ZIP_DEFLATED
                    dest.writestr(info, check_payload(src, row))
            target.replace(out / name)
    print(f"{cohort}: verified {count} original FUCCI payloads")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("verify", help="check all three bundled subsets offline")
    ext = modes.add_parser("extract", help="extract only the published labels from one original ZIP")
    ext.add_argument("cohort", choices=COHORTS)
    ext.add_argument("original", type=Path)
    ext.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "verify":
        for cohort in COHORTS:
            process(cohort)
    else:
        process(args.cohort, args.original, args.out)
