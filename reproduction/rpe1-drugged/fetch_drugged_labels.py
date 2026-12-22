"""Fetch only the FUCCI label arrays of the drug-treated RPE1 test cohort from Zenodo.

The upstream archive test_drugged.zip (record 14987478, version 3) is 461 MB because
it also holds image crops. This script reads the ZIP central directory with HTTP
range requests, downloads only the members under */labels/*.npy, checks each
member's CRC-32 against the central directory, and writes the original member bytes
unchanged into a new ZIP container together with a checksum table, as was done for
the bundled test and training labels.

    python rpe1-drugged/fetch_drugged_labels.py --output rpe1-drugged/labels
"""
import argparse
import csv
import hashlib
import struct
import urllib.request
import zipfile
import zlib
from pathlib import Path

URL = "https://zenodo.org/api/records/14987478/files/test_drugged.zip/content"
UPSTREAM_MD5 = "b64128abbdb155fadf362b68b2e0da5d"
UPSTREAM_SIZE = 460910686


def fetch(start, stop):
    """Return bytes [start, stop) of the upstream archive."""
    request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{stop - 1}",
                                                   "User-Agent": "pps-reproduction"})
    with urllib.request.urlopen(request, timeout=300) as response:
        if response.status != 206:
            raise RuntimeError("The server ignored the range request.")
        total = int(response.headers["Content-Range"].rsplit("/", 1)[1])
        if total != UPSTREAM_SIZE:
            raise RuntimeError(f"Upstream size {total} differs from version 3 ({UPSTREAM_SIZE}).")
        payload = response.read()
    if len(payload) != stop - start:
        raise RuntimeError("Short read from the server.")
    return payload


def central_directory():
    tail_start = UPSTREAM_SIZE - 65536 - 22
    tail = fetch(tail_start, UPSTREAM_SIZE)
    end = tail.rfind(b"PK\x05\x06")
    if end < 0:
        raise RuntimeError("End of central directory not found.")
    entries, size, offset = struct.unpack("<HII", tail[end + 10:end + 20])
    if offset == 0xFFFFFFFF or entries == 0xFFFF:
        raise RuntimeError("ZIP64 archives are not handled.")
    directory = fetch(offset, offset + size)
    members, position = [], 0
    for _ in range(entries):
        if directory[position:position + 4] != b"PK\x01\x02":
            raise RuntimeError("Malformed central directory.")
        (method, crc, compressed, uncompressed, name_len, extra_len, comment_len,
         local_offset) = struct.unpack("<10xH4xIIIHHH8xI", directory[position:position + 46])
        name = directory[position + 46:position + 46 + name_len].decode("utf-8")
        members.append(dict(name=name, method=method, crc=crc, compressed=compressed,
                            uncompressed=uncompressed, offset=local_offset))
        position += 46 + name_len + extra_len + comment_len
    return members


def read_member(member):
    header = fetch(member["offset"], member["offset"] + 30)
    if header[:4] != b"PK\x03\x04":
        raise RuntimeError(f"Bad local header for {member['name']}")
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    start = member["offset"] + 30 + name_len + extra_len
    raw = fetch(start, start + member["compressed"])
    if member["method"] == 0:
        payload = raw
    elif member["method"] == 8:
        payload = zlib.decompress(raw, -15)
    else:
        raise RuntimeError(f"Unsupported compression method {member['method']}")
    if len(payload) != member["uncompressed"] or zlib.crc32(payload) != member["crc"]:
        raise RuntimeError(f"CRC or size mismatch for {member['name']}")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    # The upstream archive also stores macOS resource forks (__MACOSX/.../._*.npy).
    members = [m for m in central_directory()
               if "/labels/" in m["name"] and m["name"].endswith(".npy")
               and not m["name"].startswith("__MACOSX/")
               and not m["name"].rsplit("/", 1)[-1].startswith("._")]
    if not members:
        raise RuntimeError("No label members found.")
    rows = []
    target = args.output / "test-drugged-fucci-labels.zip"
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for member in sorted(members, key=lambda m: m["name"]):
            payload = read_member(member)
            info = zipfile.ZipInfo(member["name"], date_time=(2025, 3, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            bundle.writestr(info, payload)
            rows.append(dict(upstream_archive="test_drugged.zip", member_name=member["name"],
                             crc32=f"{member['crc']:08x}",
                             sha256=hashlib.sha256(payload).hexdigest()))
    with (args.output / "label-checksums.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    print(f"Wrote {len(rows)} label members to {target} (SHA-256 {digest}).")


if __name__ == "__main__":
    main()
