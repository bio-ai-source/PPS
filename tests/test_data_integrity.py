import csv
import hashlib
import importlib.util
import io
from pathlib import Path
import zipfile
import zlib

import pytest


ROOT = Path(__file__).resolve().parents[1]


def load_script(relative):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_failed_download_cannot_replace_the_trusted_input(tmp_path):
    files = load_script("reproduction/verified_files.py")
    record = {"file": "counts", "bytes": 5, "sha256": hashlib.sha256(b"table").hexdigest()}
    target = tmp_path / "counts"
    with pytest.raises(ValueError):
        files.ensure(target, record, source=lambda: io.BytesIO(b"wrong"))
    assert list(tmp_path.iterdir()) == []
    files.ensure(target, record, source=lambda: io.BytesIO(b"table"))
    files.ensure(target, record, verify_only=True)
    target.write_bytes(b"other")
    with pytest.raises(ValueError):
        files.ensure(target, record, verify_only=True)
    assert target.read_bytes() == b"other"


def test_reextract_labels_using_original_and_member_digests(tmp_path, monkeypatch):
    labels = load_script("tools/fucci_labels.py")
    folder = tmp_path / "cohort/labels"
    folder.mkdir(parents=True)
    upstream = tmp_path / "test.zip"
    member = "test/labels/1.npy"
    payload = b"synthetic track for the archive test"
    with zipfile.ZipFile(upstream, "w") as z:
        z.writestr(member, payload)
        z.writestr("test/image.bin", b"image")
    with (folder / "label-checksums.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["upstream_archive", "member_name", "crc32", "sha256"])
        writer.writerow(["test.zip", member, f"{zlib.crc32(payload):08x}", hashlib.sha256(payload).hexdigest()])
    monkeypatch.setattr(labels, "PAPER", tmp_path)
    monkeypatch.setitem(labels.COHORTS, "test",
                        ("test.zip", "cohort", "subset.zip", hashlib.md5(upstream.read_bytes()).hexdigest(), 1))
    labels.process("test", upstream, folder)
    labels.process("test")
    with zipfile.ZipFile(folder / "subset.zip") as subset:
        assert subset.namelist() == [member]
        assert subset.read(member) == payload
