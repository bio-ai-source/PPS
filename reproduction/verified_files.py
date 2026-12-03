"""Stream raw inputs against the submission's immutable size and SHA-256 records."""

from contextlib import closing
import hashlib
from http.client import IncompleteRead
import os
from pathlib import Path
import ssl
import sys
import tempfile
import time
import urllib.error
import urllib.request


def retry_network(operation):
    """Retry transient failures without accepting an unverified partial file."""
    for attempt in range(4):
        try:
            return operation()
        except (urllib.error.URLError, TimeoutError, ConnectionError, ssl.SSLError, IncompleteRead) as error:
            if isinstance(error, urllib.error.HTTPError) and error.code not in (408, 429, 500, 502, 503, 504):
                raise
            if attempt == 3:
                raise
            print(f"Transfer interrupted ({error}); retrying.", file=sys.stderr)
            time.sleep(2**attempt)


def copy_checked(stream, expected, destination=None):
    digest = hashlib.sha256()
    size = 0
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        size += len(block)
        digest.update(block)
        if destination is not None:
            destination.write(block)
    if size != int(expected["bytes"]) or digest.hexdigest() != expected["sha256"]:
        raise ValueError(f"{expected['file']} differs from the submitted size or SHA-256")


def ensure(path, record, *, verify_only=False, source=None):
    path = Path(path)
    if path.is_file():
        with path.open("rb") as stream:
            copy_checked(stream, record)
        return
    if verify_only:
        raise FileNotFoundError(f"Missing {path}. Run fetch.py first.")
    path.parent.mkdir(parents=True, exist_ok=True)
    remote = source is None
    if remote:
        request = urllib.request.Request(record["url"], headers={"User-Agent": "ppsdesign-data/1.1"})
        source = lambda: urllib.request.urlopen(request, timeout=300)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        stage = Path(handle.name)
    try:
        def transfer():
            with closing(source()) as stream, stage.open("wb") as dest:
                copy_checked(stream, record, dest)

        if remote:
            retry_network(transfer)
        else:
            transfer()
        os.replace(stage, path)
    finally:
        stage.unlink(missing_ok=True)
