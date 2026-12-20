#!/usr/bin/env python3
"""Verify an already authorized local frozen v2 copy. No downloads or access grants."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

V2_MANIFEST_SHA256 = '0a0b92fb13fc32b2073126174c2ded1374df153d0fd990b1d9c84e0641079c09'

def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def verify(root: Path, expected_manifest: str | None = V2_MANIFEST_SHA256) -> dict:
    root = root.resolve()
    manifest = root / 'SHA256SUMS'
    actual = digest(manifest)
    if expected_manifest is not None and actual != expected_manifest:
        raise ValueError('Checksum-manifest identity differs from frozen v2 build 132549')
    seen = set()
    count = total = 0
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        checksum, relative = line.split(maxsplit=1)
        relative = relative.lstrip('*')
        if len(checksum) != 64 or any(c not in '0123456789abcdef' for c in checksum):
            raise ValueError('Invalid SHA-256 entry')
        path = Path(relative)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('Manifest contains a nonlocal path')
        file = (root / path).resolve()
        if not file.is_relative_to(root) or file in seen:
            raise ValueError('Manifest contains an escaping or duplicate path')
        seen.add(file)
        if not file.is_file() or digest(file) != checksum:
            raise ValueError(f'Missing or mismatched file: {relative}')
        count += 1
        total += file.stat().st_size
    return {'verified_files': count, 'verified_payload_bytes': total, 'manifest_sha256': actual}

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(verify(a.root), indent=2))

if __name__ == '__main__':
    main()
