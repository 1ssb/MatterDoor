#!/usr/bin/env python3
"""Offline, no-model release integrity and synthetic crop checks."""
from __future__ import annotations
import ast
import argparse
import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, help="Optional separate HF candidate for annotation checks")
    args = parser.parse_args()
    files = [p for p in ROOT.rglob('*') if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts and p.suffix != '.pyc']
    python = [p for p in files if p.suffix == '.py']
    for p in python:
        ast.parse(p.read_text(), filename=str(p))
    manifest = json.loads((ROOT / 'SOURCE_MANIFEST.json').read_text())
    for row in manifest['files']:
        p = ROOT / row['path']
        assert p.stat().st_size == row['bytes'], row['path']
        assert hashlib.sha256(p.read_bytes()).hexdigest() == row['sha256'], row['path']
    expected = {row['path'] for row in manifest['files']} | {'SOURCE_MANIFEST.json', 'SHA256SUMS'}
    assert {p.relative_to(ROOT).as_posix() for p in files} == expected, 'Unmanifested or missing files'
    tasks = crops = []
    if args.dataset_root is not None:
        annotation_root = args.dataset_root / 'annotations'
        for p in annotation_root.glob('*.jsonl'):
            rows = [json.loads(line) for line in p.read_text().splitlines()]
            assert all(not any(word in key.lower() for word in ['path','obb','pose','vertices','annotator']) for row in rows for key in row), p
        tasks = [json.loads(line) for line in (annotation_root / 'final318_tasks.jsonl').read_text().splitlines()]
        crops = [json.loads(line) for line in (annotation_root / 'final318_crops.jsonl').read_text().splitlines()]
        assert len(tasks) == 318 and len({row['task_id'] for row in tasks}) == 318
        assert len(crops) == 126
        crop_ids = {row['image_id'] for row in crops}
        assert all(task['image_id'] in crop_ids for task in tasks)
    # Actual pixel reconstruction on generated, non-dataset imagery.
    from PIL import Image
    sys.path.insert(0, str(ROOT / 'tools'))
    import reconstruct_crops
    import verify_local_dataset
    with tempfile.TemporaryDirectory(prefix='matterdoor-check-') as directory:
        tmp = Path(directory)
        image = Image.new('RGB', (8, 6)); image.putpixel((2, 1), (12, 34, 56)); image.save(tmp / 'synthetic.png')
        annotation = tmp / 'crop.jsonl'; annotation.write_text(json.dumps({'image_id':'synthetic','crop_xyxy':[2,1,6,5]})+'\n')
        assert reconstruct_crops.reconstruct(annotation, tmp, tmp / 'crops') == 1
        with Image.open(tmp / 'crops/synthetic.png') as crop:
            assert crop.size == (4,4) and crop.getpixel((0,0)) == (12,34,56)
        try:
            reconstruct_crops.reconstruct(annotation, tmp, tmp / 'crops')
            raise AssertionError('Existing output was overwritten')
        except FileExistsError:
            pass
        payload = tmp / 'payload.txt'; payload.write_text('synthetic verification fixture\n')
        checksum = hashlib.sha256(payload.read_bytes()).hexdigest()
        (tmp / 'SHA256SUMS').write_text(checksum + '  ./payload.txt\n')
        assert verify_local_dataset.verify(tmp, expected_manifest=None)['verified_files'] == 1
        payload.write_text('changed fixture\n')
        try:
            verify_local_dataset.verify(tmp, expected_manifest=None)
            raise AssertionError('Corruption was not detected')
        except ValueError:
            pass
    print(json.dumps({'status':'pass','python_sources_parsed':len(python),'manifest_files_verified':len(manifest['files']),'final318_tasks':len(tasks),'final318_crops':len(crops),'synthetic_crop_and_corruption_checks':'pass'}))

if __name__ == '__main__':
    main()
