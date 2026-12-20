#!/usr/bin/env python3
"""Report existing package versions and run data-free CPU checks; never install or load models."""
from __future__ import annotations
import argparse
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

PACKAGES = ['Pillow', 'numpy', 'torch', 'torchvision', 'torchaudio', 'nunchaku',
            'accelerate', 'transformers', 'diffusers', 'huggingface-hub',
            'safetensors', 'filelock', 'fsspec', 'onnx', 'ollama', 'timm', 'requests', 'pillow-heif']


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    started = time.monotonic()
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    result = dict(executable=sys.executable, python=platform.python_version(),
                  system=platform.system(), machine=platform.machine(), packages=versions,
                  no_model_loading=True, gpu_compute=False, checks={})
    if versions['Pillow'] and versions['numpy']:
        try:
            from PIL import Image
            reconstruct = load('md_runtime_reconstruct', args.root / 'tools/reconstruct_crops.py')
            verify = load('md_runtime_verify', args.root / 'tools/verify_local_dataset.py')
            import hashlib
            with tempfile.TemporaryDirectory(prefix='md-runtime-fixture-') as directory:
                tmp = Path(directory)
                image = Image.new('RGB', (8, 6))
                image.putpixel((2, 1), (12, 34, 56))
                image.save(tmp / 'synthetic.png')
                annotation = tmp / 'crop.jsonl'
                annotation.write_text(json.dumps(dict(image_id='synthetic', crop_xyxy=[2, 1, 6, 5]))+'\n')
                assert reconstruct.reconstruct(annotation, tmp, tmp/'crops') == 1
                with Image.open(tmp/'crops/synthetic.png') as crop:
                    assert crop.size == (4, 4) and crop.getpixel((0, 0)) == (12, 34, 56)
                try:
                    reconstruct.reconstruct(annotation, tmp, tmp/'crops')
                except FileExistsError:
                    pass
                else:
                    raise AssertionError('Existing output overwritten')
                payload = tmp / 'payload.txt'
                payload.write_text('synthetic fixture\n')
                checksum = hashlib.sha256(payload.read_bytes()).hexdigest()
                (tmp/'SHA256SUMS').write_text(checksum+'  ./payload.txt\n')
                assert verify.verify(tmp, expected_manifest=None)['verified_files'] == 1
                payload.write_text('changed fixture\n')
                try:
                    verify.verify(tmp, expected_manifest=None)
                except ValueError:
                    pass
                else:
                    raise AssertionError('Corruption not detected')
            result['checks']['crop_overwrite_corruption'] = 'pass'
            geometry = load('md_runtime_geometry_check', args.root / 'tools/smoke_geometry_export.py')
            geometry.main()
            result['checks']['geometry_export'] = 'pass'
        except Exception as error:
            result['checks']['cpu_error'] = repr(error)
    else:
        result['checks']['cpu_fixtures'] = 'skipped: Pillow and/or NumPy unavailable'
    result['cpu_versions_match_selected_pins'] = versions['Pillow'] == '13.0.0' and versions['numpy'] == '2.0.2'
    result['recorded_linux_python_target_matches'] = platform.system() == 'Linux' and sys.version_info[:2] == (3, 11)
    result['cuda_binary_validation'] = 'not attempted; CPU allocation only'
    result['full_transitive_resolution'] = 'not attempted; no downloads or installation permitted'
    result['elapsed_seconds'] = round(time.monotonic()-started, 3)
    print('RUNTIME_RESULT='+json.dumps(result, sort_keys=True))
    if 'cpu_error' in result['checks']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
