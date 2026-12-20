#!/usr/bin/env python3
"""Recreate authored crop coordinates from images the user is authorized to possess."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

def reconstruct(annotations: Path, images_root: Path, output: Path, image_index: Path | None = None) -> int:
    from PIL import Image
    index = json.loads(image_index.read_text()) if image_index else {}
    rows = [json.loads(line) for line in annotations.read_text().splitlines() if line.strip()]
    prepared = []
    seen = set()
    for row in rows:
        image_id = row['image_id']
        if not isinstance(image_id, str) or not image_id or Path(image_id).name != image_id or image_id in {'.', '..'}:
            raise ValueError('Invalid image identifier')
        if image_id in seen:
            raise ValueError('Duplicate crop image identifier')
        seen.add(image_id)
        source = Path(index.get(image_id, str(images_root / (image_id + '.png'))))
        target = output / (image_id + '.png')
        if target.exists():
            raise FileExistsError(f'Refusing to overwrite {target}')
        box = row['crop_xyxy']
        if len(box) != 4 or any(type(x) is not int for x in box):
            raise ValueError('Crop box must contain four integer pixel coordinates')
        with Image.open(source) as image:
            left, top, right, bottom = box
            if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
                raise ValueError(f'Crop lies outside image: {image_id}')
        prepared.append((source, target, tuple(box)))
    output.mkdir(parents=True, exist_ok=True)
    for source, target, box in prepared:
        with Image.open(source) as image:
            image.crop(box).save(target, format='PNG')
    return len(prepared)

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--annotations', type=Path, required=True)
    p.add_argument('--images-root', type=Path, required=True, help='Flat image_id.png layout; optional index overrides paths')
    p.add_argument('--image-index', type=Path, help='JSON map from image_id to an authorized local image path')
    p.add_argument('--output', type=Path, required=True, help='New output directory outside the checkout')
    a = p.parse_args()
    print(json.dumps({'reconstructed_crops': reconstruct(a.annotations, a.images_root, a.output, a.image_index)}))

if __name__ == '__main__':
    main()
