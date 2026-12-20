#!/usr/bin/env python3
"""Source-free CPU checks of the bundled geometry/export path; no model inference."""
from pathlib import Path
import importlib.util
import json
import sys
import tempfile
import numpy as np
ROOT = Path(__file__).resolve().parents[1]

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

def main():
    export = load('md_release_export', ROOT/'pipeline/tools/export_smoke_test_contract.py')
    geom = load('md_release_geometry', ROOT/'doorway_miner/src/doorway_miner/geometry.py')
    points = np.array([[1.,2.,3.],[-2.,4.,0.]], dtype=np.float32)
    before = points.copy()
    assert np.array_equal(export._rotate_x_anticlockwise_90(points), [[1,-3,2],[-2,0,4]])
    assert np.array_equal(points,before)
    transform=np.eye(4);transform[:3,3]=[3,4,5]
    assert np.allclose(export._camera_points_to_floor(points,transform),points+[3,4,5])
    assert export._camera_points_to_floor(np.empty((0,3)),transform).shape==(0,3)
    with tempfile.TemporaryDirectory(prefix='matterdoor-export-') as directory:
        path=Path(directory)/'fixture.ply';export._write_points_ply(points,path)
        lines=path.read_text().splitlines();start=lines.index('end_header')+1
        assert 'element vertex 2' in lines
        assert np.allclose(np.array([[float(v) for v in line.split()] for line in lines[start:]]),points)
    square=np.array([[0,0],[2,0],[2,2],[0,2]],dtype=float)
    assert geom.polygon_area(square)==4
    assert geom.point_in_polygon([1,1],square)
    assert geom.point_in_polygon([0,1],square)
    assert not geom.point_in_polygon([3,1],square)
    print(json.dumps({'frame_rotation':'pass','homogeneous_transform':'pass','empty_cloud':'pass','PLY_roundtrip':'pass','polygon_inside_boundary_outside':'pass'}))
if __name__=='__main__':main()
