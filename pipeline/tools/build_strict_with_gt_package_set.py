#!/usr/bin/env python3
"""Build a strict planner-ready with_GT package set from an audit manifest.

The output is deliberately lightweight: accepted package directories are linked
into one clean root, while accepted/excluded manifests record exactly what was
included and why anything was excluded.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Any


def read_audit_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def rel_symlink_target(link_path: Path, target_path: Path) -> str:
    return os.path.relpath(target_path.resolve(), start=link_path.parent.resolve())


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row}) if rows else ["package"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_count(row: dict[str, str], key: str) -> int:
    try:
        return int(float(row.get(key) or 0))
    except ValueError:
        return 0


def is_accepted(row: dict[str, str]) -> bool:
    if row.get("status") != "ok":
        return False
    required = [
        "mesh_vertices",
        "floor_vertices",
        "target_vertices",
        "target_bbox_vertices",
        "target_with_bbox_vertices",
        "gt_observation_vertices",
    ]
    return all(parse_count(row, key) > 0 for key in required)


def link_package(source: Path, dest: Path) -> str:
    if dest.is_symlink():
        existing = (dest.parent / os.readlink(dest)).resolve()
        if existing == source.resolve():
            return "exists"
        return "conflict_symlink"
    if dest.exists():
        return "conflict_path_exists"
    dest.symlink_to(rel_symlink_target(dest, source), target_is_directory=True)
    return "linked"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-manifest", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=Path("shared/packages/with_GT"))
    parser.add_argument("--out-root", type=Path, default=Path("shared/planner_ready/with_GT_strict"))
    parser.add_argument("--materialize-symlinks", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    rows = read_audit_rows(args.audit_manifest)
    accepted: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    link_rows: list[dict[str, Any]] = []
    package_root = args.out_root / "packages"
    package_root.mkdir(parents=True, exist_ok=True)

    for row in rows:
        package = row.get("package") or ""
        source = args.source_root / package
        base_record: dict[str, Any] = {
            "package": package,
            "source_path": str(source),
            "strict_package_path": str(package_root / package),
            "audit_status": row.get("status", ""),
            "audit_failures": row.get("failures", ""),
            "mesh_vertices": row.get("mesh_vertices", ""),
            "floor_vertices": row.get("floor_vertices", ""),
            "target_vertices": row.get("target_vertices", ""),
            "gt_observation_vertices": row.get("gt_observation_vertices", ""),
            "mesh_to_target_centroid_distance_m": row.get("mesh_to_target_centroid_distance_m", ""),
        }
        if is_accepted(row):
            accepted.append(base_record)
            if args.materialize_symlinks:
                link_status = link_package(source, package_root / package)
                link_rows.append({**base_record, "link_status": link_status})
        else:
            excluded.append(base_record)

    write_csv(args.out_root / "accepted_packages.csv", accepted)
    write_csv(args.out_root / "excluded_packages.csv", excluded)
    if args.materialize_symlinks:
        write_csv(args.out_root / "symlink_manifest.csv", link_rows)
    (args.out_root / "accepted_packages.txt").write_text(
        "\n".join(row["package"] for row in accepted) + ("\n" if accepted else ""),
        encoding="utf-8",
    )
    (args.out_root / "excluded_packages.txt").write_text(
        "\n".join(row["package"] for row in excluded) + ("\n" if excluded else ""),
        encoding="utf-8",
    )

    failure_counts: dict[str, int] = {}
    for row in excluded:
        for failure in str(row.get("audit_failures") or "").split(";"):
            if failure:
                failure_counts[failure] = failure_counts.get(failure, 0) + 1
    summary = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "audit_manifest": str(args.audit_manifest),
        "source_root": str(args.source_root),
        "strict_root": str(args.out_root),
        "package_root_for_planner": str(package_root),
        "n_total": len(rows),
        "n_accepted": len(accepted),
        "n_excluded": len(excluded),
        "failure_counts": failure_counts,
        "materialized_symlinks": bool(args.materialize_symlinks),
    }
    (args.out_root / "strict_with_gt_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.strict and excluded:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
