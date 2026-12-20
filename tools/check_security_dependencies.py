#!/usr/bin/env python3
"""Check recorded alert coverage and direct metadata edges offline (not a resolver).

Requires packaging, already provided by the development environment; installs nothing.
The captured inventory is a snapshot, not a live vulnerability database.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import tomllib
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]


def pins():
    result = {}
    for line in (ROOT / 'environments/requirements-historical.txt').read_text().splitlines():
        line = line.strip()
        if not line or line.startswith(('#', '--')):
            continue
        req = Requirement(line)
        if req.url:
            continue
        specs = list(req.specifier)
        assert len(specs) == 1 and specs[0].operator == '==', line
        result[canonicalize_name(req.name)] = specs[0].version
    return result


def assess():
    versions = pins()
    inventory = json.loads((ROOT / 'security/github-alerts-open.json').read_text())
    rows = []
    for alert in inventory['alerts']:
        row = dict(alert)
        package = canonicalize_name(row['package'])
        version = versions[package]
        affected = SpecifierSet(row['vulnerable_version_range']).contains(version, prereleases=True)
        patched = row['first_patched_version']
        if patched and not affected and Version(version) >= Version(patched):
            disposition = 'patched-version-selected'
        elif not affected:
            disposition = 'outside-range-unverified'
        else:
            disposition = 'blocked'
        row.update(candidate_version=version, disposition=disposition)
        rows.append(row)
    # Catch known direct/transitive constraints between the selected pins. This
    # deliberately does not claim to resolve missing/transitive distributions.
    metadata = json.loads((ROOT / 'security/candidate-metadata.json').read_text())
    for package, version in versions.items():
        assert package in metadata and 'error' not in metadata[package], package
        assert metadata[package]['version'] == Version(version).public, package
    checked = []
    env = dict(python_version='3.11', python_full_version='3.11.0', sys_platform='linux',
               platform_system='Linux', platform_machine='x86_64', extra='')
    for package, entry in metadata.items():
        if package not in versions or entry.get('version') != Version(versions[package]).public:
            continue
        assert SpecifierSet(entry['requires_python'] or '').contains('3.11'), package
        for spec in entry.get('requires_dist') or []:
            req = Requirement(spec)
            if req.marker and not req.marker.evaluate(env):
                continue
            target = canonicalize_name(req.name)
            if target in versions:
                assert req.specifier.contains(versions[target], prereleases=True), (package, spec, versions[target])
                checked.append([package, spec, versions[target]])
    for path in ['dataset_utils/pyproject.toml', 'doorway_miner/pyproject.toml']:
        project = tomllib.loads((ROOT / path).read_text())['project']
        assert not SpecifierSet(project['requires-python']).contains('3.10')
        for spec in project['dependencies']:
            req = Requirement(spec)
            if canonicalize_name(req.name) in versions:
                assert req.specifier.contains(versions[canonicalize_name(req.name)]), (path, spec)
    return dict(inventory_observed_utc=inventory['observed_utc'],
                counts=dict(Counter(r['disposition'] for r in rows)),
                selected_pin_metadata_edges=checked, alerts=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Refresh tracked assessment from captured evidence')
    args = parser.parse_args()
    result = assess()
    encoded = json.dumps(result, indent=2) + '\n'
    path = ROOT / 'security/alert-assessment.json'
    if args.write:
        path.write_text(encoded)
    else:
        assert path.read_text() == encoded, 'Stale assessment; review changes then run with --write'
    print(json.dumps(dict(status='pass', counts=result['counts'],
                         metadata_edges_checked=len(result['selected_pin_metadata_edges']),
                         limitations='snapshot/direct-edge checks only; no full resolution or GPU validation')))


if __name__ == '__main__':
    main()
