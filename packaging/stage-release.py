#!/usr/bin/env python3
"""Verify the complete wheel matrix and stage only manifest-selected artifacts.

Does not build, tag, upload, or overwrite an existing destination.
"""
import argparse
from email.parser import BytesParser
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


def stage(root, destination, version='1.2.0'):
    selected = []
    sources = set()
    expected = {'main': {'py3'}, 'cu12': {'cp311', 'cp312', 'cp313'},
                'cu13': {'cp311', 'cp312', 'cp313', 'cp314'}}
    for mode, tags in expected.items():
        manifest = json.loads((root / 'packaging/output' / mode / 'latest.json').read_text())
        sources.add(manifest['source'])
        observed = set()
        for name, sha in manifest['wheels'].items():
            wheel = (root / name).resolve()
            if not wheel.is_relative_to((root / 'packaging/output' / mode).resolve()):
                raise ValueError(f'Wheel outside {mode} build output: {name}')
            if hashlib.sha256(wheel.read_bytes()).hexdigest() != sha:
                raise ValueError(f'Checksum mismatch: {name}')
            with zipfile.ZipFile(wheel) as archive:
                if archive.testzip():
                    raise ValueError(f'Corrupt wheel: {name}')
                entries = [p for p in archive.namelist() if p.endswith('.dist-info/METADATA')]
                if len(entries) != 1:
                    raise ValueError(f'Expected one METADATA: {name}')
                metadata = BytesParser().parsebytes(archive.read(entries[0]))
            package = 'jztree' if mode == 'main' else f'jztree-{mode}'
            tag = wheel.name.split('-')[-3]
            if metadata['Name'] != package or metadata['Version'] != version or tag in observed:
                raise ValueError(f'Wrong package/version or duplicate Python tag: {name}')
            observed.add(tag)
            selected.append((wheel, sha))
        if observed != tags:
            raise ValueError(f'Incomplete {mode} matrix: {observed}; expected {tags}')
    if len(sources) != 1:
        raise ValueError('Build manifests have different source fingerprints')
    if len({p.name for p, _ in selected}) != len(selected):
        raise ValueError('Duplicate wheel filenames')
    destination.mkdir(parents=True, exist_ok=False)
    for wheel, _ in selected:
        shutil.copy2(wheel, destination / wheel.name)
    (destination / 'SHA256SUMS').write_text(''.join(f'{sha}  {p.name}\n' for p, sha in selected))
    (destination / 'manifest.json').write_text(json.dumps(dict(version=version, source=sources.pop(),
        wheels={p.name: sha for p, sha in selected}), indent=2)+'\n')
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('packaging/output/release-1.2.0'))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    print(stage(root, args.out.resolve()))
