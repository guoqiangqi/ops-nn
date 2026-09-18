#!/usr/bin/env python3
"""Archive result evidence without copying large reference arrays or profiler traces."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert args.source.resolve() != args.output.resolve()
    assert (args.source / 'complete.json').is_file(), 'Archive final results only'
    args.output.mkdir(parents=True, exist_ok=True)
    copied = []

    def copy(path):
        relative = path.relative_to(args.source)
        destination = args.output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            assert destination.read_bytes() == path.read_bytes(), destination
        else:
            shutil.copy2(path, destination)
        copied.append(dict(path=str(relative), bytes=destination.stat().st_size,
                           sha256=hashlib.sha256(destination.read_bytes()).hexdigest()))

    # A whitelist keeps this archive portable and avoids accidentally including
    # unrelated experiments, credentials, or multi-GB cached reference outputs.
    for filename in ('config.json', 'schedule.json', 'jobs.json', 'leaves.json',
                     'complete.json', 'summary.json', 'comparison_cases.json',
                     'comparison_cases.csv', 'verification.json'):
        copy(args.source / filename)
    for folder in sorted(args.source.iterdir()):
        if not folder.is_dir() or '_batch' not in folder.name:
            continue
        # Include failed parent attempts and their split records as well as leaves.
        for pattern in ('*.json', '*.log', '*_tasks.csv.gz'):
            for path in sorted(folder.glob(pattern)):
                copy(path)
        references = folder / 'references'
        if references.exists():
            for path in sorted(references.glob('*.json')):
                copy(path)
    manifest = dict(source=str(args.source.resolve()),
                    omitted=['references/*.npy', '*_profiles/**'], files=copied)
    (args.output / 'archive_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(dict(files=len(copied), bytes=sum(r['bytes'] for r in copied))))


if __name__ == '__main__':
    main()
