#!/usr/bin/env python3
"""Check extracted Tasks against unfiltered profiler CSVs and optionally archive originals."""
import argparse
import collections
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

from summarize import collect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--archive-source-csvs', action='store_true')
    args = parser.parse_args()
    _, reports = collect(args.results)
    records = []
    all_names = collections.Counter()
    for name, report in reports.items():
        path = Path(name)
        expected = {}
        source_files = []
        names = collections.Counter()
        for index, source_name in enumerate(report['source_csvs']):
            source = Path(source_name)
            archived = args.results / 'raw_profiler' / path.parent.name / f'{path.stem}_{index:02d}.csv.gz'
            if archived.exists():
                data = gzip.decompress(archived.read_bytes())
            else:
                data = source.read_bytes()
                if args.archive_source_csvs:
                    archived.parent.mkdir(parents=True, exist_ok=True)
                    archived.write_bytes(gzip.compress(data, mtime=0))
            for number, row in enumerate(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))), start=2):
                # Preserve ALL source rows before comparing to the benchmark's
                # operator filter. Extra format/bias kernels must not disappear.
                names[row['Name']] += 1
                expected[(source_name, number)] = row
            source_files.append(dict(original=source_name,
                archive=str(archived.relative_to(args.results)) if archived.exists() else None,
                sha256=hashlib.sha256(data).hexdigest()))
        with gzip.open(path.with_name(path.stem + '_tasks.csv.gz'), 'rt', newline='') as stream:
            tasks = list(csv.DictReader(stream))
        assert len(expected) == len(tasks) == report['raw_tasks'], (name, dict(names))
        seen = set()
        for task in tasks:
            key = (task['source_csv'], int(task['source_row']))
            assert key not in seen
            seen.add(key)
            source_row = expected[key]
            assert source_row['Name'] == task['name']
            assert source_row['Start Time(us)'] == task['start_us']
            assert float(source_row['Duration(us)']) == float(task['duration_us'])
            assert source_row['Block Num'] == task['block_num']
            assert source_row['Accelerator Core'] == task['task_type']
        assert seen == set(expected)
        all_names.update(names)
        records.append(dict(report=str(path.relative_to(args.results)), tasks=len(tasks),
                            names=dict(names), source_files=source_files))
    result = dict(reports=len(records), tasks=sum(r['tasks'] for r in records),
                  no_omitted_device_tasks=True, names=dict(all_names), records=records)
    (args.results / 'source_task_audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}, indent=2))


if __name__ == '__main__':
    main()
