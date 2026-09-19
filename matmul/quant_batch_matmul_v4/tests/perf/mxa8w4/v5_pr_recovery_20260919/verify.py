#!/usr/bin/env python3
"""Audit full-output comparisons, identical inputs, package provenance and raw Task means."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import statistics

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('directory', type=Path)
a = p.parse_args()
inputs = {}
hosts = {}
raw_count = measured_count = report_count = 0
for job in json.loads((a.directory / 'jobs.json').read_text()):
    assert job['completed'], job['label']
    path = a.directory / Path(job['output']).name
    report = json.loads(path.read_text())
    assert report['completed'] and report['all_pass']
    config = report['configuration']
    host = [x for x in report['metadata']['loaded_libraries']['files']
            if Path(x['path']).name == 'libcust_opmaster_rt2.0.so']
    assert len(host) == 1
    assert hosts.setdefault(report['version'], host[0]['sha256']) == host[0]['sha256']
    with gzip.open(path.with_name(path.stem + '_tasks.csv.gz'), 'rt') as f:
        tasks = list(csv.DictReader(f))
    count = config['warmup'] + config['iterations'] * config['repeats']
    assert len(tasks) == len(report['cases']) * count == report['raw_tasks']
    for i, row in enumerate(report['cases']):
        assert row['pass']
        assert inputs.setdefault(row['tag'], row['input_sha256']) == row['input_sha256']
        assert row['inputs']['weight_format'] == (50 if row['layout'] == 'nz' else 2)
        if 'reference_accuracy' in row:
            assert row['reference_accuracy']['checked_elements'] == row['m'] * row['n']
        else:
            check = row['cpu_accuracy']
            assert check['full_k_checked'] == row['k'] and check['all_rows_checked']
        chunk = tasks[i * count:(i + 1) * count]
        assert all(t['tag'] == row['tag'] for t in chunk)
        assert all(t['warmup'] == 'True' for t in chunk[:config['warmup']])
        samples = chunk[config['warmup']:]
        assert all(t['warmup'] == 'False' for t in samples)
        assert len(samples) == row['timing']['sample_tasks'] == config['iterations'] * config['repeats']
        values = [float(t['duration_us']) for t in samples]
        assert all(v > 0 and math.isfinite(v) for v in values)
        assert math.isclose(statistics.mean(values), row['timing']['summary']['mean_us'], rel_tol=1e-10)
        measured_count += len(samples)
    raw_count += len(tasks)
    report_count += 1
result = dict(verified=True, cases=len(inputs), reports=report_count, raw_tasks=raw_count,
              measured_tasks=measured_count, host_sha256=hosts)
(a.directory / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
