#!/usr/bin/env python3
"""Check archived cases, fingerprints, Task samples and PR aggregate results."""
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results_950pr'


def read_json(path):
    return json.loads(path.read_text())


def close(actual, expected):
    assert math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-9), (actual, expected)


def main():
    cases = read_json(ROOT / 'cases583.json')
    tags = {case['tag'] for case in cases}
    decode = {f'D{i:03d}' for i in range(576)}
    assert len(cases) == len(tags) == 583
    assert tags == decode | {'MAIN01', 'MAIN16', 'MAIN64', 'DT01', 'DT02', 'DT03', 'DT04'}
    batches = read_json(ROOT / 'batches.json')
    flattened = [tag for batch in batches for tag in batch]
    assert len(flattened) == 583 and set(flattened) == tags
    assert len(batches) == 13 and all(len(batch) <= 48 for batch in batches)
    assert hashlib.sha256((ROOT.parent / 'bench.py').read_bytes()).hexdigest() == read_json(ROOT / 'versions.json')['bench_sha256']

    per_version = {'candidate': {}, 'cmct': {}}
    measured_tasks = 0
    artifacts = read_json(RESULTS / 'artifacts.json')
    assert len(artifacts) == 40
    for artifact in artifacts:
        report_bytes = (RESULTS / artifact['report']).read_bytes()
        compressed = (RESULTS / artifact['task_csv']).read_bytes()
        assert hashlib.sha256(report_bytes).hexdigest() == artifact['report_sha256']
        assert hashlib.sha256(compressed).hexdigest() == artifact['task_gzip_sha256']
        task_bytes = gzip.decompress(compressed)
        assert hashlib.sha256(task_bytes).hexdigest() == artifact['original_task_sha256']
        report = json.loads(report_bytes)
        assert report['completed'] and report['all_pass']
        task_rows = list(csv.DictReader(io.StringIO(task_bytes.decode())))
        assert len(task_rows) == report['raw_tasks']
        samples = {}
        warmups = {}
        for row in task_rows:
            assert row['tag'] in tags
            assert row['warmup'] in ('True', 'False')
            if row['warmup'] == 'True':
                warmups[row['tag']] = warmups.get(row['tag'], 0) + 1
            else:
                samples.setdefault(row['tag'], []).append(float(row['duration_us']))
        assert sum(map(len, samples.values())) == report['measured_tasks'] == artifact['measured_tasks']
        measured_tasks += report['measured_tasks']
        assert set(samples) == {case['tag'] for case in report['cases']}
        for case in report['cases']:
            tag = case['tag']
            assert case['pass'] and case['accuracy']['pass']
            if 'reference_accuracy' in case:
                assert case['reference_accuracy']['pass'] and case['reference_exact_equal']
            assert len(samples[tag]) == 300 and warmups[tag] == 30
            close(statistics.mean(samples[tag]), case['timing']['summary']['mean_us'])
            version = Path(artifact['report']).parts[0]
            if version in per_version:
                assert tag not in per_version[version]
                per_version[version][tag] = case

    assert all(set(rows) == tags for rows in per_version.values())
    comparison = list(csv.DictReader((RESULTS / 'comparison_final.csv').open()))
    assert len(comparison) == 583 and {row['tag'] for row in comparison} == tags
    for row in comparison:
        tag = row['tag']
        candidate, cmct = [per_version[v][tag] for v in ('candidate', 'cmct')]
        assert candidate['input_sha256'] == cmct['input_sha256']
        close(float(row['candidate_us']), candidate['timing']['summary']['mean_us'])
        close(float(row['cmct_fresh_us']), cmct['timing']['summary']['mean_us'])
    selected = [row for row in comparison if row['tag'] in decode]
    candidate_times = [float(row['candidate_us']) for row in selected]
    cmct_times = [float(row['cmct_fresh_us']) for row in selected]
    metric = read_json(RESULTS / 'summary_final.json')['decode_vs_fresh_cmct']
    close(100 * (sum(candidate_times) / sum(cmct_times) - 1), metric['mean_latency_change_pct'])
    close(max(c-r for c, r in zip(candidate_times, cmct_times)), metric['worst_delta_us'])
    print(json.dumps(dict(cases=len(tags), reports=len(artifacts), measured_tasks=measured_tasks,
                          all_checks_passed=True, decode_vs_fresh_cmct=metric), indent=2))


if __name__ == '__main__':
    main()
