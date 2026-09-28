#!/usr/bin/env python3
"""Verify archived DT device Tasks and recompute bracketed comparisons (stdlib only)."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent / 'results_950dt'

def close(actual, expected):
    assert math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-8), (actual, expected)

def main():
    artifacts = json.loads((ROOT / 'artifacts.json').read_text())
    for entry in artifacts:
        path = ROOT / entry['path']
        assert path.is_file() and path.stat().st_size == entry['size'], path
        with path.open('rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == entry['sha256'], path
    manifest = json.loads((ROOT / 'environment/manifest.json').read_text())
    full_summary = json.loads((ROOT / 'full/summary.json').read_text())
    expected_libraries = {k:v['sha256'] for k,v in manifest['host_libraries'].items() if k in ['libcust_opapi.so','libcust_opmaster_rt2.0.so']}
    assert full_summary['library_sha256_by_version']['candidate'] == expected_libraries
    total_tasks = 0
    expected_cases = {r['tag'] for r in json.loads((ROOT.parent / 'cases583.json').read_text())}
    for suite, count in [('full', 583), ('focus', 7)]:
        folder = ROOT / suite
        summary = json.loads((folder / 'summary.json').read_text())
        jobs = json.loads((folder / 'jobs.json').read_text())
        values = {}
        fingerprints = {}
        exact_flags = []
        for job in jobs:
            assert job['completed']
            label = job['label']
            _, batch, version, trial = label.split('_')
            raw = json.loads((folder / (label + '.json')).read_text())
            assert raw['completed'] and raw['all_pass']
            with gzip.open(folder / (label + '.tasks.csv.gz'), 'rt') as stream:
                tasks = list(csv.DictReader(stream))
            assert len(tasks) == raw['raw_tasks'] == len(raw['cases']) * 330
            total_tasks += len(tasks)
            for case in raw['cases']:
                tag = case['tag']
                assert case['pass'] and case['accuracy']['pass']
                if 'reference_accuracy' in case:
                    assert case['reference_accuracy']['pass']
                    exact_flags.append(case['reference_exact_equal'])
                fingerprint = case['input_sha256']
                assert fingerprints.setdefault(tag, fingerprint) == fingerprint
                selected = [float(t['duration_us']) for t in tasks
                            if t['tag'] == tag and t['warmup'] == 'False']
                assert len(selected) == case['timing']['sample_tasks'] == 300
                value = statistics.mean(selected)
                close(value, case['timing']['summary']['mean_us'])
                key = (tag, version, int(trial))
                assert key not in values
                values[key] = value
        assert len(exact_flags) == summary['output_comparisons']
        assert all(exact_flags) == summary['all_outputs_exact_equal']
        assert summary['main3_no_regression'] == all(r['delta_us'] <= 0 for r in summary['cases'] if r['tag'].startswith('MAIN'))
        tags = {r['tag'] for r in summary['cases']}
        assert len(tags) == count
        if suite == 'full':
            assert tags == expected_cases
        else:
            assert tags == {'MAIN01', 'MAIN16', 'MAIN64', 'DT01', 'DT02', 'DT03', 'DT04'}
        for case in summary['cases']:
            tag = case['tag']
            refs, candidates = [], []
            for trial in range(summary['rounds']):
                before = values[tag, 'cmct', trial]
                after = values[tag, 'cmct', trial + 1]
                candidate = values[tag, 'candidate', trial]
                refs.append((before + after) / 2)
                candidates.append(candidate)
                close(candidate - refs[-1], case['trial_delta_us'][trial])
            ref, candidate = statistics.mean(refs), statistics.mean(candidates)
            close(ref, case['cmct_us'])
            close(candidate, case['candidate_us'])
            close(candidate - ref, case['delta_us'])
            close(100 * (candidate / ref - 1), case['latency_change_pct'])
        if suite == 'full':
            small = [r for r in summary['cases'] if r['tag'].startswith('D') and not r['tag'].startswith('DT')]
            assert len(small) == summary['decode576']['count'] == 576
            close(100 * (sum(r['candidate_us'] for r in small) / sum(r['cmct_us'] for r in small) - 1), summary['decode576']['mean_latency_change_pct'])
            close(max(r['delta_us'] for r in small), summary['decode576']['worst_delta_us'])
        print(f'{suite}: {count} cases, {len(jobs)} reports verified')
    extension = ROOT / 'extended'
    if extension.exists():
        summary = json.loads((extension / 'summary.json').read_text())
        samples = {}
        extension_exact = []
        for name in ['cmct_before', 'v4', 'cmct_after']:
            raw = json.loads((extension / (name + '.json')).read_text())
            assert raw['completed'] and raw['all_pass'] and len(raw['cases']) == 24
            for row in raw['cases']:
                assert row['pass'] and row['accuracy']['pass'] and row['timing_valid']
                if 'output_comparison' in row:
                    assert row['output_comparison']['pass']
                    extension_exact.append(row['output_comparison']['max_abs'] == 0)
                with gzip.open(extension / (name + '.' + row['tag'] + '.tasks.csv.gz'), 'rt') as stream:
                    tasks = list(csv.DictReader(stream))
                assert len(tasks) == 300
                total_tasks += len(tasks)
                mean = statistics.mean(float(t['duration_us']) for t in tasks)
                close(mean, row['timing']['summary']['mean_us'])
                samples[name, row['tag']] = mean
        assert len(extension_exact) == summary['output_comparisons'] == 48
        assert all(extension_exact) == summary['all_outputs_exact_equal']
        assert len(summary['cases']) == 24
        for row in summary['cases']:
            tag = row['tag']
            ref = (samples['cmct_before', tag] + samples['cmct_after', tag]) / 2
            candidate = samples['v4', tag]
            close(ref, row['cmct_us'])
            close(candidate, row['candidate_us'])
            close(candidate - ref, row['delta_us'])
            close(100 * (candidate / ref - 1), row['latency_change_pct'])
        print('extended: 24 cases, 3 reports verified')
    print(f'PASS: {len(artifacts)} artifact hashes; {total_tasks} raw device Tasks')

if __name__ == '__main__':
    main()
