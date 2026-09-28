#!/usr/bin/env python3
"""Verify archived measurements without importing torch or accessing a device."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent
FOCUS = ['MAIN01', 'MAIN16', 'MAIN64', 'DT01', 'DT02', 'DT03', 'DT04']


def close(actual, expected):
    assert math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-8), (actual, expected)


def verify_report(path):
    report = json.loads(path.read_text())
    assert report['completed'] and report['all_pass'], path
    config = report['configuration']
    with gzip.open(path.with_name(path.stem + '_tasks.csv.gz'), 'rt') as stream:
        tasks = list(csv.DictReader(stream))
    assert len(tasks) == report['raw_tasks']
    assert len({row['tag'] for row in report['cases']}) == len(report['cases'])
    assert [row['tag'] for row in report['cases']] == config['cases']
    assert set(t['tag'] for t in tasks) == set(config['cases'])
    measured = 0
    for row in report['cases']:
        assert row['pass'] and row['accuracy']['pass'], (path, row['tag'])
        assert row['accuracy']['all_rows_checked']
        assert row['accuracy']['full_k_checked'] == row['shape_mkn'][1]
        if config.get('reference'):
            assert row['reference_exact_equal'] and row['reference_accuracy']['pass']
        chunk = [t for t in tasks if t['tag'] == row['tag']]
        count = config['iterations'] * config['repeats']
        assert len(chunk) == config['warmup'] + count
        assert all(t['warmup'] == 'True' for t in chunk[:config['warmup']])
        samples = chunk[config['warmup']:]
        assert all(t['warmup'] == 'False' for t in samples)
        assert row['timing']['sample_tasks'] == count
        values = [float(t['duration_us']) for t in samples]
        close(statistics.mean(values), row['timing']['summary']['mean_us'])
        for repeat in range(config['repeats']):
            group = samples[repeat*config['iterations']:(repeat+1)*config['iterations']]
            assert all(int(t['repeat']) == repeat for t in group)
            close(statistics.mean(float(t['duration_us']) for t in group),
                  row['timing']['repeat_means_us'][repeat])
        measured += count
    assert measured == report['measured_tasks']
    return report, len(tasks), measured


def main():
    manifest = ROOT / 'SHA256SUMS.json'
    if manifest.exists():
        for name, digest in json.loads(manifest.read_text()).items():
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    counts = dict(reports=0, raw_tasks=0, measured_tasks=0)
    for folder in sorted((ROOT / 'results_950pr').iterdir()):
        if not folder.is_dir():
            continue
        reports = {}
        for path in sorted(folder.glob('*.json')):
            if not path.with_name(path.stem + '_tasks.csv.gz').exists():
                continue
            report, raw, measured = verify_report(path)
            reports[path.stem] = report
            counts['reports'] += 1
            counts['raw_tasks'] += raw
            counts['measured_tasks'] += measured
        summary_path = folder / 'summary.json'
        if not summary_path.exists():
            continue
        summary = json.loads(summary_path.read_text())
        def mean(label, tag):
            return next(r['timing']['summary']['mean_us'] for r in reports[label]['cases'] if r['tag'] == tag)
        if isinstance(summary, list):  # Three-version focus experiment.
            assert [row['tag'] for row in summary] == FOCUS
            for row in summary:
                tag = row['tag']
                refs = [(mean(f'cmct_{i}', tag)+mean(f'cmct_{i+1}', tag))/2 for i in range(3)]
                close(statistics.mean(refs), row['cmct_us'])
                for version in ('candidate', 'v4'):
                    close(statistics.mean(mean(f'{version}_{i}', tag) for i in range(3)), row[version+'_us'])
                close(row['candidate_us']-row['cmct_us'], row['delta_cmct_us'])
                close(row['candidate_us']-row['v4_us'], row['delta_v4_us'])
                close(100*(row['candidate_us']/row['v4_us']-1), row['change_v4_pct'])
                for field, reference in [('trial_cmct_delta_us', refs),
                                         ('trial_v4_delta_us', [mean(f'v4_{i}', tag) for i in range(3)])]:
                    assert len(row[field]) == 3
                    for i in range(3):
                        close(mean(f'candidate_{i}', tag)-reference[i], row[field][i])
        elif summary.get('suite') == 'batch0_v4_crosscheck':
            expected_tags = json.loads((ROOT / 'batches.json').read_text())[0]
            assert [row['tag'] for row in summary['cases']] == expected_tags
            assert summary['all_accuracy_pass']
            for row in summary['cases']:
                tag = row['tag']
                ref = (mean('v4_0', tag) + mean('v4_1', tag))/2
                candidate = mean('candidate_0', tag)
                close(ref, row['v4_us'])
                close(candidate, row['candidate_us'])
                close(candidate-ref, row['delta_v4_us'])
                close(100*(candidate/ref-1), row['change_v4_pct'])
        else:
            assert summary['suite'] in ('focus', 'full')
            batches = [FOCUS] if summary['suite'] == 'focus' else json.loads((ROOT / 'batches.json').read_text())
            rows = {r['tag']: r for r in summary['cases']}
            expected_tags = [tag for batch in batches for tag in batch]
            assert len(rows) == len(summary['cases']) == len(expected_tags)
            assert set(rows) == set(expected_tags) and summary['all_accuracy_pass']
            for index, tags in enumerate(batches):
                for tag in tags:
                    refs = [(mean(f'batch_{index:02d}_cmct_{i}', tag)+mean(f'batch_{index:02d}_cmct_{i+1}', tag))/2 for i in range(summary['rounds'])]
                    candidates = [mean(f'batch_{index:02d}_candidate_{i}', tag) for i in range(summary['rounds'])]
                    close(statistics.mean(refs), rows[tag]['cmct_us'])
                    close(statistics.mean(candidates), rows[tag]['candidate_us'])
                    close(statistics.mean(candidates)-statistics.mean(refs), rows[tag]['delta_us'])
                    close(100*(rows[tag]['candidate_us']/rows[tag]['cmct_us']-1), rows[tag]['latency_change_pct'])
                    assert len(rows[tag]['trial_delta_us']) == summary['rounds']
                    for actual, candidate, ref in zip(rows[tag]['trial_delta_us'], candidates, refs):
                        close(candidate-ref, actual)
            decode = [r for tag, r in rows.items() if tag.startswith('D') and not tag.startswith('DT')]
            if decode:
                assert len(decode) == summary['decode576']['count'] == 576
                close(100*(sum(r['candidate_us'] for r in decode)/sum(r['cmct_us'] for r in decode)-1), summary['decode576']['mean_latency_change_pct'])
                close(100*(math.exp(statistics.mean(math.log(r['candidate_us']/r['cmct_us']) for r in decode))-1), summary['decode576']['geomean_latency_change_pct'])
                close(max(r['delta_us'] for r in decode), summary['decode576']['worst_delta_us'])
                assert summary['decode576']['mean_no_regression'] == (sum(r['delta_us'] for r in decode) <= 0)
                assert summary['decode576']['worst_below_5us'] == (max(r['delta_us'] for r in decode) < 5)
            assert summary['main3_no_regression'] == all(r['delta_us'] <= 0 for tag, r in rows.items() if tag.startswith('MAIN'))
    assert counts['reports'], 'No archived device measurements found'
    print(json.dumps(dict(verified=True, **counts), indent=2))


if __name__ == '__main__':
    main()
