#!/usr/bin/env python3
"""Run serialized CMCT/candidate/CMCT device-Task comparisons on PR or DT.

Each process loads one explicit package. All outputs are checked against saved
CMCT outputs; each candidate run is bracketed by two fresh CMCT measurements.
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parent
FOCUS = ['MAIN01', 'MAIN16', 'MAIN64', 'DT01', 'DT02', 'DT03', 'DT04']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cmct', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--suite', choices=['focus', 'full'], default='focus')
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--cache-precondition-mib', type=int, default=0)
    args = parser.parse_args()
    assert args.rounds > 0
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    packages = {name: getattr(args, name).resolve() for name in ['cmct', 'candidate']}
    for package in packages.values():
        assert (package / 'op_api/lib/libcust_opapi.so').is_file(), package
    batches = [FOCUS] if args.suite == 'focus' else json.loads((ROOT / 'batches.json').read_text())
    reference = args.output / 'cmct_outputs'
    jobs = []
    measurements = {}
    for batch_index, tags in enumerate(batches):
        sequence = [('cmct', 0)]
        for trial in range(args.rounds):
            sequence += [('candidate', trial), ('cmct', trial + 1)]
        for version, trial in sequence:
            label = f'batch_{batch_index:02d}_{version}_{trial}'
            output = args.output / f'{label}.json'
            command = ['bash', str(ROOT / 'run_python.sh'), str(packages[version]),
                       str(ROOT / 'batch_bench.py'), '--version', version,
                       '--package', str(packages[version]), '--cases', *tags,
                       '--output', str(output), '--device', str(args.device),
                       '--cache-precondition-mib', str(args.cache_precondition_mib)]
            if version == 'cmct' and trial == 0:
                command += ['--save-outputs', str(reference)]
            else:
                command += ['--reference', str(reference)]
            job = dict(label=label, command=command, completed=False)
            jobs.append(job)
            (args.output / 'jobs.json').write_text(json.dumps(jobs, indent=2))
            print('START', label, flush=True)
            with (args.output / f'{label}.log').open('w') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            result = json.loads(output.read_text())
            assert result['completed'] and result['all_pass'], output
            job['completed'] = True
            for case in result['cases']:
                measurements[(case['tag'], version, trial)] = case['timing']['summary']['mean_us']
            (args.output / 'jobs.json').write_text(json.dumps(jobs, indent=2))
            print('DONE', label, flush=True)
    rows = []
    for tags in batches:
        for tag in tags:
            refs = [(measurements[(tag, 'cmct', i)] + measurements[(tag, 'cmct', i + 1)]) / 2
                    for i in range(args.rounds)]
            candidates = [measurements[(tag, 'candidate', i)] for i in range(args.rounds)]
            ref, candidate = statistics.mean(refs), statistics.mean(candidates)
            rows.append(dict(tag=tag, cmct_us=ref, candidate_us=candidate,
                             delta_us=candidate-ref, latency_change_pct=100*(candidate/ref-1),
                             trial_delta_us=[c-r for c, r in zip(candidates, refs)]))
    decode = [r for r in rows if r['tag'].startswith('D') and not r['tag'].startswith('DT')]
    summary = dict(suite=args.suite, rounds=args.rounds, cache_precondition_mib=args.cache_precondition_mib, all_accuracy_pass=True, cases=rows)
    if decode:
        summary['decode576'] = dict(count=len(decode),
            mean_latency_change_pct=100*(sum(r['candidate_us'] for r in decode)/sum(r['cmct_us'] for r in decode)-1),
            geomean_latency_change_pct=100*(math.exp(statistics.mean(math.log(r['candidate_us']/r['cmct_us']) for r in decode))-1),
            worst_delta_us=max(r['delta_us'] for r in decode),
            mean_no_regression=sum(r['delta_us'] for r in decode) <= 0,
            worst_below_5us=max(r['delta_us'] for r in decode) < 5)
    summary['main3_no_regression'] = all(r['delta_us'] <= 0 for r in rows if r['tag'].startswith('MAIN'))
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
