#!/usr/bin/env python3
"""Bracket a candidate package with frozen v5/CMCT on PR or DT (one device at a time)."""
import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--cmct', type=Path, required=True)
p.add_argument('--v5', type=Path, required=True)
p.add_argument('--candidate', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--cases', type=Path, default=ROOT / 'cases20.json')
p.add_argument('--device', type=int, default=0)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=False)
bench = ROOT.parent / 'generalization_20260918'
cases = json.loads(a.cases.read_text())
jobs = []
for start in range(0, len(cases), 20):
    tags = [c['tag'] for c in cases[start:start + 20]]
    for i, version in enumerate(('cmct', 'v5', 'candidate', 'v5', 'cmct')):
        package = getattr(a, version).resolve()
        label = f'b{start // 20:02}_{i}_{version}'
        output = (a.output / (label + '.json')).resolve()
        command = ['bash', str(bench / 'run_python.sh'), str(package),
                   str(bench / 'batch_bench.py'), '--version', version,
                   '--package', str(package), '--output', str(output),
                   '--case-file', str(a.cases.resolve()), '--cases', *tags,
                   '--reference', str((a.output / 'references').resolve()),
                   '--device', str(a.device), '--warmup', '30',
                   '--iterations', '40', '--repeats', '5']
        if i == 0:
            command += ['--save-reference']
        job = dict(label=label, version=version, batch=start // 20,
                   command=command, output=str(output), completed=False)
        jobs.append(job)
        (a.output / 'jobs.json').write_text(json.dumps(jobs, indent=2) + '\n')
        print('START', label, flush=True)
        with (a.output / (label + '.log')).open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = json.loads(output.read_text())
        if not result['completed'] or not result['all_pass']:
            raise RuntimeError(f'{label}: incomplete or incorrect output')
        job['completed'] = True
        (a.output / 'jobs.json').write_text(json.dumps(jobs, indent=2) + '\n')
print('All cases completed; use summarize.py to compare device Tasks.')
