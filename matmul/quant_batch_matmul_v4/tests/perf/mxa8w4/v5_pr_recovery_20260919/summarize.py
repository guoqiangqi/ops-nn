#!/usr/bin/env python3
"""Summarize a completed CMCT/v5/candidate/v5/CMCT run; retain both references."""
import argparse
import json
from pathlib import Path
import statistics

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('directory', type=Path)
a = p.parse_args()
by_tag = {}
for job in json.loads((a.directory / 'jobs.json').read_text()):
    if not job['completed']:
        raise RuntimeError(f"Incomplete job: {job['label']}")
    # Basename also works after copying the run to another machine.
    report = json.loads((a.directory / Path(job['output']).name).read_text())
    assert report['completed'] and report['all_pass']
    for row in report['cases']:
        entry = by_tag.setdefault(row['tag'], dict(case={k: row[k] for k in
            ('tag', 'm', 'k', 'n', 'dtype', 'layout', 'bias')}, times={}))
        entry['times'][job['label']] = row['timing']['summary']['mean_us']
rows = []
for tag, entry in by_tag.items():
    means = {v: statistics.mean(t for label, t in entry['times'].items()
                               if label.endswith('_' + v))
             for v in ('cmct', 'v5', 'candidate')}
    rows.append(dict(**entry, means=means, delta_v5=means['candidate'] - means['v5'],
                     delta_cmct=means['candidate'] - means['cmct']))
result = dict(all_pass=True, count=len(rows), cases=rows,
              sum_delta_v5_us=sum(r['delta_v5'] for r in rows),
              worst_delta_v5_us=max(r['delta_v5'] for r in rows))
(a.directory / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k: v for k, v in result.items() if k != 'cases'}, indent=2))
