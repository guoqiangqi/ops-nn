#!/usr/bin/env python3
"""Export a latency report figure without changing or filtering observations."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison', type=Path, required=True)
    parser.add_argument('--v4-baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--candidate-label', required=True)
    args = parser.parse_args()
    rows = list(csv.DictReader(args.comparison.open()))
    assert len(rows) == len({r['tag'] for r in rows}) == 2400
    groups = sorted({r['group'] for r in rows})
    references, v4 = [], {}
    for group in groups:
        path = args.v4_baseline / f'{group}.v4.json'
        data = json.loads(path.read_text())
        assert data['completed'] and data['all_pass']
        references.append(dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        v4.update({r['tag']: r for r in data['cases']})
    for r in rows:
        old = v4[r['tag']]
        assert all(int(r[k]) == old[k] for k in ('m', 'k', 'n'))
        assert r['dtype'] == old['dtype'] and r['layout'] == old['layout']
        assert r['bias'].lower() == str(old['bias']).lower()
        for key in ('cmct_us', 'candidate_us', 'delta_us', 'change_pct'):
            r[key] = float(r[key])
        r['frozen_v4_us'] = old['timing']['summary']['mean_us']
        r['v4_vs_cmct_pct'] = 100 * (r['frozen_v4_us'] / r['cmct_us'] - 1)
        r['candidate_vs_v4_pct'] = 100 * (r['candidate_us'] / r['frozen_v4_us'] - 1)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'comparison_with_v4.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    values = []
    for group in groups:
        subset = [r for r in rows if r['group'] == group]
        assert len(subset) == 300
        reference = sum(r['cmct_us'] for r in subset)
        values.append([100 * (sum(r[key] for r in subset) / reference - 1)
                       for key in ('frozen_v4_us', 'candidate_us')])
    values = np.array(values)
    plt.rcParams.update({'font.size': 10, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={'width_ratios': [1.25, 1]})
    y = np.arange(len(groups))
    axes[0].barh(y - 0.18, values[:, 0], height=0.34, label='Frozen v4', color='#9aa4b2')
    axes[0].barh(y + 0.18, values[:, 1], height=0.34, label=args.candidate_label, color='#147d92')
    axes[0].set_yticks(y, [g.replace('_nobias', ' / no bias').replace('_bias', ' / bias')
                          .replace('decode_', 'Decode ').replace('prefill_', 'Prefill ')
                          .replace('nd', 'ND').replace('nz', 'NZ') for g in groups])
    axes[0].invert_yaxis()
    axes[0].axvline(0, color='#555', linewidth=0.8)
    axes[0].set_xlabel('Total latency change vs CMCT (%)')
    axes[0].set_title('8 groups, 300 cases each; negative is faster')
    axes[0].legend(frameon=False, loc='lower left')
    for key, label, color in [('frozen_v4_us', 'Frozen v4', '#9aa4b2'),
                              ('candidate_us', args.candidate_label, '#147d92')]:
        ratios = sorted(r[key] / r['cmct_us'] for r in rows)
        axes[1].plot(ratios, 100 * np.arange(1, len(rows) + 1) / len(rows), color=color, label=label)
    axes[1].axvline(1, color='#555', linewidth=0.8, linestyle='--', label='CMCT parity')
    axes[1].set_xlabel('Per-case latency / CMCT latency')
    axes[1].set_ylabel('Cumulative cases (%)')
    axes[1].set_title('All 2400 observations, no outlier clipping')
    axes[1].grid(alpha=0.2)
    axes[1].legend(frameon=False, loc='lower right')
    fig.suptitle('Ascend950DT MXA8W4 performance', fontsize=15)
    fig.tight_layout()
    for suffix in ('svg', 'png'):
        fig.savefig(args.output / f'performance_overview.{suffix}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    manifest = dict(source=str(args.comparison.resolve()),
        source_sha256=hashlib.sha256(args.comparison.read_bytes()).hexdigest(),
        references=references, matplotlib=matplotlib.__version__, numpy=np.__version__,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        note='Descriptive latency plot. Tiered gates and baseline drift are reported separately.')
    (args.output / 'plot_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
