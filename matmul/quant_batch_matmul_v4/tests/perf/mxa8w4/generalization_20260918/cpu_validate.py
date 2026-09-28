#!/usr/bin/env python3
"""Compare frozen v4/current host probes; this does not measure device performance."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
PROFILES = {'PR32': (992, 134217728), 'DT32': (2240, 117440512)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v4-probe', type=Path)
    parser.add_argument('--candidate-probe', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reuse', action='store_true', help='Verify saved probe outputs without executing probes')
    args = parser.parse_args()
    cases = json.loads((ROOT / 'cases2400.json').read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    tsv = ''.join(f"{r['tag']} {r['m']} {r['k']} {r['n']} {r['dtype']} "
                  f"{int(r['layout'] == 'nz')} {int(r['bias'])} auto 0 0 0 0 0 0 0\n" for r in cases)
    case_path = args.output / 'cases2400.tsv'
    if args.reuse:
        assert case_path.read_text() == tsv
    else:
        assert args.v4_probe and args.candidate_probe
        case_path.write_text(tsv)
    summary = {}
    provenance = []
    for profile, (hbm, l2_capacity) in PROFILES.items():
        rows = {}
        for version in ('v4', 'candidate'):
            destination = args.output / f'{version}_{profile}.jsonl.gz'
            if not args.reuse:
                assert not destination.exists(), destination
                probe = getattr(args, version + '_probe').resolve()
                command = [str(probe), '32', '253952', '524288', '65536', '65536',
                           '262144', str(l2_capacity), str(case_path.resolve())]
                environment = dict(PROBE_HBM_BYTES_PER_CYCLE=str(hbm),
                                   PROBE_L2_BYTES_PER_CYCLE='3200',
                                   PROBE_CORE_FREQ_GHZ='1.65', PROBE_VECTOR_FREQ_GHZ='1.65')
                result = subprocess.run(command, env={**os.environ, **environment},
                                        capture_output=True, check=True)
                with gzip.open(destination, 'wb') as stream:
                    stream.write(result.stdout)
                provenance.append(dict(profile=profile, version=version, command=command,
                                       environment=environment,
                                       probe_sha256=hashlib.sha256(probe.read_bytes()).hexdigest()))
            with gzip.open(destination, 'rt') as stream:
                entries = [json.loads(line) for line in stream]
            assert len(entries) == len(cases)
            rows[version] = {r['tag']: r for r in entries}
            assert set(rows[version]) == {r['tag'] for r in cases}
            for case in cases:
                result = rows[version][case['tag']]
                assert result['shape_mkn'] == [case[k] for k in ('m', 'k', 'n')]
                assert result['dtype'] == case['dtype']
                assert result['nz'] == int(case['layout'] == 'nz')
                assert result['bias'] == int(case['bias'])
                assert result['exact_cover'] and result['scheduler_aic_aiv_equal']
                assert result['score']['hbmBytesPerCycle'] == hbm
                assert result['score']['l2BytesPerCycle'] == 3200
        old, new = rows['v4'], rows['candidate']
        changed = [tag for tag in old if old[tag]['tiling_words'] != new[tag]['tiling_words']]
        summary[profile] = dict(count=len(cases),
            invalid={v: [tag for tag, r in values.items() if not r['valid']] for v, values in rows.items()},
            changed=changed, score_changed=[tag for tag in old if old[tag]['score'] != new[tag]['score']],
            changes={tag: {v: {k: rows[v][tag][k] for k in ('tiling_words', 'score')}
                           for v in rows} for tag in changed})
    destination = args.output / 'summary.json'
    if args.reuse:
        assert json.loads(destination.read_text()) == summary
    else:
        destination.write_text(json.dumps(summary, indent=2) + '\n')
        (args.output / 'probe_runs.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps({p: {k: v for k, v in r.items() if k != 'changes'}
                      for p, r in summary.items()}, indent=2))


if __name__ == '__main__':
    main()
