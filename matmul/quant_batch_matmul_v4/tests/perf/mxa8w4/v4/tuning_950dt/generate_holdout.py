#!/usr/bin/env python3
"""Seal an unseen 8 x 32 validation set before evaluating a frozen model.

No timing data is read. Results must not be used for fitting coefficients;
if used for tuning later, mark this set as training and generate a new holdout.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

SEED = 2026091901
M_EDGES = {
    'decode': [1, 2, 5, 23, 47, 79, 111, 143, 191, 207, 239, 253, 255, 256, 127, 129],
    'prefill': [256, 258, 263, 303, 335, 401, 479, 527, 607, 671, 751, 815, 911, 977, 1023, 1024],
}
BANDS = [('small', 'small'), ('core', 'core'), ('large', 'core'), ('core', 'large'),
         ('core', 'core'), ('core', 'core'), ('large', 'large'), ('large', 'large')]


def generate(prior, seed):
    used = {(int(r['m']), int(r['k']), int(r['n'])) for r in prior}
    # Keep the fixed main-network shapes out of this validation set too.
    used.update((m, 7168, 36864) for m in (1, 16, 64))
    rng = random.Random(seed)
    cases = []
    for phase in ('decode', 'prefill'):
        for i in range(32):
            m = M_EDGES[phase][i] if i < 16 else rng.randint(*( (1, 256) if phase == 'decode' else (256, 1024) ))
            bands = BANDS[i % len(BANDS)]
            rems = (8 * (i % 16), 8 * ((5 * i + 3) % 16))
            while True:
                dims = []
                for band, remainder in zip(bands, rems):
                    block = rng.randint(*{'small': (1, 6), 'core': (12, 63), 'large': (79, 255)}[band])
                    dims.append(128 * block + remainder)
                k, n = dims
                if (m, k, n) not in used:
                    break
            used.add((m, k, n))
            for layout in ('nd', 'nz'):
                for bias in (False, True):
                    group = f'{phase}_{layout}_{"bias" if bias else "nobias"}'
                    case = dict(tag=f'HOLDOUT_{group.upper()}_{i:03d}',
                        shape_id=f'HOLDOUT_{phase.upper()}{i:03d}', phase=phase, group=group,
                        m=m, k=k, n=n, dtype='fp16' if (i + i // 16) % 2 == 0 else 'bf16',
                        layout=layout, bias=bias, stratum=f'{bands[0]}_k_{bands[1]}_n',
                        candidate_ranking_audit=i in (0, 9, 18, 23))
                    for align in (64, 128, 256, 512, 1024):
                        case[f'k_mod_{align}'], case[f'n_mod_{align}'] = k % align, n % align
                    cases.append(case)
    assert len(cases) == 256
    assert len({r['tag'] for r in cases}) == 256
    assert len({(r['m'], r['k'], r['n']) for r in cases}) == 64
    for group in {r['group'] for r in cases}:
        rows = [r for r in cases if r['group'] == group]
        assert len(rows) == 32 and Counter(r['dtype'] for r in rows) == {'fp16': 16, 'bf16': 16}
        assert len({r['k_mod_128'] for r in rows}) == len({r['n_mod_128'] for r in rows}) == 16
        # Each dtype covers every 8-aligned residue, avoiding dtype/alignment confounding.
        for dtype in ('fp16', 'bf16'):
            subset = [r for r in rows if r['dtype'] == dtype]
            assert len({r['k_mod_128'] for r in subset}) == len({r['n_mod_128'] for r in subset}) == 16
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args()
    assert not args.output.exists(), 'Refuse to overwrite a sealed validation set'
    raw = args.prior.read_bytes()
    cases = generate(json.loads(raw), args.seed)
    args.output.mkdir(parents=True)
    payload = json.dumps(cases, indent=2).encode() + b'\n'
    (args.output / 'cases256.json').write_bytes(payload)
    (args.output / 'ranking_cases32.json').write_text(json.dumps([r for r in cases if r['candidate_ranking_audit']], indent=2) + '\n')
    manifest = dict(seed=args.seed, purpose='held-out validation; no timing-guided selection',
        status='sealed, not measured', count=256, base_shapes=64, candidate_ranking_audit_count=32,
        disjoint_from_prior_by='M/K/N irrespective of dtype/layout/bias',
        prior=str(args.prior), prior_sha256=hashlib.sha256(raw).hexdigest(),
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cases_sha256=hashlib.sha256(payload).hexdigest(),
        groups={g: dict(count=32, fp16=16, bf16=16) for g in sorted({r['group'] for r in cases})})
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
