#!/usr/bin/env python3
"""Deterministic, paired layout/bias generalization of MX A8W4 matmul."""
import argparse
import collections
import csv
import itertools
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parent
PREFILL_BOUNDARIES = [256,257,263,271,287,319,383,511,512,513,767,768,769,1023,1024]
BASES = [256, 512, 768, 1024, 1536, 2048, 4096, 6144, 8192, 12288,
         16384, 24576, 32768, 49152, 65280]
ANCHORS = {
    'decode': [(1,7168,36864), (16,7168,36864), (64,7168,36864),
        (16,14784,8192), (16,5568,6656), (1,512,32768), (1,6144,576),
        (1,6144,1536), (4,1904,1816), (4,8056,7944), (64,7056,7976),
        (64,49856,13248), (7,18560,30272), (1,8,8), (128,13824,5120), (256,11008,8192),
        (4,32,32), (7,40,56), (8,56,40), (15,64,64), (16,72,120),
        (17,120,72)],
    'prefill': [(256,11008,8192), (257,13824,5120), (511,4256,7960),
        (1024,2184,3472), (1024,2656,7776), (1024,4952,8344),
        (1024,7224,3136), (256,8192,12544), (256,8192,14336),
        (1024,6584,4400), (1024,8376,6936), (1024,8376,7400),
        (256,8,8), (257,16,24), (511,24,16), (512,32,32), (513,40,56),
        (767,56,40), (768,64,64), (769,72,120), (1023,120,72), (1024,128,128)],
}


def generate(seed):
    rng = random.Random(seed)
    base_rows = []
    for scenario in ('decode','prefill'):
        if scenario=='decode':
            ms=list(range(1,257))
        else:
            pool=sorted(set(range(256,1025))-set(PREFILL_BOUNDARIES))
            ms=PREFILL_BOUNDARIES+rng.sample(pool,256-len(PREFILL_BOUNDARIES))
        rng.shuffle(ms)
        shapes = []
        # The Cartesian residues cover every K/N mod128 pair. The extra bits
        # are stratified independently, providing marginal mod256/512 coverage.
        for a, b in itertools.product(range(16), repeat=2):
            m = ms[a*16+b]
            kr = a*8 + 128*((a+b) % 2) + 256*((a+b//2) % 2)
            nr = b*8 + 128*((a+b//2) % 2) + 256*((a//2+b//4) % 2)
            while True:
                k = max(512, rng.choice(BASES)//512*512) + kr
                n = max(512, rng.choice(BASES)//512*512) + nr
                if k*n <= 512*1024*1024 and m*n <= 32*1024*1024 and m*k*n <= 2**37:
                    break
            dtype = 'fp16' if (a//4 + b//4) % 2 == 0 else 'bf16'
            shapes.append((m, k, n, dtype, 'residue_grid'))
        # Identical important shapes are checked in both output dtypes.
        for shape in ANCHORS[scenario]:
            for dtype in ('fp16', 'bf16'):
                shapes.append((*shape, dtype, 'anchor'))
        assert len(shapes) == 300
        assert collections.Counter(x[3] for x in shapes) == {'fp16':150, 'bf16':150}
        assert len({x[:4] for x in shapes}) == 300
        for index, (m,k,n,dtype,kind) in enumerate(shapes):
            base_rows.append(dict(base_tag=f'{scenario}_{index:03d}', scenario=scenario,
                m=m, k=k, n=n, dtype=dtype, kind=kind, input_seed=seed+len(base_rows)*7919))
    cases = []
    for row in base_rows:
        for layout, bias in itertools.product(('nd','nz'), (False,True)):
            group = f"{row['scenario']}_{layout}_{'bias' if bias else 'nobias'}"
            cases.append(dict(row, tag=f"{group}_{row['base_tag'].rsplit('_',1)[1]}",
                group=group, layout=layout, bias=bias,
                packed_weight_bytes=row['k']*row['n']//2,
                **{f'{axis}_mod{align}': row[axis]%align for axis in ('k','n')
                   for align in (16,32,64,128,256,512)}))
    return cases


def coverage(cases):
    report = {}
    for group in sorted({r['group'] for r in cases}):
        rows = [r for r in cases if r['group']==group]
        assert len(rows)==300
        if rows[0]['scenario']=='decode':
            assert {r['m'] for r in rows}==set(range(1,257))
        else:
            assert all(256<=r['m']<=1024 for r in rows)
            assert set(PREFILL_BOUNDARIES)<={r['m'] for r in rows}
        assert all(r['k']%8==r['n']%8==0 for r in rows)
        entry = dict(count=len(rows), dtypes=dict(collections.Counter(r['dtype'] for r in rows)),
            m_values=sorted({r['m'] for r in rows}),
            ranges={axis:[min(r[axis] for r in rows),max(r[axis] for r in rows)] for axis in ('m','k','n')},
            residue_pairs_mod128=len({(r['k']%128,r['n']%128) for r in rows}), residues={})
        assert entry['residue_pairs_mod128']==256
        for axis in ('k','n'):
            for align in (16,32,64,128,256,512):
                histogram = collections.Counter(r[axis]%align for r in rows)
                assert set(histogram)==set(range(0,align,8)), (group,axis,align,sorted(histogram))
                entry['residues'][f'{axis}_mod{align}'] = dict(sorted(histogram.items()))
                for dtype in ('fp16','bf16'):
                    assert {r[axis]%align for r in rows if r['dtype']==dtype}==set(range(0,align,8))
        report[group]=entry
    assert len(cases)==2400 and len(report)==8
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=20260918)
    parser.add_argument('--output',type=Path,default=ROOT)
    args=parser.parse_args()
    cases=generate(args.seed)
    cov=coverage(cases)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'cases2400.json').write_text(json.dumps(cases,indent=2)+'\n')
    with (args.output/'cases2400.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(cases[0]));writer.writeheader();writer.writerows(cases)
    (args.output/'coverage.json').write_text(json.dumps(dict(seed=args.seed,groups=cov),indent=2)+'\n')
    print(json.dumps({g:{k:v for k,v in r.items() if k!='residues'} for g,r in cov.items()},indent=2))


if __name__=='__main__':
    main()
