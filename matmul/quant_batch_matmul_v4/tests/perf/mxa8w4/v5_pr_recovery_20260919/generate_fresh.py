#!/usr/bin/env python3
"""Generate the 40 preselected M1 capacity/residue checks (no performance inputs)."""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('output', type=Path)
a = p.parse_args()
shapes = [(4088, 65528), (4096, 65536), (5568, 49152), (7160, 36856),
          (7168, 36864), (7176, 36872), (8192, 32768), (8200, 32760),
          (11008, 24576), (12280, 24568), (14784, 16384), (18560, 16384),
          (32768, 8192), (65528, 4096)]
cases = []
for i, (k, n) in enumerate(shapes):
    for dtype in ('fp16', 'bf16'):
        cases.append(dict(tag=f'FRESH_M1_{i:02}_{dtype}', m=1, k=k, n=n,
                          dtype=dtype, layout='nz', bias=False,
                          input_seed=20300101 + i, group='fresh_m1_nz_nobias'))
cases += [dict(c, tag=c['tag'] + '_bias', bias=True, group='fresh_m1_nz_bias')
          for c in cases if int(c['tag'].split('_')[2]) in (0, 3, 4, 5, 8, 12)]
with a.output.open('x') as f:
    f.write(json.dumps(cases, indent=2) + '\n')
