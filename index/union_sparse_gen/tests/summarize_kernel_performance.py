# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Join msprof device durations with checked old/new launch manifests.

Expected names: round0_baseline/, round0_baseline_manifest.json, and corresponding
latest/round1/round2 files. Run test_kernel_quality.py once per profile directory.
This reader needs only Python's standard library, so it can run off-device.
"""
import argparse
import csv
from decimal import Decimal
import json
import math
from pathlib import Path
import statistics


def output_shapes(s):
    q=s['q_used'] if s['presence'][2] else s['q_storage']
    kv=s['kv_used'] if s['presence'][3] else s['kv_storage']
    g=sum((v+7)//8 for v in q)
    logical=max(1,max(((v+s['block_y']-1)//s['block_y'] for v in kv),default=0))
    u=min(8*s['top_k'],logical)
    return [[s['heads'],g,u],[s['heads'],g],[s['heads'],g,u*s['block_y']]]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--rounds',type=int,default=3)
    args=parser.parse_args()
    assert args.rounds>=1
    root=args.directory
    records={}
    evidence=[]
    for round_id in range(args.rounds):
        for version in ('baseline','latest'):
            prefix=f'round{round_id}_{version}'
            manifest=json.loads((root/(prefix+'_manifest.json')).read_text())
            files=list((root/prefix).rglob('op_summary*.csv'))
            assert len(files)==1,(prefix,files)
            with files[0].open(newline='',encoding='utf-8-sig') as stream:
                kernels=[r for r in csv.DictReader(stream) if r['OP Type']=='UnionSparseGen']
            kernels.sort(key=lambda r:Decimal(r['Task Start Time(us)'].strip()))
            expected=sum(m['warmup']+m['samples'] for m in manifest)
            assert len(kernels)==expected,(prefix,len(kernels),expected)
            offset=0
            for m in manifest:
                spec=m['spec']
                key=spec['id']
                n=m['warmup']+m['samples']
                rows=kernels[offset:offset+n]
                offset+=n
                expected_shape=output_shapes(spec)
                for row in rows:
                    shape=[[int(d) for d in sh.split(',')] for sh in row['Output Shapes'].strip('"').split(';')]
                    assert shape==expected_shape,(prefix,key,shape,expected_shape)
                samples=[float(r['Task Duration(us)']) for r in rows[m['warmup']:]]
                assert samples and min(samples)>0
                if key not in records:
                    records[key]=dict(spec=spec,input_sha=m['input_sha'],output_sha=m['output_sha'],
                                      baseline=[],latest=[],baseline_rounds=[],latest_rounds=[])
                r=records[key]
                assert r['spec']==spec and r['input_sha']==m['input_sha'] and r['output_sha']==m['output_sha'],(prefix,key)
                r[version].extend(samples)
                r[version+'_rounds'].append(statistics.median(samples))
            evidence.append(dict(profile=prefix,kernels=len(kernels),cases=len(manifest),
                                 csv=str(files[0].relative_to(root))))
    summary=[]
    for key,r in records.items():
        s=r['spec']
        old,new=statistics.median(r['baseline']),statistics.median(r['latest'])
        def p95(values):return sorted(values)[math.ceil(len(values)*.95)-1]
        def mode(cu,used):return 'both' if cu and used else 'cu' if cu else 'used'
        summary.append(dict(id=key,heads=s['heads'],total_q=sum(s['q_storage']),top_k=s['top_k'],
            mask=s['mask_type'],q_mode=mode(s['presence'][0],s['presence'][2]),
            kv_mode=mode(s['presence'][1],s['presence'][3]),samples_per_version=len(r['baseline']),
            baseline_median_us=old,latest_median_us=new,delta_us=new-old,change_pct=(new/old-1)*100,
            baseline_p95_us=p95(r['baseline']),latest_p95_us=p95(r['latest']),
            baseline_round_medians=r['baseline_rounds'],latest_round_medians=r['latest_rounds']))
    result=dict(rounds=args.rounds,cases=len(summary),evidence=evidence,
                median_change_pct=statistics.median(r['change_pct'] for r in summary),
                min_change_pct=min(r['change_pct'] for r in summary),
                max_change_pct=max(r['change_pct'] for r in summary),
                slower_over_10pct=sum(r['change_pct']>10 for r in summary),
                faster_over_10pct=sum(r['change_pct']< -10 for r in summary),results=summary)
    (root/'performance_summary.json').write_text(json.dumps(result,indent=2))
    (root/'performance_samples.json').write_text(json.dumps(records,indent=2))
    with (root/'performance_summary.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(summary[0]))
        writer.writeheader();writer.writerows(summary)
    print(json.dumps({k:v for k,v in result.items() if k not in ('results','evidence')},indent=2))


if __name__=='__main__':
    main()
