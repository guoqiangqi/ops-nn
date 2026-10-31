"""Join identical inputs across two independent A/B windows; retain all groups."""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--results', type=Path, required=True)
p.add_argument('--base', required=True)
p.add_argument('--candidate', required=True)
p.add_argument('--suffix', default='perf')
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()

def load(tag, order):
    path = a.results/f'{tag}_{a.suffix}_{order}.json'
    data = json.loads(path.read_text())
    return {json.dumps(r.get('spec',{'w':r.get('w'),'k':r.get('k')}),sort_keys=True):r
            for r in data['records']}

bf,br,cf,cr = [load(tag,order) for tag,order in
    [(a.base,'forward'),(a.base,'reverse'),(a.candidate,'forward'),(a.candidate,'reverse')]]
assert bf.keys()==br.keys()==cf.keys()==cr.keys(), 'incomplete or different input sets'
rows = []
for key in bf:
    b,c = [bf[key],br[key]],[cf[key],cr[key]]
    ratios = [y['formal']['event_median_us']/x['formal']['event_median_us'] for x,y in zip(b,c)]
    envelopes = [max(y['formal']['event_us'])/min(x['formal']['event_us']) for x,y in zip(b,c)]
    stable_bad = [min(y['formal']['event_us'])/max(x['formal']['event_us']) for x,y in zip(b,c)]
    decision = 'gain' if max(envelopes)<.95 else ('regression' if min(stable_bad)>1.05 else 'no_clear_gain')
    rows.append(dict(spec=json.loads(key),ratios=ratios,group_envelopes=envelopes,
        base_us=[x['formal']['event_median_us'] for x in b],
        candidate_us=[x['formal']['event_median_us'] for x in c],decision=decision,
        E=c[0].get('E'),D=c[0].get('D_row_unique'),actual_union_count=c[0]['actual_union_count'],
        U=c[0]['U'],G=c[0]['G'],output_bytes=c[0]['output_bytes'],padding_ratio=c[0]['padding_ratio']))
summary = dict(base=a.base,candidate=a.candidate,cases=len(rows),
    stable_gains=sum(r['decision']=='gain' for r in rows),
    stable_regressions=sum(r['decision']=='regression' for r in rows),rows=rows)
a.out.parent.mkdir(parents=True,exist_ok=True)
a.out.write_text(json.dumps(summary,indent=2))
print(json.dumps({k:v for k,v in summary.items() if k!='rows'}))
for r in rows:
    if r['decision']=='regression': print('REGRESSION',r['spec'],r['ratios'])
