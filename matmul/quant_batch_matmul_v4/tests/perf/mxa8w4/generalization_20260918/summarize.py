#!/usr/bin/env python3
"""Summarize complete brackets; never substitute partial jobs or failed outputs."""
import argparse
import collections
import csv
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parent
COMPARISONS={'current_vs_cmct':('candidate_us','cmct_us'),
             'current_vs_v4':('candidate_us','v4_us'),
             'v4_vs_cmct':('v4_us','cmct_us')}


def stats(rows,comparison):
    lhs,rhs=COMPARISONS[comparison]
    valid=[r for r in rows if r['valid_'+comparison]]
    if not valid:return dict(total=len(rows),valid=0,excluded=len(rows))
    delta=lambda r:r[lhs]-r[rhs]
    ratio=lambda r:r[lhs]/r[rhs]
    worst=max(valid,key=delta);worst_relative=max(valid,key=ratio)
    return dict(total=len(rows),valid=len(valid),excluded=len(rows)-len(valid),
        reference_mean_us=statistics.mean(r[rhs] for r in valid),
        measured_mean_us=statistics.mean(r[lhs] for r in valid),
        sum_latency_change_pct=100*(sum(r[lhs] for r in valid)/sum(r[rhs] for r in valid)-1),
        arithmetic_ratio_change_pct=100*(statistics.mean(ratio(r) for r in valid)-1),
        geomean_change_pct=100*(math.exp(statistics.mean(math.log(ratio(r)) for r in valid))-1),
        worst_delta_us=delta(worst),worst_delta_tag=worst['tag'],
        worst_relative_pct=100*(ratio(worst_relative)-1),worst_relative_tag=worst_relative['tag'],
        slower_cases=sum(delta(r)>0 for r in valid),over_5us=sum(delta(r)>=5 for r in valid),
        over_5pct=sum(ratio(r)>1.05 for r in valid),
        mean_no_regression=sum(delta(r) for r in valid)<=0,
        worst_below_5us=max(delta(r) for r in valid)<5,
        top_absolute=[dict(tag=r['tag'],m=r['m'],k=r['k'],n=r['n'],dtype=r['dtype'],
            reference_us=r[rhs],measured_us=r[lhs],delta_us=delta(r),change_pct=100*(ratio(r)-1))
            for r in sorted(valid,key=delta,reverse=True)[:10]])


def collect(source):
    leaves=json.loads((source/'leaves.json').read_text()) if (source/'leaves.json').exists() else []
    cases={r['tag']:r for r in json.loads((ROOT/'cases2400.json').read_text())}
    rows=[];reports={};seen=set()
    for leaf in leaves:
        parts={}
        for label,name in leaf['reports'].items():
            path=Path(name)
            # Archives retain the original path as provenance; resolve locally first.
            local=source/leaf['key']/(label+'.json')
            if local.exists():path=local
            report=json.loads(path.read_text()) if path.exists() else None
            if report and report.get('completed'):
                parts[label]={r['tag']:r for r in report['cases']}
                reports[str(path)]=report
            else:parts[label]={}
        for tag in leaf['tags']:
            assert tag not in seen,tag
            seen.add(tag)
            row=dict(cases[tag],batch=leaf['key'])
            entries={label:part.get(tag) for label,part in parts.items()}
            reference_digest=(entries.get('cmct_0') or {}).get('actual_sha256')
            for version,labels in {'cmct':['cmct_0','cmct_1'],'v4':['v4_0','v4_1'],'candidate':['candidate_0']}.items():
                available=[entries[label] for label in labels]
                row[version+'_complete']=all(r is not None and 'timing' in r for r in available)
                row[version+'_accuracy_pass']=row[version+'_complete'] and all(r['pass'] for r in available)
                row[version+'_us']=statistics.mean(r['timing']['summary']['mean_us'] for r in available) if row[version+'_complete'] else None
                row[version+'_numeric_equal']=all(r is not None and r.get('reference_exact_equal',version=='cmct') for r in available)
                # torch.equal treats +0 and -0 as equal. Use the recorded FP32
                # output bytes' digest for the stronger bit-exact statement.
                row[version+'_exact']=bool(reference_digest) and all(
                    r is not None and r.get('actual_sha256')==reference_digest for r in available)
                if len(labels)==2 and row[version+'_complete']:
                    row[version+'_drift_us']=available[1]['timing']['summary']['mean_us']-available[0]['timing']['summary']['mean_us']
            digests={r['input_sha256'] for r in entries.values() if r is not None}
            assert len(digests)<=1,(tag,digests)
            for comparison,(left,right) in COMPARISONS.items():
                lv,rv=left.removesuffix('_us'),right.removesuffix('_us')
                row['valid_'+comparison]=bool(row[lv+'_accuracy_pass'] and row[rv+'_accuracy_pass'])
                row[comparison+'_delta_us']=row[left]-row[right] if row['valid_'+comparison] else None
            rows.append(row)
    return rows,reports


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();output=args.output or args.results
    rows,reports=collect(args.results)
    groups=sorted({r['group'] for r in rows})
    def grouped(key):
        return {str(value):{comparison:stats([r for r in rows if key(r)==value],comparison) for comparison in COMPARISONS}
                for value in sorted({key(r) for r in rows})}
    summary=dict(completed=(args.results/'complete.json').exists(),cases=len(rows),
        report_count=len(reports),raw_tasks=sum(r['raw_tasks'] for r in reports.values()),
        measured_tasks=sum(r['measured_tasks'] for r in reports.values()),
        overall={comparison:stats(rows,comparison) for comparison in COMPARISONS},
        groups=grouped(lambda r:r['group']),
        group_dtype=grouped(lambda r:r['group']+'_'+r['dtype']),
        m_bands=grouped(lambda r:'M1' if r['m']==1 else 'M2_16' if r['m']<=16 else 'M17_64' if r['m']<=64 else 'M65_128' if r['m']<=128 else 'M129_256' if r['m']<=256 else 'M257_512' if r['m']<=512 else 'M513_1024'),
        k_mod64=grouped(lambda r:r['k']%64),n_mod64=grouped(lambda r:r['n']%64),
        failures=[{k:v for k,v in r.items() if k in ('tag','group','m','k','n','dtype','batch') or k.endswith('_complete') or k.endswith('_accuracy_pass')}
                  for r in rows if not all(r[v+'_accuracy_pass'] for v in ('cmct','v4','candidate'))])
    # Report drift without deleting inconvenient samples or changing acceptance.
    summary['accuracy']={v:dict(complete=sum(r[v+'_complete'] for r in rows),
        passed=sum(r[v+'_accuracy_pass'] for r in rows),
        exact_vs_cmct=sum(r[v+'_exact'] for r in rows)) for v in ('cmct','v4','candidate')}
    summary['reference_drift']={v:dict(
        over_5us=sum(abs(r.get(v+'_drift_us',0))>=5 for r in rows),
        max_abs_us=max((abs(r.get(v+'_drift_us',0)) for r in rows),default=0),
        tags_over_5us=[r['tag'] for r in rows if abs(r.get(v+'_drift_us',0))>=5])
        for v in ('cmct','v4')}
    if summary['completed']:
        final=json.loads((args.results/'complete.json').read_text())
        assert len(rows)==final['cases']
    output.mkdir(parents=True,exist_ok=True)
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (output/'comparison_cases.json').write_text(json.dumps(rows,indent=2)+'\n')
    if rows:
        fields=list(dict.fromkeys(k for row in rows for k in row))
        with (output/'comparison_cases.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    print(json.dumps(dict(completed=summary['completed'],cases=len(rows),
        failures=len(summary['failures']),groups={g:{c:{k:v for k,v in st.items() if k in ('valid','sum_latency_change_pct','worst_delta_us','over_5us')} for c,st in gs.items()} for g,gs in summary['groups'].items()}),indent=2))


if __name__=='__main__':main()
