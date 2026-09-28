#!/usr/bin/env python3
"""Verify losslessly archived device Tasks and summarize the 2400-case experiment."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics

VERSIONS = ['cmct_before', 'v4', 'cmct_after']

def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def close(a,b):
    assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-8),(a,b)

def aggregate(rows):
    baseline=statistics.mean(r['cmct_us'] for r in rows)
    candidate=statistics.mean(r['v4_us'] for r in rows)
    worst=max(rows,key=lambda r:r['delta_us'])
    worst_pct=max(rows,key=lambda r:r['change_pct'])
    return dict(count=len(rows),cmct_mean_us=baseline,v4_mean_us=candidate,
        mean_latency_change_pct=100*(candidate/baseline-1),
        geometric_mean_change_pct=100*(math.exp(statistics.mean(math.log(r['v4_us']/r['cmct_us']) for r in rows))-1),
        arithmetic_mean_case_change_pct=statistics.mean(r['change_pct'] for r in rows),
        regressed_count=sum(r['delta_us']>0 for r in rows),
        regressed_beyond_both_cmct_count=sum(r['v4_us']>max(r['cmct_before_us'],r['cmct_after_us']) for r in rows),
        separated_repeat_ranges_count=sum(r['v4_repeat_min_us']>r['cmct_repeat_max_us'] for r in rows),
        regression_over_5us_count=sum(r['delta_us']>5 for r in rows),
        regression_over_10pct_count=sum(r['change_pct']>10 for r in rows),
        regression_over_10pct_vs_both_cmct_count=sum(min(r['change_vs_before_pct'],r['change_vs_after_pct'])>10 for r in rows),
        regression_over_5us_vs_both_cmct_count=sum(r['v4_us']-max(r['cmct_before_us'],r['cmct_after_us'])>5 for r in rows),
        worst_delta_us=worst['delta_us'],worst_delta_tag=worst['tag'],
        worst_change_pct=worst_pct['change_pct'],worst_change_tag=worst_pct['tag'],
        max_cmct_drift_pct=max(abs(r['cmct_drift_pct']) for r in rows),
        max_cmct_drift_us=max(abs(r['cmct_after_us']-r['cmct_before_us']) for r in rows),
        cmct_drift_over_5pct_count=sum(abs(r['cmct_drift_pct'])>5 for r in rows),
        median_abs_cmct_drift_pct=statistics.median(abs(r['cmct_drift_pct']) for r in rows),
        max_cmct_us=max(r['cmct_us'] for r in rows),max_v4_us=max(r['v4_us'] for r in rows))

def verify_report(path,expected,case_hash):
    data=json.loads(path.read_text())
    assert data['completed'] and data['all_pass'] and data['cases_sha256']==case_hash
    assert [r['tag'] for r in data['cases']]==[r['tag'] for r in expected]
    cfg=data['configuration']
    assert (cfg['warmup'],cfg['iterations'],cfg['repeats'])==(30,60,5)
    stride=330;raw_count=0;measured_count=0
    indexed={r['tag']:r for r in data['cases']}
    artifacts=path.with_suffix('')
    assert [b['tags'] for b in data['batches']]==data['batch_plan']
    for batch in data['batches']:
        taskpath=artifacts/batch['task_file']
        assert sha(taskpath)==batch['task_sha256']
        with gzip.open(taskpath,'rt') as f: tasks=list(csv.DictReader(f))
        assert len(tasks)==batch['raw_tasks']==len(batch['tags'])*stride
        source_tasks=[]
        for source in batch['source_files']:
            sourcepath=artifacts/source['file']
            assert sha(sourcepath)==source['sha256']
            with gzip.open(sourcepath,'rb') as f:
                assert hashlib.file_digest(f,'sha256').hexdigest()==source['original_sha256']
            with gzip.open(sourcepath,'rt',encoding='utf-8-sig') as f: source_tasks.extend(csv.DictReader(f))
        assert len(source_tasks)==len(tasks)
        # Compare the normalized archive to the original profiler CSV, including timestamps.
        raw_key=lambda r:(r['Start Time(us)'],r['Duration(us)'],r['Block Num'])
        norm_key=lambda r:(r['start_us'],r['duration_us'],r['block_num'])
        source_counter=Counter((Decimal(x.strip()),float(y),str(z)) for x,y,z in map(raw_key,source_tasks))
        norm_counter=Counter((Decimal(x.strip()),float(y),str(z)) for x,y,z in map(norm_key,tasks))
        assert source_counter==norm_counter
        for i,tag in enumerate(batch['tags']):
            row=indexed[tag];chunk=tasks[i*stride:(i+1)*stride]
            assert all(t['tag']==tag for t in chunk)
            assert all((t['warmup']=='True')==(j<30) for j,t in enumerate(chunk))
            samples=[float(t['duration_us']) for t in chunk[30:]]
            assert all(math.isfinite(x) and x>0 for x in samples)
            assert row['timing']['sample_tasks']==len(samples)==300
            close(statistics.mean(samples),row['timing']['summary']['mean_us'])
            for j,mean in enumerate(row['timing']['repeat_means_us']):
                close(statistics.mean(samples[j*60:(j+1)*60]),mean)
            assert row['pass_check'] and row['accuracy']['pass']
            assert row['accuracy']['all_rows_checked'] and row['accuracy']['full_k_checked']==row['k']
            assert row['inputs']['weight_format']==(50 if row['layout']=='nz' else 2)
            assert row['inputs']['bias_shape']==([1,row['n']] if row['bias'] else None)
            assert row['inputs']['weight_nz_logical_k0']==(32 if row['layout']=='nz' else None)
            assert row['accuracy']['checked_elements']==row['m']*len(row['accuracy']['sample_columns'])
        raw_count+=len(tasks);measured_count+=len(batch['tags'])*300
    assert raw_count==data['raw_tasks'] and measured_count==data['measured_tasks']
    return data

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--cases',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--partial',action='store_true',help='Summarize completed triplets only; never label a partial run complete')
    a=p.parse_args()
    cases=json.loads(a.cases.read_text());case_hash=sha(a.cases)
    groups=list(dict.fromkeys(r['group'] for r in cases))
    summaries={};comparisons=[];libraries={};raw_tasks=0;measured_tasks=0;exact_flags=[];runner_hashes=set()
    for group in groups:
        paths=[a.work/'results'/f'{group}.{v}.json' for v in VERSIONS]
        if a.partial and not all(p.exists() and json.loads(p.read_text()).get('completed') for p in paths):continue
        expected=[r for r in cases if r['group']==group]
        reports=[verify_report(p,expected,case_hash) for p in paths]
        assert reports[0]['library_sha256']==reports[2]['library_sha256']!=reports[1]['library_sha256']
        assert reports[0]['batch_plan']==reports[1]['batch_plan']==reports[2]['batch_plan']
        for version,report in zip(VERSIONS,reports):
            assert libraries.setdefault(version,report['library_sha256'])==report['library_sha256']
            runner_hashes.add(report['runner_sha256'])
            raw_tasks+=report['raw_tasks'];measured_tasks+=report['measured_tasks']
        group_rows=[]
        for expected,rows in zip(expected,zip(*(r['cases'] for r in reports))):
            assert all(all(row[k]==v for k,v in expected.items()) for row in rows)
            assert len({r['input_sha256'] for r in rows})==1
            for r in rows[1:]:
                assert r['reference_accuracy']['pass_check']
                assert r['reference_exact_equal']==(r['actual_bits_sha256']==rows[0]['actual_bits_sha256'])
                exact_flags.append(r['reference_exact_equal'])
            before,candidate,after=[r['timing']['summary']['mean_us'] for r in rows]
            baseline=(before+after)/2
            result=dict(expected,cmct_before_us=before,cmct_after_us=after,cmct_us=baseline,v4_us=candidate,
                delta_us=candidate-baseline,change_pct=100*(candidate/baseline-1),
                cmct_drift_pct=100*(after/before-1),
                change_vs_before_pct=100*(candidate/before-1),change_vs_after_pct=100*(candidate/after-1),
                v4_exact_equal=rows[1]['reference_exact_equal'],cmct_after_exact_equal=rows[2]['reference_exact_equal'],
                input_sha256=rows[0]['input_sha256'],cmct_output_sha256=rows[0]['actual_bits_sha256'],
                v4_output_sha256=rows[1]['actual_bits_sha256'],
                v4_repeat_min_us=min(rows[1]['timing']['repeat_means_us']),
                v4_repeat_max_us=max(rows[1]['timing']['repeat_means_us']),
                cmct_repeat_min_us=min(rows[0]['timing']['repeat_means_us']+rows[2]['timing']['repeat_means_us']),
                cmct_repeat_max_us=max(rows[0]['timing']['repeat_means_us']+rows[2]['timing']['repeat_means_us']),
                cmct_blocks=';'.join(rows[0]['timing']['block_nums']),v4_blocks=';'.join(rows[1]['timing']['block_nums']))
            group_rows.append(result)
        summaries[group]=aggregate(group_rows);comparisons.extend(group_rows)
        print(f'{group}: {len(group_rows)} cases verified',flush=True)
    assert comparisons,'No complete CMCT/v4/CMCT groups yet'
    assert len(runner_hashes)==1
    if not a.partial:assert len(comparisons)==2400 and len(summaries)==8
    cuts=defaultdict(list);dtype_layout_groups=defaultdict(list);matched_inputs={}
    for r in comparisons:
        key=(r['shape_id'],r['bias'])
        assert matched_inputs.setdefault(key,r['input_sha256'])==r['input_sha256']
        dtype_layout_groups[f"{r['phase']}_{r['layout']}_{r['dtype']}"].append(r)
        for key in ['phase','dtype','layout','stratum']:cuts[f"{key}={r[key]}"].append(r)
        cuts[f"{r['group']}/{r['dtype']}"].append(r)
        cuts[f"{r['phase']}/M="+('1' if r['m']==1 else '2-64' if r['m']<=64 else '65-128' if r['m']<=128 else '129-256' if r['m']<=256 else '257-512' if r['m']<=512 else '513-1024')].append(r)
        for axis in ['k','n']:
            cuts[f"{r['phase']}/{axis.upper()}="+('8-1024' if r[axis]<=1024 else '1025-9999' if r[axis]<10000 else '10000+')].append(r)
            for alignment in [64,128,256,512,1024]:
                cuts[f"{r['phase']}/{axis.upper()}%{alignment}={r[axis]%alignment}"].append(r)
    if not a.partial:assert len(dtype_layout_groups)==8 and all(len(v)==300 for v in dtype_layout_groups.values())
    summary=dict(complete=len(comparisons)==2400,case_count=len(comparisons),cases_sha256=case_hash,
        runner_sha256=next(iter(runner_hashes)),method='Per case: mean of 300 v4 device Tasks / average of two CMCT means (300 Tasks each); 30 warmups per version excluded',
        raw_tasks=raw_tasks,measured_tasks=measured_tasks,output_comparisons=len(exact_flags),
        all_outputs_exact_equal=all(exact_flags),nonexact_output_comparisons=sum(not f for f in exact_flags),
        library_sha256_by_version=libraries,groups=summaries,
        dtype_layout_groups={k:aggregate(v) for k,v in dtype_layout_groups.items()},overall=aggregate(comparisons),
        cuts={k:aggregate(v) for k,v in cuts.items()},
        worst_absolute=sorted(comparisons,key=lambda r:r['delta_us'],reverse=True)[:40],
        worst_relative=sorted(comparisons,key=lambda r:r['change_pct'],reverse=True)[:40])
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    matched={}
    for row in comparisons:
        dest=matched.setdefault(row['shape_id'],{k:row[k] for k in ['shape_id','phase','m','k','n','dtype']})
        prefix=f"{row['layout']}_{'bias' if row['bias'] else 'nobias'}"
        for metric in ['cmct_us','v4_us','delta_us','change_pct']:
            dest[f'{prefix}_{metric}']=row[metric]
    if not a.partial:
        assert len(matched)==600 and len({tuple(r) for r in matched.values()})==1
        with (a.output/'matched_variants.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(next(iter(matched.values()))));writer.writeheader();writer.writerows(matched.values())
    for name,rows in [('comparison',comparisons),('group_summary',[dict(group=k,**v) for k,v in summaries.items()]),
                      ('dtype_layout_groups',[dict(group=k,**v) for k,v in summary['dtype_layout_groups'].items()]),
                      ('cuts_summary',[dict(cut=k,**v) for k,v in summary['cuts'].items()])]:
        fields=list(rows[0])
        if name=='comparison':
            front=['tag','phase','layout','bias','dtype','m','k','n','cmct_us','v4_us','delta_us','change_pct',
                   'cmct_before_us','cmct_after_us','cmct_drift_pct']
            fields=front+[k for k in fields if k not in front]
        with (a.output/f'{name}.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    print(json.dumps({k:summary[k] for k in ['complete','case_count','raw_tasks','measured_tasks','all_outputs_exact_equal','overall']},indent=2))

if __name__=='__main__':main()
