#!/usr/bin/env python3
"""Independently check recorded task counts, means, inputs and loaded host libraries."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics

from summarize import collect, COMPARISONS, stats

ROOT=Path(__file__).resolve().parent


def close(a,b):
    assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-8),(a,b)


def equal_record(a,b):
    """Allow harmless libm/Python rounding differences when auditing on another host."""
    if isinstance(a,dict):
        assert isinstance(b,dict) and a.keys()==b.keys()
        for key in a:equal_record(a[key],b[key])
    elif isinstance(a,list):
        assert isinstance(b,list) and len(a)==len(b)
        for left,right in zip(a,b):equal_record(left,right)
    elif isinstance(a,float):
        close(a,b)
    else:
        assert a==b,(a,b)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--versions',type=Path,default=ROOT/'versions.json')
    parser.add_argument('--require-complete',action='store_true')
    args=parser.parse_args()
    rows,reports=collect(args.results)
    cases={r['tag']:r for r in json.loads((ROOT/'cases2400.json').read_text())}
    digest=hashlib.sha256((ROOT/'cases2400.json').read_bytes()).hexdigest()
    runner_digest=hashlib.sha256((ROOT/'batch_bench.py').read_bytes()).hexdigest()
    frozen=json.loads((args.results/'config.json').read_text())
    jobs={j['output']:j for j in json.loads((args.results/'jobs.json').read_text())}
    assert frozen['case_file_sha256']==digest and frozen['runner_sha256']==runner_digest
    versions=json.loads(args.versions.read_text())
    summary=json.loads((args.results/'summary.json').read_text())
    assert summary['cases']==len(rows)
    if args.require_complete:
        assert summary['completed'] and len(rows)==2400 and {r['tag'] for r in rows}==set(cases)
    raw_count=measured_count=0
    for name,report in reports.items():
        assert report['completed'] and report['case_file_sha256']==digest,name
        path=Path(name);config=report['configuration']
        job=jobs[config['output']]
        assert job.get('returncode')==0 and job['completed'],(name,job)
        assert report['runner_sha256']==runner_digest
        assert report['metadata']['script_sha256']==hashlib.sha256((ROOT.parent/'bench.py').read_bytes()).hexdigest()
        for key in ('warmup','iterations','repeats','device'):
            assert config[key]==frozen[key]
        assert [r['tag'] for r in report['cases']]==config['cases']
        assert len(set(config['cases']))==len(config['cases'])
        assert report['all_pass']==all(r['pass'] for r in report['cases'])
        hosts=[r for r in report['metadata']['loaded_libraries']['files'] if Path(r['path']).name=='libcust_opmaster_rt2.0.so']
        assert len(hosts)==1 and hosts[0]['sha256']==versions[report['version']]['host_sha256']
        task_file=path.with_name(path.stem+'_tasks.csv.gz')
        with gzip.open(task_file,'rt',newline='') as f:tasks=list(csv.DictReader(f))
        per_case=config['warmup']+config['iterations']*config['repeats']
        assert len(tasks)==report['raw_tasks']==len(report['cases'])*per_case
        for index,row in enumerate(report['cases']):
            case=cases[row['tag']]
            for key in ('m','k','n','dtype','layout','bias','input_seed','group'):
                assert row[key]==case[key],(row['tag'],key)
            inputs=row['inputs']
            # CANN 9.2 reports the packed NZ tensor as FRACTAL_NZ_C0_16 (50):
            # 16 packed bytes correspond to 32 logical FP4 elements.
            assert inputs['weight_format']==(2 if case['layout']=='nd' else 50)
            assert inputs['weight_shape']==[case['k']//2,case['n']]
            assert inputs['weight_stride']==[1,case['k']//2]
            assert inputs['bias_shape']==([1,case['n']] if case['bias'] else None)
            scale_k=(case['k']+63)//64
            assert inputs['x_scale_shape']==[case['m'],scale_k,2]
            assert inputs['weight_scale_shape']==[scale_k,case['n'],2]
            if 'reference_accuracy' in row:
                assert row['reference_accuracy']['checked_elements']==case['m']*case['n']
            if 'cpu_accuracy' in row:
                check=row['cpu_accuracy']
                assert check['checked_elements']==case['m']*len(check['sample_columns'])
                assert check['full_k_checked']==case['k'] and check['all_rows_checked']
            chunk=tasks[index*per_case:(index+1)*per_case]
            assert all(t['tag']==row['tag'] for t in chunk)
            assert all(t['warmup']=='True' for t in chunk[:config['warmup']])
            measured=chunk[config['warmup']:]
            assert all(t['warmup']=='False' for t in measured)
            assert len(measured)==row['timing']['sample_tasks']==config['iterations']*config['repeats']
            values=[float(t['duration_us']) for t in measured]
            assert all(v>0 and math.isfinite(v) for v in values)
            close(statistics.mean(values),row['timing']['summary']['mean_us'])
            for repeat in range(config['repeats']):
                part=measured[repeat*config['iterations']:(repeat+1)*config['iterations']]
                assert [int(t['iteration']) for t in part]==list(range(config['iterations']))
                assert all(int(t['repeat'])==repeat for t in part)
                close(statistics.mean(float(t['duration_us']) for t in part),row['timing']['repeat_means_us'][repeat])
            measured_count+=len(measured)
        raw_count+=len(tasks)
        assert report['measured_tasks']==len(report['cases'])*config['iterations']*config['repeats']
    assert raw_count==summary['raw_tasks'] and measured_count==summary['measured_tasks']
    assert len(reports)==summary['report_count']
    for comparison in COMPARISONS:
        equal_record(stats(rows,comparison),summary['overall'][comparison])
    assert set(summary['groups'])=={r['group'] for r in rows}
    for group,values in summary['groups'].items():
        selected=[r for r in rows if r['group']==group]
        if args.require_complete:assert len(selected)==300
        for comparison in COMPARISONS:equal_record(stats(selected,comparison),values[comparison])
    print(json.dumps(dict(records_verified=True,completed=summary['completed'],cases=len(rows),
        reports=len(reports),raw_tasks=raw_count,measured_tasks=measured_count,
        accuracy_or_runtime_failure_cases=len(summary['failures'])),indent=2))


if __name__=='__main__':main()
