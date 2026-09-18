#!/usr/bin/env python3
"""Serial CMCT/v4/current/v4/CMCT brackets with resumable, deterministic batches."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import random
import subprocess
import time

ROOT=Path(__file__).resolve().parent
SEQUENCE=[('cmct',0),('v4',0),('candidate',0),('v4',1),('cmct',1)]


def write(path,obj):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(obj,indent=2)+'\n')
    temporary.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('cmct','v4','candidate'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--case-file',type=Path,default=ROOT/'cases2400.json')
    parser.add_argument('--device',type=int,default=0)
    parser.add_argument('--batch-size',type=int,default=50)
    parser.add_argument('--warmup',type=int,default=30)
    parser.add_argument('--iterations',type=int,default=20)
    parser.add_argument('--repeats',type=int,default=5)
    parser.add_argument('--groups',nargs='+')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    assert args.batch_size>0
    args.output=args.output.resolve()
    if args.output.exists():assert args.resume,'Existing output requires --resume'
    args.output.mkdir(parents=True,exist_ok=True)
    lock=open(f'/tmp/mxa8w4_generalization_device_{args.device}.lock','w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    packages={name:getattr(args,name).resolve() for name in ('cmct','v4','candidate')}
    for package in packages.values():
        assert (package/'op_api/lib/libcust_opapi.so').is_file(),package
    cases=json.loads(args.case_file.read_text())
    groups=args.groups or sorted({c['group'] for c in cases})
    indices=list(range(300));random.Random(20260918).shuffle(indices)
    by_group={g:{int(c['base_tag'].rsplit('_',1)[1]):c['tag'] for c in cases if c['group']==g} for g in groups}
    schedule=[]
    for offset in range(0,300,args.batch_size):
        for group in groups:
            schedule.append(dict(key=f'{group}_batch{offset//args.batch_size:02d}',
                group=group,tags=[by_group[group][i] for i in indices[offset:offset+args.batch_size]]))
    config=dict(packages={k:str(v) for k,v in packages.items()},case_file=str(args.case_file.resolve()),
        case_file_sha256=hashlib.sha256(args.case_file.read_bytes()).hexdigest(),
        runner_sha256=hashlib.sha256((ROOT/'batch_bench.py').read_bytes()).hexdigest(),
        device=args.device,batch_size=args.batch_size,warmup=args.warmup,
        iterations=args.iterations,repeats=args.repeats,groups=groups,sequence=SEQUENCE)
    if (args.output/'config.json').exists():
        assert json.loads((args.output/'config.json').read_text())==json.loads(json.dumps(config))
    else:write(args.output/'config.json',config)
    write(args.output/'schedule.json',schedule)
    jobs_path=args.output/'jobs.json'
    jobs=json.loads(jobs_path.read_text()) if jobs_path.exists() else []
    leaves=[]

    def bracket(batch):
        key=batch['key'];tags=batch['tags'];folder=args.output/key
        folder.mkdir(exist_ok=True)
        reports={};failures=[]
        for version,trial in SEQUENCE:
            label=f'{version}_{trial}';path=folder/(label+'.json')
            cmd=['bash',str(ROOT/'run_python.sh'),str(packages[version]),str(ROOT/'batch_bench.py'),
                '--version',version,'--package',str(packages[version]),'--output',str(path),
                '--case-file',str(args.case_file.resolve()),'--reference',str(folder/'references'),
                '--device',str(args.device),'--warmup',str(args.warmup),'--iterations',str(args.iterations),
                '--repeats',str(args.repeats),'--cases',*tags]
            if label=='cmct_0':cmd+=['--save-reference']
            else:cmd+=['--allow-missing-reference']
            report=json.loads(path.read_text()) if path.exists() else None
            # Keep an interrupted/failed attempt; never overwrite its record.
            attempted=any(j['output']==str(path) for j in jobs)
            if report is None and not attempted:
                job=dict(batch=key,label=label,output=str(path),command=cmd,started=time.time(),completed=False)
                jobs.append(job);write(jobs_path,jobs)
                print('START',key,label,'cases',len(tags),flush=True)
                with (folder/(label+'.log')).open('w') as log:
                    try:
                        result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
                        job['returncode']=result.returncode
                    except subprocess.TimeoutExpired:
                        job['returncode']='timeout'
                report=json.loads(path.read_text()) if path.exists() else None
                job.update(finished=time.time(),completed=bool(report and report.get('completed')))
                write(jobs_path,jobs)
                print('DONE',key,label,'completed',job['completed'],flush=True)
            reports[label]=str(path)
            if not report or not report.get('completed'):
                failures.append(label)
                if len(tags)>1:
                    write(folder/'split.json',dict(reason='runtime_or_timing_failure',failed_label=label,parent_tags=tags))
                    middle=len(tags)//2
                    for suffix,child in [('a',tags[:middle]),('b',tags[middle:])]:
                        bracket(dict(key=key+suffix,group=batch['group'],tags=child))
                    return
        leaf=dict(batch, reports=reports,runtime_failures=failures)
        leaves.append(leaf)
        write(args.output/'leaves.json',leaves)
        print('BRACKET_DONE',key,'finished_cases',sum(len(x['tags']) for x in leaves),flush=True)

    for batch in schedule:bracket(batch)
    write(args.output/'complete.json',dict(completed=True,cases=sum(len(x['tags']) for x in leaves),
        groups=groups,leaf_batches=len(leaves),runtime_failure_cases=sum(len(x['tags']) for x in leaves if x['runtime_failures'])))
    print('COMPLETE',len(leaves),'brackets',flush=True)


if __name__=='__main__':main()
