#!/usr/bin/env python3
"""Candidate screening with identical group batches and two archived full-output hashes."""
import argparse
import csv
from decimal import Decimal
import gc
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import statistics
import time
import traceback
import zlib

HERE=Path(__file__).resolve().parent

def log(stage,**data):
    print(json.dumps(dict(stage=stage,utc_seconds=time.time(),**data)),flush=True)

def batches(cases,limit=24,byte_limit=4*1024**3):
    result=[];current=[];used=0
    for case in cases:
        m,k,n=[case[x] for x in ['m','k','n']]
        size=m*k + ((k+31)//32)*((n+15)//16)*256 + (m+n)*((k+63)//64)*2 + m*n*2
        if current and (case['group'] != current[-1]['group'] or len(current)>=limit or used+size>byte_limit):
            result.append(current);current=[];used=0
        current.append(case);used+=size
    if current:result.append(current)
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cases',type=Path,required=True)
    p.add_argument('--group',required=True)
    p.add_argument('--version',required=True)
    p.add_argument('--package',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--save-reference',action='store_true')
    p.add_argument('--reference-hashes',action='store_true',
                   help='Reference directory contains GROUP.cmct_before/after.json; require exact complete-output SHA256 equality.')
    p.add_argument('--device',type=int,default=0)
    p.add_argument('--seed',type=int,default=20260918)
    p.add_argument('--warmup',type=int,default=30)
    p.add_argument('--iterations',type=int,default=60)
    p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--check-cols',type=int,default=32)
    p.add_argument('--profile-scratch',type=Path,default=os.environ.get('QBMM_PROFILE_SCRATCH'),
                   help='Temporary profiler storage; verified compressed CSVs remain beside the report.')
    a=p.parse_args()
    assert not a.output.exists()
    assert a.package.resolve()==Path(os.environ['ASCEND_CUSTOM_OPP_PATH']).resolve()
    selected=[c for c in json.loads(a.cases.read_text()) if a.group=='all' or c['group']==a.group]
    assert selected
    plan=batches(selected)
    hash_references={}; reference_files=[]
    if a.reference_hashes:
        assert not a.save_reference
        for group in dict.fromkeys(c['group'] for c in selected):
            pair=[]
            for version in ['cmct_before','cmct_after']:
                path=a.reference/f'{group}.{version}.json'
                data=json.loads(path.read_text())
                assert data['completed'] and data['all_pass'] and data['group']==group
                assert data['cases_sha256']==hashlib.sha256(a.cases.read_bytes()).hexdigest()
                assert len(data['cases'])==300 and len({c['tag'] for c in data['cases']})==300
                reference_files.append(dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                pair.append({c['tag']:c for c in data['cases']})
            assert pair[0].keys()==pair[1].keys()
            for tag, first in pair[0].items():
                last=pair[1][tag]
                for key in ['m','k','n','dtype','layout','bias','seed','input_sha256','actual_bits_sha256']:
                    assert first[key]==last[key],(tag,key)
                assert first['pass_check'] and last['pass_check']
                assert tag not in hash_references
                hash_references[tag]=first
    spec=importlib.util.spec_from_file_location('mxa8w4_bench',HERE.parent.parent/'bench.py')
    b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
    torch,np=b.torch,b.np
    torch.set_num_threads(8)
    # Startup errors precede creation of a report and can be retried separately.
    torch.npu.set_device(a.device)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    artifacts=a.output.with_suffix('');artifacts.mkdir(exist_ok=False)
    a.reference.mkdir(parents=True,exist_ok=True)
    report=dict(schema_version=1,version=a.version,group=a.group,
                configuration={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
                metadata=b.environment_metadata(a),runner_sha256=b.sha256_file(__file__),
                cases_sha256=b.sha256_file(a.cases),batch_plan=[[c['tag'] for c in batch] for batch in plan],
                completed=False,all_pass=False,cases=[],batches=[],reference_files=reference_files,
                comparison_protocol='two_archived_cmct_full_output_hashes' if a.reference_hashes else 'full_reference_arrays')
    def save():b.write_report(a.output,report)
    save()
    try:
        with torch.inference_mode():
            for batch_index,group_cases in enumerate(plan):
                runs=[];rows=[]
                for case in group_cases:
                    tag=case['tag'];m,k,n=[case[x] for x in ['m','k','n']]
                    dtype=torch.float16 if case['dtype']=='fp16' else torch.bfloat16
                    seed=(a.seed+zlib.crc32(case['shape_id'].encode()))%2**32
                    log('prepare',version=a.version,group=a.group,batch=batch_index,tag=tag)
                    cpu=b.make_cpu_inputs(m,k,n,seed,dtype if case['bias'] else None)
                    run,info=b.make_device_op(cpu,dtype,f'npu:{a.device}',case['layout'])
                    output=run();torch.npu.synchronize()
                    actual=output.cpu();bits=actual.view(torch.uint16).numpy()
                    cols=b.sample_columns(n,a.check_cols,seed)
                    expected=b.cpu_reference(cpu,cols,dtype)
                    accuracy=b.accuracy_metrics(actual[:,cols].float(),expected)
                    accuracy.update(all_rows_checked=True,full_k_checked=k,sample_columns=cols.tolist())
                    row=dict(case,seed=seed,input_sha256=cpu['digest'],inputs=info,accuracy=accuracy,
                             actual_bits_sha256=hashlib.sha256(memoryview(bits)).hexdigest(),
                             reference_encoding='npy uint16 view of output FP16/BF16 (no numerical conversion)',
                             batch_index=batch_index,pass_check=accuracy['pass'])
                    report['cases'].append(row);save()
                    assert accuracy['pass'],(tag,accuracy)
                    reference=a.reference/(tag+'.npy');meta_path=a.reference/(tag+'.json')
                    if a.reference_hashes:
                        reference_row=hash_references[tag]
                        for key in ['m','k','n','dtype','layout','bias','seed','input_sha256','actual_bits_sha256']:
                            assert row[key]==reference_row[key],(tag,key)
                        row['reference_exact_equal']=True
                        row['reference_accuracy']=dict(pass_check=True,max_abs=0.0,checked_elements=m*n,
                                                       method='SHA256 of complete uint16 output against both CMCT runs')
                    elif a.save_reference:
                        assert not reference.exists() and not meta_path.exists()
                        np.save(reference,bits)
                        meta_path.write_text(json.dumps(dict(input_sha256=row['input_sha256'],actual_bits_sha256=row['actual_bits_sha256'],shape=[m,n],dtype=case['dtype'])))
                    else:
                        meta=json.loads(meta_path.read_text())
                        assert meta['input_sha256']==row['input_sha256'] and meta['shape']==[m,n] and meta['dtype']==case['dtype']
                        ref=np.load(reference)
                        exact=bool(np.array_equal(bits,ref));row['reference_exact_equal']=exact
                        if exact:row['reference_accuracy']=dict(pass_check=True,max_abs=0.0,checked_elements=m*n)
                        else:
                            metrics=b.accuracy_metrics(actual.float(),torch.from_numpy(ref).view(dtype).float())
                            row['reference_accuracy']=dict(metrics,pass_check=metrics['pass'])
                            assert metrics['pass'],(tag,metrics)
                        del ref
                    row['pass_check']=True;rows.append(row);runs.append(run);save()
                    del cpu,output,actual,bits,expected;gc.collect()
                libs=b.loaded_libraries()
                signature={}
                for name in ['libcust_opapi.so','libcust_opmaster_rt2.0.so']:
                    found=[x for x in libs['files'] if Path(x['path']).name==name]
                    assert len(found)==1 and Path(found[0]['path']).resolve().is_relative_to(a.package.resolve())
                    signature[name]=found[0]['sha256']
                if 'library_sha256' in report:assert report['library_sha256']==signature
                report['library_sha256']=signature;report['metadata']['loaded_libraries']=libs
                profile_root=artifacts/f'profile_{batch_index:03d}'
                if a.profile_scratch is not None:
                    assert a.profile_scratch.is_dir()
                    identity=hashlib.sha256(str(a.output.resolve()).encode()).hexdigest()[:12]
                    profile_root=a.profile_scratch/f'{identity}_{batch_index:03d}'
                assert not profile_root.exists();api=b.torch_npu.profiler
                log('profile_start',group=a.group,version=a.version,batch=batch_index,count=len(rows))
                with api.profile(activities=[api.ProfilerActivity.CPU,api.ProfilerActivity.NPU],
                    record_shapes=False,profile_memory=False,with_stack=False,
                    experimental_config=api._ExperimentalConfig(profiler_level=api.ProfilerLevel.Level0,export_type=api.ExportType.Text),
                    on_trace_ready=api.tensorboard_trace_handler(str(profile_root),async_mode=False)) as prof:
                    for run in runs:
                        for _ in range(a.warmup):output=run();prof.step()
                        torch.npu.synchronize()
                        for _ in range(a.repeats):
                            for _ in range(a.iterations):output=run();prof.step()
                            torch.npu.synchronize()
                tasks,paths=b.extract_task_rows(profile_root)
                stride=a.warmup+a.iterations*a.repeats
                assert len(tasks)==len(rows)*stride,(len(tasks),len(rows)*stride)
                # No hidden extra device kernels may be silently omitted from operator timing.
                for path in paths:
                    with open(path,encoding='utf-8-sig') as f:
                        source_rows=list(csv.DictReader(f))
                    assert all('quantbatchmatmulv4' in ''.join(c for c in (r.get('Name','')+r.get('Type','')).lower() if c.isalnum()) for r in source_rows),('additional device kernels',path)
                tasks.sort(key=lambda t:Decimal(t['start_us']))
                for index,row in enumerate(rows):
                    chunk=tasks[index*stride:(index+1)*stride];samples=chunk[a.warmup:]
                    for j,t in enumerate(chunk):
                        t.update(tag=row['tag'],warmup=j<a.warmup,repeat=(j-a.warmup)//a.iterations if j>=a.warmup else -1,iteration=(j-a.warmup)%a.iterations if j>=a.warmup else j)
                    row['timing']=dict(method='profiler_device_task',summary=b.summarize([t['duration_us'] for t in samples]),
                        sample_tasks=len(samples),warmup_tasks=a.warmup,
                        repeat_means_us=[statistics.mean(t['duration_us'] for t in samples[j*a.iterations:(j+1)*a.iterations]) for j in range(a.repeats)],
                        block_nums=sorted({t['block_num'] for t in samples}))
                task_path=artifacts/f'batch_{batch_index:03d}.tasks.csv.gz'
                with gzip.open(task_path,'wt',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=list(tasks[0]));writer.writeheader();writer.writerows(tasks)
                source_files=[]
                for index,path in enumerate(paths):
                    src=Path(path);dst=artifacts/f'batch_{batch_index:03d}.kernel_details_{index:02d}.csv.gz'
                    with src.open('rb') as f,gzip.open(dst,'wb') as g:shutil.copyfileobj(f,g)
                    with gzip.open(dst,'rb') as check:
                        assert hashlib.sha256(check.read()).hexdigest()==b.sha256_file(src)
                    source_files.append(dict(file=dst.name,original_path=path,original_sha256=b.sha256_file(src),sha256=b.sha256_file(dst)))
                # Verify lossless compact capture before dropping only this run's bulky profiler database.
                with gzip.open(task_path,'rt') as f:check=list(csv.DictReader(f))
                assert len(check)==len(tasks)
                report['batches'].append(dict(index=batch_index,tags=[r['tag'] for r in rows],task_file=task_path.name,
                    task_sha256=b.sha256_file(task_path),raw_tasks=len(tasks),measured_tasks=len(rows)*a.iterations*a.repeats,
                    source_files=source_files))
                save();shutil.rmtree(profile_root)
                log('batch_complete',version=a.version,group=a.group,batch=batch_index,cases=len(report['cases']))
                del runs,run,output,rows,tasks,check;gc.collect();torch.npu.empty_cache()
            report.update(completed=True,all_pass=all(r['pass_check'] and 'timing' in r for r in report['cases']),
                          raw_tasks=sum(x['raw_tasks'] for x in report['batches']),measured_tasks=sum(x['measured_tasks'] for x in report['batches']))
            save();log('complete',group=a.group,version=a.version,count=len(report['cases']))
        return 0
    except BaseException as error:
        report['error']=dict(message=str(error),traceback=traceback.format_exc());save();traceback.print_exc();return 1
if __name__=='__main__':raise SystemExit(main())
