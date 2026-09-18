#!/usr/bin/env python3
"""Profile device Tasks, with complete CMCT output comparisons and failure records."""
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
import statistics
import time
import traceback

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',required=True)
    parser.add_argument('--package',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--case-file',type=Path,default=ROOT/'cases2400.json')
    parser.add_argument('--cases',nargs='+',required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--save-reference',action='store_true')
    parser.add_argument('--allow-missing-reference',action='store_true')
    parser.add_argument('--device',type=int,default=0)
    parser.add_argument('--warmup',type=int,default=30)
    parser.add_argument('--iterations',type=int,default=20)
    parser.add_argument('--repeats',type=int,default=5)
    parser.add_argument('--check-cols',type=int,default=16)
    parser.add_argument('--seed',type=int,default=20260918)
    args=parser.parse_args()
    assert not args.output.exists()
    assert args.package.resolve()==Path(os.environ['ASCEND_CUSTOM_OPP_PATH']).resolve()
    spec=importlib.util.spec_from_file_location('shared_bench',ROOT.parent/'bench.py')
    bench=importlib.util.module_from_spec(spec);spec.loader.exec_module(bench)
    torch,np=bench.torch,bench.np
    torch.set_num_threads(8);torch.npu.set_device(args.device)
    cases={r['tag']:r for r in json.loads(args.case_file.read_text())}
    selected=[cases[tag] for tag in args.cases]
    report=dict(version=args.version,package=str(args.package.resolve()),
        configuration={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        metadata=bench.environment_metadata(args),runner_sha256=bench.sha256_file(__file__),
        case_file_sha256=bench.sha256_file(args.case_file),
        completed=False,all_pass=False,cases=[])
    def save():bench.write_report(args.output,report)
    def log(stage,**fields):print(json.dumps(dict(stage=stage,time=time.time(),**fields)),flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    save()
    try:
        runs=[]
        with torch.inference_mode():
            for case in selected:
                tag=case['tag'];log('prepare',tag=tag)
                dtype=torch.float16 if case['dtype']=='fp16' else torch.bfloat16
                cpu=bench.make_cpu_inputs(case['m'],case['k'],case['n'],case['input_seed'],
                    bias_dtype=dtype if case['bias'] else None)
                run,info=bench.make_device_op(cpu,dtype,f'npu:{args.device}',case['layout'])
                output=run();torch.npu.synchronize();actual=output.cpu().float()
                row=dict(case,shape_mkn=[case[x] for x in ('m','k','n')],inputs=info,
                    input_sha256=cpu['digest'],actual_sha256=hashlib.sha256(memoryview(actual.numpy())).hexdigest())
                reference_meta=args.reference/(tag+'.json')
                reference_data=args.reference/(tag+'.npy')
                if args.save_reference or not reference_meta.exists():
                    assert args.save_reference or args.allow_missing_reference,reference_meta
                    cols=bench.sample_columns(case['n'],args.check_cols,case['input_seed'])
                    expected=bench.cpu_reference(cpu,cols,dtype)
                    row['cpu_accuracy']=bench.accuracy_metrics(actual[:,cols],expected)
                    row['cpu_accuracy'].update(all_rows_checked=True,full_k_checked=case['k'],sample_columns=cols.tolist())
                    if args.save_reference:
                        args.reference.mkdir(parents=True,exist_ok=True)
                        # Existing references from another batch/process must not be overwritten.
                        assert not reference_data.exists() and not reference_meta.exists(),tag
                        np.save(reference_data,actual.numpy())
                        reference_meta.write_text(json.dumps(dict(input_sha256=row['input_sha256'],
                            actual_sha256=row['actual_sha256'],cpu_accuracy=row['cpu_accuracy'])))
                    else:
                        row['cmct_reference_missing']=True
                    row['pass']=row['cpu_accuracy']['pass']
                    del expected
                else:
                    meta=json.loads(reference_meta.read_text())
                    assert meta['input_sha256']==row['input_sha256'],tag
                    ref=torch.from_numpy(np.load(reference_data))
                    row['reference_accuracy']=bench.accuracy_metrics(actual,ref)
                    row['reference_exact_equal']=bool(torch.equal(actual,ref))
                    row['reference_cpu_accuracy']=meta['cpu_accuracy']
                    row['pass']=bool(row['reference_accuracy']['pass'] and meta['cpu_accuracy']['pass'])
                    del ref
                report['cases'].append(row);runs.append(run);save()
                del cpu,actual,output;gc.collect()
            libraries=bench.loaded_libraries();report['metadata']['loaded_libraries']=libraries
            for name in ('libcust_opapi.so','libcust_opmaster_rt2.0.so'):
                matches=[r for r in libraries['files'] if Path(r['path']).name==name]
                assert len(matches)==1 and Path(matches[0]['path']).resolve().is_relative_to(args.package.resolve()),matches
            profile_root=args.output.with_name(args.output.stem+'_profiles')
            assert not profile_root.exists()
            api=bench.torch_npu.profiler;log('profile_start',count=len(runs))
            with api.profile(activities=[api.ProfilerActivity.CPU,api.ProfilerActivity.NPU],
                record_shapes=False,profile_memory=False,with_stack=False,
                experimental_config=api._ExperimentalConfig(profiler_level=api.ProfilerLevel.Level0,export_type=api.ExportType.Text),
                on_trace_ready=api.tensorboard_trace_handler(str(profile_root),async_mode=False)) as prof:
                for run in runs:
                    for _ in range(args.warmup):output=run();prof.step()
                    torch.npu.synchronize()
                    for _ in range(args.repeats):
                        for _ in range(args.iterations):output=run();prof.step()
                        torch.npu.synchronize()
            tasks,source_csvs=bench.extract_task_rows(profile_root)
            tasks.sort(key=lambda row:Decimal(row['start_us']))
            stride=args.warmup+args.iterations*args.repeats
            assert len(tasks)==len(runs)*stride,(len(tasks),len(runs)*stride)
            for i,row in enumerate(report['cases']):
                chunk=tasks[i*stride:(i+1)*stride]
                for j,task in enumerate(chunk):
                    task.update(tag=row['tag'],warmup=j<args.warmup,
                        repeat=(j-args.warmup)//args.iterations if j>=args.warmup else -1,
                        iteration=(j-args.warmup)%args.iterations if j>=args.warmup else j)
                values=[t['duration_us'] for t in chunk[args.warmup:]]
                row['timing']=dict(method='profiler_device_task',summary=bench.summarize(values),
                    warmup_tasks=args.warmup,sample_tasks=len(values),
                    repeat_means_us=[statistics.mean(values[j*args.iterations:(j+1)*args.iterations]) for j in range(args.repeats)],
                    block_nums=sorted({t['block_num'] for t in chunk[args.warmup:]}))
                log('case_done',tag=row['tag'],mean_us=row['timing']['summary']['mean_us'],accuracy_pass=row['pass'])
            task_path=args.output.with_name(args.output.stem+'_tasks.csv.gz')
            with gzip.open(task_path,'wt',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(tasks[0]));writer.writeheader();writer.writerows(tasks)
            report.update(completed=True,all_pass=all(r['pass'] for r in report['cases']),
                raw_tasks=len(tasks),measured_tasks=len(runs)*args.iterations*args.repeats,
                task_csv=str(task_path),source_csvs=source_csvs)
            save();log('complete',all_pass=report['all_pass']);return 0
    except BaseException as error:
        report['error']=dict(message=str(error),traceback=traceback.format_exc())
        save();traceback.print_exc();return 1


if __name__=='__main__':
    raise SystemExit(main())
