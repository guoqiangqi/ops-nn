#!/usr/bin/env python3
"""Regular torch_npu four-version baseline, sequential shapes in one Level0 trace.
Warmup Tasks are retained and explicitly labelled, never mixed into measured samples.
"""
import argparse,importlib.util,json,os,sys,gc,time,zlib,csv,statistics,hashlib,traceback
from pathlib import Path
from decimal import Decimal
D=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser();p.add_argument('--cache-precondition-mib',type=int,default=0,help='Copy this much unrelated device data before each case warmup; 0 preserves the v4 protocol.');p.add_argument('--version',required=True);p.add_argument('--package',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--cases',nargs='+',required=True);p.add_argument('--warmup',type=int,default=30);p.add_argument('--iterations',type=int,default=60);p.add_argument('--repeats',type=int,default=5);p.add_argument('--check-cols',type=int,default=16);p.add_argument('--seed',type=int,default=20260914);p.add_argument('--device',type=int,default=0);p.add_argument('--reference',type=Path);p.add_argument('--save-outputs',type=Path);a=p.parse_args()
 assert a.package.resolve()==Path(os.environ['ASCEND_CUSTOM_OPP_PATH']).resolve()
 assert not a.output.exists();a.output.parent.mkdir(parents=True,exist_ok=True)
 spec=importlib.util.spec_from_file_location('frozen_bench',D.parent/'bench.py');b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b);torch=b.torch;np=b.np;torch.set_num_threads(8);torch.npu.set_device(a.device)
 allcases={r['tag']:r for r in json.loads((D/'cases583.json').read_text())};cases=[allcases[t] for t in a.cases]
 report={'version':a.version,'package':str(a.package.resolve()),'configuration':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},'metadata':b.environment_metadata(a),'runner_sha256':b.sha256_file(__file__),'completed':False,'all_pass':False,'cases':[]}
 def save(): b.write_report(a.output,report)
 def log(stage,**kw):print(json.dumps({'stage':stage,'wall_time':time.time(),**kw}),flush=True)
 save();runs=[]
 try:
  with torch.inference_mode():
   for case in cases:
    tag=case['tag'];m,k,n=[case[x] for x in ['m','k','n']];dtype=torch.float16 if case['dtype']=='fp16' else torch.bfloat16;seed=(a.seed+zlib.crc32(tag.encode()))%2**32;log('prepare',tag=tag)
    cpu=b.make_cpu_inputs(m,k,n,seed);run,info=b.make_device_op(cpu,dtype,f'npu:{a.device}','nz');output=run();torch.npu.synchronize();actual=output.cpu().float();cols=b.sample_columns(n,a.check_cols,seed);expected=b.cpu_reference(cpu,cols,dtype)
    row={'tag':tag,'shape_mkn':[m,k,n],'dtype':case['dtype'],'seed':seed,'input_sha256':cpu['digest'],'inputs':info,'accuracy':b.accuracy_metrics(actual[:,cols],expected),'actual_sha256':hashlib.sha256(memoryview(actual.numpy())).hexdigest()};row['accuracy'].update(all_rows_checked=True,full_k_checked=k,sample_columns=cols.tolist());assert row['accuracy']['pass'],(tag,row['accuracy'])
    if a.reference:
     meta=json.loads((a.reference/(tag+'.json')).read_text());assert meta['input_sha256']==row['input_sha256'];ref=torch.from_numpy(np.load(a.reference/(tag+'.npy')));row['reference_exact_equal']=bool(torch.equal(actual,ref));row['reference_accuracy']=b.accuracy_metrics(actual,ref);assert row['reference_accuracy']['pass'];del ref
    if a.save_outputs:
     a.save_outputs.mkdir(parents=True,exist_ok=True);assert not (a.save_outputs/(tag+'.npy')).exists();np.save(a.save_outputs/(tag+'.npy'),actual.numpy());(a.save_outputs/(tag+'.json')).write_text(json.dumps({'input_sha256':row['input_sha256'],'actual_sha256':row['actual_sha256']}))
    row['pass']=True;report['cases'].append(row);runs.append(run);save();del cpu,output,actual,expected;gc.collect()
   libs=b.loaded_libraries();report['metadata']['loaded_libraries']=libs
   for name in ['libcust_opapi.so','libcust_opmaster_rt2.0.so']:
    matches=[x for x in libs['files'] if Path(x['path']).name==name];assert len(matches)==1,(name,matches);assert Path(matches[0]['path']).resolve().is_relative_to(a.package.resolve()),matches
   assert a.cache_precondition_mib >= 0
   if a.cache_precondition_mib:
    eviction_source=torch.ones((a.cache_precondition_mib*1024*1024,),dtype=torch.uint8,device=f'npu:{a.device}');eviction_destination=torch.empty_like(eviction_source);torch.npu.synchronize()
   root=a.output.with_suffix('').with_name(a.output.stem+'_profiles');assert not root.exists();api=b.torch_npu.profiler;log('profile_start',count=len(cases))
   with api.profile(activities=[api.ProfilerActivity.CPU,api.ProfilerActivity.NPU],record_shapes=False,profile_memory=False,with_stack=False,experimental_config=api._ExperimentalConfig(profiler_level=api.ProfilerLevel.Level0,export_type=api.ExportType.Text),on_trace_ready=api.tensorboard_trace_handler(str(root),async_mode=False)) as prof:
    for case,run in zip(cases,runs):
     if a.cache_precondition_mib:
      eviction_destination.copy_(eviction_source);prof.step();torch.npu.synchronize()
     for _ in range(a.warmup):output=run();prof.step()
     torch.npu.synchronize()
     for repeat in range(a.repeats):
      for _ in range(a.iterations):output=run();prof.step()
      torch.npu.synchronize()
   log('profile_exported');tasks,paths=b.extract_task_rows(root);stride=a.warmup+a.iterations*a.repeats;assert len(tasks)==len(cases)*stride,(len(tasks),len(cases)*stride);tasks.sort(key=lambda t:Decimal(t['start_us']))
   for index,row in enumerate(report['cases']):
    chunk=tasks[index*stride:(index+1)*stride];samples=chunk[a.warmup:];means=[]
    for j,t in enumerate(chunk):t.update(tag=row['tag'],warmup=j<a.warmup,repeat=(j-a.warmup)//a.iterations if j>=a.warmup else -1,iteration=(j-a.warmup)%a.iterations if j>=a.warmup else j)
    for repeat in range(a.repeats):means.append(statistics.mean(t['duration_us'] for t in samples[repeat*a.iterations:(repeat+1)*a.iterations]))
    row['timing']={'method':'profiler_device_task','summary':b.summarize([t['duration_us'] for t in samples]),'repeat_means_us':means,'block_nums':sorted({t['block_num'] for t in samples}),'task_types':sorted({t['task_type'] for t in samples}),'warmup_tasks':a.warmup,'sample_tasks':len(samples)};log('case_done',tag=row['tag'],mean_us=row['timing']['summary']['mean_us'])
   with (root/'all_tasks.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(tasks[0]));w.writeheader();w.writerows(tasks)
   report.update(completed=True,all_pass=True,task_csv=str(root/'all_tasks.csv'),source_csvs=paths,raw_tasks=len(tasks),measured_tasks=len(cases)*a.iterations*a.repeats);save();log('complete');return 0
 except BaseException as e:
  report['error']={'message':str(e),'traceback':traceback.format_exc()};save();traceback.print_exc();return 1
if __name__=='__main__':raise SystemExit(main())
