"""Same-allocation, same-ELF tiling sweep. Every candidate is CPU-preflighted.
Single ordered Level0 trace per shape; exact task counts label correctness,
warmup and alternating A/B/A phases separately. Never use host event timing.
"""
import argparse,json,sys,importlib.util,inspect,zlib,csv,statistics,os
from pathlib import Path
from decimal import Decimal
from types import SimpleNamespace
H=Path('/home/s00940320/mxa8w4_model_buffers_20260916/device_bridge');sys.path.insert(0,str(H))
from interface import preflight,check_loaded_libraries,BENCH
from bridge import Pair,file_info
p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--tag',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--warmup',type=int,default=20);p.add_argument('--samples',type=int,default=120);a=p.parse_args()
assert not a.output.exists();a.output.parent.mkdir(parents=True,exist_ok=True);mf=json.loads(a.manifest.read_text());variants=[r['variant'] for r in mf['pairs'] if r['tag']==a.tag];audits=[]
for v in variants:
 audits.append(preflight(SimpleNamespace(manifest=a.manifest,variant=v,packages=mf['variant_packages'][v],cases=[a.tag])))
spec=importlib.util.spec_from_file_location('bench',BENCH);b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b);t=b.torch;t.set_num_threads(8);t.npu.set_device(0)
m,k,n,dtype=mf['cases'][a.tag];seed=(20260914+zlib.crc32(a.tag.encode()))%2**32;cpu=b.make_cpu_inputs(m,k,n,seed);outdtype=t.float16 if dtype=='fp16' else t.bfloat16;run,info=b.make_device_op(cpu,outdtype,'npu:0','nz');normal=run();t.npu.synchronize();normal=normal.cpu().float();cols=b.sample_columns(n,256,seed);expected=b.cpu_reference(cpu,cols,outdtype);assert b.accuracy_metrics(normal[:,cols],expected)['pass'];check_loaded_libraries(b.loaded_libraries(),audits[0]);closure=inspect.getclosurevars(run).nonlocals;x,w,sx,sw=[closure[key] for key in ['x','weight','sx','sw']];outputs=[t.empty((m,n),dtype=outdtype,device=x.device) for _ in range(2)];workspace=t.empty(16*1024*1024+64,dtype=t.uint8,device=x.device)
resident=[]
for tag,mm,kk,nn in [('MAIN16',16,7168,36864),('MAIN64',64,7168,36864),('DT01',256,11008,8192),('DT02',16,14784,8192),('DT03',16,5568,6656),('DT04',128,13824,5120)]:
 cc=b.make_cpu_inputs(mm,kk,nn,(20260914+zlib.crc32(tag.encode()))%2**32);rr,_=b.make_device_op(cc,outdtype,'npu:0','nz');yy=rr();t.npu.synchronize();resident.append(rr);del cc,yy
root=a.output.with_suffix('').with_name(a.output.stem+'_profiles');assert not root.exists();api=b.torch_npu.profiler;blocks=[];checks=[];pair=None
with api.profile(activities=[api.ProfilerActivity.CPU,api.ProfilerActivity.NPU],record_shapes=False,profile_memory=False,with_stack=False,experimental_config=api._ExperimentalConfig(profiler_level=api.ProfilerLevel.Level0,export_type=api.ExportType.Text),on_trace_ready=api.tensorboard_trace_handler(str(root),async_mode=False)) as prof:
 for audit in audits:
  case=audit['cases'][0];v=audit['variant'];paths=[r['path'] for r in case['tilings']];devices=[t.tensor(list(Path(path).read_bytes()),dtype=t.uint8).to(x.device) for path in paths];t.npu.synchronize()
  pair=Pair(elf_paths=[r['elf']['path'] for r in case['kernels']],tiling_paths=paths,tiling_devices=devices,x=x,weight=w,scale_a=sx,scale_b=sw,outputs=outputs,workspace=workspace,stream=t.npu.current_stream(),abi_bindings=[r['abi_binding'] for r in case['kernels']])
  for side in [0,1]:
   actual=pair.launch(side);prof.step();pair.synchronize();actual=actual.cpu().float();assert t.equal(actual,normal) and b.accuracy_metrics(actual[:,cols],expected)['pass'];blocks.append(dict(variant=v,side=side,kind='correctness',count=1));checks.append(dict(variant=v,side=side,exact_equal=True));del actual
  for phase,side in enumerate([0,1,0]):
   for _ in range(a.warmup):pair.launch(side);prof.step()
   pair.synchronize()
   for i in range(a.samples):
    pair.launch(side);prof.step()
    if (i+1)%60==0:pair.synchronize()
   pair.synchronize();blocks.append(dict(variant=v,side=side,kind='timing',phase=phase,count=a.warmup+a.samples))
  pair.close();pair=None
  print('DONE',a.tag,v,flush=True)
rows,sources=b.extract_task_rows(root);rows.sort(key=lambda r:Decimal(r['start_us']));assert len(rows)==sum(r['count'] for r in blocks);index=0;results=[]
for block in blocks:
 chunk=rows[index:index+block['count']];index+=block['count']
 for i,r in enumerate(chunk):r.update(variant=block['variant'],side=block['side'],kind=block['kind'],warmup=block['kind']=='correctness' or i<a.warmup)
 if block['kind']=='timing':block['summary']=b.summarize([r['duration_us'] for r in chunk[a.warmup:]])
for v in variants:
 parts=[r for r in blocks if r['variant']==v and r['kind']=='timing'];before,cand,after=[r['summary']['mean_us'] for r in parts];results.append(dict(variant=v,baseline_before_us=before,candidate_us=cand,baseline_after_us=after,change_pct=100*(cand/((before+after)/2)-1),endpoint_change_pct_range=sorted([100*(cand/before-1),100*(cand/after-1)])))
with (root/'all_tasks.csv').open('w',newline='') as f:c=csv.DictWriter(f,fieldnames=list(rows[0]));c.writeheader();c.writerows(rows)
j=dict(completed=True,all_pass=True,tag=a.tag,input_sha256=cpu['digest'],manifest=file_info(a.manifest),runner=file_info(__file__),warmup=a.warmup,samples=a.samples,checks=checks,results=results,blocks=blocks,raw_tasks=len(rows),task_csv=str(root/'all_tasks.csv'),source_csvs=sources)
a.output.write_text(json.dumps(j,indent=2));print('COMPLETE',a.tag,flush=True)
