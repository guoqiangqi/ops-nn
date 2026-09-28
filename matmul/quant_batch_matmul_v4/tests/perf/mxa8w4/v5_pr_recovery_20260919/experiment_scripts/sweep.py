"""CPU-validated configurations, same inputs and v5 ELF; device Task A/B/A."""
import argparse,csv,gzip,hashlib,inspect,json,struct,sys,zlib
from decimal import Decimal
from pathlib import Path
R=Path(__file__).parent
sys.path.insert(0,'/home/s00940320/mxa8w4_model_buffers_20260916/device_bridge')
from bridge import Pair,file_info
from validation import validate_row
sys.path.insert(0,'/home/s00940320/ops-nn/matmul/quant_batch_matmul_v4/tests/perf/mxa8w4')
import bench as b
p=argparse.ArgumentParser();p.add_argument('--tag',default='MAIN01');p.add_argument('--output',type=Path,required=True);p.add_argument('--samples',type=int,default=100);p.add_argument('--cache-sweep',action='store_true');a=p.parse_args()
rows=[r for r in map(json.loads,(R/'pool_PR.jsonl').read_text().splitlines()) if r['tag'].startswith(a.tag+'_')];base=next(r for r in rows if '_auto' in r['tag'])
if a.cache_sweep:
 rows=[r for r in rows if r['tag'] in [a.tag+'_auto',a.tag+'_n64_k512',a.tag+'_n256_k128']]
 variants=[]
 for r in rows:
  for policy in [0,1,2048,3072,4096,5120]:
   if policy>1 and policy%r['tiling_words'][6]:continue
   item=json.loads(json.dumps(r));item['tag']+=f'_cache{policy}';item['tiling_words'][27]=policy;variants.append(item)
 rows=variants
for r in [base,*rows]:validate_row(r)
a.output.parent.mkdir(parents=True,exist_ok=True);assert not a.output.exists()
pkg=Path('/home/s00940320/mxa8w4_v5_950pr_20260919/install/vendors/custom_nn')
elf=next(pkg.glob('op_impl/ai_core/tbe/kernel/ascend950/quant_batch_matmul_v4/*ND_NZ_float8_e4m3fn_float4_e2m1_out_bf16_high_performance.o'))
meta=json.loads(elf.with_suffix('.json').read_text());binding=dict(elf_sha256=file_info(elf)['sha256'],tiling_abi_bytes=120,op_para_size=meta['opParaSize'])
t=b.torch;t.set_num_threads(8);t.npu.set_device(0);m,k,n=base['shape_mkn'];seed=(20260914+zlib.crc32(a.tag.encode()))%2**32
cpu=b.make_cpu_inputs(m,k,n,seed);run,info=b.make_device_op(cpu,t.bfloat16,'npu:0','nz');normal=run();t.npu.synchronize();normal=normal.cpu().float();cols=b.sample_columns(n,16,seed);expected=b.cpu_reference(cpu,cols,t.bfloat16);assert b.accuracy_metrics(normal[:,cols],expected)['pass']
c=inspect.getclosurevars(run).nonlocals;x,w,sx,sw=[c[key] for key in ['x','weight','sx','sw']];outputs=[t.empty((m,n),dtype=t.bfloat16,device=x.device) for _ in range(2)];workspace=t.empty(16*1024*1024+64,dtype=t.uint8,device=x.device)
root=a.output.with_suffix('').with_name(a.output.stem+'_profiles');api=b.torch_npu.profiler;blocks=[];warm=30;metadata=[]
with api.profile(activities=[api.ProfilerActivity.CPU,api.ProfilerActivity.NPU],experimental_config=api._ExperimentalConfig(profiler_level=api.ProfilerLevel.Level0,export_type=api.ExportType.Text),on_trace_ready=api.tensorboard_trace_handler(str(root),async_mode=False)) as prof:
 for _ in range(warm+a.samples):run();prof.step()
 t.npu.synchronize();blocks.append(dict(candidate='api_auto',kind='timing',side=2,count=warm+a.samples))
 for r in rows:
  paths=[]
  for label,row in [('base',base),('candidate',r)]:
   path=a.output.parent/(a.output.stem+'_'+r['tag']+'_'+label+'.bin');path.write_bytes(struct.pack('<30I',*row['tiling_words']));paths.append(path)
  devices=[t.tensor(list(path.read_bytes()),dtype=t.uint8,device=x.device) for path in paths];t.npu.synchronize()
  pair=Pair(elf_paths=[elf,elf],tiling_paths=paths,tiling_devices=devices,x=x,weight=w,scale_a=sx,scale_b=sw,outputs=outputs,workspace=workspace,stream=t.npu.current_stream(),abi_bindings=[binding,binding]);metadata.append(pair.metadata)
  for side in [0,1]:
   out=pair.launch(side);prof.step();pair.synchronize();assert t.equal(out.cpu().float(),normal);blocks.append(dict(candidate=r['tag'],kind='correctness',side=side,count=1))
  for side in [0,1,0]:
   for _ in range(warm):pair.launch(side);prof.step()
   pair.synchronize()
   for _ in range(a.samples):pair.launch(side);prof.step()
   pair.synchronize();blocks.append(dict(candidate=r['tag'],kind='timing',side=side,count=warm+a.samples))
  pair.close();print('DONE',r['tag'],flush=True)
tasks,sources=b.extract_task_rows(root);tasks.sort(key=lambda r:Decimal(r['start_us']));assert len(tasks)==sum(r['count'] for r in blocks)
index=0
for block in blocks:
 part=tasks[index:index+block['count']];index+=block['count']
 for i,row in enumerate(part):row.update(candidate=block['candidate'],side=block['side'],kind=block['kind'],warmup=block['kind']=='correctness' or i<warm)
 if block['kind']=='timing':block['summary']=b.summarize([r['duration_us'] for r in part[warm:]])
with gzip.open(a.output.with_suffix('.tasks.csv.gz'),'wt',newline='') as f:writer=csv.DictWriter(f,fieldnames=list(tasks[0]));writer.writeheader();writer.writerows(tasks)
results=[]
for r in rows:
 parts=[x['summary']['mean_us'] for x in blocks if x['candidate']==r['tag'] and x['kind']=='timing'];results.append(dict(tag=r['tag'],tiling_words=r['tiling_words'],before_us=parts[0],candidate_us=parts[1],after_us=parts[2]))
report=dict(completed=True,all_pass=True,seed=seed,input_sha256=cpu['digest'],base=base,results=results,blocks=blocks,metadata=metadata,source_csvs=sources,raw_tasks=len(tasks),runner=file_info(__file__),kernel=file_info(elf),loaded_libraries=b.loaded_libraries())
a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(results,indent=2),flush=True)
