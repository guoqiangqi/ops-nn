"""Validate every affected tiling plus score-only and unchanged controls, in bracketed runs."""
import json,subprocess,statistics,zlib,time
from pathlib import Path
R=Path(__file__).parent
P=Path('/home/s00940320/ops-nn/matmul/quant_batch_matmul_v4/tests/perf/mxa8w4/generalization_20260918')
while not (R/'extended/summary.json').exists():
 time.sleep(10)
O=R/'final_validation';O.mkdir(exist_ok=False)
comparison=json.loads((R/'row_service/matrix/comparison.json').read_text())['PR']
selected={c['tag'] for c in comparison['changed']}
allcases=json.loads((R/'matrix_cases.json').read_text())
for c in allcases:
 if c['suite']=='original583' and c['original_tag'] in ['MAIN01','MAIN16','MAIN64','DT01','DT02','DT03','DT04']:selected.add(c['tag'])
 if c['suite']=='pr2400' and c['original_tag'] in [f'decode_nz_{bias}_{idx}' for bias in ['bias','nobias'] for idx in ['173','204','212']]:selected.add(c['tag'])
cases=[]
for c in allcases:
 if c['tag'] in selected:
  c=dict(c);c.setdefault('input_seed',20260919+zlib.crc32(c['tag'].encode())%1000000);cases.append(c)
cases+=json.loads((R/'fresh_cases.json').read_text())
(O/'cases.json').write_text(json.dumps(cases,indent=2)+'\n')
pkgs={'cmct':Path('/home/s00940320/mxa8w4_round2_20260914/packages/revert_rebuilt'),'v5':Path('/home/s00940320/mxa8w4_v5_950pr_20260919/install/vendors/custom_nn'),'candidate':R/'row_service/package'}
jobs=[]
# Two batches bound resident working set; each candidate is bracketed by both references.
for b in range(0,len(cases),20):
 tags=[c['tag'] for c in cases[b:b+20]]
 for i,name in enumerate(['cmct','v5','candidate','v5','cmct']):
  label=f'b{b//20:02}_{i}_{name}';dest=O/(label+'.json')
  cmd=['bash',str(P/'run_python.sh'),str(pkgs[name]),str(P/'batch_bench.py'),'--version',name,'--package',str(pkgs[name]),'--case-file',str(O/'cases.json'),'--cases',*tags,'--output',str(dest),'--reference',str(O/'references'),'--warmup','30','--iterations','40','--repeats','5']
  if i==0:cmd+=['--save-reference']
  jobs.append(dict(label=label,version=name,batch=b//20,command=cmd,output=str(dest),completed=False));(O/'jobs.json').write_text(json.dumps(jobs,indent=2)+'\n');print('START',label,flush=True)
  with (O/(label+'.log')).open('w') as f:res=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
  rep=json.loads(dest.read_text());assert res.returncode==0 and rep['completed'] and rep['all_pass'],label
  jobs[-1].update(completed=True,returncode=res.returncode);(O/'jobs.json').write_text(json.dumps(jobs,indent=2)+'\n');print('DONE',label,flush=True)
rows=[]
for c in cases:
 measurements={}
 for j in jobs:
  for row in json.loads(Path(j['output']).read_text())['cases']:
   if row['tag']==c['tag']:measurements[j['label']]=row['timing']['summary']['mean_us']
 means={n:statistics.mean(v for k,v in measurements.items() if k.endswith('_'+n)) for n in pkgs}
 rows.append(dict(case=c,means=means,all_measurements=measurements,delta_v5=means['candidate']-means['v5'],delta_cmct=means['candidate']-means['cmct']))
(O/'summary.json').write_text(json.dumps(dict(completed=True,all_pass=True,cases=rows),indent=2)+'\n')
print('SUMMARY',len(rows),'cases', 'delta sum',sum(x['delta_v5'] for x in rows),flush=True)
