from pathlib import Path
import subprocess,json,statistics
R=Path(__file__).resolve().parent
P=Path('/home/s00940320/ops-nn/matmul/quant_batch_matmul_v4/tests/perf/mxa8w4/m1_stream_20260917')
assert (R/'final_full/summary.json').exists(), 'full validation must finish first'
assert all(x['completed'] for x in json.loads((R/'final_full/jobs.json').read_text()))
O=R/'final_batch0_v4_crosscheck';O.mkdir(exist_ok=False)
tags=json.loads((P/'batches.json').read_text())[0]
packages={'v4':Path('/home/s00940320/mxa8w4_search_fix_20260917/packages/r7'),'candidate':R/'package'}
seq=[('v4',0),('candidate',0),('v4',1)];jobs=[];reports=[]
for version,i in seq:
 name=f'{version}_{i}';pkg=packages[version]
 cmd=['bash',str(P/'run_python.sh'),str(pkg),str(P/'batch_bench.py'),'--version',version,'--package',str(pkg),'--cases',*tags,'--output',str(O/(name+'.json')),'--reference',str(R/'final_full/cmct_outputs'),'--warmup','30','--iterations','60','--repeats','5','--check-cols','16','--cache-precondition-mib','0']
 job={'name':name,'command':cmd,'completed':False};jobs.append(job);(O/'jobs.json').write_text(json.dumps(jobs,indent=2)+'\n');print('START',name,flush=True)
 with (O/(name+'.log')).open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
 a=json.loads((O/(name+'.json')).read_text());assert a['completed'] and a['all_pass'];assert all(x['reference_exact_equal'] for x in a['cases']);assert a['raw_tasks']==len(tags)*330 and a['measured_tasks']==len(tags)*300
 reports.append(a);job['completed']=True;(O/'jobs.json').write_text(json.dumps(jobs,indent=2)+'\n');print('DONE',name,flush=True)
rows=[]
for x,y,z in zip(*(r['cases'] for r in reports)):
 assert x['tag']==y['tag']==z['tag'];old=(x['timing']['summary']['mean_us']+z['timing']['summary']['mean_us'])/2;new=y['timing']['summary']['mean_us'];rows.append({'tag':y['tag'],'v4_us':old,'candidate_us':new,'delta_v4_us':new-old,'change_v4_pct':100*(new/old-1),'v4_before_us':x['timing']['summary']['mean_us'],'v4_after_us':z['timing']['summary']['mean_us']})
summary={'suite':'batch0_v4_crosscheck','cases':rows,'all_accuracy_pass':True,'all_reference_exact':True,'cache_precondition_mib':0,'raw_tasks':sum(r['raw_tasks'] for r in reports),'measured_tasks':sum(r['measured_tasks'] for r in reports)}
(O/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)
