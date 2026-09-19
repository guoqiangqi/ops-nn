import json,subprocess,statistics
from pathlib import Path
R=Path(__file__).parent;P=Path('/home/s00940320/ops-nn/matmul/quant_batch_matmul_v4/tests/perf/mxa8w4/m1_stream_20260917');O=R/'focus';O.mkdir(exist_ok=False)
pkgs={'cmct':Path('/home/s00940320/mxa8w4_round2_20260914/packages/revert_rebuilt'),'v5':Path('/home/s00940320/mxa8w4_v5_950pr_20260919/install/vendors/custom_nn'),'candidate':R/'cache_service/package'}
tags=['MAIN01','MAIN16','MAIN64','DT01','DT02','DT03','DT04'];jobs=[]
sequence=['cmct','v5','candidate','v5','cmct','candidate','v5','cmct','candidate','v5','cmct']
for i,name in enumerate(sequence):
 label=f'{i:02}_{name}';dest=O/(label+'.json');cmd=['bash',str(P/'run_python.sh'),str(pkgs[name]),str(P/'batch_bench.py'),'--version',name,'--package',str(pkgs[name]),'--cases',*tags,'--output',str(dest)]
 cmd+=['--save-outputs' if i==0 else '--reference',str(O/'references')]
 jobs.append(dict(label=label,version=name,command=cmd,output=str(dest),completed=False));(O/'jobs.json').write_text(json.dumps(jobs,indent=2)+'\n');print('START',label,flush=True)
 with (O/(label+'.log')).open('w') as f:res=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
 rep=json.loads(dest.read_text());assert res.returncode==0 and rep['completed'] and rep['all_pass'],label
 jobs[-1].update(completed=True,returncode=res.returncode);(O/'jobs.json').write_text(json.dumps(jobs,indent=2)+'\n');print('DONE',label,[(r['tag'],round(r['timing']['summary']['mean_us'],3)) for r in rep['cases']],flush=True)
rows=[]
for tag in tags:
 times={j['label']:next(r['timing']['summary']['mean_us'] for r in json.loads(Path(j['output']).read_text())['cases'] if r['tag']==tag) for j in jobs}
 means={name:statistics.mean(times[j['label']] for j in jobs if j['version']==name) for name in pkgs};rows.append(dict(tag=tag,means=means,all_measurements=times,delta_cmct=means['candidate']-means['cmct'],delta_v5=means['candidate']-means['v5']))
(O/'summary.json').write_text(json.dumps(dict(completed=True,all_pass=True,cases=rows),indent=2)+'\n')
