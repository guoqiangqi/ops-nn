"""Bracket the refactor with its exact accepted baseline, after host timing completes."""
import json,statistics,subprocess,time,zlib
from pathlib import Path
R=Path(__file__).parent;P=Path('/home/s00940320/ops-nn/matmul/quant_batch_matmul_v4/tests/perf/mxa8w4');O=R/'focus_repeat'
while not (R/'host_timing/summary.json').exists():time.sleep(5)
O.mkdir(exist_ok=False)
allcases=json.loads((R/'cases5679.json').read_text());selected=[]
for c in allcases:
 if c.get('suite')=='original583' and c.get('original_tag') in ['MAIN01','MAIN16','MAIN64','DT01','DT02','DT03','DT04']:
  selected.append(c)
for c in allcases:
 if c.get('suite')=='pr2400' and (c.get('original_tag','').endswith('_000') or (c['m'],c['k'],c['n'])==(962,65288,1000)):
  selected.append(c)
for c in allcases:
 if c.get('tag')=='FRESH_M1_05_fp16':selected.append(c)
selected=[c for c in selected if c['tag'] in ['original583__MAIN01','original583__MAIN16','original583__MAIN64']]
assert len(selected)==3
for c in selected:c.setdefault('input_seed',20260922+zlib.crc32(c['tag'].encode())%1000000)
(O/'cases20.json').write_text(json.dumps(selected,indent=2)+'\n')
packages={'before':Path('/home/s00940320/mxa8w4_pr_recovery_20260919/single_row_service/package'),'refactor':R/'candidate/package'}
jobs=[];rows=[]
for i,version in enumerate(['refactor','before','refactor','before','refactor']):
 label=f'{i:02}_{version}';dest=O/(label+'.json');package=packages[version]
 cmd=['bash',str(P/'generalization_20260918/run_python.sh'),str(package),str(P/'generalization_20260918/batch_bench.py'),'--version',version,'--package',str(package),'--output',str(dest),'--case-file',str(O/'cases20.json'),'--cases',*[c['tag'] for c in selected],'--reference',str(O/'references'),'--warmup','100','--iterations','60','--repeats','5']
 if i==0:cmd+=['--save-reference']
 jobs.append(dict(label=label,version=version,command=cmd,output=str(dest),completed=False));(O/'jobs.json').write_text(json.dumps(jobs,indent=2)+'\n');print('START',label,flush=True)
 with (O/(label+'.log')).open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
 result=json.loads(dest.read_text());assert result['completed'] and result['all_pass'];rows.append(result['cases']);jobs[-1]['completed']=True;(O/'jobs.json').write_text(json.dumps(jobs,indent=2)+'\n');print('DONE',label,flush=True)
summary=[]
for i,c in enumerate(selected):
 t=[row[i]['timing']['summary']['mean_us'] for row in rows]
 after=(t[0]+2*t[2]+t[4])/4;before=(t[1]+t[3])/2
 summary.append(dict(case=c,before_us=before,refactor_us=after,delta_us=after-before,delta_pct=(after/before-1)*100,measurements=t,paired_delta_us=[(t[0]+t[2])/2-t[1],(t[2]+t[4])/2-t[3]]))
report=dict(completed=True,all_pass=True,cases=summary,sum_delta_pct=(sum(x['refactor_us'] for x in summary)/sum(x['before_us'] for x in summary)-1)*100,worst_delta_us=max(x['delta_us'] for x in summary))
(O/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items() if k!='cases'},flush=True)
