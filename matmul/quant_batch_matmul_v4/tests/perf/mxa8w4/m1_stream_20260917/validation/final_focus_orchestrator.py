from pathlib import Path
import subprocess,json,os,statistics
R=Path(__file__).parent;O=R/'final_focus';O.mkdir(exist_ok=False);P=Path('/home/s00940320/ops-nn/matmul/quant_batch_matmul_v4/tests/perf/mxa8w4/v4');packages={'cmct':Path('/home/s00940320/mxa8w4_round2_20260914/packages/revert_rebuilt'),'v4':Path('/home/s00940320/mxa8w4_search_fix_20260917/packages/r7'),'candidate':R/'package'};tags=['MAIN01','MAIN16','MAIN64','DT01','DT02','DT03','DT04'];seq=[('cmct',0)];values={};jobs=[]
for i in range(3):seq += ([('v4',i),('candidate',i)] if i%2==0 else [('candidate',i),('v4',i)]) + [('cmct',i+1)]
for version,i in seq:
 name=f'{version}_{i}';pkg=packages[version];cmd=['bash',str(P/'run_python.sh'),str(pkg),str(P/'batch_bench.py'),'--version',version,'--package',str(pkg),'--cases',*tags,'--output',str(O/(name+'.json')),'--reference','/home/s00940320/mxa8w4_baseline583_20260917/cmct_outputs','--check-cols','256'];jobs.append(dict(name=name,command=cmd));(O/'jobs.json').write_text(json.dumps(jobs,indent=2))
 with (O/(name+'.log')).open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
 j=json.load((O/(name+'.json')).open());assert j['completed'] and j['all_pass'];values[(version,i)]={r['tag']:r['timing']['summary']['mean_us'] for r in j['cases']};print(name,values[(version,i)],flush=True)
summary=[]
for tag in tags:
 refs=[(values[('cmct',i)][tag]+values[('cmct',i+1)][tag])/2 for i in range(3)];old=[values[('v4',i)][tag] for i in range(3)];new=[values[('candidate',i)][tag] for i in range(3)];ref,v4,candidate=map(statistics.mean,[refs,old,new]);summary.append(dict(tag=tag,cmct_us=ref,v4_us=v4,candidate_us=candidate,delta_cmct_us=candidate-ref,delta_v4_us=candidate-v4,change_v4_pct=100*(candidate/v4-1),trial_cmct_delta_us=[c-r for c,r in zip(new,refs)],trial_v4_delta_us=[c-r for c,r in zip(new,old)]))
(O/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
