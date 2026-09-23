from pathlib import Path
import json,subprocess,statistics
R=Path(__file__).parent;O=R/'api_compare';O.mkdir(exist_ok=False);P=Path('/home/s00940320/ops-nn/matmul/quant_batch_matmul_v4/tests/perf/mxa8w4/v4')
pkgs={'cmct':Path('/home/s00940320/mxa8w4_round2_20260914/packages/revert_rebuilt'),'v4':Path('/home/s00940320/mxa8w4_search_fix_20260917/packages/r7'),'gemv':R/'gemv_general/package'}
tags=['MAIN01','MAIN16','MAIN64','DT01','DT02','DT03','DT04'];data={};jobs=[]
for version,trial in [('cmct',0),('v4',0),('gemv',0),('cmct',1),('gemv',1),('v4',1),('cmct',2)]:
 out=O/f'{version}_{trial}.json';pkg=pkgs[version];cmd=['bash',str(P/'run_python.sh'),str(pkg),str(P/'batch_bench.py'),'--version',version,'--package',str(pkg),'--cases',*tags,'--output',str(out),'--reference',str(R/'focus_n64/cmct_outputs')]
 jobs.append(dict(command=cmd,version=version,trial=trial));(O/'jobs.json').write_text(json.dumps(jobs,indent=2));print('START',version,trial,flush=True)
 with out.with_suffix('.log').open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
 a=json.load(out.open());assert a['all_pass'] and a['completed'];data[(version,trial)]={r['tag']:r['timing']['summary']['mean_us'] for r in a['cases']};print('DONE',version,trial,data[(version,trial)]['MAIN01'],flush=True)
rows=[]
for tag in tags:
 for version in ['v4','gemv']:
  refs=[(data['cmct',i][tag]+data['cmct',i+1][tag])/2 for i in range(2)];ys=[data[version,i][tag] for i in range(2)];ref=statistics.mean(refs);y=statistics.mean(ys)
  rows.append(dict(tag=tag,version=version,cmct_us=ref,candidate_us=y,delta_us=y-ref,change_pct=100*(y/ref-1),trial_delta_us=[b-a for a,b in zip(refs,ys)]))
(O/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))
