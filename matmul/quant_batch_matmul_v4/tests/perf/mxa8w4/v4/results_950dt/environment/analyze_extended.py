"""Archive and compare the separate one-case-at-a-time extension suite."""
import csv, gzip, json, shutil, statistics, sys
from pathlib import Path
src,dst=map(Path,sys.argv[1:]);dst.mkdir(parents=True,exist_ok=False)
versions={};total=0
for name in ['cmct_before','v4','cmct_after']:
 raw=json.loads((src/(name+'.json')).read_text());assert raw['completed'] and raw['all_pass']
 expected=json.loads((dst.parent/'full/summary.json').read_text())['library_sha256_by_version']['candidate' if name=='v4' else 'cmct']
 libraries={Path(x['path']).name:x['sha256'] for x in raw['metadata']['loaded_libraries']['files'] if Path(x['path']).name in expected}
 assert libraries==expected
 vendor=Path(raw['metadata']['environment']['ASCEND_CUSTOM_OPP_PATH'])
 for x in raw['metadata']['loaded_libraries']['files']:
  if Path(x['path']).name in expected:assert Path(x['path']).is_relative_to(vendor)
 versions[name]={}
 for row in raw['cases']:
  assert row['pass'] and row['accuracy']['pass'] and row['timing_valid']
  if 'output_comparison' in row:assert row['output_comparison']['pass']
  task=Path(row['timing']['task_times_csv'])
  with task.open() as f:tasks=list(csv.DictReader(f))
  assert len(tasks)==300
  mean=statistics.mean(float(t['duration_us']) for t in tasks)
  assert abs(mean-row['timing']['summary']['mean_us'])<1e-8
  with task.open('rb') as f,gzip.open(dst/(name+'.'+row['tag']+'.tasks.csv.gz'),'wb') as g:shutil.copyfileobj(f,g)
  versions[name][row['tag']]=row;total+=len(tasks)
 shutil.copy2(src/(name+'.json'),dst);shutil.copy2(src/(name+'.log'),dst)
assert len(versions['v4'])==24
assert set(versions['cmct_before'])==set(versions['v4'])==set(versions['cmct_after'])
rows=[]
for tag,row in versions['v4'].items():
 before=versions['cmct_before'][tag];after=versions['cmct_after'][tag]
 assert before['input_sha256']==row['input_sha256']==after['input_sha256']
 a=before['timing']['summary']['mean_us'];b=after['timing']['summary']['mean_us'];v=row['timing']['summary']['mean_us'];c=(a+b)/2
 rows.append(dict(tag=tag,m=row['shape_mkn'][0],k=row['shape_mkn'][1],n=row['shape_mkn'][2],dtype=row['output_dtype'],cmct_before_us=a,cmct_after_us=b,cmct_us=c,candidate_us=v,delta_us=v-c,latency_change_pct=100*(v/c-1),cmct_drift_us=b-a,output_comparison=row['output_comparison']))
prefill=[r for r in rows if r['m']>=128]
exact=[row['output_comparison']['max_abs']==0 for version in ['v4','cmct_after'] for row in versions[version].values()]
summary=dict(all_outputs_exact_equal=all(exact),output_comparisons=len(exact),protocol='One case resident per profile; 30 warmup outside profile; 300 measured Tasks; CMCT-before/v4/CMCT-after across whole suite',count=len(rows),measured_tasks=total,all_accuracy_pass=True,cases=rows,prefill_worst_change_pct=max(r['latency_change_pct'] for r in prefill),prefill_within_10pct=all(r['latency_change_pct']<=10 for r in prefill),worst_regressions=sorted(rows,key=lambda r:r['delta_us'],reverse=True)[:5])
(dst/'summary.json').write_text(json.dumps(summary,indent=2))
with (dst/'comparison.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps(summary,indent=2))
