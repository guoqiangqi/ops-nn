"""Archive and independently summarize serialized CMCT/v4 benchmark results."""
import argparse, csv, gzip, hashlib, json, math, shutil, statistics
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--full',type=Path,required=True)
p.add_argument('--focus',type=Path,required=True)
p.add_argument('--cases',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
cases={r['tag']:r for r in json.loads(a.cases.read_text())}
artifacts=[]
results={}
library_sets={}
for suite,src in [('full',a.full),('focus',a.focus)]:
 dst=a.output/suite;dst.mkdir()
 jobs=json.loads((src/'jobs.json').read_text())
 assert jobs and all(j['completed'] for j in jobs)
 summary=json.loads((src/'summary.json').read_text())
 seen={};exact=[];metadata=[]; measurements={}; tag_batches={}
 for job in jobs:
  name=job['label'];raw=json.loads((src/(name+'.json')).read_text())
  assert raw['completed'] and raw['all_pass']
  version=job['label'].split('_')[2]
  libraries={Path(x['path']).name:x['sha256'] for x in raw['metadata']['loaded_libraries']['files'] if Path(x['path']).name in ['libcust_opapi.so','libcust_opmaster_rt2.0.so']}
  assert len(libraries)==2
  assert library_sets.setdefault(version,libraries)==libraries
  for row in raw['cases']:
   assert row['pass'] and row['accuracy']['pass']
   assert row['timing']['sample_tasks']==300
   if 'reference_exact_equal' in row:exact.append(row['reference_exact_equal'])
  task=Path(raw['task_csv'])
  with task.open() as f:
   tasks=list(csv.DictReader(f))
  assert len(tasks)==raw['raw_tasks']
  for row in raw['cases']:
   ts=[float(t['duration_us']) for t in tasks if t['tag']==row['tag'] and t['warmup']=='False']
   assert len(ts)==300
   assert abs(statistics.mean(ts)-row['timing']['summary']['mean_us'])<1e-8
   seen[row['tag']]=row
   _,batch,version,trial=name.split('_')
   measurements[(row['tag'],version,int(trial))]=statistics.mean(ts)
   tag_batches[row['tag']]=batch
  with task.open('rb') as f,gzip.open(dst/(name+'.tasks.csv.gz'),'wb') as g:shutil.copyfileobj(f,g)
  shutil.copy2(src/(name+'.json'),dst)
  shutil.copy2(src/(name+'.log'),dst)
  metadata.append({k:raw['metadata'][k] for k in ['device_name','device_properties','torch','torch_npu','numpy','python']})
 assert len({json.dumps(x,sort_keys=True) for x in metadata})==1
 assert len(exact)==(1166 if suite=='full' else 42)
 rows=[]
 for row in summary['cases']:
  row={**row,**{k:cases[row['tag']][k] for k in ['m','k','n','dtype']}}
  row['cmct_bracket_drift_us']=[]
  tag=row['tag']
  refs=[];candidate=[]
  for j in range(summary['rounds']):
   before=measurements[(tag,'cmct',j)];after=measurements[(tag,'cmct',j+1)]
   refs.append((before+after)/2);candidate.append(measurements[(tag,'candidate',j)])
   row['cmct_bracket_drift_us'].append(after-before)
  assert abs(statistics.mean(refs)-row['cmct_us'])<1e-8
  assert abs(statistics.mean(candidate)-row['candidate_us'])<1e-8
  assert abs(statistics.mean(candidate)-statistics.mean(refs)-row['delta_us'])<1e-8
  rows.append(row)
 if suite=='full':assert set(seen)==set(cases)
 else:assert set(seen)=={'MAIN01','MAIN16','MAIN64','DT01','DT02','DT03','DT04'}
 decode=[r for r in rows if r['tag'].startswith('D') and not r['tag'].startswith('DT')]
 groups={}
 for m in sorted({r['m'] for r in decode}):
  subset=[r for r in decode if r['m']==m]
  groups[str(m)]=dict(count=len(subset),cmct_mean_us=statistics.mean(r['cmct_us'] for r in subset),v4_mean_us=statistics.mean(r['candidate_us'] for r in subset),latency_change_pct=100*(sum(r['candidate_us'] for r in subset)/sum(r['cmct_us'] for r in subset)-1),worst_delta_us=max(r['delta_us'] for r in subset),worst_change_pct=max(r['latency_change_pct'] for r in subset))
 summary.update(library_sha256_by_version=library_sets,candidate_max_us=max(r['candidate_us'] for r in rows),regressed_case_count=sum(r['delta_us']>0 for r in rows),cmct_max_abs_bracket_drift_us=max(abs(d) for r in rows for d in r['cmct_bracket_drift_us']),cases=rows,metadata=metadata[0],all_outputs_exact_equal=all(exact),output_comparisons=len(exact),by_m=groups,worst_regressions=sorted(rows,key=lambda r:r['delta_us'],reverse=True)[:15])
 (dst/'summary.json').write_text(json.dumps(summary,indent=2))
 shutil.copy2(src/'jobs.json',dst)
 with (dst/'comparison.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 results[suite]=summary
for path in sorted(a.output.rglob('*')):
 if path.is_file():artifacts.append(dict(path=str(path.relative_to(a.output)),size=path.stat().st_size,sha256=hashlib.file_digest(path.open('rb'),'sha256').hexdigest()))
(a.output/'artifacts.json').write_text(json.dumps(artifacts,indent=2))
print(json.dumps({s:{k:v for k,v in r.items() if k not in ['cases','worst_regressions']} for s,r in results.items()},indent=2))
