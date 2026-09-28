import concurrent.futures,json,os,subprocess,time
from pathlib import Path
R=Path(__file__).parent;OLD=Path('/home/s00940320/mxa8w4_pr_recovery_20260919')
cases=json.loads((OLD/'matrix_cases.json').read_text())+json.loads((OLD/'fresh_cases.json').read_text())
(R/'cases5679.json').write_text(json.dumps(cases,indent=2)+'\n')
request=R/'cases5679.tsv';request.write_text(''.join(f"{c['tag']} {c['m']} {c['k']} {c['n']} {c['dtype']} {int(c['layout']=='nz')} {int(c['bias'])} auto 0 0 0 0 0 0 0\n" for c in cases))
profiles={'PR':(992,128),'DT9582':(2560,128),'DT9583':(2240,112)};summary={}
for profile,(hbm,l2) in profiles.items():
 def run(variant):
  env=dict(os.environ,PROBE_HBM_BYTES_PER_CYCLE=str(hbm),PROBE_L2_BYTES_PER_CYCLE='3200',PROBE_CORE_FREQ_GHZ='1.65',PROBE_VECTOR_FREQ_GHZ='1.65')
  out=R/variant/(profile+'.jsonl')
  cmd=[str(R/variant/'probe'),'32','253952','524288','65536','65536','262144',str(l2*1024*1024),str(request)]
  with out.open('w') as f:subprocess.run(cmd,env=env,stdout=f,check=True)
  rows=[json.loads(l) for l in out.read_text().splitlines()];assert len(rows)==len(cases) and all(x['valid'] and x['exact_cover'] and x['scheduler_aic_aiv_equal'] for x in rows)
  return rows
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:a,b=list(pool.map(run,['baseline','candidate']))
 differences=[dict(tag=x['tag'],fields=[k for k in x if x[k]!=y[k]]) for x,y in zip(a,b) if x!=y]
 summary[profile]=dict(total=len(cases),differences=differences)
 (R/'equivalence.json').write_text(json.dumps(summary,indent=2)+'\n');print(profile,len(cases),'differences',len(differences),flush=True)
 assert not differences,(profile,differences[:5])
