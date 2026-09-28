import concurrent.futures,json,os,subprocess
from pathlib import Path
R=Path(__file__).parent;summary={}
for profile,hbm,l2 in [('DT9582',2560,128),('DT9583',2240,112)]:
 def run(variant):
  env=dict(os.environ,PROBE_HBM_BYTES_PER_CYCLE=str(hbm),PROBE_L2_BYTES_PER_CYCLE='3200',PROBE_CORE_FREQ_GHZ='1.65',PROBE_VECTOR_FREQ_GHZ='1.65')
  cmd=[str(R/variant/'probe'),'32','253952','524288','65536','65536','262144',str(l2*1024*1024),str(R/'fresh_cases.tsv')]
  out=R/variant/f'fresh_{profile}.jsonl'
  with out.open('w') as f:subprocess.run(cmd,env=env,stdout=f,check=True)
  rows=[json.loads(l) for l in out.read_text().splitlines()];assert len(rows)==40 and all(x['valid'] and x['exact_cover'] and x['scheduler_aic_aiv_equal'] for x in rows)
  return rows
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:a,b=list(pool.map(run,['baseline','single_row_service']))
 summary[profile]=dict(total=40,changed=[x['tag'] for x,y in zip(a,b) if x['tiling_words']!=y['tiling_words'] or x['score']!=y['score']])
(R/'fresh_dt_comparison.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary)
