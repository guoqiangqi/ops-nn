"""Compare full tiling and score with SDK Ascend950DT_9582 rates (the user's DT SKU)."""
import concurrent.futures,json,os,subprocess,sys
from pathlib import Path
R=Path(__file__).parent
variant=sys.argv[1] if len(sys.argv)>1 else 'cache_service'
profile='DT9582';env=dict(os.environ,PROBE_HBM_BYTES_PER_CYCLE='2560',PROBE_L2_BYTES_PER_CYCLE='3200',PROBE_CORE_FREQ_GHZ='1.65',PROBE_VECTOR_FREQ_GHZ='1.65')
def run(variant):
 out=R/variant/'matrix'/f'{profile}.jsonl'
 cmd=[str(R/variant/'probe'),'32','253952','524288','65536','65536','262144',str(128*1024*1024),str(R/'matrix_cases.tsv')]
 with out.open('w') as f:subprocess.run(cmd,env=env,stdout=f,check=True)
 rows=[json.loads(l) for l in out.read_text().splitlines()]
 assert len(rows)==5639 and all(x['valid'] and x['exact_cover'] and x['scheduler_aic_aiv_equal'] for x in rows)
 return rows
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:a,b=list(pool.map(run,['baseline',variant]))
result=dict(profile=profile,total=len(a),changed=[x['tag'] for x,y in zip(a,b) if x['tiling_words']!=y['tiling_words']],score_changed=[x['tag'] for x,y in zip(a,b) if x['score']!=y['score']])
(R/variant/'matrix/DT9582_comparison.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
