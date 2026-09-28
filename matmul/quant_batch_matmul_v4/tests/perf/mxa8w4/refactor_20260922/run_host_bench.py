import json,os,statistics,subprocess
from pathlib import Path
R=Path(__file__).parent;O=R/'host_timing';O.mkdir(exist_ok=True)
# Pin both executables to one permitted CPU; only Solve() is timed.
cpu=min(os.sched_getaffinity(0));sequence=['baseline','candidate','candidate','baseline']*3
rows=[]
for i,variant in enumerate(sequence):
 cmd=['taskset','-c',str(cpu),str(R/variant/'host_bench'),str(R/'cases5679.tsv')]
 dest=O/f'{i:02}_{variant}.json'
 with dest.open('w') as f:subprocess.run(cmd,stdout=f,check=True)
 r=json.loads(dest.read_text());r.update(index=i,variant=variant,cpu=cpu);rows.append(r)
 print(i,variant,round(r['total_us']/1e6,4),'sec',flush=True)
 assert r['checksum']==rows[0]['checksum']
means={v:statistics.mean(r['total_us'] for r in rows if r['variant']==v) for v in ['baseline','candidate']}
medians={v:statistics.median(r['total_us'] for r in rows if r['variant']==v) for v in ['baseline','candidate']}
summary=dict(cpu=cpu,cases=5679,runs=len(rows),mean_total_us=means,median_total_us=medians,mean_delta_pct=(means['candidate']/means['baseline']-1)*100,median_delta_pct=(medians['candidate']/medians['baseline']-1)*100)
(O/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary)
