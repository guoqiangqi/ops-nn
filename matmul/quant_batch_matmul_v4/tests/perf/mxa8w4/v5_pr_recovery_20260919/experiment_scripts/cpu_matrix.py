from pathlib import Path
import argparse,concurrent.futures,gzip,json,os,subprocess,time
R=Path(__file__).parent;P=Path('/home/s00940320/ops-nn/matmul/quant_batch_matmul_v4/tests/perf/mxa8w4')
p=argparse.ArgumentParser();p.add_argument('variant');a=p.parse_args();out=R/a.variant/'matrix';out.mkdir(exist_ok=True)
sources={'pr2400':P/'generalization_20260918/cases2400.json','dt2400':P/'v4/generalization_950dt/results/cases/cases2400.json','dt256':P/'v4/tuning_950dt/evidence_fractional_950dt/heldout256/cases256.json','original583':P/'v4/cases583.json'}
cases=[]
for suite,path in sources.items():
 for r in json.loads(path.read_text()):
  c=dict(r,suite=suite,original_tag=r['tag'],tag=suite+'__'+r['tag']);c.setdefault('layout','nz');c.setdefault('bias',False);cases.append(c)
(R/'matrix_cases.json').write_text(json.dumps(cases,indent=2)+'\n')
request=R/'matrix_cases.tsv';request.write_text(''.join(f"{c['tag']} {c['m']} {c['k']} {c['n']} {c['dtype']} {int(c['layout']=='nz')} {int(c['bias'])} auto 0 0 0 0 0 0 0\n" for c in cases))
def run(profile):
 bw,l2={'PR':(992,128),'DT':(2240,112)}[profile];env=dict(os.environ,PROBE_HBM_BYTES_PER_CYCLE=str(bw),PROBE_L2_BYTES_PER_CYCLE='3200',PROBE_CORE_FREQ_GHZ='1.65',PROBE_VECTOR_FREQ_GHZ='1.65')
 cmd=[str(R/a.variant/'probe'),'32','253952','524288','65536','65536','262144',str(l2*1024*1024),str(request)]
 start=time.time()
 with (out/(profile+'.jsonl')).open('w') as f,(out/(profile+'.log')).open('w') as log:result=subprocess.run(cmd,env=env,stdout=f,stderr=log)
 assert result.returncode==0,(profile,result.returncode)
 rows=[json.loads(l) for l in (out/(profile+'.jsonl')).read_text().splitlines()];assert len(rows)==len(cases);assert all(r['valid'] and r['exact_cover'] and r['scheduler_aic_aiv_equal'] for r in rows)
 print(a.variant,profile,len(rows),'seconds',round(time.time()-start,2),flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(run,['PR','DT']))
