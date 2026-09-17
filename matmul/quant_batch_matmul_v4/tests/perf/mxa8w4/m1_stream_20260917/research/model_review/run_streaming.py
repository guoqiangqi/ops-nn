import os,json,subprocess,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
suites={'583':Path('/home/s00940320/mxa8w4_baseline583_20260917/cases583_auto.tsv'),'38':Path('/home/s00940320/mxa8w4_model_buffers_20260916/cases38.tsv')}
env=os.environ.copy();env.update(PROBE_L2_BYTES_PER_CYCLE='3200',PROBE_CORE_FREQ_GHZ='1.65',PROBE_VECTOR_FREQ_GHZ='1.65')
summary={}
for profile,hbm,cap in [('PR32',992,134217728),('DT32',2240,117440512)]:
 env['PROBE_HBM_BYTES_PER_CYCLE']=str(hbm)
 for suite,inp in suites.items():
  rows={}
  for variant in ['baseline','streaming']:
   out=subprocess.run([str(D/variant/'probe'),'32','253952','524288','65536','65536','262144',str(cap),str(inp)],env=env,capture_output=True)
   assert out.returncode==0,out.stderr
   (D/variant/(profile+'_'+suite+'.jsonl')).write_bytes(out.stdout)
   rows[variant]={x['tag']:x for x in map(json.loads,out.stdout.decode().splitlines())}
   assert len(rows[variant])==int(suite)
   assert all(x['valid'] and x['exact_cover'] and x['scheduler_aic_aiv_equal'] for x in rows[variant].values())
  a,b=rows['baseline'],rows['streaming']
  nonm1=[t for t in a if a[t]['shape_mkn'][0]!=1]
  assert all(a[t]['tiling_words']==b[t]['tiling_words'] for t in nonm1)
  sa=json.dumps({t:a[t]['tiling_words'] for t in nonm1},sort_keys=True)
  sb=json.dumps({t:b[t]['tiling_words'] for t in nonm1},sort_keys=True)
  (D/(profile+'_'+suite+'_streaming_nonm1_baseline.json')).write_text(sa+'\n')
  (D/(profile+'_'+suite+'_streaming_nonm1_candidate.json')).write_text(sb+'\n')
  changed=[t for t in a if a[t]['tiling_words']!=b[t]['tiling_words']]
  summary[profile+'_'+suite]={'valid':len(a),'nonm1_identical':len(nonm1),'nonm1_sha256':hashlib.sha256(sa.encode()).hexdigest(),'changed':changed,'M1':{t:{v:{'tiling_words':rows[v][t]['tiling_words'],'score':rows[v][t]['score']} for v in rows} for t in a if a[t]['shape_mkn'][0]==1}}
  print(profile,suite,'changed',changed,flush=True)
  for t in summary[profile+'_'+suite]['M1']:
   print(t,[(v,rows[v][t]['tiling_words'][3:8],rows[v][t]['tiling_words'][26:29],rows[v][t]['score']) for v in rows],flush=True)
(D/'streaming_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
