from pathlib import Path
import json,os,subprocess
R=Path(__file__).parent
for profile,bw,l2 in [('PR',992,128),('DT',2240,112)]:
 rows=[];bad=[]
 for line in (R/'pool.tsv').read_text().splitlines():
  (R/'request.tsv').write_text(line+'\n')
  env=dict(os.environ,PROBE_HBM_BYTES_PER_CYCLE=str(bw),PROBE_L2_BYTES_PER_CYCLE='3200',PROBE_CORE_FREQ_GHZ='1.65',PROBE_VECTOR_FREQ_GHZ='1.65')
  cmd=['/home/s00940320/mxa8w4_v5_950pr_20260919/cpu_probe/probe','32','253952','524288','65536','65536','262144',str(l2*1024*1024),str(R/'request.tsv')]
  v=subprocess.run(cmd,env=env,capture_output=True,text=True)
  if v.returncode:bad.append(dict(request=line,error=v.stderr));continue
  rows.append(json.loads(v.stdout))
 (R/f'pool_{profile}.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows));(R/f'rejected_{profile}.json').write_text(json.dumps(bad,indent=2));print(profile,'valid',len(rows),'rejected',len(bad))
