from pathlib import Path
import json,copy,sys,struct,subprocess,argparse
R=Path(__file__).parent;H=Path('/home/s00940320/mxa8w4_model_buffers_20260916/device_bridge');sys.path.insert(0,str(H))
from bridge import file_info
from interface import preflight
O=H/'revisions/m1_retest_20260917';O.mkdir(exist_ok=True)
m=json.load((R/'m1_search_manifest.json').open());names=['N64_K512_KL1024_44','N96_K320_KL640_44'];m['variants']=names[:];m['pairs']=[p for p in m['pairs'] if p['variant'] in names]
b=copy.deepcopy(m['blobs'][0]);b['id']='V4_CACHE3072';b['tiling_words'][27]=3072;keys=list(b['fields']);b['fields'][keys[27]]=3072;path=O/'v4_cache3072.bin';path.write_bytes(struct.pack('<30I',*b['tiling_words']));b.update(file_info(path));m['blobs'].append(b)
p=copy.deepcopy(m['pairs'][0]);p.update(id='N64_EQUAL_CACHE',variant='N64_EQUAL_CACHE',baseline_id=b['id'],baseline_sha256=b['sha256']);m['pairs'].append(p);m['variants'].append(p['variant']);m['variant_packages'][p['variant']]=m['variant_packages'][names[0]]
p=copy.deepcopy(m['pairs'][0]);p.update(id='CACHE3072',variant='CACHE3072',candidate_id=b['id'],candidate_sha256=b['sha256']);m['pairs'].append(p);m['variants'].append(p['variant']);m['variant_packages'][p['variant']]=m['variant_packages'][names[0]]
for trial in range(3):
 if trial%2:m['pairs'].reverse()
 path=O/f'manifest{trial}.json';path.write_text(json.dumps(m,indent=2))
 for v in m['variants']:preflight(argparse.Namespace(manifest=path,variant=v,packages=m['variant_packages'][v],cases=['MAIN01']))
 out=R/f'm1_retest_{trial}.json';cmd=['env','TASK_QUEUE_ENABLE=0','PYTHONDONTWRITEBYTECODE=1','bash',str(H.parent/'run_python.sh'),'baseline_final','/home/s00940320/mxa8w4_search_fix_20260917/sweep_runner.py','--manifest',str(path),'--tag','MAIN01','--output',str(out),'--warmup','30','--samples','300']
 with out.with_suffix('.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
 print(trial,json.load(out.open())['results'],flush=True)
