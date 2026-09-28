from pathlib import Path
import json,sys,os,subprocess,copy,struct,argparse
R=Path(__file__).parent;H=Path('/home/s00940320/mxa8w4_model_buffers_20260916/device_bridge');sys.path.insert(0,str(H))
from bridge import file_info
from validation import validate_row,align
from prepare_revision import FIELDS
from interface import preflight
O=H/'revisions/m1_search_20260917';O.mkdir(exist_ok=True)
m=json.load((H/'revisions/m1_gemv_general_20260917/manifest.json').open());base=copy.deepcopy(next(b for b in m['blobs'] if b['id']=='MAIN01_0'));pkg=m['kernels']['0']['package']
m.update(cases={'MAIN01':[1,7168,36864,'bf16']},variants=[],variant_packages={},pairs=[],blobs=[base],kernels={'0':m['kernels']['0']},source_files=[file_info(__file__)],scope='M1 fixed v4 kernel. Narrow-N/larger-K sweep and independent L2-prefix controls. Not a production selector.')
pool=[];rejected=[];env=dict(os.environ,PROBE_HBM_BYTES_PER_CYCLE='992',PROBE_L2_BYTES_PER_CYCLE='3200',PROBE_CORE_FREQ_GHZ='1.65',PROBE_VECTOR_FREQ_GHZ='1.65');P=Path('/home/s00940320/mxa8w4_search_fix_20260917/r7/probe')
configs=[]
for bn,bk,kls in [(64,512,[512,1024,1536]),(96,320,[640,960]),(128,256,[256,512,768]),(192,128,[768])]:
 for kl in kls:
  for l1,ub in [(4,4),(2,2)]:configs.append((bn,bk,kl,l1,ub))
for bn,bk,kl,l1,ub in configs:
 sk=align(7168,kl);inp=R/'m1_search_request.tsv';inp.write_text(f'MAIN01 1 7168 36864 bf16 1 0 manual 16 {bn} {bk} {kl} {sk} {l1} {ub}\n')
 p=subprocess.run([str(P),'32','253952','524288','65536','65536','262144','134217728',str(inp)],env=env,capture_output=True,text=True)
 try:
  row=json.loads(p.stdout);proof=validate_row(row)
 except Exception as e:rejected.append(dict(config=[bn,bk,kl,l1,ub],error=str(e),stderr=p.stderr));continue
 label=f'N{bn}_K{bk}_KL{kl}_{l1}{ub}';pool.append((label,row,proof))
row0=next(r for r in map(json.loads,open('/home/s00940320/mxa8w4_search_fix_20260917/r7/auto38.jsonl')) if r['tag']=='MAIN01')
for prefix in [3584,4352,5120,5376]:
 r=copy.deepcopy(row0);r['tiling_words'][27]=prefix;pool.append((f'CACHE_{prefix}',r,validate_row(r)))
for label,r,proof in pool:
 w=r['tiling_words'];dest=O/(label+'.bin');dest.write_bytes(struct.pack('<30I',*w));b=dict(id=label,tag='MAIN01',shape_mkn=r['shape_mkn'],dtype=r['dtype'],**file_info(dest),abi_bytes=120,fields=dict(zip(FIELDS,w)),tiling_words=w,kernel_id='0',operator_workspace_bytes=0,tiling_key=273,configured_resources=r['resources'],actual_SWAT_cores=r['cores'],**proof)
 m['blobs'].append(b);m['variants'].append(label);m['variant_packages'][label]=[pkg,pkg];m['pairs'].append(dict(id=label,tag='MAIN01',dtype='bf16',variant=label,baseline_id=base['id'],candidate_id=label,baseline_sha256=base['sha256'],candidate_sha256=b['sha256'],changed=base['sha256']!=b['sha256'],scope=m['scope']));r['variant']=label
path=O/'manifest.json';path.write_text(json.dumps(m,indent=2));(R/'m1_search_manifest.json').write_text(json.dumps(m,indent=2));(R/'m1_search_candidates.json').write_text(json.dumps([r for _,r,_ in pool],indent=2));(R/'m1_search_rejected.json').write_text(json.dumps(rejected,indent=2))
for v in m['variants']:preflight(argparse.Namespace(manifest=path,variant=v,packages=m['variant_packages'][v],cases=['MAIN01']))
print(len(pool),'valid;',len(rejected),'rejected',path)
