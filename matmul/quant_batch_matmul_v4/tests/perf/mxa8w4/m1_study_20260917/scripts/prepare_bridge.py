from pathlib import Path
import json,copy,sys,argparse
R=Path(__file__).parent;H=Path('/home/s00940320/mxa8w4_model_buffers_20260916/device_bridge');sys.path.insert(0,str(H))
from bridge import file_info
from validation import validate_row
from prepare_revision import FIELDS
import struct
from interface import preflight
p=argparse.ArgumentParser();p.add_argument('--name',default='gemv');a=p.parse_args();name=a.name
m=json.load(open('/home/s00940320/mxa8w4_search_fix_20260917/main_geometry_sweep/manifest.json'))
O=H/'revisions'/('m1_'+name+'_20260917');O.mkdir(exist_ok=True)
pkgs=[Path('/home/s00940320/mxa8w4_search_fix_20260917/packages/r7'),R/name/'package']
m.update(variants=['GEMV'],variant_packages={'GEMV':list(map(str,pkgs))},kernels={},source_files=[file_info(__file__),file_info(R/name/'src/block_mmad_weight_prologue_mx.h')])
pairs=[];blobs=[]
for row in map(json.loads,(R/'ex_tiling.jsonl').open()):
 tag=row['tag'];w=row['tiling_words'];dest=O/(tag+'.bin');dest.write_bytes(struct.pack('<30I',*w))
 m['cases'][tag]=row['shape_mkn']+[row['dtype']]
 m['blobs'].append(dict(id='V3_AUTO_'+tag,tag=tag,shape_mkn=row['shape_mkn'],dtype=row['dtype'],**file_info(dest),abi_bytes=120,fields=dict(zip(FIELDS,w)),tiling_words=w,kernel_id='0',operator_workspace_bytes=0,tiling_key=273,configured_resources=row['resources'],actual_SWAT_cores=row['cores'],**validate_row(row)))
for side,pkg in enumerate(pkgs):
 elf=next(pkg.glob('op_impl/ai_core/tbe/kernel/ascend950/quant_batch_matmul_v4/*ND_NZ*out_bf16*.o'));info=file_info(elf);md=json.load(elf.with_suffix('.json').open());assert info['sha256']==md['sha256']
 m['kernels'][str(side)]={'package':str(pkg),'elf':info,'json':file_info(elf.with_suffix('.json')),'abi_binding':{'elf_sha256':info['sha256'],'tiling_abi_bytes':120,'op_para_size':md['opParaSize'],'source_manifest':str(R/name/'analysis')}}
for tag in m['cases']:
 b=next(x for x in m['blobs'] if x['id']=='V3_AUTO_'+tag)
 for side in range(2):
  r=copy.deepcopy(b);r.update(id=f'{tag}_{side}',kernel_id=str(side));blobs.append(r)
 pairs.append(dict(id=tag,variant='GEMV',tag=tag,dtype='bf16',baseline_id=f'{tag}_0',candidate_id=f'{tag}_1',baseline_sha256=b['sha256'],candidate_sha256=b['sha256'],changed=False,scope='Identical v4 tiling, fixed input addresses; independent v4/GEMV ELFs.'))
m.update(blobs=blobs,pairs=pairs,scope='M1 MX GEMV kernel-only experiment; unchanged v4 tiling.')
path=O/'manifest.json';path.write_text(json.dumps(m,indent=2));(R/name/'bridge_manifest.json').write_text(json.dumps(m,indent=2))
res=preflight(argparse.Namespace(manifest=path,variant='GEMV',packages=list(map(str,pkgs)),cases=list(m['cases'])))
(R/name/'bridge_preflight.json').write_text(json.dumps(res,indent=2));print(path)
