import json,shutil,subprocess,difflib
from pathlib import Path
D=Path(__file__).resolve().parent
C=D/'candidate';B=D/'baseline';rel=Path('source/matmul/quant_batch_matmul_v4/op_host/op_tiling/arch35/quant_batch_matmul_v4_weight_quant_mx_swat_tiling_solver.cpp')
for name in ['streaming','diagnostic']:
 O=D/name;O.mkdir(exist_ok=True);shutil.copytree(C/'source',O/'source',dirs_exist_ok=True);shutil.copyfile(C/'probe.cpp',O/'probe.cpp')
 s=(O/rel).read_text()
 if name=='streaming':
  assert s.count('shape_.m == 1UL && weightNz_ && !hasBias_;')==2
  s=s.replace('shape_.m == 1UL && weightNz_ && !hasBias_;','shape_.m == 1UL && weightNz_ && !hasBias_ && !InputsFitL2();')
 else:
  s='#include <cstdio>\n'+s
  s=s.replace('    score.cycles = pipelineCycles(ubBufferNum_);','''    score.cycles = pipelineCycles(ubBufferNum_);
    if (!minimumAivWork && singleRowStream) {
        std::fprintf(stderr, "N=%lu BK=%lu KL=%lu SK=%lu L1=%lu UB=%lu tiles=%lu stages=%lu cache=%u cube=%.3f aiv=%.3f aicFeed=%.3f boundary=%.3f memory=%.3f depth=%.3f startup=%.3f stage=%.3f score=%.3f\\n", runInfo_.baseN,runInfo_.baseK,kL1,runInfo_.tileShapeScaleKL1,l1BufferNum_,ubBufferNum_,work.maxTileCount,stages,cachePolicy,cube,aiv,aicFeed,aicBoundary,memory,depthBound(ubBufferNum_,model_.hbmBytesPerCycle),fillDrain,stageTransition,score.cycles);
    }''')
 (O/rel).write_text(s)
 cmds=[]
 for i,row in enumerate(json.loads((C/'compile_commands.json').read_text())):
  cmd=[x.replace(str(C),str(O)) for x in row['argv']];cmds.append({'argv':cmd});p=subprocess.run(cmd,capture_output=True);(O/f'compile{i}.log').write_bytes(p.stdout+p.stderr);assert p.returncode==0,p.stderr[-2000:]
 (O/'compile_commands.json').write_text(json.dumps(cmds,indent=2))
 if name=='streaming':
  patch=''
  for ext in ['.cpp','.h']:
   r=rel.with_suffix(ext);patch+=''.join(difflib.unified_diff((B/r).read_text().splitlines(True),(O/r).read_text().splitlines(True),fromfile='a/'+str(r)[7:],tofile='b/'+str(r)[7:]))
  (D/'m1_nonresident_stream_model.patch').write_text(patch)
 print('compiled',name,flush=True)
