import argparse,json,shutil,subprocess
from pathlib import Path
R=Path(__file__).parent;NN=Path('/home/s00940320/ops-nn');OLD=Path('/home/s00940320/mxa8w4_m1_opt_20260917/final_candidate');REL='matmul/quant_batch_matmul_v4/op_host/op_tiling/arch35';NAME='quant_batch_matmul_v4_weight_quant_mx_swat_tiling_solver'
p=argparse.ArgumentParser();p.add_argument('variant');p.add_argument('--trace',action='store_true');a=p.parse_args();out=R/a.variant;out.mkdir(exist_ok=True)
for suffix in ['cpp','h']:
 target=out/(NAME+'.'+suffix)
 if not target.exists():shutil.copy2(R/'baseline'/(NAME+'.'+suffix),target)
if a.trace:
 f=out/(NAME+'.cpp');s=f.read_text();s='#include <iostream>\n#include <cstdlib>\n'+s
 s=s.replace('    score.cycles = pipelineCycles(ubBufferNum_);','''    score.cycles = pipelineCycles(ubBufferNum_);
    if (!minimumAivWork && std::getenv("MX_SCORE_TRACE")) {
        std::cerr << "SCORE " << runInfo_.baseM << ',' << runInfo_.baseN << ',' << runInfo_.baseK << ',' << kL1
          << " cube=" << cube << " aicFeed=" << aicFeed << " aiv=" << aiv << " memory=" << memory
          << " aicRead=" << aicRead << " depth=" << depthBound(ubBufferNum_, model_.hbmBytesPerCycle)
          << " boundary=" << aicBoundary << " fill=" << fillDrain << " score=" << score.cycles << '\\n';
    }''');f.write_text(s)
header=out/(NAME+'.h')
header.write_text(header.read_text().replace('../../../op_kernel/',str(NN/'matmul/quant_batch_matmul_v4/op_kernel')+'/'))
shutil.copy2(OLD/'probe.cpp',out/'probe.cpp')
commands=[]
for i,item in enumerate(json.loads((OLD/'compile_commands.json').read_text())):
 cmd=[]
 for value in item['argv']:
  value=value.replace(str(OLD/'source')+'/'+REL,str(out)).replace(str(OLD/'source'),str(NN)).replace(str(OLD),str(out))
  cmd.append(value)
 cmd.insert(1,'-I'+str(NN/REL))
 commands.append(dict(argv=cmd,cwd=str(NN)))
 with (out/f'compile_{i}.log').open('w') as f:subprocess.run(cmd,cwd=NN,stdout=f,stderr=subprocess.STDOUT,check=True)
(out/'compile_commands.json').write_text(json.dumps(commands,indent=2)+'\n')
print(out/'probe')
