"""Build the repository tiling UT against the measured candidate solver object."""
import json,subprocess
from pathlib import Path
R=Path(__file__).parent;NN=Path('/home/s00940320/ops-nn');G=NN/'third_party/lib_cache/gtest'
source=NN/'matmul/quant_batch_matmul_v4/tests/ut/op_host/test_quant_batch_matmul_v4_weight_quant_mx_swat_tiling.cpp'
cmd=json.loads((R/'single_row_service/compile_commands.json').read_text())[1]['argv']
cmd=[str(source) if x==str(R/'single_row_service/probe.cpp') else str(R/'tiling_ut') if x==str(R/'single_row_service/probe') else x for x in cmd]
cmd[1:1]=['-I'+str(G/'include')]
cmd+=['-L'+str(G/'lib'),'-lgtest_main','-lgtest','-pthread','-lplatform']
(R/'ut_command.json').write_text(json.dumps(cmd,indent=2)+'\n')
with (R/'ut_build.log').open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
with (R/'ut.log').open('w') as f:res=subprocess.run([str(R/'tiling_ut')],stdout=f,stderr=subprocess.STDOUT)
print('UT return code',res.returncode);raise SystemExit(res.returncode)
