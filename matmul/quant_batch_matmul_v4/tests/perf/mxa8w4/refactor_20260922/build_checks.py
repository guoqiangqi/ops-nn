import argparse,json,shlex,subprocess
from pathlib import Path
R=Path(__file__).parent;NN=Path('/home/s00940320/ops-nn');D=NN/'matmul/quant_batch_matmul_v4/op_host/op_tiling/arch35';OLD=Path('/home/s00940320/mxa8w4_pr_recovery_20260919/single_row_service');STEM='quant_batch_matmul_v4_weight_quant_mx_swat_tiling_'
p=argparse.ArgumentParser();p.add_argument('variant',choices=['baseline','candidate']);a=p.parse_args();O=R/a.variant;O.mkdir(exist_ok=True)
cmds=[]
def run(cmd,label):
 cmds.append(dict(argv=cmd,cwd=str(NN)))
 with (O/(label+'.log')).open('w') as f:subprocess.run(cmd,cwd=NN,stdout=f,stderr=subprocess.STDOUT,check=True)
base=json.loads((OLD/'compile_commands.json').read_text())
def convert(cmd):
 return [x.replace(str(OLD),str(O)) for x in cmd]
compile_cmd=convert(base[0]['argv']);link_cmd=convert(base[1]['argv'])
# Make the baseline independent of the changing repository header.
if a.variant=='baseline':
 h=O/(STEM+'solver.h');h.write_text(h.read_text().replace('../../../op_kernel/',str(NN/'matmul/quant_batch_matmul_v4/op_kernel')+'/'))
 compile_cmd.insert(1,'-I'+str(O));link_cmd.insert(1,'-I'+str(O))
 sources=[O/(STEM+'solver.cpp')]
else:
 sources=[D/(STEM+'solver.cpp'),D/(STEM+'helper.cpp')]
objects=[]
for source in sources:
 obj=O/(source.stem+'.o');cmd=compile_cmd.copy();cmd[cmd.index('-c')+1]=str(source);cmd[cmd.index('-o')+1]=str(obj);run(cmd,source.stem);objects.append(str(obj))
probe=(OLD/'probe.cpp').read_text()
if a.variant=='candidate':
 probe=probe.replace('#undef private','#include "'+STEM+'helper.h"\n#undef private')
 probe=probe.replace('  qbmmv4_tiling::QuantBatch','  optiling::WeightQuantMxSwatTilingHelper helper(solver);\n  qbmmv4_tiling::QuantBatch',1)
 for name in ['InitDataflowModel','CalcBasicBlock','SelectResources','GetGeometryWork','GetCandidateScore','GetPipelineCommandCount','InputsFitL2']:
  probe=probe.replace('solver.'+name+'(', 'helper.'+name+'(')
 probe=probe.replace('WeightQuantMxSwatTilingSolver::Candidate','WeightQuantMxSwatTilingHelper::Candidate').replace('solver.model_','helper.model_')
 probe=probe.replace('  const auto work=helper.GetGeometryWork();','  helper.InitDataflowModel();\n  const auto work=helper.GetGeometryWork();')
(O/'probe.cpp').write_text(probe)
idx=link_cmd.index(str(O/'solver.o'));link_cmd[idx:idx+1]=objects
run(link_cmd,'probe_link')
G=NN/'third_party/lib_cache/gtest';ut=NN/'matmul/quant_batch_matmul_v4/tests/ut/op_host/test_quant_batch_matmul_v4_weight_quant_mx_swat_tiling.cpp'
if a.variant=='baseline':
 text=ut.read_text().replace('../../../op_host/op_tiling/arch35/'+STEM+'solver.h',str(O/(STEM+'solver.h'))).replace('../../../op_host/op_tiling/quant_batch_matmul_v4_compile_info.h',str(NN/'matmul/quant_batch_matmul_v4/op_host/op_tiling/quant_batch_matmul_v4_compile_info.h'))
 ut=O/'ut.cpp';ut.write_text(text)
ucmd=link_cmd.copy();ucmd[ucmd.index(str(O/'probe.cpp'))]=str(ut);ucmd[ucmd.index('-o')+1]=str(O/'tiling_ut');ucmd.insert(1,'-I'+str(G/'include'));ucmd+=['-L'+str(G/'lib'),'-lgtest_main','-lgtest','-pthread','-lplatform'];run(ucmd,'ut_build');run([str(O/'tiling_ut')],'ut')
(O/'commands.json').write_text(json.dumps(cmds,indent=2)+'\n');print(a.variant,'build/probe/UT passed',flush=True)
