import json,subprocess,shutil,difflib
from pathlib import Path
D=Path(__file__).resolve().parent;S=D/'streaming';O=D/'halfstage';rel=Path('source/matmul/quant_batch_matmul_v4/op_host/op_tiling/arch35/quant_batch_matmul_v4_weight_quant_mx_swat_tiling_solver.cpp')
O.mkdir(exist_ok=True);shutil.copytree(S/'source',O/'source',dirs_exist_ok=True);shutil.copyfile(S/'probe.cpp',O/'probe.cpp');s=(S/rel).read_text()
a='''                const uint64_t cachedK = FloorAlign((platform_.l2Size / NUM_TWO) / packedBytesPerK,
                                                    info.tileShapeKL1);'''
b='''                const uint64_t budgetK = (platform_.l2Size / NUM_TWO) / packedBytesPerK;
                uint64_t cachedK = FloorAlign(budgetK, info.tileShapeKL1);
                // NZ's two AIVs copy [stage, stage+kUB) and [stage+kUB, stage+KL).
                // A policy boundary may also sit between those DMA requests.
                // Do not simply align to kUB: for odd K64 stage counts the
                // second slice is shorter, so multiples of kUB can cut a DMA.
                if (shape_.m == 1UL && !InputsFitL2() && info.kBubSize < info.tileShapeKL1 &&
                    info.kBubSize % K_ALIGN_SIZE_MX_BLOCK == 0UL && budgetK - cachedK >= info.kBubSize) {
                    cachedK += info.kBubSize;
                }'''
assert s.count(a)==1;s=s.replace(a,b);(O/rel).write_text(s)
commands=[]
for i,row in enumerate(json.loads((S/'compile_commands.json').read_text())):
 cmd=[x.replace(str(S),str(O)) for x in row['argv']];commands.append({'argv':cmd});p=subprocess.run(cmd,capture_output=True);(O/f'compile{i}.log').write_bytes(p.stdout+p.stderr);assert p.returncode==0,p.stderr[-2000:]
(O/'compile_commands.json').write_text(json.dumps(commands,indent=2))
(D/'halfstage_only.patch').write_text(''.join(difflib.unified_diff((S/rel).read_text().splitlines(True),s.splitlines(True),fromfile='a/'+str(rel)[7:],tofile='b/'+str(rel)[7:])))
s=(D/'run.py').read_text().replace("'candidate'","'halfstage'").replace("'summary.json'","'halfstage_summary.json'").replace("'_nonm1_","'_halfstage_nonm1_");(D/'run_halfstage.py').write_text(s)
print('compiled halfstage',flush=True)
