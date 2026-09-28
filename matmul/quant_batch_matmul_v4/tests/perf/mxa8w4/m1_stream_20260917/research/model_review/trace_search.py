import json,subprocess,os,re
from pathlib import Path
D=Path(__file__).resolve().parent;O=D/'diagnostic';p=O/'source/matmul/quant_batch_matmul_v4/op_host/op_tiling/arch35/quant_batch_matmul_v4_weight_quant_mx_swat_tiling_solver.cpp'
s=p.read_text();needle='        fourUbScore->cycles = pipelineCycles(L1_FOUR_BUFFER);'
line=next(x for x in s.splitlines() if 'std::fprintf(stderr' in x)
line4=line.replace('l1BufferNum_,ubBufferNum_','l1BufferNum_,L1_FOUR_BUFFER').replace('depthBound(ubBufferNum_,','depthBound(L1_FOUR_BUFFER,').replace('stageTransition,score.cycles','stageTransition,fourUbScore->cycles')
s=s.replace(needle,needle+'\n        if (singleRowStream) {\n'+line4+'\n        }');p.write_text(s)
for i,row in enumerate(json.loads((O/'compile_commands.json').read_text())):
 r=subprocess.run(row['argv'],capture_output=True);(O/f'compile{i}.log').write_bytes(r.stdout+r.stderr);assert r.returncode==0,r.stderr[-1000:]
e=os.environ.copy();e.update(PROBE_L2_BYTES_PER_CYCLE='3200',PROBE_CORE_FREQ_GHZ='1.65',PROBE_VECTOR_FREQ_GHZ='1.65',PROBE_HBM_BYTES_PER_CYCLE='992')
(D/'main_auto.tsv').write_text('MAIN01 1 7168 36864 bf16 1 0 auto 0 0 0 0 0 0 0\n')
r=subprocess.run([str(O/'probe'),'32','253952','524288','65536','65536','262144','134217728',str(D/'main_auto.tsv')],env=e,capture_output=True);assert r.returncode==0;(O/'PR32_auto_trace.log').write_bytes(r.stderr);(O/'PR32_auto_trace.jsonl').write_bytes(r.stdout)
best={}
for line in r.stderr.decode().splitlines():
 if not line.startswith('N='):continue
 data={k:float(v) for k,v in re.findall(r'(\w+)=([\d.]+)',line)}
 n=int(data['N'])
 if n not in best or data['score']<best[n]['score']:best[n]=data
rows=sorted(best.values(),key=lambda x:x['score']);(D/'candidate_ranking.json').write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps(rows[:8],indent=2))
