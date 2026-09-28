from pathlib import Path
import json
import subprocess

ROOT=Path(__file__).resolve().parent
SCRIPT=Path('/home/s00940320/ops-nn/matmul/quant_batch_matmul_v4/tests/perf/mxa8w4/generalization_20260918')
PACKAGES={
 'cmct':'/home/s00940320/mxa8w4_round2_20260914/packages/revert_rebuilt',
 'v4':'/home/s00940320/mxa8w4_search_fix_20260917/packages/r7',
 'candidate':'/home/s00940320/mxa8w4_m1_opt_20260917/package',
}
out=ROOT/'pilot';out.mkdir(exist_ok=False)
tags=json.loads((ROOT/'pilot_tags.json').read_text())
for version,package in PACKAGES.items():
 cmd=['bash',str(SCRIPT/'run_python.sh'),package,str(SCRIPT/'batch_bench.py'),
      '--version',version,'--package',package,'--output',str(out/(version+'.json')),
      '--reference',str(out/'references'),'--warmup','3','--iterations','5','--repeats','2',
      '--check-cols','0','--cases',*tags]
 if version=='cmct':cmd+=['--save-reference']
 print('START',version,flush=True)
 with (out/(version+'.log')).open('w') as log:
  result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
 report=json.loads((out/(version+'.json')).read_text())
 print('DONE',version,result.returncode,'completed',report['completed'],'all_pass',report['all_pass'],flush=True)
 if result.returncode:break
