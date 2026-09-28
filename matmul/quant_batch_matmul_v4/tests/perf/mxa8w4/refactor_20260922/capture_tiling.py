import json,os,re,subprocess
from pathlib import Path
R=Path(__file__).parent;P=Path('/home/s00940320/ops-nn/matmul/quant_batch_matmul_v4/tests/perf/mxa8w4/generalization_20260918');records={}
for name,pkg in [('before','/home/s00940320/mxa8w4_pr_recovery_20260919/single_row_service/package'),('refactor',str(R/'candidate/package'))]:
 env=dict(os.environ,ASCEND_GLOBAL_LOG_LEVEL='0',ASCEND_SLOG_PRINT_TO_STDOUT='1')
 with (R/(name+'_tiling.log')).open('w') as f:subprocess.run(['bash',str(P/'run_python.sh'),pkg,str(R/'log_tiling.py')],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 lines=(R/(name+'_tiling.log')).read_text(errors='replace').splitlines();records[name]=[line.split('SWAT tiling data: ',1)[1] for line in lines if 'SWAT tiling data: ' in line];print(name,records[name],flush=True)
assert records['before'] and records['before']==records['refactor'],records
(R/'device_tiling_comparison.json').write_text(json.dumps(dict(equal=True,records=records),indent=2)+'\n')
