import argparse,json,statistics,subprocess
from pathlib import Path
root=Path('/home/sunduiyang/mxa8w4-dt/focus');jobs=json.loads((root/'jobs.json').read_text())
assert len(jobs)==7 and all(x['completed'] for x in jobs[:-1]) and not jobs[-1]['completed']
job=jobs[-1];assert not (root/(job['label']+'.json')).exists()
job['failed_attempts']=[{'stage':'torch.npu.set_device before any test input or Task','error':'507033 / E39007 TsdOpen device subprocess startup timeout','log':'../../logs/startup_failure_216299/batch_00_cmct_3.log'}]
(root/'jobs.json').write_text(json.dumps(jobs,indent=2))
with (root/(job['label']+'.log')).open('w') as log:subprocess.run(job['command'],stdout=log,stderr=subprocess.STDOUT,check=True)
x=json.loads((root/(job['label']+'.json')).read_text());assert x['completed'] and x['all_pass'];job['completed']=True
(root/'jobs.json').write_text(json.dumps(jobs,indent=2))
# Use the unmodified runner's summary computation for the completed measurements.
measurements={}
for job in jobs:
 _,batch,version,trial=job['label'].split('_');x=json.loads((root/(job['label']+'.json')).read_text())
 for row in x['cases']:measurements[(row['tag'],version,int(trial))]=row['timing']['summary']['mean_us']
args=argparse.Namespace(rounds=3,suite='focus',output=root)
batches=[['MAIN01','MAIN16','MAIN64','DT01','DT02','DT03','DT04']]
runner=Path('/home/sunduiyang/ops-nn/matmul/quant_batch_matmul_v4/tests/perf/mxa8w4/v4/run_validation.py').read_text()
import textwrap,math
code=runner[runner.index('    rows = []\n'):runner.index('\n\n\nif __name__')]
exec(textwrap.dedent(code))
