"""Resume complete, verified batches; retry only device startup failures before any case."""
import argparse, json, math, re, shutil, statistics, subprocess, textwrap
from pathlib import Path
exp=Path('/home/sunduiyang/mxa8w4-dt');root=exp/'full'
suite=Path('/home/sunduiyang/ops-nn/matmul/quant_batch_matmul_v4/tests/perf/mxa8w4/v4')
jobs=json.loads((root/'jobs.json').read_text());batches=json.loads((suite/'batches.json').read_text())
measurements={};reference=root/'cmct_outputs'
def save(): (root/'jobs.json').write_text(json.dumps(jobs,indent=2))
def preserve_failure(job):
 label=job['label'];log=root/(label+'.log');text=log.read_text()
 assert '507033' in text and not (root/(label+'.json')).exists(), 'Only initialization-before-any-case retries are supported'
 attempts=job.setdefault('failed_attempts',[]);dest=exp/'logs'/f"startup_failure_{label}_{len(attempts)}";dest.mkdir(exist_ok=False)
 shutil.copy2(log,dest)
 match=re.search(r'PID:\s*(\d+)',text)
 if match:
  pid=match.group(1)
  for directory,pattern in [('plog',f'plog-{pid}_*.log'),('device-0',f'device-{pid}_*.log')]:
   for f in (Path('/home/sunduiyang/ascend/log/run')/directory).glob(pattern):shutil.copy2(f,dest)
 incident=dict(suite='full',job=label,error='507033 / E39007 TsdOpen startup timeout',before_any_case=True,logs=str(dest),action='Retry unstarted process; retained all completed measurements')
 attempts.append(incident);save()
 manifest=exp/'manifest.json';m=json.loads(manifest.read_text());m.setdefault('startup_incidents',[]).append(incident);manifest.write_text(json.dumps(m,indent=2))
for batch_index,tags in enumerate(batches):
 for version,trial in [('cmct',0),('candidate',0),('cmct',1)]:
  label=f'batch_{batch_index:02d}_{version}_{trial}';output=root/(label+'.json');package=exp/'packages'/('v4' if version=='candidate' else 'cmct')/'vendors/custom_nn'
  command=['bash',str(suite/'run_python.sh'),str(package),str(suite/'batch_bench.py'),'--version',version,'--package',str(package),'--cases',*tags,'--output',str(output),'--device','0']
  command+=['--save-outputs' if version=='cmct' and trial==0 else '--reference',str(reference)]
  found=[j for j in jobs if j['label']==label];assert len(found)<=1
  if found:
   job=found[0];assert job['command']==command
  else:
   job=dict(label=label,command=command,completed=False);jobs.append(job);save()
  if not job['completed']:
   assert not output.exists(), 'Partial results require manual diagnosis, not automatic rerun'
   logpath=root/(label+'.log')
   if logpath.exists():preserve_failure(job)
   for attempt in range(2):
    print('START',label,'attempt',len(job.get('failed_attempts',[]))+1,flush=True)
    with logpath.open('w') as log:result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode==0:break
    if attempt==1:raise RuntimeError(f'{label} repeated failure; inspect {logpath}')
    preserve_failure(job)
   raw=json.loads(output.read_text());assert raw['completed'] and raw['all_pass'];job['completed']=True;save();print('DONE',label,flush=True)
  raw=json.loads(output.read_text());assert raw['completed'] and raw['all_pass']
  assert [r['tag'] for r in raw['cases']]==tags
  for row in raw['cases']:measurements[(row['tag'],version,trial)]=row['timing']['summary']['mean_us']
args=argparse.Namespace(rounds=1,suite='full',output=root)
runner=(suite/'run_validation.py').read_text();code=runner[runner.index('    rows = []\n'):runner.index('\n\n\nif __name__')];exec(textwrap.dedent(code))
