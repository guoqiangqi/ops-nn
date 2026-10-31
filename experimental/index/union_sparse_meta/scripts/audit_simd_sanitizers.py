"""Require active sanitizer launches and independent full-output verification."""
import argparse
import json
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('directory',type=Path)
p.add_argument('--expected',type=int,required=True)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
records=[]
for folder in sorted(a.directory.glob('*_*')):
    if not folder.is_dir():
        continue
    logs={name:(folder/name).read_text(errors='replace') if (folder/name).exists() else ''
          for name in ('run.log','sanitizer.log')}
    combined='\n'.join(logs.values())
    code=(folder/'exit_code.txt').read_text().strip() if (folder/'exit_code.txt').exists() else None
    parsed=[]
    for line in logs['run.log'].splitlines():
        try: parsed.append(json.loads(line))
        except json.JSONDecodeError: pass
    provenance=[v['provenance'] for v in parsed if isinstance(v,dict) and 'provenance' in v]
    verified=[v for v in parsed if isinstance(v,dict) and v.get('precision') is True]
    ignored=any(s in combined.lower() for s in ('no active sanitizer','temporarily ignored','sanitizer is ignored'))
    errors=[line for line in combined.splitlines()
            if 'ERROR:' in line or '[ERROR]' in line or 'Traceback (' in line or 'AssertionError' in line]
    active=logs['sanitizer.log'].count('Start ')
    clean=logs['sanitizer.log'].count('No error detected')
    passed=code=='0' and active>=3 and clean==active and not ignored and not errors and bool(provenance) and bool(verified)
    records.append(dict(case=folder.name,passed=passed,exit_code=code,active_launches=active,
        clean_launches=clean,ignored=ignored,errors=errors,provenance=provenance,
        verified_specs=[v['spec'] for v in verified]))
report=dict(passed=len(records)==a.expected and all(v['passed'] for v in records),
    expected=a.expected,actual=len(records),log_level='error',records=records)
a.out.parent.mkdir(parents=True,exist_ok=True)
a.out.write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k!='records'}))
assert report['passed'],[v['case'] for v in records if not v['passed']]
