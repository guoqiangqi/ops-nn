#!/usr/bin/env python3
"""Read-only progress snapshot; does not initialize an NPU."""
import argparse
import json
from pathlib import Path
import time

p=argparse.ArgumentParser();p.add_argument('work',type=Path);p.add_argument('--compact',action='store_true');a=p.parse_args()
s=json.loads((a.work/'state.json').read_text())
done=0;timed=0;prepared=0;active=[]
for f in sorted((a.work/'results').glob('*.json')):
    try: d=json.loads(f.read_text())
    except json.JSONDecodeError:continue  # A running process may be writing the report.
    count=sum('timing' in r for r in d['cases'])
    done+=bool(d['completed']);timed+=count;prepared+=len(d['cases'])
    if not d['completed']:active.append(dict(job=f.stem,prepared=len(d['cases']),timed=count,error=d.get('error')))
snapshot=dict(elapsed_minutes=round((time.time()-s['started'])/60,1),completed_versions=done,
    completed_groups=len(s['cleaned_references']),timed_case_executions=timed,total_case_executions=7200,
    active=active,completed=s.get('completed',False))
if not a.compact:snapshot['last_job']=s['jobs'][-1] if s['jobs'] else None
print(json.dumps(snapshot,indent=None if a.compact else 2))
