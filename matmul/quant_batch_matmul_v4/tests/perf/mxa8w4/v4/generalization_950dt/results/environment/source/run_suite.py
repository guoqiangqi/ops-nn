#!/usr/bin/env python3
"""Serialized, resumable CMCT/v4/CMCT suite. Never retry partial measurements."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--cases', type=Path, required=True)
    p.add_argument('--cmct', type=Path, required=True)
    p.add_argument('--v4', type=Path, required=True)
    a = p.parse_args()
    cases = json.loads(a.cases.read_text())
    groups = list(dict.fromkeys(c['group'] for c in cases))
    case_hash = digest(a.cases)
    state_path = a.work/'state.json'
    if state_path.exists():
        state = json.loads(state_path.read_text())
        assert state['cases_sha256'] == case_hash
    else:
        state = dict(cases_sha256=case_hash, started=time.time(), jobs=[], cleaned_references=[])
    def save():
        state_path.write_text(json.dumps(state, indent=2)+'\n')
    (a.work/'results').mkdir(exist_ok=True)
    (a.work/'logs').mkdir(exist_ok=True)
    save()
    for group in groups:
        selected = [c for c in cases if c['group'] == group]
        reference = a.work/'references'/group
        for version, package in [('cmct_before',a.cmct),('v4',a.v4),('cmct_after',a.cmct)]:
            output = a.work/'results'/f'{group}.{version}.json'
            if output.exists():
                data = json.loads(output.read_text())
                assert data['completed'] and data['all_pass'], f'Partial or failed report requires diagnosis: {output}'
                assert data['cases_sha256'] == case_hash
                assert [c['tag'] for c in data['cases']] == [c['tag'] for c in selected]
                assert data['runner_sha256'] == digest(HERE/'batch_runner.py')
                continue
            assert group not in state['cleaned_references']
            assert shutil.disk_usage(a.work).free > 6*1024**3, 'Less than 6 GiB free; inspect disk usage.'
            cmd = ['bash',str(HERE.parent/'run_python.sh'),str(package),str(HERE/'batch_runner.py'),
                   '--cases',str(a.cases),'--group',group,'--version',version,'--package',str(package),
                   '--reference',str(reference),'--output',str(output)]
            if version == 'cmct_before': cmd.append('--save-reference')
            for attempt in range(1,4):
                log = a.work/'logs'/f'{group}.{version}.attempt{attempt}.log'
                assert not log.exists(), f'Preserve prior attempts: {log}'
                job = dict(group=group,version=version,attempt=attempt,started=time.time(),log=str(log),command=cmd)
                state['jobs'].append(job);save()
                print(json.dumps(dict(stage='start',**job)),flush=True)
                with log.open('w') as f:
                    result = subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
                job.update(ended=time.time(),returncode=result.returncode);save()
                if result.returncode == 0:
                    data=json.loads(output.read_text())
                    assert data['completed'] and data['all_pass'] and len(data['cases'])==300
                    print(json.dumps(dict(stage='complete',group=group,version=version,seconds=job['ended']-job['started'])),flush=True)
                    break
                text=log.read_text()
                if output.exists() or not ('507033' in text and ('TsdOpen' in text or 'E39007' in text)):
                    raise RuntimeError(f'Failed; no automatic retry of partial measurements: {log}')
                print(json.dumps(dict(stage='retry_startup_only',group=group,version=version,attempt=attempt)),flush=True)
            else: raise RuntimeError(f'Startup failed three times: {group} {version}')
        reports=[json.loads((a.work/'results'/f'{group}.{v}.json').read_text()) for v in ['cmct_before','v4','cmct_after']]
        for rows in zip(*(r['cases'] for r in reports)):
            assert len({r['tag'] for r in rows})==1 and len({r['input_sha256'] for r in rows})==1
            assert all(r['pass_check'] for r in rows)
            assert all(r['reference_accuracy']['pass_check'] for r in rows[1:])
        assert reports[0]['library_sha256']==reports[2]['library_sha256']!=reports[1]['library_sha256']
        if group not in state['cleaned_references']:
            # Only this experiment's reproducible, already-compared output arrays are removed.
            for path in reference.glob('*.npy'): path.unlink()
            state['cleaned_references'].append(group);save()
    state.update(completed=True,ended=time.time());save()
    print('SUITE COMPLETE',flush=True)

if __name__=='__main__': main()
