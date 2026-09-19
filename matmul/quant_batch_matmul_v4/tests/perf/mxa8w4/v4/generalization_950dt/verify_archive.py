#!/usr/bin/env python3
"""Verify the archived experiment and reproduce all statistics without an NPU."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from generate_cases import generate

HERE=Path(__file__).resolve().parent
ROOT=HERE/'results'

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    artifacts=json.loads((ROOT/'artifacts.json').read_text())
    for item in artifacts:
        path=ROOT/item['path']
        assert path.is_file() and path.stat().st_size==item['size'] and sha(path)==item['sha256'],path
    rows,coverage=generate()
    assert json.loads((ROOT/'cases/cases2400.json').read_text())==rows
    recorded=json.loads((ROOT/'cases/coverage.json').read_text())
    assert all(recorded[k]==v for k,v in coverage.items())
    assert recorded['cases_sha256']==sha(ROOT/'cases/cases2400.json')
    state=json.loads((ROOT/'state.json').read_text())
    assert state['completed'] and len(state['cleaned_references'])==8
    successes=[j for j in state['jobs'] if j['returncode']==0]
    assert len(successes)==24
    with tempfile.TemporaryDirectory(prefix='mxa8w4_verify_') as folder:
        out=Path(folder)
        subprocess.run([sys.executable,str(HERE/'analyze.py'),'--work',str(ROOT),
            '--cases',str(ROOT/'cases/cases2400.json'),'--output',str(out)],check=True)
        for path in out.iterdir():
            assert path.read_bytes()==(ROOT/'analysis'/path.name).read_bytes(),path.name
    summary=json.loads((ROOT/'analysis/summary.json').read_text())
    assert summary['runner_sha256']==sha(HERE/'batch_runner.py')
    helper_sha=sha(HERE.parent.parent/'bench.py')
    for path in (ROOT/'results').glob('*.json'):
        report=json.loads(path.read_text())
        assert report['metadata']['script_sha256']==helper_sha
    manifest=json.loads((ROOT/'environment/manifest.json').read_text())
    expected={k:v['sha256'] for k,v in manifest['host_libraries'].items() if k in summary['library_sha256_by_version']['v4']}
    assert summary['library_sha256_by_version']['v4']==expected
    print(f'PASS: {len(artifacts)} artifact hashes, 2400 generated cases, 24 successful reports, {summary["raw_tasks"]} raw device Tasks')

if __name__=='__main__':main()
