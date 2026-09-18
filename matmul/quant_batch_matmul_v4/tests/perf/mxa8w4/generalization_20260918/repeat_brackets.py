#!/usr/bin/env python3
"""Repeat complete original resident batches; keep repeats separate from primary results."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import time


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batches', nargs='+', required=True)
    parser.add_argument('--rounds', type=int, default=2)
    args = parser.parse_args()
    assert (args.source / 'complete.json').is_file(), 'Finish the primary run first'
    config = json.loads((args.source / 'config.json').read_text())
    original_jobs = json.loads((args.source / 'jobs.json').read_text())
    leaves = {r['key']: r for r in json.loads((args.source / 'leaves.json').read_text())}
    assert all(name in leaves for name in args.batches)
    assert len(args.batches) == len(set(args.batches)) and args.rounds > 0
    lock = open(f"/tmp/mxa8w4_generalization_device_{config['device']}.lock", 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    for repeat in range(args.rounds):
        destination = args.output / f'round{repeat:02d}'
        destination.mkdir()
        replay_config = dict(config, replay_source=str(args.source.resolve()),
                             groups=sorted({leaves[name]['group'] for name in args.batches}))
        write(destination / 'config.json', replay_config)
        schedule = [{k: leaves[name][k] for k in ('key', 'group', 'tags')} for name in args.batches]
        write(destination / 'schedule.json', schedule)
        jobs, completed = [], []
        for batch in schedule:
            folder = destination / batch['key']
            folder.mkdir()
            reports = {}
            for version, trial in config['sequence']:
                label = f'{version}_{trial}'
                source_job = next(j for j in original_jobs if j['batch'] == batch['key'] and j['label'] == label)
                command = list(source_job['command'])
                path = folder / f'{label}.json'
                command[command.index('--output') + 1] = str(path)
                command[command.index('--reference') + 1] = str(folder / 'references')
                job = dict(batch=batch['key'], label=label, command=command,
                           output=str(path), started=time.time(), completed=False)
                jobs.append(job)
                write(destination / 'jobs.json', jobs)
                print('START', repeat, batch['key'], label, flush=True)
                with (folder / f'{label}.log').open('w') as stream:
                    result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=1200)
                report = json.loads(path.read_text()) if path.exists() else {}
                job.update(returncode=result.returncode, finished=time.time(), completed=report.get('completed', False))
                write(destination / 'jobs.json', jobs)
                assert job['completed'] and result.returncode == 0, path
                reports[label] = str(path)
                print('DONE', repeat, batch['key'], label, flush=True)
            completed.append(dict(batch, reports=reports, runtime_failures=[]))
            write(destination / 'leaves.json', completed)
        write(destination / 'complete.json', dict(completed=True,
            cases=sum(len(r['tags']) for r in completed), groups=replay_config['groups'],
            leaf_batches=len(completed), runtime_failure_cases=0))
    print('REPEATS_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
