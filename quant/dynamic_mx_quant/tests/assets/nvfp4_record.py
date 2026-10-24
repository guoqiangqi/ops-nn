#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
"""Record immutable versions before launching a test process, including failures."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

OPERATOR = Path(__file__).resolve().parents[2]
ENTRY = OPERATOR / 'tests/st/arch35/run_nvfp4_st.py'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot(roots):
    paths = set()
    for root in roots:
        root = Path(root).resolve()
        candidates = root.rglob('*') if root.is_dir() else [root]
        for path in candidates:
            if path.is_file() and not {'.git', '__pycache__', '.pytest_cache'} & set(path.parts):
                paths.add(path)
    return {str(path): sha256(path) for path in sorted(paths)}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record-dir', type=Path)
    parser.add_argument('--extra-path', action='append', default=[])
    parser.add_argument('--command', nargs=argparse.REMAINDER)
    parser.add_argument('--st', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    work = Path(os.environ['WORK_DIR']).resolve()
    extra = [Path(path) for path in args.extra_path]
    if args.st is not None:
        options = argparse.ArgumentParser(add_help=False)
        options.add_argument('--output', type=Path, required=True)
        options.add_argument('--manifest', default=str(ENTRY.parent / 'nvfp4_cases.json'))
        options.add_argument('--framework', choices=['raw', 'ttk'], default='raw')
        options.add_argument('--extra-manifest', action='append', default=[])
        for name in ('asset-root', 'block-evidence', 'build-evidence', 'graph-build-evidence',
                     'runner', 'graph-runner', 'opapi', 'tiling-evidence'):
            options.add_argument('--' + name)
        selected, _ = options.parse_known_args(args.st)
        output = selected.output.resolve()
        if not output.is_relative_to(work) or output == work or output.exists():
            parser.error('ST output must be a new directory inside WORK_DIR')
        record_dir = output.with_name(output.name + '.execution')
        command = [sys.executable, '-B', str(ENTRY), *args.st]
        for key, value in vars(selected).items():
            if key not in ('output', 'framework') and value:
                extra.extend(Path(path) for path in (value if isinstance(value, list) else [value]))
        if selected.framework == 'ttk':
            for name in ('ttk', 'en_dtypes', 'numpy', 'ml_dtypes'):
                spec = importlib.util.find_spec(name)
                if spec is None or spec.origin is None:
                    parser.error('TTK dependency unavailable: ' + name)
                extra.append(Path(spec.origin).parent)
    else:
        if not args.command or args.record_dir is None:
            parser.error('Specify --st ARGS or --record-dir DIR --command ARGV')
        record_dir = args.record_dir.resolve()
        command = args.command
        output = None
    if not record_dir.is_relative_to(work) or record_dir == work:
        parser.error('Record directory must be inside WORK_DIR')
    roots = [OPERATOR, work / '运行环境.sh', *extra]
    for path in roots:
        if not path.exists():
            parser.error('Version input is missing: ' + str(path))
    record_dir.mkdir(parents=True, exist_ok=False)
    versions = {}
    for package in ('numpy', 'ml-dtypes', 'en-dtypes', 'pytest'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    before = snapshot(roots)
    start = {'started_utc': timestamp(), 'argv': command, 'cwd': os.getcwd(),
             'python': sys.executable, 'python_version': sys.version,
             'packages': versions, 'files': before,
             'environment': {key: os.environ.get(key) for key in
                             ('WORK_DIR', 'PYTHONPATH', 'ASCEND_HOME_PATH', 'ASCEND_CUSTOM_OPP_PATH',
                              'TMPDIR', 'XDG_CACHE_HOME', 'ASCEND_PROCESS_LOG_PATH')}}
    start_path = record_dir / 'start.json'
    write_json(start_path, start)
    env = dict(os.environ, NVFP4_EXECUTION_START=str(start_path))
    child_code = 1
    log = record_dir / 'command.log'
    with log.open('w') as stream:
        stream.write(json.dumps({'argv': command, 'cwd': os.getcwd()}) + '\n')
        stream.flush()
        try:
            child_code = subprocess.run(command, env=env, stdout=stream,
                                        stderr=subprocess.STDOUT, check=False).returncode
        except OSError as error:
            stream.write(str(error) + '\n')
        stream.write(f'\nexit_code={child_code}\n')
    after = snapshot(roots)
    unchanged = before == after
    exit_code = child_code if child_code else (0 if unchanged else 1)
    finish = {'finished_utc': timestamp(), 'start_sha256': sha256(start_path),
              'log_sha256': sha256(log), 'child_exit_code': child_code,
              'exit_code': exit_code, 'versions_unchanged': unchanged, 'files_after': after}
    if output and output.exists():
        finish['outputs'] = snapshot([output])
    write_json(record_dir / 'finish.json', finish)
    print(json.dumps({'record': str(record_dir), 'exit_code': exit_code,
                      'versions_unchanged': unchanged}))
    return exit_code


if __name__ == '__main__':
    sys.exit(main())
