# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
"""Reject stale build inputs and distinguish missing runtime selection evidence."""
import json
import re
import subprocess
from pathlib import Path

from nvfp4_checker import require, sha256


class ProvenanceUnavailable(AssertionError):
    """The test ran, but its implementation origin cannot be established."""


def validate_graph_build(evidence_path, binary, repo, work):
    require(evidence_path, 'Graph UT requires --graph-build-evidence')
    evidence = json.loads(Path(evidence_path).read_text())
    require(evidence['build_exit_code'] == 0, 'Graph UT build failed')
    require(evidence['command'] and evidence['cwd'], 'Graph UT build command/cwd missing')
    log = Path(evidence['build_log']).resolve()
    require(log.is_relative_to(work) and sha256(log) == evidence['build_log_sha256'],
            'Graph UT build log mismatch')
    operator = repo / 'quant/dynamic_mx_quant'
    required = set()
    for name in ('op_host', 'op_graph', 'tests/ut/op_host'):
        required.update(str(path.relative_to(repo)) for path in (operator / name).rglob('*')
                        if path.is_file() and path.suffix in ('.cpp', '.h', '.json', '.txt'))
    require(required and required <= evidence['sources'].keys(), 'Graph UT source coverage incomplete')
    for path, digest in evidence['sources'].items():
        source = (repo / path).resolve()
        require(source.is_relative_to(repo) and sha256(source) == digest,
                'Graph UT source changed: ' + path)
    binary = Path(binary).resolve()
    require(binary.is_relative_to(work), 'Graph UT binary must be inside WORK_DIR')
    require(evidence['artifacts'].get(str(binary)) == sha256(binary), 'Graph UT binary mismatch')
    for path, digest in evidence['artifacts'].items():
        artifact = Path(path).resolve()
        require(artifact.is_relative_to(work) and sha256(artifact) == digest,
                'Graph UT artifact mismatch: ' + path)
    return {'build_evidence_sha256': sha256(evidence_path), 'binary_sha256': sha256(binary)}


def validate_loaded_host(loaded, artifacts, launched):
    """Require observed tiling libraries to belong to the verified installation."""
    expected = {str(Path(path).resolve()): digest for path, digest in artifacts.items()
                if '/op_tiling/' in path and '.so' in Path(path).name}
    observed = {str(Path(path).resolve()) for path in loaded
                if '/op_tiling/' in path or 'liboptiling' in Path(path).name}
    # Early parameter rejection may legitimately happen before tiling is loaded.
    if launched:
        require(expected and expected.keys() <= observed, 'Current tiling library absent from process maps')
    for path in observed:
        require(path in expected and sha256(path) == expected[path],
                'Unverified tiling library loaded: ' + path)
    return sorted(observed)


def require_kernel_selection(directory=None, artifacts=None, batch_index=None):
    """Bind runtime StreamLaunchKernelV2 name to the selected, hashed ELF.

    Process maps alone are insufficient. The per-call NNOP workspace log names
    the selected binary; runtime launch logs name its actual template entry.
    """
    if directory is None or artifacts is None:
        raise ProvenanceUnavailable('Actual kernel selection is unverified; runtime trace required')
    log = Path(directory) / 'device.log'
    text = log.read_text()
    paths = re.findall(r'Op\[DynamicMxQuant\].*?bin path is (\S+\.o)', text)
    launches = re.findall(r'StreamLaunchKernelV2:.*?kernel_name=(DynamicMxQuant_[a-zA-Z0-9_]+)', text)
    require(launches, 'Missing per-invocation runtime kernel launch trace')
    if not paths:
        # Cached executors skip workspace/ELF loading logs. Resolve their actual
        # launched symbol to an earlier selected ELF in this same process.
        require('match args cache successfully' in text, 'Selected ELF trace absent without a cache hit')
        require(batch_index, 'Cached launch lacks same-process selection evidence')
        paths = [batch_index[name.rsplit('_', 1)[0]]['path'] for name in launches
                 if name.rsplit('_', 1)[0] in batch_index]
    require(paths, 'Actual kernel selection is unverified for cached launch')
    selected = sorted({str(Path(p).resolve()) for p in paths})
    for path in selected:
        require(path in artifacts and sha256(path) == artifacts[path], 'Unverified selected kernel: ' + path)
    for name in launches:
        matches = [p for p in selected if name.startswith(Path(p).stem + '_')]
        require(len(matches) == 1, 'Runtime launched a kernel outside selected build: ' + name)
        info_path = str(Path(matches[0]).with_suffix('.json'))
        require(info_path in artifacts and sha256(info_path) == artifacts[info_path], 'Kernel metadata mismatch')
        info = json.loads(Path(info_path).read_text())
        require(name in {k['kernelName'] for k in info['kernelList']}, 'Launched template absent from ELF metadata')
    return {'kernel_selection_verified': True, 'selected_kernel_paths': selected,
            'launched_kernel_names': launches, 'runtime_trace_sha256': sha256(log)}


def validate_graph_dependencies(binary, evidence_path, directory):
    evidence = json.loads(Path(evidence_path).read_text())
    expected = evidence.get('dependencies')
    require(expected, 'Graph UT dependency manifest missing')
    result = subprocess.run(['ldd', str(binary)], capture_output=True, text=True, check=False)
    (Path(directory) / 'graph-dependencies.log').write_text(result.stdout + result.stderr)
    require(result.returncode == 0 and 'not found' not in result.stdout, 'Graph UT has missing shared dependencies')
    observed = {str(Path(line.split('=>')[1].split()[0]).resolve()) for line in result.stdout.splitlines()
                if '=>' in line and line.split('=>')[1].strip().startswith('/')}
    require(observed == set(expected), 'Graph UT dependency resolution changed')
    for path in observed:
        require(sha256(path) == expected[path], 'Graph UT dependency hash changed: ' + path)
    return expected


def index_batch_kernel_selections(output):
    """Index real selections, with pid identity, never infer from installed files."""
    index = {}
    pids = set()
    for log in Path(output).glob('*/device.log'):
        text = log.read_text()
        pids.update(re.findall(r'OP\((\d+),nvfp4_acl_runne', text))
        for path in re.findall(r'Op\[DynamicMxQuant\].*?bin path is (\S+\.o)', text):
            stem = Path(path).stem
            require(stem not in index or index[stem]['path'] == path, 'Conflicting kernel selections')
            index[stem] = {'path': path, 'trace': str(log), 'trace_sha256': sha256(log)}
    require(len(pids) == 1, 'Batch kernel evidence must come from one observed process')
    return index
