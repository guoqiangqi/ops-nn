#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
"""Registered DynamicMxQuantV3 ST: discover, self-check, build-runner, run.

The CSV is the existing ops-test-kit contract. A local ACLNN adapter uses the
same descriptors plus frozen special-value fixtures when ttk is unavailable.
Self-check never loads ACL or produces device PASS evidence.
"""
import argparse
import ast
import collections
import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / 'assets'
REPO = HERE.parents[4]
sys.path.insert(0, str(ASSETS))
from golden import dynamic_mx_quant_golden
from nvfp4_checker import check_case, compare_outputs, read_asset, require, sha256
from nvfp4_legacy_reference import finite_legacy_reference
from nvfp4_provenance import (ProvenanceUnavailable, require_kernel_selection,
                              validate_graph_build, validate_loaded_host, validate_graph_dependencies, index_batch_kernel_selections)

DTYPES = {'F16': 1, 'BF16': 27, 'FP32': 0, 'FLOAT4_E2M1': 40,
          'FLOAT4_E1M2': 41, 'FLOAT8_E4M3FN': 36, 'FLOAT8_E5M2': 35, 'FLOAT8_E8M0': 37}
ATTRS = {'axis': 'axis', 'roundMode': 'round_mode', 'dstType': 'dst_type',
         'blocksize': 'blocksize', 'scaleAlg': 'scale_alg',
         'dstTypeMax': 'dst_type_max', 'maxLowBound': 'max_low_bound'}


def dump(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def discover(args):
    cases = []
    for path in [args.manifest, *args.extra_manifest]:
        cases.extend(json.loads(Path(path).read_text())['cases'])
    ids = [case['id'] for case in cases]
    require(len(set(ids)) == len(ids), 'Duplicate case IDs')
    if args.case:
        require(set(args.case) <= set(ids), 'Unknown case ID')
    return [case for case in cases if case['level'] in args.level.split(',')
            and (not args.case or case['id'] in args.case)]


def asset_root(args):
    if args.asset_root:
        return Path(args.asset_root).resolve()
    root = args.output / 'fixtures'
    root.mkdir()
    archives = {ASSETS / 'nvfp4_fixtures.zip'}
    for manifest in [args.manifest, *args.extra_manifest]:
        name = json.loads(Path(manifest).read_text()).get('fixture_archive')
        if name:
            path = (ASSETS / name).resolve()
            require(path.is_relative_to(ASSETS), 'Fixture archive outside test assets')
            archives.add(path)
    for path in sorted(archives):
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                require((root / name).resolve().is_relative_to(root), 'Invalid fixture archive path')
                require(not (root / name).exists(), 'Duplicate fixture asset: ' + name)
            archive.extractall(root)
    return root


def bind_csv(case):
    rows = list(csv.DictReader((HERE / 'ttk_kernel_dynamic_mx_quant_st.csv').open()))
    name = case.get('csv_source', {}).get('testcase_name', case['id'])
    matches = [row for row in rows if row['testcase_name'] == name]
    if case['status'] or case['run'] == 'INFER_ONLY':
        require(not matches, 'Invalid/graph cases must use host route, not kernel CSV')
        return 'host-validation' if case['status'] else 'infershape'
    require(len(matches) == 1, f'CSV discovery: {name}')
    row = matches[0]
    attrs = ast.literal_eval(row['attributes'])
    for key, target in ATTRS.items():
        expected = case['params'][key]
        expected = 'rint' if key == 'roundMode' and expected is None else expected
        require(attrs.get(target, 0.0) == expected, f'CSV attribute binding: {name}/{key}')
    require(ast.literal_eval(row['input_shapes']) == (tuple(case['shape']),), 'CSV input shape')
    require(ast.literal_eval(row['output_shapes']) ==
            (tuple(case['y_shape']), tuple(case['scale_shape'])), 'CSV output shape')
    require(ast.literal_eval(row['output_dtypes']) ==
            (case['y_dtype'].lower(), case['scale_dtype'].lower()), 'CSV output dtype')
    if 'csv_source' in case:
        require(row == case['csv_source'], 'Original CSV row changed')
    return name


def materialize(case, root, directory):
    raw = read_asset(root, case['input'])
    if case['run'] == 'INFER_ONLY':
        return raw
    require(raw.size == math.prod(case['shape']) * (4 if case['dtype'] == 'FP32' else 2), 'Input size')
    (directory / 'input.bin').write_bytes(raw.tobytes())
    itemsize = 4 if case['dtype'] == 'FP32' else 2
    elements = raw.reshape(-1, itemsize)
    if case['input_strides']:
        shape = case['shape']
        offsets = np.zeros(shape, np.int64)
        for grid, stride in zip(np.indices(shape), case['input_strides']):
            offsets += grid * stride
        offsets = offsets.ravel()
        storage = np.zeros((int(offsets.max()) + 1, itemsize), np.uint8)
        storage[offsets] = elements
    else:
        storage = elements
    (directory / 'input_storage.bin').write_bytes(storage.tobytes())
    return raw


def prepare_native(case, directory):
    def dims(values):
        return ' '.join(map(str, [len(values), *values]))
    shape = case['shape']
    strides = case['input_strides'] or [math.prod(shape[i + 1:]) for i in range(len(shape))]
    p = case['params']
    formats = [2 if value == 'ND' else 0 for value in case['formats']]
    mode = 'NULL' if p['roundMode'] is None else p['roundMode'] or 'EMPTY'
    sizes = [(directory / 'input_storage.bin').stat().st_size]
    for key in ('y', 'scale'):
        count = math.prod(case[key + '_shape'])
        sizes.append((count + 1) // 2 if DTYPES[case[key + '_dtype']] in (40, 41) else count)
    lines = [dims(case[key]) for key in ('shape', 'y_shape', 'scale_shape')]
    lines.append(dims(strides))
    lines.append(' '.join(map(str, [DTYPES[case['dtype']], DTYPES[case['y_dtype']],
                                  DTYPES[case['scale_dtype']], *formats,
                                  {None: 0, 'x': 1, 'y': 2, 'scale': 3}[case['null_tensor']]])))
    lines.append(' '.join(map(str, [p['axis'], p['dstType'], p['blocksize'], p['scaleAlg'],
                                  p['dstTypeMax'], p['maxLowBound'], mode])))
    lines.append(' '.join(map(str, [*sizes, case['status']])))
    (directory / 'runner.txt').write_text('\n'.join(lines) + '\n')


def self_check(case, root, directory, ttk_cases=None):
    binding = bind_csv(case)
    raw = materialize(case, root, directory)
    if case['run'] == 'ACLNN':
        prepare_native(case, directory)
    metrics = {'binding': binding, 'data_bytes': raw.size, 'status': 'SELF_CHECK_PASS'}
    if 'expected' not in case:
        return metrics
    expected = [read_asset(root, case['expected'][key]) for key in ('y', 'scale', 'exact_mask')]
    dtype = {'F16': np.float16, 'BF16': bfloat16}[case['dtype']]
    x = raw.view(dtype).reshape(case['shape'])
    if case['params']['scaleAlg'] == 3:
        params = {ATTRS[key]: value for key, value in case['params'].items()}
        actual = dynamic_mx_quant_golden(x, **params, raw_output=True)
        for name, a, b in zip(('y', 'scale', 'exact_mask'), actual, expected):
            require(np.array_equal(a, b), f'Frozen independent oracle mismatch: {name}')
    else:
        # CL's frozen independent oracle includes alg1 LB and alg2 dstTypeMax;
        # do not silently substitute the old golden's missing-attribute behavior.
        actual = finite_legacy_reference(case, x)
        for name, a, b in zip(('y', 'scale', 'exact_mask'), actual, expected):
            require(np.array_equal(a, b), f'Frozen legacy oracle mismatch: {name}')
    if ttk_cases is not None:
        from ttk.core_modules.kernel.input_generate import gen_input
        from ttk.core_modules.kernel.golden import gen_output

        context = ttk_cases[binding]
        gen_input(context, stored_inputs=[x])
        gen_output(context)
        goldens = context.golden_arrays
        require(len(goldens) == 2 and all(isinstance(a, np.ndarray) for a in goldens),
                'TTK did not generate two golden arrays')
        for name, array in zip(('y', 'scale'), goldens):
            require(list(array.shape) == case[name + '_shape'], 'TTK golden shape: ' + name)
            require(array.dtype.name == case[name + '_dtype'].lower(), 'TTK golden dtype: ' + name)
            (directory / ('ttk_' + name + '.bin')).write_bytes(array.tobytes())
        metrics['ttk_golden_generated'] = True
        if case['params']['scaleAlg'] == 3:
            codes = goldens[0].view(np.uint8).ravel()
            packed = codes[::2] | (codes[1::2] << 4)
            ttk_metrics = compare_outputs(case, packed, goldens[1].view(np.uint8).ravel(), *expected)
            require(ttk_metrics['passed'], 'TTK NVFP4 golden differs from frozen reference')
            metrics['ttk_assertions'] = ttk_metrics
        else:
            metrics['ttk_legacy_scope'] = 'shape/dtype only; CL bytes checked by independent legacy reference'
    metrics.update(compare_outputs(case, actual[0], actual[1], *expected))
    require(metrics['passed'], 'Reference comparison failed')
    for name, values in zip(('expected_y', 'expected_scale', 'exact_mask'), expected):
        (directory / f'{name}.bin').write_bytes(values.tobytes())
    return metrics


def prepare_ttk():
    """Use the repository framework's actual parser and plugin/golden pipeline."""
    from ttk.switches import SWITCHES
    from ttk.core_modules.common.testcase.reader import read_table
    from ttk.core_modules.common.testcase.factory import UniversalTestcaseFactory
    from ttk.core_modules.kernel.testcase import TestcaseKernel

    switches = SWITCHES()
    switches.dev_plat = 'Ascend950PR_9599'
    switches.short_soc_version = 'Ascend950'
    switches.golden_mode = 'Enable'
    switches.plugin_path = (str(ASSETS),)
    switches.activate()
    os.environ['TTK_FULL_SOC_VERSION'] = switches.dev_plat
    os.environ['TTK_SHORT_SOC_VERSION'] = switches.short_soc_version
    table = read_table(str(HERE / 'ttk_kernel_dynamic_mx_quant_st.csv'))
    contexts = UniversalTestcaseFactory(table, TestcaseKernel).get()
    require(len(contexts) == len(table[1]), 'TTK silently dropped CSV cases')
    return {context.testcase_name: context for context in contexts}


def invoke(command, log, cwd):
    with log.open('w') as stream:
        stream.write(json.dumps(command) + '\n')
        stream.flush()
        result = subprocess.run(command, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT,
                                timeout=300, check=False)
        stream.write(f'\nexit_code={result.returncode}\n')
    require(result.returncode == 0, f'Command failed: {log}')


def build_runner(args):
    cann = Path(os.environ['ASCEND_HOME_PATH'])
    source = HERE / 'nvfp4_acl_runner.cpp'
    binary = args.output / 'nvfp4_acl_runner'
    command = ['g++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror', str(source),
               '-I' + str(cann / 'include'), '-L' + str(cann / 'lib64'),
               '-Wl,-rpath,' + str(cann / 'lib64'), '-lascendcl', '-lnnopbase', '-ldl', '-o', str(binary)]
    invoke(command, args.output / 'build.log', args.output)
    invoke([str(binary), '--self-check'], args.output / 'runner-self-check.log', args.output)
    dump(args.output / 'build.json', {'command': command, 'exit_code': 0, 'device_executed': 0,
                                    'source_sha256': sha256(source), 'binary_sha256': sha256(binary),
                                    'execution_start': {
                                        'path': os.environ['NVFP4_EXECUTION_START'],
                                        'sha256': sha256(os.environ['NVFP4_EXECUTION_START'])}})


def graph_case(args, case, directory):
    require(args.graph_runner, 'Specify the repository host UT binary with --graph-runner')
    require(args.graph_build_evidence, 'Graph UT requires --graph-build-evidence')
    build_work = Path(args.graph_build_evidence).resolve().parent
    require(build_work.is_relative_to(REPO), 'Graph build evidence must be inside target repository')
    provenance = validate_graph_build(args.graph_build_evidence, args.graph_runner, REPO, build_work)
    validate_graph_dependencies(args.graph_runner, args.graph_build_evidence, directory)
    name = 'Nvfp4Contract.' + case['id'].replace('-', '_')
    evidence = directory / 'graph.xml'
    invoke([str(Path(args.graph_runner).resolve()), '--gtest_filter=' + name,
            '--gtest_output=xml:' + str(evidence)], directory / 'graph.log', directory)
    nodes = ET.parse(evidence).getroot().findall('.//testcase')
    require(len(nodes) == 1 and nodes[0].get('name') == name.split('.')[1], 'Graph test not discovered')
    require(not nodes[0].findall('failure') and not nodes[0].findall('skipped'), 'Graph test failed/skipped')
    meta = {key: case[key] for key in ('id', 'y_shape', 'scale_shape', 'y_dtype', 'scale_dtype')}
    meta.update(provenance)
    meta.update(graph_status='GRAPH_SUCCESS', evidence_kind='host-ut', graph_evidence_path=str(evidence),
                binary_sha256=sha256(args.graph_runner),
                source_sha256=sha256(HERE.parents[1] / 'ut/op_host/nvfp4_contract_cases.h'))
    dump(directory / 'metadata.json', meta)
    return check_case(case, directory, args.asset_root_resolved)


def validate_build(args):
    require(args.runner and args.opapi and args.build_evidence, 'run requires --runner, --opapi, --build-evidence')
    evidence = json.loads(Path(args.build_evidence).read_text())
    runner_record = Path(args.runner).resolve().parent / 'build.json'
    runner_build = json.loads(runner_record.read_text())
    require(runner_build['exit_code'] == 0 and
            runner_build['source_sha256'] == sha256(HERE / 'nvfp4_acl_runner.cpp') and
            runner_build['binary_sha256'] == sha256(args.runner), 'ACLNN runner build mismatch')
    operator = REPO / 'quant/dynamic_mx_quant'
    required = {str(path.relative_to(REPO)) for name in ('op_host', 'op_kernel', 'op_graph')
                for path in (operator / name).rglob('*') if path.is_file()}
    require(required <= evidence['sources'].keys(), 'Operator build source coverage incomplete')
    root = Path(evidence['install_root']).resolve()
    # Explicit, hash-verified builds may be reused from an earlier workflow.
    require(root.is_relative_to(REPO), 'Install must be inside target repository')
    require(evidence['build_exit_code'] == 0 and evidence['artifacts'], 'Successful build evidence required')
    for path, digest in evidence['sources'].items():
        source = (REPO / path).resolve()
        require(source.is_relative_to(REPO) and sha256(source) == digest,
                'Source changed since build: ' + path)
    require(any('/op_impl/' in path for path in evidence['artifacts']), 'Missing installed kernel artifacts')
    require(any('/op_tiling/' in path for path in evidence['artifacts']), 'Missing installed host artifacts')
    for part in ('op_host', 'op_kernel'):
        require(any('/' + part + '/' in path for path in evidence['sources']), 'Missing ' + part + ' source hashes')
    for path, digest in evidence['artifacts'].items():
        artifact = Path(path).resolve()
        require(artifact.is_relative_to(root) and sha256(artifact) == digest, 'Build artifact mismatch')
    library = Path(args.opapi).resolve()
    require(str(library) in evidence['artifacts'], 'Explicit opapi absent from build artifacts')
    opps = [Path(p).resolve() for p in os.environ.get('ASCEND_CUSTOM_OPP_PATH', '').split(':') if p]
    require(any(p.is_relative_to(root) for p in opps), 'Load current vendor set_env.bash first')
    evidence['source_sha256'] = hashlib.sha256(json.dumps(evidence['sources'], sort_keys=True).encode()).hexdigest()
    return evidence


def native_descriptor_signature(path):
    """Compare typed invocation fields; numeric spellings 0 and 0.0 are equal."""
    lines = path.read_text().splitlines()
    require(len(lines) == 7, 'Invalid native invocation descriptor')
    attrs = lines[5].split()
    require(len(attrs) == 7, 'Invalid native invocation attributes')
    return (tuple(tuple(map(int, line.split())) for line in lines[:5]),
            tuple(map(int, attrs[:4])), float(attrs[4]), float(attrs[5]), attrs[6],
            tuple(map(int, lines[6].split())))


def max_nvfp4_batches(tiling):
    """Count physical UB batches from the observed one-dimensional scheduler."""
    tasks_per_row = (tiling['blocks'] + 31) // 32
    tasks_per_batch = tiling['ubBlocks'] // 32
    maximum = 0
    for core in range(tiling['cores']):
        cursor = core * tiling['tasksPerCore'] + min(core, tiling['formerCores'])
        end = cursor + tiling['tasksPerCore'] + int(core < tiling['formerCores'])
        count = 0
        while cursor < end:
            step = min(end - cursor, tasks_per_batch)
            if not tiling['dense']:
                step = min(step, tasks_per_row - cursor % tasks_per_row)
            require(step > 0, 'Invalid NVFP4 task partition')
            cursor += step
            count += 1
        maximum = max(maximum, count)
    return maximum


def observed_tiling(case, directory, build):
    """Assert source-based boundaries against actual host logs, including cache hits."""
    pattern = (r'NVFP4 rows=(\d+) k=(\d+) blocks=(\d+) cores=(\d+) '
               r'tasks=(\d+) tasksPerCore=(\d+) formerCores=(\d+) ubBlocks=(\d+) dense=(\d+)')
    log = directory / 'device.log'
    text = log.read_text()
    matches = re.findall(pattern, text)
    if not matches:
        require('whitebox' in case and 'match args cache successfully' in text,
                'Missing actual host tiling trace')
        descriptor = native_descriptor_signature(directory / 'runner.txt')
        pid = re.search(r'OP\((\d+),nvfp4_acl_runne', text)
        require(pid, 'Missing cache process identity')
        for candidate in sorted(directory.parent.glob('*/device.log')):
            if native_descriptor_signature(candidate.parent / 'runner.txt') != descriptor:
                continue
            prior = candidate.read_text()
            found = re.findall(pattern, prior)
            if found and re.search(r'OP\(' + pid[1] + r',nvfp4_acl_runne', prior):
                log, text, matches = candidate, prior, found
                break
        require(matches, 'Cache hit lacks same-process, identical-descriptor tiling trace')
    keys = ('rows', 'k', 'blocks', 'cores', 'tasks', 'tasksPerCore', 'formerCores', 'ubBlocks', 'dense')
    tiling = dict(zip(keys, map(int, matches[-1])))
    tiling.update(source_sha256=build['source_sha256'], runtime_log_path=str(log),
                  runtime_log_sha256=sha256(log))
    if 'whitebox' in case:
        expected = case['whitebox']
        for key, value in expected['expected_tiling'].items():
            require(tiling[key] == value, 'Whitebox tiling boundary: ' + key)
        vectors = re.findall(r'Get vector core num (\d+), ret 0', text)
        require(vectors and int(vectors[-1]) == expected['vector_cores'],
                'Whitebox suite requires the qualified vector core count')
        keys_and_blocks = re.findall(r'Tiling outputs.*?tilingKey: (\d+), numBlocks: (\d+)', text)
        require(keys_and_blocks and tuple(map(int, keys_and_blocks[-1])) ==
                (expected['tiling_key'], tiling['cores']), 'Whitebox tilingKey/blockDim')
        tiling['tiling_key'] = expected['tiling_key']
        tiling['whitebox_boundary_verified'] = True
    return tiling


def run_device(args, case, directory, build):
    require((directory / 'native.json').is_file(), 'ACLNN batch case did not finish; see device.log and batch.log')
    meta = json.loads((directory / 'native.json').read_text())
    library = Path((directory / 'symbol-library.txt').read_text()).resolve()
    require(library == Path(args.opapi).resolve(), 'V3 symbol resolved to a different library')
    maps = (directory / 'loaded-maps.txt').read_text().splitlines()
    loaded = sorted({line.split()[-1] for line in maps if '/' in line and Path(line.split()[-1]).is_file()})
    require(str(library) in loaded, 'Explicit library absent from process maps')
    host_paths = validate_loaded_host(loaded, build['artifacts'], meta['launch_count'] > 0)
    raw = np.frombuffer((directory / 'input_storage_after.bin').read_bytes(), np.uint8)
    if case['input_strides']:
        itemsize = 4 if case['dtype'] == 'FP32' else 2
        offsets = sum(grid * stride for grid, stride in zip(np.indices(case['shape']), case['input_strides']))
        raw = raw.reshape(-1, itemsize)[offsets.ravel()].ravel()
    for key in ('y', 'scale'):
        if key + '_dtype_code' in meta:
            meta[key + '_dtype'] = next(name for name, code in DTYPES.items()
                                       if code == meta[key + '_dtype_code'])
    meta.update(id=case['id'], evidence_kind='device', loaded_from_current_build=False,
                verified_host_paths=host_paths, kernel_selection_verified=False,
                input_after_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
                source_sha256=build['source_sha256'], binary_sha256=sha256(args.runner),
                loaded_library_paths=loaded, loaded_library_hashes={p: sha256(p) for p in loaded},
                build_evidence_sha256=sha256(args.build_evidence))
    if 'multi_ub' in case['tags'] or 'whitebox' in case:
        tiling = observed_tiling(case, directory, build)
        path = directory / 'tiling.json'
        dump(path, tiling)
        meta.update(max_ub_iterations_per_core=max_nvfp4_batches(tiling),
                    tiling_evidence_path=str(path), tiling_evidence_sha256=sha256(path))
    dump(directory / 'metadata.json', meta)
    if meta['launch_count']:
        if math.prod(case['shape']) == 0:
            text = (directory / 'device.log').read_text()
            require('all outputs are empty tensors' in text and 'StreamLaunchKernelV2:' not in text,
                    'Empty tensor must follow the observed ACLNN no-kernel path')
            meta.update(empty_no_kernel_verified=True, actual_kernel_launch_count=0)
        else:
            meta.update(require_kernel_selection(directory, build['artifacts'], args.kernel_selections))
    meta['loaded_from_current_build'] = True
    dump(directory / 'metadata.json', meta)
    metrics = check_case(case, directory, args.asset_root_resolved)
    if 'whitebox' in case:
        metrics['whitebox_tiling'] = tiling
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['discover', 'self-check', 'build-runner', 'run'])
    parser.add_argument('--framework', choices=['raw', 'ttk'], default='raw')
    parser.add_argument('--manifest', default=str(HERE / 'nvfp4_cases.json'))
    parser.add_argument('--extra-manifest', action='append', default=[], help='Additional white-box cases, same schema')
    parser.add_argument('--level', default='L0,L1,L2')
    parser.add_argument('--case', action='append')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--asset-root')
    parser.add_argument('--blocked-case', action='append', default=[])
    parser.add_argument('--block-evidence', help='Input-conflict JSON; blocked cases remain in report and cause failure')
    parser.add_argument('--runner')
    parser.add_argument('--opapi')
    parser.add_argument('--build-evidence')
    parser.add_argument('--graph-runner')
    parser.add_argument('--graph-build-evidence')
    parser.add_argument('--tiling-evidence')
    parser.add_argument('--device', type=int)
    args = parser.parse_args()
    args.output = args.output.resolve()
    work = Path(os.environ['WORK_DIR']).resolve()
    require(args.output.is_relative_to(work), 'Output must be inside WORK_DIR')
    args.output.mkdir(parents=True, exist_ok=False)
    start_path = os.environ.get('NVFP4_EXECUTION_START')
    require(start_path, 'Use run_nvfp4_st.sh to record execution-time versions')
    execution = {'path': start_path, 'sha256': sha256(start_path)}
    if args.command == 'build-runner':
        build_runner(args)
        return 0
    cases = discover(args)
    require(cases, 'No cases selected')
    discovery = {'count': len(cases), 'levels': dict(collections.Counter(c['level'] for c in cases)),
                 'ids': [c['id'] for c in cases], 'manifest_sha256': sha256(args.manifest), 'execution_start': execution}
    dump(args.output / 'discovery.json', discovery)
    if args.command == 'discover':
        print(json.dumps(discovery))
        return 0
    args.asset_root_resolved = asset_root(args)
    build = None
    if args.command == 'run' and any(c['run'] == 'ACLNN' for c in cases):
        require(args.device is not None, 'Select a verified healthy device with --device')
        build = validate_build(args)
    if args.command == 'run' and build is not None:
        batch = args.output / 'batch.txt'
        lines = []
        for case in cases:
            if case['run'] != 'ACLNN':
                continue
            directory = args.output / case['id']
            directory.mkdir()
            materialize(case, args.asset_root_resolved, directory)
            prepare_native(case, directory)
            lines.append(json.dumps(str(directory / 'runner.txt')) + ' ' + json.dumps(str(directory)))
        batch.write_text('\n'.join(lines) + '\n')
        # One ACL device lifetime, but independent descriptors, allocations,
        # guards, query/execute/sync statuses and logs for every case.
        command = [str(Path(args.runner).resolve()), '--batch', str(batch),
                   str(Path(args.opapi).resolve()), str(args.device)]
        with (args.output / 'batch.log').open('w') as stream:
            stream.write(json.dumps(command) + '\n'); stream.flush()
            completed = subprocess.run(command, cwd=args.output, stdout=stream,
                                       stderr=subprocess.STDOUT, timeout=1800, check=False)
            stream.write(f'\nexit_code={completed.returncode}\n')
        dump(args.output / 'batch-result.json', {'command': command, 'exit_code': completed.returncode})
        args.kernel_selections = index_batch_kernel_selections(args.output)
        dump(args.output / 'kernel-selections.json', args.kernel_selections)
    block = None
    if args.blocked_case:
        require(args.block_evidence, 'Blocked cases require recorded input-conflict evidence')
        block = json.loads(Path(args.block_evidence).read_text())
        require(set(args.blocked_case) <= {c['id'] for c in cases}, 'Unknown blocked ID')
        require(set(args.blocked_case) == {block['id']}, 'Block evidence identity')
    ttk_cases = prepare_ttk() if args.command == 'self-check' and args.framework == 'ttk' else None
    results = []
    for case in cases:
        directory = args.output / case['id']
        directory.mkdir(exist_ok=True)
        row = {'id': case['id'], 'status': 'NOT_RUN'}
        if case['id'] in args.blocked_case:
            row.update(status='BLOCKED', reason=block['cause'],
                       evidence_path=str(Path(args.block_evidence).resolve()))
            results.append(row)
            print(json.dumps(row), flush=True)
            continue
        try:
            row['binding'] = bind_csv(case)
            if args.command == 'self-check':
                row.update(self_check(case, args.asset_root_resolved, directory, ttk_cases))
            else:
                metrics = (graph_case(args, case, directory) if case['run'] == 'INFER_ONLY'
                           else run_device(args, case, directory, build))
                row.update(metrics, status='PASS' if metrics['passed'] else 'FAIL')
        except ProvenanceUnavailable as error:
            row.update(status='BLOCKED', reason=str(error))
        except (AssertionError, OSError, ValueError, KeyError, subprocess.TimeoutExpired) as error:
            row.update(status='FAIL', reason=str(error))
        results.append(row)
        print(json.dumps(row), flush=True)
    counts = dict(collections.Counter(row['status'] for row in results))
    dump(args.output / 'report.json', {'mode': args.command, 'counts': counts, 'results': results,
                                      'execution_start': execution, 'framework': args.framework,
                                      'ttk_discovered': len(ttk_cases) if ttk_cases is not None else None,
                                      'device_executed': 0 if args.command == 'self-check' else
                                      sum((args.output / c['id'] / 'native.json').exists() for c in cases)})
    batch_failed = args.command == 'run' and build is not None and completed.returncode != 0
    return 1 if batch_failed or counts.get('FAIL') or counts.get('NOT_RUN') or counts.get('BLOCKED') else 0


if __name__ == '__main__':
    sys.exit(main())
