"""Strict CPU-FP64 + cu132 default-CUDA references for pinned forward500.

No NPU, backward, backend-disabling retry, scoring, installation, or networking.
Run one --idx per externally supervised process for timeout/fault isolation.
Builder/runtime helper are explicit immutable source dependencies, not imports
from whichever harness or testkit happens to be installed on PYTHONPATH.
"""
import argparse
import ast
import csv
import gc
import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

CSV_SHA = '3ba61269643e095a99a6a7e8dfb7a601d365d59ad0a7d3413da1e0f905aaa572'
BUILDER_SHA = 'd47d7b147bc7ece1150886df591cd7f3c83ba9cfbd1b542956276e4cb5625d3c'
RUNTIME_SHA = '448c515a651b64792cf93effe5055f2a912571d9fbe5263c2c62f2943059ab44'
BUILD_NAMES = {'TORCH_DTYPE', 'GOLDEN_BYTES_LIMIT', 'GOLDEN_MACS_PER_SEC', 'GOLDEN_SECS_BUDGET',
               'GOLDEN_MAC_LIMIT', '_FoldFloat', 'lit', 'seed_of', 'make', 'build_inputs_raw',
               'snap', 'build_inputs', 'cost', 'Case', 'row_meta'}
SLOTS = ('y', 'h_n', 'c_n')


def require(value, message):
    if not value:
        raise RuntimeError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def dump_new(path, data):
    with Path(path).open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')


def load_rows(path):
    require(sha(path) == CSV_SHA, 'Forward CSV hash mismatch')
    with Path(path).open(newline='') as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 500 and all(r['api_name'] == 'npu_vf_testkits.lstm' for r in rows),
            'Expected exactly 500 forward-only rows')
    return rows


def load_builder(path, torch):
    require(sha(path) == BUILDER_SHA, 'Case builder hash mismatch')
    nodes, found = [], set()
    for node in ast.parse(Path(path).read_text()).body:
        names = ({node.name} if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else
                 {t.id for t in node.targets if isinstance(t, ast.Name)} if isinstance(node, ast.Assign) else set())
        if names & BUILD_NAMES:
            nodes.append(node)
            found |= names & BUILD_NAMES
    require(found == BUILD_NAMES, 'Missing pinned input builder definitions')
    scope = {'torch': torch, 'ast': ast, 'math': math}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)
    # run_leg, backend retry helpers, TTK imports and assert_vf_dispatch are NOT loaded.
    return scope['Case']


def load_runtime(path):
    require(sha(path) == RUNTIME_SHA, 'Strict runtime helper hash mismatch')
    spec = importlib.util.spec_from_file_location('pinned_matrix_runtime', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def record_inputs(case, torch):
    records = []
    for i, (name, t, dt) in enumerate(case.tensors()):
        require(t.device.type == 'cpu' and t.dtype == torch.float64, 'Expected CPU FP64 snapped builder storage')
        narrowed = t.to(dt).contiguous()
        raw = narrowed.view(torch.uint8).numpy()
        wide = t.contiguous().view(torch.uint8).numpy()
        records.append({'index': i, 'name': name, 'shape': list(t.shape),
                        'dtype': str(dt).removeprefix('torch.'), 'nbytes': narrowed.numel() * narrowed.element_size(),
                        'raw_sha256': hashlib.sha256(memoryview(raw.reshape(-1))).hexdigest(),
                        'snapped_fp64_sha256': hashlib.sha256(memoryview(wide.reshape(-1))).hexdigest()})
        del narrowed, raw, wide
    return records


def expected_shapes(row):
    shapes = ast.literal_eval(row['tensor_view_shapes'])
    attrs = ast.literal_eval(row['attributes'])
    x, h = shapes[0], shapes[1][0]
    return [(x[0], x[1], h[-1]), tuple(h), tuple(h)], attrs


def estimate_memory(row):
    shapes = ast.literal_eval(row['tensor_view_shapes'])
    attrs = ast.literal_eval(row['attributes'])
    x, h = shapes[0], shapes[1][0]
    T, B = (x[1], x[0]) if attrs['batch_first'] else (x[0], x[1])
    H = h[-1]
    inputs = sum(math.prod(s) for s in [x, *shapes[1], *shapes[2]]) * 8
    projection = T * B * 4 * H * 8
    outputs = (math.prod((T, B, H)) + 2 * math.prod(h)) * 8
    # Admission estimate, not a formal allocator bound. Includes building/snapping
    # temporaries, ATen projection and independent FP64 persistence/mask buffers.
    return {'bytes': 3 * inputs + 3 * projection + 6 * outputs + (512 << 20),
            'input_fp64_bytes': inputs, 'projection_fp64_bytes': projection,
            'output_fp64_bytes': outputs, 'policy': 'conservative admission estimate, not a hard allocation bound'}


def host_available():
    value = None
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            value = int(line.split()[1]) * 1024
    require(value is not None, 'MemAvailable unavailable')
    # Account for a cgroup v2 limit where this container exposes the standard root.
    limit, current = Path('/sys/fs/cgroup/memory.max'), Path('/sys/fs/cgroup/memory.current')
    if limit.exists() and current.exists() and limit.read_text().strip() != 'max':
        value = min(value, max(0, int(limit.read_text()) - int(current.read_text())))
    return value


def qualify_runtime(runtime):
    require(sys.platform == 'linux' and sys.version_info[:2] == (3, 12), 'Linux Python 3.12 required')
    require(np.__version__ == '2.1.3', 'NumPy 2.1.3 required')
    for key in ('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE', 'NVIDIA_TF32_OVERRIDE'):
        require(key not in os.environ, f'Unset {key} in the shell, including an empty value')
    require(not os.environ.get('LD_PRELOAD'), 'LD_PRELOAD prohibited')
    import torch
    require(str(torch.__version__) == '2.12.1+cu132' and torch.version.cuda == '13.2', 'Exact cu132 wheel required')
    require(torch.is_grad_enabled(), 'Keep default GradMode enabled; inputs have requires_grad=False')
    env = {'torch': str(torch.__version__), 'torch_git_version': getattr(torch.version, 'git_version', 'unknown'),
           'torch_path': str(Path(torch.__file__).resolve()), 'runtime_prefix': str(Path(sys.prefix).resolve()),
           'python': sys.version, 'numpy': np.__version__, 'cuda_build': torch.version.cuda,
           'packages': runtime.package_versions(), 'torch_config': torch.__config__.show(),
           'environment_allowlist': {k: os.environ.get(k) for k in runtime.ENV_KEYS},
           'torch_num_threads': torch.get_num_threads(), 'torch_num_interop_threads': torch.get_num_interop_threads(),
           'thread_environment_allowlist': {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')},
           'thread_policy': 'record defaults only; no thread-count setters or parallel cases',
           'backend_defaults': runtime.backend_flags(torch), 'mkldnn_default': torch.backends.mkldnn.enabled}
    require(torch.backends.cudnn.enabled, 'Default cuDNN disabled unexpectedly')
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    env['backend_effective'] = runtime.backend_flags(torch)
    require(env['backend_effective']['cudnn_allow_tf32'] and env['backend_effective']['matmul_allow_tf32'], 'TF32 flags not effective')
    torch.cuda.init()
    props = torch.cuda.get_device_properties(0)
    require('A100' in props.name and (props.major, props.minor) == (8, 0), 'Expected authorized A100 CC8.0')
    require(torch.profiler.ProfilerActivity.CUDA in torch.profiler.supported_activities(), 'CUDA profiler required')
    env.update(device=props.name, device_uuid=str(getattr(props, 'uuid', 'unknown')),
               compute_capability=[props.major, props.minor], selected_logical_device=0,
               cudnn=torch.backends.cudnn.version(), driver=runtime.driver_info())
    require(env['driver']['status'] == 'observed', 'Driver version not qualified')
    env['libraries_after_init'] = runtime.loaded_libraries()
    runtime.validate_library_isolation(env['libraries_after_init'])
    return torch, env


def save_outputs(path, outputs, torch, expected_dtype, shapes):
    require(len(outputs) == 3, 'Expected three forward outputs')
    require([tuple(t.shape) for t in outputs] == shapes, 'Output shape mismatch')
    require(all(t.dtype == expected_dtype for t in outputs), 'Output dtype mismatch')
    arrays, info = {}, {}
    for key, t in zip(SLOTS, outputs):
        # No cast during the CUDA calculation; this conversion is persistence only.
        value = t.detach().cpu().to(torch.float64).contiguous().numpy()
        arrays[key] = value
        for suffix, predicate in (('isnan', np.isnan), ('isposinf', np.isposinf), ('isneginf', np.isneginf)):
            arrays[f'{key}_{suffix}'] = predicate(value)
        info[key] = {'shape': list(value.shape), 'source_dtype': str(t.dtype), 'saved_dtype': 'float64',
                     'raw_sha256': hashlib.sha256(memoryview(value.reshape(-1)).cast('B')).hexdigest(),
                     'nan': int(arrays[f'{key}_isnan'].sum()), 'posinf': int(arrays[f'{key}_isposinf'].sum()),
                     'neginf': int(arrays[f'{key}_isneginf'].sum()), 'finite': int(np.isfinite(value).sum())}
    with path.open('xb') as f:
        np.savez(f, **arrays)
    return {'file': path.name, 'sha256': sha(path), 'slots': info}


def sidecar(env, backend, status, error=None):
    rec = {k: v for k, v in env.items() if k not in ('cpu', 'cuda')}
    rec.update(status=status, backend=backend, dtype='float64' if backend == 'cpu' else env['case_dtype'],
               runner_sha256=env['script_sha256'], reference_contract_qualified=status == 'ok')
    if status == 'ok':
        rec.update(output_file=env[backend]['file'], output_sha256=env[backend]['sha256'],
                   outputs=env[backend]['slots'])
        rec['backend_effective'] = dict(env['backend_effective'], autocast_enabled=False)
        if backend == 'cpu':
            rec.update(actual_backend='cpu_fp64_direct_vf', golden_dtype='float64',
                       reference_contract='CPU FP64 from declared-dtype-snapped inputs; no backend retry')
    else:
        rec.update(output_file=None, output_sha256=None, error=error)
    return rec


def run_case(a, idx, row, Case, torch, runtime, base_env):
    prefix = f'idx{idx:04d}'
    metadata = a.out / f'{prefix}-environment.json'
    targets = [metadata, a.out / f'{prefix}-cpu.npz', a.out / f'{prefix}-cuda.npz',
               a.out / f'{prefix}-cuda-trace.json', a.out / f'{prefix}-cpu.json', a.out / f'{prefix}-cuda.json']
    require(not any(p.exists() for p in targets), f'{prefix}: refusing to overwrite existing artifacts')
    dump_new(a.out / f'{prefix}-reservation.json', {'pid': os.getpid(), 'script_sha256': sha(__file__)})
    env = dict(base_env, idx=idx, name=row['testcase_name'], status='incomplete',
               script_sha256=sha(__file__), builder_sha256=BUILDER_SHA, csv_sha256=CSV_SHA,
               runtime_helper_sha256=RUNTIME_SHA, backward=False, inference=False,
               case_dtype=ast.literal_eval(row['tensor_dtypes'])[0], attributes=ast.literal_eval(row['attributes']),
               input_family='name-seeded-forward500', precision_scored=False, performance_claim=False,
               input_identity_against_npu='UNVERIFIED_UNTIL_JOINED_BY_EVERY_INPUT_HASH')
    try:
        estimate, avail = estimate_memory(row), host_available()
        env['memory_admission'] = {'estimate': estimate, 'available_bytes': avail, 'fraction': a.mem_fraction}
        require(estimate['bytes'] <= avail * a.mem_fraction, 'DEFERRED_MEMORY: host admission denied')
        case = Case(idx, row)
        require(case.refs_affordable, 'BLOCKED_REFS_UNAFFORDABLE: do not change inputs or fabricate a reference')
        env.update(attributes=case.attrs, inputs=record_inputs(case, torch), generation_torch=str(torch.__version__),
                   golden_policy='Case FP64 uniform -> declared dtype once -> FP64; no unquantized golden',
                   ref_cost=case.ref_cost)
        env['input_hashes'] = [{'name': p['name'], 'shape': p['shape'], 'dtype': p['dtype'], 'sha256': p['raw_sha256']}
                               for p in env['inputs']]
        shapes, attrs = expected_shapes(row)
        require(all(not t.requires_grad for _, t, _ in case.tensors()), 'Unexpected input gradients')
        # Direct VF CPU; no MKLDNN flag change and no exception fallback.
        env['stage'] = 'cpu_fp64'
        with torch.autocast(device_type='cpu', enabled=False):
            gold = torch._VF.lstm(case.x, case.hx, case.params, *case.args_tail)
        require(all(t.device.type == 'cpu' for t in gold), 'Golden is not CPU')
        env['cpu'] = save_outputs(a.out / f'{prefix}-cpu.npz', gold, torch, torch.float64, shapes)
        dump_new(a.out / f'{prefix}-cpu.json', sidecar(env, 'cpu', 'ok'))
        del gold
        env['stage'] = 'cuda_same_dtype'
        flat = [t.to(dt).to('cuda:0') for _, t, dt in case.tensors()]
        require(all(t.dtype == case.dts[0] for t in flat), 'Mixed dtype outside pinned forward corpus')
        env['cudnn_is_acceptable_input'] = torch.backends.cudnn.is_acceptable(flat[0])
        torch.cuda.synchronize()
        with torch.autocast(device_type='cuda', enabled=False):
            env.update(execution_grad_enabled=torch.is_grad_enabled(), execution_autocast_enabled=torch.is_autocast_enabled('cuda'))
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as prof:
                result = torch._VF.lstm(flat[0], flat[1:3], flat[3:], *case.args_tail)
                torch.cuda.synchronize()
        trace_path = a.out / f'{prefix}-cuda-trace.json'
        prof.export_chrome_trace(str(trace_path))
        trace = json.loads(trace_path.read_text())
        events = trace.get('traceEvents', [])
        ops = sorted({e.key for e in prof.key_averages()})
        kernels = sorted({e['name'] for e in events if e.get('cat') == 'kernel'})
        apis = sorted({e['name'] for e in events if e.get('cat') in ('cuda_runtime', 'cuda_driver')})
        require('aten::lstm' in ops, 'No VF forward operator in profiler')
        empty = all(math.prod(s) == 0 for s in shapes)
        require(empty or (kernels and apis), 'Nonempty result requires actual CUDA kernels and API trace')
        # Empty rows may legitimately launch no kernels. This is shape-contract
        # evidence, never a fabricated kernel observation or a numerical workload.
        env.update(actual_backend=('cudnn' if 'aten::_cudnn_rnn' in ops else
                                   'native_cuda' if 'aten::_thnn_fused_lstm_cell' in ops else 'other_cuda_observed'),
                   profiler_operator_keys=ops, cuda_kernels=kernels, cuda_apis=apis,
                   empty_output_contract=empty, trace_sha256=sha(trace_path))
        require(all(t.device.type == 'cuda' for t in result), 'GPU output device drift')
        env['backend_after_forward'] = runtime.backend_flags(torch)
        require(env['backend_after_forward'] == base_env['backend_effective'], 'Backend flags drifted')
        env['libraries_after_forward'] = runtime.loaded_libraries()
        runtime.validate_library_isolation(env['libraries_after_forward'])
        require(all(env['libraries_after_forward']['groups'][k] for k in ('libtorch', 'libcuda', 'libcudart')),
                'Mandatory actual loaded library paths missing')
        env['cuda'] = save_outputs(a.out / f'{prefix}-cuda.npz', result, torch, case.dts[0], shapes)
        del result, flat, case, prof, trace, events
        gc.collect()
        # Cleanup faults fail THIS row before its CUDA success sidecar is written.
        # Multi-row mode stops immediately; no silent retry or next-case continuation.
        torch.cuda.empty_cache()
        env.update(status='reference_complete', reference_contract_qualified=True,
                   reference_contract='direct_default_cuda_vf_no_backend_disabling_retry',
                   stage='complete', input_hash_count=len(env['inputs']))
        dump_new(a.out / f'{prefix}-cuda.json', sidecar(env, 'cuda', 'ok'))
    except Exception as e:
        env.update(status='reference_failed', reference_contract_qualified=False,
                   error_type=type(e).__name__, error=str(e))
        dump_new(metadata, env)
        for backend in ('cpu', 'cuda'):
            path = a.out / f'{prefix}-{backend}.json'
            if not path.exists():
                dump_new(path, sidecar(env, backend, 'error', f'{type(e).__name__}: {e}'))
        raise
    dump_new(metadata, env)
    print(json.dumps({'idx': idx, 'status': env['status'], 'metadata': str(metadata)}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    p.add_argument('--csv', type=Path, default=here / 'forward.csv')
    p.add_argument('--builder', type=Path, default=here / 'legs_common.py')
    p.add_argument('--runtime-helper', type=Path, default=here / 'runtime_checks.py')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--idx', type=int)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--end', type=int, default=500, help='exclusive')
    p.add_argument('--mem-fraction', type=float, default=1/3)
    p.add_argument('--lock', type=Path, default=Path('/tmp/vflstm-forward500-reference.lock'))
    a = p.parse_args()
    require(0 < a.mem_fraction <= 1/3, 'This shared-host runner does not permit increasing the 1/3 memory fraction')
    require(0 <= a.start < a.end <= 500 and (a.idx is None or 0 <= a.idx < 500), 'Row range outside pinned corpus')
    rows = load_rows(a.csv)
    require(sha(a.builder) == BUILDER_SHA, 'Builder SHA mismatch')
    runtime = load_runtime(a.runtime_helper)
    a.out.mkdir(parents=True, exist_ok=True)
    import fcntl
    # Nonblocking single writer across separately supervised processes. Never
    # silently wait behind another full-table reference run on the shared host.
    with a.lock.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch, env = qualify_runtime(runtime)
        Case = load_builder(a.builder, torch)
        for idx in ([a.idx] if a.idx is not None else range(a.start, a.end)):
            run_case(a, idx, rows[idx], Case, torch, runtime, env)


if __name__ == '__main__':
    main()
