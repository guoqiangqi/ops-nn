"""TP8 MegaKDA and CCU-MC2 benchmark, defaulting to per-rank B8/S8.

Run with eight torchrun ranks on one host. --baseline-only collects the
latest MegaKDA + whole CCU-MS RS and standalone RS before a fused package exists.
"""

import argparse
import ctypes
from datetime import timedelta
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import sys
import time

TP, N, D, H = 8, 12, 128, 7168
BLOCKS, WARMUP, CALLS = 5, 10, 10


class ScopedRSTuner:
    def __init__(self, group, device, expected_bytes, plugin_path):
        from cannbotdsl.ops.distributed import _hccl

        self.library = ctypes.CDLL(plugin_path)
        require = self.library.megakda_rs_tuner_require_comm
        require.argtypes = (ctypes.c_void_p, ctypes.c_uint64)
        require.restype = ctypes.c_int
        self.snapshot = self.library.megakda_rs_tuner_snapshot
        self.snapshot.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32)
        self.snapshot.restype = ctypes.c_int
        self.release = self.library.megakda_rs_tuner_release_comm
        self.release.argtypes = (ctypes.c_void_p,)
        self.release.restype = ctypes.c_int
        name = group._get_backend(device).get_hccl_comm_name(device.index)
        self.comm = _hccl.get_comm_handle(name)
        self.expected_bytes = expected_bytes
        if not self.comm or require(self.comm, expected_bytes):
            raise RuntimeError('Could not register the RS communicator with its scoped tuner')

    def evidence(self):
        values = (ctypes.c_uint64 * 4)()
        if self.snapshot(self.comm, values, len(values)):
            raise RuntimeError('Could not read scoped RS tuner counters')
        input_bytes, calls, allowed, rejected = values
        if input_bytes != self.expected_bytes or not calls or allowed != calls or rejected:
            raise RuntimeError(f'RS lacks strict CCU-MS selection evidence: {list(values)}')
        return {'algorithm': 'CcuMSReduceScatterSoleMesh', 'input_bytes_per_rank': input_bytes,
                'selection_calls': calls, 'allowed_calls': allowed, 'rejected_calls': rejected}

    def close(self):
        if self.release(self.comm):
            raise RuntimeError('Could not release the baseline RS tuner scope')


def candidate_native_evidence(candidate, report_path, qkv_format):
    native = Path(inspect.getfile(candidate)).resolve().parent / '_native'
    operator = 'mega_recurrent_kda_mc2'
    inventory = native / 'operators' / operator / 'operator.json'
    variants = json.loads(inventory.read_text(encoding='utf-8'))['variants']
    if not isinstance(variants, dict) or len(variants) != 12:
        raise RuntimeError(f'Incomplete MegaKDA MC2 Native inventory: {inventory}')
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if report['events_dropped']:
        raise RuntimeError(f'Incomplete Native runtime report: {report_path}')
    hits, misses = set(), set()
    for event in report['events']:
        key = event.get('key')
        if key not in variants:
            continue
        if event['event'] == 'installed_hit':
            hits.add(key)
        elif event['event'] == 'installed_miss':
            misses.add(key)
    # Binding initialization loads BF16. MX runs also load the selected FP8 producer.
    expected = 1 if qkv_format == 'bf16' else 2
    if len(hits) != expected or misses:
        raise RuntimeError(f'MegaKDA MC2 expected {expected} installed Native keys; got {len(hits)}, misses={sorted(misses)}')
    return {'installed_binary_keys': sorted(hits), 'report': report_path.name, 'qkv_format': qkv_format,
            'producer_operator': operator}


def runtime_identity(torch, torch_npu, dsl, plugin, *, operators=None):
    probe = Path(__file__).resolve()
    files = {'probe': probe, 'dsl': Path(dsl.__file__), 'tuner': Path(plugin)}
    if operators is not None:
        commit, mega, *candidate = (Path(inspect.getfile(fn)).resolve() for fn in operators)
        ops = mega.parent
        files.update({'commit': commit, 'mega': mega,
                      'native_manifest': ops / '_native' / 'manifest.json',
                      'cpu_reference': probe.with_name('megakda_mc2_reference.py')})
        if candidate:
            mc2, = candidate
            files.update({'mc2': mc2, 'mc2_kernel': ops / 'mega_recurrent_kda_mc2_kernel.py',
                          'ccu': ops / '_mc2' / 'mega_recurrent_kda_mc2.so'})
        for part in ('common', 'frontend', 'backend', 'schedule'):
            files[f'mega_{part}'] = mega.with_name(f'mega_recurrent_kda_{part}.py')
    records = {}
    for role, path in files.items():
        path = path.resolve()
        with path.open('rb') as stream:
            records[role] = {'path': str(path), 'sha256': hashlib.file_digest(stream, 'sha256').hexdigest()}
    return {'python': sys.version.split()[0], 'python_executable': sys.executable,
            'torch': str(torch.__version__), 'torch_npu': str(torch_npu.__version__),
            'dsl': str(dsl.__version__), 'files': records}


def aggregate(ranks):
    if len(ranks) != TP or any(len(blocks) != BLOCKS for blocks in ranks):
        raise ValueError('Expected 8 ranks and 5 blocks per rank')
    if any(len(block) != 2 or any(not math.isfinite(x) or x <= 0 for x in block)
           for blocks in ranks for block in blocks):
        raise ValueError('Each block must contain positive finite event_us and wall_us')
    maxima = [[max(rank[b][m] for rank in ranks) for m in range(2)] for b in range(BLOCKS)]
    return {'rank_block_means_event_wall_us': ranks, 'block_max_event_wall_us': maxima,
            'median_event_us': statistics.median(x[0] for x in maxima),
            'median_wall_us': statistics.median(x[1] for x in maxima)}


def block_paths(names, block):
    offset = block % len(names)
    return names[offset:] + names[:offset]


def check_cpu_rs(torch, actual, expected, output_atol, label, diagnostic_failures):
    if not bool(torch.isfinite(actual).all()) or not bool(torch.isfinite(expected).all()):
        raise AssertionError(f'{label}: nonfinite output or reference')
    try:
        torch.testing.assert_close(actual, expected, rtol=.005, atol=output_atol,
                                   msg=lambda brief: f'{label}: {brief}')
    except AssertionError as error:
        if diagnostic_failures is None:
            raise
        diagnostic_failures.append({'phase': label, 'error': str(error)})
        print(f'CPU_RS_MISMATCH rank={os.environ.get("RANK", "?")} {error}', flush=True)


def register_baseline_graph_output(torch, baseline_op, eager):
    # The probe only consumes the output. Preserve the schema's state mutations
    # while leaving aliased return values out of the graph operator.
    arguments = str(baseline_op.default._schema).split('(', 1)[1].rsplit(' -> ', 1)[0]
    library = torch.library.Library('megakda_mc2_probe', 'DEF')
    library.define(f'baseline_output({arguments} -> Tensor')

    def meta(*args, **kwargs):
        return baseline_op(*args, **kwargs)[0]

    def npu(*args, **kwargs):
        return eager(*args, **kwargs)[0]

    library.impl('baseline_output', meta, 'Meta')
    library.impl('baseline_output', npu, 'PrivateUse1')
    return library, torch.ops.megakda_mc2_probe.baseline_output


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('eager', 'npugraph_ex'), default='npugraph_ex')
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument('--baseline-only', action='store_true')
    scope.add_argument('--rs-only', action='store_true', help='Run standalone CCU-MS RS for profiling')
    scope.add_argument('--accuracy-only', action='store_true',
                       help='Validate the three paths against independent CPU math and CPU RS')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--local-batch', type=int, choices=range(1, 17), default=8)
    parser.add_argument('--sequence', type=int, choices=(4, 8), default=8)
    parser.add_argument('--qkv-format', choices=('bf16', 'mx-e4m3', 'mx-e5m2'), default='bf16')
    parser.add_argument('--paired-mx-scale', action='store_true',
                        help='Pass the MX exponent bytes as [3*N*D, H/64, 2]')
    parser.add_argument('--task-profile', action='store_true',
                        help='Capture device Tasks for the compute+RS or standalone RS graphs')
    parser.add_argument('--task-ten-call-graph', action='store_true',
                        help='For --task-profile, capture ten logical calls in one graph replay per block')
    parser.add_argument('--diagnose-rs-mismatch', action='store_true',
                        help='Save first baseline partials and report CPU RS mismatches after the device checks')
    parser.add_argument('--share-ag-rs-group', action='store_true',
                        help='Run AllGather and all ReduceScatter paths on one HCCL process group')
    parser.add_argument('--require-visible-mapping', action='store_true',
                        help='Require an explicit device allocation and check the reserved-host resource limits')
    parser.add_argument('--accepted-tokens', type=int)
    args = parser.parse_args()
    if args.accepted_tokens is None:
        args.accepted_tokens = args.sequence
    if not 1 <= args.accepted_tokens <= args.sequence:
        parser.error('--accepted-tokens must be between 1 and --sequence')
    if args.paired_mx_scale and args.qkv_format == 'bf16':
        parser.error('--paired-mx-scale requires an MX QKV format')
    if args.rs_only and args.qkv_format != 'bf16':
        parser.error('--rs-only has no QKV projection')
    if args.task_profile and (args.mode != 'npugraph_ex' or args.accuracy_only):
        parser.error('--task-profile requires npugraph_ex and cannot be combined with --accuracy-only')
    if args.task_ten_call_graph and not args.task_profile:
        parser.error('--task-ten-call-graph requires --task-profile')
    if args.diagnose_rs_mismatch and not args.accuracy_only:
        parser.error('--diagnose-rs-mismatch requires --accuracy-only')
    if args.share_ag_rs_group and args.rs_only:
        parser.error('--share-ag-rs-group requires AllGather')
    return args


def visible_mapping(value, required):
    if not value:
        if required:
            raise RuntimeError('ASCEND_RT_VISIBLE_DEVICES is required for this reservation')
        return None
    ids = value.split(',')
    if len(ids) != TP or any(not x.isascii() or not x.isdigit() for x in ids):
        raise RuntimeError('Expected eight device IDs in ASCEND_RT_VISIBLE_DEVICES')
    allocated = list(map(int, ids))
    if len(set(allocated)) != TP:
        raise RuntimeError('Duplicate IDs in ASCEND_RT_VISIBLE_DEVICES')
    return allocated


def check_device(rank, allocated):
    acl = ctypes.CDLL('libascendcl.so')
    if allocated is not None:
        translate = acl.aclrtGetLogicDevIdByUserDevId
        translate.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)]
        translate.restype = ctypes.c_int
        logical = ctypes.c_int32()
        if translate(rank, ctypes.byref(logical)) or logical.value != allocated[rank]:
            raise RuntimeError(f'Rank {rank} device mapping differs from the assigned allocation')
    query = acl.aclrtGetDeviceInfo
    query.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
    query.restype = ctypes.c_int
    for attribute, expected in ((102, 32), (201, 64)):
        count = ctypes.c_int64()
        if query(rank, attribute, ctypes.byref(count)) or count.value != expected:
            raise RuntimeError(f'Rank {rank} expected device attribute {attribute}={expected}')


def main(args):
    MB, S = args.local_batch, args.sequence
    B, P = TP * MB, N * D
    allocated = visible_mapping(os.environ.get('ASCEND_RT_VISIBLE_DEVICES'), args.require_visible_mapping)
    if int(os.environ.get('WORLD_SIZE', '0')) != TP:
        raise RuntimeError('Expected eight torchrun ranks')
    if os.environ.get('TORCH_DEVICE_BACKEND_AUTOLOAD') != '0':
        raise RuntimeError('Set TORCH_DEVICE_BACKEND_AUTOLOAD=0 before torchrun')
    if args.require_visible_mapping:
        memory = next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()
                      if line.startswith('MemAvailable:'))
        output_parent = next(p for p in args.output_dir.resolve().parents if p.is_dir())
        output_free = shutil.disk_usage(output_parent).free
        cwd = Path.cwd()
        cwd_free = shutil.disk_usage(cwd).free
        resources = (f'host memory={memory} bytes; output disk={output_free} bytes ({output_parent}); '
                     f'working disk={cwd_free} bytes ({cwd})')
        if min(memory, output_free, cwd_free) < 16 * 1024**3:
            raise RuntimeError(f'Host memory and disk must meet the 16 GiB gate. {resources}')
        if os.environ.get('RANK') == '0':
            print(f'Host resource preflight passed. {resources}', flush=True)
    plugin = os.environ.get('HCCL_TUNER_PLUGIN')
    if not plugin or os.environ.get('HCCL_USE_NEW_SELECTOR') != '1':
        raise RuntimeError('Set HCCL_USE_NEW_SELECTOR=1 and HCCL_TUNER_PLUGIN to libmegakda_mc2_rs_tuner.so')
    import torch
    import torch.distributed as dist
    import torch_npu
    import cannbotdsl
    if not args.rs_only:
        from ops.commit_recurrent_kda import commit_recurrent_kda, commit_recurrent_kda_op
        from ops.mega_recurrent_kda import mega_recurrent_kda, mega_recurrent_kda_op
        # Retain the library until the last compiled graph has finished.
        baseline_graph_library, baseline_graph_output = register_baseline_graph_output(
            torch, mega_recurrent_kda_op, mega_recurrent_kda)

    rank = int(os.environ['RANK'])
    if rank != int(os.environ['LOCAL_RANK']) or not 0 <= rank < TP:
        raise RuntimeError('Expected a single host with local rank equal to rank')
    torch.npu.set_device(rank)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.set_num_threads(2)
    device = torch.device(f'npu:{rank}')
    check_device(rank, allocated)
    if args.require_visible_mapping and torch.npu.mem_get_info()[0] < 12 * 1024**3:
        raise RuntimeError('Expected at least 12 GiB available on the assigned card')
    stream = torch.npu.Stream()
    torch.npu.set_stream_limit(stream, cube_num=32, vector_num=64)
    torch.npu.set_stream(stream)
    dist.init_process_group('gloo', timeout=timedelta(minutes=5))
    hccl_config = {'hccl_buffer_size': 200, 'hccl_op_expansion_mode': 5}

    def new_hccl_group():
        options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
        options.hccl_config = hccl_config.copy()
        return dist.new_group(list(range(TP)), backend='hccl', pg_options=options)

    rs_group = new_hccl_group()
    rs_tuner = ScopedRSTuner(rs_group, device, B * S * H * 2, plugin)
    ag_group = None
    if not args.rs_only:
        ag_group = rs_group if args.share_ag_rs_group else new_hccl_group()
    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=False)
    dist.barrier()

    candidate = None
    mc2_ccu_layout = None
    native_report = args.output_dir.resolve() / f'native_runtime_rank_{rank}.json'
    if not (args.baseline_only or args.rs_only):
        os.environ['CANNBOTDSL_NATIVE_BINARY_REPORT'] = str(native_report)
        from ops.mega_recurrent_kda_mc2 import (
            clear_mega_recurrent_kda_mc2_cache, mega_recurrent_kda_mc2,
            prepare_mega_recurrent_kda_mc2,
        )
        candidate = mega_recurrent_kda_mc2
        candidate_module = sys.modules[candidate.__module__]
        layouts = getattr(candidate_module, '_COMPACT_S8_LAYOUTS', {
            getattr(candidate_module, '_COMPACT_B1_S8', None): 'compact_b1_s8',
        })
        mc2_ccu_layout = layouts.get((MB, S), getattr(candidate_module, '_STAGED_S8_LAYOUTS', {}).get((MB, S)))
    # Reuse the existing CCU-MS communicator for the fused RS.
    mc2_group = None if candidate is None else rs_group
    mc2_group_warmup = None
    identity = None
    if args.task_profile or args.accuracy_only:
        operators = None if args.rs_only else (commit_recurrent_kda, mega_recurrent_kda)
        if candidate is not None:
            operators += (candidate,)
        identity = runtime_identity(torch, torch_npu, cannbotdsl, plugin, operators=operators)
        rank_identities = [None] * TP
        dist.all_gather_object(rank_identities, identity)
        if any(item != identity for item in rank_identities):
            raise RuntimeError('The eight ranks resolved different runtime files or versions')

    def finish():
        evidence = rs_tuner.evidence()
        if candidate is not None:
            evidence['candidate_native'] = candidate_native_evidence(
                candidate, native_report, args.qkv_format)
            evidence['candidate_group_warmup'] = mc2_group_warmup
        with (args.output_dir / f'baseline_rs_rank_{rank}.json').open('x', encoding='utf-8') as out:
            json.dump({'rank': rank, 'shape': [TP, MB, S, N, D, H], **evidence}, out, indent=2)
        rs_tuner.close()
        if mc2_group is not None:
            clear_mega_recurrent_kda_mc2_cache(mc2_group)
        if ag_group is not None and ag_group is not rs_group:
            dist.destroy_process_group(ag_group)
        dist.destroy_process_group(rs_group)
        dist.destroy_process_group()

    def measure(names, calls, reset, post_warmup=None, *, task_host_starts=None):
        local = {name: [] for name in names}
        for block in range(BLOCKS):
            # Rotate all three positions; each path keeps its own previous state.
            for name in block_paths(names, block):
                if block == 0:
                    reset(name)
                dist.barrier()
                for _ in range(WARMUP):
                    output = calls[name]()
                torch.npu.synchronize()
                if post_warmup is not None:
                    post_warmup(name, output)
                dist.barrier()
                start, stop = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                wall = time.perf_counter()
                start.record()
                for call in range(CALLS):
                    if task_host_starts is not None:
                        label = f'megakda_task::{name}::{block}::{call}'
                        with torch.autograd.profiler.record_function(label):
                            if call == 0:
                                task_host_starts[name].append(time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW))
                            output = calls[name]()
                    else:
                        output = calls[name]()
                stop.record()
                torch.npu.synchronize()
                local[name].append([1000 * start.elapsed_time(stop) / CALLS,
                                    1e6 * (time.perf_counter() - wall) / CALLS])
        result = {}
        for name in names:
            ranks = [None] * TP
            dist.all_gather_object(ranks, local[name])
            result[name] = aggregate(ranks)
        return result

    def before_graph():
        import torchair
        import torchair.ge_concrete_graph.ge_converter.experimental.patch_for_hcom_allreduce  # noqa: F401
        torchair.patch_for_hcom()
        torch._dynamo.config.inline_inbuilt_nn_modules = False

    def measure_ten_task_blocks(calls, reset, task_host_starts):
        local = {name: [] for name in calls}
        outputs = {}
        for block in range(BLOCKS):
            for name in block_paths(list(calls), block):
                reset(name)
                dist.barrier()
                calls[name]()  # One replay warms all ten independent slots.
                torch.npu.synchronize()
                reset(name)
                dist.barrier()
                start, stop = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                wall = time.perf_counter()
                start.record()
                with torch.autograd.profiler.record_function(f'megakda_task_block::{name}::{block}'):
                    task_host_starts[name].append(time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW))
                    outputs[name] = calls[name]()
                stop.record()
                torch.npu.synchronize()
                local[name].append([1000 * start.elapsed_time(stop) / CALLS,
                                    1e6 * (time.perf_counter() - wall) / CALLS])
        result = {}
        for name in calls:
            ranks = [None] * TP
            dist.all_gather_object(ranks, local[name])
            result[name] = aggregate(ranks)
        return result, outputs

    def profile_tasks(calls, reset, post_warmup, *, standalone=False):
        names = list(calls)
        task_host_starts = {name: [] for name in names}
        profile_dir = args.output_dir / f'profile_rank_{rank}'
        config = torch_npu.profiler._ExperimentalConfig(
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1, data_simplification=False,
            aic_metrics=torch_npu.profiler.AiCMetrics.AiCoreNone,
            export_type=[torch_npu.profiler.ExportType.Text])
        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(profile_dir)),
            experimental_config=config,
        ):
            if args.task_ten_call_graph:
                # Capture every ten-call model while collection is active.
                # Keep first execution and its state checks outside timed blocks.
                for name in names:
                    reset(name)
                    dist.barrier()
                    initial_outputs = calls[name]()
                    torch.npu.synchronize()
                    post_warmup(name, initial_outputs)
                    del initial_outputs
                diagnostic, outputs = measure_ten_task_blocks(calls, reset, task_host_starts)
            else:
                diagnostic = measure(names, calls, reset, post_warmup, task_host_starts=task_host_starts)
        if args.task_ten_call_graph:
            for name in names:
                post_warmup(name, outputs[name])
        with (args.output_dir / f'host_block_entries_rank_{rank}.json').open('x', encoding='utf-8') as out:
            json.dump({'rank': rank, 'clock': 'CLOCK_MONOTONIC_RAW', 'unit': 'ns',
                       'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                       'starts': task_host_starts}, out, indent=2)
        if rank == 0:
            with (args.output_dir / 'task_profile.json').open('x', encoding='utf-8') as out:
                json.dump({'shape': [TP, MB, S, N, D, H], 'mode': 'npugraph_ex',
                           'qkv_format': args.qkv_format, 'paired_mx_scale': args.paired_mx_scale,
                           'scope': 'standalone_rs' if standalone else 'MegaKDA + complete RS, without Commit or AG',
                           'baseline_only': args.baseline_only,
                           'mc2_ccu_layout': mc2_ccu_layout,
                           'mc2_publication': ({'rows': 128, 'count': 2, 'chunks_per_publication': 2, 'data_tasks_per_call': 2, 'chunk_bytes': 114688}
                                                if mc2_ccu_layout == 'headstream_b4_s8_partial_m128_pair2data_p128' else
                                                {'rows': 128, 'count': 2, 'chunks_per_publication': 2,
                                                'data_tasks_per_call': 4, 'chunk_bytes': 114688}
                                               if mc2_ccu_layout in ('headstream_b4_s8_m128_p128', 'headstream_b4_s8_m256_p128') else
                                               {'rows': 256, 'count': 1, 'chunks_per_publication': 4,
                                                'data_tasks_per_call': 1, 'chunk_bytes': 114688}
                                               if mc2_ccu_layout == 'headstream_b4_s8_m256_prelaunch_single' else None),
                    'producer_mix_scope': ('complete MegaKDA producer and final CCU reader-finish wait'
                                                  if mc2_ccu_layout in ('headstream_b4_s8_partial_m128_pair2data_p128', 'headstream_b4_s8_m128_p128', 'headstream_b4_s8_m256_p128',
                                                                        'headstream_b4_s8_m256_prelaunch_single') else None),
                           'blocks': BLOCKS, 'warmup_per_block': WARMUP, 'calls_per_block': CALLS,
                           'capture_layout': ('ten_calls_one_graph' if args.task_ten_call_graph else
                                              'single_call_graph'),
                           'cache_policy': 'no explicit L2 eviction',
                           'block_path_order': [block_paths(names, block) for block in range(BLOCKS)],
                           'state_policy': (
                               ('fixed input; ten independent output destinations reset before warmup and measurement'
                                if standalone else 'ten independent mutable Conv/Replay sets and shared readonly '
                                'checkpoint; reset before warmup and measurement') if args.task_ten_call_graph else
                               ('fixed input; each call rewrites the output' if standalone else
                                'reset once before measured blocks; continuous Conv/Replay')),
                           'dsl_version': cannbotdsl.__version__, 'device_allocation': allocated,
                           'stream_quota': {'aic': 32, 'aiv': 64}, 'hccl_group_config': hccl_config,
                           'allgather_on_rs_group': None if standalone else args.share_ag_rs_group,
                           'hccl_tuner_plugin': plugin, 'runtime_identity': identity,
                           'diagnostic_event_wall': diagnostic}, out, indent=2)

    with torch.inference_mode():
        # Exact BF16 integer payload with distinct sources and destinations identifies
        # missing participants or wrong shards before measuring RS.
        rs_input = torch.empty((B*S, H), dtype=torch.bfloat16, device=device)
        rs_output = torch.empty((MB*S, H), dtype=torch.bfloat16, device=device)
        # Encode source, destination and the request slot. Every expected sum
        # is exactly representable in BF16, including the largest sum (260).
        request_bias = torch.arange(MB, device=device).repeat_interleave(S)
        for dest in range(TP):
            rs_input[dest*MB*S:(dest+1)*MB*S].copy_(
                (rank + 2*dest + request_bias).view(-1, 1).expand(MB*S, H))
        rs_expected = (28 + 16*rank + 8*request_bias).view(-1, 1)

        def rs_only():
            dist.reduce_scatter_tensor(rs_output, rs_input, group=rs_group)
            return rs_output

        def check_rs_group(group):
            rs_output.fill_(float('nan'))
            dist.reduce_scatter_tensor(rs_output, rs_input, group=group)
            if not bool((rs_output == rs_expected).all()):
                raise AssertionError('Eight-rank RS source, destination or request mapping is incorrect')

        for _ in range(3):
            check_rs_group(rs_group)
        if args.share_ag_rs_group:
            local_ag = torch.full((MB*S, H), rank + 1, device=device, dtype=torch.bfloat16)
            gathered_ag = torch.full_like(rs_input, float('nan'))
            dist.all_gather_into_tensor(gathered_ag, local_ag, group=ag_group)
            expected_ag = torch.arange(1, TP + 1, device=device).view(TP, 1, 1)
            if not bool((gathered_ag.view(TP, MB*S, H) == expected_ag).all()):
                raise AssertionError('AllGather on the shared HCCL group produced an incorrect rank shard')
            for _ in range(3):
                check_rs_group(rs_group)
            print(f'SHARED_HCCL_GROUP_AG_RS_OK rank={rank} group={rs_group.group_name}', flush=True)
            del local_ag, gathered_ag, expected_ag
        warmup_evidence = rs_tuner.evidence()
        if mc2_group is not None:
            mc2_group_warmup = warmup_evidence
        rs_results = {} if args.accuracy_only else measure(
            ['standalone_rs'], {'standalone_rs': rs_only}, lambda _: None)
        if args.rs_only:
            if args.task_profile:
                before_graph()

                def rs_graph(dst, src):
                    dist.reduce_scatter_tensor(dst, src, group=rs_group)
                    return dst

                def check_graph_rs(_, actual):
                    if not bool((actual == rs_expected).all()):
                        raise AssertionError('Captured RS did not rewrite the full expected shard')

                if args.task_ten_call_graph:
                    graph_outputs = tuple(torch.empty_like(rs_output) for _ in range(CALLS))

                    def rs_ten_graph(destinations, src):
                        return tuple(rs_graph(dst, src) for dst in destinations)

                    compiled_rs = torch.compile(rs_ten_graph, dynamic=False, fullgraph=True, backend='npugraph_ex',
                                                options={'frozen_parameter': True, 'static_kernel_compile': True})

                    def graph_call():
                        return compiled_rs(graph_outputs, rs_input)

                    def reset_graph_rs(_):
                        for dst in graph_outputs:
                            dst.fill_(float('nan'))
                        torch.npu.synchronize()

                    def check_profile_rs(name, outputs):
                        if len(outputs) != CALLS or len({t.data_ptr() for t in outputs}) != CALLS:
                            raise AssertionError('Ten standalone RS calls require ten distinct destinations')
                        for actual in outputs:
                            check_graph_rs(name, actual)
                else:
                    compiled_rs = torch.compile(rs_graph, dynamic=False, fullgraph=True, backend='npugraph_ex',
                                                options={'frozen_parameter': True, 'static_kernel_compile': True})

                    def graph_call():
                        return compiled_rs(rs_output, rs_input)

                    reset_graph_rs = lambda _: None
                    check_profile_rs = check_graph_rs

                for _ in range(3):
                    if args.task_ten_call_graph:
                        reset_graph_rs(None)
                    else:
                        rs_output.fill_(float('nan'))
                    check_profile_rs(None, graph_call())
                profile_tasks({'standalone_rs': graph_call}, reset_graph_rs, check_profile_rs, standalone=True)
                del compiled_rs
                torch._dynamo.reset()
                gc.collect()
                torch.npu.synchronize()
            if rank == 0:
                with (args.output_dir / 'result.json').open('x', encoding='utf-8') as out:
                    json.dump({'shape': [TP, MB, S, N, D, H], 'scope': 'eager RS only',
                               'reference_rs_us_user_reported': 37 if (MB, S) == (8, 8) else None,
                               'requested_hccl_engine': 'CCU_MS',
                               'input_bytes_per_rank': rs_input.numel() * rs_input.element_size(),
                               'output_bytes_per_rank': rs_output.numel() * rs_output.element_size(),
                               'hccl_tuner_plugin': os.environ.get('HCCL_TUNER_PLUGIN'),
                               'device_task_profile': 'task_profile.json' if args.task_profile else None,
                               'blocks': BLOCKS, 'warmup_per_block': WARMUP, 'calls_per_block': CALLS,
                               **rs_results}, out, indent=2)
            finish()
            return
        generator = torch.Generator(device='cpu')
        weights, cpu_weights = [], []
        fp8_dtype = {'bf16': None, 'mx-e4m3': torch.float8_e4m3fn,
                     'mx-e5m2': torch.float8_e5m2}[args.qkv_format]
        mx_qkv_cpu = exponents_cpu = mx_scale = None
        mx_groups = H // 32
        for i, shape in enumerate(((3*P, H), (D, H), (P, D), (N, H), (P, H), (H, P))):
            generator.manual_seed(20261030 + i + (0 if i == 1 else 100 * rank))
            weight = (torch.randn(shape, generator=generator) / math.sqrt(shape[1])).to(torch.bfloat16)
            if args.accuracy_only:
                cpu_weights.append(weight)
            if i == 0 and fp8_dtype is not None:
                exponents_cpu = (121 + torch.arange(mx_groups) % 3).to(torch.uint8)
                exponents_cpu = exponents_cpu.expand(shape[0], -1).contiguous()
                factor = torch.exp2(exponents_cpu.float() - 127)
                payload = weight.float().view(shape[0], mx_groups, 32) / factor.unsqueeze(-1)
                mx_qkv_cpu = payload.reshape(shape).to(fp8_dtype)
                del payload, factor
                weights.append(mx_qkv_cpu.view(torch.uint8).to(device).view(fp8_dtype))
                mx_scale = exponents_cpu.to(device)
                if args.paired_mx_scale:
                    mx_scale = mx_scale.view(shape[0], mx_groups // 2, 2)
            else:
                weights.append(torch_npu.npu_format_cast(weight.to(device), 29))
        if not args.accuracy_only:
            mx_qkv_cpu = exponents_cpu = None
        qkv, fa, fb, beta, gate, oproj = weights
        if args.mode == 'npugraph_ex':
            # Capture stages dynamic inputs in contiguous buffers. Keep the
            # read-only weights at their original physical layout and address.
            for weight in weights:
                torch._dynamo.mark_static_address(weight)
        generator.manual_seed(20271030 + rank)
        conv_weight = torch.empty((3, N, 4, D)).uniform_(-.5, .5, generator=generator).to(device, torch.bfloat16)
        norm = torch.ones(D, device=device)
        a_log = torch.empty(N).uniform_(1, 16, generator=generator).log().to(device)
        bias = torch.zeros((N, D), device=device)
        hidden = torch.randn((MB, S, H), generator=generator).to(device, torch.bfloat16)
        pool, capacity = B + 3, S + 2
        # Unique slots include valid block 0, leave three slots untouched and permute batch order.
        slots_cpu = (torch.arange(B, dtype=torch.int32) * 17) % B
        slots = slots_cpu.to(device)
        conv_counts = torch.full((B,), S, dtype=torch.int32, device=device)
        accepted = torch.zeros((B,), dtype=torch.int32, device=device)

        def graph_runs(layers):
            return {name: torch.compile(layer, dynamic=False, fullgraph=True, backend='npugraph_ex',
                        options={'frozen_parameter': True, 'static_kernel_compile': True})
                    for name, layer in layers.items()}

        class Fragment(torch.nn.Module):
            def __init__(self, operator=None, group_key=None, serial=False):
                super().__init__()
                self.operator = operator
                self.group_key = group_key
                self.serial = serial
                self.gathered = torch.empty((B, S, H), dtype=torch.bfloat16, device=device)
                self.local = torch.empty((MB*S, H), dtype=torch.bfloat16, device=device)
                self.gaps = []
                self.conv = self.pool((S+2, 3*P), torch.bfloat16, 32)
                self.checkpoint = self.pool((N, D, D), torch.float32, 64)
                self.u = self.pool((N, capacity, D), torch.float32, 96)
                self.k = self.pool((N, capacity, D), torch.float16, 128)
                self.decay = self.pool((N, capacity, D), torch.float32, 160)
                self.commit_stream = torch.npu.Stream()
                torch.npu.set_stream_limit(self.commit_stream, cube_num=32, vector_num=64)
                self.ready, self.committed = torch.npu.Event(), torch.npu.Event()

            def pool(self, shape, dtype, gap):
                if not args.accuracy_only:
                    return torch.zeros((pool, *shape), dtype=dtype, device=device)
                payload = math.prod(shape)
                storage = torch.full((pool, payload + gap), 43, dtype=dtype, device=device)
                stride = (payload + gap, *(math.prod(shape[i+1:]) for i in range(len(shape))))
                view = storage.as_strided((pool, *shape), stride)
                view.zero_()
                self.gaps.append(storage[:, payload:])
                return view

            def state(self):
                return self.conv, self.checkpoint, self.u, self.k, self.decay

            def forward(self, x, counts, replay_counts, state_indices, scale_bytes, gathered=None):
                compiling = torch.compiler.is_compiling()
                gathered = self.gathered if gathered is None else gathered
                self.ready.record()
                with torch.npu.stream(self.commit_stream):
                    self.ready.wait()
                    commit = commit_recurrent_kda_op if compiling else commit_recurrent_kda
                    commit(self.checkpoint, self.u, self.k, self.decay, replay_counts, state_indices)
                    self.committed.record()
                dist.all_gather_into_tensor(gathered, x, group=ag_group)
                self.committed.wait()
                return self.compute_rs(gathered, counts, state_indices, scale_bytes)

            def compute_rs(self, gathered, counts, state_indices, scale_bytes, *, state=None, rs_dst=None):
                state = self.state() if state is None else state
                inputs = (gathered, qkv, fa, fb, beta, gate, norm, oproj, conv_weight, *state,
                          state_indices, counts, a_log, bias, D**-.5, -5., 1e-5)
                if self.operator is not None:
                    output, *states = self.operator(
                        *inputs, mx_scale=scale_bytes, group=self.group_key, serial=self.serial)
                    if output.shape != (MB, S, H) or output.dtype != torch.bfloat16:
                        raise RuntimeError(f'MC2 must return a local BF16 shard of shape {(MB, S, H)}')
                    if args.accuracy_only and not torch.compiler.is_compiling():
                        for actual, expected in zip(states, (self.conv, self.u, self.k, self.decay)):
                            if actual.data_ptr() != expected.data_ptr():
                                raise AssertionError('MC2 writable state did not retain its input alias')
                    return output
                if torch.compiler.is_compiling():
                    partial = baseline_graph_output(*inputs, mx_scale=scale_bytes)
                else:
                    partial, _, _, _, _ = mega_recurrent_kda(*inputs, mx_scale=scale_bytes)
                if args.diagnose_rs_mismatch and not torch.compiler.is_compiling():
                    self.diagnostic_partial = partial
                rs_dst = self.local if rs_dst is None else rs_dst
                dist.reduce_scatter_tensor(rs_dst, partial.view(B*S, H), group=rs_group)
                return rs_dst.view(MB, S, H)

        class ComputeRS(torch.nn.Module):
            def __init__(self, layer):
                super().__init__()
                self.layer = layer

            def forward(self, counts, state_indices, scale_bytes, gathered=None):
                gathered = self.layer.gathered if gathered is None else gathered
                return self.layer.compute_rs(gathered, counts, state_indices, scale_bytes)

        class TenComputeRS(torch.nn.Module):
            def __init__(self, layer):
                super().__init__()
                self.layer = layer
                states, destinations = [], []
                for call in range(CALLS):
                    mutable = []
                    for name in ('conv', 'u', 'k', 'decay'):
                        initial = getattr(layer, name)
                        value = initial if call == 0 else torch.empty_like(initial)
                        self.register_buffer(f'{name}_{call}', value)
                        mutable.append(value)
                    states.append(tuple(mutable))
                    dst = None
                    if layer.operator is None:
                        dst = layer.local if call == 0 else torch.empty_like(layer.local)
                        self.register_buffer(f'rs_dst_{call}', dst)
                    destinations.append(dst)
                self.states = tuple(states)
                self.destinations = tuple(destinations)

            def reset_for_replay(self):
                for mutable in self.states:
                    for tensor in mutable:
                        tensor.zero_()
                for dst in self.destinations:
                    if dst is not None:
                        dst.fill_(float('nan'))
                torch.npu.synchronize()

            def forward(self, counts, state_indices, scale_bytes):
                outputs = []
                for (conv, u, k, decay), dst in zip(self.states, self.destinations):
                    outputs.append(self.layer.compute_rs(
                        self.layer.gathered, counts, state_indices, scale_bytes,
                        state=(conv, self.layer.checkpoint, u, k, decay), rs_dst=dst))
                return tuple(outputs)

        layers = {'mega_plus_ccu_rs': Fragment().eval()}
        if candidate is not None:
            group_key = prepare_mega_recurrent_kda_mc2(mc2_group, layers['mega_plus_ccu_rs'].gathered)
            if mc2_ccu_layout == 'headstream_b4_s8_partial_m128_pair2data_p128':
                assert (MB, S) == (4, 8)
                binding = candidate_module._BINDINGS[group_key]
                query = binding.lib.mc2_column_resources
                query.argtypes = [ctypes.c_void_p]
                query.restype = ctypes.c_char_p
                resource = json.loads(query(binding.plan))
                assert resource['paired_b4_publications'] is True
                assert resource['producer_ready_in_data'] is True
                assert resource['peer_sources_prepared'] is True and resource['peer_sources_epoch']
                assert resource['reader_barrier_inline'] is True
                assert resource['last_data_reader_barrier_inline'] is False
                assert resource['local_first_data_done_base'] == 'flags' and resource['local_first_data_done_byte_offset'] == 128
                assert [resource[k] for k in ('data_fanout','combined_data_fanout','data_iterations','data_tasks_per_call','data_iteration_bytes')] == [56,112,1,2,229376]
                assert [resource[k] for k in ('publication_rows','publication_count','chunks_per_publication','chunk_bytes')] == [128,2,2,114688]
                names = ('loop','buffer','variable','address','event','mission','instruction')
                cap, ctl, a, b, data, combined = [resource[k] for k in ('capacity','control_request','data0_request','data1_request','data_request','combined_concurrent_request')]
                for counts in (cap, ctl, a, b, data, combined):
                    assert set(counts) == set(names) and all(type(counts[k]) is int and counts[k] >= 0 for k in names)
                assert all(ctl[k] == 0 and data[k] == a[k]+b[k] and combined[k] == data[k] for k in names)
                assert all(combined[k] <= cap[k] for k in names[:-1])
                for counts in (a,b):
                    assert [counts[k] for k in ('loop','buffer','event','mission')] == [56,448,56,1]
                assert resource['data_request_kind'] == 'sum_of_two_concurrent_programs'
                assert resource['capacity_kind'] == 'instance_reserved_total_not_remaining'
                assert resource['instructions_checked_during_registration'] is True
                with (args.output_dir / f'ccu_paired_resources_rank_{rank}.json').open('x') as out:
                    json.dump(resource, out, indent=2)
            elif mc2_ccu_layout == 'headstream_b4_s8_m256_prelaunch_single':
                assert (MB, S) == (4, 8)
                binding = candidate_module._BINDINGS[group_key]
                query = binding.lib.mc2_column_resources
                query.argtypes = [ctypes.c_void_p]
                query.restype = ctypes.c_char_p
                resource = json.loads(query(binding.plan))
                assert resource['producer_ready_in_data'] is True
                assert resource['peer_sources_prepared'] is True and resource['peer_sources_epoch']
                assert resource['reader_barrier_inline'] is True
                assert resource['last_data_reader_barrier_inline'] is False
                assert [resource[k] for k in ('data_fanout','data_iterations','data_iteration_bytes')] == [112,1,458752]
                assert [resource[k] for k in ('publication_rows','publication_count','chunks_per_publication','chunk_bytes')] == [256,1,4,114688]
                with (args.output_dir / f'ccu_prelaunch_resources_rank_{rank}.json').open('x') as out:
                    json.dump(resource, out, indent=2)
            elif S == 4 and mc2_ccu_layout == f'compact_b{MB}_s4_inline_finish':
                assert 1 <= MB <= 8
                binding = candidate_module._BINDINGS[group_key]
                query = binding.lib.mc2_column_resources
                query.argtypes = [ctypes.c_void_p]
                query.restype = ctypes.c_char_p
                resource = json.loads(query(binding.plan))
                assert resource['producer_ready_in_data'] is False
                assert resource['peer_sources_prepared'] is True and resource['peer_sources_epoch']
                assert resource['reader_barrier_inline'] is True
                assert resource['last_data_reader_barrier_inline'] is False
                assert [resource[k] for k in ('data_fanout','data_iterations','data_iteration_bytes')] == [14*MB,1,57344*MB]
                assert [resource[k] for k in ('publication_rows','publication_count','chunks_per_publication','chunk_bytes')] == [128,(MB+3)//4,4,57344]
                for k in ('loop','buffer','variable','address','event','mission'):
                    assert resource['control_request'][k]+resource['data_request'][k] == resource['combined_concurrent_request'][k] <= resource['capacity'][k]
                with (args.output_dir / f'ccu_compact_s4_resources_rank_{rank}.json').open('x') as out:
                    json.dump(resource, out, indent=2)
            elif mc2_ccu_layout in ('compact_b3_s8_single_base_inline_finish','compact_b4_s8_single_base_inline_finish','compact_b5_s8_two_pass_inline_finish'):
                assert S == 8 and MB in (3,4,5)
                fanout,iterations=(70,2) if MB==5 else (28*MB,1)
                binding = candidate_module._BINDINGS[group_key]
                query = binding.lib.mc2_column_resources
                query.argtypes = [ctypes.c_void_p]
                query.restype = ctypes.c_char_p
                resource = json.loads(query(binding.plan))
                assert resource['producer_ready_in_data'] is False
                assert resource['peer_sources_prepared'] is True and resource['peer_sources_epoch']
                assert resource['reader_barrier_inline'] is True
                assert resource['last_data_reader_barrier_inline'] is False
                assert [resource[k] for k in ('data_fanout','data_iterations','data_iteration_bytes')] == [fanout,iterations,fanout*4096]
                assert [resource[k] for k in ('publication_rows','publication_count','chunks_per_publication','chunk_bytes')] == [64,MB,1,114688]
                with (args.output_dir / f'ccu_compact_resources_rank_{rank}.json').open('x') as out:
                    json.dump(resource, out, indent=2)
            elif (MB, S) == (4, 8):
                binding = candidate_module._BINDINGS[group_key]
                query = binding.lib.mc2_column_resources
                query.argtypes = [ctypes.c_void_p]
                query.restype = ctypes.c_char_p
                resource = json.loads(query(binding.plan))
                assert mc2_ccu_layout in ('headstream_b4_s8_m128_p128', 'headstream_b4_s8_m256_p128')
                assert resource['peer_sources_prepared'] is False
                assert not resource['peer_sources_epoch']
                assert resource['reader_barrier_inline'] is False
                assert [resource[k] for k in ('data_fanout', 'data_iterations', 'data_iteration_bytes')] == [28, 1, 114688]
                assert [resource[k] for k in ('publication_rows', 'publication_count', 'chunks_per_publication', 'chunk_bytes')] == [128, 2, 2, 114688]
                with (args.output_dir / f'ccu_publication_resources_rank_{rank}.json').open('x') as out:
                    json.dump(resource, out, indent=2)
            elif mc2_ccu_layout == 'staged_b3_s8_last_data_inline_finish':
                assert (MB, S) == (3, 8)
                binding = candidate_module._BINDINGS[group_key]
                query = binding.lib.mc2_column_resources
                query.argtypes = [ctypes.c_void_p]
                query.restype = ctypes.c_char_p
                resource = json.loads(query(binding.plan))
                assert resource['last_data_reader_barrier_inline'] is True
                assert resource['peer_sources_prepared'] is False
                assert [resource[k] for k in ('data_fanout', 'data_iterations', 'data_iteration_bytes')] == [28, 1, 114688]
                with (args.output_dir / f'ccu_last_data_inline_resources_rank_{rank}.json').open('x') as out:
                    json.dump(resource, out, indent=2)
            layers['mega_mc2_serial'] = Fragment(candidate, group_key, serial=True).eval()
            layers['mega_mc2'] = Fragment(candidate, group_key).eval()

        if args.accuracy_only:
            from megakda_mc2_reference import commit_reference, megakda_bsh_reference, reduce_scatter_reference

            def cpu_copy(value):
                return value.detach().to('cpu', copy=True)

            cpu_hidden = hidden.cpu()
            cpu_hidden_inputs = (cpu_hidden, (cpu_hidden.float() * -.625).to(torch.bfloat16))
            hidden_inputs = (hidden, cpu_hidden_inputs[1].to(device))
            cpu_slot_inputs = (slots_cpu, slots_cpu.roll(1))
            slot_inputs = (slots, cpu_slot_inputs[1].to(device))
            scale_inputs = (None, None) if mx_scale is None else (mx_scale, mx_scale.clone())
            gathered_inputs = []
            for value in cpu_hidden_inputs:
                source = value.float()
                rank_inputs = [torch.empty_like(source) for _ in range(TP)]
                dist.all_gather(rank_inputs, source)
                gathered_inputs.append(torch.cat(rank_inputs).to(torch.bfloat16))
            wqkv_cpu, wa_cpu, wb_cpu, wbeta_cpu, wz_cpu, wo_cpu = cpu_weights
            conv_weight_cpu, norm_cpu = cpu_copy(conv_weight), cpu_copy(norm)
            a_log_cpu, bias_cpu = cpu_copy(a_log), cpu_copy(bias)
            checked = {'eager': (layers, layers)}
            if args.mode == 'npugraph_ex':
                from torch._dynamo.utils import counters as dynamo_counters

                before_graph()
                graph_layers = {
                    name: Fragment(layer.operator, layer.group_key, layer.serial).eval()
                    for name, layer in layers.items()
                }
                checked[args.mode] = (graph_layers, graph_runs(graph_layers))
            # Rebind the post-AG tensor passed to MegaKDA itself, as well as
            # the local hidden input. Keep separate work buffers for each path.
            gathered_buffers = {
                (mode, name): (layer.gathered, torch.empty_like(layer.gathered))
                for mode, (mode_layers, _) in checked.items()
                for name, layer in mode_layers.items()
            }
            reference = [cpu_copy(tensor) for tensor in layers['mega_plus_ccu_rs'].state()]
            for tensor in reference:
                tensor[B:].fill_(.125)
            for tensor in reference[2:]:
                tensor[:, :, S:].fill_(.25)
            for mode_layers, _ in checked.values():
                for layer in mode_layers.values():
                    for actual, initial in zip(layer.state(), reference):
                        actual.copy_(initial)
            torch.npu.synchronize()
            outputs = {}
            # Keep both input addresses alive and alternate between them during capture/replay.
            count_inputs = (conv_counts, conv_counts.clone())
            accepted_inputs = (accepted, accepted.clone())
            for pair in (hidden_inputs, slot_inputs, count_inputs, accepted_inputs, scale_inputs,
                         *gathered_buffers.values()):
                if pair[0] is not None and pair[0].data_ptr() == pair[1].data_ptr():
                    raise AssertionError('Dynamic input fixture must use two different device addresses')
            indices_cpu = torch.arange(B, dtype=torch.int32)
            checks, queued_checks, readonly_checks = [], [], []
            diagnostic_failures = [] if args.diagnose_rs_mismatch else None
            output_atol = 5e-5 if (MB, S) == (1, 8) else .005
            diagnostic_cpu_partial = None

            def prepare_step(step):
                nonlocal diagnostic_cpu_partial
                bank = step % 2
                step_slots = cpu_slot_inputs[bank]
                conv_cpu = (indices_cpu + step) % (S + 2) - 1
                accepted_cpu = torch.zeros_like(indices_cpu) if step == 0 else (
                    (indices_cpu + 2 * step) % (args.accepted_tokens + 1))
                count_inputs[bank].copy_(conv_cpu)
                accepted_inputs[bank].copy_(accepted_cpu)
                current_scale = scale_inputs[bank]
                effective_qkv = wqkv_cpu
                if current_scale is not None:
                    step_exponents = exponents_cpu + step
                    current_scale.copy_(step_exponents.reshape(current_scale.shape))
                    factor = torch.exp2(step_exponents.float() - 127)
                    effective_qkv = (mx_qkv_cpu.float().view(3 * P, mx_groups, 32)
                                     * factor.unsqueeze(-1)).reshape(3 * P, H).to(torch.bfloat16)
                reference[1] = commit_reference(reference[1], *reference[2:], accepted_cpu, step_slots)
                reference_arguments = (
                    gathered_inputs[bank], effective_qkv, wa_cpu, wb_cpu, wbeta_cpu, wz_cpu, norm_cpu, wo_cpu,
                    conv_weight_cpu, *reference, step_slots, conv_cpu, a_log_cpu, bias_cpu,
                    D**-.5, -5., 1e-5)
                partial_cpu, conv_cpu_after, *records_cpu = megakda_bsh_reference(reference_arguments)
                if args.diagnose_rs_mismatch and step == 0:
                    diagnostic_cpu_partial = partial_cpu
                reference[0], reference[2:] = conv_cpu_after, records_cpu
                return bank, reduce_scatter_reference(partial_cpu, rank, TP, dist)

            def run_arguments(mode, name, bank):
                return (hidden_inputs[bank], count_inputs[bank], accepted_inputs[bank], slot_inputs[bank],
                        scale_inputs[bank], gathered_buffers[mode, name][bank])

            def check_reference_state(layer, label):
                for pos, (actual, expected) in enumerate(zip(layer.state(), reference)):
                    tensor = actual.cpu()
                    tolerance = 1e-6 if pos == 1 else .005
                    torch.testing.assert_close(tensor, expected, rtol=tolerance, atol=tolerance,
                                               msg=lambda brief: f'{label}, state {pos}: {brief}')
                    torch.testing.assert_close(tensor[B:], expected[B:], rtol=0, atol=0)
                    if pos >= 2:
                        torch.testing.assert_close(tensor[:, :, S:], expected[:, :, S:], rtol=0, atol=0)
                if any(not bool((gap == 43).all()) for gap in layer.gaps):
                    raise AssertionError(f'{label}: a physical stride-0 gap was overwritten')

            def record_rs_diagnostic(layer, actual_output, expected_output):
                npu_partial = layer.diagnostic_partial.cpu()
                del layer.diagnostic_partial
                same_source_rs = reduce_scatter_reference(npu_partial, rank, TP, dist)
                evidence = {
                    'npu_partial': npu_partial, 'cpu_partial': diagnostic_cpu_partial,
                    'npu_rs': actual_output, 'cpu_rs_from_npu_partial': same_source_rs,
                    'cpu_rs_from_cpu_partial': expected_output,
                }
                with (args.output_dir / f'baseline-rs-inputs-rank-{rank}.pt').open('xb') as out:
                    torch.save(evidence, out)
                pairs = {
                    'oproj': (npu_partial, diagnostic_cpu_partial),
                    'same_input_rs': (actual_output, same_source_rs),
                    'combined': (actual_output, expected_output),
                }
                diagnostic = {}
                for name, (actual, expected) in pairs.items():
                    finite = torch.isfinite(actual) & torch.isfinite(expected)
                    error = (actual.float() - expected.float()).abs()
                    diagnostic[name] = {
                        'elements': actual.numel(), 'nonfinite': int((~finite).sum()),
                        'mismatched_values': int((actual != expected).sum()),
                        'outside_existing_tol': int((~torch.isclose(
                            actual, expected, rtol=.005, atol=output_atol)).sum()),
                        'max_abs_finite': float(error[finite].max()) if bool(finite.any()) else None,
                    }
                with (args.output_dir / f'baseline-rs-diagnostic-rank-{rank}.json').open('x', encoding='utf-8') as out:
                    json.dump(diagnostic, out, indent=2)
                print(f'BASELINE_RS_DIAGNOSTIC rank={rank} {json.dumps(diagnostic)}', flush=True)
                dist.barrier()

            last_expected_output = None
            for step in range(4):
                bank, expected_output = prepare_step(step)
                for previous in outputs.values():
                    previous.fill_(float('nan'))
                torch.npu.synchronize()
                if last_expected_output is not None and torch.equal(expected_output, last_expected_output):
                    raise AssertionError(f'Step {step}: CPU reference cannot distinguish the switched inputs')
                last_expected_output = expected_output
                for mode, (mode_layers, runners) in checked.items():
                    for name, run in runners.items():
                        layer = mode_layers[name]
                        before = None if mode == 'eager' else dynamo_counters['stats']['unique_graphs']
                        output = run(*run_arguments(mode, name, bank))
                        outputs[mode, name] = output
                        torch.npu.synchronize()
                        new_graphs = None if before is None else dynamo_counters['stats']['unique_graphs'] - before
                        if step and new_graphs:
                            raise AssertionError(f'{mode}/{name}: recompilation after switching input addresses at step {step}')
                        actual_output = output.cpu()
                        if args.diagnose_rs_mismatch and step == 0 and mode == 'eager' and name == 'mega_plus_ccu_rs':
                            record_rs_diagnostic(layer, actual_output, expected_output)
                        check_cpu_rs(torch, actual_output, expected_output, output_atol,
                                     f'{mode}/{name} step {step} CPU RS', diagnostic_failures)
                        check_reference_state(layer, f'{mode}/{name} step {step}')
                        checks.append({'mode': mode, 'path': name, 'step': step,
                                       'input_bank': bank, 'new_dynamo_graphs': new_graphs,
                                       'output_max_abs_error': float((actual_output.float() - expected_output.float()).abs().max()),
                                       'pa_indices_include_block_zero': bool((cpu_slot_inputs[bank] == 0).any())})
                    a = outputs[mode, 'mega_mc2_serial']
                    b = outputs[mode, 'mega_mc2']
                    torch.testing.assert_close(a.cpu(), b.cpu(), rtol=0, atol=0)
                    for a, b in zip(mode_layers['mega_mc2_serial'].state(), mode_layers['mega_mc2'].state()):
                        torch.testing.assert_close(a.cpu(), b.cpu(), rtol=0, atol=0)
            if args.mode == 'npugraph_ex' and not any(c['new_dynamo_graphs'] for c in checks):
                raise AssertionError('No Dynamo graph compilation was observed in the accuracy run')

            # Queue two calls on the same stream before waiting. Preserve the
            # first output before an allocator or captured graph reuses it.
            queued_reference = [prepare_step(step) for step in (4, 5)]
            if torch.equal(queued_reference[0][1], queued_reference[1][1]):
                raise AssertionError('CPU reference cannot distinguish the two queued calls')
            torch.npu.synchronize()
            for mode, (mode_layers, runners) in checked.items():
                queued_outputs = {}
                for name, run in runners.items():
                    before = None if mode == 'eager' else dynamo_counters['stats']['unique_graphs']
                    fresh_output = mode == 'eager' and name != 'mega_plus_ccu_rs'
                    queued = []
                    for bank, _ in queued_reference:
                        output = run(*run_arguments(mode, name, bank))
                        queued.append(output if fresh_output else output.clone())
                    torch.npu.synchronize()
                    if before is not None and dynamo_counters['stats']['unique_graphs'] != before:
                        raise AssertionError(f'{mode}/{name}: queued calls triggered Dynamo recompilation')
                    if fresh_output and queued[0].data_ptr() == queued[1].data_ptr():
                        raise AssertionError(f'{mode}/{name}: two live RS outputs share the same address')
                    queued_outputs[name] = [value.cpu() for value in queued]
                    for (bank, expected), actual in zip(queued_reference, queued_outputs[name]):
                        check_cpu_rs(torch, actual, expected, output_atol,
                                     f'{mode}/{name} queued bank {bank} CPU RS', diagnostic_failures)
                    check_reference_state(mode_layers[name], f'{mode}/{name} after queued calls')
                    queued_checks.append({'mode': mode, 'path': name, 'calls_before_sync': len(queued),
                                          'original_outputs_checked': fresh_output})
                for a, b in zip(queued_outputs['mega_mc2_serial'], queued_outputs['mega_mc2']):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                for a, b in zip(mode_layers['mega_mc2_serial'].state(), mode_layers['mega_mc2'].state()):
                    torch.testing.assert_close(a.cpu(), b.cpu(), rtol=0, atol=0)

            del run
            del output, queued
            outputs.clear()
            bank = queued_reference[-1][0]
            for mode, (mode_layers, _) in checked.items():
                readonly = {name: ComputeRS(layer).eval() for name, layer in mode_layers.items()}
                if mode != 'eager':
                    readonly = graph_runs(readonly)
                for name, layer in mode_layers.items():
                    before = layer.checkpoint.clone()
                    result = readonly[name](count_inputs[bank], slot_inputs[bank], scale_inputs[bank],
                                            gathered_buffers[mode, name][bank])
                    torch.npu.synchronize()
                    if not torch.equal(layer.checkpoint, before):
                        raise AssertionError(f'{mode}/{name}: producer modified its read-only checkpoint')
                    if not bool(torch.isfinite(result).all()):
                        raise AssertionError(f'{mode}/{name}: nonfinite output from compute+RS')
                    if any(not bool((gap == 43).all()) for gap in layer.gaps):
                        raise AssertionError(f'{mode}/{name}: compute+RS overwrote a stride-0 gap')
                    readonly_checks.append({'mode': mode, 'path': name, 'checkpoint_bitwise_unchanged': True})
                    del before, result
                readonly.clear()
            record_name = f'accuracy_rank_{rank}.json'
            if diagnostic_failures is not None:
                failures_by_rank = [None] * TP
                dist.all_gather_object(failures_by_rank, len(diagnostic_failures))
                if any(failures_by_rank):
                    record_name = f'accuracy_failed_rank_{rank}.json'
            with (args.output_dir / record_name).open('x', encoding='utf-8') as out:
                json.dump({'rank': rank, 'shape': [TP, MB, S, N, D, H],
                           'qkv_format': args.qkv_format,
                           'allgather_on_rs_group': args.share_ag_rs_group,
                           'runtime_identity': identity,
                           'mx_scale_layout': None if mx_scale is None else list(mx_scale.shape),
                           'alternating_scale_exponents': mx_scale is not None,
                           'dynamic_input_addresses': 'two live banks, alternating 0/1/0/1',
                           'dynamo_recompile_after_first_step_rejected': args.mode == 'npugraph_ex',
                           'cpu_reference': 'pinned MegaKDA FP64 and CPU FP64 rank reduction',
                           'checks': checks, 'queued_checks': queued_checks,
                           'readonly_checks': readonly_checks,
                           'cpu_rs_failures': diagnostic_failures or []}, out, indent=2)
            dist.barrier()
            for _, runners in checked.values():
                if runners is not layers:
                    runners.clear()
            torch._dynamo.reset()
            gc.collect()
            torch.npu.synchronize()
            finish()
            if record_name.startswith('accuracy_failed_'):
                raise AssertionError(f'CPU RS tolerance failed, mismatch checks by rank: {failures_by_rank}')
            return

        def reset(name):
            for tensor in layers[name].state():
                tensor.zero_()
            torch.npu.synchronize()

        def check_state(name, out):
            check_state_values(name, out, layers[name].state())

        def check_state_values(name, out, state):
            conv, checkpoint, u, k, decay = state
            for tensor in (out, *state):
                if not bool(torch.isfinite(tensor).all()):
                    raise AssertionError(f'{name}: nonfinite output or state')
            for tensor in state:
                if bool(torch.count_nonzero(tensor[B:])):
                    raise AssertionError(f'{name}: wrote an unselected PA block')
            for tensor in (u, k, decay):
                if bool(torch.count_nonzero(tensor[:, :, S:])):
                    raise AssertionError(f'{name}: wrote the replay capacity tail')
            if not bool(torch.count_nonzero(conv[0])) or not bool(torch.count_nonzero(u[0])):
                raise AssertionError(f'{name}: valid block 0 was not written')

        def validate(runs):
            for name in layers:
                reset(name)
            returned = {}
            for step in range(4):
                accepted.fill_(0 if step == 0 else args.accepted_tokens)
                if step:
                    for previous in returned.values():
                        previous.fill_(float('nan'))
                    torch.npu.synchronize()
                for name, run in runs.items():
                    layer = layers[name]
                    old_state = layer.checkpoint.cpu().clone()
                    count = 0 if step == 0 else args.accepted_tokens
                    if count:
                        u, k, decay = (x[:B].cpu() for x in (layer.u, layer.k, layer.decay))
                        expected = old_state[:B].clone()
                        for token in range(count):
                            expected = expected * decay[:, :, token].unsqueeze(-2) + (
                                u[:, :, token].unsqueeze(-1) * k[:, :, token].float().unsqueeze(-2))
                        old_state[:B] = expected
                    returned[name] = run(hidden, conv_counts, accepted, slots, mx_scale)
                    torch.npu.synchronize()
                    check_state(name, returned[name])
                    torch.testing.assert_close(layer.checkpoint.cpu(), old_state, rtol=1e-6, atol=1e-6)
                if candidate is not None:
                    original = 'mega_plus_ccu_rs'
                    serial = 'mega_mc2_serial'
                    overlap = 'mega_mc2'
                    torch.testing.assert_close(returned[serial].cpu(), returned[original].cpu(),
                                               rtol=.005, atol=.005)
                    torch.testing.assert_close(returned[overlap].cpu(), returned[serial].cpu(),
                                               rtol=0, atol=0)
                    for base, fused, actual in zip(layers[original].state(), layers[serial].state(),
                                                   layers[overlap].state()):
                        torch.testing.assert_close(fused.cpu(), base.cpu(), rtol=.005, atol=.005)
                        torch.testing.assert_close(actual.cpu(), fused.cpu(), rtol=0, atol=0)

        validate(layers)
        if candidate is not None:
            candidate_native_evidence(candidate, native_report, args.qkv_format)
        runs = dict(layers)
        if args.mode == 'npugraph_ex':
            before_graph()
            runs = graph_runs(layers)
            validate(runs)
        accepted.fill_(args.accepted_tokens)
        calls = {name: (lambda run=run: run(hidden, conv_counts, accepted, slots, mx_scale))
                 for name, run in runs.items()}
        fragment = measure(list(layers), calls, reset, check_state)
        if args.task_profile:
            task_runs = {}
            task_layers = {}

            def reset_ten_task_states(name):
                task_layers[name].reset_for_replay()

            def check_ten_task_states(name, outputs):
                task_layer = task_layers[name]
                if len(outputs) != CALLS or len({t.data_ptr() for t in outputs}) != CALLS:
                    raise AssertionError(f'{name}: ten Task graph outputs must have distinct storage')
                if len({t.data_ptr() for slot in task_layer.states for t in slot}) != 4 * CALLS:
                    raise AssertionError(f'{name}: mutable Conv/Replay storage overlaps between logical calls')
                checkpoint = task_layer.layer.checkpoint
                if bool(torch.count_nonzero(checkpoint)):
                    raise AssertionError(f'{name}: shared readonly checkpoint changed')
                for index, (out, (conv, u, k, decay)) in enumerate(zip(outputs, task_layer.states)):
                    check_state_values(f'{name}[{index}]', out, (conv, checkpoint, u, k, decay))

            for name, layer in layers.items():
                # Populate graph input outside the measured compute+RS scope.
                dist.all_gather_into_tensor(layer.gathered, hidden, group=ag_group)
                reset(name)
                task_layers[name] = (TenComputeRS(layer) if args.task_ten_call_graph else ComputeRS(layer)).eval()
                if args.task_ten_call_graph:
                    reset_ten_task_states(name)
                task_runs[name] = torch.compile(
                    task_layers[name], dynamic=False, fullgraph=True, backend='npugraph_ex',
                    options={'frozen_parameter': True, 'static_kernel_compile': True})
                if not args.task_ten_call_graph:
                    task_output = task_runs[name](conv_counts, slots, mx_scale)
                    torch.npu.synchronize()
                    del task_output
            task_calls = {name: (lambda run=run: run(conv_counts, slots, mx_scale))
                          for name, run in task_runs.items()}
            profile_tasks(task_calls, reset_ten_task_states if args.task_ten_call_graph else reset,
                          check_ten_task_states if args.task_ten_call_graph else check_state)
            task_runs.clear()
            task_calls.clear()
            task_layers.clear()
        if rank == 0:
            with (args.output_dir / 'result.json').open('x', encoding='utf-8') as out:
                json.dump({'shape': [TP, MB, S, N, D, H], 'fragment_mode': args.mode,
                           'qkv_format': args.qkv_format, 'paired_mx_scale': args.paired_mx_scale,
                           'allgather_on_rs_group': args.share_ag_rs_group,
                           'reference_rs_us_user_reported': 37 if (MB, S) == (8, 8) else None,
                           'requested_hccl_engine': 'CCU_MS',
                           'dsl_version': cannbotdsl.__version__, 'dsl_module': cannbotdsl.__file__,
                           'mega_module': inspect.getfile(mega_recurrent_kda),
                           'candidate_module': inspect.getfile(candidate) if candidate else None,
                           'hccl_tuner_plugin': os.environ.get('HCCL_TUNER_PLUGIN'),
                           'actual_engine_and_device_task_duration': 'requires msprof or HCCL trace audit',
                           'standalone_rs_scope': 'eager RS only',
                           'rs_input_bytes_per_rank': rs_input.numel() * rs_input.element_size(),
                           'rs_output_bytes_per_rank': rs_output.numel() * rs_output.element_size(),
                           'fragment_scope': 'Commit + AG + latest MegaKDA + RS',
                           'blocks': BLOCKS, 'warmup_per_block': WARMUP, 'calls_per_block': CALLS,
                           'baseline_only': args.baseline_only, **rs_results, **fragment}, out, indent=2)
        calls.clear()
        runs.clear()
        torch._dynamo.reset()
        gc.collect()
        torch.npu.synchronize()
    finish()


if __name__ == '__main__':
    main(arguments())
