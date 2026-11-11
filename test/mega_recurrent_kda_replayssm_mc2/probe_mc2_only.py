"""Automatic eight-card MC2 device-Task profiler and strict result audit.

    python probe_mc2_msprof.py

Requires the installed MC2 wheel and normal CANN/DSL/torch_npu environment.
No qrun, repository, machine identity or source-SHA gate. Defaults: TP8, per-rank
B8, full B64/S8, 32 AIC/64 AIV, 28 lanes; one HCCL business group, 16 MiB buffer.
Uses 5 blocks x 10 warmups x 10 timed calls, keeps the first call, averages all
10 complete compute+RS device spans per rank, max8 then median5. Default: ten
logical calls captured in one graph, ten independent mutable conv/replay sets,
one shared readonly checkpoint; states reset outside the graph. Additional state
storage is about 106 MiB per rank, without additional CCU groups or plans.
--single-call-graph saves this storage but is susceptible to host submission skew.
Raw profiler files, mc2_task_calls.csv and mc2_task_summary.json are retained.
An explicitly labeled last-nine diagnostic does not replace acceptance.
This measures real latency; it does not force a historical ~265 us result.
Independent CPU mathematical accuracy is not tested by this probe.
"""
import argparse
from datetime import timedelta
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

TP, BATCH, SEQ, HEADS, DIM, HIDDEN = 8, 64, 8, 12, 128, 7168
SEED = 20261110
PROBE_REVISION = '20261112-msprof-csv-cohort'


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode', choices=['npugraph_ex'], default='npugraph_ex')
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--iterations', type=int, default=10)
    p.add_argument('--blocks', type=int, default=5)
    p.add_argument('--hccl-buffer-mb', type=int, default=16,
                   help='HCCL business-group buffer setting in MiB (default: 16)')
    p.add_argument('--single-call-graph', action='store_true', help='low-memory diagnostic layout; may include host skew')
    p.add_argument('--output-dir', type=Path, default=Path('mc2-only-results'))
    args = p.parse_args()
    if min(args.warmup, args.iterations, args.blocks, args.hccl_buffer_mb) < 1:
        p.error('warmup, iterations, blocks and hccl-buffer-mb must be positive')
    if (args.blocks, args.warmup, args.iterations) != (5, 10, 10):
        p.error('Task acceptance requires --blocks 5 --warmup 10 --iterations 10')
    return args


def environment():
    os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD', '0')
    os.environ.setdefault('CANNBOTDSL_NATIVE_BINARY_MODE', 'require')
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    os.environ.setdefault('MKL_NUM_THREADS', '2')
    os.environ['HCCL_OP_EXPANSION_MODE'] = 'CCU_MS'
    os.environ['HCCL_USE_NEW_SELECTOR'] = '1'
    # Use the tuner belonging to the same installed package as the MC2 operator.
    # An inherited task-local WHOLE_MS plugin must not override that package.
    spec = importlib.util.find_spec('ops')
    if spec is None or not spec.submodule_search_locations:
        raise ModuleNotFoundError('The MC2 operator package ops is not installed in this Python environment')
    root = Path(next(iter(spec.submodule_search_locations))).resolve()
    tuner = root / '_mc2/libmc2_ccu_ms_tuner.so'
    previous = os.environ.get('HCCL_TUNER_PLUGIN')
    os.environ['HCCL_TUNER_PLUGIN'] = str(tuner)
    if 'RANK' not in os.environ:
        # These labels describe bytes present in the selected library; they do
        # not claim that a symbol loaded successfully or hardware validation ran.
        policy = 'unknown'
        if tuner.is_file():
            binary = tuner.read_bytes()
            if b'MC2_MS_SELECT' in binary:
                policy = 'MC2_MS_log_marker'
            elif b'WHOLE_MS_SELECT' in binary:
                policy = 'WHOLE_MS_log_marker'
        print(json.dumps({'stage': 'tuner_selection', 'ops_package': str(root),
                          'inherited_HCCL_TUNER_PLUGIN': previous,
                          'selected_HCCL_TUNER_PLUGIN': str(tuner),
                          'library_log_marker': policy}, ensure_ascii=False), flush=True)


def main(args):
    import torch
    import torch.distributed as dist
    import torch_npu
    from ops.mega_recurrent_kda_replayssm_mc2 import (
        mega_recurrent_kda_replayssm_mc2, clear_mega_recurrent_kda_replayssm_mc2_cache)

    if int(os.environ.get('WORLD_SIZE', '0')) != TP:
        raise RuntimeError('Run eight ranks on one host')
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(local_rank)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.set_num_threads(2)
    device = torch.device(f'npu:{local_rank}')
    stream = torch.npu.Stream()
    torch.npu.set_stream_limit(stream, cube_num=32, vector_num=64)
    torch.npu.set_stream(stream)
    dist.init_process_group('gloo', timeout=timedelta(minutes=10))
    rank = dist.get_rank()
    options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
    options.hccl_config = {'hccl_buffer_size': args.hccl_buffer_mb, 'hccl_op_expansion_mode': 5}
    group = dist.new_group(list(range(TP)), backend='hccl', pg_options=options)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        print(json.dumps({'stage': 'configuration', 'probe_revision': PROBE_REVISION,
                          'control_backend': 'gloo', 'HCCL_business_groups': 1,
                          'hccl_buffer_mb': args.hccl_buffer_mb,
                          'warmup_RS_input_bytes': BATCH * SEQ * HIDDEN * 2}), flush=True)

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            projection = HEADS * DIM
            generator = torch.Generator(device='cpu')
            for i, (name, shape) in enumerate([
                ('qkv', (3 * projection, HIDDEN)), ('fa', (DIM, HIDDEN)),
                ('fb', (projection, DIM)), ('beta', (HEADS, HIDDEN)),
                ('gate', (projection, HIDDEN)), ('oproj', (HIDDEN, projection)),
            ]):
                generator.manual_seed(SEED + i + (0 if name == 'fa' else rank * 100))
                weight = torch.randn(shape, generator=generator) / math.sqrt(shape[1])
                weight = torch_npu.npu_format_cast(weight.to(device, torch.bfloat16), 29)
                self.register_buffer(name, weight)
                torch._dynamo.mark_static_address(weight)
            generator.manual_seed(SEED + 10000 + rank)
            conv = torch.empty(3 * projection, 4).uniform_(-.5, .5, generator=generator)
            conv = conv.to(device, torch.bfloat16).transpose(0, 1).contiguous()
            self.register_buffer('conv_weight', conv.view(4, 3, HEADS, DIM).permute(1, 2, 0, 3).contiguous())
            self.register_buffer('norm', torch.ones(DIM, device=device))
            self.register_buffer('a_log', torch.empty(HEADS).uniform_(1, 16, generator=generator).log().to(device))
            self.register_buffer('dt_bias', torch.zeros(HEADS, DIM, device=device))
            self.register_buffer('indices', torch.arange(1, BATCH + 1, dtype=torch.int32, device=device))
            self.register_buffer('conv_state', (torch.randn(BATCH + 1, 10, 3 * projection, generator=generator) * .01).to(device, torch.bfloat16))
            self.conv_state[0].zero_()
            self.register_buffer('state', (torch.randn(BATCH, HEADS, DIM, DIM, generator=generator) * .01).to(device))
            for name, dtype in [('u', torch.float16), ('k', torch.float16), ('decay', torch.float32)]:
                self.register_buffer(name, torch.zeros(BATCH, SEQ, HEADS, DIM, device=device, dtype=dtype))
            for name in ['conv_weight', 'norm', 'a_log', 'dt_bias']:
                torch._dynamo.mark_static_address(getattr(self, name))

        def forward(self, hidden, counts):
            return self.call_with_state(hidden, counts, (self.conv_state, self.u, self.k, self.decay))

        def call_with_state(self, hidden, counts, state):
            return mega_recurrent_kda_replayssm_mc2(
                hidden, self.qkv, self.fa, self.fb, self.beta, self.gate,
                self.norm, self.oproj, self.conv_weight, state[0],
                self.state, state[1], state[2], state[3], self.indices, counts,
                self.a_log, self.dt_bias, DIM ** -.5, -5., 1e-5, group=group)

    with torch.inference_mode():
        generator = torch.Generator(device='cpu').manual_seed(SEED + 20000)
        hidden_cpu = torch.randn(BATCH, SEQ, HIDDEN, generator=generator)
        hidden_cpu *= torch.rsqrt(hidden_cpu.square().mean(dim=-1, keepdim=True) + 1e-5)
        hidden = hidden_cpu.to(device, torch.bfloat16)
        counts = torch.full((BATCH,), SEQ, dtype=torch.int32, device=device)
        # Warm the caller's native CCU-MS instance once, before binding MC2.
        target = hidden.new_empty(BATCH * SEQ // TP, HIDDEN)
        dist.reduce_scatter_tensor(target, hidden.view(-1, HIDDEN), group=group)
        torch.npu.synchronize()
        del target
        layer = Layer().eval()
        state_names = ['conv_state', 'state', 'u', 'k', 'decay']
        # Keep validation snapshots on CPU instead of duplicating state on NPU.
        initial = {n: getattr(layer, n).cpu().clone() for n in state_names}

        def reset():
            for n in state_names:
                getattr(layer, n).copy_(initial[n])
            torch.npu.synchronize()

        output = layer(hidden, counts)  # eager warmup/binding before capture
        torch.npu.synchronize()
        golden_output = output.cpu().clone()
        golden_state = {n: getattr(layer, n).cpu().clone() for n in state_names}

        def validate(call, label):
            nonlocal output
            for _ in range(3):
                reset()
                output.fill_(float('nan'))
                output = call(hidden, counts)
                torch.npu.synchronize()
                if tuple(output.shape) != (8, 8, HIDDEN) or output.dtype != torch.bfloat16:
                    raise RuntimeError('wrong output shape/dtype')
                if not bool(torch.isfinite(output).all()) or not bool(output.abs().max() > 0):
                    raise RuntimeError('nonfinite or zero output after poisoning')
                torch.testing.assert_close(output.cpu(), golden_output, rtol=.005, atol=.005)
                for n in state_names:
                    torch.testing.assert_close(getattr(layer, n).cpu(), golden_state[n], rtol=.005, atol=.005)
                torch.testing.assert_close(layer.state.cpu(), initial['state'], rtol=0, atol=0)
            dist.barrier()
            if rank == 0:
                print(json.dumps({'validation': label, 'three_poisoned_output_replays': 'passed',
                                  'output_and_states_vs_eager': 'passed', 'checkpoint_readonly': 'passed',
                                  'independent_CPU_math_oracle': False}), flush=True)

        validate(layer, 'eager')
        run = layer
        if args.mode == 'npugraph_ex':
            import torchair as tng
            import torchair.ge_concrete_graph.ge_converter.experimental.patch_for_hcom_allreduce  # noqa: F401
            tng.patch_for_hcom()
            torch._dynamo.config.inline_inbuilt_nn_modules = False
            run = torch.compile(layer, dynamic=False, fullgraph=True, backend='npugraph_ex',
                                options={'frozen_parameter': True, 'static_kernel_compile': True})
            output = run(hidden, counts)
            torch.npu.synchronize()
            validate(run, 'npugraph_ex')

        measure_mc2_tasks(torch, torch_npu, dist, run, layer, hidden, counts,
                          reset, state_names, args, rank, initial, golden_output, golden_state)
        del run
        torch._dynamo.reset()
        gc.collect()
        torch.npu.synchronize()
        clear_mega_recurrent_kda_replayssm_mc2_cache(group)
    dist.destroy_process_group(group)
    dist.destroy_process_group()


"""Strict per-call compute+complete-RS device Task accounting."""
from collections import Counter
from decimal import Decimal, InvalidOperation
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics


def _task_events(path):
    value = json.loads(path.read_text(encoding='utf-8'))
    return value['traceEvents'] if isinstance(value, dict) else value


def _task_start(event):
    return Decimal(str(event['ts']))


def _task_end(event):
    return _task_start(event) + Decimal(str(event['dur']))


def _one_profile_file(root, pattern):
    found = list(root.rglob(pattern))
    if len(found) != 1:
        raise RuntimeError(f'Expected one {pattern} under {root}; found {len(found)}. Keep the raw profiler folder for diagnosis.')
    return found[0]


def _select_task_csv(profile, tasks):
    """Find exports of this JSON Task cohort, without counting copies twice."""
    raw_rows = sorted((str(e['args']['Task Type']), int(e['args']['Physic Stream Id']),
                       int(e['args']['Task Id']), _task_start(e), Decimal(str(e['dur']))) for e in tasks)
    needed = {'kernel_type', 'stream_id', 'task_id', 'task_start(us)', 'task_time(us)'}
    candidates = sorted(p for p in profile.rglob('task_time*.csv') if p.is_file())
    audit, matches = [], []
    for path in candidates:
        record = {'path': str(path), 'bytes': path.stat().st_size}
        try:
            blob = path.read_bytes()
            record['sha256'] = hashlib.sha256(blob).hexdigest()
            # Use the same CSV reader and timestamp precision as the original
            # parser. Additional summary exports are classified, not assumed.
            with io.StringIO(blob.decode('utf-8-sig'), newline='') as stream:
                reader = csv.DictReader(stream)
                record['columns'] = reader.fieldnames or []
                if not needed.issubset(record['columns']):
                    record.update(status='not_detail_schema', reason='Missing required per-Task columns')
                    audit.append(record)
                    continue
                table = list(reader)
            record['rows'] = len(table)
            csv_rows = sorted((r['kernel_type'], int(r['stream_id']), int(r['task_id']),
                               Decimal(r['task_start(us)'].strip()), Decimal(r['task_time(us)'].strip())) for r in table)
            if not all(row[3].is_finite() and row[4].is_finite() for row in csv_rows):
                raise ValueError('Nonfinite Task timestamps or durations')
            if len(raw_rows) != len(csv_rows):
                record.update(status='different_task_cohort', reason='Raw device JSON and task_time CSV have different Task counts')
            elif any(a[:3] != b[:3] or abs(a[3] - b[3]) > Decimal('.003') or abs(a[4] - b[4]) > Decimal('.003')
                     for a, b in zip(raw_rows, csv_rows)):
                record.update(status='different_task_cohort', reason='Raw device JSON and task_time CSV do not agree')
            else:
                record.update(status='matches_raw_device_JSON', reason='All Task identities and times match within 0.003 us')
                matches.append(path)
        except (OSError, UnicodeError, ValueError, TypeError, KeyError, InvalidOperation, csv.Error) as exc:
            record.update(status='unreadable_or_invalid', reason=f'{type(exc).__name__}: {exc}')
        audit.append(record)
    if not matches:
        raise RuntimeError('No task_time CSV matches raw device JSON; no acceptance number generated: ' + json.dumps(audit))
    return matches[0], {'selection_rule': 'full Task identity/count/start/duration crosscheck against one raw JSON cohort',
                        'selected': str(matches[0]), 'matching_exports': list(map(str, matches)),
                        'matching_exports_counted_once': True, 'candidates': audit}


def _parse_ten_call_graph(host, tasks, rank):
    rows = []
    for block in range(5):
        name = f'mc2_task_block::{block}'
        markers = [e for e in host if e.get('ph') == 'X' and e.get('name') == name]
        if len(markers) != 1:
            raise RuntimeError(f'{name}: expected one block annotation')
        marker = markers[0]
        apis = [e for e in host if e.get('ph') == 'X' and 'aclmdlRIExecuteAsync' in e.get('name', '')
                and _task_start(marker) <= _task_start(e) and _task_end(e) <= _task_end(marker)]
        if len(apis) != 1:
            raise RuntimeError(f'{name}: expected one captured ten-call graph API')
        connection = str(apis[0]['args']['connection_id'])
        execute = [e for e in tasks if e['args']['Task Type'] == 'MODEL_EXECUTE' and str(e['args'].get('connection_id')) == connection]
        wait = [e for e in tasks if e['args']['Task Type'] == 'MODEL_WAIT_COMPLETE' and str(e['args'].get('connection_id')) == connection]
        if len(execute) != 1 or len(wait) != 1:
            raise RuntimeError(f'{name}: graph-to-device connection missing or ambiguous')
        execute, wait = execute[0], wait[0]
        model = str(execute['args']['Model Id'])
        if str(wait['args']['Model Id']) != model:
            raise RuntimeError('Graph model mismatch')
        group = [e for e in tasks if str(e['args'].get('Model Id')) == model
                 and _task_start(execute) <= _task_start(e) < _task_end(wait)]
        if any(_task_end(e) > _task_end(wait) + Decimal('.003') for e in group):
            raise RuntimeError('Task extends past graph completion')
        mixes = sorted([e for e in group if e['args']['Task Type'] == 'MIX_AIC'], key=_task_start)
        ccus = sorted([e for e in group if e['args']['Task Type'] == 'CCU_LAUNCH'], key=_task_start)
        counts = Counter(e['args']['Physic Stream Id'] for e in ccus)
        if len(mixes) != 10 or len(ccus) != 100 or sorted(counts.values()) != [10, 90]:
            raise RuntimeError(f'{name}: incomplete ten-call graph: MIX={len(mixes)}, CCU={len(ccus)}, streams={dict(counts)}')
        ready_stream = next(k for k, n in counts.items() if n == 10)
        ready = [e for e in ccus if e['args']['Physic Stream Id'] == ready_stream]
        data_finish = [e for e in ccus if e['args']['Physic Stream Id'] != ready_stream]
        previous_end = None
        for call in range(10):
            units = [mixes[call], ready[call], *data_finish[9 * call:9 * call + 9]]
            start = min(_task_start(e) for e in units)
            end = max(_task_end(e) for e in units)
            if previous_end is not None and previous_end > start + Decimal('.003'):
                raise RuntimeError('Overlapping logical calls; cannot assign complete RS chains safely')
            previous_end = end
            rows.append({'rank': rank, 'block': block, 'call': call, 'first_call_included': call == 0,
                         'complete_compute_RS_Task_us': str(end - start),
                         'producer_MIX_us': str(mixes[call]['dur']), 'CCU_tasks': 10,
                         'device_start_us': str(start), 'device_end_us': str(end),
                         'host_execute_start_us': str(_task_start(apis[0])),
                         'model_id': model, 'connection_id': connection})
    return rows


def parse_mc2_task_profile(profile, rank):
    profile = Path(profile)
    host_path = _one_profile_file(profile, 'trace_view.json')
    device_path = _one_profile_file(profile, 'msprof*.json')
    host = _task_events(host_path)
    raw = _task_events(device_path)
    tasks = [e for e in raw if e.get('ph') == 'X' and e.get('args', {}).get('Task Type')]
    if not tasks:
        raise RuntimeError('No device Tasks exported; no acceptance number will be generated')
    table_path, csv_selection = _select_task_csv(profile, tasks)
    if any(e.get('name', '').startswith('mc2_task_block::') for e in host):
        return {'rank': rank, 'rows': _parse_ten_call_graph(host, tasks, rank),
                'capture_layout': 'ten_calls_one_graph',
                'csv_selection': csv_selection,
                'profile_files': [str(host_path), str(device_path), str(table_path)]}
    rows = []
    for block in range(5):
        for call in range(10):
            name = f'mc2_task_call::{block}::{call}'
            markers = [e for e in host if e.get('ph') == 'X' and e.get('name') == name]
            if len(markers) != 1:
                raise RuntimeError(f'{name}: expected one host annotation, got {len(markers)}')
            marker = markers[0]
            apis = [e for e in host if e.get('ph') == 'X' and 'aclmdlRIExecuteAsync' in e.get('name', '')
                    and _task_start(marker) <= _task_start(e) and _task_end(e) <= _task_end(marker)]
            if len(apis) != 1:
                raise RuntimeError(f'{name}: expected one captured graph execution API, got {len(apis)}')
            connection = str(apis[0]['args']['connection_id'])
            execute = [e for e in tasks if e['args']['Task Type'] == 'MODEL_EXECUTE'
                       and str(e['args'].get('connection_id')) == connection]
            wait = [e for e in tasks if e['args']['Task Type'] == 'MODEL_WAIT_COMPLETE'
                    and str(e['args'].get('connection_id')) == connection]
            if len(execute) != 1 or len(wait) != 1:
                raise RuntimeError(f'{name}: graph-to-device connection is missing or ambiguous')
            execute, wait = execute[0], wait[0]
            model = str(execute['args']['Model Id'])
            if str(wait['args']['Model Id']) != model:
                raise RuntimeError(f'{name}: graph model mismatch')
            group = [e for e in tasks if str(e['args'].get('Model Id')) == model
                     and _task_start(execute) <= _task_start(e) < _task_end(wait)]
            if any(_task_end(e) > _task_end(wait) + Decimal('.003') for e in group):
                raise RuntimeError(f'{name}: a Task extends beyond its graph completion')
            mix = [e for e in group if e['args']['Task Type'] == 'MIX_AIC']
            ccu = [e for e in group if e['args']['Task Type'] == 'CCU_LAUNCH']
            if len(mix) != 1 or len(ccu) != 10:
                raise RuntimeError(f'{name}: incomplete MC2 call: MIX={len(mix)}, CCU={len(ccu)}; expected 1 and 10')
            counts = Counter(e['args']['Physic Stream Id'] for e in ccu)
            if sorted(counts.values()) != [1, 9]:
                raise RuntimeError(f'{name}: expected ready stream plus eight data and one finish Tasks, got {dict(counts)}')
            start = min(_task_start(e) for e in [*mix, *ccu])
            end = max(_task_end(e) for e in [*mix, *ccu])
            rows.append({'rank': rank, 'block': block, 'call': call,
                         'first_call_included': call == 0,
                         'complete_compute_RS_Task_us': str(end - start),
                         'producer_MIX_us': str(mix[0]['dur']), 'CCU_tasks': 10,
                         'device_start_us': str(start), 'device_end_us': str(end),
                         'host_execute_start_us': str(_task_start(apis[0])),
                         'model_id': model, 'connection_id': connection})
    if len(rows) != 50:
        raise RuntimeError('Expected all 50 measured calls per rank')
    return {'rank': rank, 'rows': rows, 'capture_layout': 'single_call_graph',
            'csv_selection': csv_selection,
            'profile_files': [str(host_path), str(device_path), str(table_path)]}


def summarize_mc2_tasks(reports, output_dir):
    if sorted(r['rank'] for r in reports) != list(range(8)):
        raise RuntimeError('Eight complete rank reports are required')
    rows = [row for report in reports for row in report['rows']]
    if len(rows) != 400 or len({(r['rank'], r['block'], r['call']) for r in rows}) != 400:
        raise RuntimeError('Missing or duplicate per-call records')
    blocks = []
    legacy_blocks = []
    for block in range(5):
        means = []
        for rank in range(8):
            group = sorted((r for r in rows if r['block'] == block and r['rank'] == rank), key=lambda r: r['call'])
            if [r['call'] for r in group] != list(range(10)):
                raise RuntimeError('All ten calls, including the first, must be retained')
            means.append(sum(Decimal(r['complete_compute_RS_Task_us']) for r in group) / 10)
        last9 = [max(Decimal(r['complete_compute_RS_Task_us']) for r in rows if r['block'] == block and r['call'] == call)
                 for call in range(1, 10)]
        legacy_blocks.append(statistics.median(last9))
        api_starts = [Decimal(r['host_execute_start_us']) for r in rows if r['block'] == block and r['call'] == 0]
        blocks.append({'block': block, 'max8_rank_mean10_Task_us': str(max(means)),
                       'rank_mean10_Task_us': list(map(str, means)),
                       'first_call_host_entry_skew_us': str(max(api_starts) - min(api_starts))})
    primary = statistics.median(Decimal(b['max8_rank_mean10_Task_us']) for b in blocks)
    layouts = {r.get('capture_layout', 'single_call_graph') for r in reports}
    if len(layouts) != 1:
        raise RuntimeError('Rank capture layouts differ')
    layout = layouts.pop()
    result = {'primary_complete_compute_RS_Task_us': str(primary),
              'protocol': '5 blocks; each 10 warmups and 10 timed calls; rank mean10, max8, median5',
              'scope': 'one MIX compute plus complete 10-Task CCU RS chain; no Commit or AllGather',
              'first_measured_call_included': True, 'raw_JSON_CSV_crosscheck': True,
              'measurement_layout': layout,
              'state_policy': 'ten independent mutable conv/replay sets and shared readonly checkpoint; reset outside graph' if layout == 'ten_calls_one_graph' else 'CPU state reset/sync outside every warmup and timed call',
              'cache_policy': 'no explicit L2 eviction', 'blocks': blocks,
              'legacy_diagnostic_NOT_acceptance': {
                  'last9_max8_median5_Task_us': str(statistics.median(legacy_blocks)),
                  'block_values_us': list(map(str, legacy_blocks)), 'excludes_first_call': True,
                  'note': 'Diagnostic reduction only; it does not replace acceptance. No exact historical latency is promised.'},
              'independent_CPU_math_oracle': False,
              'validation_scope': 'eager repeatability, poisoned graph output/state vs eager, checkpoint readonly',
              'profile_files': [r['profile_files'] for r in reports],
              'csv_selection': [r.get('csv_selection', {}) for r in reports]}
    output_dir = Path(output_dir)
    fields = list(rows[0])
    with (output_dir / 'mc2_task_calls.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields);writer.writeheader();writer.writerows(rows)
    (output_dir / 'mc2_task_summary.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result


def _measure_single_mc2_tasks(torch, torch_npu, dist, run, layer, hidden, counts, reset, state_names, args, rank):
    import uuid
    run_id = [uuid.uuid4().hex[:12] if rank == 0 else None]
    dist.broadcast_object_list(run_id, src=0)
    output_dir = args.output_dir / ('task_run_' + run_id[0])
    output_dir.mkdir(parents=True, exist_ok=True)
    profile_dir = output_dir / f'profile_rank_{rank}'
    config = torch_npu.profiler._ExperimentalConfig(profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                                                   data_simplification=False,
                                                   aic_metrics=torch_npu.profiler.AiCMetrics.AiCoreNone,
                                                   export_type=[torch_npu.profiler.ExportType.Text])
    with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(profile_dir)),
            experimental_config=config):
        for block in range(5):
            for _ in range(10):
                reset()
                output = run(hidden, counts)
                torch.npu.synchronize()
            dist.barrier()
            for call in range(10):
                reset()
                with torch.autograd.profiler.record_function(f'mc2_task_call::{block}::{call}'):
                    output = run(hidden, counts)
                    torch.npu.synchronize()
    for value in [output] + [getattr(layer, n) for n in state_names]:
        if not bool(torch.isfinite(value).all()):
            raise RuntimeError('Nonfinite output/state after profiling')
    try:
        report = {'ok': True, **parse_mc2_task_profile(profile_dir, rank)}
    except Exception as error:
        report = {'ok': False, 'rank': rank, 'error': str(error), 'profile_dir': str(profile_dir)}
    reports = [None] * 8
    dist.all_gather_object(reports, report)
    failures = [r for r in reports if not r['ok']]
    if failures:
        (output_dir / f'profile_errors_rank_{rank}.json').write_text(json.dumps(failures, indent=2) + '\n')
        raise RuntimeError('Incomplete Task evidence; no acceptance result generated: ' + json.dumps(failures))
    if rank == 0:
        result = summarize_mc2_tasks(reports, output_dir)
        print(json.dumps({'stage': 'msprof_Task_result', 'output_dir': str(output_dir), **result}, indent=2), flush=True)
    dist.barrier()


def measure_mc2_tasks(torch, torch_npu, dist, run, layer, hidden, counts, reset, state_names,
                      args, rank, initial, golden_output, golden_state):
    if args.single_call_graph:
        return _measure_single_mc2_tasks(torch, torch_npu, dist, run, layer, hidden, counts, reset, state_names, args, rank)
    import uuid
    mutable_names = ['conv_state', 'u', 'k', 'decay']

    class TenCalls(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = layer
            self.states = []
            for call in range(10):
                state = []
                for name in mutable_names:
                    value = getattr(layer, name) if call == 0 else torch.empty_like(getattr(layer, name))
                    self.register_buffer(f'{name}_{call}', value)
                    state.append(value)
                self.states.append(tuple(state))

        def forward(self, hidden, counts):
            return tuple(self.layer.call_with_state(hidden, counts, state) for state in self.states)

    model = TenCalls().eval()

    def reset_all():
        for state in model.states:
            for name, value in zip(mutable_names, state):
                value.copy_(initial[name])
        torch.npu.synchronize()

    def check(outputs, phase):
        if len(outputs) != 10 or len({value.data_ptr() for value in outputs}) != 10:
            raise RuntimeError('Ten graph outputs must have distinct storage')
        for output in outputs:
            torch.testing.assert_close(output.cpu(), golden_output, rtol=.005, atol=.005)
        for state in model.states:
            for name, value in zip(mutable_names, state):
                torch.testing.assert_close(value.cpu(), golden_state[name], rtol=.005, atol=.005)
        torch.testing.assert_close(layer.state.cpu(), initial['state'], rtol=0, atol=0)
        dist.barrier()
        if rank == 0:
            print(json.dumps({'validation': phase, 'logical_calls': 10,
                              'outputs_and_mutable_states_vs_eager': 'passed', 'checkpoint_readonly': 'passed'}), flush=True)

    reset_all()
    outputs = model(hidden, counts)
    torch.npu.synchronize()
    check(outputs, 'ten_call_eager')
    compiled = torch.compile(model, dynamic=False, fullgraph=True, backend='npugraph_ex',
                             options={'frozen_parameter': True, 'static_kernel_compile': True})
    reset_all()
    outputs = compiled(hidden, counts)
    torch.npu.synchronize()
    for repeat in range(3):
        for output in outputs:
            output.fill_(float('nan'))
        reset_all()
        outputs = compiled(hidden, counts)
        torch.npu.synchronize()
        check(outputs, f'ten_call_graph_replay_{repeat}')
    run_id = [uuid.uuid4().hex[:12] if rank == 0 else None]
    dist.broadcast_object_list(run_id, src=0)
    output_dir = args.output_dir / ('task_run_' + run_id[0])
    output_dir.mkdir(parents=True, exist_ok=True)
    profile_dir = output_dir / f'profile_rank_{rank}'
    extra_bytes = sum(value.numel() * value.element_size() for state in model.states[1:] for value in state)
    if rank == 0:
        print(json.dumps({'stage': 'ten_call_capture', 'additional_mutable_state_bytes_per_rank': extra_bytes,
                          'checkpoint_shared_readonly': True, 'warmup_graph_replays_per_block': 1,
                          'timed_graph_replays_per_block': 1, 'logical_calls_per_graph': 10}), flush=True)
    config = torch_npu.profiler._ExperimentalConfig(profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                                                   aic_metrics=torch_npu.profiler.AiCMetrics.AiCoreNone,
                                                   data_simplification=False,
                                                   export_type=[torch_npu.profiler.ExportType.Text])
    with torch_npu.profiler.profile(activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
                                   on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(profile_dir)),
                                   experimental_config=config):
        for block in range(5):
            reset_all()
            compiled(hidden, counts)  # one graph replay = ten logical warmups
            torch.npu.synchronize()
            reset_all()
            dist.barrier()
            with torch.autograd.profiler.record_function(f'mc2_task_block::{block}'):
                outputs = compiled(hidden, counts)  # ten measured calls; no host gap between them
                torch.npu.synchronize()
    check(outputs, 'ten_call_postprofile')
    try:
        report = {'ok': True, **parse_mc2_task_profile(profile_dir, rank)}
    except Exception as error:
        report = {'ok': False, 'rank': rank, 'error': str(error), 'profile_dir': str(profile_dir)}
    reports = [None] * 8
    dist.all_gather_object(reports, report)
    failures = [r for r in reports if not r['ok']]
    if failures:
        (output_dir / f'profile_errors_rank_{rank}.json').write_text(json.dumps(failures, indent=2) + '\n')
        raise RuntimeError('Incomplete Task evidence; no acceptance result generated: ' + json.dumps(failures))
    if rank == 0:
        result = summarize_mc2_tasks(reports, output_dir)
        result['additional_mutable_state_bytes_per_rank'] = extra_bytes
        (output_dir / 'mc2_task_summary.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps({'stage': 'msprof_Task_result', 'output_dir': str(output_dir), **result}, indent=2), flush=True)
    dist.barrier()
    del compiled, model, outputs
    torch._dynamo.reset()


if __name__ == '__main__':
    args = parse_args()
    environment()
    if 'RANK' not in os.environ:
        command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
                   '--nproc-per-node=8', str(Path(__file__).resolve()), *sys.argv[1:]]
        raise SystemExit(subprocess.call(command))
    main(args)
