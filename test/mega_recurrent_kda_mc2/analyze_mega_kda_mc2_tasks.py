"""Audit MegaKDA compute+RS device Tasks from the eight rank profiles.

The JSON/CSV cohort cross-check comes from the fixed TP8 ReplaySSM MC2
profiler. The graph and communication checks here cover all three paths.
"""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics


PATHS = ('mega_plus_ccu_rs', 'mega_mc2_serial', 'mega_mc2')
STANDALONE_RS = 'standalone_rs'
COMPUTE_RS_SCOPE = 'MegaKDA + complete RS, without Commit or AG'
RANKS, BLOCKS, CALLS = 8, 5, 10
SINGLE_CALL_GRAPH = 'single_call_graph'
TEN_CALL_GRAPH = 'ten_calls_one_graph'
COMPACT_B1_S8 = 'compact_b1_s8'
COMPACT_B4_S8 = 'compact_b4_s8_rank_major'
COMPACT_S8_SHAPES = {COMPACT_B1_S8: (1, 8), COMPACT_B4_S8: (4, 8)}
TEN_CALL_STATE_POLICIES = {
    False: 'ten independent mutable Conv/Replay sets and shared readonly checkpoint; reset before warmup and measurement',
    True: 'fixed input; ten independent output destinations reset before warmup and measurement',
}
SHAPES = {(mb, seq) for seq in (4, 8) for mb in range(1, 17)}
ACCURACY_MODES = ('eager', 'npugraph_ex')
RS_ARTIFACTS = {'probe', 'dsl', 'tuner'}
BASELINE_ARTIFACTS = RS_ARTIFACTS | {
    'commit', 'mega', 'native_manifest', 'cpu_reference',
    'mega_common', 'mega_frontend', 'mega_backend', 'mega_schedule',
}
MC2_ARTIFACTS = BASELINE_ARTIFACTS | {'mc2', 'mc2_kernel', 'ccu'}
TOL_US = Decimal('.003')
ENVELOPE_TASKS = {'MODEL_EXECUTE', 'MODEL_WAIT_COMPLETE'}
CSV_TASK_NAMES = {'SDMA_SQE': 'MEMCPY_ASYNC'}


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
    raw_rows = sorted((CSV_TASK_NAMES.get(e['args']['Task Type'], e['args']['Task Type']),
                       int(e['args']['Physic Stream Id']),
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
            if not all(row[3].is_finite() and row[4].is_finite() and row[4] >= 0 for row in csv_rows):
                raise ValueError('Invalid Task timestamps or durations')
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
                        'raw_to_csv_task_names': CSV_TASK_NAMES,
                        'selected': str(matches[0]), 'matching_exports': list(map(str, matches)),
                        'matching_exports_counted_once': True, 'candidates': audit}


def _unique(items, description):
    if len(items) != 1:
        raise RuntimeError(f'{description}: expected one record, found {len(items)}')
    return items[0]


def _duration(event):
    return _task_end(event) - _task_start(event)


def _contains(parent, child):
    return _task_start(parent) <= _task_start(child) and _task_end(child) <= _task_end(parent)


def _stream(event):
    return int(event['args']['Physic Stream Id'])


def _scope(tasks, path, mb, label, *, mc2_ccu_layout=None):
    """Check the compute and complete CCU chain before using a Task span."""
    groups = defaultdict(list)
    for event in tasks:
        groups[event['args']['Task Type']].append(event)
    ccu = groups['CCU_LAUNCH']
    streams = Counter(map(_stream, ccu))
    mix = None
    if path == STANDALONE_RS:
        if not ccu or set(groups) & {'MIX_AIC', 'MIX_AIV', 'AIC', 'AIV'}:
            raise RuntimeError(f'{label}: expected standalone CCU RS without a compute kernel')
    else:
        mix = _unique(groups['MIX_AIC'], f'{label} MIX_AIC producer')
    if path == PATHS[0]:
        if not ccu or min(_task_start(e) for e in ccu) < _task_end(mix) - TOL_US:
            raise RuntimeError(f'{label}: expected an independent CCU RS after MegaKDA')
        if mc2_ccu_layout in COMPACT_S8_SHAPES and len(ccu) != 1:
            raise RuntimeError(f'{label}: expected one baseline CCU RS for the compact comparison')
    elif path != STANDALONE_RS and mc2_ccu_layout in COMPACT_S8_SHAPES:
        if sorted(streams.values()) != [2]:
            raise RuntimeError(f'{label}: compact MC2 requires data and finish on one stream: {dict(streams)}')
        data, finish = sorted(ccu, key=lambda event: (_task_start(event), int(event['args']['Task Id'])))
        if (_task_start(data) < _task_end(mix) - TOL_US
                or _task_start(finish) < _task_end(data) - TOL_US):
            raise RuntimeError(f'{label}: compact MC2 requires ordered nonoverlapping MIX, data and finish')
    elif path != STANDALONE_RS and sorted(streams.values()) != [1, mb + 1]:
        raise RuntimeError(f'{label}: incomplete CCU ready/data/finish chain: {dict(streams)}')
    leaves = [event for event in tasks if event['args']['Task Type'] not in ENVELOPE_TASKS]
    start = min(_task_start(event) for event in leaves)
    end = max(_task_end(event) for event in leaves)
    if end <= start:
        raise RuntimeError(f'{label}: empty or invalid device Task span')
    return {
        'compute_rs_task_us': str(end - start),
        'device_start_us': str(start),
        'device_end_us': str(end),
        'producer_mix_us': None if mix is None else str(_duration(mix)),
        'first_ccu_launch_vs_mix_start_us': (None if mix is None else
                                            str(min(_task_start(e) for e in ccu) - _task_start(mix))),
        'ccu_launch_tail_after_mix_us': (None if mix is None else
                                         str(max(Decimal(0), max(_task_end(e) for e in ccu) - _task_end(mix)))),
        'ccu_launch_count': len(ccu),
        'ccu_stream_counts': dict(streams),
        'task_type_counts': {kind: len(events) for kind, events in groups.items() if kind not in ENVELOPE_TASKS},
        'single_ccu_launch_duration_us': str(_duration(ccu[0])) if len(ccu) == 1 else None,
    }


def _ten_call_scopes(tasks, path, mb, label, *, mc2_ccu_layout=None):
    """Match ordered complete CCU chains inside a single ten-call graph."""
    def by_start(kind):
        return sorted((event for event in tasks if event['args']['Task Type'] == kind),
                      key=lambda event: (_task_start(event), _stream(event)))

    mixes, ccus = by_start('MIX_AIC'), by_start('CCU_LAUNCH')
    streams = Counter(map(_stream, ccus))
    if path == STANDALONE_RS:
        if len(ccus) != CALLS or any(event['args']['Task Type'] in {'MIX_AIC', 'MIX_AIV', 'AIC', 'AIV'}
                                     for event in tasks):
            raise RuntimeError(f'{label}: expected ten standalone CCU RS tasks without compute')
        logical_calls = [[ccu] for ccu in ccus]
    else:
        if len(mixes) != CALLS:
            raise RuntimeError(f'{label}: expected {CALLS} MIX_AIC producers, found {len(mixes)}')
        if path == PATHS[0]:
            if len(ccus) != CALLS:
                raise RuntimeError(f'{label}: expected one independent CCU RS per call, found {len(ccus)} total')
            logical_calls = [[mix, ccu] for mix, ccu in zip(mixes, ccus)]
        elif mc2_ccu_layout in COMPACT_S8_SHAPES:
            if sorted(streams.values()) != [2 * CALLS]:
                raise RuntimeError(f'{label}: compact MC2 requires {2 * CALLS} data/finish launches on one stream: {dict(streams)}')
            logical_calls = [[mix, *ccus[2 * index:2 * index + 2]] for index, mix in enumerate(mixes)]
        else:
            if sorted(streams.values()) != [CALLS, (mb + 1) * CALLS]:
                raise RuntimeError(f'{label}: incomplete ten-call CCU ready/data/finish chain: {dict(streams)}')
            ready_stream = next(stream for stream, count in streams.items() if count == CALLS)
            ready = [event for event in ccus if _stream(event) == ready_stream]
            data = [event for event in ccus if _stream(event) != ready_stream]
            width = mb + 1
            logical_calls = [[mixes[index], ready[index], *data[index * width:(index + 1) * width]]
                             for index in range(CALLS)]

    topology = {'mc2_ccu_layout': mc2_ccu_layout} if mc2_ccu_layout is not None else {}
    scopes = [_scope(group, path, mb, f'{label} call={index}', **topology)
              for index, group in enumerate(logical_calls)]
    if any(Decimal(previous['device_end_us']) > Decimal(current['device_start_us']) + TOL_US
           for previous, current in zip(scopes, scopes[1:])):
        raise RuntimeError(f'{label}: overlapping logical calls; cannot assign complete RS chains safely')
    return scopes


def _span_scope(capture_layout, standalone):
    if capture_layout == SINGLE_CALL_GRAPH:
        return 'all linked non-envelope Tasks in each call graph'
    if standalone:
        return 'one independent CCU_LAUNCH per logical call'
    return 'one MIX_AIC and complete CCU_LAUNCH chain per logical call'


def _check_mc2_ccu_layout(layout, mb, sequence, candidate, label):
    if layout is None:
        return
    if layout not in COMPACT_S8_SHAPES:
        raise ValueError(f'{label}: unknown MC2 CCU layout {layout!r}')
    expected_mb, expected_sequence = COMPACT_S8_SHAPES[layout]
    if (mb, sequence) != (expected_mb, expected_sequence) or not candidate:
        raise ValueError(f'{label}: {layout} is limited to B{expected_mb}/S{expected_sequence} candidate captures')


def parse_rank(profile, rank, mb, paths=PATHS, *, capture_layout=SINGLE_CALL_GRAPH,
               mc2_ccu_layout=None, sequence=None):
    if capture_layout not in (SINGLE_CALL_GRAPH, TEN_CALL_GRAPH):
        raise ValueError(f'Rank {rank}: unknown capture layout {capture_layout!r}')
    _check_mc2_ccu_layout(mc2_ccu_layout, mb, sequence, any(path in PATHS[1:] for path in paths), f'Rank {rank}')
    topology = {'mc2_ccu_layout': mc2_ccu_layout} if mc2_ccu_layout is not None else {}
    ten_call = capture_layout == TEN_CALL_GRAPH
    host_path = _one_profile_file(profile, 'trace_view.json')
    device_path = _one_profile_file(profile, 'msprof*.json')
    host_events = _task_events(host_path)
    host = [event for event in host_events if event.get('ph') == 'X']
    cann_pids = {event.get('pid') for event in host_events
                 if event.get('ph') == 'M' and event.get('name') == 'process_name'
                 and event.get('args', {}).get('name') == 'CANN'}
    tasks = [event for event in _task_events(device_path)
             if event.get('ph') == 'X' and event.get('args', {}).get('Task Type')]
    if not tasks:
        raise RuntimeError(f'Rank {rank}: no device Tasks')
    if any(not _task_start(event).is_finite() or not Decimal(str(event['dur'])).is_finite()
           or Decimal(str(event['dur'])) < 0 for event in tasks):
        raise RuntimeError(f'Rank {rank}: invalid device Task timestamps or durations')
    _, csv_selection = _select_task_csv(profile, tasks)

    markers = defaultdict(list)
    apis = []
    for event in host:
        name = event.get('name', '')
        if name.startswith(('megakda_task::', 'megakda_task_block::')):
            markers[name].append(event)
        if 'aclmdlRIExecuteAsync' in name:
            apis.append(event)
    apis.sort(key=_task_start)
    api_times = [_task_start(event) for event in apis]
    model_tasks, envelope_connections, work_connections = defaultdict(list), defaultdict(list), defaultdict(list)
    for event in tasks:
        args = event['args']
        if 'Model Id' in args:
            model_tasks[str(args['Model Id'])].append(event)
        connection = args.get('connection_id')
        if connection is not None:
            if args['Task Type'] in ENVELOPE_TASKS:
                envelope_connections[(str(connection), args['Task Type'])].append(event)
            else:
                work_connections[str(connection)].append(event)
    model_starts = {}
    for model, events in model_tasks.items():
        events.sort(key=_task_start)
        model_starts[model] = [_task_start(event) for event in events]

    rows, windows, used_connections = [], [], set()
    expected = {
        (f'megakda_task_block::{path}::{block}' if ten_call else f'megakda_task::{path}::{block}::{call}'):
        (path, block, call)
        for path in paths for block in range(BLOCKS) for call in range(1 if ten_call else CALLS)
    }
    if markers.keys() != expected.keys():
        raise RuntimeError(f'Rank {rank}: missing markers {sorted(expected.keys() - markers.keys())}, '
                           f'unexpected markers {sorted(markers.keys() - expected.keys())}')
    for label, (path, block, call) in expected.items():
        marker = _unique(markers[label], label)
        lo = bisect_left(api_times, _task_start(marker))
        hi = bisect_left(api_times, _task_end(marker))
        api = _unique([event for event in apis[lo:hi]
                       if _contains(marker, event)
                       and (event.get('pid') == marker.get('pid') or event.get('pid') in cann_pids)
                       and event.get('tid') == marker.get('tid')], f'{label} graph submit API')
        connection = str(api['args']['connection_id'])
        if connection in used_connections:
            raise RuntimeError(f'{label}: graph submit connection reused')
        used_connections.add(connection)
        execute = _unique(envelope_connections[(connection, 'MODEL_EXECUTE')], f'{label} execute')
        wait = _unique(envelope_connections[(connection, 'MODEL_WAIT_COMPLETE')], f'{label} wait')
        model = str(execute['args']['Model Id'])
        if str(wait['args']['Model Id']) != model or _task_start(wait) < _task_start(execute):
            raise RuntimeError(f'{label}: invalid graph execute/wait envelope')
        start, stop = _task_start(execute), _task_end(wait)
        lo = bisect_left(model_starts[model], start)
        hi = bisect_left(model_starts[model], stop)
        group = model_tasks[model][lo:hi]
        included = {id(event) for event in group}
        linked = [event for event in work_connections[connection] if id(event) not in included]
        group.extend(linked)
        if any(_task_start(event) < start - TOL_US or _task_end(event) > stop + TOL_US for event in group):
            raise RuntimeError(f'{label}: Task extends beyond graph completion')
        if sum(event['args']['Task Type'] in ENVELOPE_TASKS for event in group) != 2:
            raise RuntimeError(f'{label}: overlapping executions of the same graph model')
        windows.append((start, stop))
        scopes = (_ten_call_scopes(group, path, mb, label, **topology) if ten_call
                  else [_scope(group, path, mb, label, **topology)])
        for call, scope in enumerate(scopes, start=call):
            rows.append({'path': path, 'rank': rank, 'block': block, 'call': call,
                         **scope, 'graph_start_us': str(start), 'graph_end_us': str(stop),
                         'graph_task_us': str((stop - start) / len(scopes)),
                         'host_submit_start_us': str(_task_start(api)),
                         'host_submit_duration_us': str(_duration(api) / len(scopes)),
                         'tasks_added_by_connection_id': len(linked),
                         'model_id': model, 'connection_id': connection,
                         'capture_layout': capture_layout,
                         'task_span_scope': _span_scope(capture_layout, path == STANDALONE_RS),
                         'mc2_ccu_layout': mc2_ccu_layout if path in PATHS[1:] else None,
                         'logical_calls_in_capture': len(scopes),
                         'captured_graph_task_us': str(stop - start),
                         'captured_graph_host_submit_duration_us': str(_duration(api))})
    windows.sort()
    if any(end > next_start + TOL_US for (_, end), (next_start, _) in zip(windows, windows[1:])):
        raise RuntimeError(f'Rank {rank}: timed call graph windows overlap')
    return rows, {'host': str(host_path), 'device': str(device_path), 'csv_selection': csv_selection}


def _metric(blocks, field):
    return str(statistics.median(Decimal(block[field]) for block in blocks))


def _task_block_field(metric, capture_layout):
    if capture_layout == TEN_CALL_GRAPH:
        return f'median9_max8_{metric}'
    return f'max8_{metric}'


def summarize(rows, *, shared_host_clock, paths=PATHS, capture_layout=SINGLE_CALL_GRAPH):
    indexed = {}
    for row in rows:
        key = (row['path'], row['rank'], row['block'], row['call'])
        if key in indexed:
            raise RuntimeError(f'Duplicate Task sample {key}')
        indexed[key] = row
    expected = {(path, rank, block, call) for path in paths for rank in range(RANKS)
                for block in range(BLOCKS) for call in range(CALLS)}
    if indexed.keys() != expected:
        raise RuntimeError(f'Expected {len(paths)} paths × eight ranks × five blocks × ten calls')
    summary = {}
    for path in paths:
        metrics = ('compute_rs_task_us', 'graph_task_us', 'host_submit_duration_us')
        if path != STANDALONE_RS:
            metrics += ('producer_mix_us', 'first_ccu_launch_vs_mix_start_us', 'ccu_launch_tail_after_mix_us')
        diagnostics = ()
        if capture_layout == TEN_CALL_GRAPH:
            if path != STANDALONE_RS:
                diagnostics += ('producer_mix_us',)
            if path in (PATHS[0], STANDALONE_RS):
                diagnostics += ('single_ccu_launch_duration_us',)
                metrics += ('single_ccu_launch_duration_us',)
        blocks = []
        for block in range(BLOCKS):
            rank_means = []
            for rank in range(RANKS):
                calls = [indexed[path, rank, block, call] for call in range(CALLS)]
                rank_means.append({
                    metric: sum(Decimal(row[metric]) for row in calls) / CALLS
                    for metric in metrics
                })
            span = max(m['compute_rs_task_us'] for m in rank_means)
            host_entries = [indexed[path, rank, block, 0]['host_block_entry_raw_ns'] for rank in range(RANKS)]
            blocks.append({
                'block': block,
                'rank_mean_compute_rs_task_us': [str(m['compute_rs_task_us']) for m in rank_means],
                'max8_compute_rs_task_us': str(span),
                'ranks_at_max8_span': [
                    {'rank': rank, **{name: str(value) for name, value in means.items()}}
                    for rank, means in enumerate(rank_means) if means['compute_rs_task_us'] == span
                ],
                'max8_graph_task_us': str(max(m['graph_task_us'] for m in rank_means)),
                'max8_host_submit_duration_us': str(max(m['host_submit_duration_us'] for m in rank_means)),
                'host_block_entry_raw_ns_by_rank': host_entries,
                'host_block_entry_spread_us': (
                    str(Decimal(max(host_entries) - min(host_entries)) / 1000) if shared_host_clock else None),
            })
            for metric in diagnostics:
                blocks[-1][f'rank_mean_{metric}'] = [str(means[metric]) for means in rank_means]
                blocks[-1][f'max8_{metric}'] = str(max(means[metric] for means in rank_means))
            if capture_layout == TEN_CALL_GRAPH:
                for metric in ('compute_rs_task_us', *diagnostics):
                    call_maxima = [max(Decimal(indexed[path, rank, block, call][metric])
                                       for rank in range(RANKS)) for call in range(CALLS)]
                    blocks[-1][f'max8_{metric}_by_call'] = list(map(str, call_maxima))
                    field = _task_block_field(metric, capture_layout)
                    blocks[-1][field] = str(statistics.median(call_maxima[1:]))
        summary[path] = {
            'median5_compute_rs_task_us': _metric(blocks, _task_block_field('compute_rs_task_us', capture_layout)),
            'median5_graph_task_us': _metric(blocks, 'max8_graph_task_us'),
            'median5_host_submit_duration_us': _metric(blocks, 'max8_host_submit_duration_us'),
            'blocks': blocks,
        }
        for metric in diagnostics:
            summary[path][f'median5_{metric}'] = _metric(blocks, _task_block_field(metric, capture_layout))
        if path == STANDALONE_RS:
            summary[path]['median5_rs_task_us'] = summary[path].pop('median5_compute_rs_task_us')
    return summary


def _paired_span_differences(summary, capture_layout):
    overlap = summary['mega_mc2']['blocks']
    field = _task_block_field('compute_rs_task_us', capture_layout)
    comparisons = {}
    for reference in ('mega_plus_ccu_rs', 'mega_mc2_serial'):
        deltas = [Decimal(base[field]) - Decimal(fused[field])
                  for base, fused in zip(summary[reference]['blocks'], overlap)]
        comparisons[reference] = {
            'reference_minus_overlap_us_by_block': list(map(str, deltas)),
            'median_paired_saving_us': str(statistics.median(deltas)),
            'faster_blocks': sum(delta > 0 for delta in deltas),
            'equal_blocks': sum(delta == 0 for delta in deltas),
            'slower_blocks': sum(delta < 0 for delta in deltas),
        }
    return comparisons


def _shape(config, root):
    shape = config['shape']
    tp, mb, seq, heads, dim, hidden = shape
    if (any(type(value) is not int for value in shape) or (tp, heads, dim, hidden) != (8, 12, 128, 7168)
            or (mb, seq) not in SHAPES):
        raise ValueError(f'{root}: shape is outside the TP8 acceptance matrix')
    return shape


def _rank_rs_evidence(root, rank, shape, qkv_format, *, candidate):
    path = root / f'baseline_rs_rank_{rank}.json'
    selection = json.loads(path.read_text(encoding='utf-8'))
    if selection['rank'] != rank or selection['shape'] != shape:
        raise ValueError(f'{path}: RS tuner evidence has the wrong rank or shape')
    tp, mb, seq, _, _, hidden = shape
    tuner_evidence = [('baseline RS', selection)]
    if candidate:
        tuner_evidence.append(('candidate warmup', selection['candidate_group_warmup']))
    for scope, evidence in tuner_evidence:
        if (evidence['algorithm'] != 'CcuMSReduceScatterSoleMesh'
                or evidence['input_bytes_per_rank'] != tp * mb * seq * hidden * 2
                or type(evidence['selection_calls']) is not int or evidence['selection_calls'] < 1
                or evidence['allowed_calls'] != evidence['selection_calls']
                or evidence['rejected_calls'] != 0):
            raise ValueError(f'{path}: invalid {scope} tuner evidence')
    if candidate:
        native = selection['candidate_native']
        native_path = root / f'native_runtime_rank_{rank}.json'
        report = json.loads(native_path.read_text(encoding='utf-8'))
        keys = set(native['installed_binary_keys'])
        observed = {event.get('key') for event in report['events'] if event['event'] == 'installed_hit'}
        misses = {event.get('key') for event in report['events'] if event['event'] == 'installed_miss'}
        if (native['qkv_format'] != qkv_format or native['report'] != native_path.name
                or len(keys) != (1 if qkv_format == 'bf16' else 2) or report['events_dropped']
                or not keys <= observed or keys & misses):
            raise ValueError(f'{native_path}: invalid candidate Native hit evidence')
    return selection


def _require_matching_native_keys(selections, root):
    keys = {tuple(sorted(selection['candidate_native']['installed_binary_keys'])) for selection in selections}
    if len(keys) != 1:
        raise ValueError(f'{root}: candidate Native keys differ across ranks')


def _pristine_comparison(baseline, fused):
    base_config, fused_config = baseline['config'], fused['config']
    metadata = ('shape', 'mode', 'scope', 'blocks', 'warmup_per_block', 'calls_per_block',
                'qkv_format', 'paired_mx_scale', 'stream_quota', 'hccl_group_config',
                'device_allocation', 'allgather_on_rs_group', 'cache_policy', 'state_policy')
    capture_layout = fused_config.get('capture_layout', SINGLE_CALL_GRAPH)
    if (base_config.get('capture_layout', SINGLE_CALL_GRAPH) != capture_layout
            or any(base_config.get(key) != fused_config.get(key) for key in metadata)):
        raise ValueError('Pristine and MC2 profiles use different capture conditions or cards')
    base_id, fused_id = base_config['runtime_identity'], fused_config['runtime_identity']
    base_versions, _ = _runtime_signature(base_id, baseline['profile'], baseline_only=True)
    fused_versions, _ = _runtime_signature(fused_id, fused['profile'])
    common_files = RS_ARTIFACTS | {'commit', 'cpu_reference', 'mega_common', 'mega_frontend'}
    if (base_versions != fused_versions
            or any(base_id['files'][key]['sha256'] != fused_id['files'][key]['sha256']
                   for key in common_files)):
        raise ValueError('Pristine and MC2 profiles use different SDK, fixtures, tuner or upstream frontend')
    _, mb, seq, *_ = fused_config['shape']
    mc2_ccu_layout = fused_config.get('mc2_ccu_layout')
    _check_mc2_ccu_layout(base_config.get('mc2_ccu_layout'), mb, seq, False, baseline['profile'])
    _check_mc2_ccu_layout(mc2_ccu_layout, mb, seq, True, fused['profile'])
    metric = 'median5_compute_rs_task_us'
    base_us = Decimal(baseline['paths'][PATHS[0]][metric])
    serial_us = Decimal(fused['paths'][PATHS[1]][metric])
    overlap_us = Decimal(fused['paths'][PATHS[2]][metric])
    diagnostics = {}
    if capture_layout == TEN_CALL_GRAPH:
        diagnostics = {f'pristine_{key}': baseline['paths'][PATHS[0]][key]
                       for key in ('median5_producer_mix_us', 'median5_single_ccu_launch_duration_us')}
    return {'local_batch': mb, 'sequence': seq, 'capture_layout': capture_layout,
            'task_aggregation': fused['task_aggregation'],
            'mc2_ccu_layout': mc2_ccu_layout,
            'task_span_scope': _span_scope(capture_layout, False), 'pristine_mega_plus_ccu_rs_task_us': str(base_us),
            'mc2_serial_diagnostic_task_us': str(serial_us), 'mc2_overlap_task_us': str(overlap_us),
            'overlap_reduction_vs_pristine_percent': str(100 * (base_us - overlap_us) / base_us),
            'measurement': 'separate process runs with matched cards and protocol', **diagnostics}


def _runtime_signature(identity, root, *, standalone=False, baseline_only=False):
    versions = tuple(identity[key] for key in ('python', 'torch', 'torch_npu', 'dsl'))
    files = identity['files']
    expected = RS_ARTIFACTS if standalone else BASELINE_ARTIFACTS if baseline_only else MC2_ARTIFACTS
    if (any(not isinstance(value, str) or not value for value in versions)
            or not identity['python_executable'] or set(files) != expected
            or any(not entry['path'] or not re.fullmatch('[0-9a-f]{64}', entry['sha256'])
                   for entry in files.values())):
        raise ValueError(f'{root}: incomplete runtime version or artifact identity')
    return versions, tuple(sorted((role, entry['sha256']) for role, entry in files.items()))


def _allgather_group(record, path, *, standalone=False):
    if 'allgather_on_rs_group' not in record:
        raise ValueError(f'{path}: missing AllGather group configuration')
    shared = record['allgather_on_rs_group']
    if (standalone and shared is not None) or (not standalone and type(shared) is not bool):
        raise ValueError(f'{path}: invalid AllGather group configuration')
    return shared


def parse_case(root):
    config = json.loads((root / 'task_profile.json').read_text(encoding='utf-8'))
    shape = _shape(config, root)
    _, mb, sequence, *_ = shape
    if (config['mode'], config['blocks'], config['warmup_per_block'], config['calls_per_block']) != (
            'npugraph_ex', BLOCKS, 10, CALLS):
        raise ValueError(f'{root}: capture protocol differs from the acceptance protocol')
    qkv_format = config.get('qkv_format', 'bf16')
    if config['scope'] not in (STANDALONE_RS, COMPUTE_RS_SCOPE):
        raise ValueError(f'{root}: unknown device Task scope')
    standalone = config['scope'] == STANDALONE_RS
    capture_layout = config.get('capture_layout', SINGLE_CALL_GRAPH)
    if capture_layout not in (SINGLE_CALL_GRAPH, TEN_CALL_GRAPH):
        raise ValueError(f'{root}: unknown capture layout {capture_layout!r}')
    if capture_layout == TEN_CALL_GRAPH and config.get('state_policy') != TEN_CALL_STATE_POLICIES[standalone]:
        raise ValueError(f'{root}: expected independent mutable buffers and reset outside the captured graph')
    baseline_only = config.get('baseline_only', False)
    if type(baseline_only) is not bool or (standalone and baseline_only):
        raise ValueError(f'{root}: invalid baseline-only profile')
    candidate = not standalone and not baseline_only
    mc2_ccu_layout = config.get('mc2_ccu_layout')
    _check_mc2_ccu_layout(mc2_ccu_layout, mb, sequence, candidate, root)
    _allgather_group(config, root, standalone=standalone)
    _runtime_signature(config['runtime_identity'], root, standalone=standalone, baseline_only=baseline_only)
    if (config['stream_quota'] != {'aic': 32, 'aiv': 64}
            or config['hccl_group_config'] != {'hccl_buffer_size': 200, 'hccl_op_expansion_mode': 5}
            or config['cache_policy'] != 'no explicit L2 eviction'):
        raise ValueError(f'{root}: unexpected stream, HCCL or cache configuration')
    if standalone and (qkv_format != 'bf16' or config.get('paired_mx_scale')):
        raise ValueError(f'{root}: standalone RS requires BF16 inputs')
    paths = (STANDALONE_RS,) if standalone else PATHS[:1] if baseline_only else PATHS
    order = [list(paths[block % len(paths):] + paths[:block % len(paths)]) for block in range(BLOCKS)]
    if config['block_path_order'] != order:
        raise ValueError(f'{root}: unexpected path order in paired blocks')
    rows, audits, selections = [], [], []
    boot_ids = set()
    for rank in range(RANKS):
        selections.append(_rank_rs_evidence(root, rank, shape, qkv_format, candidate=candidate))

        host_path = root / f'host_block_entries_rank_{rank}.json'
        entries = json.loads(host_path.read_text(encoding='utf-8'))
        starts = entries['starts']
        if (entries['rank'] != rank or entries['clock'] != 'CLOCK_MONOTONIC_RAW' or entries['unit'] != 'ns'
                or set(starts) != set(paths) or any(len(series) != BLOCKS for series in starts.values())):
            raise ValueError(f'{host_path}: invalid host block-entry records')
        expected_order = [(block, path) for block in range(BLOCKS) for path in order[block]]
        submitted = [starts[path][block] for block, path in expected_order]
        if (any(type(value) is not int or value <= 0 for value in submitted)
                or any(a >= b for a, b in zip(submitted, submitted[1:]))):
            raise ValueError(f'{host_path}: host times disagree with paired block order')
        boot_ids.add(entries['boot_id'])
        profile_dir = root / f'profile_rank_{rank}'
        rank_rows, audit = parse_rank(profile_dir, rank, mb, paths, capture_layout=capture_layout,
                                      mc2_ccu_layout=mc2_ccu_layout, sequence=sequence)
        first_calls = sorted((row for row in rank_rows if row['call'] == 0),
                             key=lambda row: Decimal(row['host_submit_start_us']))
        if [(row['block'], row['path']) for row in first_calls] != expected_order:
            raise ValueError(f'{profile_dir}: profiler submit markers disagree with paired block order')
        for row in rank_rows:
            row['host_block_entry_raw_ns'] = starts[row['path']][row['block']] if row['call'] == 0 else None
        rows.extend(rank_rows)
        audit['host_block_entries'] = str(host_path)
        audits.append(audit)
    if candidate:
        _require_matching_native_keys(selections, root)
    shared_host_clock = len(boot_ids) == 1 and '' not in boot_ids
    summary = summarize(rows, shared_host_clock=shared_host_clock, paths=paths, capture_layout=capture_layout)
    return {'profile': str(root), 'config': config, 'baseline_rs_tuner': selections,
            'capture_layout': capture_layout, 'task_span_scope': _span_scope(capture_layout, standalone),
            'task_aggregation': ('median5_median9_max8_excluding_call_0' if capture_layout == TEN_CALL_GRAPH
                                 else 'median5_max8_rank_mean10_single_call_diagnostic'),
            'mc2_ccu_layout': mc2_ccu_layout,
            'candidate_launch_policy': ('both MC2 paths run data and finish after MIX'
                                        if mc2_ccu_layout in COMPACT_S8_SHAPES else None),
            'graph_diagnostics': ('block graph envelope and submit latency divided by ten calls'
                                  if capture_layout == TEN_CALL_GRAPH else 'one graph per logical call'),
            'raw_audit': audits, 'shared_host_block_entry_clock': shared_host_clock, 'paths': summary,
            'paired_block_differences': _paired_span_differences(summary, capture_layout) if candidate else None}, rows


def _exact_checks(records, fields, expected, path):
    keys = [tuple(row[field] for field in fields) for row in records]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError(f'{path}: missing, duplicate or unexpected checks for {fields}')


def parse_accuracy_case(root):
    if any(root.glob('accuracy_failed_rank_*.json')):
        raise ValueError(f'{root}: CPU RS tolerance failed; diagnostic reports cannot count as accuracy evidence')
    pairs = {(mode, path) for mode in ACCURACY_MODES for path in PATHS}
    steps = {(*pair, step) for pair in pairs for step in range(4)}
    expected_names = {f'accuracy_rank_{rank}.json' for rank in range(RANKS)}
    if {path.name for path in root.glob('accuracy_rank_*.json')} != expected_names:
        raise ValueError(f'{root}: expected exactly eight accuracy rank reports')
    shape, max_abs_error, rank_reports, selections = None, {}, [], []
    identity, signature = None, None
    shared_group = None
    for rank in range(RANKS):
        path = root / f'accuracy_rank_{rank}.json'
        raw = path.read_bytes()
        report = json.loads(raw)
        if report.get('cpu_rs_failures'):
            raise ValueError(f'{path}: report contains failed CPU RS checks')
        rank_shared_group = _allgather_group(report, path)
        if shared_group is not None and rank_shared_group != shared_group:
            raise ValueError(f'{path}: AllGather group configuration differs across ranks')
        shared_group = rank_shared_group
        rank_signature = _runtime_signature(report['runtime_identity'], path)
        if signature is None:
            identity, signature = report['runtime_identity'], rank_signature
        elif rank_signature != signature:
            raise ValueError(f'{path}: runtime identity differs across accuracy ranks')
        rank_shape = _shape(report, path)
        if shape is None:
            shape = rank_shape
        if (report['rank'] != rank or rank_shape != shape or report['qkv_format'] != 'bf16'
                or report['mx_scale_layout'] is not None or report['alternating_scale_exponents'] is not False):
            raise ValueError(f'{path}: expected matching rank, shape and BF16 inputs for the primary matrix')
        if (report['dynamo_recompile_after_first_step_rejected'] is not True
                or report['dynamic_input_addresses'] != 'two live banks, alternating 0/1/0/1'
                or report['cpu_reference'] != 'pinned MegaKDA FP64 and CPU FP64 rank reduction'):
            raise ValueError(f'{path}: missing graph replay or independent CPU reference evidence')
        checks, queued, readonly = (report[key] for key in ('checks', 'queued_checks', 'readonly_checks'))
        _exact_checks(checks, ('mode', 'path', 'step'), steps, path)
        _exact_checks(queued, ('mode', 'path'), pairs, path)
        _exact_checks(readonly, ('mode', 'path'), pairs, path)
        graph_capture_observed = False
        for check in checks:
            mode, step, graphs = check['mode'], check['step'], check['new_dynamo_graphs']
            if check['input_bank'] != step % 2 or check['pa_indices_include_block_zero'] is not True:
                raise ValueError(f'{path}: missing alternating inputs or valid PA block zero')
            if mode == 'npugraph_ex':
                if type(graphs) is not int or graphs < 0 or (step > 0 and graphs != 0):
                    raise ValueError(f'{path}: unexpected graph recompilation at step {step}')
                graph_capture_observed |= graphs > 0
            elif graphs is not None:
                raise ValueError(f'{path}: unexpected graph counter on eager path')
            error = check['output_max_abs_error']
            if type(error) not in (int, float) or not math.isfinite(error) or error < 0:
                raise ValueError(f'{path}: invalid maximum absolute error')
            key = f'{mode}/{check["path"]}'
            max_abs_error[key] = max(max_abs_error.get(key, 0.0), error)
        if not graph_capture_observed:
            raise ValueError(f'{path}: graph compilation was not observed')
        if any(row['calls_before_sync'] != 2 for row in queued):
            raise ValueError(f'{path}: missing two-call check before synchronization')
        for row in queued:
            requires_original = row['mode'] == 'eager' and row['path'] != PATHS[0]
            if row.get('original_outputs_checked') is not requires_original:
                raise ValueError(f'{path}: missing eager MC2 output lifetime check')
        if any(row['checkpoint_bitwise_unchanged'] is not True for row in readonly):
            raise ValueError(f'{path}: missing bitwise checkpoint preservation')
        rank_reports.append({'rank': rank, 'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()})
        selections.append(_rank_rs_evidence(root, rank, shape, 'bf16', candidate=True))
    _require_matching_native_keys(selections, root)
    return {'shape': shape, 'rank_reports': rank_reports, 'output_max_abs_error': max_abs_error,
            'allgather_on_rs_group': shared_group,
            'baseline_rs_tuner': selections, 'runtime_identity': identity}


def _write_csv(path, rows):
    with path.open('x', encoding='utf-8', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profiles', type=Path, nargs='*', help='Probe output directories with device Tasks')
    parser.add_argument('--accuracy-profiles', type=Path, nargs='+', default=[],
                        help='BF16 probe output directories from --accuracy-only --mode npugraph_ex')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if not args.profiles and not args.accuracy_profiles:
        parser.error('Provide a device Task profile or --accuracy-profiles')
    cases, calls, comparison, found = [], [], [], set()
    rs_cases, baseline_cases, fused_cases = {}, {}, {}
    weight_config = None
    signature = None
    profile_layout = None
    for root in args.profiles:
        case, rows = parse_case(root)
        if profile_layout is not None and profile_layout != case['capture_layout']:
            raise ValueError(f'{root}: analyze each capture layout in a separate report')
        profile_layout = case['capture_layout']
        _, mb, seq, *_ = case['config']['shape']
        cases.append(case)
        calls.extend({'local_batch': mb, 'sequence': seq, **row} for row in rows)
        if STANDALONE_RS in case['paths']:
            if (mb, seq) in rs_cases:
                raise ValueError(f'Duplicate standalone RS profile shape {(mb, seq)}')
            timing = case['paths'][STANDALONE_RS]
            rs_cases[mb, seq] = {
                'local_batch': mb, 'sequence': seq,
                'capture_layout': profile_layout, 'task_span_scope': case['task_span_scope'],
                'task_aggregation': case['task_aggregation'],
                'rs_task_us': timing['median5_rs_task_us'],
                'graph_task_us': timing['median5_graph_task_us'],
                'host_submit_duration_us': timing['median5_host_submit_duration_us'],
                'historical_rs_reference_us': 37 if (mb, seq) == (8, 8) else None,
            }
            if profile_layout == TEN_CALL_GRAPH:
                rs_cases[mb, seq]['median5_single_ccu_launch_duration_us'] = timing['median5_single_ccu_launch_duration_us']
            continue
        if case['config'].get('baseline_only', False):
            if (mb, seq) in baseline_cases:
                raise ValueError(f'Duplicate baseline-only profile shape {(mb, seq)}')
            baseline_cases[mb, seq] = case
            continue
        case_signature = (_runtime_signature(case['config']['runtime_identity'], root),
                          case['config']['allgather_on_rs_group'])
        if signature is not None and signature != case_signature:
            raise ValueError(f'{root}: mixed runtime or AllGather group configurations in the TP8 matrix')
        signature = case_signature
        config = (case['config'].get('qkv_format', 'bf16'), case['config'].get('paired_mx_scale', False))
        if weight_config is not None and config != weight_config:
            raise ValueError('Use one QKV format and MX scale layout per comparison matrix')
        weight_config = config
        if (mb, seq) in found:
            raise ValueError(f'Duplicate profile shape {(mb, seq)}')
        found.add((mb, seq))
        fused_cases[mb, seq] = case
        medians = [Decimal(case['paths'][path]['median5_compute_rs_task_us']) for path in PATHS]
        baseline, serial, overlap = medians
        paired = case['paired_block_differences']
        comparison.append({
            'local_batch': mb, 'sequence': seq,
            'capture_layout': profile_layout, 'task_span_scope': case['task_span_scope'],
            'task_aggregation': case['task_aggregation'],
            'mc2_ccu_layout': case['mc2_ccu_layout'], 'candidate_launch_policy': case['candidate_launch_policy'],
            **{f'{path}_task_us': str(value) for path, value in zip(PATHS, medians)},
            'overlap_reduction_vs_native_percent': str(100 * (baseline - overlap) / baseline),
            'overlap_reduction_vs_serial_percent': str(100 * (serial - overlap) / serial),
            'overlap_vs_native': 'faster' if overlap < baseline else 'slower' if overlap > baseline else 'equal',
            'overlap_vs_serial': 'faster' if overlap < serial else 'slower' if overlap > serial else 'equal',
            'median_paired_saving_vs_native_us': paired[PATHS[0]]['median_paired_saving_us'],
            'median_paired_saving_vs_serial_us': paired[PATHS[1]]['median_paired_saving_us'],
        })
    accuracy = {}
    for root in args.accuracy_profiles:
        case = parse_accuracy_case(root)
        case_signature = (_runtime_signature(case['runtime_identity'], root), case['allgather_on_rs_group'])
        if signature is not None and signature != case_signature:
            raise ValueError(f'{root}: mixed runtime or AllGather group configurations in the TP8 matrix')
        signature = case_signature
        _, mb, seq, *_ = case['shape']
        if (mb, seq) in accuracy:
            raise ValueError(f'Duplicate accuracy shape {(mb, seq)}')
        accuracy[mb, seq] = case
    pristine_comparison = [
        _pristine_comparison(baseline_cases[key], fused_cases[key])
        for key in sorted(baseline_cases.keys() & fused_cases.keys())
    ]
    missing = SHAPES - found
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if calls:
        _write_csv(args.output_dir / 'task_calls.csv', calls)
    if comparison:
        _write_csv(args.output_dir / 'task_comparison.csv',
                   sorted(comparison, key=lambda row: (row['sequence'], row['local_batch'])))
    if rs_cases:
        _write_csv(args.output_dir / 'standalone_rs.csv', [rs_cases[key] for key in sorted(rs_cases)])
    if pristine_comparison:
        _write_csv(args.output_dir / 'pristine_baseline_comparison.csv', pristine_comparison)
    with (args.output_dir / 'task_summary.json').open('x', encoding='utf-8') as out:
        json.dump({'complete_shape_matrix': not missing, 'missing_shapes': sorted(missing),
                   'qkv_format': weight_config[0] if weight_config else None,
                   'paired_mx_scale': weight_config[1] if weight_config else None,
                   'allgather_on_rs_group': signature[1] if signature is not None else None,
                   'capture_layout': profile_layout,
                   'standalone_rs': list(rs_cases.values()),
                   'baseline_only_profiles': [
                       {'local_batch': mb, 'sequence': seq, **baseline_cases[mb, seq]['paths'][PATHS[0]]}
                       for mb, seq in sorted(baseline_cases)
                   ],
                   'pristine_baseline_comparison': pristine_comparison,
                   'accuracy_evidence': {
                       'complete_shape_matrix': accuracy.keys() == SHAPES,
                       'missing_shapes': sorted(SHAPES - accuracy.keys()),
                       'cases': [accuracy[key] for key in sorted(accuracy)],
                   },
                   'algorithm_evidence': 'Scoped baseline MS tuner callbacks on all ranks and CCU_LAUNCH in each graph',
                   'cases': cases}, out, indent=2)
        out.write('\n')


if __name__ == '__main__':
    main()
