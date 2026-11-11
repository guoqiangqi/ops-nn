"""Recover MC2 Task metrics from an existing eight-rank capture, without rerunning NPU work.

    python reparse_mc2_tasks.py mc2-only-results/task_run_0a07d0835cb8

Multiple task_time CSV exports are matched by schema and full Task identity/timing
against the raw device JSON. Matching duplicate exports are counted once. Missing
or inconsistent evidence still fails. Sources remain unchanged; each reparse uses
a new output directory. The acceptance reduction keeps all first calls.
"""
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



def main():
    import argparse
    from datetime import datetime, timezone
    import sys
    import uuid

    parser = argparse.ArgumentParser(description='Reparse saved eight-rank MC2 profiles; Python standard library only, no NPU access.')
    parser.add_argument('run_dir', type=Path, help='Existing task_run directory containing profile_rank_0 through profile_rank_7')
    parser.add_argument('--output-dir', type=Path, help='New directory for this analysis; existing paths are never overwritten')
    args = parser.parse_args()
    source = args.run_dir.resolve()
    if not source.is_dir():
        parser.error(f'Run directory does not exist: {source}')
    output = args.output_dir.resolve() if args.output_dir else source / 'offline_reparse' / (
        datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    reports, diagnostics = [], []
    print('Reading saved profiles; no torch import, NPU call, or new measurement.', flush=True)
    for rank in range(8):
        profile = source / f'profile_rank_{rank}'
        try:
            report = parse_mc2_task_profile(profile, rank)
            reports.append(report)
            diagnostics.append({'rank': rank, 'ok': True, 'profile': str(profile),
                                'logical_calls': len(report['rows']), 'csv_selection': report['csv_selection']})
            print(f'rank {rank}: {len(report["rows"])} calls; {len(report["csv_selection"]["matching_exports"])} matching CSV export(s), counted once', flush=True)
        except Exception as exc:
            item = {'rank': rank, 'ok': False, 'profile': str(profile), 'error': f'{type(exc).__name__}: {exc}'}
            diagnostics.append(item)
            print(f'rank {rank}: {item["error"]}', file=sys.stderr, flush=True)
    audit = {'source_run_dir': str(source), 'output_dir': str(output), 'offline_reparse_only': True,
             'raw_profiles_modified': False, 'ranks': diagnostics}
    (output / 'reparse_diagnostics.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    if len(reports) != 8:
        print(f'No acceptance number generated. Diagnostics: {output / "reparse_diagnostics.json"}', file=sys.stderr)
        return 2
    result = summarize_mc2_tasks(reports, output)
    result.update(offline_reparse_only=True, source_run_dir=str(source),
                  execution_validation_note='This command checks saved Task evidence only. Original probe logs establish eager/replay checks, warmups and execution configuration.')
    (output / 'mc2_task_summary.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'primary_complete_compute_RS_Task_us': result['primary_complete_compute_RS_Task_us'],
                      'legacy_diagnostic_NOT_acceptance': result['legacy_diagnostic_NOT_acceptance'],
                      'CSV': str(output / 'mc2_task_calls.csv'), 'summary': str(output / 'mc2_task_summary.json')}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
