"""Strict saved-artifact forward500 scoring; no device execution or fallback.

Original L2 cross_check AST/formulas are byte-pinned. Artifact failures remain in
the fixed 500-row / 1500-slot denominator. Numeric flattening occurs only after
all original output shapes have been validated against the pinned CSV.
"""
import argparse
import ast
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
from backend_contract import FORWARD_BACKENDS, validate_backend
from backend_contract import require_sha, validate_aclnn_receipt

CSV_SHA = '3ba61269643e095a99a6a7e8dfb7a601d365d59ad0a7d3413da1e0f905aaa572'
BUILDER_SHA = 'd47d7b147bc7ece1150886df591cd7f3c83ba9cfbd1b542956276e4cb5625d3c'
JUDGE_SHA = '2d60ae4a1fef720adcca63db24124a7301e5dee3f373c505b67d60c2f6e8ba6b'
RESOLVE_SHA = 'f9d9ab566b7afcb87cb523bdcc39294da4976f3272353b207f47cf19dfc0399c'
SLOTS = ('y', 'h_n', 'c_n')
BACKENDS = ('npu', 'cpu', 'cuda')
JUDGE_DIR = Path(__file__).resolve().parent / 'judge'


class ArtifactError(ValueError):
    def __init__(self, state, message):
        self.state = state
        super().__init__(message)


def require(value, message):
    if not value:
        raise ArtifactError('INVALID', message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def row_contract(idx, row):
    require(row['api_name'] == 'npu_vf_testkits.lstm', f'{idx}: not a forward API')
    attrs = ast.literal_eval(row['attributes'])
    shapes = ast.literal_eval(row['tensor_view_shapes'])
    dtypes = ast.literal_eval(row['tensor_dtypes'])
    flat_shapes = [list(s) for s in (shapes[0], *shapes[1], *shapes[2])]
    flat_dtypes = [dtypes[0], *dtypes[1], *dtypes[2]]
    dtype = dtypes[0]
    require(dtype in ('float32', 'float16', 'bfloat16') and set(flat_dtypes) == {dtype},
            f'{idx}: unexpected declared dtypes')
    require(len(flat_shapes) == len(flat_dtypes), f'{idx}: input schema length mismatch')
    x, (h, c) = shapes[:2]
    require(len(x) == len(h) == len(c) == 3, f'{idx}: unexpected tensor ranks')
    directions = 2 if attrs['bidirectional'] else 1
    return dict(idx=idx, name=row['testcase_name'], dtype=dtype, attributes=attrs,
                input_shapes=flat_shapes, input_dtypes=flat_dtypes,
                output_shapes=dict(y=[x[0], x[1], h[-1] * directions], h_n=list(h), c_n=list(c)))


def load_csv(path):
    require(sha(path) == CSV_SHA, 'CSV SHA mismatch: cannot claim this is the pinned forward500')
    with Path(path).open(newline='') as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 500, 'Exactly 500 CSV rows required')
    require(len({r['testcase_name'] for r in rows}) == 500, 'Duplicate testcase names')
    return [row_contract(i, r) for i, r in enumerate(rows)]


def load_judge(judge_dir=None):
    directory = Path(judge_dir) if judge_dir is not None else JUDGE_DIR
    judge, resolve = directory / 'cross_check.py', directory / 'resolve.py'
    require(sha(judge) == JUDGE_SHA and sha(resolve) == RESOLVE_SHA, 'Original judge bytes changed')
    env = {'np': np, 'ComparisonBase': object,
           'EachCompareResult': lambda verdict, **kwargs: dict(verdict=verdict, **kwargs),
           'register_comparison': lambda _: lambda c: c,
           'FAIL_REASONS': {'third_party_unavailable': 'third_party_unavailable',
                           'nan_inf_mismatch': 'nan_inf_mismatch',
                           'small_value_exceeded': 'small_value_exceeded {ratio}',
                           'ratio_exceeded': 'ratio_exceeded {exceeded}'}}
    tree = ast.parse(judge.read_text())
    tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    exec(compile(tree, str(judge), 'exec'), env)
    nodes = [n for n in ast.parse(resolve.read_text()).body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id in ('LEVEL_PRESETS', 'SMALL_VALUE') for t in n.targets)]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(resolve), 'exec'), env)
    return env


def load_artifact(root, backend, case, library_sha, expected_backend=None,
                  aclnn_library_sha=None, opp_manifest_sha=None):
    idx = case['idx']
    stem = f'idx{idx:04d}-{backend}'
    receipt = Path(root) / f'{stem}.json'
    if not receipt.is_file():
        raise ArtifactError('MISSING', f'{backend}: missing receipt {receipt.name}')
    env = json.loads(receipt.read_text())
    state = env.get('status')
    if state != 'ok':
        category = 'TIMEOUT' if state == 'timeout' else 'ERROR'
        raise ArtifactError(category, f"{backend}: status={state!r}; {env.get('error', '')}")
    for key, expected in (('idx', idx), ('name', case['name']), ('backend', backend),
                          ('case_dtype', case['dtype']), ('attributes', case['attributes']),
                          ('csv_sha256', CSV_SHA), ('builder_sha256', BUILDER_SHA),
                          ('input_family', 'name-seeded-forward500')):
        require(env.get(key) == expected, f'{backend}: {key} mismatch')
    require(env.get('dtype') == ('float64' if backend == 'cpu' else case['dtype']),
            f'{backend}: execution dtype mismatch')
    require(valid_sha(env.get('runner_sha256')), f'{backend}: missing/invalid runner SHA')
    hashes = env.get('input_hashes')
    require(isinstance(hashes, list) and len(hashes) == len(case['input_shapes']),
            f'{backend}: input hash count mismatch')
    names = []
    for record, shape, dtype in zip(hashes, case['input_shapes'], case['input_dtypes']):
        require(set(record) == {'name', 'shape', 'dtype', 'sha256'}, f'{backend}: input record schema')
        require(record['shape'] == shape and record['dtype'] == dtype and valid_sha(record['sha256']),
                f'{backend}: input shape/dtype/hash mismatch')
        require(isinstance(record['name'], str) and bool(record['name']), f'{backend}: unnamed input')
        names.append(record['name'])
    require(len(set(names)) == len(names), f'{backend}: duplicate input name')
    if backend == 'npu':
        require(env.get('library_sha256') == library_sha, 'NPU library SHA mismatch')
        require(env.get('forward_backend') in FORWARD_BACKENDS, 'NPU forward backend not recorded')
        require(env.get('requested_forward_backend') == env['forward_backend'], 'NPU requested/observed backend mismatch')
        if expected_backend is not None:
            validate_backend(expected_backend, env['forward_backend'])
        if env['forward_backend'] == 'aclnn':
            validate_aclnn_receipt(env, aclnn_library_sha, opp_manifest_sha)
    else:
        require(env.get('torch') == '2.12.1+cu132', f'{backend}: wrong fixed reference torch')
    if backend == 'cuda':
        require(env.get('cuda_build') == '13.2', 'GPU build CUDA mismatch')
        require(env.get('reference_contract_qualified') is True and
                env.get('reference_contract') == 'direct_default_cuda_vf_no_backend_disabling_retry',
                'GPU reference contract unqualified')
        require(env.get('execution_autocast_enabled') is False, 'GPU autocast contract mismatch')
        flags = env.get('backend_effective', {})
        require(flags.get('cudnn_allow_tf32') is True and flags.get('matmul_allow_tf32') is True,
                'GPU TF32 permission mismatch')
        require(env.get('actual_backend') in ('cudnn', 'native_cuda', 'other_cuda_observed'),
                'GPU actual backend not recorded')
    require(env.get('output_file') == f'{stem}.npz', f'{backend}: output filename mismatch')
    path = Path(root) / f'{stem}.npz'
    if not path.is_file():
        raise ArtifactError('MISSING', f'{backend}: missing output {path.name}')
    require(sha(path) == env.get('output_sha256'), f'{backend}: output hash mismatch')
    outputs = {}
    with np.load(path, allow_pickle=False) as saved:
        require(set(SLOTS).issubset(saved.files), f'{backend}: required output slot missing')
        for slot in SLOTS:
            value = saved[slot]
            require(value.dtype == np.float64, f'{backend}/{slot}: saved dtype must be float64')
            require(list(value.shape) == case['output_shapes'][slot], f'{backend}/{slot}: original output shape mismatch')
            for suffix, predicate in (('isnan', np.isnan), ('isposinf', np.isposinf), ('isneginf', np.isneginf)):
                key = f'{slot}_{suffix}'
                if key in saved.files:
                    require(saved[key].dtype == np.bool_ and saved[key].shape == value.shape and
                            np.array_equal(saved[key], predicate(value)), f'{backend}/{slot}: stored special mask mismatch')
            outputs[slot] = value.copy()
    return outputs, env, dict(receipt_sha256=sha(receipt), output_sha256=sha(path),
                              runner_sha256=env['runner_sha256'])


def counts(value):
    return dict(elements=value.size, finite=int(np.isfinite(value).sum()), nan=int(np.isnan(value).sum()),
                posinf=int(np.isposinf(value).sum()), neginf=int(np.isneginf(value).sum()))


def score_slot(name, tensors, dtype, judge):
    t, g, b = (tensors[k][name] for k in BACKENDS)
    # Shapes were checked BEFORE this reshape; original judge's diagnostic-index
    # helper expects 1D, so flatten only inside the unchanged comparison adapter.
    obj = judge['CrossCheckComparison']()
    obj.MAX_DIFF_OUTPUT = 20
    obj.output, obj.golden, obj.third_party = t.reshape(-1), g.reshape(-1), b.reshape(-1)
    obj.tol_options = {**judge['LEVEL_PRESETS']['L2'], **judge['SMALL_VALUE'][dtype], 'level': 'L2'}
    result = obj.compare_impl()
    diff = result.pop('diff_index', None)
    special = ~np.isfinite(t) | ~np.isfinite(g) | ~np.isfinite(b)
    same = lambda x, y: ((np.isnan(x) & np.isnan(y)) | (np.isposinf(x) & np.isposinf(y)) |
                         (np.isneginf(x) & np.isneginf(y)) | (np.isfinite(x) & np.isfinite(y) & (x == y)))
    special_bad = special & ~(same(t, b) | (~np.isfinite(g) & same(t, g)))
    require(bool(special_bad.any()) == (not obj._check_special(obj.output, obj.golden, obj.third_party,
                                                           special.reshape(-1))), 'Special diagnostic disagrees with judge')
    large = ~special & (np.abs(g) >= obj.tol_options['small_value'])
    points = np.argwhere(special_bad)[:20]
    examples = [dict(index=p.tolist(), npu=float(t[tuple(p)]), cpu=float(g[tuple(p)]),
                     cuda=float(b[tuple(p)])) for p in points]
    return dict(slot=name, status='SCORED', shape=list(t.shape), empty_shape_contract=t.size == 0,
                counts={k: counts(tensors[k][name]) for k in BACKENDS},
                special_positions=int(special.sum()), special_failures=int(special_bad.sum()),
                special_failure_examples=examples, common_finite=int((~special).sum()),
                large_positions=int(large.sum()), small_positions=int((~special & ~large).sum()),
                finite_diff_examples=[] if diff is None else [list(np.unravel_index(int(i), t.shape)) for i in diff],
                **result)


def score_all(csv_path, roots, library_sha, judge_dir=None, expected_backend=None,
              aclnn_library_sha=None, opp_manifest_sha=None):
    require(expected_backend in FORWARD_BACKENDS, 'Explicit NPU forward backend required for scoring')
    if expected_backend == 'aclnn':
        require_sha(aclnn_library_sha, 'expected ACLNN library')
        require_sha(opp_manifest_sha, 'expected OPP manifest')
    elif aclnn_library_sha is not None or opp_manifest_sha is not None:
        raise ArtifactError('INVALID', 'ACLNN identity expectations require backend aclnn')
    require(valid_sha(library_sha), 'Explicit valid expected NPU library SHA required')
    cases, judge = load_csv(csv_path), load_judge(judge_dir)
    rows = []
    for case in cases:
        row = {k: case[k] for k in ('idx', 'name', 'dtype')}
        loaded, envs, receipts, errors = {}, {}, {}, []
        for backend in BACKENDS:
            try:
                loaded[backend], envs[backend], receipts[backend] = load_artifact(
                    roots[backend], backend, case, library_sha, expected_backend,
                    aclnn_library_sha, opp_manifest_sha)
            except Exception as exc:
                errors.append(dict(backend=backend, state=exc.state if isinstance(exc, ArtifactError) else 'INVALID',
                                   reason=f'{type(exc).__name__}: {exc}'))
        if not errors:
            if not envs['npu']['input_hashes'] == envs['cpu']['input_hashes'] == envs['cuda']['input_hashes']:
                errors.append(dict(backend='join', state='INVALID', reason='Ordered input hashes differ across NPU/CPU/GPU'))
        row['receipts'] = receipts
        if errors:
            row.update(verdict='NOT_SCORED', artifact_errors=errors,
                       slots=[dict(slot=s, status='NOT_SCORED', verdict='NOT_SCORED', is_pass=False) for s in SLOTS])
        else:
            row['actual_gpu_backend'] = envs['cuda']['actual_backend']
            row['slots'] = []
            for name in SLOTS:
                try:
                    row['slots'].append(score_slot(name, loaded, case['dtype'], judge))
                except Exception as exc:
                    row['slots'].append(dict(slot=name, status='SCORING_ERROR', verdict='NOT_SCORED', is_pass=False,
                                             error=f'{type(exc).__name__}: {exc}'))
            row['verdict'] = ('NOT_SCORED' if any(s['status'] != 'SCORED' for s in row['slots']) else
                              'PASS' if all(s['is_pass'] for s in row['slots']) else 'FAIL')
        rows.append(row)
    row_counts = Counter(r['verdict'] for r in rows)
    slots = [s for r in rows for s in r['slots']]
    slot_counts = Counter(s['verdict'] for s in slots)
    require(len(rows) == 500 and len(slots) == 1500, 'Internal denominator invariant failed')
    return dict(scope='Pinned name-seeded forward500 only; no backward; saved-artifact scoring only',
        forward_backend=expected_backend,
        aclnn_library_sha256=aclnn_library_sha, opp_manifest_sha256=opp_manifest_sha,
        npu_identity_scope='static_file_manifest; actual_loaded_trace_requires_separate_evidence',
        csv_sha256=CSV_SHA, builder_sha256=BUILDER_SHA, judge_sha256=JUDGE_SHA, resolve_sha256=RESOLVE_SHA,
        scorer_sha256=sha(__file__), expected_npu_library_sha256=library_sha,
        cpu_golden='CPU FP64 / torch 2.12.1+cu132', gpu_reference='torch 2.12.1+cu132 default CUDA VF dispatch',
        criterion='Original cross_check L2; MARE/MERE/RMSE fields are NPU/GPU error ratios, not raw errors',
        nonfinite_json_encoding='Nonfinite diagnostic scalars are strings NaN/+Inf/-Inf; never zero or null',
        summary=dict(rows_total=500, rows_passed=row_counts['PASS'], rows_failed=row_counts['FAIL'],
                     rows_not_scored=row_counts['NOT_SCORED'], rows_not_passed=500-row_counts['PASS'],
                     slots_total=1500, slots_passed=slot_counts['PASS'], slots_failed=slot_counts['FAIL'],
                     slots_not_scored=slot_counts['NOT_SCORED'], slots_not_passed=1500-slot_counts['PASS'],
                     complete=row_counts['NOT_SCORED'] == 0, all_passed=row_counts['PASS'] == 500), rows=rows)


def json_safe(value):
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return 'NaN' if math.isnan(value) else '+Inf' if value > 0 else '-Inf'
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def markdown(report):
    s = report['summary']
    lines = ['# Forward500 strict three-party scoring', '',
        f"NPU forward backend: **{report['forward_backend']}** (raw_diagnostic is not host/public-API acceptance).", '',
        f"Rows: **{s['rows_passed']}/500 PASS**, {s['rows_failed']} numerical FAIL, {s['rows_not_scored']} NOT_SCORED.",
        f"Slots: **{s['slots_passed']}/1500 PASS**, {s['slots_failed']} numerical FAIL, {s['slots_not_scored']} NOT_SCORED.", '',
        'Missing, timeout, error, invalid receipts and scoring errors remain in the denominator; none is PASS.',
        'Empty outputs are scored only after exact CSV-shape validation; they are shape-contract checks, not nonempty computation.',
        'CPU FP64 and same-declared-dtype cu132 GPU references; original L2 three-party judge unchanged. No backward.',
        'MARE/MERE/RMSE reported by the judge are NPU/GPU error ratios, with the original denominator floor and small-value rule.',
        'The JSON retains all 500 rows / 1500 slots, hashes, original shapes, special-value counts and failure examples.', '',
        '| Row | Case | dtype | Verdict | y / h_n / c_n | Special failed positions | Artifact/scoring issue |',
        '|---:|---|---|---|---|---:|---|']
    for row in report['rows']:
        issues = '; '.join(e['reason'] for e in row.get('artifact_errors', []))
        issues += '; '.join(s.get('error', '') for s in row['slots'] if s.get('error'))
        text = [str(row['idx']), row['name'], row['dtype'], row['verdict'],
                ' / '.join(s['verdict'] for s in row['slots']),
                str(sum(s.get('special_failures', 0) for s in row['slots'])) if row['verdict'] != 'NOT_SCORED' else 'not scored',
                issues or '—']
        lines.append('| ' + ' | '.join(t.replace('|', '\\|').replace('\n', ' ') for t in text) + ' |')
    return '\n'.join(lines) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv', type=Path, default=Path(__file__).resolve().parent / 'forward.csv')
    p.add_argument('--backend', choices=FORWARD_BACKENDS, required=True)
    p.add_argument('--aclnn-library-sha256')
    p.add_argument('--opp-manifest-sha256')
    for backend in BACKENDS:
        p.add_argument(f'--{backend}', type=Path, required=True)
    p.add_argument('--npu-library-sha256', required=True)
    p.add_argument('--judge-dir', type=Path, default=JUDGE_DIR,
                   help='Directory with the exact byte-pinned cross_check.py and resolve.py; no formula override')
    p.add_argument('--json', type=Path, required=True)
    p.add_argument('--markdown', type=Path, required=True)
    a = p.parse_args()
    require(a.json.resolve() != a.markdown.resolve(), 'JSON and Markdown destinations must differ')
    require(not a.json.exists() and not a.markdown.exists(), 'Refusing to overwrite scoring reports')
    result = score_all(a.csv, {b: getattr(a, b) for b in BACKENDS}, a.npu_library_sha256,
                       a.judge_dir, expected_backend=a.backend,
                       aclnn_library_sha=a.aclnn_library_sha256, opp_manifest_sha=a.opp_manifest_sha256)
    with a.json.open('x') as f:
        json.dump(json_safe(result), f, indent=2, allow_nan=False)
        f.write('\n')
    with a.markdown.open('x') as f:
        f.write(markdown(result))
    print(json.dumps(result['summary']))
    return 0 if result['summary']['all_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
