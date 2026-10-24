# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
"""Raw-byte assertions shared by ACLNN ST and future white-box tests."""
import hashlib
import json
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_asset(root, descriptor):
    path = Path(root) / descriptor['path']
    data = path.read_bytes()
    require(len(data) == descriptor['bytes'], f'Asset length: {path}')
    require(hashlib.sha256(data).hexdigest() == descriptor['sha256'], f'Asset hash: {path}')
    return np.frombuffer(data, dtype=np.uint8)


def compare_outputs(case, y, scale, expected_y, expected_scale, exact_mask):
    """Never apply NVFP4 tolerance to legacy outputs, scales, signs or specials."""
    require(y.shape == expected_y.shape, 'y byte length')
    require(scale.shape == expected_scale.shape, 'scale byte length')
    metrics = {'scale_errors': int(np.count_nonzero(scale != expected_scale))}
    if case['checker'] == 'CL':
        metrics['legacy_byte_errors'] = int(np.count_nonzero(y != expected_y))
    else:
        actual = np.stack((y & 15, y >> 4), axis=-1).ravel()
        expected = np.stack((expected_y & 15, expected_y >> 4), axis=-1).ravel()
        require(exact_mask.size == actual.size, 'special mask length')
        mask = exact_mask.astype(bool)
        # Numerical ranks coalesce +/-0; signs remain separately exact.
        ranks = np.array([7, 8, 9, 10, 11, 12, 13, 14, 7, 6, 5, 4, 3, 2, 1, 0])
        distance = np.abs(ranks[actual] - ranks[expected])
        metrics.update(
            sign_errors=int(np.count_nonzero((actual & 8) != (expected & 8))),
            special_errors=int(np.count_nonzero(actual[mask] != expected[mask])),
            max_adjacent_ulp=int(distance.max(initial=0)),
            ordinary_ulp_errors=int(np.count_nonzero(distance[~mask] > 1)),
        )
    metrics['passed'] = all(v == 0 for k, v in metrics.items() if k.endswith('errors'))
    return metrics


def check_case(case, directory, asset_root):
    directory = Path(directory)
    meta = json.loads((directory / 'metadata.json').read_text())
    require(meta['id'] == case['id'], 'case identity')
    require(meta.get('evidence_kind') == 'device' or case['run'] == 'INFER_ONLY', 'device evidence required')
    require(meta.get('source_sha256') and meta.get('binary_sha256'), 'source/binary provenance')
    if case['run'] == 'INFER_ONLY':
        require(meta.get('build_evidence_sha256'), 'Graph UT build provenance missing')
        require(meta['graph_status'] == 'GRAPH_SUCCESS', 'graph status')
        for field in ('y_shape', 'scale_shape', 'y_dtype', 'scale_dtype'):
            require(meta[field] == case[field], field)
        require(Path(meta['graph_evidence_path']).is_file(), 'graph evidence missing')
        return {'passed': True, 'graph_status': 'GRAPH_SUCCESS'}
    require(meta['loaded_from_current_build'], 'current build must be loaded')
    require(meta['loaded_library_paths'] and meta['loaded_library_hashes'], 'loaded libraries missing')
    require(meta['get_workspace_status'] == case['status'], 'GetWorkspaceSize status')
    require(meta['input_after_sha256'] == case['input']['sha256'], 'input modified')
    for name in ('y', 'scale'):
        require((directory / f'{name}_guards.bin').read_bytes() == bytes([165]) * 64, f'{name} guards')
    if case['status']:
        require(meta['launch_count'] == 0 and meta['output_unchanged'], 'invalid input launched/modified output')
        return {'passed': True, 'expected_error': case['status']}
    require(meta['execute_status'] == 0 and meta['synchronize_status'] == 0, 'execute/synchronize')
    require(meta['launch_count'] == 1, 'exactly one two-stage invocation')
    if 0 in case['shape']:
        require(meta.get('empty_no_kernel_verified') is True and meta['actual_kernel_launch_count'] == 0,
                'Empty invocation provenance missing')
    else:
        require(meta.get('kernel_selection_verified') is True, 'Actual kernel selection provenance missing')
    for field in ('y_shape', 'scale_shape', 'y_dtype', 'scale_dtype'):
        require(meta[field] == case[field], field)
    y, scale = [np.frombuffer((directory / f'{name}.bin').read_bytes(), np.uint8) for name in ('y', 'scale')]
    expected = [read_asset(asset_root, case['expected'][name]) for name in ('y', 'scale', 'exact_mask')]
    metrics = compare_outputs(case, y, scale, *expected)
    if 'multi_ub' in case['tags']:
        evidence = Path(meta['tiling_evidence_path'])
        require(evidence.is_file() and sha256(evidence) == meta['tiling_evidence_sha256'], 'tiling evidence')
        require(meta['max_ub_iterations_per_core'] >= 2, 'multiple UB iterations not demonstrated')
    return metrics
