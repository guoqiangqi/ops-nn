# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
"""CPU tests of the checker; these are never reported as NPU tests."""
import numpy as np
import pytest

from nvfp4_checker import compare_outputs
from nvfp4_golden import FP4, encode_nearest, nvfp4_reference


def compare(actual, expected, mask=(0, 0), scale=(56, 0), expected_scale=(56, 0), checker='C3'):
    return compare_outputs({'checker': checker}, np.array(actual, np.uint8),
                           np.array(scale, np.uint8), np.array(expected, np.uint8),
                           np.array(expected_scale, np.uint8), np.array(mask, np.uint8))


def test_adjacent_nonuniform_value_allowed():
    # 4 -> 6 is one representable step despite absolute distance two.
    assert compare([0x77], [0x66])['passed']


def test_two_steps_rejected():
    assert not compare([0x77], [0x55])['passed']


def test_sign_and_signed_zero_exact():
    assert not compare([0x80], [0x00])['passed']
    assert not compare([0x88], [0x00], mask=(1, 1))['passed']


def test_special_one_step_rejected():
    assert not compare([0x66], [0x77], mask=(1, 1))['passed']


def test_scale_and_pad_exact():
    assert not compare([0x77], [0x77], scale=(57, 0))['passed']
    assert not compare([0x77], [0x77], scale=(56, 1))['passed']


def test_legacy_never_uses_new_tolerance():
    assert not compare([0x77], [0x66], checker='CL')['passed']


def test_length_mismatch_rejected():
    with pytest.raises(AssertionError, match='byte length'):
        compare([], [0x77])


@pytest.mark.parametrize('mode,expected', [('rint', [0, 2, 8, 10]),
                                         ('round', [1, 2, 9, 10]),
                                         ('floor', [0, 1, 9, 10])])
def test_round_modes(mode, expected):
    actual = encode_nearest(np.array([.25, .75, -.25, -.75], np.float32), FP4, mode)
    assert actual.tolist() == expected


def test_finite_extreme_saturates():
    values = np.array([np.finfo(np.float32).max, -np.finfo(np.float32).max], np.float32)
    assert encode_nearest(values, FP4).tolist() == [7, 15]


def test_nan_tail_padding_excluded():
    x = np.array([6] * 32 + [np.nan, np.nan], np.float16).reshape(1, 34)
    y, scale, mask = nvfp4_reference(x)
    assert scale.tolist() == [56, 56, 127, 0]
    assert y[-1] == 0x77 and mask[-2:].tolist() == [1, 1]


def test_zero_amax_and_scale_underflow_differ():
    zeros = np.array([0., -0.] * 8, np.float16).reshape(1, 16)
    y, scale, _ = nvfp4_reference(zeros, max_low_bound=6)
    assert y.tolist() == [0x80] * 8 and scale.tolist() == [0, 0]
    tiny = zeros.copy()
    tiny[0, 0] = np.nextafter(np.float16(0), np.float16(1))
    y, scale, mask = nvfp4_reference(tiny)
    assert y.tolist() == [0x77] * 8 and scale.tolist() == [0, 0]
    assert mask.tolist() == [1] * 16


@pytest.mark.parametrize('fault', ['binary', 'source', 'missing_sources', 'log'])
def test_graph_build_rejects_stale_evidence(tmp_path, fault):
    import json
    from nvfp4_checker import sha256
    from nvfp4_provenance import validate_graph_build

    repo, work = tmp_path / 'repo', tmp_path / 'work'
    work.mkdir()
    sources = {}
    for name in ('op_host/shape.cpp', 'op_graph/proto.h', 'tests/ut/op_host/cases.h'):
        path = repo / 'quant/dynamic_mx_quant' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('unit-test source fixture\n')
        sources[str(path.relative_to(repo))] = sha256(path)
    binary = work / 'graph-ut-fixture'
    binary.write_text('unit-test binary fixture; never executed\n')
    log = work / 'build.log'
    log.write_text('unit-test build-record fixture; not a real build\n')
    evidence = {'build_exit_code': 0, 'command': ['fixture'], 'cwd': str(work),
                'build_log': str(log), 'build_log_sha256': sha256(log),
                'sources': sources, 'artifacts': {str(binary): sha256(binary)}}
    path = work / 'evidence.json'
    path.write_text(json.dumps(evidence))
    assert validate_graph_build(path, binary, repo, work)['binary_sha256'] == sha256(binary)
    if fault == 'binary':
        binary.write_text('old binary\n')
    elif fault == 'source':
        (repo / next(iter(sources))).write_text('different source version\n')
    elif fault == 'missing_sources':
        evidence['sources'] = {}
        path.write_text(json.dumps(evidence))
    else:
        log.write_text('changed build record\n')
    with pytest.raises(AssertionError):
        validate_graph_build(path, binary, repo, work)


def test_tiling_library_requires_current_loaded_artifact(tmp_path):
    from nvfp4_checker import sha256
    from nvfp4_provenance import validate_loaded_host

    current = tmp_path / 'current/op_tiling/liboptiling.so'
    old = tmp_path / 'old/op_tiling/liboptiling.so'
    for path in (current, old):
        path.parent.mkdir(parents=True)
        path.write_text('unit-test library fixture; never loaded\n')
    artifacts = {str(current): sha256(current)}
    assert validate_loaded_host([str(current)], artifacts, True) == [str(current)]
    for loaded in ([], [str(old)], [str(current), str(old)]):
        with pytest.raises(AssertionError):
            validate_loaded_host(loaded, artifacts, True)
    current.write_text('library replaced after build\n')
    with pytest.raises(AssertionError):
        validate_loaded_host([str(current)], artifacts, True)


def test_unknown_device_kernel_selection_never_passes():
    from nvfp4_provenance import ProvenanceUnavailable, require_kernel_selection

    with pytest.raises(ProvenanceUnavailable, match='Actual kernel selection is unverified'):
        require_kernel_selection()


def test_alg3_plugin_load_without_asset_search_path():
    import subprocess
    import sys
    from pathlib import Path
    import nvfp4_golden

    plugin = Path(nvfp4_golden.__file__).with_name('golden.py')
    code = '''
import importlib.util
import sys
import numpy as np
spec = importlib.util.spec_from_file_location('isolated_plugin', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
y, scale, mask = module.dynamic_mx_quant_golden(
    np.array([6, -6] * 8, dtype=np.float16), scale_alg=3, dst_type=40,
    blocksize=16, raw_output=True)
assert y.tolist() == [0xf7] * 8
assert scale.tolist() == [0x38, 0]
'''
    subprocess.run([sys.executable, '-I', '-B', '-c', code, str(plugin)], check=True,
                   capture_output=True, text=True)


def test_runtime_kernel_trace_rejects_wrong_binary_and_template(tmp_path):
    import json
    from nvfp4_checker import sha256
    from nvfp4_provenance import require_kernel_selection

    binary = tmp_path / 'DynamicMxQuant_test.o'
    binary.write_bytes(b'parser fixture, never device evidence')
    info = binary.with_suffix('.json')
    info.write_text(json.dumps({'kernelList': [{'kernelName': 'DynamicMxQuant_test_166'}]}))
    artifacts = {str(p): sha256(p) for p in (binary, info)}
    log = tmp_path / 'device.log'
    selected = f'Op[DynamicMxQuant] workspace num is 1, bin path is {binary}.\n'
    launched = 'StreamLaunchKernelV2: kernel_name=DynamicMxQuant_test_166, coreDim=1\n'
    log.write_text(selected + launched)
    assert require_kernel_selection(tmp_path, artifacts)['kernel_selection_verified']
    log.write_text(selected + launched.replace('_166', '_99'))
    with pytest.raises(AssertionError, match='template absent'):
        require_kernel_selection(tmp_path, artifacts)
    log.write_text(selected + launched)
    binary.write_bytes(b'changed binary')
    with pytest.raises(AssertionError, match='Unverified selected kernel'):
        require_kernel_selection(tmp_path, artifacts)


def test_cached_launch_requires_observed_same_process_selection(tmp_path):
    import json
    from nvfp4_checker import sha256
    from nvfp4_provenance import require_kernel_selection, index_batch_kernel_selections

    binary = tmp_path / 'DynamicMxQuant_cached.o'
    binary.write_bytes(b'parser fixture, never device evidence')
    info = binary.with_suffix('.json')
    info.write_text(json.dumps({'kernelList': [{'kernelName': 'DynamicMxQuant_cached_166'}]}))
    artifacts = {str(p): sha256(p) for p in (binary, info)}
    first, cached = tmp_path / 'first', tmp_path / 'cached'
    first.mkdir(); cached.mkdir()
    (first / 'device.log').write_text(
        f'OP(123,nvfp4_acl_runner) Op[DynamicMxQuant] bin path is {binary}.\n')
    (cached / 'device.log').write_text(
        'OP(123,nvfp4_acl_runner) match args cache successfully\n'
        'StreamLaunchKernelV2: kernel_name=DynamicMxQuant_cached_166, coreDim=1\n')
    with pytest.raises(AssertionError, match='same-process'):
        require_kernel_selection(cached, artifacts)
    index = index_batch_kernel_selections(tmp_path)
    assert require_kernel_selection(cached, artifacts, index)['kernel_selection_verified']
    (cached / 'device.log').write_text((cached / 'device.log').read_text().replace('123,', '456,'))
    with pytest.raises(AssertionError, match='one observed process'):
        index_batch_kernel_selections(tmp_path)


def test_scale_uses_fp32_reciprocal_multiply_at_lower_bound_midpoint():
    # Just below 6 * midpoint(1.125, 1.25): FP32 multiply rounds to the
    # midpoint, whose even E4M3 code is 0x3a. A direct /6 gives 0x39.
    lower = np.array(0x40e3ffff, dtype=np.uint32).view(np.float32).item()
    x = np.full((1, 16), 1, dtype=np.float16)
    _, scale, _ = nvfp4_reference(x, max_low_bound=lower)
    assert scale.tolist() == [0x3a, 0]
