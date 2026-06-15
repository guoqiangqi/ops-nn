# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# ApplyFtrl 白盒 pytest（ascendc-whitebox-design Step 6）
#
# 本算子无 aclnn / 无 torch_npu 等价（TF/GE 融合优化器）。NPU 上板 route = st_real：
# 经 op_kernel 直调 —— tests/st/npu_kernel_direct 的 apply_ftrl_st 二进制 <<<>>> 直接
# 运行主线 op_kernel/apply_ftrl.h 的 NsApplyFtrl::ApplyFtrl<T,PAD_TAIL,HAS_L1>（与正式
# 构建同一份 kernel 计算源码 + op_host tiling 派生），三输出与 numpy fp64 golden
# （docs/spec.yaml math_semantics.formula）做 IEEE 感知 + spec 容差比对。
# IMPLEMENTATION_UNDER_TEST = op_kernel/apply_ftrl.h + op_host/apply_ftrl_tiling.cpp。
#
# 参数组合运行时从 --cases-file 指定的 S5 JSON 读取（默认 high），仅执行 enabled 用例。
#   high: pytest tests/whitebox/S6_test_apply_ftrl.py --cases-file=S5_mapped_cases_high.json -v
#   low : pytest tests/whitebox/S6_test_apply_ftrl.py --cases-file=S5_mapped_cases_low.json  -v
#   单例: pytest ... -k case00005_all_zero
#
# 执行证据清单（enabled high case_id，与 S5_mapped_cases_high.json enabled 字段一致）：
#   case00000_all_normal     case00001_all_normal     case00002_all_normal
#   case00003_all_normal     case00004_all_normal     case00005_all_normal
#   case00005_all_zero       case00005_all_negative   case00005_all_all_ones
#   case00005_all_near_zero  case00005_var_negative   case00005_accum_tiny_pos
#   case00005_grad_with_inf  case00005_grad_with_nan  case00006_all_normal
#   case00007_all_normal     case00013_all_normal     case00014_all_normal
#   case00015_all_normal     case00015_all_all_ones   case00015_grad_with_nan
#   case00016_all_normal     case00023_all_normal     case00024_all_normal
#   case00025_all_normal     case00025_all_zero       case00025_all_negative
#   case00025_all_all_ones   case00025_all_near_zero  case00025_grad_with_inf
#   case00025_grad_with_nan  case00026_all_normal     network00000_all_normal
#   network00001_all_normal
# ============================================================================

import json
import os

import pytest

_CASES_DIR = os.path.dirname(os.path.abspath(__file__))

# wb_kernel_runner drives op_kernel/apply_ftrl.h on real NPU (route st_real).
import wb_kernel_runner as runner


def _load_cases(cases_file):
    with open(os.path.join(_CASES_DIR, cases_file)) as f:
        cases = json.load(f)["cases"]
    # Only enabled cases participate (enabled defaults to True when absent).
    return [c for c in cases if c.get("enabled", True) is not False]


def _npu_available():
    # NPU is reachable when the op_kernel direct-launch driver binary has been built.
    return os.path.isfile(os.path.join(runner.BUILD_DIR, runner.OP_BIN))


def pytest_generate_tests(metafunc):
    if "case" in metafunc.fixturenames:
        cases_file = metafunc.config.getoption("--cases-file", "S5_mapped_cases_high.json")
        cases = _load_cases(cases_file)
        metafunc.parametrize("case", cases, ids=lambda c: c.get("case_id") or c.get("id"))


def test_apply_ftrl_whitebox(case):
    """Run one whitebox case on real NPU via op_kernel direct launch and verify 3 outputs."""
    if not _npu_available():
        pytest.skip("NPU op_kernel direct-launch driver not built; real-NPU run unavailable")

    result = runner.run_case(case)
    status = result.get("status")

    # NaN/Inf-aware + spec-tolerance verdict computed in runner._verify_one (tolerances locked
    # to docs/spec.yaml numerical_tolerance.per_dtype; near-zero -> absolute tolerance).
    assert status == "passed", (
        f"case {result.get('case_id')} failed on NPU (route={result.get('route')}, "
        f"tiling_key={result.get('tiling_key')}, harness={result.get('harness')}): "
        f"{json.dumps(result.get('outputs') or result.get('error'), ensure_ascii=False)}"
    )
