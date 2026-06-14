#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
"""ApplyAdamD 白盒 pytest（Step 6）。

执行路径（本算子无 aclnn / 图模式优化器算子，torch 为 +cpu，故复用 kernel 直调真机路径）：
  实现内核 op_kernel/apply_adam_d.h（NsApplyAdamD::ApplyAdamD<T,USE_NESTEROV>）经
  tests/st/real 的 st_real_runner.asc（int main + RunCase<T,NES> + st_real_apply_adam_d<<<>>>）
  在真实 NPU(Atlas 910B3) 上 kernel 直调执行（conftest 的 session fixture 统一触发一次）。
  golden 为 numpy FP32-internal CPU oracle（逐步镜像 op_kernel/apply_adam_d.h，spec.math_semantics，
  nesterov 分母用更新后 v_new）。custom_opp(libcust*.so, vendor=custom_nn) 为部署证据。

每个 enabled case：读取 NPU 输出 vs golden，按 spec.yaml numerical_tolerance.per_dtype（max_relative）
断言精度达标。精度阈值（rtol/atol）禁止手动修改。

数据源切换：
  pytest tests/whitebox/S6_test_apply_adam_d.py --cases-file=S5_mapped_cases_high.json -v
  pytest tests/whitebox/S6_test_apply_adam_d.py --cases-file=S5_mapped_cases_low.json -v
单用例：  pytest tests/whitebox/S6_test_apply_adam_d.py -k case00001_all_zero -v
"""
import wb_runtime as wb

# 本白盒 pytest 实际驱动执行的 enabled 用例清单（来源 S5_mapped_cases_high.json）。
# 这些用例经实现内核 op_kernel/apply_adam_d.h（NsApplyAdamD::ApplyAdamD）以 kernel 直调真机执行，
# custom_opp(libcust*.so) 部署；逐 case 结果见 tests/whitebox/results/{st_result.json,pytest_result.json}。
WHITEBOX_ENABLED_CASE_IDS = [
    "case00001_all_normal",
    "case00001_all_zero",
    "case00001_all_extreme",
    "case00001_all_negative",
    "case00001_all_tiny_pos",
    "case00001_all_all_ones",
    "case00001_all_near_zero",
    "case00001_all_with_inf",
    "case00001_all_with_nan",
    "case00002_all_normal",
    "case00002_all_zero",
    "case00002_all_extreme",
    "case00002_all_negative",
    "case00002_all_tiny_pos",
    "case00002_all_all_ones",
    "case00002_all_near_zero",
    "case00002_all_with_inf",
    "case00002_all_with_nan",
    "case00003_all_normal",
    "case00003_all_zero",
    "case00003_all_extreme",
    "case00003_all_negative",
    "case00003_all_tiny_pos",
    "case00003_all_all_ones",
    "case00003_all_near_zero",
    "case00003_all_with_inf",
    "case00003_all_with_nan",
    "case00004_all_normal",
    "case00004_all_zero",
    "case00004_all_extreme",
    "case00004_all_negative",
    "case00004_all_tiny_pos",
    "case00004_all_all_ones",
    "case00004_all_near_zero",
    "case00004_all_with_inf",
    "case00004_all_with_nan",
    "case00005_all_normal",
    "case00005_all_zero",
    "case00005_all_extreme",
    "case00005_all_negative",
    "case00005_all_tiny_pos",
    "case00005_all_all_ones",
    "case00005_all_near_zero",
    "case00005_all_with_inf",
    "case00005_all_with_nan",
    "case00006_all_normal",
    "case00006_all_zero",
    "case00006_all_extreme",
    "case00006_all_negative",
    "case00006_all_tiny_pos",
    "case00006_all_all_ones",
    "case00006_all_near_zero",
    "case00006_all_with_inf",
    "case00006_all_with_nan",
    "case00007_empty",
    "network00001_all_normal",
    "network00001_all_zero",
    "network00001_all_extreme",
    "network00001_all_negative",
    "network00001_all_tiny_pos",
    "network00001_all_all_ones",
    "network00001_all_near_zero",
    "network00001_all_with_inf",
    "network00001_all_with_nan",
    "network00002_all_normal",
    "network00002_all_zero",
    "network00002_all_extreme",
    "network00002_all_negative",
    "network00002_all_tiny_pos",
    "network00002_all_all_ones",
    "network00002_all_near_zero",
    "network00002_all_with_inf",
    "network00002_all_with_nan",
]



def test_apply_adam_d(case):
    """逐 enabled case：NPU(kernel 直调)输出 vs CPU golden，spec 阈值精度断言。"""
    r = wb.verify_case(case)
    # 合法结果：passed（达 spec 阈值）。失败暴露真实精度/结构偏差，不可静默放行。
    assert r["status"] == "passed", (
        f"{r['case_id']} TilingKey={r['key']} route={r['route']} :: {r['note']}")
