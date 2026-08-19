#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""ascend_requant — TTK golden 参考实现（独立于被测 kernel）。

来源契约
--------
- spec.yaml `math_semantics.formula`（L0 数学约束唯一真值）
- spec.yaml `math_semantics.reference_oracle`：framework=numpy、available_for_dtype=[int32, uint64]、
  absent=true（req_scale 为 UINT64 DeqScale 硬件私有编码，无单一 torch/numpy API 直接消费）
- skills/ops-ttk/references/ttk-plugin-testspec.md + ttk-gen-contract.md + assets/golden_plugin.py.templ

独立性声明（SPEC-ORACLE-1 / 生成红线）
---------------------------------------
本文件**绝不 import / 复用被测 kernel 任何产物**（不读 op_kernel / op_host / build 产物 / .o 二进制），
仅依赖 numpy 实现等价浮点参考。req_scale 的 DeqScale 硬件私有位级布局无公开规格——按 spec 语义契约
“等价浮点 scale”：调用方（测试用例）直接以 uint64 提供**等价浮点 scale 的数值**，golden 通过
`req_scale.astype(np.float32)` 还原该浮点 scale，再做 round-to-nearest-even × 饱和到 INT8 × 可选 ReLU。

数学语义（与 spec.yaml math_semantics.formula 逐行一致）
-------------------------------------------------------
    scale    = req_scale.astype(np.float32)          # 等价浮点 scale（DeqScale 解码契约）
    scaled   = x.astype(np.float32) * scale          # numpy 广播：req_scale → x.shape
    rounded  = np.rint(scaled)                        # round-to-nearest-even（与硬件 Vector 取整一致）
    saturated = np.clip(rounded, -128, 127)           # 饱和到 INT8 范围
    z        = saturated.astype(np.int8)
    y        = np.maximum(z, 0).astype(np.int8) if relu_flag else z

dtype / 位桥
------------
- 本算子唯一 dtype 组合：x=int32、req_scale=uint64、y=int8（spec.yaml dtype_policy.supported_combinations）。
- 无 bf16 / fp16 输入，故无 bf16 位桥需求；aclnn 包装层（golden_plugin.py.templ）的 _to_np 已对 bf16 走
  int16 位桥 + ml_dtypes.bfloat16 按 bit 保真往返，本 golden 直接收 numpy ndarray 即可。
- golden 按输入 dtype 直算：int32→float32、uint64→float32（uint64 数值域 ≤ 2^64-1 ≈ 1.8e19 < float32 上界
  3.4e38，转换恒有限，不产生 inf/nan），结果落 int8。

调用方式
--------
1. aclnn 模式：由 golden_plugin.py.templ 实例化的 _wrap 经 importlib 加载本文件、取 `golden` 函数。
   aclnnAscendRequantGetWorkspaceSize 全位置序：(x, reqScale, reluFlag, out, ws, executor)，
   _OUTPUT_IDX={3}（out 位）→ 剔除后 _wrap 以 (x_np, reqScale_np, reluFlag) 位置喂 golden。
   故 reluFlag 为 golden 第 3 位置参数。
2. kernel 模式：--plugin golden.py 经 TestSpec（__spec__）路由，输入张量位置传、属性按名传（relu_flag）。
"""

import numpy as np

__all__ = ["golden", "AscendRequantTestSpec"]

__spec__ = {"ascend_requant": "AscendRequantTestSpec"}


def _as_bool(v):
    """relu_flag 归一化：TTK 可能把标量属性以 numpy array / python int(0|1) / bool 传入。"""
    if isinstance(v, np.ndarray):
        v = v.item()
    return bool(v)


def golden(x, req_scale, relu_flag=False, **kwargs):
    """ascend_requant 参考真值。

    参数
    ----
    x : np.ndarray(int32)        — 待再量化的 INT32 累加结果，ND 任意秩 1..8。
    req_scale : np.ndarray(uint64) — 等价浮点 scale 的 uint64 编码，shape 可按 numpy 广播到 x。
    relu_flag : bool / int(0|1) / np.ndarray — true 时融合 ReLU（负值截零）。位置或关键字均可；
                   兼容 aclnn camelCase `reluFlag`（kwargs 回退）。
    **kwargs : 框架元信息（testcase_name / tensor_dtypes / ...），忽略。

    返回
    ----
    list[np.ndarray(int8)] — 单输出 y，shape=x.shape、dtype 恒 int8。
    """
    # 兼容 aclnn camelCase 属性名（kernel 模式走 snake_case `relu_flag`，aclnn 包装层位置传 reluFlag）
    if "reluFlag" in kwargs:
        relu_flag = kwargs["reluFlag"]
    relu_flag = _as_bool(relu_flag)

    x = np.asarray(x)
    req_scale = np.asarray(req_scale)

    # —— spec.yaml math_semantics.formula 逐行实现（独立于被测 kernel）——
    scale = req_scale.astype(np.float32)  # 等价浮点 scale（DeqScale 解码契约）
    scaled = x.astype(np.float32) * scale  # numpy 广播：req_scale → x.shape
    rounded = np.rint(scaled)  # round-to-nearest-even
    saturated = np.clip(rounded, -128, 127)  # 饱和到 INT8 范围
    z = saturated.astype(np.int8)
    if relu_flag:
        y = np.maximum(z, 0).astype(np.int8)  # 融合 ReLU：负值截零
    else:
        y = z
    return [y]


class AscendRequantTestSpec:
    """ascend_requant 测试规范（kernel 模式 --plugin 直载）。

    - golden：模块级 `golden` 函数（独立 numpy 参考，绝不复用 kernel 产物）。
    - tolerance：输出 y=int8，bitwise 精确（round-to-nearest-even + 饱和为确定性硬件行为，
      对齐 spec.yaml numerical_tolerance.int8: {rtol:0, atol:0, metric:bitwise_equal}）。
    """

    golden = golden
    tolerance = {"int8": {"standard": "binary_equal"}}
