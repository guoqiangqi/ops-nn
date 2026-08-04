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
"""
TTK golden plugin for non_zero_with_value (kernel mode, arch35 / Ascend950).

Semantics (transpose=true 坐标主序):
    mask  = x != 0        # nan 与 +-inf 计非零；-0.0 视为零，遍历行主序
    N     = mask 非零元素个数
    count = [N]
    value = 静态 max-size [numel]，前 N 段 = x[mask]（行主序），其余为无效预留区(0 填充)
    index = 静态 max-size [2*numel]，坐标主序展平：
                index[0:N]           = 非零元素行号(行主序)
                index[numel:numel+N] = 非零元素列号(行主序)
            其余为无效预留区(0 填充)

三输出均为静态 max-size；有效长度由 count 给出，尾部无效预留区在 NPU 上未定义。
TTK 默认整块比对 buffer，会把这段未定义尾部算进判定（通过率恰好退化成非零密度），
故本文件同时提供 NonZeroWithValueSpec.compare：只比有效前缀 [0:N]，由 TTK 调用并
据其返回值输出该 case 的最终 PASS/FAIL。golden 仍对尾部补 0，仅为形状对齐。

Canonical IO order (non_zero_with_value_def.cpp / CSV output_dtypes):
    input : x(float32, 严格 2D)
    output: value(float32), index(int32), count(int32)
"""

import numpy as np


def _golden_impl(x, **kwargs):
    # dtype-generic:保持 x 原 dtype(fp64/fp32/fp16/int8/uint8/int16/uint16/int32/uint32/int64/uint64/bool)。
    # 非零判定 flat != 0 对所有 dtype 一致:浮点 nan != 0 为真(计非零)、-0.0 == 0 为真(计零);整型/布尔直接比较。
    xa = np.asarray(x)
    col = xa.shape[1]
    numel = xa.size
    flat = xa.reshape(-1)  # 行主序
    nz = np.flatnonzero(flat != 0)  # 行主序保持;value dtype 与 x 一致
    n = nz.size

    value = np.zeros((numel,), dtype=xa.dtype)
    value[:n] = flat[nz]

    index = np.zeros((2 * numel,), dtype=np.int32)
    if col > 0:
        index[:n] = (nz // col).astype(np.int32)  # 行号
        index[numel : numel + n] = (nz % col).astype(np.int32)  # 列号

    count = np.array([n], dtype=np.int32)
    return [value, index, count]


def __golden_non_zero_with_value(x, **kwargs):
    # 保留 __golden__ 约定入口;实现在 _golden_impl(类体内引用双下划线名会被 Python 私有改写)。
    return _golden_impl(x, **kwargs)


def _bits(a):
    """按位视图,保持逐元素粒度:NaN 逐位相等即视为一致(np.equal 下 NaN != NaN,不能用)。

    视成同宽无符号整型而非 uint8,否则精度百分比会退化成按字节统计,与 index 的按元素
    统计口径不一致(同一份 CSV 里两个数含义不同)。
    """
    arr = np.ascontiguousarray(a)
    return arr.view(f"u{arr.dtype.itemsize}") if arr.dtype.itemsize in (1, 2, 4, 8) else arr.view(np.uint8)


def _verdict(matched, total):
    """total==0(空前缀)时判 PASS,精度记 100%。"""
    if total == 0:
        return True, 100.0
    return matched == total, matched / total * 100.0


class NonZeroWithValueSpec:
    """kernel 通路 spec:golden + 有效前缀比对。

    compare 的判定结果由 TTK 汇总成 case 的 precision_status(见 ttk
    core_modules/comparison/custom.py::try_custom_compare),不是本文件自行下结论。
    """

    def golden(x, **kwargs):
        return _golden_impl(x, **kwargs)

    def compare(*outputs, **kwargs):
        """只比有效前缀 [0:N];尾部预留区在 NPU 上未定义,不参与判定。

        outputs = (npu_value, npu_index, npu_count, gold_value, gold_index, gold_count)
        """
        npu_value, npu_index, npu_count, gold_value, gold_index, gold_count = outputs[:6]
        n = int(np.asarray(gold_count).reshape(-1)[0])
        npu_n = int(np.asarray(npu_count).reshape(-1)[0])
        numel = np.asarray(npu_value).size

        # count:非零元素个数,整块比(本身就只有 1 个元素)
        count_ok = npu_n == n

        # value:前 N 个非零值逐位比
        v_npu, v_gold = np.asarray(npu_value).reshape(-1), np.asarray(gold_value).reshape(-1)
        v_matched = int(np.count_nonzero(_bits(v_npu[:n]) == _bits(v_gold[:n]))) if n else 0
        v_total = _bits(v_gold[:n]).size if n else 0
        v_ok, v_pct = _verdict(v_matched, v_total)

        # index:坐标主序两段——行号 [0:N]、列号 [numel:numel+N]
        i_npu, i_gold = np.asarray(npu_index).reshape(-1), np.asarray(gold_index).reshape(-1)
        seg = [(0, n), (numel, numel + n)]
        i_matched = sum(int(np.count_nonzero(i_npu[a:b] == i_gold[a:b])) for a, b in seg)
        i_ok, i_pct = _verdict(i_matched, 2 * n)

        return [
            {
                "pass": v_ok and count_ok,
                "precision": v_pct,
                "error_info": None if v_ok else f"value valid-prefix[0:{n}] mismatch {v_total - v_matched}",
            },
            {
                "pass": i_ok and count_ok,
                "precision": i_pct,
                "error_info": None if i_ok else f"index valid-prefix mismatch {2 * n - i_matched}",
            },
            {
                "pass": count_ok,
                "precision": 100.0 if count_ok else 0.0,
                "error_info": None if count_ok else f"count NPU={npu_n} golden={n}",
            },
        ]


__spec__ = {"non_zero_with_value": "NonZeroWithValueSpec"}
__golden__ = {"kernel": {"non_zero_with_value": "__golden_non_zero_with_value"}}
