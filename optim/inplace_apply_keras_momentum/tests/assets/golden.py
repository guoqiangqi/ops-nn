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
InplaceApplyKerasMomentum 算子 CPU Golden 实现（FP64 numpy 手写 Keras 公式）。

核心原则：golden 独立于 kernel 实现，直接按数学公式用 numpy float64 高精度计算，
不引用 / 不镜像 op_kernel/ 任何代码。

公式（Keras Momentum SGD，与 TF ResourceApplyKerasMomentum 一致）：
    accum_new = momentum * accum - lr * grad
    标准模式 (use_nesterov=False):  var_new = var + accum_new
    Nesterov 模式 (use_nesterov=True): var_new = var + momentum * accum_new - lr * grad

严禁与 ApplyMomentum 标准公式（accum=momentum*accum+grad; var-=lr*accum）混淆。

真值源：
- spec.yaml.math_semantics.formula
- REQUIREMENTS.md 数学公式
- TEST.md 4 golden 策略
"""

import numpy as np


# ----------------------------------------------------------------------------
# dtype -> numpy dtype / 精度截断
# ----------------------------------------------------------------------------
_DTYPE_MAP = {
    "float32": (np.float32, np.float64),
    "float16": (np.float16, np.float64),
    "bfloat16": (None, np.float64),        # numpy 原生不支持 BF16，用 uint16 位操作
    "bfloat16": (None, np.float64),
}

# 精度容差（spec.yaml numerical_tolerance.per_dtype，C++ ST 开发期 NPU-vs-CPU-golden 元素级容差）
TOLERANCE = {
    "float32":  {"rtol": 1.0e-5, "atol": 1.0e-5},
    "float16":  {"rtol": 1.0e-3, "atol": 1.0e-3},
    "bfloat16": {"rtol": 4.0e-3, "atol": 4.0e-3},
}


# ----------------------------------------------------------------------------
# BF16 位级转换（numpy 无原生 bf16）
# ----------------------------------------------------------------------------
def _fp32_to_bf16_bits(fp32_arr: np.ndarray) -> np.ndarray:
    """FP32 -> BF16：截断低 16 位（round to nearest even，对齐 CANN CAST_ROUND 语义）。"""
    u32 = fp32_arr.astype(np.float32).view(np.uint32)
    # round to nearest even
    rounded = (u32 + 0x7FFF + ((u32 >> 16) & 1)) & 0xFFFF0000
    return (rounded >> 16).astype(np.uint16)


def _bf16_bits_to_fp32(bf16_bits: np.ndarray) -> np.ndarray:
    """BF16 -> FP32：高位补 0。"""
    u32 = bf16_bits.astype(np.uint32) << 16
    return u32.view(np.float32)


def _cast_to_dtype(fp64_arr: np.ndarray, dtype: str) -> np.ndarray:
    """FP64 计算结果按输出 dtype 截断（CAST_ROUND 语义）。

    返回 numpy 数组：
    - float32 / float16: 直接 astype
    - bfloat16: 返回 FP32 表示（便于后续比对），位级已按 BF16 舍入
    """
    if dtype == "float32":
        return fp64_arr.astype(np.float32)
    if dtype == "float16":
        return fp64_arr.astype(np.float16)
    if dtype == "bfloat16":
        # 先转 FP32 再舍入到 BF16 位模式，再回到 FP32（等价 BF16 精度）
        fp32 = fp64_arr.astype(np.float32)
        bf16_bits = _fp32_to_bf16_bits(fp32)
        return _bf16_bits_to_fp32(bf16_bits).astype(np.float32)
    raise ValueError(f"unsupported dtype: {dtype}")


def _to_fp64(arr: np.ndarray, dtype: str) -> np.ndarray:
    """输入 tensor 按 dtype 还原到 FP64（CAST_NONE 语义，直接位映射升精度）。"""
    if dtype == "float32":
        return arr.astype(np.float32).astype(np.float64)
    if dtype == "float16":
        return arr.astype(np.float16).astype(np.float64)
    if dtype == "bfloat16":
        # arr 可能为 uint16 位模式 或 float32(BF16 精度)
        if arr.dtype == np.uint16:
            return _bf16_bits_to_fp32(arr).astype(np.float64)
        return arr.astype(np.float32).astype(np.float64)
    raise ValueError(f"unsupported dtype: {dtype}")


# ----------------------------------------------------------------------------
# 核心 Golden：Keras Momentum SGD 单步更新（FP64 计算）
# ----------------------------------------------------------------------------

def golden_apply_keras_momentum(var, accum, lr, grad, momentum, use_nesterov):
    """CPU FP64 golden 实现 Keras Momentum SGD 单步更新。

    独立于 kernel 实现，直接按数学公式计算（参考 TEST.md 4.2）。

    参数:
        var: np.ndarray (FP64 或可升精度到 FP64)，shape [...]
        accum: np.ndarray，shape [...] (与 var 同 shape)
        lr: float (标量)
        grad: np.ndarray，shape [...] (与 var 同 shape)
        momentum: float (标量)
        use_nesterov: bool

    返回:
        (var_new, accum_new): 均为 np.float64，shape 与 var 相同

    公式:
        accum_new = momentum * accum - lr * grad
        var_new = (var + momentum * accum_new - lr * grad) if use_nesterov
                  else (var + accum_new)
    """
    var = np.asarray(var, dtype=np.float64)
    accum = np.asarray(accum, dtype=np.float64)
    grad = np.asarray(grad, dtype=np.float64)

    # Keras 公式（严禁与 ApplyMomentum 标准公式混淆）
    accum_new = momentum * accum - lr * grad

    if use_nesterov:
        # Nesterov 模式: var_new = var + momentum * accum_new - lr * grad
        var_new = var + momentum * accum_new - lr * grad
    else:
        # 标准模式: var_new = var + accum_new
        var_new = var + accum_new

    return var_new, accum_new


def golden_with_cast(var, accum, lr, grad, momentum, use_nesterov, dtype):
    """带 dtype 截断的 golden（FP64 计算后按 dtype CAST_ROUND 截断）。

    用于 NPU 输出 vs golden 比对：golden 先 FP64 计算再按 dtype 截断，
    模拟 CANN kernel 的升精度保护路径（FP16/BF16 -> FP32 计算 -> FP16/BF16 输出）。

    参数 dtype: 'float32' / 'float16' / 'bfloat16'
    返回: (var_out, accum_out)，已按 dtype 截断（BF16 返回 FP32 表示便于比对）
    """
    var64 = _to_fp64(var, dtype)
    accum64 = _to_fp64(accum, dtype)
    grad64 = _to_fp64(grad, dtype)

    var_new, accum_new = golden_apply_keras_momentum(
        var64, accum64, float(lr), grad64, float(momentum), use_nesterov)

    return _cast_to_dtype(var_new, dtype), _cast_to_dtype(accum_new, dtype)


# ----------------------------------------------------------------------------
# 数据 pattern 生成器（对应 TEST.md 6 + CSV var_pattern/accum_pattern/grad_pattern）
# ----------------------------------------------------------------------------

def gen_pattern(pattern: str, shape, seed=0):
    """按 pattern 字符串生成输入数据（FP64）。

    支持:
        random_uniform(low,high,seed)  均匀随机
        all_same(value)                全部相同值
        all_zero                       全零
        inject_nan(index)              指定 index 注入 NaN
        inject_pos_inf(index)          指定 index 注入 +inf
        null                           None（异常用例）
    """
    if pattern == "null" or pattern is None:
        return None
    if pattern == "all_zero":
        return np.zeros(shape, dtype=np.float64)
    if pattern.startswith("all_same("):
        val = float(pattern[len("all_same("):-1])
        return np.full(shape, val, dtype=np.float64)
    if pattern.startswith("random_uniform("):
        inner = pattern[len("random_uniform("):-1]
        low, high, seed = [float(x) if i < 2 else int(float(x))
                           for i, x in enumerate(inner.split(","))]
        rng = np.random.RandomState(int(seed))
        return rng.uniform(low, high, size=shape).astype(np.float64)
    if pattern.startswith("inject_nan("):
        idx = int(pattern[len("inject_nan("):-1])
        # 其余元素 random_uniform(-1.0,1.0)
        rng = np.random.RandomState(seed if seed else 42)
        arr = rng.uniform(-1.0, 1.0, size=shape).astype(np.float64)
        flat = arr.flatten()
        if 0 <= idx < flat.size:
            flat[idx] = np.nan
        return flat.reshape(shape)
    if pattern.startswith("inject_pos_inf("):
        idx = int(pattern[len("inject_pos_inf("):-1])
        # 其余元素 all_same(1.0)
        arr = np.full(shape, 1.0, dtype=np.float64)
        flat = arr.flatten()
        if 0 <= idx < flat.size:
            flat[idx] = np.inf
        return flat.reshape(shape)
    raise ValueError(f"unknown pattern: {pattern}")


# ----------------------------------------------------------------------------
# 自测：验证 golden 公式正确性（独立于 kernel）
# ----------------------------------------------------------------------------

def self_test():
    """CPU Golden 正确性自测。覆盖标准模式、Nesterov 模式、边界、FP16 上溢保护。"""
    print("=" * 60)
    print("InplaceApplyKerasMomentum CPU Golden 自测 (FP64 numpy)")
    print("=" * 60)
    results = []

    # --- 测试 1: 标准模式基本公式 ---
    var = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    accum = np.array([0.5, 0.5, 0.5], dtype=np.float64)
    grad = np.array([0.1, 0.1, 0.1], dtype=np.float64)
    lr, momentum = 0.01, 0.9
    var_new, accum_new = golden_apply_keras_momentum(var, accum, lr, grad, momentum, False)
    # accum_new = 0.9*0.5 - 0.01*0.1 = 0.45 - 0.001 = 0.449
    # var_new = var + accum_new = [1.449, 2.449, 3.449]
    exp_accum = np.array([0.449, 0.449, 0.449])
    exp_var = np.array([1.449, 2.449, 3.449])
    ok = np.allclose(var_new, exp_var) and np.allclose(accum_new, exp_accum)
    results.append(("标准模式基本公式", ok))
    print(f"[{'PASS' if ok else 'FAIL'}] 标准模式: accum_new={accum_new}, var_new={var_new}")

    # --- 测试 2: Nesterov 模式公式 ---
    var_new_n, accum_new_n = golden_apply_keras_momentum(var, accum, lr, grad, momentum, True)
    # accum_new 同上 = 0.449
    # var_new = var + momentum*accum_new - lr*grad
    #         = [1,2,3] + 0.9*0.449 - 0.01*0.1 = [1,2,3] + 0.4041 - 0.001 = [1.4031, 2.4031, 3.4031]
    exp_var_n = np.array([1.4031, 2.4031, 3.4031])
    ok = np.allclose(var_new_n, exp_var_n) and np.allclose(accum_new_n, exp_accum)
    results.append(("Nesterov 模式公式", ok))
    print(f"[{'PASS' if ok else 'FAIL'}] Nesterov模式: accum_new={accum_new_n}, var_new={var_new_n}")

    # --- 测试 3: 跨调用状态保持（B-01 first call, B-02 second call） ---
    var1 = np.full(8, 1.0); accum1 = np.full(8, 0.5); grad1 = np.full(8, 0.1)
    var_new_1, accum_new_1 = golden_apply_keras_momentum(var1, accum1, 0.01, grad1, 0.9, False)
    # second call: var=1.449, accum=0.449
    var_new_2, accum_new_2 = golden_apply_keras_momentum(var_new_1, accum_new_1, 0.01, grad1, 0.9, False)
    # accum_new_2 = 0.9*0.449 - 0.01*0.1 = 0.4041 - 0.001 = 0.4031
    # var_new_2 = 1.449 + 0.4031 = 1.8521
    ok = np.allclose(accum_new_2, 0.4031, atol=1e-10) and np.allclose(var_new_2, 1.8521, atol=1e-10)
    results.append(("跨调用状态保持", ok))
    print(f"[{'PASS' if ok else 'FAIL'}] 跨调用: accum_new_2={accum_new_2[0]}, var_new_2={var_new_2[0]}")

    # --- 测试 4: lr=0 动量项存活（E-05） ---
    var = np.full(8, 1.0); accum = np.full(8, 0.5); grad = np.full(8, 0.1)
    var_new, accum_new = golden_apply_keras_momentum(var, accum, 0.0, grad, 0.9, False)
    # accum_new = 0.9*0.5 - 0 = 0.45; var_new = 1.0 + 0.45 = 1.45
    ok = np.allclose(accum_new, 0.45) and np.allclose(var_new, 1.45)
    results.append(("lr=0 动量项存活", ok))
    print(f"[{'PASS' if ok else 'FAIL'}] lr=0: accum_new={accum_new[0]}, var_new={var_new[0]}")

    # --- 测试 5: momentum=0 退化为 vanilla SGD（E-06） ---
    var_new, accum_new = golden_apply_keras_momentum(var, accum, 0.01, grad, 0.0, False)
    # accum_new = 0 - 0.01*0.1 = -0.001; var_new = 1.0 + (-0.001) = 0.999
    ok = np.allclose(accum_new, -0.001) and np.allclose(var_new, 0.999)
    results.append(("momentum=0 退化vanilla SGD", ok))
    print(f"[{'PASS' if ok else 'FAIL'}] momentum=0: accum_new={accum_new[0]}, var_new={var_new[0]}")

    # --- 测试 6: 全零输入（E-03） ---
    z = np.zeros(8)
    var_new, accum_new = golden_apply_keras_momentum(z, z, 0.01, z, 0.9, False)
    ok = np.all(var_new == 0) and np.all(accum_new == 0)
    results.append(("全零输入退化", ok))
    print(f"[{'PASS' if ok else 'FAIL'}] 全零: accum_new={accum_new[0]}, var_new={var_new[0]}")

    # --- 测试 7: FP16 上溢边界保护（E-04 关键） ---
    var = np.zeros(8); accum = np.zeros(8); grad = np.full(8, 60000.0)
    var_new, accum_new = golden_apply_keras_momentum(var, accum, 1.0, grad, 0.9, False)
    # accum_new = 0.9*0 - 1.0*60000 = -60000.0 (FP64 无溢出)
    # var_new = 0 + (-60000) = -60000.0
    ok = np.allclose(accum_new, -60000.0) and np.allclose(var_new, -60000.0)
    results.append(("FP16上溢边界golden无溢出", ok))
    print(f"[{'PASS' if ok else 'FAIL'}] FP16上溢: accum_new={accum_new[0]}, var_new={var_new[0]}")
    # 截断到 FP16 验证在范围内（非 inf）
    var_fp16 = _cast_to_dtype(var_new, "float16")
    ok_fp16 = not np.any(np.isinf(var_fp16)) and not np.any(np.isnan(var_fp16))
    results.append(("FP16截断无inf/nan", ok_fp16))
    print(f"[{'PASS' if ok_fp16 else 'FAIL'}] FP16截断: var_fp16={var_fp16[0]}, 无inf/nan={ok_fp16}")

    # --- 测试 8: NaN 传播（E-01） ---
    var = np.array([1.0, 2.0, 3.0]); accum = np.array([0.5, 0.5, 0.5])
    grad = np.array([np.nan, 0.1, 0.2])
    var_new, accum_new = golden_apply_keras_momentum(var, accum, 0.01, grad, 0.9, False)
    ok = np.isnan(var_new[0]) and np.isnan(accum_new[0]) and not np.isnan(var_new[1])
    results.append(("NaN逐元素传播", ok))
    print(f"[{'PASS' if ok else 'FAIL'}] NaN传播: var_new[0]={var_new[0]}, accum_new[0]={accum_new[0]}")

    # --- 测试 9: +inf 传播（E-02） ---
    var = np.array([1.0]); accum = np.array([0.5]); grad = np.array([np.inf])
    var_new, accum_new = golden_apply_keras_momentum(var, accum, 0.01, grad, 0.9, False)
    # accum_new = 0.9*0.5 - 0.01*inf = 0.45 - inf = -inf
    # var_new = 1.0 + (-inf) = -inf
    ok = np.isneginf(accum_new[0]) and np.isneginf(var_new[0])
    results.append(("+inf传播", ok))
    print(f"[{'PASS' if ok else 'FAIL'}] +inf传播: accum_new={accum_new[0]}, var_new={var_new[0]}")

    # --- 测试 10: 标量输入 rank=0（B-03） ---
    var = np.array(1.0); accum = np.array(0.5); grad = np.array(0.1)
    var_new, accum_new = golden_apply_keras_momentum(var, accum, 0.01, grad, 0.9, False)
    ok = np.allclose(var_new, 1.449) and np.allclose(accum_new, 0.449)
    results.append(("标量rank=0输入", ok))
    print(f"[{'PASS' if ok else 'FAIL'}] 标量输入: var_new={var_new}, accum_new={accum_new}")

    # --- 测试 11: 双输出独立性（var 与 accum 是不同值） ---
    var = np.array([1.0]); accum = np.array([0.5]); grad = np.array([0.1])
    var_new, accum_new = golden_apply_keras_momentum(var, accum, 0.01, grad, 0.9, False)
    ok = (var_new != accum_new).all()
    results.append(("双输出独立值", ok))
    print(f"[{'PASS' if ok else 'FAIL'}] 双输出独立: var_new={var_new[0]} != accum_new={accum_new[0]}")

    # --- 测试 12: dtype 截断一致性（FP32/BF16） ---
    # FP32 截断应在 FP32 容差内；BF16 量化误差约 2^-7=0.0078（值域相关），
    # 自测只验证 FP32 精确 + BF16 无 inf/nan 且在 BF16 量化步长范围内。
    var = np.array([1.0, 2.0]); accum = np.array([0.5, 0.5]); grad = np.array([0.1, 0.1])
    exp_var = np.array([1.449, 2.449])
    var_f32, accum_f32 = golden_with_cast(var, accum, 0.01, grad, 0.9, False, "float32")
    var_bf16, accum_bf16 = golden_with_cast(var, accum, 0.01, grad, 0.9, False, "bfloat16")
    ok_f32 = np.allclose(var_f32, exp_var, atol=1e-5)
    ok_bf16 = (not np.any(np.isinf(var_bf16)) and not np.any(np.isnan(var_bf16))
               and np.allclose(var_bf16, exp_var, atol=0.02))  # BF16 量化误差容忍
    ok = ok_f32 and ok_bf16
    results.append(("dtype截断一致性", ok))
    print(f"[{'PASS' if ok else 'FAIL'}] dtype截断: FP32_ok={ok_f32}, BF16_ok={ok_bf16} "
          f"(FP32={var_f32}, BF16={var_bf16})")

    # --- 汇总 ---
    passed = sum(1 for _, ok in results if ok)
    total = len(results)
    print("=" * 60)
    print(f"Golden 自测汇总: {passed}/{total} PASS")
    print("=" * 60)
    return passed == total


if __name__ == "__main__":
    ok = self_test()
    exit(0 if ok else 1)
