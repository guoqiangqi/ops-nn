#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ---------------------------------------------------------------------------------------------
"""
测试场景1：动态 shape 输入 -1（某一维未知）
测试场景2：动态 shape 输入 -2（rank 未知）
通过 GE IR 图模式调用 InplaceApplyKerasMomentum 算子验证。
"""

import os
import numpy as np

os.environ["ASCEND_DEVICE_ID"] = "1"

# GE IR 初始化
import ge

ge.GEInitialize(
    {
        "ge.exec.deviceId": "1",
        "ge.graphRunMode": "1",
    }
)

from ge import Graph, Session, Tensor, TensorDesc, Format, DT_FLOAT  # noqa: E402
from op import InplaceApplyKerasMomentum  # noqa: E402


def make_tensor(data, shape):
    """创建 ge::Tensor"""
    desc = TensorDesc(ge.Shape(shape), Format.ND, DT_FLOAT)
    desc.SetRealDimCnt(len(shape))
    t = Tensor(desc)
    t.SetData(data.tobytes())
    return t


def golden_keras_momentum(var, accum, lr, grad, momentum, use_nesterov):
    """CPU golden (FP64)"""
    accum_new = momentum * accum - lr * grad
    if use_nesterov:
        var_new = var + momentum * accum_new - lr * grad
    else:
        var_new = var + accum_new
    return var_new, accum_new


def run_dynamic_shape_test(shape_desc, var_shape, test_name):
    """运行动态 shape 测试"""
    print(f"\n=== {test_name}: shape={shape_desc} ===")

    # 生成测试数据（固定 seed）
    np.random.seed(42)
    actual_shape = var_shape if all(d > 0 for d in var_shape) else [4, 4]

    var = np.random.uniform(-1, 1, actual_shape).astype(np.float32)
    accum = np.random.uniform(-1, 1, actual_shape).astype(np.float32)
    grad = np.random.uniform(-0.1, 0.1, actual_shape).astype(np.float32)
    lr = np.array([0.01], dtype=np.float32)
    momentum = np.array([0.9], dtype=np.float32)

    # 构建图
    graph = Graph(f"dynamic_test_{test_name}")

    # 创建 Data op（使用动态 shape desc）
    var_desc = TensorDesc(ge.Shape(var_shape), Format.ND, DT_FLOAT)
    var_desc.SetRealDimCnt(len(var_shape))

    var_op = ge.op.Data(f"data_var_{test_name}")
    var_op.update_input_desc_x(var_desc)
    var_op.update_output_desc_y(var_desc)
    graph.AddOp(var_op)

    accum_op = ge.op.Data(f"data_accum_{test_name}")
    accum_op.update_input_desc_x(var_desc)
    accum_op.update_output_desc_y(var_desc)
    graph.AddOp(accum_op)

    lr_desc = TensorDesc(ge.Shape([1]), Format.ND, DT_FLOAT)
    lr_op = ge.op.Data(f"data_lr_{test_name}")
    lr_op.update_input_desc_x(lr_desc)
    lr_op.update_output_desc_y(lr_desc)
    graph.AddOp(lr_op)

    grad_op = ge.op.Data(f"data_grad_{test_name}")
    grad_op.update_input_desc_x(var_desc)
    grad_op.update_output_desc_y(var_desc)
    graph.AddOp(grad_op)

    momentum_op = ge.op.Data(f"data_momentum_{test_name}")
    momentum_op.update_input_desc_x(lr_desc)
    momentum_op.update_output_desc_y(lr_desc)
    graph.AddOp(momentum_op)

    # 实例化算子
    op_inst = InplaceApplyKerasMomentum(f"op_{test_name}")
    op_inst.set_input_var(var_op)
    op_inst.set_input_accum(accum_op)
    op_inst.set_input_lr(lr_op)
    op_inst.set_input_grad(grad_op)
    op_inst.set_input_momentum(momentum_op)

    out_desc = TensorDesc(ge.Shape(var_shape), Format.ND, DT_FLOAT)
    out_desc.SetRealDimCnt(len(var_shape))
    op_inst.update_output_desc_var(out_desc)
    op_inst.update_output_desc_accum(out_desc)

    op_inst.set_attr_use_locking(False)
    op_inst.set_attr_use_nesterov(False)

    graph.SetInputs([var_op, accum_op, lr_op, grad_op, momentum_op])
    graph.SetOutputs([op_inst])

    # 执行
    session = Session({})
    graph_id = 0
    ret = session.AddGraph(graph_id, graph)
    if ret != 0:
        print(f"  [FAIL] AddGraph 失败: {ret}")
        return False

    var_t = make_tensor(var, actual_shape)
    accum_t = make_tensor(accum, actual_shape)
    lr_t = make_tensor(lr, [1])
    grad_t = make_tensor(grad, actual_shape)
    mom_t = make_tensor(momentum, [1])

    input_tensors = [var_t, accum_t, lr_t, grad_t, mom_t]
    output_tensors = []
    ret = session.RunGraph(graph_id, input_tensors, output_tensors)
    if ret != 0:
        print(f"  [FAIL] RunGraph 失败: {ret}")
        return False

    if len(output_tensors) < 2:
        print(f"  [FAIL] 输出数量不足: {len(output_tensors)}")
        return False

    # 解析输出
    var_out = np.frombuffer(output_tensors[0].GetData(), dtype=np.float32)
    accum_out = np.frombuffer(output_tensors[1].GetData(), dtype=np.float32)

    # CPU golden
    var_g, accum_g = golden_keras_momentum(
        var.flatten().astype(np.float64),
        accum.flatten().astype(np.float64),
        float(lr[0]),
        grad.flatten().astype(np.float64),
        float(momentum[0]),
        False,
    )

    # 比对
    var_diff = np.max(np.abs(var_out - var_g.astype(np.float32)[: len(var_out)]))
    accum_diff = np.max(
        np.abs(accum_out - accum_g.astype(np.float32)[: len(accum_out)])
    )

    tol = 1e-5
    var_pass = var_diff <= tol
    accum_pass = accum_diff <= tol

    print(f"  输出 var_out: shape={var_out.shape}, size={len(var_out)}")
    print(f"  输出 accum_out: shape={accum_out.shape}, size={len(accum_out)}")
    print(f"  var_out[:4]: {var_out[:4]}")
    print(f"  golden_var[:4]: {var_g.astype(np.float32)[:4]}")
    print(f"  var max_diff: {var_diff:.2e} ({'PASS' if var_pass else 'FAIL'})")
    print(f"  accum max_diff: {accum_diff:.2e} ({'PASS' if accum_pass else 'FAIL'})")

    if var_pass and accum_pass:
        print(f"  [PASS] {test_name}")
        return True
    else:
        print(f"  [FAIL] {test_name}")
        return False


# ===== 测试场景1：动态 shape -1（某一维未知）=====
# shape = [-1, 4] 表示第一维未知
result1 = run_dynamic_shape_test("[-1, 4]", [-1, 4], "dynamic_shape_neg1")

# ===== 测试场景2：动态 shape -2（rank 未知）=====
# shape = [-2] 表示整个 shape 未知
result2 = run_dynamic_shape_test("[-2]", [-2], "dynamic_rank_neg2")

# ===== 汇总 =====
print("\n=== 测试汇总 ===")
print(f"动态shape(-1): {'PASS' if result1 else 'FAIL'}")
print(f"动态rank(-2):  {'PASS' if result2 else 'FAIL'}")
print(f"总计: {sum([result1, result2])}/2 通过")

ge.GEFinalize()
