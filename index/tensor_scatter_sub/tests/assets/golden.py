#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""
tensor_scatter_sub Golden TestSpec

Golden 计算来源：SE 文档第 7 章"Golden 计算"
- 语义：y = copy(x)；按 indices 逐条将 updates 对应 slice 从 y 中减去
- 主路径：tf.tensor_scatter_nd_sub（与标杆项目 ScatterNdSub golden
  /home/developer/SIMT-LongTails/ScatterNdSub/deliverables/thirdparty_golden/golden.py
  的 _tf_scatter_nd_sub_any_k 同款实现，该项目最终 TTK 通过率 100%）
- 重复索引：TF CPU 串行逐条累减（确定性，与 SE §5.2 一致）
- 越界索引：kernel 内跳过；测试用例不构造越界索引（越界属于非法输入）

TTK 第5轮回调修复（golden 二次对齐标杆 _tf_scatter_nd_sub_any_k）：
- 主路径封装为 _tf_scatter_nd_sub_any_k，与标杆同款：
  ① rank-1 indices（shape (K,)）→ reshape (1,K) + tf.expand_dims(updates, 0)，
     同时覆盖标量 updates 退化形态（替代第4轮 numel 归一化中由该形态触发的
     特判分支；TTK 数据生成 ()→(1,) 的吸收逻辑仍保留在 golden 入口）
  ② K = indices.shape[-1] 超过 TF 实例化上限时按 stride 展平为线性索引
     （int64 计算防溢出），x/updates reshape 为 (N, slice) 后走 k=1 接口，
     再 reshape 回原 shape，全程 TF 计算不用 numpy。
     K 阈值取 5：标杆注释 TF 实例化 k<=7，本环境（TF 2.21）实测 k<=5，
     按"先尝试直接调、按 K 阈值走展平"原则以实测 5 为准
  ③ 空 tensor 守卫保留：x/indices/updates 任一 size==0 返回 x 拷贝
- third_party provider 由 torch 改为 tf（与标杆一致：同接口 tf.Tensor 进
  tf.Tensor 出，不做类型转换），Torch 实现删除
- 参数名按本算子 def.cpp：x/indices/updates，无 use_locking，out-of-place

保留的两项环境约束差异（相对标杆，禁止改动）：
- 超大 tensor 兜底：x 元素数 > 2^31 时保留分块 numpy 串行实现
  （本环境 cgroup 内存限额 ~6-13GB，纯 TF 多份全量拷贝必 OOM，已实测；
  TF 对 int32 indices 亦有 "params_shape[0] too large for int32 indexing"
  上限）；numpy 兜底语义与 TF 逐条 slice 减法一致
- 容差保持现状：float 仅声明 rtol/atol（无 standard），int 显式
  binary_equal；禁止引入 cross_check/mix_tolerance（本环境无 XPU
  endpoint，cross_check 会阻塞全部 float 用例；二者均为 harness
  PROMOTE_GOLDEN_TOKENS，会触发 golden 升精度路径）

容差策略（值保持 SE §5.5）：
- float16: rtol=1e-3/atol=1e-8；float32: rtol=1e-4/atol=1e-8
  （TestSpec dict 仅声明 rtol/atol、无 standard；CSV 为纯元组 ((rtol, atol),)）
- int32/int8/uint8: binary_equal（精确比对，等价 ((0.0, 0.0),)）

third_party（GEIR 远端派发）：
- provider: tf，与标杆一致，同接口 tensor 进 tensor 出不转换
"""

import gc
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import tensorflow as tf

__spec__ = {
    "tensor_scatter_sub": "TensorScatterSubTestSpec",
}

# TF int32 索引上限 / 超大 tensor 阈值：x 元素数 > 2^31 时 TF 报
# "params_shape[0] too large for int32 indexing"；同时该量级下 TF 多份
# 全量拷贝在本环境 cgroup 内存限额下必 OOM，走分块 numpy 兜底
_TF_INT32_INDEX_LIMIT = 2**31
# tf.tensor_scatter_nd_sub 的 K = indices.shape[-1] 实例化上限。
# 标杆环境注释 k<=7；本环境 TF 2.21 实测 k<=5，以实测为准
_TF_MAX_K = 5


def _tf_scatter_nd_sub_any_k(x, indices, updates):
    """支持任意索引深度 K 的 tf.tensor_scatter_nd_sub（对标标杆实现）。

    rank-1 indices（shape (K,)）：TF 实现要求 indices 至少 rank 2，
    单索引一维形式会被误读，先 reshape 为 (1, K)、updates 加 batch 维
    （同时覆盖 K == rank(x) 时 updates 为标量的退化形态）。

    TF 仅实例化 K<=5（本环境实测；标杆注释 k<=7，阈值以实测 5 为准）；
    K>5 时按 stride 将多维索引展平为线性索引（int64 计算防溢出），
    x/updates reshape 为 (N, slice) 后走 K=1 接口（必然已实例化），
    再 reshape 回原 shape。全程 TF 计算，不用 numpy。
    语义与 tensor_scatter_nd_sub 一致（重复索引逐个累减）。
    """
    if indices.shape.rank == 1:
        indices = tf.reshape(indices, [1, -1])
        updates = tf.expand_dims(updates, 0)
    k = indices.shape[-1]
    if k <= _TF_MAX_K:
        return tf.tensor_scatter_nd_sub(x, indices, updates)
    x_shape = tf.shape(x)
    head, tail = x_shape[:k], x_shape[k:]
    slice_size = tf.reduce_prod(tail)  # k == rank(x) 时 tail 为空，reduce_prod 得 1
    strides = tf.stack([tf.reduce_prod(head[i + 1 :]) for i in range(k)])
    flat_idx = tf.reduce_sum(
        tf.cast(indices, tf.int64) * tf.cast(strides, tf.int64), axis=-1
    )
    flat_x = tf.reshape(x, [-1, slice_size])
    flat_upd = tf.reshape(updates, [-1, slice_size])
    out = tf.tensor_scatter_nd_sub(flat_x, tf.reshape(flat_idx, [-1, 1]), flat_upd)
    return tf.reshape(out, x_shape)


def _np_tensor_scatter_sub(x, indices, updates, chunk_slices=4096):
    """Numpy 等价实现（与 tf.tensor_scatter_nd_sub CPU 串行语义完全一致）。

    兜底路径（仅限超大 tensor：x 元素数 > 2^31，本环境 cgroup 内存限额下
    纯 TF 多份全量拷贝必 OOM，且 TF int32 索引存在 2^31 上限）：
    - 语义：y = copy(x)；按 indices 逐条将 updates 对应 slice 从 y 中减去；
      重复索引按输入顺序串行累减（确定性，与 SE §5.2 一致）
    - 无 K（indices.shape[-1]）上限，支持任意维度（含 8D）
    - int32 indices 支持 x 元素数 > 2^31 的超大 tensor
    - 内存友好：仅 x + y 两份全量数据，无 TF 多份拷贝/升精度中间变量
    - 超大 tensor 分块策略：按 chunk_slices 条 slice 为一块流式处理，
      每块结束释放索引/updates 视图并 gc.collect()，全程无额外全量
      中间张量，单条 golden 峰值内存 ≈ 2×sizeof(x)。
    """
    y = np.array(x, copy=True)  # 唯一一次全量拷贝（golden 输出，不可原地改 x）
    if y.size == 0 or indices.size == 0:
        return y
    k = indices.shape[-1]
    idx = indices.reshape(-1, k)
    num_slices = idx.shape[0]
    slice_size = int(np.prod(x.shape[k:], dtype=np.int64)) if x.shape[k:] else 1
    strides = [1] * x.ndim
    for i in range(x.ndim - 2, -1, -1):
        strides[i] = strides[i + 1] * x.shape[i + 1]
    y_flat = y.reshape(-1)
    # 按块流式累减：每块仅持有 (chunk, k) 索引与 (chunk, slice_size)
    # updates 两个视图，处理完立即释放，避免超大用例中间结果堆积
    for start in range(0, num_slices, chunk_slices):
        end = min(start + chunk_slices, num_slices)
        idx_blk = idx[start:end]
        upd_blk = updates.reshape(num_slices, slice_size)[start:end]
        for s in range(idx_blk.shape[0]):
            offset = 0
            out_of_bounds = False
            for j in range(k):
                v = int(idx_blk[s, j])
                if v < 0 or v >= x.shape[j]:
                    out_of_bounds = True
                    break
                offset += v * strides[j]
            if out_of_bounds or offset + slice_size > y.size:
                continue
            y_flat[offset : offset + slice_size] -= upd_blk[s]
        del idx_blk, upd_blk
        gc.collect()
    del idx, y_flat
    gc.collect()
    return y


class TensorScatterSubTestSpec:
    """One TestSpec shared by Kernel and GEIR.

    Kernel/GEIR golden 输入为 numpy.ndarray。主路径使用
    _tf_scatter_nd_sub_any_k（对齐 ScatterNdSub 标杆 golden 的同款
    实现：rank-1 indices 规整 + K>5 stride 展平，全程 TF）；仅超大
    tensor（x 元素数 > 2^31）走 numpy 分块兜底，语义与 TF 逐条
    slice 减法一致。third_party 为 tf provider（tensor 进 tensor 出，
    不做类型转换）。
    """

    def golden(x, indices, updates, **kwargs):
        x = np.ascontiguousarray(x)
        indices = np.ascontiguousarray(indices)
        updates = np.ascontiguousarray(updates)

        # 空 tensor 守卫（与标杆 golden 逐字对齐）：
        # x/indices/updates 任一 size==0 时返回 x 拷贝
        # （tf.tensor_scatter_nd_sub 不接受空 tensor，语义退化为恒等）
        if x.size == 0 or indices.size == 0 or updates.size == 0:
            return [np.array(x, copy=True)]

        # TTK 数据生成 ()→(1,) 吸收逻辑 + updates numel 归一化：
        # TTK 数据生成将标量 shape () 物化为 (1,)（eliminate_scalar_shapes），
        # 按 SE 公式 updates.shape == indices.shape[:-1] + x.shape[K:]
        # 规范化，仅在 numel 匹配时 reshape，不改变任何计算语义。
        # 标量 updates 退化形态（indices (K,) + K==rank(x)，expected==()）
        # 由此吸收回 0-d，随后由 _tf_scatter_nd_sub_any_k 的 rank-1 分支
        # （reshape (1,K) + expand_dims(updates,0)）统一处理走 TF 主路径。
        k = indices.shape[-1] if indices.ndim > 0 else 0
        expected = tuple(indices.shape[:-1]) + tuple(x.shape[k:])
        if tuple(updates.shape) != expected and updates.size == int(
            np.prod(expected, dtype=np.int64)
        ):
            updates = updates.reshape(expected)

        # numpy 兜底：仅限超大 tensor（x 元素数 > 2^31，本环境 cgroup
        # 内存限额下纯 TF 多份全量拷贝必 OOM；同时覆盖 int32 indices 的
        # TF 2^31 索引上限）。K>5 已由 _tf_scatter_nd_sub_any_k 的
        # stride 展平路径覆盖，不再走 numpy。
        if x.size > _TF_INT32_INDEX_LIMIT:
            return [_np_tensor_scatter_sub(x, indices, updates)]

        # TF 主路径（_tf_scatter_nd_sub_any_k，与标杆同款实现）
        out = _tf_scatter_nd_sub_any_k(
            tf.constant(x), tf.constant(indices), tf.constant(updates)
        )
        return [out.numpy()]

    class ThirdPartyImpl:
        """TF provider（与标杆一致）：同接口 tf.Tensor 进 tf.Tensor 出，
        不做类型转换，不反调 Golden wrapper。"""

        def __init__(self, x=None, indices=None, updates=None, **kwargs):
            pass

        def __call__(self, x, indices, updates, **kwargs):
            if (
                x.shape.num_elements() == 0
                or indices.shape.num_elements() == 0
                or updates.shape.num_elements() == 0
            ):
                return [tf.identity(x)]
            return [_tf_scatter_nd_sub_any_k(x, indices, updates)]

    # GEIR remote dispatch needs an explicit provider dict（provider 由
    # torch 改为 tf，与标杆一致）。
    third_party = {"tf": ThirdPartyImpl}

    # TTK 第4轮回调修复：去除 mix_tolerance/cross_check 声明（二者均为
    # harness PROMOTE_GOLDEN_TOKENS，会触发 golden 升精度路径；且本环境
    # 无 XPU endpoint，cross_check 会阻塞全部 float 用例），容差值保持
    # SE §5.5 不变，与 CSV precision_tolerances 纯元组 ((rtol, atol),) 对齐。
    # 注：TTK test_spec validator 强制 tolerance[dtype] 为 dict（字面元组会
    # 抛 InvalidSpecError），故 float 采用"仅 rtol/atol、无 standard 声明"
    # 的合规等价形态；int 显式 binary_equal（非 Promote token，等价 (0.0,0.0)）。
    tolerance = {
        "float16": {"rtol": 0.001, "atol": 1e-8},
        "float32": {"rtol": 0.0001, "atol": 1e-8},
        "int32": {"standard": "binary_equal"},
        "int8": {"standard": "binary_equal"},
        "uint8": {"standard": "binary_equal"},
    }
