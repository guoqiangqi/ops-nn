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

"""TTK custom golden plugin for scatter_mul (kernel mode).

Compute formula (docs/aclnnScatterMul.md, 计算公式节):
    varRef[indices[i], ...] = varRef[indices[i], ...] * updates[i, ...]
若多个 updates 作用到同一切片，则在该切片上连乘。
索引越界（idx < 0 或 idx >= var.shape[0]）按 kernel 语义跳过。

实现说明: 计算由 numpy 逐条连乘改为 torch 竞品算子 Tensor.index_reduce_(reduce="prod",
include_self=True)——纯 numpy 公式实现与被测 kernel 易犯同类错误，会掩盖 kernel 精度短板。
numpy 仅保留 I/O 与 dtype 转换。语义（重复索引连乘、越界跳过、累加 dtype、返回结构）未变。
"""

import numpy as np
import torch

_NP_DTYPE = {
    "float16": np.float16,
    "float32": np.float32,
    "int32": np.int32,
    "int8": np.int8,
    "uint8": np.uint8,
}


def __golden_scatter_mul(*input_arrays, **kwargs):
    # input order matches CSV input_shapes: var, indices, updates
    var, indices, updates = input_arrays[0], input_arrays[1], input_arrays[2]

    # dtype 规则(两档分开):
    #  * 浮点: **完全不 cast**, 由 TTK 的 golden_mode=Promote 保障(cross_check 时 fp16/bf16
    #    ->fp32、fp32->fp64 下发), 出口也不窄回, TTK 负责。自行 cast 会撤销 Promote, 真值塌
    #    到与三方腿同精度, 三比值分母被夹, RMSE 比值假红。bf16 由 TTK 自行桥接(numpy 无原生
    #    bf16), 与 Promote 正交, golden 无需处理。
    #  * 整型: 没有三方腿(判据 binary_equal -> need_3party=False), TTK 也从不 Promote 整型,
    #    故按 **NPU 的实现逻辑** 决定是否 cast —— 内核 AccT 对 int32 原生, 对 int8/uint8 经
    #    SubwordWidenToI32 提到 int32 做整条链, 末尾 NarrowStore 窄回, golden 同步复刻。
    # 计算 dtype 一律**跟随 NPU 的 AccT**, 唯一例外是"浮点 + 三方": 那时 TTK 已按
    # golden_mode=Promote 把入参抬档下发(fp16/bf16->fp32、fp32->fp64), golden 零 cast 直接算
    # 即为高精度真值。其余情形(整型恒是两方; 浮点在两方泛化下) TTK 不提升, 必须由 golden
    # 自己复刻内核: AccT 对 fp16/bf16 是 float、对 int8/uint8 是 int32、对 fp32/int32 原生,
    # 出口再复刻 NarrowStore 窄回。判 Promote 用 TTK 下发的 golden_mode, 不靠 dtype 猜。
    promoted = kwargs.get("golden_mode") == "Promote"
    sub_int = np.issubdtype(var.dtype, np.integer) and var.dtype.itemsize < 4
    narrow_fp = (not promoted) and var.dtype == np.float16
    acc_dtype = np.int32 if sub_int else (np.float32 if narrow_fp else var.dtype)
    need_narrow = acc_dtype != var.dtype

    # 只对被索引命中的行做归约: scatter 语义下未命中的行原值输出, 故无需为整个 var 开
    # acc_dtype 缓冲。var 首维支持到 2^30 以上(两趟基数排序), 全尺寸缓冲在 dim0=2^30、
    # int8 入参时就要 4.3GB(int32 acc), dim0=2^32 时 17GB, 在 32GB 容器里必 OOM ——
    # 那样 golden 会先于算子挂掉, 宽档用例一例也验不了。
    # 逐元素结果与全量计算完全相同(命中行走同一个 torch 竞品算子, 未命中行按语义原值)。
    out = var.copy()
    var_first = var.shape[0] if var.ndim >= 1 else 1
    idx_flat = indices.reshape(-1).astype(np.int64)
    n_idx = idx_flat.shape[0]
    slice_shape = tuple(var.shape[1:])
    if n_idx == 0 or var_first == 0 or updates.size == 0:
        return [out]

    # out-of-bound indices dropped first (scatter_reduce_common_simt.h:112), the rest
    # go through the torch reference op; include_self=True == var * all matching updates.
    valid = (idx_flat >= 0) & (idx_flat < var_first)
    pos = np.nonzero(valid)[0]
    if pos.size == 0:
        return [out]
    # touched 为去重后的真实行号(有序), inverse 是各条目在 touched 中的下标。
    # 行号重标号不改变归约结果 —— prod 对重复索引顺序无关。
    touched, inverse = np.unique(idx_flat[pos], return_inverse=True)
    sub = np.ascontiguousarray(var[touched]).astype(acc_dtype, copy=False)
    upd_sel = np.ascontiguousarray(updates.reshape((n_idx,) + slice_shape)[pos]).astype(
        acc_dtype, copy=False
    )

    sub_t = torch.from_numpy(sub)
    sub_t.index_reduce_(
        0,
        torch.from_numpy(inverse.astype(np.int64)),
        torch.from_numpy(upd_sel),
        "prod",
        include_self=True,
    )

    # 出口不 cast —— TTK 负责窄回。自行 astype 会把 Promote 出来的高精度真值砍回去。
    res = sub_t.numpy()
    if need_narrow:
        res = res.astype(var.dtype)  # 复刻 NarrowStore
    out[touched] = res
    return [out]


def __golden_scatter_mul_e2e(var, indices, updates, use_locking=None, **kwargs):
    """e2e(TF 前端)通路 golden: 入参为框架张量, 还原为 numpy 后复用 kernel 档实现。"""

    def _np(x):
        return x.numpy() if hasattr(x, "numpy") else np.asarray(x)

    return __golden_scatter_mul(_np(var), _np(indices), _np(updates))


__golden__ = {
    "kernel": {"scatter_mul": "__golden_scatter_mul"},
    "e2e": {"tf.compat.v1.scatter_mul": "__golden_scatter_mul_e2e"},
}

# ----------------------------------------------------------------------------
# TTK 新版 spec 注册（kernel 通路）: 保留原 golden，补三方标杆与自定义输入。
# third_party 用 torch 竞品算子在设备侧跑，供 cross_check 比对；
# customize_inputs 即原 input.py 的合法索引重采样（原文件保留，不影响旧机制）。
# ----------------------------------------------------------------------------
_TOL_KERNEL = {
    "float32": {"standard": "cross_check", "level": "L1"},
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
    "int32": {"standard": "binary_equal"},
    "int64": {"standard": "binary_equal"},
    "int8": {"standard": "binary_equal"},
    "uint8": {"standard": "binary_equal"},
}


def _scatter_numel(t):
    """张量元素数; 对 torch / numpy / tf 的 eager 张量都成立(只读 shape)。"""
    shape = getattr(t, "shape", None)
    if shape is None:
        return None
    n = 1
    for d in tuple(shape):
        n *= int(d)
    return n


def _scatter_noop(var, updates):
    """空张量短路判据: var 或 updates 无元素时 scatter 是 no-op, 原样返回 var。

    必须在 updates 展平之前判。展平写的是 reshape((-1,) + var.shape[1:]), 当 var 的
    **非首维含 0**(切片宽度为 0)时, 0 个元素铺进 [-1, 0] 的 -1 无法唯一推断, torch 抛
    "cannot reshape tensor of 0 elements into shape [-1, 0] ... is ambiguous", tf 同理。
    合法入参下 updates 为空 <=> indices 为空(shape 约束 updates = indices + var[1:],
    且此时 var[1:] 全非 0), 两种情形都是 no-op, 故本判据既充分也不会误伤。

    kernel 通路那份 golden 早有这道短路(sliceSize==0 直接返回原 var), 是 aclnn spec
    与三方腿新增时漏带。算子侧同样是 no-op: scatter_reduce_common_tiling.cpp 对空张量
    按结构合法放行, scatter_reduce_common_simt.h 的 Init/Process 在 tiling_.sliceSize == 0
    时直接 return。
    """
    nv = _scatter_numel(var)
    nu = _scatter_numel(updates)
    return nv == 0 or nu == 0


def _tp_t(x):
    """third_party 入参: kernel 通路由框架把 numpy 转成 torch 并置于目标设备(GPU)。
    这里只做载体还原/拷贝, 精度由 _tp_widen/_tp_narrow 按内核算法统一处理。"""
    if isinstance(x, torch.Tensor):
        return x.clone()
    return torch.as_tensor(np.asarray(x)).clone()  # 仅本地自测兜底: 框架侧不会走到


def _tp_widen(t):
    """加宽到**内核的累加类型**, 复刻 scatter_reduce_common_simt.h 的 LoadWiden
    (该文件注释: "ACC: float for fp16, native for fp32/int32, int32 for int8/uint8",
    "load srcGm into accUb, widening subword/fp16 to the ACC type")。

    本算子对重复索引是链式规约, 内核**整条链都在 fp32 accUb 上做**, 只在 NarrowStore
    时窄一次。三方若在 fp16 上逐步截断, 就不是同一个算法: 实测 A100 上中间量会溢出成
    inf(链长 257 的用例 13 个位置), 而内核算得出有限值。整型不涉及: 整型判据是 binary_equal, need_3party=False, TTK 不执行 GPU 腿。
    """
    if t.dtype in (torch.float16, torch.bfloat16):
        return t.float()
    if t.dtype in (torch.int8, torch.uint8):
        return t.to(
            torch.int32
        )  # 内核 AccT 对 1 字节类型提升到 int32(SubwordWidenToI32)
    return t


def _tp_narrow(outs, dt):
    """复刻 NarrowStore: 算完窄回算子输出 dtype。**必须与 _tp_widen 成对**——
    少了它三方停在 fp32, 与走 Promote(fp16->fp32) 的 golden 逐位相等, 双标杆塌成单标杆,
    三比值分母夹到 §4.5.1 的 err, 有量纲的 RMSE 比值随输出量级放大而假红
    (真机实测: 不窄回 rmse 比值 2348.6, 窄回后 1.0000)。"""
    # 整型也要窄回: torch 在整型路径上会把中间量升到 int32, 只窄浮点会让 int8/uint8
    # 出参漏成 int32。三方腿出口必须与算子 dtype 一致(复刻内核 NarrowStore)。
    return [o.to(dt) for o in outs]


_L = (
    1 << 30
)  # 排序 key 的低位宽度: var 首维超过它就走两趟基数排序(低位排序 + 高位稳定分区)
_I64MAX = (1 << 63) - 1
_I32MAX = (1 << 31) - 1


def _idx_values(tag, dim0, is_i32):
    """按用例标签给出索引的**精确取值表**(int64 语义); is_i32 时给出 int32 可表示的等价取值。

    随机 data_range 造不出"5 与 2^30+5 同时出现"(跨桶同低位)或 2^63-1 这类取值, 而它们正是
    两趟基数排序与行号位宽的关键分支 —— 截断 key 会把 2^30+5 与 5 误判成同一行, 截断行号会
    把 2^31+7 洗白成合法小索引。返回 None 表示该标签走随机 in-bound。
    """
    hi = max(dim0 - 1, 0)
    if is_i32:
        table = {
            "INBRND": None,
            "ALLZERO": [0] * 6,
            "DUPROW": [hi] * 6,
            "XBUCKET": [5, _L + 5, 5, _L + 5, _I32MAX, 5],
            "BEDGE": [_L - 1, _L, _L + 1, min(2 * _L - 1, _I32MAX), _I32MAX, 0],
            "INBHIGH": [hi, max(hi - 1, 0), max(hi - 4096, 0), hi, max(hi - 2, 0), hi],
            "NEG": [-1, -(1 << 31), 0, -2, 1, -(1 << 30)],
        }
    else:
        table = {
            "INBRND": None,
            "ALLZERO": [0] * 6,
            "DUPROW": [hi] * 6,
            "XBUCKET": [5, _L + 5, 5, _L + 5, 2 * _L + 5, 5],
            "BEDGE": [_L - 1, _L, _L + 1, 2 * _L - 1, 2 * _L, 2 * _L + 1],
            "INBHIGH": [hi, max(hi - 1, 0), max(hi - 4096, 0), _L, _L + 1, hi],
            "OVERI32": [7, (1 << 31) + 7, 7, (1 << 32) + 7, 7, (1 << 33) + 7],
            "NEG": [-1, -(1 << 40), 0, -(1 << 62), 1, -2],
            "I64MAX": [0, 1 << 62, 1, _I64MAX, 2, 1 << 40],
            "ALLOOB": [1 << 40, 1 << 41, -(1 << 40), 1 << 42, -(1 << 41), _I64MAX],
            "MIXED": [3, 1 << 40, _L + 7, -5, hi, _I64MAX],
        }
    if tag not in table:
        # 硬报错而不是退回随机: 用例名写着 I64MAX 却跑随机索引, 会得到"看着全绿实则空心"的结论
        raise RuntimeError("unknown index pattern tag %r for scatter_mul" % tag)
    return table[tag]


def _tag_of(testcase_name):
    """用例名形如 caseNNNNN_d<dim0>_s<ss>_r<rank>_m<M>_ix<模式>_vl<分布>_ep<空档>。

    用 "_ix" 前缀定位, 且模式 token 不含下划线 —— 按 split("_") 取固定下标会被
    "inbound_random" 这类带下划线的标签拆散。
    """
    i = testcase_name.find("_ix")
    if i < 0:
        return None
    return testcase_name[i + 3 :].split("_")[0]


def scatter_mul_input(var, indices, updates, **kwargs):
    """
    Input function for scatter_mul.
    All the parameters (names and order) follow scatter_mul_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    索引取值由用例名里的 _ix<模式> 段决定（见 _idx_values）。未带该段的用例（历史用例集）
    沿用"重采样进 [0, var.shape[0]) 合法区间"的旧行为，但改用 O(M) 抽样：
    np.random.choice(n, k, replace=False) 会先生成 n 的全排列，n=2^30 时约 8.6GB、45 秒，
    n=2^32 时约 34GB 直接 OOM —— var 首维已支持到 2^30 以上，旧写法在宽档用例上跑不完。

    注：旧注释称"golden/kernel 只在合法索引上一致"，与实现不符 —— golden 与内核都实现了
    越界跳过（scatter_reduce_common_simt.h:112），两者在越界索引上同样一致。按旧说法把越界
    索引一律抹平，等于把越界这条语义分支从所有泛化用例里删掉。

    Args:
        **kwargs: input_dtypes, full_soc_version, short_soc_version, testcase_name

    Returns:
        Input tensors
    """
    shape_indices, dtype_indices, size_indices = (
        indices.shape,
        indices.dtype,
        indices.size,
    )
    max_indices = var.shape[0] if var.ndim >= 1 else 0

    if var.size * indices.size * updates.size == 0:
        return [var, indices, updates]

    tag = _tag_of(str(kwargs.get("testcase_name", "")))
    if tag is not None:
        values = _idx_values(tag, max_indices, np.dtype(dtype_indices) == np.int32)
        if values is not None:
            picked = np.array(
                [values[i % len(values)] for i in range(size_indices)], dtype=np.int64
            )
            return [
                var,
                np.reshape(picked.astype(dtype_indices), shape_indices),
                updates,
            ]

    # 随机 in-bound: O(M) 抽样, 与 max_indices 大小无关
    picked = np.random.randint(0, max_indices, size=size_indices, dtype=np.int64)
    return [var, np.reshape(picked.astype(dtype_indices), shape_indices), updates]


class _ScatterMulCompose:
    def __call__(self, var, indices, updates, **kwargs):
        work0 = _tp_t(var)
        if _scatter_noop(work0, updates):
            return [work0]
        _dt = work0.dtype
        work = _tp_widen(work0)
        upd = _tp_widen(_tp_t(updates)).reshape((-1,) + tuple(work.shape[1:]))
        it = (
            indices
            if isinstance(indices, torch.Tensor)
            else torch.as_tensor(np.asarray(indices))
        )
        idx = it.reshape(-1).to(torch.int64)
        valid = (idx >= 0) & (idx < work.shape[0])
        idx = idx[valid]
        if idx.numel() > 0:
            work = work.index_reduce(0, idx, upd[valid], "prod", include_self=True)
        return _tp_narrow([work], _dt)


class _ScatterMulTfCompose:
    """tf 腿适配类。TF 侧对标算子是 ScatterMul(tf_plugin 的 OriginOpType), 但它是
    **ref-variable 语义**: tf.raw_ops.ScatterMul 首参名叫 ref 且必须是可变引用, 与 def.cpp
    的 var 既不同名、也不能直接喂 eager tensor, 故不能用 API 直调形式(那种写法只适用于
    参数名与 def.cpp 一致的普通算子), 要在这里把 var 包成 tf.Variable 再调。

    与 torch 腿的两处一致性(不一致就会系统性假红):
    1) 非法下标(越界/负)按算子语义静默跳过——TF 自己会抛 InvalidArgumentError;
    2) **按内核算法转写**: 内核对 fp16 是 LoadWiden 到 fp32 累加、NarrowStore 窄回
       (scatter_reduce_common_simt.h: "ACC: float for fp16"), 故此处同样先加宽再窄回,
       与 torch 腿同口径。只在窄类型上算会逐步截断/溢出, 与被测内核不是同一个算法。
    """

    def __call__(self, var, indices, updates, **kwargs):
        import tensorflow as tf

        work = tf.convert_to_tensor(var)
        if _scatter_noop(work, updates):
            return [work]
        _tf_dt = work.dtype  # 算子输出 dtype, 出口窄回用
        if _tf_dt in (tf.float16, tf.bfloat16):
            work = tf.cast(work, tf.float32)  # 复刻内核 LoadWiden
        upd = tf.reshape(
            tf.convert_to_tensor(updates), tf.concat([[-1], tf.shape(work)[1:]], axis=0)
        )
        idx = tf.reshape(tf.cast(tf.convert_to_tensor(indices), tf.int64), [-1])
        keep = tf.logical_and(idx >= 0, idx < tf.cast(tf.shape(work)[0], tf.int64))
        idx, upd = tf.boolean_mask(idx, keep), tf.boolean_mask(upd, keep)
        ref = tf.Variable(work)
        if tf.size(idx) > 0:
            tf.compat.v1.scatter_mul(
                ref, tf.cast(idx, tf.int32), tf.cast(upd, ref.dtype)
            )
        out = tf.convert_to_tensor(ref)
        return [
            tf.cast(out, _tf_dt) if out.dtype != _tf_dt else out
        ]  # 复刻 NarrowStore


_GOLDEN_FN = __golden_scatter_mul


class ScatterMulKernelSpec:
    golden = _GOLDEN_FN
    third_party = {"torch": _ScatterMulCompose, "tf": _ScatterMulTfCompose}
    customize_inputs = scatter_mul_input
    tolerance = _TOL_KERNEL


# e2e(TF 前端)通路。不声明则判据回落 TTK 默认 mix_tolerance —— 其 max_abs_error
# 绝对硬上限(fp16 为 1e-1)对大值域不适配: 数据量级达 65504 时 1 ULP 即 32, 末位
# 差异必然超限假红。与 kernel 腿同口径走 cross_check L1。
_TOL_E2E = {
    "float32": {"standard": "cross_check", "level": "L1"},
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
    "int32": {"standard": "binary_equal"},
    "int8": {"standard": "binary_equal"},
    "uint8": {"standard": "binary_equal"},
}


class _TpE2eMul:
    """e2e 通路三方腿适配: 池的 key 取自 TF API 形参名(ref/indices/updates), 与 def
    注册名(var/...)不同 —— 直接复用 kernel 腿竞品类会报 "parameter 'var' is not a
    known input or attribute name", 三方腿整条起不来。按 TF 形参名另立适配类, 内部
    按位置转调同一竞品类, 不改变竞品语义。"""

    def __call__(self, ref, indices, updates, use_locking=None, **kwargs):
        return _ScatterMulCompose()(ref, indices, updates)


class _TpE2eMulTf:
    """同上, tf provider 腿。"""

    def __call__(self, ref, indices, updates, use_locking=None, **kwargs):
        return _ScatterMulTfCompose()(ref, indices, updates)


class ScatterMulE2eSpec:
    """e2e 通路 spec: 三方腿与判据。"""

    third_party = {"torch": _TpE2eMul, "tf": _TpE2eMulTf}
    tolerance = _TOL_E2E


__spec__ = {
    "scatter_mul": "ScatterMulKernelSpec",
    "tf.compat.v1.scatter_mul": "ScatterMulE2eSpec",
    "aclnnScatterMul": "ScatterMulAclnnSpec",
}


def _tp_one(t):
    """aclnn 通路三方腿入参: **不替 torch 决定精度**, 原样交给它。

    三方腿的输入 dtype 与 NPU 一致, torch 算完自然就是同一 dtype, 无需人为抬档或回 cast;
    是否在内部抬到 fp32 由 torch 的算子实现自行决定。此前无条件把 fp16/bf16 抬到 fp32,
    会让三方与走 Promote(fp32) 的 golden 逐位相等 —— 双标杆塌成单标杆, 三比值分母夹到
    §4.5.1 的 err, 有量纲的 RMSE 比值随输出量级线性放大而假红。

    【预留】TTK 的 aclnn 通路当前不取用 third_party(仅 kernel/GEIR 取用), 此处写法不生效
    也无副作用; 待该通路支持三方后自动接上, 口径与 kernel/GEIR 腿保持一致。
    """
    return t if isinstance(t, torch.Tensor) else torch.as_tensor(t)


def _keep_dtype(res, ref):
    """golden 输出 dtype 必须与算子输出一致: 比对按 dtype 判定, fp16/bf16 提到 fp32
    算完必须还原, 否则 binary_equal 直接判 "dtype 不可比"(实测 GOLD 0%)。
    golden_mode=Promote 时入参本身已是 fp32, 此处是恒等操作。"""
    refs = ref if isinstance(ref, (list, tuple)) else [ref] * len(res)
    return [
        t.to(r.dtype)
        if isinstance(t, torch.Tensor) and isinstance(r, torch.Tensor)
        else t
        for t, r in zip(res, refs)
    ]


def scatter_mul_aclnn_input(varRef, indices, updates, useLocking=None, **kwargs):
    """aclnn 通路的定点索引注入(与 kernel 通路共用取值表 _idx_values)。

    与 kernel 钩子的两处差异, 来自 TTK 源码 op_api/input_generation.py:_call_custom_input:
      * 形参按 aclnn 头文件的**位置**下发, 首参名是 varRef(不是 def 注册名 var);
      * **返回值被忽略**, 必须**就地**改写张量, return 出去不生效。
    不注册此钩子时, aclnn 通路的索引全部由 TTK 按 data_range 随机生成, 跨桶同低位、
    超 int32、INT64_MAX 这类取值一个也注入不进去 —— 宽档值域在该通路上等于零覆盖。
    """
    tag = _tag_of(str(kwargs.get("testcase_name", "")))
    if tag is None:
        return
    shape = tuple(varRef.shape)
    dim0 = int(shape[0]) if shape else 0
    values = _idx_values(tag, dim0, "int32" in str(indices.dtype))
    if values is None:
        return
    count = int(indices.numel()) if hasattr(indices, "numel") else int(indices.size)
    if count == 0:
        return
    picked = np.array([values[i % len(values)] for i in range(count)], dtype=np.int64)
    picked = picked.reshape(tuple(indices.shape))
    if hasattr(indices, "copy_"):  # torch tensor
        import torch

        indices.copy_(torch.from_numpy(picked).to(indices.dtype))
    else:  # numpy view
        indices[...] = picked.astype(indices.dtype)


class ScatterMulAclnnSpec:
    """aclnn 通路 spec。golden 由 TTK 按 aclnn 头文件形参**位置**下发
    (AclnnParamPlan.build_args), 故签名逐项对齐 aclnnScatterMulGetWorkspaceSize 的
    形参 varRef/indices/updates/useLocking;
    third_party 走按名绑定(pool 的 key 取自头文件形参名), 用适配类把头文件的
    varRef 接到 kernel 通路竞品类的 def 注册名 var 上。"""

    @staticmethod
    def golden(varRef, indices, updates, useLocking=None, **kwargs):
        work = _tp_one(varRef).clone()
        if _scatter_noop(work, updates):
            return _keep_dtype([work], varRef)
        upd = _tp_one(updates).reshape((-1,) + tuple(work.shape[1:]))
        it = indices if isinstance(indices, torch.Tensor) else torch.as_tensor(indices)
        idx = it.reshape(-1).to(torch.int64)
        valid = (idx >= 0) & (idx < work.shape[0])
        idx = idx[valid]
        if idx.numel() > 0:
            work = work.index_reduce(0, idx, upd[valid], "prod", include_self=True)
        return _keep_dtype([work], varRef)

    class _Compose:
        def __call__(self, varRef, indices, updates, **kwargs):
            return _ScatterMulCompose()(varRef, indices, updates, **kwargs)

    class _TfCompose:
        """tf 腿适配: 与 _Compose 同构, 只是转接到 tf 竞品类。
        aclnn 通路的 third_party 按**形参名**绑定(pool 的 key 取自头文件形参名),
        故要把头文件的 varRef 接到 kernel 通路竞品类的 def 注册名 var 上。
        kernel/e2e 两个 spec 都有 tf 腿, 此前只有 aclnn 缺 —— 同一算子同一套三方
        标杆, 通路之间不该不一致(文件末尾的通路交付情况注释也写了该补)。
        """

        def __call__(self, varRef, indices, updates, **kwargs):
            return _ScatterMulTfCompose()(varRef, indices, updates, **kwargs)

    third_party = {"torch": _Compose, "tf": _TfCompose}
    customize_inputs = scatter_mul_aclnn_input
    tolerance = _TOL_KERNEL


# 通路交付情况
# __spec__ 已注册: kernel + GEIR(复用 kernel spec) + aclnn + e2e(TF 前端)
# 三方标杆: kernel / aclnn / e2e 三个 spec 均为 third_party = {"torch", "tf"},
#   tf 腿跑 --provider tf。(此前只有 aclnn 缺 tf 腿, 与另两个 spec 不一致, 已补齐。)
# TensorFlow 通路: 算子目录下有 framework 的 tf_plugin(OriginOpType "ScatterMul")。
#   e2e 键已于 ab5cb933a 注册; 但 NPU 侧要把 TF 图下沉到本算子需要 Ascend TF adapter
#   (npu_device/tfplugin), 当前环境(cann-9.2.0)未装该组件, 跑不出 invoke_path 证据。
#   该组件到位前, tf 通路连通性按预生成 .pb + aclgrphParseTensorFlow 验证。
# ONNX / 融合 pass: 均未交付。
