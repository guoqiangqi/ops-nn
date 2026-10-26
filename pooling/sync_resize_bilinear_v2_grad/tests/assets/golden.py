#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""SyncResizeBilinearV2Grad 在 aclnn 测试路径下的 golden / third_party 编写。

golden 以 torch 接口实现（不做 numpy 计算，符合三方 golden 规范），语义与
canndev A2/A3 的 CANN numpy golden 逐条对齐并强化：
- 防除零: S_out < 2 时 scale = 0
- 负坐标截断: half_pixel_centers 下 max(src, 0)（截断发生在减 src_start_w 之前）
- 越界样本 clamp: 减 src_start_w 后 src_w 截断到 [0, w0-1]（前向 TF clamp 的伴随）
- 边界复制: floor(src) == S_in-1 时步进 delta=0
- 2x2 权重 scatter-add: y[h0,w0] += g*lh*lw 等四项，权重和恒为 1；
  零权重项经 torch.where 掩蔽（NaN/Inf 梯度不污染零元素）
差异：累加使用 float64、仅在最终一次性 cast 到输出 dtype（数学真值）；
四角分组 index_add_ 的 fp64 累加顺序与逐样本循环不同，末位差异由最终
dtype cast 吸收（对照 numpy 参考实现逐位验证）。

third_party（tf vendor）以 TensorFlow 为三方标杆（本算子语义即 TF ResizeBilinear
家族）：前向 tf.raw_ops.ResizeBilinear（NHWC，暴露 align_corners/half_pixel_centers
双开关）+ GradientTape 反传。已对 golden 全模式数值验证（default/align/half_pixel、
退化 shape、Sync 裁剪）：
- tf.raw_ops.ResizeBilinearGrad 在 TF 2.21 有 shape bug（输出 W 取自 grads），故走
  前向+Tape 反传等价路径
- Sync 裁剪偏移无三方接口，用 pad+slice 仿真：左侧补 dst_start_w 列零梯度、按全图
  宽度反传后切 [src_start_w, src_start_w+w0)；仅等比切分（(w0+src)/(w1+dst) ==
  tile 缩放比）时与算子语义精确一致，非等比 fail-loud
- torch 侧 aten::upsample_bilinear2d_backward 仅覆盖 half_pixel/align（其
  align_corners=False 即 half-pixel 语义）且退化 H1=1/W1=1 时采样中心（算子采样
  角点），语义不等价，故不作为标杆
"""

import numpy

__spec__ = {"aclnnSyncResizeBilinearV2Grad": "AclnnSyncResizeBilinearV2GradSpec"}


def _to_torch(t):
    import torch

    if hasattr(t, "detach"):
        return t.detach().cpu()
    return torch.from_numpy(numpy.ascontiguousarray(t))


class AclnnSyncResizeBilinearV2GradSpec:
    """aclnnSyncResizeBilinearV2Grad 测试规范（aclnn 流程）。"""

    # 默认两方比对（NPU vs golden，stat_rel_err，阈值走默认表 fp32=2^-13）：
    # 本机 XPU 三方侧无 GPU 端点，cross_check 不作默认路由。
    # third_party 已定义并数值验证（对 golden 等价），XPU 端点可用时
    # 可经 CLI `--compare cross_check` 显式启用三方交叉校验。
    # 实现仅支持 float32（与 canndev 内置原型对齐）。
    tolerance = {
        "float32": {"standard": "stat_rel_err"},
    }

    @staticmethod
    def golden(
        grads,
        originalImage,
        size,
        oriImageSize,
        srcStartW,
        dstStartW,
        alignCorners,
        halfPixelCenters,
        y,
        **kwargs,
    ):
        import torch

        fmt = "NCHW"
        formats = kwargs.get("tensor_formats") or ()
        if formats and formats[0]:
            fmt = str(formats[0]).upper()

        g = _to_torch(grads).to(torch.float64)
        if fmt == "NHWC":
            g = g.permute(0, 3, 1, 2)
        n, c, h1, w1 = g.shape
        h0, w0 = int(oriImageSize[0]), int(oriImageSize[1])
        src_start_w = int(srcStartW)
        dst_start_w = int(dstStartW)
        align_corners = bool(alignCorners)
        half_pixel = bool(halfPixelCenters)

        # 精确有理映射：srcPos(i) = (numBase + i*numStep) / den（int64精确），
        # 再转f64。整点位置（den | num）下远端权重按位精确为0，与kernel的
        # 整数零权重判定一致（fp32/f64 scale在整点边界有舍入漂移）。
        def _rational(s_in, s_out, shift, off, count):
            i = torch.arange(count, dtype=torch.int64)
            if s_out < 2:
                num = torch.zeros(count, dtype=torch.int64)
                den = 1
            elif half_pixel:
                num = (2 * (i + off) + 1) * s_in - (1 + 2 * shift) * s_out
                den = 2 * s_out
            elif align_corners:
                num = (i + off) * (s_in - 1) - shift * (s_out - 1)
                den = s_out - 1
            else:
                num = (i + off) * s_in - shift * s_out
                den = s_out
            return num.to(torch.float64) / den

        src_h = torch.clamp(_rational(h0, h1, 0, 0, h1), min=0.0)
        # 越界样本截断到窗口边界（TF ResizeBilinear 前向 clamp 语义的伴随）：
        # src_w 落在 [0, w0) 之外时，前向把采样坐标 clamp 到边界像素，因此
        # 梯度全额累积到边界列。无此截断时 floor(src_w) 为负（负索引静默
        # 回绕）或 >= w0（越界索引），均为未定义行为。
        src_w = torch.clamp(
            _rational(w0, w1, src_start_w, dst_start_w, w1), min=0.0, max=float(w0 - 1)
        )

        h0i = torch.floor(src_h).to(torch.int64)
        w0i = torch.floor(src_w).to(torch.int64)
        rh = src_h - h0i.to(torch.float64)
        lh = 1.0 - rh
        rw = src_w - w0i.to(torch.float64)
        lw = 1.0 - rw
        dh = (h0i < h0 - 1).to(torch.int64)
        dw = (w0i < w0 - 1).to(torch.int64)

        out = torch.zeros((n, c, h0 * w0), dtype=torch.float64)
        gf = g.reshape(n, c, h1 * w1)
        # 2x2 双线性散射：每样本四角展开后单趟 index_add_，索引按
        # (i, j, corner) 顺序排列，与逐样本循环的累加顺序一致。
        ih = torch.stack((h0i, h0i, h0i + dh, h0i + dh), dim=0)  # (4, h1)
        iw = torch.stack((w0i, w0i + dw, w0i, w0i + dw), dim=0)  # (4, w1)
        wt = torch.stack(
            (
                lh[:, None] * lw[None, :],
                lh[:, None] * rw[None, :],
                rh[:, None] * lw[None, :],
                rh[:, None] * rw[None, :],
            ),
            dim=0,
        )  # (4, h1, w1)
        lin = (
            (ih[:, :, None] * w0 + iw[:, None, :]).permute(1, 2, 0).reshape(-1)
        )  # (4L,)
        wf = wt.permute(1, 2, 0).reshape(-1)  # (4L,)
        # 零权重项不散射：精确数学下 tent 权重为 0 的样本不携带任何
        # 质量；直接相乘会把 NaN/Inf 梯度（数据范围用例）以 0*NaN
        # 的形式污染本应为 0 的元素。
        contrib = torch.where(
            wf.reshape(h1 * w1, 4) != 0,
            gf.unsqueeze(-1) * wf.reshape(1, 1, h1 * w1, 4),
            0.0,
        )
        out.index_add_(2, lin, contrib.reshape(n, c, h1 * w1 * 4))

        out = out.reshape(n, c, h0, w0)
        if fmt == "NHWC":
            out = out.permute(0, 2, 3, 1).contiguous()
        # f64→f16 的最终 cast 用 numpy astype（单步舍入，数学真值）：
        # torch 的 .to(torch.float16) 经 f32 双舍入，约 6e-5 比例元素差
        # 1 ulp（f64→f32 两种实现逐位一致，fp32 输出不受影响）。
        out_np = out.numpy().astype(_to_torch(y).numpy().dtype)
        if hasattr(y, "detach"):
            return [torch.from_numpy(out_np)]
        return [out_np]

    class ThirdPartyImpl:
        """tf vendor 三方标杆：TF ResizeBilinear 前向 + GradientTape 反传。

        参数绑定契约：输入与属性按名匹配分发到 __init__ / __call__；
        __init__ 只做属性解析/格式推断/等比校验（不计入性能比对时间），
        __call__ 只放纯计算。
        """

        def __init__(
            self,
            grads,
            originalImage,
            size,
            oriImageSize,
            srcStartW,
            dstStartW,
            alignCorners,
            halfPixelCenters,
            **kwargs,
        ):
            shape = list(grads.shape)
            size_l = [int(v) for v in (size or [])]
            ori_l = [int(v) for v in (oriImageSize or [])]
            h1, w1 = size_l[0], size_l[1]
            h0, w0 = ori_l[0], ori_l[1]

            # 布局推断: NCHW 时 (H,W) 落在 axis 2/3，NHWC 时落在 axis 1/2
            nchw = len(shape) == 4 and shape[2] == h1 and shape[3] == w1
            nhwc = len(shape) == 4 and shape[1] == h1 and shape[2] == w1
            if nchw == nhwc:
                raise ValueError(
                    f"cannot infer layout from grads shape {shape} with size={size_l} "
                    f"(ambiguous or mismatched)"
                )
            self.nchw = nchw
            self.n, self.c = shape[0], shape[1] if nchw else shape[3]

            self.h1, self.w1, self.h0, self.w0 = h1, w1, h0, w0
            self.align = bool(alignCorners)
            self.half = bool(halfPixelCenters)
            self.src = int(srcStartW or 0)
            self.dst = int(dstStartW or 0)
            self.is_sync = self.src > 0 or self.dst > 0

            # 退化 shape + half/align: TF 采样中心与算子角点语义不等价（default 模式
            # dst=0 时 src 恒为 0，两种语义一致），fail-loud 防止静默偏差
            if (h1 < 2 or w1 < 2) and (self.align or self.half):
                raise ValueError(
                    f"degenerate grads spatial ({h1}, {w1}) with align/half_pixel "
                    f"has divergent TF semantics; no third-party benchmark"
                )

            # Sync pad+slice 仿真仅对等比切分精确: (w0+src)/(w1+dst) == tile 缩放比
            if self.is_sync:
                r_tile = (w0 - 1) / (w1 - 1) if self.align else w0 / w1
                w0p, w1p = w0 + self.src, w1 + self.dst
                r_full = (w0p - 1) / (w1p - 1) if self.align else w0p / w1p
                if abs(r_full - r_tile) > 1e-6 * max(1.0, abs(r_tile)):
                    raise ValueError(
                        f"non-proportional sync split (tile_ratio={r_tile:.6f}, "
                        f"full_ratio={r_full:.6f}); pad+slice emulation invalid"
                    )

        def __call__(self, grads, originalImage, **kwargs):
            import tensorflow as tf

            g = tf.convert_to_tensor(grads)
            out_dtype = tf.convert_to_tensor(originalImage).dtype
            if g.dtype != tf.float32:
                g = tf.cast(g, tf.float32)

            if self.nchw:
                g = tf.transpose(g, [0, 2, 3, 1])  # NCHW -> NHWC

            if self.is_sync:
                # 左侧补 dst 列零梯度: 全图宽 W1' = w1 + dst, W0' = w0 + src
                g = tf.pad(g, [[0, 0], [0, 0], [self.dst, 0], [0, 0]])
                full_w0 = self.w0 + self.src
                full_w1 = self.w1 + self.dst
            else:
                full_w0 = self.w0
                full_w1 = self.w1

            x_shape = (self.n, self.h0, full_w0, self.c)
            with tf.device(g.device):
                x = tf.zeros(x_shape, dtype=tf.float32)
                with tf.GradientTape() as tape:
                    tape.watch(x)
                    r = tf.raw_ops.ResizeBilinear(
                        images=x,
                        size=[self.h1, full_w1],
                        align_corners=self.align,
                        half_pixel_centers=self.half,
                    )
                    loss = r * g
                y = tape.gradient(loss, x)

            if self.is_sync:
                y = y[:, :, self.src : self.src + self.w0, :]

            if y.dtype != out_dtype:
                y = tf.cast(y, out_dtype)
            if self.nchw:
                y = tf.transpose(y, [0, 3, 1, 2])  # NHWC -> NCHW
            return [y]

    third_party = {"tf": ThirdPartyImpl}


def np_sync_resize_bilinear_v2_grad_golden(
    grads,
    ori_hw,
    align_corners=False,
    half_pixel_centers=False,
    src_start_w=0,
    dst_start_w=0,
):
    """兼容入口（tests/st executor 调用）：委托到本文件 AclnnSyncResizeBilinearV2GradSpec.golden。

    本文件已替换为 ops-test-kit 的 aclnn spec（单一事实源，含越界 clamp、有理化映射、
    零权重跳过修复）；此包装保持原 golden.py 的函数签名与 NCHW/grads-dtype 约定。
    与旧实现的差异：旧版按 grads dtype 逐项累加，spec 为 float64 累加后一次性 cast，
    精度更高（ST 容差 FP32 1e-5 / FP16 1e-2 不受影响）。
    """
    grads = numpy.asarray(grads)
    _, _, h1, w1 = grads.shape
    y = numpy.empty((0,), dtype=grads.dtype)
    out = AclnnSyncResizeBilinearV2GradSpec.golden(
        grads,
        None,
        [h1, w1],
        [int(ori_hw[0]), int(ori_hw[1])],
        src_start_w,
        dst_start_w,
        align_corners,
        half_pixel_centers,
        y,
        tensor_formats=("NCHW",),
    )
    return out[0]
