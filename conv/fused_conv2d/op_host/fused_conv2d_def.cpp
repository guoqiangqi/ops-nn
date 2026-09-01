/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_conv2d_def.cpp
 * \brief operator registration for the fused conv1+conv2 operator -- INT8 / MC62 (5102)
 *
 * Every tensor is declared ND and the kernel reads the raw buffer. That is
 * deliberate: the kernel's img2col wants the feature map already in NC1HWC0
 * and the weights already in (c1, kh, kw, c0) K-order, so declaring NCHW here
 * would invite CANN to insert a transform that undoes the layout the kernel
 * requires. ND says "these are the bytes, do not touch them", and the expected
 * layouts are documented per input below.
 *
 * THE ABI IS PINNED -- op_kernel/fused_conv2d.cpp and the kernel UT must agree
 * with this list, in this order:
 *   x        [C1*Hi*Wi, C0] int8    NC1HWC0 flattened, C1 = Cin/32, C0 = 32
 *   filter1  [Cout, K]      int8    K = C1*kh*kw*C0, K-major (c1, kh, kw, c0)
 *   bias1    [Cout]         int32
 *   scale1   [Cout]         uint64  conv1 -> mid requant table, VREQ8 encoding
 *   filter2  [Cout, K]      int8    same K-order as filter1
 *   bias2    [Cout]         int32
 *   scale2   [Cout]         uint64  conv2 -> y requant table
 *   y        [Ho*Wo, Cout]  int8    M-major, i.e. NHWC with N = 1
 *
 * WHY INT8. The 5102 (MC62CM12AA) cube has no floating-point accumulator:
 * mad() on dav-510r2 exists only with an int32 L0C destination. The pipeline is
 * therefore int8 in / int32 accumulate / requantised int8 out, with the two
 * requants done by the fixpipe on the way out of L0C.
 *
 * WHY THE SCALES ARE INPUTS. They are per-output-channel fixpipe deq-table
 * entries, already packed into the hardware's uint64 encoding by the caller
 * (bits [31:13] float19 scale, [45:37] signed offset, [46] signed-saturation
 * flag). The kernel copies them verbatim into L1 and never computes or
 * modifies them, so they are data, not attributes. C0 = 32 for int8, so a
 * caller's fp16-era x or filter blob is NOT reinterpretable -- the C1/C0 split
 * changed shape, not just dtype.
 */

#include "register/op_def_registry.h"

namespace ops {
// 所有张量都声明成 FORMAT_ND，kernel 直接读裸缓冲。这不是偷懒，是刻意的:
//   x / y 的字节序就是 NCHW（4 维 ND 行主序 == NCHW），
//   filter1 / filter2 的字节序就是昇腾的 FRACTAL_Z（把它的 4 个维度摊开成 ND）。
// 声明成 FORMAT_NCHW / FORMAT_FRACTAL_Z 会让框架有机会插入布局变换，而 kernel
// 依赖的正是这个确切排布 —— 变换一插进来就全错。维度写全（不再拍平成二维）
// 是为了让 shape 校验能逐维对，也是调用方要的形状。
class FusedConv2d : public OpDef {
public:
    explicit FusedConv2d(const char* name) : OpDef(name)
    {
        // [1, 32, 288, 112] fp16，NCHW 字节序
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // [1] fp32。q = round_half_even(x * scale_x)，对称量化，无 zero-point。
        this->Input("scale_x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // [9, 4, 16, 32] int8 —— [64, 32, 3, 3] 的 FRACTAL_Z
        this->Input("filter1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // [64] int32。经 BT（C2）表进 L0C 当累加初值 —— 也就是加在累加器的量纲上，
        // 落在重量化和 conv1 的 relu 之前，顺序正好是 conv + bias -> relu。
        this->Input("bias1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // [64] uint64，conv1 的 int32 -> int8 逐通道重量化表（VREQ8）
        this->Input("scale1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // [18, 6, 16, 32] int8 —— [96, 64, 3, 3] 的 FRACTAL_Z
        this->Input("filter2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // [96] int32。和 bias1 走同一条路:经 BT（C2）表进 L0C 当累加初值。于是
        // conv2 的收尾没有任何向量指令 —— 反量化、relu、NCHW 排布全由 fixpipe
        // 随路做掉。
        this->Input("bias2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // [96] uint64，conv2 的 int32 -> fp16 逐通道反量化表（VDEQF16）
        this->Input("scale2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // [1, 96, 144, 56] fp16，NCHW 字节序
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "fused_conv2d")
            .ExtendCfgInfo("opInterface.value", "fused_conv2d")
            .ExtendCfgInfo("jitCompile.flag", "false");

        // mc62 only. 这个算子在同一个核里既做 cube 又做 vector —— MC62CM12AA.ini
        // 的 cube_vector_combine=fuse，kernel_macros.h 把 5102 归到
        // ASCEND_IS_AICORE constexpr(true)。而且它是 int8 输入 / int32 累加，
        // dav-510r2 的 mad() 只有 int32 目的地，dav-c310-cube 正好相反。
        this->AICore().AddConfig("mc62", aicoreConfig);
    }
};

OP_ADD(FusedConv2d);
} // namespace ops
