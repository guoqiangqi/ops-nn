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
class FusedConv2d : public OpDef {
public:
    explicit FusedConv2d(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("filter1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("bias1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("scale1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("filter2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("bias2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("scale2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            // CHANGED DT_INT8 -> DT_FLOAT16：输出改成 fp16，和 baseline 同口径。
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

        // mc62 only. This operator is int8 in / int32 accumulate, which exists
        // on 5102 and nowhere else in this tree: dav-510r2's mad() has an int32
        // L0C destination and no float one, while dav-c310-cube (ascend950) is
        // the exact mirror -- float only, no int32. Registering ascend950 here
        // would advertise a configuration its cube cannot execute.
        // "mc62" (not "MC62CM12AA") is the spelling AddConfig takes; it is the
        // compute-unit short name from build.sh's SUPPORT_COMPUTE_UNIT_SHORT,
        // and the same string names the op_host/config/<unit>/ directory.
        this->AICore().AddConfig("mc62", aicoreConfig);
    }
};

OP_ADD(FusedConv2d);
} // namespace ops
