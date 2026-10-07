/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file dec_enc_fused_kernel_def.cpp
 * \brief DecEncFusedKernel 的算子注册 —— MC62（1952 / 5102）
 *
 * ---------------------------------------------------------------------------
 * ABI 是定死的
 * ---------------------------------------------------------------------------
 * op_kernel/dec_enc_fused_kernel.cpp 和 kernel UT 必须和这个列表逐项对上，顺序
 * 也一样：
 *   x, channel_scale, global_exponent, global_bias, channel_mix,
 *   tile_scale, tile_exponent, tile_bias, tile_mix, y
 *
 * 九个输入全是 REQUIRED —— 八路每一路都要自己那张参数张量，没有哪一路可以缺省。
 *
 * ---------------------------------------------------------------------------
 * 为什么全部声明成 FORMAT_ND
 * ---------------------------------------------------------------------------
 * x / y 的字节序就是 NCHW（四维 ND 行主序 == NCHW），kernel 直接按 (c, h, w) 算
 * 偏移读裸缓冲。声明成 FORMAT_NCHW 会给框架插入布局变换的机会，而 kernel 依赖的
 * 正是这个确切排布 —— 一旦插进来就全错。ND 的含义是"这些就是字节，别动"。
 *
 * 八张参数张量同理：kernel 把它们当一维标量表读（下标约定见
 * op_kernel/dec_enc_fused_kernel_shape.h 的语义表），维度写全只是为了让 tiling 能
 * 逐维校验，也是调用方实际持有的形状。
 *
 * ---------------------------------------------------------------------------
 * 这一版只有一个 dtype 组合
 * ---------------------------------------------------------------------------
 * 全 fp32。DataType 列表里每个张量只给一项，所以只会出一个二进制。别的 dtype 连
 * 注册都没有，框架层就选不中；形状则由 tiling 逐维拦（见 op_tiling 的 CheckShape）。
 */

#include "register/op_def_registry.h"

namespace ops {
class DecEncFusedKernel : public OpDef {
public:
    explicit DecEncFusedKernel(const char* name) : OpDef(name)
    {
        // 被八路复用的那一路输入。[1, 4, 2160, 3840] fp32，NCHW 字节序。
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // 路 0：按输出通道的缩放。[1, 4, 1, 1]
        this->Input("channel_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // 路 1：全图共用一个指数。[1, 1, 1, 1]
        // x 为底、这个值为指数。kernel 走 exp(s * ln x)，所以约定输入域是 x 属于
        // [0, 1] 且该值大于 0；x == 0 处出 0。
        this->Input("global_exponent")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // 路 2：全图共用一个偏置。[1, 1, 1, 1]
        this->Input("global_bias")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // 路 3：4x4 的通道混合矩阵。[1, 4, 4, 1, 1]，下标 (o, i)，o 是输出通道。
        // 语义等价于一个 4->4 的 1x1 卷积：广播乘之后在 dim=2 上 reduceSum。
        this->Input("channel_mix")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // 路 4：按空间块 + 输出通道的缩放。[16, 4, 1, 1]，下标 (t, o)。
        // 16 是前处理把图切成 4x4 个空间块得到的块号 t = (h/540)*4 + (w/960)。
        this->Input("tile_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // 路 5：按空间块的指数。[16, 1, 1, 1]
        this->Input("tile_exponent")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // 路 6：按空间块的偏置。[16, 1, 1, 1]
        this->Input("tile_bias")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // 路 7：按空间块的 4x4 通道混合矩阵。[16, 4, 4, 1, 1]，下标 (t, o, i)。
        this->Input("tile_mix")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // [1, 32, 2160, 3840] fp32。第 k 路的四个输出通道落在 [4k, 4k+4)。
        // 这个通道分段**就是**需求里那个 concat —— 八路各自直接写到自己的通道段，
        // 片上不存在"拼接"这一步，也没有 concat 算子。
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(false)
            .ExtendCfgInfo("opFile.value", "dec_enc_fused_kernel")
            .ExtendCfgInfo("opInterface.value", "dec_enc_fused_kernel")
            .ExtendCfgInfo("jitCompile.flag", "false");

        // 只注册 mc62。该 kernel 为 AIV_ONLY：八路计算全在向量流水上，用的是
        // dav-510r2 的 regbase（MicroAPI）通路，没有任何 cube 指令。
        this->AICore().AddConfig("mc62", aicoreConfig);
    }
};

OP_ADD(DecEncFusedKernel);
} // namespace ops
