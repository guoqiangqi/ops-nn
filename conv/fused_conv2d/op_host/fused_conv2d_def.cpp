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
 * \brief operator registration for the fused conv1+conv2 operator -- MC62 (5102)
 *
 * Every tensor is declared ND and the kernel reads the raw buffer. That is
 * deliberate: x/y are raw NCHW bytes and the weights are raw FRACTAL_Z bytes.
 * The kernel converts x to NC1HWC0 during GM-to-L1 Dn2Nz.  A semantic format
 * here could invite an extra transform; ND says "these are the bytes, do not
 * touch them", and the expected layouts are documented per input below.
 *
 * THE ABI IS PINNED -- op_kernel/fused_conv2d.cpp and the kernel UT must agree
 * with this list, in this order:
 *   x, filters(DYNAMIC), bias1, bias2, dequant_scale2,
 *   quant_scale1, quant_scale2, y.
 *
 * `filters` is ONE dynamic input list, not two inputs: instance 0 is conv1's
 * kernel, instance 1 is conv2's. Flattened for the kernel entry that is
 *   x, filters0, filters1, bias1, bias2, dq2, q1, q2, y
 * -- the same 8 slots as before, but bias1 now comes AFTER filter2 because
 * a list's instances are contiguous. The point of the list is that fusing a
 * third conv layer then costs one more instance instead of a new IR input.
 * Scale tensors are optional in the IR but conditionally required by dtype:
 * q1 for every int8 mid, q2 for int8 y, and dq2 for fp16 y from int8 mid.
 */

#include "register/op_def_registry.h"

namespace ops {
// 所有张量都声明成 FORMAT_ND，kernel 直接读裸缓冲。这不是偷懒，是刻意的:
//   x / y 的字节序就是 NCHW（4 维 ND 行主序 == NCHW），
//   filter1 / filter2 的字节序就是昇腾的 FRACTAL_Z（把它的 4 个维度摊开成 ND）。
// 声明成 FORMAT_NCHW / FORMAT_FRACTAL_Z 会让框架有机会插入布局变换，而 kernel
// 依赖的正是这个确切排布 —— 变换一插进来就全错。维度写全（不再拍平成二维）
// 是为了让 shape 校验能逐维对，也是调用方要的形状。
// 四条通路按 dtype 组合选（DataType 列表按**位置**配对），构建为每个组合各出
// 一个二进制：
//
//   组合 0  全 fp16 定点   x/filter/y fp16   bias fp16    缩放由 fixed_shift 完成
//   组合 1  int8 量化      x/filter/y int8   bias int32   两层都用 per-channel VREQ8
//   组合 2  int8 进 fp16 出 x/filter int8、y fp16、bias int32
//                          conv1 出口仍是 int8（VREQ8，quant_scale1），conv2 出口
//                          按通道反量化成 fp16（VDEQF16，dequant_scale2）
//   组合 3  A16W8 混合     x fp16、两张 filter int8、mid int8、y fp16、bias int32
//                          conv1 由 quant_scale1 逐通道 VREQ8，conv2 由
//                          dequant_scale2 逐通道 VDEQF16
//
// 输入 0..5 保持旧 ABI；quant_scale1/2 是输入 6/7。组合 1 传 q1+q2，组合 2/3
// 传 q1+dq2，组合 0 不传 scale tensor。Host tiling 强制这些条件。
// kernel 侧靠 DTYPE_X 等宏在编译期分派，见 arch35/fused_conv2d_geometry.h。
class FusedConv2d : public OpDef {
public:
    explicit FusedConv2d(const char* name) : OpDef(name)
    {
        // [1, 32, 288, 112] fp16，NCHW 字节序
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        // 两层卷积的核合成**一个 DYNAMIC list**：instance 0 是 conv1 的，
        // instance 1 是 conv2 的。例如 int8 下 [9, 4, 16, 32] 对应 conv1 的
        // [64, 32, 3, 3] FRACTAL_Z，[18, 6, 16, 32] 对应 conv2 的 [96, 64, 3, 3]。
        //
        // 为什么是 list 而不是两个输入：再融一层卷积就只是多一个实例，
        // 不用改 IR、不用改 kernel 签名、不用改下游所有按序号取输入的地方。
        //
        // 为什么 filter 和 bias 必须是**两个**独立 list（不能合成一个）：
        // 一个 DYNAMIC 输入只拿到一张 dtype 模板，list 内所有实例同 dtype；
        // filter 是 int8 而 bias 是 int32，塞进同一个 list 表达不了。
        // 不同 list 之间 dtype 可以不同（fused_adamw_def.cpp:30 vs :65 实证），
        // 所以拆成两个 list 不需要任何妥协。
        //
        // 这里两个 filter 的 dtype 模板本来就逐字相同，合并无损。
        this->Input("filters")
            .ParamType(DYNAMIC)
            .DataType({ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        // bias1，**可选**。经 BT（C2）表进 L0C 当累加初值 —— 加在累加器的量纲上，
        // 落在反缩放和 conv1 的 relu 之前，顺序正好是 conv + bias -> relu。
        //
        // 不传时 kernel 走另一条：首条 mmad 用 cmatrixInitVal = 1 把 L0C 清零，
        // 不碰 BT。两条路的区别只在累加初值从哪来，别的完全一样。
        this->Input("bias1")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        // [96] int32。和 bias1 走同一条路:经 BT（C2）表进 L0C 当累加初值。于是
        // conv2 的收尾没有任何向量指令 —— 反量化、relu、NCHW 排布全由 fixpipe
        // 随路做掉。
        this->Input("bias2")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        // conv2 出口的 per-channel 反量化表，**可选**。[Cout2] 个 uint64，
        // 每个的低 32 位是那个通道 fp32 系数的位型。
        //
        // 组合 2 和组合 3 都传它，y 为 fp16。InferDataType 用输入 5 的有无选择
        // int8 出口或 fp16 出口。
        //
        // 组合 0 / 1 不传它。全 fp16 通路传了会被 tiling 拒掉（那条的出口定标是
        // fixShiftVal 给的 2 的幂，没有 per-channel 的位置）。
        this->Input("dequant_scale2")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // conv1 per-channel requantization table. Required whenever mid is
        // int8; one uint64 VREQ8 entry per Cout1.
        this->Input("quant_scale1")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // conv2 per-channel requantization table. Required only when y is
        // int8; one uint64 VREQ8 entry per Cout2.
        this->Input("quant_scale2")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // 定点定标 S。每层一个，范围 [0, 58]（A16W16），这里融了两层所以有两个。
        //
        // 语义（已从 CANN 源码确证，不是推测）：累加器里存的是
        //     acc_int32 = 真值 * 2^(58 - S)
        // 出口由 fixpipe 乘回 2^-(58 - S)。DEQF16 模式下 fixpipe 根本不看 deqScalar，
        // 只按 shift 现搭一个指数为 127-(58-S) 的 float ——
        //   dav_m510/kernel_operator_fixpipe_impl.h:77 SetDeqScalarDepOnMode。
        // **所以 S 越大，累加器的定标越小。** 这个方向极易写反，写反了不报任何错，
        // 只是累加器溢出、结果的符号退化成掷硬币（本算子踩过一次）。
        //
        // 取值必须按每层的**部分和**范围标定，不是最终值：L0C 一路累加，中途能到
        // sum|a*b|，比 |最终值| 大得多，而 L0C 溢出后是回绕还是饱和无从确证。
        // golden 的自检会算出该传什么值（本 shape 是 34 / 37）。
        //
        // 注：CANN 的 conv2d_v2 tiling 侧读同名属性（ATTR_FIXED_SHIFT_VALUE_INDEX），
        // 但它的 conv2d_v2_def.cpp 只声明了 8 个属性、并不含 fixed_shift，所以那条
        // 路径在当前版本上跑不通，不能当作可直接复用的先例。
        // **只有 fp16 定点通路用这两个。** int8 通路的缩放走 per-channel scale 输入，
        // 所以这里是 OPTIONAL —— 否则 int8 的调用方要被迫传两个对它毫无意义的值。
        //
        // 缺省 42 不是随手挑的：它是厂商在 5102 上的工作点
        //   matmul/common/cmct/block/block_mmad_pingpong_without_que.h:144
        //       #if __NPU_ARCH__ == 5102
        //           uint8_t shiftValue_{42};
        // 对应 F = 58 - 42 = 16，另有三处独立佐证（见下面的语义说明）。所以对
        // fp16 通路来说这是个**合理缺省**，不是陷阱 —— 漏传会得到厂商的默认工作
        // 点，而不是一个必然错的值。
        this->Attr("fixed_shift1").AttrType(OPTIONAL).Int(42);
        this->Attr("fixed_shift2").AttrType(OPTIONAL).Int(42);
        // 两层各自的 ReLU 开关，默认开。ReLU 由 fixpipe 随路做（reluEn），关掉它
        // 不省也不费一条指令 —— 只是不做钳位。
        //
        // 注意 relu 关掉之后负数会原样出来，而开着时 fixpipe 出的是 **-0**
        // （0x8000）而不是 +0。golden 必须照做，否则逐位比对会在所有负数位置上
        // 报错，而数值上 -0 == +0，极难察觉。
        this->Attr("relu1").AttrType(OPTIONAL).Bool(true);
        this->Attr("relu2").AttrType(OPTIONAL).Bool(true);
        // ---- 卷积超参 ---------------------------------------------------------
        // 形状本身从张量维度读得出来，这三样读不出来：filter 是 FRACTAL_Z，摊平之后
        // 只能反推 kh*kw 的乘积，分不出 kh 和 kw；stride 和 pad 更是完全不在 shape
        // 里。所以它们是属性，和 CANN 自己的 conv2d / conv2d_v2 一致。
        //
        // **缺省值就是这个算子上一版写死的那一套**，所以不传属性的老调用方行为
        // 完全不变：
        //   kernel_size = [kh, kw] 或 [kh1, kw1, kh2, kw2]           缺省 [3, 3]
        //                 长度 2 时两个卷积同一个 kernel 大小；长度 4 时分开给 ——
        //                 1x1 降维接 3x3 是最常见的一种，而且它对这个算子特别
        //                 划算：conv1 的窗口只有一行一列时 band 之间没有 halo。
        //   strides     = [stride1, stride2]    缺省 [1, 2]   两个卷积各一个
        //   pads        = [p1, p2] 或 [padH1, padW1, padH2, padW2]   缺省 [1, 1]
        //                 长度 2 时 H 和 W 同值；非方核（1x3、3x1……）必须用长度 4 的
        //                 那种 —— 1x3 要 padH = 0 而 padW = 1，一个标量表达不了。
        //
        // **追加只能加在末尾。** ACL 是按属性值匹配 .om 的，中间插一个会让所有现存
        // 的 .om 匹配不上，报出来是「算子没找到」（100024），极难定位。
        this->Attr("kernel_size").AttrType(OPTIONAL).ListInt({3, 3});
        this->Attr("strides").AttrType(OPTIONAL).ListInt({1, 2});
        this->Attr("pads").AttrType(OPTIONAL).ListInt({1, 1});
        // A16W8 has a 29-bit fixed-point range, distinct from A16W16's 58.
        // Keeping a separate appended attribute preserves the three existing
        // paths and gives the mixed path a legal default.
        this->Attr("a16w8_shift1").AttrType(OPTIONAL).Int(29);

        this->Output("y")
            .ParamType(REQUIRED)
            // 组合 2 的 y 是 fp16 —— 这是 int8 进 / fp16 出那条，和 x 的 dtype 不同。
            .DataType({ge::DT_FLOAT16, ge::DT_INT8, ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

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

        // mc62 only. 该 kernel 为 AIC_ONLY；Dn2Nz、MMAD 和 Fixpipe 均在 Cube
        // 流水完成。dav-510r2 的相关 MMAD 形态都以 int32 L0C 为目的地。
        this->AICore().AddConfig("mc62", aicoreConfig);
    }
};

OP_ADD(FusedConv2d);
} // namespace ops
