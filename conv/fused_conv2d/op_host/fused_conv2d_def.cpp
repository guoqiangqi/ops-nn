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
// 两条通路，按 dtype 组合选（DataType 列表按**位置**配对：第 0 位一组，第 1 位
// 一组），构建为每个组合各出一个二进制：
//
//   组合 0  全 fp16 定点   x/filter/y fp16   bias fp16    缩放由 fixed_shift 完成
//   组合 1  int8 量化      x/filter/y int8   bias int32   缩放由 quant_scale 完成
//   组合 2  int8 进 fp16 出 x/filter int8、y fp16、bias int32
//                          conv1 出口仍是 int8（REQ8，quant_scale1），conv2 出口
//                          按通道反量化成 fp16（VDEQF16，dequant_scale2）
//
// 输入列表三条都一样（6 个，bias 和 dequant_scale2 可选），只有 dtype 和用到的
// 属性不同。**组合 2 由 dequant_scale2 传没传来选**，不是另加一个属性。
// kernel 侧靠 DTYPE_X 等宏在编译期分派，见 arch35/fused_conv2d_geometry.h。
class FusedConv2d : public OpDef {
public:
    explicit FusedConv2d(const char* name) : OpDef(name)
    {
        // [1, 32, 288, 112] fp16，NCHW 字节序
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        // [1] fp32。q = round_half_even(x * scale_x)，对称量化，无 zero-point。
                // [9, 4, 16, 32] int8 —— [64, 32, 3, 3] 的 FRACTAL_Z
        this->Input("filter1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        // bias1，**可选**。经 BT（C2）表进 L0C 当累加初值 —— 加在累加器的量纲上，
        // 落在反缩放和 conv1 的 relu 之前，顺序正好是 conv + bias -> relu。
        //
        // 不传时 kernel 走另一条：首条 mmad 用 cmatrixInitVal = 1 把 L0C 清零，
        // 不碰 BT。两条路的区别只在累加初值从哪来，别的完全一样。
        this->Input("bias1")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        // [64] uint64，conv1 的 int32 -> int8 逐通道重量化表（VREQ8）
                // [18, 6, 16, 32] int8 —— [96, 64, 3, 3] 的 FRACTAL_Z
        this->Input("filter2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        // [96] int32。和 bias1 走同一条路:经 BT（C2）表进 L0C 当累加初值。于是
        // conv2 的收尾没有任何向量指令 —— 反量化、relu、NCHW 排布全由 fixpipe
        // 随路做掉。
        this->Input("bias2")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        // conv2 出口的 per-channel 反量化表，**可选**。[Cout2] 个 uint64，
        // 每个的低 32 位是那个通道 fp32 系数的位型。
        //
        // **传了它就是「int8 进 / fp16 出」那条通路**，y 变成 fp16 —— 通路由它的
        // 有无来选，而不是再加一个属性。这样选择器就在输入列表里，InferDataType
        // 用 GetOptionalInputDataType(5) 判有没有实例化就够了；而属性列表一个字
        // 都不用动 —— ACL 按属性值匹配 .om，中间插一个会让所有现存 .om 匹配不上，
        // 报出来是「算子没找到」（100024）。
        //
        // 组合 0 / 1 不传它。fp16 通路传了会被 tiling 拒掉（那条的出口定标是
        // fixShiftVal 给的 2 的幂，没有 per-channel 的位置）。
        this->Input("dequant_scale2")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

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
        // **只有 fp16 定点通路用这两个。** int8 通路的缩放走 quant_scale，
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
        // int8 量化通路的**标量**重量化系数（per-tensor）。每层一个。
        //
        //     out_int8 = saturate_int8( round( acc_int32 * quant_scale ) )
        //
        // 只有 int8 通路用它；fp16 定点通路的缩放全由 fixed_shift 完成，fixpipe
        // 在 DEQF16 模式下根本不看 deqScalar。
        //
        // 走属性而不是输入张量：标量不需要 L1 缓冲，也不需要 GM->L1 搬运，int8
        // 通路的输入列表因此和 fp16 通路完全一样。conv2d_v2 两种都支持，由 tiling
        // 的 quantMode 选（conv/common/op_kernel/arch35/conv_instr_impl.h:336）；
        // 逐通道那条要多两张 uint64 的表，等标量这条跑通了再加也不迟。
        //
        // tiling 会把这个 float 打包成 deqScalar 的位型下发，调用方给真实的
        // scale 就行，不用自己拼 uint64。
        // **注意这两个和 fixed_shift 不一样：1.0 是个不安全的缺省。**
        //
        // fixed_shift 的缺省 42 是厂商工作点，漏传只是回到默认档；而量化 scale
        // 没有通用的安全值 —— int8 通路的累加器量级在 1e6~1e7，scale = 1.0 会让
        // 每个点都饱和到 ±127，输出是一片 127。这里给 1.0 只是因为 OpDef 要求
        // OPTIONAL 属性必须有缺省。
        //
        // 调用方必须按自己数据的动态范围标定（harness 的 golden 按 127/峰值 自动
        // 算）。漏传的表征很好认：输出大面积贴在 ±127 上，run 脚本会把饱和比例
        // 单独报出来。
        this->Attr("quant_scale1").AttrType(OPTIONAL).Float(1.0f);
        this->Attr("quant_scale2").AttrType(OPTIONAL).Float(1.0f);
        // ---- 卷积超参 ---------------------------------------------------------
        // 形状本身从张量维度读得出来，这三样读不出来：filter 是 FRACTAL_Z，摊平之后
        // 只能反推 kh*kw 的乘积，分不出 kh 和 kw；stride 和 pad 更是完全不在 shape
        // 里。所以它们是属性，和 CANN 自己的 conv2d / conv2d_v2 一致。
        //
        // 三个都是长度 2 的 list_int，**缺省值就是这个算子上一版写死的那一套**，
        // 所以不传属性的老调用方行为完全不变：
        //   kernel_size = [kh, kw]              缺省 [3, 3]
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

        this->Output("y")
            .ParamType(REQUIRED)
            // 组合 2 的 y 是 fp16 —— 这是 int8 进 / fp16 出那条，和 x 的 dtype 不同。
            .DataType({ge::DT_FLOAT16, ge::DT_INT8, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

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
