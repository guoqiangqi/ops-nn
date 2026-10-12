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
 *   x, filters(DYNAMIC), bias(DYNAMIC), quant(DYNAMIC), y.
 *
 * 三个 list 都「按层」编号：instance i 属于 conv_{i+1}。
 *   filters  N 个实例，每层一张核。当前 N = 2。
 *   bias     popcount(bias_mask) 个实例，只放真的存在的那些，按 conv 顺序。
 *   quant    0 或 N 个实例，instance i 是 conv_{i+1} 出口的 per-channel 定标表。
 *
 * 这样再融一层卷积就只是每个 list 多一个实例 —— 不动 IR、不动 kernel 签名、
 * 不动任何按序号取输入的地方。
 *
 * **kernel 侧一个 DYNAMIC list 是一个形参**，所以入口是 7 个实参：
 *   fused_conv2d(x, filters, bias, quant, y, workspace, tiling)
 * 旧的是 10 个（x, filters, bias1, bias2, dq2, q1, q2, y, ws, tiling）。
 *
 * 两条由本地实测确立、决定了上面设计的事实：
 *   * 0 元素张量表达不了「这一层没有」：atc 的 --input_shape 直接拒，
 *     E10011「Shape values must be positive integers」。
 *   * DYNAMIC list 中间留洞也表达不了：死在 GE 自己的 Verify，
 *     我们的 infershape 不会被调到。
 * 所以「哪一层带 bias」只能由属性（bias_mask）说，不能由张量本身说。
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
        // 两层的 bias 合成**一个 DYNAMIC list**，和 filters 同构。
        // 经 BT（C2）表进 L0C 当累加初值 —— 加在累加器的量纲上，落在反缩放和
        // relu 之前，顺序正好是 conv + bias -> relu。某一层不带 bias 时 kernel
        // 走另一条：首条 mmad 用 cmatrixInitVal = 1 把 L0C 清零，不碰 BT。
        //
        // **list 恒有一层一个实例，instance i 属于 conv_{i+1}；哪些是真的 bias 由
        // bias_mask 属性的第 i 位说。** 没被选中的实例调用方也得给个张量（随便
        // 给，算子不读），这一点不好看，但三条实测结论把别的路都堵死了：
        //
        //   1. **DYNAMIC 输入的实例数不能是 0。** atc 报
        //      Unsupported_Operator(EZ3002)「the quantity of dynamic input[bias]
        //      should be larger than zero」。所以「完全不带 bias」没法用
        //      「list 长度 0」表达 —— 这条直接否掉了「长度 = popcount(mask)」。
        //   2. **0 元素张量不能用来占位。** atc 的 --input_shape 直接拒，
        //      E10011「Shape values must be positive integers」。
        //   3. **DYNAMIC list 中间不能留洞。** 节点输入列表里给空串会死在 GE 自己的
        //      Verify 上，我们的 infershape 根本不会被调到。
        //
        // 恒长也换来一点好处：instance 下标不随「有几个是真的」漂移，kernel 侧
        // 直接按 conv 序号取，不用先数 mask 再算偏移。
        this->Input("bias")
            .ParamType(DYNAMIC)
            .DataType({ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        // 三张 per-channel 定标表合成**一个 DYNAMIC list**，名字就叫 quant。
        // [Cout_i] 个 uint64。
        //
        // **槽位按层，不按用途**：instance i 是 conv_{i+1} 出口的定标表。
        // 那张表到底是「重量化」（VREQ8，int8 出口）还是「反量化」（VDEQF16，
        // fp16 出口）由 dtype 决定，不由槽位决定 —— 所以合并是无损的：
        //
        //   x fp16 + filter fp16 -> y fp16   0 个实例（出口定标走 fixed_shift）
        //   x int8               -> y int8   2 个 = [conv1 的 VREQ8, conv2 的 VREQ8]
        //   x int8               -> y fp16   2 个 = [conv1 的 VREQ8, conv2 的 VDEQF16]
        //   x fp16 + filter int8 -> y fp16   2 个 = [conv1 的 VREQ8, conv2 的 VDEQF16]
        //
        // 注意这和旧 ABI **换了位**：旧的槽序是 dequant_scale2, quant_scale1,
        // quant_scale2，dq2 在 q1 **前面**。新约定下 conv1 的表恒在槽 0。
        //
        // **list 恒有一层一个实例**，和 bias 同理（DYNAMIC 实例数不能为 0）。
        // 全 fp16 通路一张表都不读，但仍然要给两个占位张量 —— 算子一次都不会去
        // 解它们的地址（kernel 入口那里是 if constexpr，编译期就剪掉了）。
        //
        // 合并之后 y 的 dtype 不能再靠「dq2 传没传」推断了 —— 上面第 2、3 行
        // 的输入侧完全同形（x 都 int8、都 2 个 uint64 实例、形状也相同），
        // 判别信息消失。**这就是 out_dtype 属性存在的理由。**
        // 通路本身则改由 dtype 组合判定（四条两两可分，正是 binary.json 的分法）。
        this->Input("quant")
            .ParamType(DYNAMIC)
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
        // **只有 fp16 定点通路用它。** int8 通路的缩放走 per-channel 定标表，
        // 所以这里**保持 OPTIONAL** —— 否则 int8 的调用方要被迫传两个对它毫无
        // 意义的值。判据是「缺省值对一个不知道这个属性存在的调用方是不是对的」：
        // 这里是对的（4 条通路里 3 条根本不读它，剩下那条的缺省就是厂商工作点），
        // 而 kernel_size/strides/pads/out_dtype/bias_mask 不是，所以那五个改成了
        // REQUIRED。
        //
        // 缺省 42 不是随手挑的：它是厂商在 5102 上的工作点
        //   matmul/common/cmct/block/block_mmad_pingpong_without_que.h:144
        //       #if __NPU_ARCH__ == 5102
        //           uint8_t shiftValue_{42};
        // 对应 F = 58 - 42 = 16，另有三处独立佐证（见下面的语义说明）。所以对
        // fp16 通路来说这是个**合理缺省**，不是陷阱 —— 漏传会得到厂商的默认工作
        // 点，而不是一个必然错的值。
        // **每层一个，收成一个 ListInt。** 再融一层卷积只是多一项，不动 IR。
        //
        // 长度必须正好等于层数。**短列表不会被补成缺省** —— 那样调用方给的值会被
        // 悄悄丢掉，而 fixed_shift 写错一个值不报任何错，只是累加器溢出、结果的
        // 符号退化成掷硬币（这个算子踩过一次）。pads 容忍短形式是因为它的短形式
        // 有明确语义（H 和 W 同值），这里没有。
        this->Attr("fixed_shift").AttrType(OPTIONAL).ListInt({42, 42});
        // 两层各自的 ReLU 开关，默认开。ReLU 由 fixpipe 随路做（reluEn），关掉它
        // 不省也不费一条指令 —— 只是不做钳位。
        //
        // 注意 relu 关掉之后负数会原样出来，而开着时 fixpipe 出的是 **-0**
        // （0x8000）而不是 +0。golden 必须照做，否则逐位比对会在所有负数位置上
        // 报错，而数值上 -0 == +0，极难察觉。
        // 每层一个，0 = 关、非 0 = 开。缺省全开。
        //
        // **保持 OPTIONAL，但这是三个 OPTIONAL 里最靠边的一个。** 理由：这个算子
        // 本身就是 conv+relu 的融合，不知道这个属性存在的调用方几乎必然就是要
        // relu。代价是「想关 relu 却漏传」会静默多做一次钳位 —— 如果以后觉得这个
        // 代价不划算，它就该跟着改 REQUIRED。
        //
        // **只能是 ListInt，不能是 ListBool。** OpDef 里 ListBool 声明得出来
        // （op_def.h:340），但 tiling 侧**读不到** —— gert::RuntimeAttrs 只有
        // GetListInt / GetListFloat / GetBool，没有 GetListBool（runtime_attrs.h
        // 全文只有一处 Bool，就是标量那个）。GetListBool 只存在于 AICPU 的属性
        // API 里，和 AI Core 算子的 tiling 不是一条路。顺带 ONNX 也只有 INTS、
        // 没有 BOOLS，所以用 ListInt 连 harness 和插件的转换都省了。
        //
        // 长度同样必须正好等于层数，理由见上面 fixed_shift ——
        // relu 多做一次只表现为数值不对，不会报错。
        this->Attr("relu").AttrType(OPTIONAL).ListInt({1, 1});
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
        //
        // **这三个是 REQUIRED。** 它们的「缺省值」只是这个算子上一版写死的那一套，
        // 对任何别的形状都是错的 —— 漏传不会报错，而是静默编出一个几何全错的 om，
        // 只在板上表现为数值不对。原来留 OPTIONAL 的理由是「老调用方不用改」，
        // 而三个 DYNAMIC list + 属性表重排已经把兼容性彻底打断，不存在老调用方了。
        //
        // 先例：CANN 自己的 conv2d / conv2d_v2 / quant_conv2d 的 strides 和 pads
        // 都是 REQUIRED；deformable_conv2d（和本算子一样把权重声明成 ND，所以也
        // 需要 kernel_size）的 kernel_size / stride / padding 三个也都是 REQUIRED。
        this->Attr("kernel_size").AttrType(REQUIRED).ListInt();
        this->Attr("strides").AttrType(REQUIRED).ListInt();
        this->Attr("pads").AttrType(REQUIRED).ListInt();
        // A16W8 has a 29-bit fixed-point range, distinct from A16W16's 58.
        // Keeping a separate appended attribute preserves the three existing
        // paths and gives the mixed path a legal default.
        this->Attr("a16w8_shift1").AttrType(OPTIONAL).Int(29);
        // ---- 以下两个是 bias/quant 合并成 DYNAMIC list 之后新增的 -------------
        // **它们是追加的，不是插入的**：上面那条「追加只能加在末尾」对它们同样
        // 适用，往中间塞会让所有现存 .om 匹配不上。
        //
        // y 的 dtype。值就是 ge::DataType（DT_FLOAT16 = 1，DT_INT8 = 2）。
        //
        // 以前这件事是**推断**出来的：dq2 传了就 fp16 出、没传就 int8 出。三张
        // 定标表并进 quant 之后那个判别没了（见上面 quant 的注释），所以改成显式
        // 声明。这其实也更结实 —— 「输出 dtype 由某个输入传没传决定」本身很脆，
        // 原来那段注释自己就在警告下标容易弄错。
        //
        // 缺省 DT_FLOAT16：不传属性时按 fp16 出口走，对全 fp16 通路（最常见的
        // 缺省调用方）是对的。
        // **REQUIRED。** 漏传时按 fp16 出口走，而「x int8 + y fp16」**恰好是合法的
        // s8f16 通路** —— 想要 int8 出口的调用方会静默拿到一个 fp16 出口的 om，
        // 整条通路都换了（conv2 出口从 VREQ8 变成 VDEQF16），om 本身编得过去。
        this->Attr("out_dtype").AttrType(REQUIRED).Int();
        // 哪些层带 bias。bit i = conv_{i+1} 带 bias。
        //   0b00 = 都不带   0b01 = 只有 conv1   0b10 = 只有 conv2   0b11 = 都带
        //
        // bias list 的长度必须恒等于 popcount(bias_mask)，实例按 conv 顺序排。
        // **这条一致性由 tiling 做死校验**，不一致当场拒 —— 否则 list 里的实例会
        // 被安到错误的层上，结果是错数而不是报错。
        //
        // **REQUIRED。** 漏传时按 0b11 走，等于说「两层都有 bias」。而 bias list
        // 恒长、调用方必须传两个张量，那两个占位张量的长度恰好就是 cout1/cout2
        // （形状校验因此也过得去）—— 于是不想要 bias 的调用方会**静默多加一次
        // bias**。这类「不报错、只是数值不对」是最难查的。
        this->Attr("bias_mask").AttrType(REQUIRED).Int();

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
