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
 *   x, filters(DYNAMIC), bias(DYNAMIC), scale(DYNAMIC), relu_weight(DYNAMIC), y.
 *
 * **四个 list 都恒长，每层一个实例，instance i 属于 conv_{i+1}。**
 *   filters      每层一张核。
 *   bias         每层一个；哪些是真的由 bias_mask 属性的第 i 个 entry 说。
 *   scale        每层一张出口 per-channel 定标表；这条通路读不读由 dtype 组合说。
 *   relu_weight  每层一张 ReLU 斜率表；读不读由 relu 属性的模式说（今天恒不读）。
 *
 * 这样再融一层卷积就只是每个 list 多一个实例 —— 不动 IR、不动 kernel 签名、
 * 不动任何按序号取输入的地方。
 *
 * 原型按 ExtendConv2d（conv/extend_conv2d）重排和扩充。它是「一个卷积 + 两条
 * fixpipe 分支」，我们是「两个串联卷积 + 一个输出」，所以**它的 0/1 编的是输出
 * 分支，我们的 instance 0/1 编的是卷积层** —— 索引轴含义不同，别照它的直觉读。
 * 合并 quant/dequant 成一个 scale 槽位正是照它来的：它的 scale0/scale1 一个槽
 * 同时充当量化 / 反量化 / 加权参数。
 *
 * **kernel 侧一个 DYNAMIC list 是一个形参**，所以入口是 8 个实参：
 *   fused_conv2d(x, filters, bias, scale, relu_weight, y, workspace, tiling)
 * 上一版是 7 个（没有 relu_weight），再上一版是 10 个
 * （x, filters, bias1, bias2, dq2, q1, q2, y, ws, tiling）。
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
//                          conv1 出口仍是 int8（VREQ8，scale[0]），conv2 出口
//                          按通道反量化成 fp16（VDEQF16，scale[1]）
//   组合 3  A16W8 混合     x fp16、两张 filter int8、mid int8、y fp16、bias int32
//                          conv1 由 scale[0] 逐通道 VREQ8，conv2 由
//                          scale[1] 逐通道 VDEQF16
//
// **通路由 dtype 组合判定**（四条两两可分，正是 binary.json 的分法），不再由
// 「哪几张表传了」判定 —— 四个 list 恒长，那个判别信息已经不存在了。
// scale[1] 落到重量化还是反量化由出口 dtype 决定；组合 0 两张表一张都不读。
// Host tiling 强制这些条件。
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
        // 每层的出口 per-channel 定标表，合成**一个 DYNAMIC list**。
        // [Cout_i] 个 uint64。
        //
        // **名字按房间惯例叫 scale**，不叫 quant：全仓 13 个算子的量化定标输入都
        // 叫 scale（5 个 conv 里 4 个），而叫 quant 的只有这个算子自己。
        // ExtendConv2d 的 scale0/scale1 是直接先例，它那一个槽同样同时充当
        // 「量化 / 反量化 / 加权」参数（extend_conv2d_proto.h:33 原话就是
        // Quantization/dequantization/weighting parameter）。
        //
        // **槽位按层，不按用途**：instance i 是 conv_{i+1} 出口的定标表。
        // 那张表到底是「重量化」（VREQ8，int8 出口）还是「反量化」（VDEQF16，
        // fp16 出口）由 dtype 决定，不由槽位决定 —— 所以合并是无损的：
        //
        //   x fp16 + filter fp16 -> y fp16   两张都不读（出口定标走 fixed_shift）
        //   x int8               -> y int8   [conv1 的 VREQ8, conv2 的 VREQ8]
        //   x int8               -> y fp16   [conv1 的 VREQ8, conv2 的 VDEQF16]
        //   x fp16 + filter int8 -> y fp16   [conv1 的 VREQ8, conv2 的 VDEQF16]
        //
        // 注意这和更早的 ABI **换了位**：那时的槽序是 dequant_scale2,
        // quant_scale1, quant_scale2，dq2 在 q1 **前面**。新约定下 conv1 的表
        // 恒在 instance 0。
        //
        // **list 恒有一层一个实例**，和 bias 同理（DYNAMIC 实例数不能为 0）。
        // 全 fp16 通路一张表都不读，但仍然要给两个占位张量 —— 算子一次都不会去
        // 解它们的地址（kernel 入口那里是 if constexpr，编译期就剪掉了）。
        //
        // 合并之后 y 的 dtype 不能再靠「dq2 传没传」推断了 —— 上面第 2、3 行
        // 的输入侧完全同形（x 都 int8、都 2 个 uint64 实例、形状也相同），
        // 判别信息消失。**这就是 dtype 属性必须是显式 REQUIRED 的理由。**
        this->Input("scale")
            .ParamType(DYNAMIC)
            .DataType({ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // 每层的 ReLU 斜率表（leaky-relu / PReLU 的 alpha）。[Cout_i] 个 float32，
        // 或长度 1 的标量斜率。**声明了，但 tiling 今天不会读它** —— 门控在
        // relu 属性上：模式 2（SCALAR_RELU）和 3（VECTOR_RELU）一律被拒。
        //
        // 硬件是支持的，而且**只有 MC62 支持**：FixpipeParamsArch3510 带
        // preReluMode + reluScalar + vectorRelu（kernel_struct_fixpipe.h:201-204），
        // dav_m510 在**两条**我们都用到的通路上都实现了 ——
        // L0C->L1（conv1 的融合点，dav_m510:754-776）和 L0C->GM（conv2 的出口，
        // dav_m510:919-942）。SCALAR_RELU 走 set_relu_alpha SPR，VECTOR_RELU 把
        // 一张 float32 的逐通道表从 L1 搬进 FB。相比之下 dav_3510（ascend950/350，
        // 也就是 ExtendConv2d 自己声明的目标）里 preReluMode 出现 0 次 ——
        // **这套更丰富的后处理面在 ExtendConv2d 自己的硬件上反而落不了地。**
        //
        // 真要落地时有三件事已经查清，记在这里省得再查一遍：
        //   1. reluEn 必须同时置 false —— dav_m510:620-623 断言
        //      !(params.reluEn == true)，而它的**报错文案写反了**（写的是
        //      "must be true"）。照文案改会得到相反的结果。
        //   2. quantPre 不能是 NoQuant（dav_m510:615-618）。我们恒量化，已满足。
        //   3. VECTOR_RELU 会强制 n 方向的 fixpipe tiling 每轮 <= 1024 通道
        //      （GenFixpipeTiling，dav_m510:128-147），而本算子的包装层目前依赖
        //      它从不切分（tensorutils.h:678）—— 这会动到 L0C 的 slot/credit 方案。
        //      这是个真功能，不是改个原型就完事。
        //
        // dtype 是 DT_FLOAT，和 ExtendConv2d 的 relu_weight0/1 以及硬件表里的
        // 逐通道表 dtype 逐字一致。
        this->Input("relu_weight")
            .ParamType(DYNAMIC)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // =====================================================================
        // 属性表。**顺序就是属性下标**，中间不能留空（属性按位置取）。
        //
        // 这一版按 ExtendConv2d 的原型重排和扩充（conv/extend_conv2d）。两点得先
        // 说清，否则很容易照 ExtendConv2d 的直觉读错：
        //
        //   * ExtendConv2d 的 scale0/scale1、dtype0/dtype1 编的是**两个输出分支**
        //     （一个卷积、两条 fixpipe）；我们四个 DYNAMIC list 的 instance i 编的
        //     是**第 i+1 层卷积**（两个串联的卷积、一个输出）。索引轴含义不同。
        //   * ExtendConv2d 不需要 kernel_size，因为它的 filter 声明了语义 format，
        //     kh/kw 是从 format 名字里找 'H'/'W' 反推的（conv_base.cpp:220-226）。
        //     我们的 filter 是 FORMAT_ND，那套机器返回 IDX_LIST_END_IDX ——
        //     所以 kernel_size 必须显式给。这条比上一版写的理由更硬。
        //
        // **必填 / 可选的判据：缺省值对一个不知道这个属性存在的调用方是不是对的。**
        // 必填的那五个，缺省值都是任意的，漏传不报错、而是静默编出一个几何或通路
        // 全错的 om，只在板上表现为数值不对。
        //
        // 下标 8..14 是从 ExtendConv2d 继承的标准卷积属性面，**声明了但先不支持**：
        // tiling 侧逐个拒非缺省值。这么做是为了让原型把「不支持空洞卷积 / 不支持
        // 分组卷积」这些事**说出来**，而不是让调用方传了没反应。先例就是
        // ExtendConv2d 自己：它有四个属性文档上写着「Must be false」，拦在一个
        // 三行的 CheckExtendConv2DUnsupportCase 里（conv_forward_infershape.cpp:1095）。
        // =====================================================================

        // y 的 dtype。值就是 ge::DataType（DT_FLOAT16 = 1，DT_INT8 = 2）。
        //
        // **房间惯例的名字是 dtype**（21 个算子这么叫，含两个 quant_conv 兄弟），
        // 不是 out_dtype；那两个兄弟还都把它排在属性表第一位，这里照做。
        //
        // 为什么必须显式声明：三张定标表并进 scale 之后，「y 是 fp16 还是 int8」
        // 的判别信息消失了 —— int8 通路和 s8f16 通路的输入侧完全同形（x 都 int8、
        // scale 都两个 uint64 实例、形状也相同）。以前靠「dq2 传没传」推断，
        // 合并之后推不出来。
        //
        // **REQUIRED。** 漏传按 fp16 出口走，而「x int8 + y fp16」恰好是合法的
        // s8f16 通路 —— 想要 int8 出口的调用方会静默拿到一个 fp16 出口的 om，
        // conv2 的出口从 VREQ8 变成了 VDEQF16，而 om 本身编得过去。
        this->Attr("dtype").AttrType(REQUIRED).Int();
        // ---- 卷积超参 ---------------------------------------------------------
        // 形状本身从张量维度读得出来，这三样读不出来：filter 是 FRACTAL_Z，摊平
        // 之后只能反推 kh*kw 的乘积，分不出 kh 和 kw；stride 和 pad 更是完全不在
        // shape 里。所以它们是属性，和 CANN 自己的 conv2d / conv2d_v2 一致。
        //
        //   kernel_size = [kh, kw] 或 [kh1, kw1, kh2, kw2]
        //                 长度 2 时两层同一个 kernel 大小；长度 4 时分开给 ——
        //                 1x1 降维接 3x3 是最常见的一种，而且它对这个算子特别
        //                 划算：conv1 的窗口只有一行一列时 band 之间没有 halo。
        //   strides     = [stride1, stride2]        两层各一个
        //   pads        = [p1, p2] 或 [padH1, padW1, padH2, padW2]
        //                 长度 2 时 H 和 W 同值；非方核（1x3、3x1……）必须用长度 4
        //                 的那种 —— 1x3 要 padH = 0 而 padW = 1，一个标量表达不了。
        //
        // **三个都是 REQUIRED。** 它们的「缺省值」只是这个算子上一版写死的那一套
        // （3x3、stride 1/2、pad 1/1），对任何别的形状都是错的。
        // 先例：conv2d / conv2d_v2 / quant_conv2d 的 strides 和 pads 都是 REQUIRED。
        this->Attr("kernel_size").AttrType(REQUIRED).ListInt();
        this->Attr("strides").AttrType(REQUIRED).ListInt();
        this->Attr("pads").AttrType(REQUIRED).ListInt();
        // 哪些层带 bias。**每层一个布尔**，entry i = conv_{i+1} 带 bias。
        //
        // bias list 恒长（每层一个实例），所以「这一层没有 bias」只能由属性说，
        // 不能由张量本身说 —— 三条实测结论见上面 bias 输入处的注释。
        //
        // **类型是 ListBool，这是房间惯例**：norm 里四个算子用 output_mask
        // （ListBool，一位一个被门控的端口）表达同一件事，例如
        // norm/batch_norm_grad/op_host/batch_norm_grad_def.cpp:136。
        // 上一版用 Int 位掩码，是因为我误判了「tiling 读不到 ListBool」——
        // 读得到，走的不是 GetListBool 而是
        //     attrs->GetAttrPointer<gert::ContinuousVector>(idx)
        //     static_cast<const bool*>(v->GetData())
        // （batch_norm_grad_tiling_infer_base.cpp:362，layer_norm_grad_v3 同）。
        // 改过来之后不用再做位运算，再融一层也只是多一个 entry。
        //
        // **REQUIRED。** 漏传按「两层都有」走，而 bias list 恒长、调用方必须传两个
        // 张量，那两个占位张量的长度恰好就是 cout1/cout2（形状校验因此也过得去）
        // —— 于是不想要 bias 的调用方会**静默多加一次 bias**。
        this->Attr("bias_mask").AttrType(REQUIRED).ListBool();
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
        // **只有 fp16 定点通路用它**，int8 通路的缩放走 per-channel 定标表，所以
        // 保持 OPTIONAL —— 否则 int8 的调用方要被迫传两个对它毫无意义的值。
        // 缺省 42 不是随手挑的：它是厂商在 5102 上的工作点
        //   matmul/common/cmct/block/block_mmad_pingpong_without_que.h:144
        //       #if __NPU_ARCH__ == 5102
        //           uint8_t shiftValue_{42};
        // 对应 F = 58 - 42 = 16。所以对 fp16 通路来说这是个**合理缺省**。
        //
        // 顺带：ExtendConv2d 自己也带一个 fixed_shift_value 的 PrivateAttr
        // （isCubeVectorFuse 门控），所以这个属性在房间里有直接先例。
        //
        // **长度必须正好等于层数，短列表不会被补成缺省** —— 那样调用方给的值会被
        // 悄悄丢掉，而 fixed_shift 写错一个值不报任何错。pads 容忍短形式是因为
        // 它的短形式有明确语义（H 和 W 同值），这里没有。
        this->Attr("fixed_shift").AttrType(OPTIONAL).ListInt({42, 42});
        // 每层的 ReLU 模式。**值就是硬件的 ReluMode 枚举**
        //   cann-9.2.0/.../utils/kernel_utils_mode.h:54
        //   enum class ReluMode { NO_RELU = 0, NORMAL_RELU = 1, SCALAR_RELU = 2,
        //                         VECTOR_RELU = 3 };
        //
        // 为什么是「模式」而不是「开关」：斜率张量（relu_weight）一旦进了原型，
        // 「这层有没有斜率、是标量还是逐通道」就得有地方说。ExtendConv2d 用
        // 「enable_relu 布尔 + 斜率张量在不在 + 斜率长度」三者合起来编码
        // （conv2d_v2_base_tiling_check_attrs.cpp:382-404：absent -> NORMAL、
        // len 1 -> SCALAR、len > 1 -> VECTOR）。但我们的 relu_weight 是 DYNAMIC
        // list、恒长，**表达不了「不在」**，所以那套编码在这里不成立。
        //
        // 直接让这个属性带模式，就一个属性说完，而且和硬件枚举逐值对应 ——
        // 比「再加一个 relu_weight_mask」少一个属性，也不会出现两个属性互相矛盾
        // 的状态（relu=false 而 mask=true 该怎么办？）。
        //
        // **今天 tiling 只放过 0 和 1，2/3 一律拒**（斜率还没在 kernel 里落地）。
        // 这和下面 8..14 那批是同一种「声明了先不支持」的姿态。
        //
        // 缺省 {1, 1} = 两层都做普通 relu，和上一版的行为完全一致。
        // 注意 relu 开着时 fixpipe 出的是 **-0**（0x8000）而不是 +0，golden 必须
        // 照做，否则逐位比对会在所有负数位置上报错，而数值上 -0 == +0，极难察觉。
        //
        // 长度同样必须正好等于层数，理由见上面 fixed_shift。
        this->Attr("relu").AttrType(OPTIONAL).ListInt({1, 1});
        // A16W8 的 conv1 Cube shift，范围 [0, 29]，和 fixed_shift 的 58 位不是
        // 一回事。**只有混合通路读它。**
        //
        // 上一版叫 a16w8_shift1，是最后一个名字里还带层号的属性 —— 去掉层号，
        // 因为它和 fixed_shift 一样是「每层一个」的东西，真要融第三层时该收成
        // 列表而不是再加一个带数字的名字。目前只有 conv1 的 A16W8 通路用，
        // 所以先保持标量。
        this->Attr("a16w8_shift").AttrType(OPTIONAL).Int(29);
        // ---- 以下七个从 ExtendConv2d 继承，声明了但先不支持 -------------------
        // tiling 侧逐个拒非缺省值并给明确报错，**不是静默忽略**：忽略会让调用方
        // 以为自己开了空洞卷积/分组卷积，而算子按 1 算。
        //
        // 名字、类型、缺省值都和 ExtendConv2d 逐字对齐
        // （conv/extend_conv2d/op_host/extend_conv2d_def.cpp:228-241），这样以后
        // 真要支持时不用再改一遍原型，调用方的图也不用改。
        //
        // 注意 ExtendConv2d 的 enable_hf32 在 CANN 当前版本上是**坏的**：
        // EXTENDCONV_ATTR_ENABLE_HF32_INDEX = 8 声明了零引用，唯一调用点无条件传
        // Conv2DV2 的 index 7（conv2d_v2_base_tiling.cpp:377），而对 ExtendConv2D
        // 来说 7 是 pad_mode、一个 String，被 GetBool 读。只因为
        // GetConvParasHf32Mode 在非全 fp32 时提前返回才没炸。我们这边属性下标是
        // 一张 constexpr 表、没有第二张平行表，不会复现这个腐烂。
        this->Attr("dilations").AttrType(OPTIONAL).ListInt({1, 1, 1, 1});
        this->Attr("groups").AttrType(OPTIONAL).Int(1);
        this->Attr("data_format").AttrType(OPTIONAL).String("NCHW");
        this->Attr("offset_x").AttrType(OPTIONAL).Int(0);
        this->Attr("round_mode").AttrType(OPTIONAL).String("rint");
        this->Attr("pad_mode").AttrType(OPTIONAL).String("SPECIFIC");
        this->Attr("enable_hf32").AttrType(OPTIONAL).Bool(false);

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
