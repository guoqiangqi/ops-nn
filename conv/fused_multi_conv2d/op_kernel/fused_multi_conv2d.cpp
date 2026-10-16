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
 * \file fused_multi_conv2d.cpp
 * \brief entry point for the fused conv1+conv2 operator -- MC62 (5102)
 *
 * ABI（op_host/fused_multi_conv2d_def.cpp 是同一份声明）：
 *
 *   x            [N, Ci, Hi, Wi]                   fp16 或 int8，NCHW 字节序
 *   filters      DYNAMIC，每层一张核                 FRACTAL_Z 字节序
 *       [0]  [Ci/WC0*kh1*kw1,   Cout1/16, 16, WC0]   = [Cout1, Ci,    kh1, kw1]
 *       [1]  [Cout1/WC0*kh2*kw2, Cout2/16, 16, WC0]  = [Cout2, Cout1, kh2, kw2]
 *   bias         DYNAMIC，每层一个                   fp16 通路 fp16 / int8 通路 int32
 *       [0]  [Cout1]   是不是真的 bias 由 bias_mask 的 entry 0 说
 *       [1]  [Cout2]   entry 1
 *   scale        DYNAMIC，每层一张出口定标表          uint64（低 32 位是 fp32 系数的位型）
 *       [0]  [Cout1]   conv1 出口（VREQ8）
 *       [1]  [Cout2]   conv2 出口；int8 出口是 VREQ8、fp16 出口是 VDEQF16
 *   relu_weight  DYNAMIC，每层一张 ReLU 斜率表        float32
 *       **恒不被读**：host 侧把 relu 属性的模式 2/3 一律拒了，见下面入口处的说明
 *   y            [N, Cout2, Ho2, Wo2]               NCHW 字节序，dtype 由 dtype 属性说
 *
 * 四个 list 都恒长（每层一个实例），没被选中的实例是调用方给的占位张量 ——
 * **DYNAMIC 输入的实例数不能是 0**（atc 报 EZ3002），所以「这一层没有」只能
 * 由属性说，不能由 list 短一截说。
 *
 * WC0 = 32 / sizeof(filter element)。A16W8 的 x C0=16，而 int8 filter/mid 的 C0=32。
 *
 * 形状是**运行期**的，但**几何是 host 算好的**：tiling 里存的就是
 * FusedMultiConv2dShape::FlatGeom 的每一个字段，这个入口原样抄过来，kernel 直接用。
 * 算几何的地方仍然只有共用头的 DeriveWithHb() 一处（host 侧的 tiling 调它），
 * kernel 连重算的机会都没有 —— 上一版 kernel 也跑一遍 DeriveWithHb()，功能等价，
 * 但那五百多个整数除法把 scalar 时间从 3.8us 抬到了 18.9us。
 *
 * 纯 cube：整个算子一条向量指令都没有 —— NCHW->NC1HWC0 由 MTE2 的 Dn2Nz 做，
 * 两次量化和两次 relu 由 fixpipe 随路做。所以核类型是 AIC_ONLY。
 */

#define K_MAX_SHAPE_DIM 0

#include "arch35/fused_multi_conv2d_impl.h"

using namespace AscendC;

// 纯 cube。上一版被迫用 AICORE 是因为要做片上量化：AIC_ONLY 下框架按「只有 cube、
// 没有 UB」给资源，TPipe::InitBuffer 拿不到真实 UB，所有 GM->UB 搬运静默落空、
// 第一条向量指令 SIGSEGV。现在没有 UB 需求，那条约束不存在了。
// 注意 UT 侧要跟着用 SetKernelMode(AIC_MODE)。
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);

// TensorList 的 GM 布局：首个 uint64 是**到地址表的字节偏移**，>>3 换成 uint64
// 为单位，表里每个实例一个基址。公式照抄仓里现成的 DYNAMIC 算子，SIMT 和
// 非 SIMT 两个版本逐字相同：
//   foreach/foreach_cosh/op_kernel/arch35/foreach_cosh_simt.h:39-45
//   foreach/foreach_utils/op_kernel/foreach_int_to_float_unary.h:208-214
// 纯标量读，不占 UB，所以 AIC_ONLY 下也成立。
//
// **不要写成 list[i]。** 地址表不在块首，中间有描述符头；少了这一层间接会读到
// 描述符当地址用，解引用到任意地址。
__aicore__ inline GM_ADDR TensorListAt(GM_ADDR list, uint32_t i)
{
    if (list == nullptr) {
        return nullptr;
    }
    __gm__ uint64_t* desc = reinterpret_cast<__gm__ uint64_t*>(list);
    __gm__ uint64_t* ptrs = desc + (*desc >> 3);
    return reinterpret_cast<GM_ADDR>(ptrs[i]);
}

// **一个 DYNAMIC list 在 kernel 侧是一个形参，不是摊平成 N 个指针。** 四个 list
// （filters / bias / scale / relu_weight）因此只占 4 个形参，入口是 8 个实参。
// 上一版是 7 个（没有 relu_weight），再上一版是 10 个：
//   (x, filters, bias1, bias2, dq2, q1, q2, y, ws, tiling)
// 「一个 list 一个形参」这件事不是推测，是 opc 生成的 wrapper 直接给出的
// （当时的报错逐字如此）：
//   note: candidate function not viable: requires 11 arguments, but 10 were provided
//
// **relu_weight 现在恒不被读。** 它在原型里声明了（照 ExtendConv2d 的
// relu_weight0/1），但 host 侧 tiling 把 relu 属性的模式 2/3（SCALAR_RELU /
// VECTOR_RELU）一律拒掉了，所以走到这里时它永远是占位张量。形参必须在 ——
// IR 声明了输入就有形参位，少一个会和 opc 的 wrapper 对不上。
extern "C" __global__ __aicore__ void fused_multi_conv2d(GM_ADDR x, GM_ADDR filters, GM_ADDR bias,
                                                   GM_ADDR scale, GM_ADDR relu_weight, GM_ADDR y,
                                                   GM_ADDR workspace, GM_ADDR tiling)
{
    // relu_weight 还没落地（见上面）。显式忽略，省掉 unused-parameter 告警。
    (void)relu_weight;
    if (workspace == nullptr) {
        return;
    }
    SetSysWorkspace(workspace);

    GM_ADDR filter1 = TensorListAt(filters, 0);
    GM_ADDR filter2 = TensorListAt(filters, 1);

    GET_TILING_DATA(tilingData, tiling);

    // ---- bias：instance i 属于 conv_{i+1}，恒长 -------------------------------
    // 四个 list 的实例数恒为层数，所以 instance 0/1 一定存在、下标不随
    // 「有几个是真的」漂移。为什么恒长：**DYNAMIC 输入的实例数不能是 0**
    // （atc 报 EZ3002 the quantity of dynamic input should be larger than zero），
    // 所以「这一层没有 bias」只能靠属性说，不能靠 list 短一截。
    //
    // **不需要下发 bias_mask。** host 已经把 mask 的两位解成 hasBias1/hasBias2
    // 放进 tilingData 了，少下发一个字段也少一处两边可能不一致的地方。
    // 没被选中的那个实例在图里仍然存在（调用方给的占位张量），这里不去读它。
    GM_ADDR bias1 = (tilingData.hasBias1 != 0) ? TensorListAt(bias, 0) : nullptr;
    GM_ADDR bias2 = (tilingData.hasBias2 != 0) ? TensorListAt(bias, 1) : nullptr;

    // ---- scale：槽位**按层** ---------------------------------------------------
    // instance 0 是 conv1 出口的定标表、instance 1 是 conv2 出口的。conv2 那张落到
    // quant_scale2（VREQ8，int8 出口）还是 dequant_scale2（VDEQF16，fp16 出口）由
    // **编译期**的 dtype 组合决定 —— DefaultCfg 就是按 binary.json 的 DTYPE_* 实例
    // 化的，所以这里是 if constexpr，运行期没有分支。
    //
    // NEEDS_Q1_TABLE = !MID_IS_FP16。全 fp16 通路的 mid 是 fp16、不读任何定标表 ——
    // 它的 scale list 里那两个实例是调用方给的占位张量（恒长要求必须给），
    // 这里连地址表都不去解。
    GM_ADDR dequant_scale2 = nullptr;
    GM_ADDR quant_scale1 = nullptr;
    GM_ADDR quant_scale2 = nullptr;
    if constexpr (FusedMultiConv2d::DefaultCfg::NEEDS_Q1_TABLE) {
        quant_scale1 = TensorListAt(scale, 0);
        if constexpr (FusedMultiConv2d::DefaultCfg::NEEDS_DEQ_TABLE) {
            dequant_scale2 = TensorListAt(scale, 1);
        } else {
            quant_scale2 = TensorListAt(scale, 1);
        }
    }

    FusedMultiConv2d::KernelArgs a;
    // 几何逐字段抄进来。清单在共用头的 FC2D_FLAT_FIELDS 里 —— tiling 那边下发用的
    // 是同一张清单，所以这里不可能少读一个字段，也不可能把两个字段读串。
#define FC2D_GET_FIELD(member, name) a.g.member = (int)tilingData.name;
    FC2D_FLAT_FIELDS(FC2D_GET_FIELD)
#undef FC2D_GET_FIELD

    a.fixedShift1 = (uint8_t)tilingData.fixedShift1;
    a.fixedShift2 = (uint8_t)tilingData.fixedShift2;
    a.hasBias1 = tilingData.hasBias1 != 0;
    a.hasBias2 = tilingData.hasBias2 != 0;
    a.relu1 = tilingData.relu1 != 0;
    a.relu2 = tilingData.relu2 != 0;
    // DefaultCfg 按 binary.json 的 DTYPE_X / DTYPE_FILTER1 / DTYPE_FILTER2 / DTYPE_Y 实例化。
    FusedMultiConv2d::FusedMultiConv2dKernel<FusedMultiConv2d::DefaultCfg>(
        x, filter1, bias1, filter2, bias2, dequant_scale2, quant_scale1, quant_scale2, y, a);
}
