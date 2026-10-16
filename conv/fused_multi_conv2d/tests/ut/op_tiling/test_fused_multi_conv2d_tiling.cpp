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
 * \file test_fused_multi_conv2d_tiling.cpp
 * \brief host tiling UT for FusedMultiConv2d -- MC62 (5102)
 *
 * WHY THIS FILE EXISTS AT ALL.
 * 完整性检查用的是
 *     build.sh -u --ophost --ops=fused_multi_conv2d --soc=mc62 --ut_mode=fast
 * 而在这个目录存在之前，那条命令报的是
 *     [100%] Built target nn_op_host_ut
 * 却**什么都没编**：op-host 的 UT 模块由 add_modules_ut_sources 从
 * tests/ut/op_tiling 目录收源码，fused_multi_conv2d 一个都没有，于是 tiling 源码从来没
 * 进过任何编译目标，那条绿色是空的。
 *
 * WHAT IT CHECKS.
 *  1. **47 个泛化 shape，两条 dtype 通路，都必须被接受**，而且 tiling 发下去的
 *     hb / chunkTotal / blockDim 必须和共用头的 PickHb() 算出来的一模一样。
 *     形状是运行期的之后，这一条就是「host 和 kernel 只有一份几何」的 host 那半。
 *  2. **它必须拒绝它服务不了的东西。** tiling 是「调用方给了错形状」和「kernel
 *     越界读」之间唯一的一道门，所以拒绝那半是承重的。包括部件：这个算子只在
 *     MC62 上跑，rejects_non_5102_platform 钉住「除了 __NPU_ARCH__ 其它都一样的
 *     平台也必须被拒」。
 *  3. **序列化布局**和 kernel UT 手写的那份镜像逐字节一致 —— 那是 kernel UT 会
 *     悄悄开始测错东西的唯一途径。
 */

#include <gtest/gtest.h>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

// 和 kernel / host tiling 同一份几何，见该文件顶部的事故记录。
#include "../../../op_kernel/fused_multi_conv2d_shape.h"
// 和 kernel UT 同一份用例表 —— 两边测的必须是同一批形状。
#include "../op_kernel/fused_multi_conv2d_cases.h"

#include "log/log.h"
#include "array_ops.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "graph/any_value.h"
// Included so that a syntax error in the tiling data definition fails HERE, at
// the UT, rather than only in a downstream consumer.
#include "../../../op_host/fused_multi_conv2d_tiling.h"
#include "../../../op_host/fused_multi_conv2d_attrs.h"

using namespace ut_util;

namespace {
namespace S = FusedMultiConv2dShape;
namespace G = fc2d_golden;

// Private registration default; historical numerical cases explicitly retain 42.
constexpr int64_t DEFAULT_FIXED_SHIFT_UT = 0;

constexpr uint32_t MEM_SIZE_4K = 4096;
constexpr uint32_t AIC_NUM_5102 = 8;

// The 5102 on-chip sizes.
//
// L1_SIZE 是**真的会被读的**：tiling 用 GetCoreMemSize(CoreMemType::L1, ...) 当
// band 高度的预算。所以这里必须和真机一致 —— platform_config/MC62CM12AA.ini 的
// l1_size = 1048576。
//
// 这里一度写的是 524288，那是按「上板 MTE 异常 => 可用 L1 只有 512 KB」这个后来被
// 推翻的结论填的。加上校验之后它立刻把正常用例拒了。
const char* kCompileInfo = R"({"hardware_info":
    {"BT_SIZE": 4096, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": false,
    "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true,
    "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": 253952,
    "L2_SIZE": 134217728, "L1_SIZE": 1048576, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "FB_SIZE": 4096,
    "L0C_SIZE": 262144, "CORE_NUM": 8, "cube_core_cnt": 8, "vector_core_cnt": 8,
    "core_type_list": "CubeCore,VectorCore"}})";
constexpr int L1_BUDGET_BOARD = 1048576;

// gert::StorageShape only has an initializer_list constructor, so runtime-sized
// shapes are appended dim by dim. Both the origin and the storage shape are
// filled independently: filters retain logical origin shape and FRACTAL_Z storage.
gert::StorageShape MakeShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (int64_t d : dims) {
        shape.MutableOriginShape().AppendDim(d);
        shape.MutableStorageShape().AppendDim(d);
    }
    return shape;
}

// THE SERIALIZED TILING BLOB, decoded the way the KERNEL decodes it.
//
// 不用 optiling::FusedMultiConv2dTilingData：那是 BEGIN_TILING_DATA_DEF 宏生成的 host
// 侧**类**，把裸缓冲 reinterpret_cast 成它是未定义行为（实测会抛
// std::bad_array_new_length）。SaveToBuffer 写出去的是紧凑的字段序列，而下面这个
// 镜像是 tests/ut/op_kernel/fused_multi_conv2d_tiling_def.h 里那份的逐字节副本。用它解码
// 意味着：host 的序列化和 kernel 那份镜像一旦分家，这个测试就会失败 —— 那是
// kernel UT 可能悄悄开始测错东西的唯一途径。sizeof 在下面和 GetDataSize() 对。
#pragma pack(1)
struct TilingBlob {
    // 几何那 59 个字段和 kernel 侧的解包用的是同一张清单（共用头的
    // FC2D_FLAT_FIELDS），所以两边不可能长歪；这里真正在验的是 host 那张
    // TILING_DATA_FIELD_DEF 手写清单和它一致 —— 顺序或名字错了，
    // flat_geometry_round_trips 会指着具体哪个字段失败。
#define FC2D_DECL_FIELD(member, name) uint32_t name;
    FC2D_FLAT_FIELDS(FC2D_DECL_FIELD)
#undef FC2D_DECL_FIELD
    uint32_t blockDim;
    uint32_t fixedShift1, fixedShift2;
    uint32_t hasBias1, hasBias2;
    uint32_t relu1, relu2;
};
#pragma pack()
static_assert(sizeof(TilingBlob) == 78 * sizeof(uint32_t), "TilingBlob must be packed");

struct TilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint32_t blockDim = 0;
    size_t rawSize = 0;
    TilingBlob data{};
};

// 一次 tiling 调用要给的全部东西。默认值是那组老的固定形状，拒绝用例只扰动其中
// 一项 —— 这样「哪一项被拒了」是明确的。
struct Invocation {
    std::vector<int64_t> x;
    std::vector<int64_t> f1;
    std::vector<int64_t> f2;
    std::vector<int64_t> y;
    std::vector<int64_t> f1Origin, f2Origin;
    ge::Format filterOriginFormat = ge::FORMAT_NCHW;
    ge::Format filterStorageFormat = ge::FORMAT_FRACTAL_Z;
    int64_t bias1Len = 64;
    int64_t bias2Len = 96;
    bool hasBias = true;
    // bias_mask 现在是 **ListBool**（每层一个布尔），默认由 hasBias 推
    // （两层都带 = {true,true}，都不带 = {false,false}）。
    // useBiasMaskOverride = true 时用 biasMaskOverride 原样下发 —— 专门用来构造
    // 「长度不对」这种非法输入（上一版是 Int 位掩码，用 0b100 表达「第三层」；
    // 换成列表之后同一件事是「给了 3 项」）。
    std::vector<int64_t> biasMaskOverride{};
    bool useBiasMaskOverride = false;
    // 四个 list 的实例数恒为 NUM_CONVS。>= 0 时覆盖，用来构造「长度不对」。
    int biasInstOverride = -1;
    int scaleInstOverride = -1;
    int reluWeightInstOverride = -1;
    // 传了 dequant_scale2 就是「int8 进 / fp16 出」那条通路 —— 通路由输入的有无选。
    bool hasDeq = false;
    int64_t deqLen = 96; // = cout2
    bool hasQ1 = false;
    int64_t q1Len = 64; // = cout1
    bool hasQ2 = false;
    int64_t q2Len = 96; // = cout2
    ge::DataType dtype = ge::DT_FLOAT16;
    ge::DataType filterDtype = ge::DT_UNDEFINED; // undefined = same as x
    ge::DataType biasDtype = ge::DT_FLOAT16;
    // y 的 dtype。DT_UNDEFINED = 按规则自己算（带 deq 就 fp16，否则和 x 同）。
    ge::DataType yDtype = ge::DT_UNDEFINED;
    // 要不要往节点上放属性。**属性是按位置取的，中间不能留空**，所以这里只能
    // 「全给」或「全不给」—— 没法表达「只漏掉某一个」。
    //
    // 真实 GE 节点的公开属性由 IR 填充，私有属性追加在公开属性之后，所以
    // withAttrs = false 对应的是**真实图里不会出现**的情形；留着它是为了查
    // tiling 自己那道 RequiredAttrsPresent 后备校验。
    bool withAttrs = true;
    int64_t shift1 = 42, shift2 = 42;
    bool withPrivateAttrs = true;
    bool withSdkReservedAttr = true;
    bool withTrailingRuntimeAttrs = false;
    bool useFixedShiftOverride = false;
    std::vector<int64_t> fixedShiftOverride{};
    // relu 每层一个，**值是 ReluMode**（0=关 1=普通 2=标量斜率 3=逐通道斜率）。
    // 单独拿出来是为了能构造「长度不对」和「模式还不支持」这两种非法输入 ——
    // 短列表**不会**被补成缺省，算子会直接拒。
    std::vector<int64_t> reluModes{1, 1};
    std::vector<int64_t> strides{1, 1, 2, 2};
    std::vector<int64_t> pads{1, 1, 1, 1, 1, 1, 1, 1};
    // ---- 从 ExtendConv2d 继承、声明了但还不支持的那七个。缺省值就是 IR 缺省，
    // 所以正常用例完全不受影响；改动其中任何一个都该被 tiling 拒掉。
    std::vector<int64_t> dilations{1, 1, 1, 1, 1, 1, 1, 1};
    std::vector<int64_t> groups{1,1};
    std::vector<int64_t> dataFormat{0,0};
    std::vector<int64_t> offsetX{0,0};
    std::vector<int64_t> roundMode{0,0};
    std::vector<int64_t> padMode{0,0};
    std::vector<bool> enableHf32{false,false};
    const char* npuArch = "5102";
};

// 从一个用例表条目造出对应 dtype 的完整调用。这是**调用方本来要做的事**：
// FRACTAL_Z 的四个维度、y 的形状全部由形状和 dtype 决定。
Invocation FromCase(const G::Case& c, int elemBytes)
{
    const int c0 = 32 / elemBytes;
    Invocation iv;
    iv.x = {c.n, c.ci, c.hi, c.wi};
    // FRACTAL_Z 的 N 维是 **ceil**(cout/16)，不是 cout/16 —— cout2 可以是 2，
    // 整除会算出 0 维，tiling 直接判形状不合法。
    // 两层的 K 维各按自己的核算 —— filter1 是 conv1 的，filter2 是 conv2 的。
    iv.f1 = {(int64_t)(c.ci / c0) * c.kh1 * c.kw1, (c.cout1 + 15) / 16, 16, c0};
    iv.f2 = {(int64_t)(c.cout1 / c0) * c.Kh2() * c.Kw2(), (c.cout2 + 15) / 16, 16, c0};
    iv.y = {c.n, c.cout2, c.Ho2(), c.Wo2()};
    iv.bias1Len = c.cout1;
    iv.bias2Len = c.cout2;
    iv.q1Len = c.cout1;
    iv.q2Len = c.cout2;
    iv.deqLen = c.cout2;
    iv.hasBias = c.bias;
    iv.dtype = (elemBytes == 2) ? ge::DT_FLOAT16 : ge::DT_INT8;
    iv.biasDtype = (elemBytes == 2) ? ge::DT_FLOAT16 : ge::DT_INT32;
    iv.hasQ1 = elemBytes == 1;
    iv.hasQ2 = elemBytes == 1;
    iv.f1Origin = {c.cout1, c.ci, c.kh1, c.kw1};
    iv.f2Origin = {c.cout2, c.cout1, c.Kh2(), c.Kw2()};
    iv.strides = {c.stride1, c.stride1, c.stride2, c.stride2};
    iv.pads = {c.padH1, c.padH1, c.padW1, c.padW1, c.padH2, c.padH2, c.padW2, c.padW2};
    return iv;
}

TilingResult RunTiling(const Invocation& iv)
{
    TilingResult out;

    gert::StorageShape x = MakeShape(iv.x);
    gert::StorageShape f1 = MakeShape(iv.f1);
    // Manually assembled legacy tests below all use 3x3 filters; FromCase always
    // supplies exact origin metadata, including asymmetric and mixed kernels.
    const auto f1Origin = iv.f1Origin.empty() ? std::vector<int64_t>{iv.bias1Len, iv.x[1], 3, 3} : iv.f1Origin;
    const auto f2Origin = iv.f2Origin.empty() ? std::vector<int64_t>{iv.bias2Len, iv.bias1Len, 3, 3} : iv.f2Origin;
    f1.MutableOriginShape().SetDimNum(0);
    for (int64_t d : f1Origin) { f1.MutableOriginShape().AppendDim(d); }
    gert::StorageShape b1 = MakeShape({iv.bias1Len});
    gert::StorageShape f2 = MakeShape(iv.f2);
    f2.MutableOriginShape().SetDimNum(0);
    for (int64_t d : f2Origin) { f2.MutableOriginShape().AppendDim(d); }
    gert::StorageShape b2 = MakeShape({iv.bias2Len});
    gert::StorageShape dq = MakeShape({iv.deqLen});
    gert::StorageShape q1 = MakeShape({iv.q1Len});
    gert::StorageShape q2 = MakeShape({iv.q2Len});
    gert::StorageShape y = MakeShape(iv.y);

    // IR 顺序：x | filters(DYNAMIC) | bias(DYNAMIC) | quant(DYNAMIC) -> y。
    //
    // **一个 DYNAMIC IR 输入在 IrInstanceNum 里占一项，值是实例数。** 所以这个
    // 向量只有 4 项，而不是按摊平后的输入个数来。bias/quant 从 OPTIONAL 改成
    // DYNAMIC list 之后，旧版那个「每个可选输入都无条件 push 一个 dtype 占位」
    // 的讲究也随之消失 —— 那是 OPTIONAL 的要求（缺席时 irNum 填 0 但 TD 的位置
    // 还得占住），list 一项就是一项。
    //
    // **bias 和 quant 的实例数恒为 2（每层一个）。**
    // 本来想让「这一层没有」= list 短一截，但 DYNAMIC 输入的实例数不能是 0
    // （atc 报 EZ3002），所以只能恒长 + 另有东西说哪些实例是真的：
    //     bias  -> bias_mask 属性的第 i 位
    //     quant -> dtype 组合（allFp16/allInt8/s8f16/a16w8）
    // 没被选中的实例在图里仍然存在，算子不读它 —— 这里仍然要给个形状占位。
    //
    // 用例里的 hasBias / hasQ1 / hasQ2 / hasDeq 是**旧 IR** 的槽位标志，现在
    // 只用来挑形状和算 bias_mask，不再决定实例数。
    //
    // quant 这个名字已经改成 scale（房间惯例），又多了第四个 list relu_weight。
    const ge::DataType filterDt = iv.filterDtype == ge::DT_UNDEFINED ? iv.dtype : iv.filterDtype;
    std::vector<bool> biasMask;
    if (iv.useBiasMaskOverride) {
        for (int64_t v : iv.biasMaskOverride) {
            biasMask.push_back(v != 0);
        }
    } else {
        biasMask.assign(2, iv.hasBias);
    }
    // bias 的两个实例恒给 b1/b2 的形状。mask 没选中的那个算子不读，所以形状
    // 是什么都不影响 —— 给真形状是为了让用例读起来像真实调用。
    std::vector<gert::StorageShape*> biasInst{&b1, &b2};
    // scale 的 instance 1 按出口 dtype 挑形状：出 fp16 用 dq 的，出 int8 用 q2 的。
    // 全 fp16 通路两个都是占位，形状随便给（这里给 q1/q2 的）。
    gert::StorageShape* qc2 = iv.hasDeq ? &dq : &q2;
    std::vector<gert::StorageShape*> scaleInst{&q1, qc2};
    // relu_weight 的两个实例在这一版里**恒是占位**：tiling 把 relu 模式 2/3
    // （用到斜率的那两个）一律拒了，所以算子一次都不会读它们。形状给 [cout_i]
    // 是为了让用例读起来像真实调用。
    std::vector<gert::StorageShape*> reluWeightInst{&q1, qc2};
    if (iv.biasInstOverride >= 0) {
        biasInst.resize(static_cast<size_t>(iv.biasInstOverride), &b1);
    }
    if (iv.scaleInstOverride >= 0) {
        scaleInst.resize(static_cast<size_t>(iv.scaleInstOverride), &q1);
    }
    if (iv.reluWeightInstOverride >= 0) {
        reluWeightInst.resize(static_cast<size_t>(iv.reluWeightInstOverride), &q1);
    }

    std::vector<void*> inputShapes;
    std::vector<uint32_t> irNum;
    std::vector<ge::DataType> inputDtypes; // 和 **irNum** 一一对应，见下面 NodeInputTd 那段
    inputShapes.push_back(&x);
    irNum.push_back(1);
    inputDtypes.push_back(iv.dtype);
    // filters 的两个实例：一项 IrInstanceNum（值 2）、两个形状、**一个** dtype。
    // IR 的 dtype 模板本来也要求两个核同 dtype。
    inputShapes.push_back(&f1);
    inputShapes.push_back(&f2);
    irNum.push_back(2);
    inputDtypes.push_back(filterDt);
    for (gert::StorageShape* s : biasInst) {
        inputShapes.push_back(s);
    }
    irNum.push_back(static_cast<uint32_t>(biasInst.size()));
    inputDtypes.push_back(iv.biasDtype);
    for (gert::StorageShape* s : scaleInst) {
        inputShapes.push_back(s);
    }
    irNum.push_back(static_cast<uint32_t>(scaleInst.size()));
    inputDtypes.push_back(ge::DT_UINT64);
    for (gert::StorageShape* s : reluWeightInst) {
        inputShapes.push_back(s);
    }
    irNum.push_back(static_cast<uint32_t>(reluWeightInst.size()));
    inputDtypes.push_back(ge::DT_FLOAT);
    std::vector<void*> outputShapes = {&y};
    // y 的 dtype。真实节点上它由 InferDataType 按 dtype 属性写出来，但这个
    // UT 只调 impl->tiling，所以这里直接设输出 TD；dtype 属性照样传下去，
    // 让用例和真实节点保持一致。
    const ge::DataType yDt = (iv.yDtype != ge::DT_UNDEFINED)
                                 ? iv.yDtype
                                 : (iv.hasDeq ? ge::DT_FLOAT16 : iv.dtype);

    const std::string opType = "FusedMultiConv2d";
    // 这条炸了说明算子根本没注册 —— 几乎总是因为 op_host/fused_multi_conv2d_def.cpp 或
    // IMPL_OP_OPTILING 那一行没编进模块，而那正是这个文件要抓的东西。
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    EXPECT_NE(impl, nullptr);
    if (impl == nullptr || impl->tiling == nullptr) {
        return out;
    }

    std::map<std::string, std::string> socInfos, aicoreSpec, intrinsics;
    GetPlatFormInfos(kCompileInfo, socInfos, aicoreSpec, intrinsics);
    std::map<std::string, std::string> socVersionInfos = {{"NpuArch", iv.npuArch}};

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    int compileInfo = 0;

    auto tilingDataPtr = gert::TilingData::CreateCap(MEM_SIZE_4K);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(MEM_SIZE_4K);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    EXPECT_NE(tilingDataPtr, nullptr);
    if (tilingDataPtr == nullptr) {
        return out;
    }

    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs;
    if (iv.withAttrs) {
        // **顺序就是 fused_multi_conv2d_def.cpp 里 Attr() 的调用顺序**，属性下标按位置算。
        // Required bias_mask precedes optional dtype; both use the shared index table.
        //
        // **必须全给或全不给。** 属性是按位置取的，不能只漏掉中间某一个 ——
        // 放在这个块外面会让 withAttrs=false 的用例把后面的属性挤到 0/1 号位上，
        // 于是 tiling 读 dtype 读到的是别人的值。踩过一次：症状是
        // 「bias_mask=0x1（置位 1 个）」，看着像用例把 mask 写错了。
        attrs.emplace_back("bias_mask", Ops::NN::AnyValue::CreateFrom<std::vector<bool>>(biasMask));
        attrs.emplace_back("dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(yDt)));
        attrs.emplace_back("strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(iv.strides));
        attrs.emplace_back("pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(iv.pads));
        attrs.emplace_back("dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(iv.dilations));
        attrs.emplace_back("groups", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(iv.groups));
        attrs.emplace_back("data_format",
                           Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(iv.dataFormat));
        attrs.emplace_back("offset_x", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(iv.offsetX));
        attrs.emplace_back("round_mode",
                           Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(iv.roundMode));
        attrs.emplace_back("pad_mode",
                           Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(iv.padMode));
        attrs.emplace_back("enable_hf32", Ops::NN::AnyValue::CreateFrom<std::vector<bool>>(iv.enableHf32));
        attrs.emplace_back("enable_relu", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(iv.reluModes));
        EXPECT_EQ(attrs.size(), static_cast<size_t>(FusedMultiConv2dAttrs::PUBLIC_ATTR_COUNT));
        // AscendC get_op_tiling.py adds this SDK-only slot before PrivateAttr.
        // The static prefix is 12 public + 1 SDK + 1 private; extra runtime attrs may follow.
        if (iv.withSdkReservedAttr) {
            attrs.emplace_back("ascendc_op_para_size",
                               Ops::NN::AnyValue::CreateFrom<int64_t>(2 * 1024 * 1024));
        }
        const auto shifts = !iv.withPrivateAttrs ? std::vector<int64_t>{0,0} :
            (iv.useFixedShiftOverride ? iv.fixedShiftOverride : std::vector<int64_t>{iv.shift1, iv.shift2});
        // Real GE contexts materialize the registered private default when omitted.
        attrs.emplace_back(FusedMultiConv2dAttrs::FIXED_SHIFT_ATTR,
                           Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(shifts));
        EXPECT_EQ(attrs.size(), static_cast<size_t>(FusedMultiConv2dAttrs::PUBLIC_ATTR_COUNT) +
                                    (iv.withSdkReservedAttr ? 1U : 0U) + 1U);
        if (iv.withTrailingRuntimeAttrs) {
            attrs.emplace_back("runtime_private_shift_copy",
                               Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({42, 42}));
            attrs.emplace_back("runtime_private_a16w8_copy", Ops::NN::AnyValue::CreateFrom<int64_t>(29));
        }
    }

    // TilingContextFaker 不可拷贝（拷贝构造是 deleted），链式调用返回的又是引用，
    // 所以必须先建对象再链，不能 auto faker = TilingContextFaker()...。
    gert::TilingContextFaker faker;
    // **NodeIoNum 的第一个参数是 IR 输入个数，不是摊平后的张量个数。**
    // 它做的是 inputInstanceNum_.resize(inputNum, 1)，而紧接着的单参
    // IrInstanceNum 有一条**静默忽略**（tiling_context_faker.cpp:48-56）：
    //     if (instanceNum.size() >= inputInstanceNum_.size()) { ...赋值... }
    // 条件不满足就什么都不做、不报任何错。传摊平个数时只要
    // IR 输入个数 < 摊平个数，整个 IrInstanceNum 就被丢掉，faker 退回
    // 「每个输入 1 个实例」。
    //
    // 这一条在旧 IR 上**侥幸没踩到**：那时 irNum 有 7 项，而带 bias 的 fp16
    // 通路摊平后是 5 个张量，7 >= 5 正好通过。合成成几个 list 之后 irNum 只有
    // 4 项、摊平仍是 5，于是条件翻转。症状是 filters 的实例数读回来是 1，
    // 看着像 IrInstanceNum 填错了。
    faker.SetOpType(opType)
        .NodeIoNum(irNum.size(), 1)
        .IrInstanceNum(irNum)
        .InputShapes(inputShapes)
        .OutputShapes(outputShapes)
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeAttrs(attrs)
        .NodeOutputTd(0, yDt, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
        .TilingData(tilingDataPtr.get())
        .Workspace(wsSize);
    // **NodeInputTd 的下标是 IR 序号，InputShapes 是摊平的 —— 两者下标空间不同。**
    // 这一条在只有 0/1 实例的输入上看不出来（两种解释重合），加了 DYNAMIC list
    // 之后才分叉：实测 filters 的两个实例只占**一个** TD 槽，于是按摊平下标写 TD
    // 会让 bias1 之后的 dtype 全部右移一格。症状极隐蔽 —— shape 全是对的，
    // 只有 dtype 错，表现成「bias dtype must be 3 for this path」这种看着
    // 像用例写错了的拒绝。所以 inputDtypes 和 irNum 一一对应，不和 inputShapes。
    for (size_t i = 0; i < irNum.size(); ++i) {
        const ge::Format origin = i == 0 ? ge::FORMAT_NCHW : (i == 1 ? iv.filterOriginFormat : ge::FORMAT_ND);
        const ge::Format storage = i == 0 ? ge::FORMAT_NCHW : (i == 1 ? iv.filterStorageFormat : ge::FORMAT_ND);
        faker.NodeInputTd(static_cast<int32_t>(i), inputDtypes[i], origin, storage);
    }
    auto holder = faker.Build();

    gert::TilingContext* ctx = holder.GetContext<gert::TilingContext>();
    EXPECT_NE(ctx, nullptr);
    if (ctx == nullptr || ctx->GetPlatformInfo() == nullptr) {
        return out;
    }
    ctx->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    out.status = impl->tiling(ctx);
    if (out.status == ge::GRAPH_SUCCESS) {
        out.blockDim = ctx->GetBlockDim();
        out.rawSize = ctx->GetRawTilingData()->GetDataSize();
        if (out.rawSize >= sizeof(TilingBlob)) {
            std::memcpy(&out.data, ctx->GetRawTilingData()->GetData(), sizeof(TilingBlob));
        }
    }
    return out;
}

// 老的那组固定形状，拒绝用例都以它为基准扰动一项。
Invocation BaseFp16()
{
    G::Case c{"base", 1, 32, 288, 112, 64, 96, 3, 3, 1, 2, 1, 1, 1, 1, true, true};
    return FromCase(c, 2);
}

Invocation BaseInt8()
{
    G::Case c{"base", 1, 32, 288, 112, 64, 96, 3, 3, 1, 2, 1, 1, 1, 1, true, true};
    return FromCase(c, 1);
}

Invocation BaseS8F16()
{
    Invocation iv = BaseInt8();
    iv.hasQ2 = false;
    iv.hasDeq = true;
    return iv;
}

Invocation MixedTarget()
{
    Invocation iv;
    iv.x = {1, 32, 352, 640};
    iv.f1 = {9, 4, 16, 32};
    iv.f2 = {18, 4, 16, 32};
    iv.y = {1, 64, 88, 160};
    iv.bias1Len = 64;
    iv.bias2Len = 64;
    iv.q1Len = 64;
    iv.deqLen = 64;
    iv.hasBias = true;
    iv.hasQ1 = true;
    iv.hasDeq = true;
    iv.dtype = ge::DT_FLOAT16;
    iv.filterDtype = ge::DT_INT8; iv.shift1 = 29;
    iv.biasDtype = ge::DT_INT32;
    iv.yDtype = ge::DT_FLOAT16;

    iv.strides = {2, 2, 2, 2};
    iv.pads = {1, 1, 1, 1, 1, 1, 1, 1};
    iv.shift1 = 29;
    return iv;
}

} // namespace

class FusedMultiConv2dTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "FusedMultiConv2dTiling SetUp." << std::endl; }
    static void TearDownTestCase() { std::cout << "FusedMultiConv2dTiling TearDown." << std::endl; }
};

// ===========================================================================
// 1. 47 个泛化 shape x 两条 dtype 通路，全部接受，且发下去的几何和共用头一致。
// ===========================================================================
TEST_F(FusedMultiConv2dTiling, accepts_every_generalised_shape)
{
    int n = 0;
    for (const G::Case& c : G::AllCases()) {
        for (int eb = 1; eb <= 2; ++eb) {
            const Invocation iv = FromCase(c, eb);
            const TilingResult r = RunTiling(iv);
            ASSERT_EQ(r.status, ge::GRAPH_SUCCESS) << c.Text() << " elemBytes=" << eb;
            // SaveToBuffer 写出来的长度会补齐到 8 的倍数，所以是「不小于、且只多
            // 出补齐的那几个字节」。少一个字段就会掉出这个区间，而那正是 kernel
            // 会开始解错字段的情形。
            ASSERT_GE(r.rawSize, sizeof(TilingBlob))
                << "序列化出来的字节数比 kernel UT 那份镜像还短 —— kernel 会解错字段";
            ASSERT_LT(r.rawSize, sizeof(TilingBlob) + 8)
                << "序列化出来的字节数比 kernel UT 那份镜像多了不止补齐量 —— 两边字段对不上了";

            // tiling 只做一个决定：hb。它必须和共用头在同样的输入下算出来的一样。
            S::Params p{c.n,       c.ci,      c.hi,    c.wi,    c.cout1, c.cout2, c.kh1, c.kw1,
                        c.stride1, c.stride2, c.padH1, c.padW1, c.padH2, c.padW2, eb};
            p.kh2 = c.kh2;   // 0 = 沿用 conv1 的 kh1/kw1（Case 和 Params 同一条约定）
            p.kw2 = c.kw2;
            p.hasQuantScale1 = eb == 1 ? 1 : 0;
            p.hasQuantScale2 = eb == 1 ? 1 : 0;
            S::Geometry g;
            ASSERT_EQ(S::PickHb(p, AIC_NUM_5102, L1_BUDGET_BOARD, g), S::RJ_OK) << c.Text();

            EXPECT_EQ(r.data.hb, (uint32_t)g.hb) << c.Text() << " eb=" << eb;
            EXPECT_EQ(r.data.chunkTotal, (uint32_t)g.chunkTotal) << c.Text() << " eb=" << eb;
            EXPECT_EQ(r.data.elemBytes, (uint32_t)eb) << c.Text();
            EXPECT_EQ(r.data.batch, (uint32_t)c.n) << c.Text();
            EXPECT_EQ(r.data.cin, (uint32_t)c.ci) << c.Text();
            EXPECT_EQ(r.data.cout1, (uint32_t)c.cout1) << c.Text();
            EXPECT_EQ(r.data.cout2, (uint32_t)c.cout2) << c.Text();
            EXPECT_EQ(r.data.kh1, (uint32_t)c.kh1) << c.Text();
            EXPECT_EQ(r.data.kw1, (uint32_t)c.kw1) << c.Text();
            EXPECT_EQ(r.data.kh2, (uint32_t)c.Kh2()) << c.Text();
            EXPECT_EQ(r.data.kw2, (uint32_t)c.Kw2()) << c.Text();
            EXPECT_EQ(r.data.padH1, (uint32_t)c.padH1) << c.Text();
            EXPECT_EQ(r.data.padW2, (uint32_t)c.padW2) << c.Text();
            EXPECT_EQ(r.data.hasBias1, c.bias ? 1U : 0U) << c.Text();
            // 覆盖性：每个核拿 chunksPerCore 个，必须盖满 chunkTotal。不满足的话
            // kernel 会漏写一部分输出，而那是历史上最贵的一类 bug。
            EXPECT_GE(r.data.chunksPerCore * r.data.blockDim, r.data.chunkTotal) << c.Text();
            EXPECT_EQ(r.blockDim, r.data.blockDim) << c.Text();
            EXPECT_LE(r.data.blockDim, AIC_NUM_5102) << c.Text();
            // 段必须**恰好**盖满整套权重。kernel 侧「整套常驻」那一支现在是按段发
            // GM->L1 的（w1l1[c * l0bChunkK1 * align16(cout1)]，c 从 0 数到
            // l0bChunks1-1），覆盖不精确就会少搬一截（算错）或者越过 w1 在 GM 上的
            // 尾巴去读（越界）—— 两种都不报错。PickL0bChunksIn 里那条
            // k % chunks == 0 是这件事的唯一保证，这里把它钉在所有形状上。
            EXPECT_EQ(g.l0bChunks1 * g.l0bChunkK1, g.k1) << c.Text() << " eb=" << eb;
            EXPECT_EQ(g.l0bChunks2 * g.l0bChunkK2, g.k2) << c.Text() << " eb=" << eb;
            // 整套常驻时 L1 里那块要放得下**所有**段（滚动时只有两个槽，不适用）。
            if (g.w1Stage == 0) {
                EXPECT_EQ(g.l0bChunks1 * g.l0bChunkK1 * S::Align(c.cout1, S::MMAD_M0), g.w1Elems)
                    << c.Text() << " eb=" << eb;
            }
            if (g.w2Stage == 0) {
                EXPECT_EQ(g.l0bChunks2 * g.l0bChunkK2 * S::Align(c.cout2, S::MMAD_M0), g.w2Elems)
                    << c.Text() << " eb=" << eb;
            }
            ++n;
        }
    }
    EXPECT_GE(n, 94) << "47 个形状 x 2 条通路";
    std::cout << "tiling 接受了 " << n << " 组（形状 x dtype）" << std::endl;
}

// tiling 发下去的**整套几何**必须和共用头算出来的逐字段相等。
//
// 这一条查的是 op_host/fused_multi_conv2d_tiling.h 里那张手写的 TILING_DATA_FIELD_DEF
// 清单：它是唯一还需要人和 FC2D_FLAT_FIELDS 对齐的地方。少一个字段、多一个字段、
// 或者把两个同类型的字段调了个位置，序列化出来的字节序就错位了，kernel 会读到
// 相邻字段的值 —— 不报错，只是算出一堆错数。这里让它当场失败并指出是哪个字段。
TEST_F(FusedMultiConv2dTiling, flat_geometry_round_trips)
{
    for (const G::Case& c : G::AllCases()) {
        for (int eb = 1; eb <= 2; ++eb) {
            const Invocation iv = FromCase(c, eb);
            const TilingResult r = RunTiling(iv);
            ASSERT_EQ(r.status, ge::GRAPH_SUCCESS) << c.Text() << " eb=" << eb;

            S::Params p{c.n,       c.ci,      c.hi,    c.wi,    c.cout1, c.cout2, c.kh1, c.kw1,
                        c.stride1, c.stride2, c.padH1, c.padW1, c.padH2, c.padW2, eb};
            p.kh2 = c.kh2;   // 0 = 沿用 conv1 的 kh1/kw1（Case 和 Params 同一条约定）
            p.kw2 = c.kw2;
            p.hasQuantScale1 = eb == 1 ? 1 : 0;
            p.hasQuantScale2 = eb == 1 ? 1 : 0;
            S::Geometry g;
            ASSERT_EQ(S::PickHb(p, AIC_NUM_5102, L1_BUDGET_BOARD, g), S::RJ_OK) << c.Text();
            S::FlatGeom flat;
            S::Flatten(g, (int)r.data.chunksPerCore, flat);

#define FC2D_CHECK_FIELD(member, name) \
    EXPECT_EQ(r.data.name, (uint32_t)flat.member) << c.Text() << " eb=" << eb << " 字段 " #name;
            FC2D_FLAT_FIELDS(FC2D_CHECK_FIELD)
#undef FC2D_CHECK_FIELD
        }
    }
}

// ===========================================================================
// 第三条通路：int8 进 / fp16 出，由 dequant_scale2 传没传来选。
//
// 这一组钉的是「通路选择器就在输入列表里」这件事本身：不再依赖旧的
// per-tensor quant_scale float attr。
// ===========================================================================
TEST_F(FusedMultiConv2dTiling, int8_with_dequant_scale_gives_fp16_out)
{
    Invocation iv = BaseS8F16();
    const TilingResult r = RunTiling(iv);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.data.elemBytes, 1U) << "入口还是 int8，L1 几何按 C0=32 排";

    // 反量化表要在 L1 末尾多占一段。不带这条通路时它长度为 0。
    Invocation plain = BaseInt8();
    const TilingResult r0 = RunTiling(plain);
    ASSERT_EQ(r0.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(r.data.dq2Addr + 96U * 8U, r0.data.dq2Addr)
        << "带表和不带表的 L1 末尾应该差出一段（96 个通道 x 8 字节）";
}

// 上报的两个 A16W8 形状：ci=192 的 36x14。走**完整的 TilingFunc**，不是只走 PickHb ——
// 之前我只验了几何层，没验入口的逐维校验，这条就是补那一刀。
TEST_F(FusedMultiConv2dTiling, reported_a16w8_192ch_shapes)
{
    // 用例一：cout1=192 (s1) -> cout2=256 (s2)
    {
        Invocation iv;
        iv.x = {1, 192, 36, 14};
        iv.f1 = {54, 12, 16, 32};
        iv.f2 = {54, 16, 16, 32};
        iv.y = {1, 256, 18, 7};
        iv.bias1Len = 192; iv.bias2Len = 256; iv.q1Len = 192; iv.deqLen = 256;
        iv.hasBias = true; iv.hasQ1 = true; iv.hasDeq = true;
        iv.dtype = ge::DT_FLOAT16; iv.filterDtype = ge::DT_INT8; iv.shift1 = 29;
        iv.biasDtype = ge::DT_INT32; iv.yDtype = ge::DT_FLOAT16;
        iv.strides = {1, 1, 2, 2}; iv.pads = {1, 1, 1, 1, 1, 1, 1, 1};
        const TilingResult r = RunTiling(iv);
        EXPECT_EQ(r.status, ge::GRAPH_SUCCESS) << "用例一";
        if (r.status == ge::GRAPH_SUCCESS) {
            printf("[用例一] hb=%u nwseg=%u chunkTotal=%u blockDim=%u tileK=%u/%u "
                   "l0bChunks=%u/%u w1Stage=%u w2Stage=%u l1Used? cout1=%u cout2=%u\n",
                   r.data.hb, r.data.nwseg, r.data.chunkTotal, r.data.blockDim,
                   r.data.tileK1, r.data.tileK2, r.data.l0bChunks1, r.data.l0bChunks2,
                   r.data.w1Stage, r.data.w2Stage, r.data.cout1, r.data.cout2);
        }
    }
    // 用例二：cout1=256 (s2) -> cout2=256 (s1)
    {
        Invocation iv;
        iv.x = {1, 192, 36, 14};
        iv.f1 = {54, 16, 16, 32};
        iv.f2 = {72, 16, 16, 32};
        iv.y = {1, 256, 18, 7};
        iv.bias1Len = 256; iv.bias2Len = 256; iv.q1Len = 256; iv.deqLen = 256;
        iv.hasBias = true; iv.hasQ1 = true; iv.hasDeq = true;
        iv.dtype = ge::DT_FLOAT16; iv.filterDtype = ge::DT_INT8; iv.shift1 = 29;
        iv.biasDtype = ge::DT_INT32; iv.yDtype = ge::DT_FLOAT16;
        iv.strides = {2, 2, 1, 1}; iv.pads = {1, 1, 1, 1, 1, 1, 1, 1};
        const TilingResult r = RunTiling(iv);
        EXPECT_EQ(r.status, ge::GRAPH_SUCCESS) << "用例二";
        if (r.status == ge::GRAPH_SUCCESS) {
            printf("[用例二] hb=%u nwseg=%u chunkTotal=%u blockDim=%u tileK=%u/%u "
                   "l0bChunks=%u/%u w1Stage=%u w2Stage=%u cout1=%u cout2=%u\n",
                   r.data.hb, r.data.nwseg, r.data.chunkTotal, r.data.blockDim,
                   r.data.tileK1, r.data.tileK2, r.data.l0bChunks1, r.data.l0bChunks2,
                   r.data.w1Stage, r.data.w2Stage, r.data.cout1, r.data.cout2);
        }
    }
}

// ho2 = 44 的两个形状。这一对是 geom9 / geom10 / geom11 三笔改动的由来，
// **两个方向都栽过**：
//
//   geom8  第一趟在「chunkTotal >= aicNum」就提前返回，选出 hb=4、chunkTotal=11
//          —— 11 个 chunk 放 8 个核上是 6 个核各干 2 个、2 个核闲着。实测 45.36us。
//   geom9  判据改成整除、代价函数换成「三条管线取大」，于是选了 hb=11 nwseg=2。
//          cube 从 33.3 降到 22.5，但 fixpipe 3.9 -> 11.2、mte2 5.0 -> 12.0，
//          实测 **退到 54.40us**。取大看不见漏掉的那两项。
//   geom10 代价函数补 fixpipe 和权重的 GM 读、改成求和，选 hb=2 nwseg=1。
//   geom11 发现 hb=2 赢 hb=4 只赢 **0.36%**，而这个代价函数自己在 20 个形状上的
//          meas/pred 跨度是 1.38 倍 —— 拿 ±30% 的模型去分 0.36%，正是 geom9 翻车
//          的同一类局面。2% 并列带里改用确定性键（chunksPerCore 小优先），于是回到 hb=4，
//          也就是**唯一上过板的那个几何**。
//
// **不变的判据是 nwseg == 1。** 具体的 hb 是并列带里的裁决结果，会随常数微调，
// 但这个形状永远不该切列。
TEST_F(FusedMultiConv2dTiling, ho2_44_shapes_are_not_column_split)
{
    struct Case {
        const char* name;
        std::vector<int64_t> f2;
        std::vector<int64_t> y;
        int64_t cout2;
        uint32_t hb, chunkTotal, blockDim, chunksPerCore;
    };
    // 两个都是 x[1,128,44,80]、conv1 = [36,8] stride 1，只有 conv2 的 cout 不同。
    const Case cases[] = {
        // 22_27：并列带（hb=2 和 hb=4 差 0.36%）里按 chunksPerCore 小裁决 -> hb=4，
        //        正好是实测 45.36us 的那个几何。
        {"bb_Conv_22.0_Conv_27.0", {36, 8, 16, 32}, {1, 128, 44, 80}, 128, 4, 11, 6, 2},
        // 32_37：hb=2 比实测过的 hb=4（60.39us）便宜 10.6%，超出并列带，
        //        所以它是**唯一一个选了没上过板的几何**的形状。逐管外推 55.4us。
        {"bb_Conv_32.0_Conv_37.0", {36, 16, 16, 32}, {1, 256, 44, 80}, 256, 2, 22, 8, 3},
    };
    for (const Case& c : cases) {
        Invocation iv;
        iv.x = {1, 128, 44, 80};
        iv.f1 = {36, 8, 16, 32};
        iv.f2 = c.f2;
        iv.y = c.y;
        iv.bias1Len = 128; iv.bias2Len = c.cout2;
        iv.q1Len = 128; iv.deqLen = c.cout2;
        iv.hasBias = true; iv.hasQ1 = true; iv.hasDeq = true;
        iv.dtype = ge::DT_FLOAT16; iv.filterDtype = ge::DT_INT8; iv.shift1 = 29;
        iv.biasDtype = ge::DT_INT32; iv.yDtype = ge::DT_FLOAT16;
        iv.strides = {1, 1, 1, 1}; iv.pads = {1, 1, 1, 1, 1, 1, 1, 1};
        const TilingResult r = RunTiling(iv);
        ASSERT_EQ(r.status, ge::GRAPH_SUCCESS) << c.name;
        EXPECT_EQ(r.data.ho2, 44U) << c.name;
        // **判据本身**：这个形状不该切列。切列会把 conv2 的 nRun 从 1 变成 hb，
        // 于是 fixpipe 对每个输出通道发的 GM 写从 256 次变成 1408 次。
        EXPECT_EQ(r.data.nwseg, 1U) << c.name << "：切列在 ho2=44 上是亏的";
        EXPECT_EQ(r.data.hb, c.hb) << c.name;
        EXPECT_EQ(r.data.chunkTotal, c.chunkTotal) << c.name;
        EXPECT_EQ(r.data.blockDim, c.blockDim) << c.name;
        EXPECT_EQ(r.data.chunksPerCore, c.chunksPerCore) << c.name;
    }
}

// 切列保证金：nwseg > 1 的候选要比最好的 nwseg == 1 便宜 20% 才进候选集，
// **但没有合法的 nwseg == 1 时无条件放行**。后半句是 L1 的救命通道，
// wide1790（ho2 = 1，行方向一点并行度都没有）靠的就是它。
TEST_F(FusedMultiConv2dTiling, column_split_still_allowed_when_rows_cannot_serve)
{
    // wide1790：n=1 ci=64 5x1790 cout1=64 cout2=2 3x3 strides[1,7] pads 全 0
    S::Params p{/*n*/1, /*ci*/64, /*hi*/5, /*wi*/1790, /*cout1*/64, /*cout2*/2,
                /*kh1*/3, /*kw1*/3, /*stride1*/1, /*stride2*/7,
                /*padH1*/0, /*padW1*/0, /*padH2*/0, /*padW2*/0,
                /*x bytes*/1, /*has dq2*/1};
    S::Geometry g;
    ASSERT_EQ(S::PickHb(p, AIC_NUM_5102, L1_BUDGET_BOARD, g), S::RJ_OK);
    EXPECT_EQ(g.ho2, 1) << "这个形状行方向只有一行，除了切列没有别的并行度";
    EXPECT_GT(g.nwseg, 1) << "保证金把救命通道也堵了 —— 这个形状会退到单核";
    EXPECT_EQ(g.chunkTotal, (int)AIC_NUM_5102);
}

// **把真机实测的排序钉进代价函数。**
//
// 这是 geom9 那次回退真正缺的东西：换代价函数的时候，没有任何一步检查过「它在
// 已有的实测点上还排得对不对」—— 只验了它选出来的几何的 cube 项，而 cube 恰好
// 是它唯一算对的那一项。
//
// bb_Conv_22.0_Conv_27.0 这个形状上板量过两套几何，是现成的真值：
//     hb=4  nwseg=1（geom8 选的）  total 45.36us
//     hb=11 nwseg=2（geom9 选的）  total 54.40us
// 代价函数必须把前者排在前面。谁再动 CoreCostCycles，这条先红。
TEST_F(FusedMultiConv2dTiling, cost_function_matches_measured_ranking)
{
    S::Params p{/*n*/1, /*ci*/128, /*hi*/44, /*wi*/80, /*cout1*/128, /*cout2*/128,
                /*kh1*/3, /*kw1*/3, /*stride1*/1, /*stride2*/1,
                /*padH1*/1, /*padW1*/1, /*padH2*/1, /*padW2*/1,
                /*x bytes*/2, /*has dq2*/1, /*weight bytes*/1, /*mid bytes*/1,
                /*bias bytes*/4, /*has q1*/1};
    struct Probe { int hb, nwseg; double measuredTotalUs; };
    const Probe probes[] = {
        {4, 1, 45.36},    // geom8 选的
        {11, 2, 54.40},   // geom9 选的 —— 真机上更慢
    };
    long long cost[2] = {0, 0};
    for (int i = 0; i < 2; ++i) {
        S::Geometry g;
        ASSERT_EQ(S::DeriveWith(p, probes[i].hb, probes[i].nwseg, L1_BUDGET_BOARD, g), S::RJ_OK)
            << "hb=" << probes[i].hb << " nwseg=" << probes[i].nwseg;
        const int currentBand = (AIC_NUM_5102 < (uint32_t)g.chunkTotal) ? (int)AIC_NUM_5102 : g.chunkTotal;
        cost[i] = S::CoreCostCycles(g, S::CeilDiv(g.chunkTotal, currentBand));
    }
    EXPECT_LT(cost[0], cost[1])
        << "代价函数把真机上更慢的那个几何排在了前面：hb=4 nwseg=1 实测 "
        << probes[0].measuredTotalUs << "us 代价 " << cost[0] << " 周期；"
        << "hb=11 nwseg=2 实测 " << probes[1].measuredTotalUs << "us 代价 " << cost[1]
        << " 周期。geom9 就是这样退了 9us 的。";
    // 而且 PickHb 真的要选中前者那一类（不切列）。
    S::Geometry picked;
    ASSERT_EQ(S::PickHb(p, AIC_NUM_5102, L1_BUDGET_BOARD, picked), S::RJ_OK);
    EXPECT_EQ(picked.nwseg, 1) << "PickHb 又去切列了";
}

// **反过来的那一半，同样要钉住。** ho2 = 22 的形状也凑不出 8 的倍数（chunkTotal
// = 11，6 个核各 2 个）。但这里「凑满核」是亏的：唯一能让 chunkTotal = 8 的候选是
// hb=11 nwseg=4，它的 cube 确实从 42.0 降到 24.4us，可是 nwseg=4 让 conv2 的
// nRun 变成 11、权重按 L0B 段重灌，MTE1 从 28.4 涨到 54.0us，fixpipe 也跟着炸 ——
// 总账更差。所以代价函数**故意**留下 blockDim = 6。
//
// 谁哪天想「干脆强制 chunkTotal 被 8 整除」，这条就是拦他的。
TEST_F(FusedMultiConv2dTiling, ho2_22_shape_keeps_six_cores_on_purpose)
{
    Invocation iv;
    iv.x = {1, 256, 22, 40};
    iv.f1 = {72, 16, 16, 32};
    iv.f2 = {72, 16, 16, 32};
    iv.y = {1, 256, 22, 40};
    iv.bias1Len = 256; iv.bias2Len = 256; iv.q1Len = 256; iv.deqLen = 256;
    iv.hasBias = true; iv.hasQ1 = true; iv.hasDeq = true;
    iv.dtype = ge::DT_FLOAT16; iv.filterDtype = ge::DT_INT8; iv.shift1 = 29;
    iv.biasDtype = ge::DT_INT32; iv.yDtype = ge::DT_FLOAT16;
    iv.strides = {1, 1, 1, 1}; iv.pads = {1, 1, 1, 1, 1, 1, 1, 1};
    const TilingResult r = RunTiling(iv);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.data.ho2, 22U);
    EXPECT_EQ(r.data.nwseg, 1U) << "切列在这个形状上是亏的";
    EXPECT_EQ(r.data.chunkTotal, 11U);
    EXPECT_EQ(r.data.blockDim, 6U);
    EXPECT_EQ(r.data.chunksPerCore, 2U);
}

// 第二趟的契约。**geom11 起它不再是「取严格最小值」** —— 那条不变量被两条
// 护栏有意放松了，所以这里钉的是放松之后的那个契约：
//
//   1. 选中的候选必须落在「可接纳最小值」的 2% 并列带内；
//   2. 「可接纳」= 全部 nwseg == 1 的候选，加上那些比最好的 nwseg == 1 便宜
//      >= 20% 的 nwseg > 1 候选（没有合法 nwseg == 1 时 nwseg > 1 无条件可接纳）；
//   3. 滚动档仍是第一级键。
//
// 为什么要放松，见 PickHb 第二趟上面那段注释：这个代价函数在 20 个形状上的
// meas/pred 跨度是 1.38 倍，没有能力分 2% 以内的候选；而给切列定价的两项各自
// 只有 <= 2 个板上点，其中 fixpipe 三系数是不可辨识的。
TEST_F(FusedMultiConv2dTiling, pass_two_pick_stays_in_the_admissible_tie_band)
{
    const int aic = (int)AIC_NUM_5102;
    int checked = 0;
    for (const G::Case& c : G::AllCases()) {
        for (int eb = 1; eb <= 2; ++eb) {
            S::Params p{c.n,       c.ci,      c.hi,    c.wi,    c.cout1, c.cout2, c.kh1, c.kw1,
                        c.stride1, c.stride2, c.padH1, c.padW1, c.padH2, c.padW2, eb};
            p.kh2 = c.kh2;   // 0 = 沿用 conv1 的 kh1/kw1（Case 和 Params 同一条约定）
            p.kw2 = c.kw2;
            p.hasQuantScale1 = eb == 1 ? 1 : 0;
            p.hasQuantScale2 = eb == 1 ? 1 : 0;
            S::Geometry got;
            if (S::PickHb(p, aic, L1_BUDGET_BOARD, got) != S::RJ_OK) {
                continue;
            }
            const int ct1 = p.n * (got.ho2 / (got.hb > 0 ? got.hb : 1));
            if (got.nwseg == 1 && ct1 >= aic && (ct1 % aic) == 0) {
                continue;   // 第一趟就地返回的，不在这条约束里
            }
            ++checked;
            const int gotStage = got.w1Stage + got.w2Stage;
            const int gotBd = (aic < got.chunkTotal) ? aic : got.chunkTotal;
            const long long gotCyc =
                S::CoreCostCycles(got, S::CeilDiv(got.chunkTotal, gotBd));
            // 复算同一个滚动档里 nwseg==1 / nwseg>1 各自的最低代价
            long long nw1Best = -1, nwgBest = -1;
            for (int nw = 1; nw <= aic; ++nw) {
                for (int hb = 1; hb <= got.ho2; ++hb) {
                    S::Geometry alt;
                    if (S::DeriveWith(p, hb, nw, L1_BUDGET_BOARD, alt) != S::RJ_OK) {
                        continue;
                    }
                    if (alt.w1Stage + alt.w2Stage != gotStage) {
                        continue;
                    }
                    const int currentBand = (aic < alt.chunkTotal) ? aic : alt.chunkTotal;
                    const long long cyc =
                        S::CoreCostCycles(alt, S::CeilDiv(alt.chunkTotal, currentBand));
                    if (nw == 1) {
                        if (nw1Best < 0 || cyc < nw1Best) { nw1Best = cyc; }
                    } else {
                        if (nwgBest < 0 || cyc < nwgBest) { nwgBest = cyc; }
                    }
                }
            }
            const bool nwgOk = (nwgBest >= 0) && (nw1Best < 0 || nwgBest * 5 <= nw1Best * 4);
            long long adminMin = -1;
            if (nw1Best >= 0) { adminMin = nw1Best; }
            if (nwgOk && (adminMin < 0 || nwgBest < adminMin)) { adminMin = nwgBest; }
            ASSERT_GT(adminMin, 0) << c.Text() << " eb=" << eb;
            EXPECT_LE(gotCyc, adminMin + adminMin / 50)
                << c.Text() << " eb=" << eb << "：PickHb 选的 hb=" << got.hb
                << " nwseg=" << got.nwseg << " 要 " << gotCyc
                << " 周期，超出了可接纳最小值 " << adminMin << " 的 2% 并列带";
            if (got.nwseg > 1) {
                EXPECT_TRUE(nwgOk)
                    << c.Text() << " eb=" << eb << "：切了列但没过 20% 保证金（"
                    << "nwseg>1 最低 " << nwgBest << "，nwseg==1 最低 " << nw1Best << "）";
            }
        }
    }
    EXPECT_GT(checked, 0) << "一个形状都没走到第二趟 —— 这条测试等于没测";
}

TEST_F(FusedMultiConv2dTiling, a16w8_target_shape_uses_mixed_precision_geometry)
{
    const Invocation iv = MixedTarget();
    const TilingResult r = RunTiling(iv);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    ASSERT_GE(r.rawSize, sizeof(TilingBlob));

    S::Params p{/*n*/1, /*ci*/32, /*hi*/352, /*wi*/640, /*cout1*/64, /*cout2*/64,
                /*kh1*/3, /*kw1*/3, /*stride1*/2, /*stride2*/2,
                /*padH1*/1, /*padW1*/1, /*padH2*/1, /*padW2*/1,
                /*x bytes*/2, /*has dq2*/1, /*weight bytes*/1, /*mid bytes*/1,
                /*bias bytes*/4, /*has q1*/1};
    S::Geometry g;
    ASSERT_EQ(S::PickHb(p, AIC_NUM_5102, L1_BUDGET_BOARD, g), S::RJ_OK);
    EXPECT_EQ(r.data.elemBytes, 2U);
    EXPECT_EQ(r.data.weightElemBytes, 1U);
    EXPECT_EQ(r.data.midElemBytes, 1U);
    EXPECT_EQ(r.data.biasElemBytes, 4U);
    EXPECT_EQ(r.data.c0, 16U);
    EXPECT_EQ(r.data.weightC0, 32U);
    EXPECT_EQ(r.data.midC0, 32U);
    EXPECT_EQ(r.data.ho1, 176U);
    EXPECT_EQ(r.data.wo1, 320U);
    EXPECT_EQ(r.data.ho2, 88U);
    EXPECT_EQ(r.data.wo2, 160U);
    EXPECT_EQ(r.data.q1Addr, (uint32_t)g.q1Addr);
    EXPECT_EQ(r.data.dq2Addr, (uint32_t)g.dq2Addr);
    EXPECT_EQ(r.data.blockDim, 8U);
    EXPECT_GT(r.data.chunksPerCore, 1U) << "must stress same-core buffer/event reuse";
    // Board L1 (1 MiB) can keep a four-output-row full-width band plus both
    // filters and both scale tables resident.  This avoids W halo recompute,
    // keeps one contiguous Dn2Nz per chunk, and gives 22 chunks / 8 cores.
    EXPECT_EQ(r.data.hb, 4U);
    EXPECT_EQ(r.data.nwseg, 1U);
    EXPECT_EQ(r.data.chunkTotal, 22U);
    EXPECT_EQ(r.data.chunksPerCore, 3U);
    EXPECT_EQ(r.data.midRows, 9U);
    EXPECT_EQ(r.data.tileK1, 32U);
    EXPECT_EQ(r.data.tileK2, 32U);
    EXPECT_EQ(r.data.l0bChunks1, 1U);
    // geom13：conv2 的整套权重（align16(cout2) * k2 * 1B）装得进整个 L0B 但装不进
    // 半个，所以从「一段、单缓冲」变成「两段、ping-pong」—— 段数翻倍、总字节不变，
    // 换来的是第二段的 L1->L0B 能压在第一段的 mmad 底下。
    EXPECT_EQ(r.data.l0bChunks2, 2U);
    EXPECT_EQ(r.data.l0bPP1, 0U) << "conv1 只有一段，没有下一段可预灌，PP 必须压平成 0";
    EXPECT_EQ(r.data.l0bPP2, 1U);
    EXPECT_EQ(r.data.l0bSlot1Elems, 0U) << "非 ping-pong 的层，槽间距必须是 0（两个槽号同址）";
    EXPECT_GT(r.data.l0bSlot2Elems, 0U);
    EXPECT_EQ(g.l1Used, 1019904) << "L0B 的分段不该动 L1 的账";
}

// 这条原来叫 per_channel_scale_inputs_are_conditionally_required，查的是
// 「int8 通路不传 q1 / 不传 q2 必须被拒」。**那个前提在恒长改造里消失了**：
// quant list 恒有一层一个实例，「不传」在图上构造不出来（DYNAMIC 输入的实例数
// 不允许为 0，详见 ExpectedInstanceNum 那段）。哪张表会被读现在由 dtype 组合
// 决定，不由「传没传」决定，所以「该传的没传」这类错误整类不存在了。
//
// 留下来仍然有意义的是**长度**：表短了是这组断言里唯一不会自行暴露的错误 ——
// kernel 无论如何都搬固定的字节数，短表会读到隔壁的内存。
TEST_F(FusedMultiConv2dTiling, per_channel_scale_tables_must_have_the_right_length)
{
    // conv1 的表按 cout1。
    Invocation int8ShortQ1 = BaseInt8();
    int8ShortQ1.q1Len = 63;
    EXPECT_EQ(RunTiling(int8ShortQ1).status, ge::GRAPH_FAILED);

    // conv2 的表按 cout2（int8 出口走 q2）。
    Invocation int8ShortQ2 = BaseInt8();
    int8ShortQ2.q2Len = 95;
    EXPECT_EQ(RunTiling(int8ShortQ2).status, ge::GRAPH_FAILED);

    // fp16 出口这条，conv1 的表同样按 cout1。
    Invocation s8f16ShortQ1 = BaseS8F16();
    s8f16ShortQ1.q1Len = 63;
    EXPECT_EQ(RunTiling(s8f16ShortQ1).status, ge::GRAPH_FAILED);

    Invocation mixedShortQ1 = MixedTarget();
    mixedShortQ1.q1Len = 63;
    EXPECT_EQ(RunTiling(mixedShortQ1).status, ge::GRAPH_FAILED);

    // 反过来：全 fp16 通路那两个实例是**占位**，算子不读，所以形状不对也不该拦 ——
    // 拦了就说明占位被当成真表校验了。
    Invocation fp16BadPlaceholder = BaseFp16();
    fp16BadPlaceholder.q1Len = 7;
    fp16BadPlaceholder.q2Len = 7;
    EXPECT_EQ(RunTiling(fp16BadPlaceholder).status, ge::GRAPH_SUCCESS);
}

// 这里原来有一条 rejects_dequant_scale_on_fp16_path：全 fp16 通路传 dequant 表
// 必须被拒。**它的前提也在恒长改造里消失了。** quant list 恒有一层一个实例，
// 全 fp16 通路那两个就是占位张量 —— 「传了表」和「没传表」在图上长得一模一样，
// 构造不出区别。那条通路不读它们（kernel 入口是 if constexpr，编译期剪掉），
// 所以也不存在「悄悄用了错的定标方式」的风险。
//
// 通路的正确性现在由 dtype 组合守：全 fp16 就是 x/filter/y 都 fp16，
// 由 rejects_unsupported_dtype 覆盖。

// 这里原来有一条 rejects_mismatched_output_dtype，查的是
//     a) BaseS8F16 + yDtype=INT8    「带了 dq 表却说 y 是 int8」
//     b) BaseInt8  + yDtype=FLOAT16 「没带 dq 表却说 y 是 fp16」
// **它的前提在新 IR 下消失了，不是被放宽了。** quant list 的两个实例就是
// 「conv1 的表、conv2 的表」，其中哪一张是重量化（VREQ8）、哪一张是反量化
// （VDEQF16）由 dtype 属性决定，不由槽位决定。于是 (a) 恰好就是合法的 int8 通路、
// (b) 恰好就是合法的 s8f16 通路 —— 旧 IR 里那个自相矛盾的输入组合在新 IR 里
// 压根构造不出来。不可表达比「能表达但靠校验拦」更强，所以这是合并的收益；
// 留这段话是因为**悄悄删掉一条拒绝用例**看起来和放松校验没区别。
//
// y 的 dtype 和输入组合之间仍然有约束，仍然有用例守着：
//   rejects_dequant_scale_on_fp16_path  全 fp16 通路不许带定标表
//   rejects_unsupported_dtype           dtype 组合本身不合法
// 新 IR 自己的两条长度约束由下面两条守。

// 四个 list 的实例数都必须正好是层数。多了少了都当非法形状拒 —— 少了会让
// GetDynamicInputShape(ir, 1) 返回 nullptr，错误漂到更远的地方；而 0 个实例根本
// 走不到这里（atc 在选引擎时就报 EZ3002）。
TEST_F(FusedMultiConv2dTiling, rejects_list_with_wrong_instance_count)
{
    Invocation a = BaseInt8();
    a.scaleInstOverride = 1;
    EXPECT_EQ(RunTiling(a).status, ge::GRAPH_FAILED);

    Invocation b = BaseInt8();
    b.biasInstOverride = 1;
    EXPECT_EQ(RunTiling(b).status, ge::GRAPH_FAILED);

    // relu_weight 虽然恒不被读，实例数照样要对 —— 否则「声明了的输入」和
    // 「图里给的张量」就对不上了，而那种错在别处才会暴露。
    Invocation c = BaseInt8();
    c.reluWeightInstOverride = 1;
    EXPECT_EQ(RunTiling(c).status, ge::GRAPH_FAILED);
}

// fixed_shift / relu 给了就必须正好一层一个。**短列表不会被补成缺省** ——
// 那样调用方给的那个值会被悄悄丢掉，而这两个属性写错都不报错：fixed_shift 会让
// 累加器溢出、结果的符号退化成掷硬币；relu 多做一次只是把负数钳成 0。
TEST_F(FusedMultiConv2dTiling, rejects_per_conv_attr_with_wrong_length)
{
    Invocation shortRelu = BaseFp16();
    shortRelu.reluModes = {1};
    EXPECT_EQ(RunTiling(shortRelu).status, ge::GRAPH_FAILED);

    Invocation longRelu = BaseFp16();
    longRelu.reluModes = {1, 1, 1};
    EXPECT_EQ(RunTiling(longRelu).status, ge::GRAPH_FAILED);
}

// relu 真的能逐层关掉 —— 这条钉住「0 = NO_RELU、1 = NORMAL_RELU」这个约定。
TEST_F(FusedMultiConv2dTiling, relu_flags_are_per_conv)
{
    Invocation iv = BaseFp16();
    iv.reluModes = {0, 1};
    const TilingResult r = RunTiling(iv);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.data.relu1, 0U);
    EXPECT_EQ(r.data.relu2, 1U);
}

// relu 的模式 2（SCALAR_RELU）和 3（VECTOR_RELU）要用 relu_weight 那张斜率表，
// kernel 侧还没落地 —— 必须当场拒，**不能静默降级成普通 relu**。降级的话调用方
// 以为自己开了 leaky relu，而算子按斜率 0 算，不报错、只是数值不对。
//
// 这条同时是「relu_weight 这个输入今天恒不被读」的那个门。
TEST_F(FusedMultiConv2dTiling, rejects_relu_modes_that_need_the_slope_table)
{
    for (int64_t mode : {2, 3}) {
        Invocation first = BaseFp16();
        first.reluModes = {mode, 1};
        EXPECT_EQ(RunTiling(first).status, ge::GRAPH_FAILED) << "relu[0] = " << mode;

        Invocation second = BaseFp16();
        second.reluModes = {1, mode};
        EXPECT_EQ(RunTiling(second).status, ge::GRAPH_FAILED) << "relu[1] = " << mode;
    }
}

// 枚举外的值也要拒 —— 不能当成「非 0 即开」。
TEST_F(FusedMultiConv2dTiling, rejects_relu_mode_outside_the_enum)
{
    Invocation iv = BaseFp16();
    iv.reluModes = {4, 1};
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
}

// 从 ExtendConv2d 继承、但还没实现的那七个属性：给了非缺省值必须当场拒。
//
// **静默忽略是这里唯一不能接受的行为** —— 调用方以为自己开了空洞卷积或分组
// 卷积，而算子按 1 算，板上只表现为数值不对。先例是 ExtendConv2d 自己那四个
// 「Must be false」，拦在 CheckExtendConv2DUnsupportCase 里。
TEST_F(FusedMultiConv2dTiling, rejects_reserved_attrs_that_are_not_implemented_yet)
{
    Invocation dil = BaseFp16();
    dil.dilations = {1, 1, 2, 2};
    EXPECT_EQ(RunTiling(dil).status, ge::GRAPH_FAILED) << "dilations";

    Invocation grp = BaseFp16();
    grp.groups = {1,2};
    EXPECT_EQ(RunTiling(grp).status, ge::GRAPH_FAILED) << "groups";

    Invocation fmt = BaseFp16();
    fmt.dataFormat = {0,1};
    EXPECT_EQ(RunTiling(fmt).status, ge::GRAPH_FAILED) << "data_format";

    Invocation off = BaseFp16();
    off.offsetX = {0,3};
    EXPECT_EQ(RunTiling(off).status, ge::GRAPH_FAILED) << "offset_x";

    Invocation rnd = BaseFp16();
    rnd.roundMode = {0,1};
    EXPECT_EQ(RunTiling(rnd).status, ge::GRAPH_FAILED) << "round_mode";

    Invocation pm = BaseFp16();
    pm.padMode = {0,1};
    EXPECT_EQ(RunTiling(pm).status, ge::GRAPH_FAILED) << "pad_mode";

    Invocation hf = BaseFp16();
    hf.enableHf32 = {false,true};
    EXPECT_EQ(RunTiling(hf).status, ge::GRAPH_FAILED) << "enable_hf32";
}

// 反过来：那七个按 IR 缺省值给，必须照样通过。这条看着像废话，但它守的是
// 「加了七个保留属性之后正常通路没被带坏」—— 属性是按位置取的，少算一个位置
// 就会让后面所有属性错位。
TEST_F(FusedMultiConv2dTiling, reserved_attrs_at_their_defaults_do_not_disturb_anything)
{
    const TilingResult r = RunTiling(BaseFp16());
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
}

// bias_mask 能**逐层**开关，不是只有「都带/都不带」两档。
//
// 这条是单独加的，因为 harness 的 `bias: true/false` 是两层一起开关的，
// 0b01 / 0b10 这两档在用例表里走不到。list 恒有两个实例，没被选中的那个算子不读
// —— 所以这里顺便把「未选中的实例形状不对也不该拦」钉住：b2 给了个错长度，
// mask=0b01 时必须照样通过。
TEST_F(FusedMultiConv2dTiling, bias_mask_selects_layers_independently)
{
    // 只有 conv1 带。b2 故意给错长度，证明未选中的实例不参与形状校验。
    Invocation onlyConv1 = BaseFp16();
    onlyConv1.biasMaskOverride = {1, 0};
    onlyConv1.useBiasMaskOverride = true;
    onlyConv1.bias2Len = 7;
    const TilingResult a = RunTiling(onlyConv1);
    ASSERT_EQ(a.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(a.data.hasBias1, 1U);
    EXPECT_EQ(a.data.hasBias2, 0U);

    // 只有 conv2 带。
    Invocation onlyConv2 = BaseFp16();
    onlyConv2.biasMaskOverride = {0, 1};
    onlyConv2.useBiasMaskOverride = true;
    onlyConv2.bias1Len = 7;
    const TilingResult b = RunTiling(onlyConv2);
    ASSERT_EQ(b.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(b.data.hasBias1, 0U);
    EXPECT_EQ(b.data.hasBias2, 1U);

    // 反过来：被选中的那个形状不对，必须拦。
    Invocation badSelected = BaseFp16();
    badSelected.biasMaskOverride = {1, 0};
    badSelected.useBiasMaskOverride = true;
    badSelected.bias1Len = 7;
    EXPECT_EQ(RunTiling(badSelected).status, ge::GRAPH_FAILED);
}

// bias_mask 的长度必须正好等于层数。
//
// 上一版它是 Int 位掩码，这条测的是「超出层数的位」（0b100 指第三层）；换成
// ListBool 之后同一件事就是长度不对。多一项 = 给了不存在的那层开 bias，少一项 =
// 有一层没说 —— 两种都不能静默放过：补缺省会让调用方给的值被悄悄丢掉，而
// bias 多加少加一次都不报错，只是数值不对。
TEST_F(FusedMultiConv2dTiling, rejects_bias_mask_with_wrong_length)
{
    Invocation tooLong = BaseFp16();
    tooLong.biasMaskOverride = {1, 1, 1}; // 第三层，不存在
    tooLong.useBiasMaskOverride = true;
    EXPECT_EQ(RunTiling(tooLong).status, ge::GRAPH_FAILED);

    Invocation tooShort = BaseFp16();
    tooShort.biasMaskOverride = {1};
    tooShort.useBiasMaskOverride = true;
    EXPECT_EQ(RunTiling(tooShort).status, ge::GRAPH_FAILED);

    Invocation empty = BaseFp16();
    empty.biasMaskOverride = {};
    empty.useBiasMaskOverride = true;
    EXPECT_EQ(RunTiling(empty).status, ge::GRAPH_FAILED);
}

// 表短了是唯一不会自行暴露的 shape 错误 —— kernel 无论如何都搬固定的字节数。
TEST_F(FusedMultiConv2dTiling, rejects_short_dequant_scale_table)
{
    Invocation iv = BaseS8F16();
    iv.deqLen = 64; // cout2 是 96
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
}

// bias 是可选输入：不传时 tiling 必须照样成功，并把 hasBias 置 0。
TEST_F(FusedMultiConv2dTiling, bias_is_optional)
{
    Invocation iv = BaseFp16();
    iv.hasBias = false;
    const TilingResult r = RunTiling(iv);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.data.hasBias1, 0U);
    EXPECT_EQ(r.data.hasBias2, 0U);
}

// dtype / bias_mask 仍必填；省略整个属性表必须被拒。
TEST_F(FusedMultiConv2dTiling, rejects_node_without_required_attrs)
{
    Invocation iv = BaseFp16();
    iv.withAttrs = false;
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
}

// GE 会把 IR 缺省值填进 RuntimeAttrs。验证该缺省几何在 host 下发的两层参数
// 和输出尺寸中均得到正确应用；ONNX parser UT 另外覆盖整项属性省略。
TEST_F(FusedMultiConv2dTiling, geometry_defaults_apply_unit_stride_and_zero_padding_to_both_convs)
{
    G::Case c{"geometry_defaults", 1, 32, 8, 9, 64, 96, 3, 3,
              /*s1*/1, /*s2*/1, /*pH1*/0, /*pW1*/0, /*pH2*/0, /*pW2*/0, true, true};
    Invocation iv = FromCase(c, 2);
    iv.strides = {1, 1, 1, 1};
    iv.pads = {0, 0, 0, 0, 0, 0, 0, 0};
    const TilingResult r = RunTiling(iv);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.data.stride1, 1U);
    EXPECT_EQ(r.data.stride2, 1U);
    EXPECT_EQ(r.data.padH1, 0U);
    EXPECT_EQ(r.data.padW1, 0U);
    EXPECT_EQ(r.data.padH2, 0U);
    EXPECT_EQ(r.data.padW2, 0U);
    EXPECT_EQ(r.data.ho1, 6U);
    EXPECT_EQ(r.data.wo1, 7U);
    EXPECT_EQ(r.data.ho2, 4U);
    EXPECT_EQ(r.data.wo2, 5U);
}

TEST_F(FusedMultiConv2dTiling, rejects_malformed_explicit_strides_instead_of_defaulting)
{
    const std::vector<std::vector<int64_t>> invalid = {
        {}, {1}, {1, 2, 3}, {0, 1}, {1, -1},
        {1, static_cast<int64_t>(std::numeric_limits<int>::max()) + 1}};
    for (const auto& value : invalid) {
        Invocation iv = BaseFp16();
        iv.strides = value;
        EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED) << "strides length=" << value.size();
    }
}

TEST_F(FusedMultiConv2dTiling, rejects_malformed_explicit_pads_instead_of_defaulting)
{
    const std::vector<std::vector<int64_t>> invalid = {
        {}, {0}, {0, 0, 0}, {0, 0, 0, 0, 0}, {-1, 0},
        {0, 0, 0, static_cast<int64_t>(std::numeric_limits<int>::max()) + 1}};
    for (const auto& value : invalid) {
        Invocation iv = BaseFp16();
        iv.pads = value;
        EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED) << "pads length=" << value.size();
    }
}

// Missing private metadata uses the same defaults as PrivateAttr registration;
// public relu retains its IR default. Public/private positions must not overlap.
TEST_F(FusedMultiConv2dTiling, optional_attrs_default_to_zero)
{
    Invocation iv = BaseFp16();
    iv.shift1 = DEFAULT_FIXED_SHIFT_UT;
    iv.shift2 = DEFAULT_FIXED_SHIFT_UT;
    iv.withPrivateAttrs = false;
    iv.reluModes = {1, 1};
    const TilingResult r = RunTiling(iv);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.data.fixedShift1, 0U) << "registered default is zero";
    EXPECT_EQ(r.data.fixedShift2, 0U);
    EXPECT_EQ(r.data.relu1, 1U) << "relu 缺省为开 —— 这个算子本身就是 conv+relu 的融合";
    EXPECT_EQ(r.data.relu2, 1U);
}

// pads 允许长度 2（H/W 同值）。非方核要用长度 4 的那种，上面的用例表里有。
TEST_F(FusedMultiConv2dTiling, rejects_legacy_short_padding)
{
    Invocation iv = BaseFp16();
    iv.pads = {1, 1};
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
}

// Each logical filter carries its own kernel dimensions; no kernel attribute is needed.
TEST_F(FusedMultiConv2dTiling, origin_shapes_define_two_different_kernels)
{
    // conv1 1x1 无 pad，conv2 3x3 pad 1 —— 两层的核、pad 全不一样。
    G::Case c{"1x1>3x3", 1, 32, 64, 64, 64, 96, /*kh1*/1, /*kw1*/1,
              /*s1*/1, /*s2*/1, /*pH1*/0, /*pW1*/0, /*pH2*/1, /*pW2*/1,
              /*bias*/true, /*relu*/true, /*kh2*/3, /*kw2*/3};
    const Invocation iv = FromCase(c, 1);
    const TilingResult r = RunTiling(iv);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS) << c.Text();
    EXPECT_EQ(r.data.kh1, 1U);
    EXPECT_EQ(r.data.kw1, 1U);
    EXPECT_EQ(r.data.kh2, 3U);
    EXPECT_EQ(r.data.kw2, 3U);
    // 两层的输出尺寸各按自己的核算。conv1 1x1 无 pad 不缩，conv2 3x3 pad 1 不缩。
    EXPECT_EQ(r.data.ho1, 64U);
    EXPECT_EQ(r.data.wo1, 64U);
    EXPECT_EQ(r.data.ho2, 64U);
    EXPECT_EQ(r.data.wo2, 64U);
    // 矩阵乘的 K：conv1 只有一个抽头，conv2 有九个。**写串了这两个数会对调。**
    EXPECT_EQ(r.data.k1, 32U * 1U * 1U);
    EXPECT_EQ(r.data.k2, 64U * 3U * 3U);


}

// **哪一个窗口用哪一层的核。** 这是两层核分开之后唯一真正会写错的地方，而写错的
// 后果是静默错数：窗口少一行就少算一圈，多一行就读到上一个 band 的残留。
//
// 四个公式各自归属哪一层：
//   midRows = stride2*(hb-1) + kh2      一个 band 要几行 mid  —— **conv2**
//   xRows   = stride1*(midRows-1) + kh1 要灌几行 x            —— **conv1**
//   wSubMax = (wseg-1)*stride2 + kw2                          —— **conv2**
//   wInMax  = (wSubMax-1)*stride1 + kw1                       —— **conv1**
//
// 下面两个形状都是**故意挑的**：把 kh1 和 kh2 对调之后，midRows 和 xRows 至少有
// 一个会变。只验「和自己算的一样」是验不出对调的（那会两边一起错）。
TEST_F(FusedMultiConv2dTiling, mixed_kernel_windows_use_the_right_layer)
{
    {
        // conv1 1x1 / conv2 3x3。conv1 没有 halo：xRows == midRows。
        S::Params p{/*n*/1, /*ci*/128, /*hi*/44, /*wi*/80, /*cout1*/128, /*cout2*/128,
                    /*kh1*/1, /*kw1*/1, /*stride1*/1, /*stride2*/1,
                    /*padH1*/0, /*padW1*/0, /*padH2*/1, /*padW2*/1, /*x bytes*/2};
        p.kh2 = 3;
        p.kw2 = 3;
        S::Geometry g;
        ASSERT_EQ(S::DeriveWith(p, /*hb*/2, /*nwseg*/1, L1_BUDGET_BOARD, g), S::RJ_OK);
        EXPECT_EQ(g.ho1, 44);
        EXPECT_EQ(g.wo1, 80);
        EXPECT_EQ(g.ho2, 44);
        EXPECT_EQ(g.wo2, 80);
        EXPECT_EQ(g.midRows, 4) << "midRows 该用 conv2 的 kh2=3（1*(2-1)+3）";
        EXPECT_EQ(g.xRows, 4) << "xRows 该用 conv1 的 kh1=1（1*(4-1)+1）";
        EXPECT_EQ(g.wSubMax, 80) << "wSubMax 该用 conv2 的 kw2";
        EXPECT_EQ(g.wInMax, 80) << "wInMax 该用 conv1 的 kw1";
        EXPECT_EQ(g.k1, 128 * 1 * 1);
        EXPECT_EQ(g.k2, 128 * 3 * 3);
        // 这条是全 fp16 通路，权重的 C0 是 16（32 字节 / 2 字节），不是 32。
        // FRACTAL_Z 的 K 维 = (通道 / weightC0) * 本层的 kh * kw。
        EXPECT_EQ(g.weightC0, 16);
        EXPECT_EQ(g.fz1K, (128 / 16) * 1 * 1);
        EXPECT_EQ(g.fz2K, (128 / 16) * 3 * 3);
    }
    {
        // 反过来：conv1 3x3 / conv2 1x1。conv2 没有 halo：midRows == hb。
        S::Params p{/*n*/1, /*ci*/32, /*hi*/32, /*wi*/32, /*cout1*/32, /*cout2*/32,
                    /*kh1*/3, /*kw1*/3, /*stride1*/1, /*stride2*/1,
                    /*padH1*/1, /*padW1*/1, /*padH2*/0, /*padW2*/0, /*x bytes*/1};
        p.kh2 = 1;
        p.kw2 = 1;
        S::Geometry g;
        ASSERT_EQ(S::DeriveWith(p, /*hb*/4, /*nwseg*/1, L1_BUDGET_BOARD, g), S::RJ_OK);
        EXPECT_EQ(g.ho1, 32);
        EXPECT_EQ(g.ho2, 32);
        EXPECT_EQ(g.midRows, 4) << "conv2 是 1x1，一个 band 只要 hb 行 mid";
        EXPECT_EQ(g.xRows, 6) << "conv1 是 3x3，4 行 mid 要 6 行 x（1*(4-1)+3）";
        EXPECT_EQ(g.k1, 32 * 3 * 3);
        EXPECT_EQ(g.k2, 32 * 1 * 1);
    }
}

// ===========================================================================
// 2. 拒绝那半 —— 这是承重的。
// ===========================================================================

TEST_F(FusedMultiConv2dTiling, rejects_flattened_x)
{
    Invocation iv = BaseFp16();
    iv.x = {32 * 288 * 112}; // 一维，元素数正确
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
}

TEST_F(FusedMultiConv2dTiling, rejects_wrong_fractal_z)
{
    Invocation iv = BaseFp16();
    iv.f1[3] = 32; // fp16 的 C0 是 16，32 是 int8 那一套
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
}

TEST_F(FusedMultiConv2dTiling, rejects_wrong_output_shape)
{
    Invocation iv = BaseFp16();
    iv.y[2] += 1;
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
}

// bias 表短了是唯一不会自行暴露的 shape 错误 —— kernel 无论如何都搬固定的字节数。
TEST_F(FusedMultiConv2dTiling, rejects_short_bias_table)
{
    Invocation iv = BaseFp16();
    iv.bias2Len = 64; // 应该是 96
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
}

// Regression for actual AscendC static compilation, which injects an attribute
// absent from the public IR. Without its slot, fp16 serialized shifts were 0/42
// and A16W8 used 2/42 even though graph attrs still showed 42/42 and 29.
TEST_F(FusedMultiConv2dTiling, sdk_reserved_slot_precedes_private_shift_defaults)
{
    const TilingResult fp16 = RunTiling(BaseFp16());
    ASSERT_EQ(fp16.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(fp16.data.fixedShift1, 42U);
    EXPECT_EQ(fp16.data.fixedShift2, 42U);
    const TilingResult a16w8 = RunTiling(MixedTarget());
    ASSERT_EQ(a16w8.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(a16w8.data.fixedShift1, 29U);
    EXPECT_EQ(a16w8.data.fixedShift2, 42U);
}

// The native SDK may append registry-private defaults after the static prefix.
TEST_F(FusedMultiConv2dTiling, preserves_private_prefix_with_trailing_runtime_attrs)
{
    Invocation iv = BaseFp16();
    iv.withTrailingRuntimeAttrs = true;
    iv.shift1 = 34;
    iv.shift2 = 37;
    const TilingResult fp16 = RunTiling(iv);
    ASSERT_EQ(fp16.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(fp16.data.fixedShift1, 34U);
    EXPECT_EQ(fp16.data.fixedShift2, 37U);
    iv = MixedTarget();
    iv.withTrailingRuntimeAttrs = true;
    iv.shift1 = 27;
    const TilingResult mixed = RunTiling(iv);
    ASSERT_EQ(mixed.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(mixed.data.fixedShift1, 27U);
}

TEST_F(FusedMultiConv2dTiling, rejects_static_layout_without_sdk_reserved_slot)
{
    Invocation legacy = BaseFp16();
    legacy.withSdkReservedAttr = false; // missing SDK reserved slot
    EXPECT_EQ(RunTiling(legacy).status, ge::GRAPH_FAILED);
    legacy.withPrivateAttrs = false; // public12 alone is not a static layout either
    EXPECT_EQ(RunTiling(legacy).status, ge::GRAPH_FAILED);
}

TEST_F(FusedMultiConv2dTiling, private_shift_registration_preserves_order_and_defaults)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedMultiConv2d");
    ASSERT_NE(impl, nullptr);
    ASSERT_EQ(impl->private_attrs.size(), 1U);
    EXPECT_STREQ(impl->private_attrs[0].first.GetString(), "fixed_shift_value");
    const auto* shifts = impl->private_attrs[0].second.Get<std::vector<int64_t>>();
    ASSERT_NE(shifts, nullptr);
    EXPECT_EQ(*shifts, (std::vector<int64_t>{0,0}));
}

TEST_F(FusedMultiConv2dTiling, private_shift_overrides_reach_each_layer)
{
    Invocation fp16 = BaseFp16();
    fp16.shift1 = 34;
    fp16.shift2 = 37;
    const TilingResult fp16Result = RunTiling(fp16);
    ASSERT_EQ(fp16Result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(fp16Result.data.fixedShift1, 34U);
    EXPECT_EQ(fp16Result.data.fixedShift2, 37U);

    Invocation mixed = MixedTarget();
    mixed.shift2 = 37;
    mixed.shift1 = 27;
    const TilingResult mixedResult = RunTiling(mixed);
    ASSERT_EQ(mixedResult.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(mixedResult.data.fixedShift1, 27U);
    EXPECT_EQ(mixedResult.data.fixedShift2, 37U);
}

TEST_F(FusedMultiConv2dTiling, private_shift_rejects_malformed_lists)
{
    for (const auto& shifts : {std::vector<int64_t>{34}, std::vector<int64_t>{34, 37, 42}}) {
        Invocation iv = BaseFp16();
        iv.useFixedShiftOverride = true;
        iv.fixedShiftOverride = shifts;
        EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
    }
}

TEST_F(FusedMultiConv2dTiling, private_a16w8_shift_preserves_29_bit_range)
{
    for (int64_t shift : {int64_t{-1}, int64_t{30}}) {
        Invocation iv = MixedTarget();
        iv.shift1 = shift;
        EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
    }
    Invocation iv = MixedTarget();
    iv.withPrivateAttrs = false;
    const TilingResult result = RunTiling(iv);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.data.fixedShift1, 0U);
    EXPECT_EQ(result.data.fixedShift2, 0U);
}

TEST_F(FusedMultiConv2dTiling, rejects_out_of_range_fixed_shift)
{
    Invocation iv = BaseFp16();
    iv.shift1 = S::FIX_SHIFT_LEN_A16W16 + 1;
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
}

// 这个算子只在 MC62 上跑。除了 __NPU_ARCH__ 其它都一样的平台也必须被拒 ——
// 编译期那道门在 op_kernel/arch35/*.h 的 #error，这里是运行期那一半。
TEST_F(FusedMultiConv2dTiling, rejects_non_5102_platform)
{
    Invocation iv = BaseFp16();
    iv.npuArch = "3510";
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
}

// 支持的形状范围就是「conv1 的一个 band 连同两套权重装得进 L1」。装不下的必须在
// tiling 阶段被拒，而不是上板报一条什么都不说明的 MTE 异常。
TEST_F(FusedMultiConv2dTiling, rejects_shape_that_does_not_fit_l1)
{
    // **L1 的下界变了。** 权重按 L0B 段滚动进来之后（shape.h 的 w1Stage / w2Stage），
    // 「w1 + w2 加起来超过 1 MB」不再是拒绝的理由 —— L1 里只放两个段，而一个段
    // 本来就装得进 L0B（64 KiB），所以两个环加起来最多 256 KiB。于是溢出只可能
    // 来自 fm + mid。
    //
    // 这个用例因此换成了 fm 主导的：ci=512 的 8x2048，3x3 全分辨率。hb 压到 1、
    // 列切到 nwseg 上限（min(aicNum, wo2)）之后 fm 仍然超过 1 MB，谁也救不了。
    G::Case c{"fm too big", 1, 512, 8, 2048, 512, 512, 3, 3, 1, 1, 1, 1, 1, 1, true, true};
    Invocation iv = FromCase(c, 2);
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
    // 共用头必须给出同样的判断 —— 两边分家的话 tiling 会放行 kernel 排不下的几何。
    S::Params p{c.n,       c.ci,      c.hi,    c.wi,    c.cout1, c.cout2, c.kh1, c.kw1,
                c.stride1, c.stride2, c.padH1, c.padW1, c.padH2, c.padW2, 2};
    p.kh2 = c.kh2;   // 0 = 沿用 conv1 的 kh1/kw1（Case 和 Params 同一条约定）
    p.kw2 = c.kw2;
    S::Geometry g;
    EXPECT_EQ(S::PickHb(p, AIC_NUM_5102, L1_BUDGET_BOARD, g), S::RJ_L1);
}

// 「通道数拉满 -> 一定拒」这条**翻转了**，而翻转本身值得钉住。
//
// ci=512 的 128x128、cout1 = cout2 = 512、7x7：w1 = w2 = 512*512*49 = 12.8 MB，
// 整套常驻连想都不用想。但 L0B 只需要一段，而 tiling 现在会把权重折成 196 段
// （int8）或 392 段（fp16）、L1 里只留两个段的环，于是这个形状**成立**：
//   eb=1  hb=16 nwseg=7 chunkTotal=56  tileK=128  l0bChunks=196  l1Used=992,256
//   eb=2  hb=4  nwseg=7 chunkTotal=224 tileK=64   l0bChunks=392  l1Used=1,028,096
// 代价是权重要从 GM 重读很多遍 —— 这个形状的算术强度低到融合基本没有意义，
// 真机上大概率不该走这条通路。但「装不下」和「不划算」是两件事，tiling 只管前者。
//
// 留着它是因为哪天有人把段滚动去掉，这里会立刻红。
TEST_F(FusedMultiConv2dTiling, accepts_huge_weights_by_streaming_them)
{
    G::Case c{"huge weights", 1, 512, 128, 128, 512, 512, 7, 7, 1, 1, 3, 3, 3, 3, true, true};
    for (int eb = 1; eb <= 2; ++eb) {
        S::Params p{c.n,       c.ci,      c.hi,    c.wi,    c.cout1, c.cout2, c.kh1, c.kw1,
                    c.stride1, c.stride2, c.padH1, c.padW1, c.padH2, c.padW2, eb};
        p.kh2 = c.kh2;   // 0 = 沿用 conv1 的 kh1/kw1（Case 和 Params 同一条约定）
        p.kw2 = c.kw2;
        S::Geometry g;
        ASSERT_EQ(S::PickHb(p, AIC_NUM_5102, L1_BUDGET_BOARD, g), S::RJ_OK) << "eb=" << eb;
        // 必须是靠滚动成立的，不是靠别的什么 —— 两套权重都得是滚动的。
        EXPECT_EQ(g.w1Stage, 1) << "eb=" << eb;
        EXPECT_EQ(g.w2Stage, 1) << "eb=" << eb;
        EXPECT_GT(g.l0bChunks1, 1) << "eb=" << eb;
        EXPECT_LE(g.l1Used, L1_BUDGET_BOARD) << "eb=" << eb;
    }
}

// 曾经的「M 的 16 对齐」硬约束**现在不存在了**。
//
// 上一版 conv2 每个子块的 rows*wo2 必须是 16 的倍数、而 hb 又要整除 ho2，
// ho2 = wo2 = 14 时两者无解（14 的因子里没有 8 的倍数），只能拒绝。M 切到行内
// 之后这条约束整个消失 —— 这个用例从「必须拒绝」翻转成「必须接受」。
//
// 留着它是因为翻转本身值得钉住：哪天有人把行粒度改回来，这里会立刻红。
TEST_F(FusedMultiConv2dTiling, accepts_shape_that_used_to_fail_m_alignment)
{
    G::Case c{"14x14", 1, 32, 28, 28, 32, 32, 3, 3, 1, 2, 1, 1, 1, 1, true, true};
    Invocation iv = FromCase(c, 2);
    const TilingResult r = RunTiling(iv);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS) << "ho2 = wo2 = 14，行粒度时代无解，现在应该能跑";
    EXPECT_EQ(r.data.wo2, 14U);
}

// 超宽 fmap：1790 宽、只有 5 行，conv2 出 2 个通道。
//
// 这个形状把三条以前的硬约束一次踩全了，现在应该全部通过：
//   1. 一行 conv1 输出（1788 个位置 x 64 通道）装不进 L0C —— 按行切必然无解，
//      切到行内之后一块 1024 个位置，6 块搞定。
//   2. gran1 = 16/gcd(1788,16) = 4，而 ho1 只有 3 行 —— 行粒度时代 3 % 4 != 0，
//      死路一条。现在没有行粒度这回事。
//   3. cout2 = 2 不是 16 的整数倍。而且 filter2 的 FRACTAL_Z 是 [18,1,16,32]，
//      N 方向补齐到了 16 —— 光看 filter 分不出 cout2 是 1 还是 16，必须从 y 取。
TEST_F(FusedMultiConv2dTiling, accepts_very_wide_fmap_with_narrow_cout2)
{
    Invocation iv;
    iv.x = {1, 64, 5, 1790};
    iv.f1 = {18, 4, 16, 32};   // FRACTAL_Z of [64, 64, 3, 3]
    iv.f2 = {18, 1, 16, 32};   // FRACTAL_Z of [ 2, 64, 3, 3]，N 补齐到 16
    iv.y = {1, 2, 1, 256};
    iv.bias1Len = 64;
    iv.bias2Len = 2;
    iv.hasBias = true;
    iv.hasQ1 = true;
    iv.q1Len = 64;
    iv.hasQ2 = true;
    iv.q2Len = 2;
    iv.dtype = ge::DT_INT8;
    iv.biasDtype = ge::DT_INT32;

    iv.strides = {1, 1, 7, 7};
    iv.pads = {0, 0, 0, 0, 0, 0, 0, 0};
    const TilingResult r = RunTiling(iv);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.data.cout2, 2U) << "cout2 必须从 y 取；按 fz2N*16 推会得到 16";
    EXPECT_EQ(r.data.wo1, 1788U);
    EXPECT_EQ(r.data.ho2, 1U);
    EXPECT_EQ(r.data.wo2, 256U);
    // 一块装不下一整行 —— 这正是「切到行内」要解决的。
    EXPECT_LT(r.data.mMax1, r.data.wo1) << "M 子块上限还比一行宽的话，这个用例什么都没验";
}

// 同一个形状换成 int8 进 / fp16 出。
TEST_F(FusedMultiConv2dTiling, very_wide_fmap_with_dequant_to_fp16)
{
    Invocation iv;
    iv.x = {1, 64, 5, 1790};
    iv.f1 = {18, 4, 16, 32};
    iv.f2 = {18, 1, 16, 32};
    iv.y = {1, 2, 1, 256};
    iv.bias1Len = 64;
    iv.bias2Len = 2;
    iv.hasBias = true;
    iv.hasQ1 = true;
    iv.q1Len = 64;
    iv.hasQ2 = false;
    iv.hasDeq = true;
    iv.deqLen = 2;
    iv.dtype = ge::DT_INT8;
    iv.biasDtype = ge::DT_INT32;

    iv.strides = {1, 1, 7, 7};
    iv.pads = {0, 0, 0, 0, 0, 0, 0, 0};
    const TilingResult r = RunTiling(iv);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.data.cout2, 2U);
}

// dtype 只支持 fp16 和 int8 两条。
TEST_F(FusedMultiConv2dTiling, rejects_unsupported_dtype)
{
    Invocation iv = BaseFp16();
    iv.dtype = ge::DT_FLOAT;
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
}

TEST_F(FusedMultiConv2dTiling, logical_shape_disambiguates_identical_fractal_z_storage)
{
    G::Case narrow{"1x9", 1, 32, 20, 30, 64, 2, 1, 9,
                   1, 1, 0, 4, 0, 4, true, true};
    G::Case square{"3x3", 1, 32, 20, 30, 64, 2, 3, 3,
                   1, 1, 1, 1, 1, 1, true, true};
    const auto n = FromCase(narrow, 1);
    const auto s = FromCase(square, 1);
    ASSERT_EQ(n.f1, s.f1);
    ASSERT_EQ(n.f2, s.f2);
    const auto nr = RunTiling(n);
    const auto sr = RunTiling(s);
    ASSERT_EQ(nr.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(sr.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(nr.data.kh1, 1U); EXPECT_EQ(nr.data.kw1, 9U);
    EXPECT_EQ(sr.data.kh1, 3U); EXPECT_EQ(sr.data.kw1, 3U);
    EXPECT_EQ(nr.data.cout2, 2U); EXPECT_EQ(sr.data.cout2, 2U);
}

TEST_F(FusedMultiConv2dTiling, rejects_inconsistent_filter_origin_and_storage)
{
    auto iv = BaseFp16();
    iv.filterOriginFormat = ge::FORMAT_ND;
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
    iv = BaseFp16();
    iv.filterStorageFormat = ge::FORMAT_ND;
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
    iv = BaseFp16();
    iv.f1Origin[1] -= 1;
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
    iv = BaseFp16();
    iv.f2Origin[1] -= 1;
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
    iv = BaseFp16();
    iv.f1Origin[2] = 1; // Origin says 1x3, physical K still contains 3x3 weights.
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
}

TEST_F(FusedMultiConv2dTiling, rejects_unrepresentable_padded_extents_before_shared_geometry)
{
    for (const auto& pads : std::vector<std::vector<int64_t>>{
            {std::numeric_limits<int>::max(), std::numeric_limits<int>::max(), 0,0,0,0,0,0},
            {0,0,std::numeric_limits<int>::max(),std::numeric_limits<int>::max(),0,0,0,0}}) {
        Invocation iv = BaseFp16();
        iv.pads = pads;
        EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
    }
}

TEST_F(FusedMultiConv2dTiling, primary_fractal_z_format_accepts_subformat_and_rejects_c04)
{
    Invocation iv = BaseFp16();
    iv.filterStorageFormat = static_cast<ge::Format>(ge::GetFormatFromSub(ge::FORMAT_FRACTAL_Z, 1));
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_SUCCESS);
    iv.filterStorageFormat = ge::FORMAT_FRACTAL_Z_C04;
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
}


TEST_F(FusedMultiConv2dTiling, required_optional_and_private_attribute_positions_are_independent)
{
    EXPECT_EQ(FusedMultiConv2dAttrs::ATTR_DTYPE, 1U);
    EXPECT_EQ(FusedMultiConv2dAttrs::ATTR_BIAS_MASK, 0U);
    EXPECT_EQ(FusedMultiConv2dAttrs::ATTR_STRIDES, 2U);
    EXPECT_EQ(FusedMultiConv2dAttrs::ATTR_PADS, 3U);
    EXPECT_EQ(FusedMultiConv2dAttrs::ATTR_DILATIONS, 4U);
    EXPECT_EQ(FusedMultiConv2dAttrs::ATTR_ENABLE_HF32, 10U);
    EXPECT_EQ(FusedMultiConv2dAttrs::ATTR_ENABLE_RELU, 11U);
    EXPECT_EQ(FusedMultiConv2dAttrs::PUBLIC_ATTR_COUNT, 12U);
    EXPECT_EQ(FusedMultiConv2dAttrs::ATTR_ASCENDC_OP_PARA_SIZE, 12U);
    EXPECT_EQ(FusedMultiConv2dAttrs::ATTR_FIXED_SHIFT, 13U);
    EXPECT_EQ(FusedMultiConv2dAttrs::RUNTIME_ATTR_COUNT, 14U);
    G::Case c{"ordered_attrs", 1, 32, 8, 9, 64, 96, 3, 3,
              2, 2, 1, 1, 1, 1, true, false};
    Invocation iv = FromCase(c, 2);
    iv.useBiasMaskOverride = true;
    iv.biasMaskOverride = {false, true};
    iv.reluModes = {1, 0};
    iv.shift1 = 34;
    iv.shift2 = 37;
    const auto result = RunTiling(iv);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.data.stride1, 2U);
    EXPECT_EQ(result.data.stride2, 2U);
    EXPECT_EQ(result.data.padH1, 1U);
    EXPECT_EQ(result.data.padH2, 1U);
    EXPECT_EQ(result.data.hasBias1, 0U);
    EXPECT_EQ(result.data.hasBias2, 1U);
    EXPECT_EQ(result.data.relu1, 1U);
    EXPECT_EQ(result.data.relu2, 0U);
    EXPECT_EQ(result.data.fixedShift1, 34U);
    EXPECT_EQ(result.data.fixedShift2, 37U);
}

TEST_F(FusedMultiConv2dTiling, rejects_unequal_strides_and_asymmetric_padding)
{
    for (auto strides : {std::vector<int64_t>{1,2,2,2}, {1,1,2,3}, {0,0,1,1}}) {
        auto iv = BaseFp16(); iv.strides = strides;
        EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
    }
    for (size_t i = 0; i < 8; ++i) {
        auto iv = BaseFp16(); iv.pads = std::vector<int64_t>(8, 1); iv.pads[i] = 0;
        EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
    }
}
TEST_F(FusedMultiConv2dTiling, rejects_reserved_lists_with_wrong_length)
{
    auto iv = BaseFp16(); iv.dilations = {1,1,1,1};
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
    iv = BaseFp16(); iv.groups = {1};
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
    iv = BaseFp16(); iv.offsetX = {0};
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
    iv = BaseFp16(); iv.enableHf32 = {false};
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
}

TEST_F(FusedMultiConv2dTiling, mapped_enum_lists_default_to_zero_and_preserve_geometry)
{
    const auto result = RunTiling(BaseFp16());
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.data.stride1, 1U);
    EXPECT_EQ(result.data.stride2, 2U);
    EXPECT_EQ(result.data.padH1, 1U);
    EXPECT_EQ(result.data.padW1, 1U);
}

TEST_F(FusedMultiConv2dTiling, mapped_enum_lists_reject_bad_lengths_and_each_layer_mode)
{
    for (int attr = 0; attr < 3; ++attr) {
        const int maxCode = attr == 2 ? 5 : 1;
        for (auto values : {std::vector<int64_t>{}, {0}, {0,0,0}}) {
            auto iv = BaseFp16();
            if (attr == 0) { iv.dataFormat = values; }
            if (attr == 1) { iv.roundMode = values; }
            if (attr == 2) { iv.padMode = values; }
            EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
        }
        for (int code = -1; code <= maxCode + 1; ++code) {
            if (code == 0) { continue; }
            for (size_t layer = 0; layer < 2; ++layer) {
                auto iv = BaseFp16(); std::vector<int64_t> values{0,0}; values[layer] = code;
                if (attr == 0) { iv.dataFormat = values; }
                if (attr == 1) { iv.roundMode = values; }
                if (attr == 2) { iv.padMode = values; }
                EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED) << "attr=" << attr << " layer=" << layer << " code=" << code;
            }
        }
    }
}

TEST_F(FusedMultiConv2dTiling, public_enum_mapping_distinguishes_notset_from_unknown)
{
    using namespace FusedMultiConv2dAttrs;
    EXPECT_STREQ(MappedEnumValueName(ATTR_DATA_FORMAT, 0), "NCHW");
    EXPECT_STREQ(MappedEnumValueName(ATTR_DATA_FORMAT, 1), "NHWC");
    EXPECT_STREQ(MappedEnumValueName(ATTR_ROUND_MODE, 0), "rint");
    EXPECT_STREQ(MappedEnumValueName(ATTR_ROUND_MODE, 1), "round");
    const char* modes[] = {"SPECIFIC", "SAME", "VALID", "SAME_UPPER", "SAME_LOWER", "NOTSET"};
    for (int64_t i = 0; i < 6; ++i) { EXPECT_STREQ(MappedEnumValueName(ATTR_PAD_MODE, i), modes[i]); }
    EXPECT_EQ(static_cast<int64_t>(PadMode::NOTSET), 5);
    EXPECT_EQ(MappedEnumValueName(ATTR_PAD_MODE, -1), nullptr);
    EXPECT_EQ(MappedEnumValueName(ATTR_PAD_MODE, 6), nullptr);
}
