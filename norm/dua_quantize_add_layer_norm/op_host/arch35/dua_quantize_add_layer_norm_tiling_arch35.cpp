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
 * \file dua_quantize_add_layer_norm_tiling_arch35.cpp
 * \brief Host-side tiling for DuaQuantizeAddLayerNorm on arch35
 */
#include <string>

#include "dua_quantize_add_layer_norm_tiling_arch35.h"
#include "../../op_kernel/arch35/dua_quantize_add_layer_norm_tiling_data.h"   // 与 kernel 共用 TilingData 结构
#include "../../op_kernel/arch35/dua_quantize_add_layer_norm_struct.h"        // GET_TPL_TILING_KEY / MUL_MODE_AXIS
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "op_common/op_host/util/platform_util.h"   // Ops::Base::GetUbBlockSize/GetCacheLineSize/GetVRegSize
#include "op_common/log/log.h"                      // OP_LOGE_FOR_* 结构化预定义错误码（EZ00xx）
#include "graph/utils/type_utils.h"                 // ge::TypeUtils::DataTypeToSerialString / FormatToSerialString

namespace optiling {

namespace {
// 固定 cacheBuf 字节数：与 kernel 侧 base.h/group.h 的 InitBuffer(cacheBuf_, td->cacheBufUbSize) 消费点
// 必须严格一致，只改一处会让 UB 预算（ubAvail）与 kernel 实际申请量静默失配。
constexpr int64_t kCacheBufBytes = 16 * 1024;
// UB 池槽位总数 = 5×pre(preRes_/preTail_/prePool_[3]) + 6×post(postIn_[3]/postOut_[3])，
// 与 kernel 侧槽注册一一对应（base.h:522-529、group.h:122-128），槽数改动须同步此值。
constexpr int64_t kUbSlotCnt = 11;
}  // namespace

// 中间量容器（host tiling 全量上下文的精简形态）
struct BaseTilingVars {
    int32_t aSplitIdx = 0;
    int32_t rSplitIdx = 0;
    int32_t aBigCoreCnt = 0;
    int32_t usedCoreNum = 0;
    int64_t aUbFactor = 0;
    int64_t rUbFactor = 0;
    int64_t rUbFactorAlign = 0;
    int64_t innerAProdAlign = 1;
    int64_t innerRProdAlign = 1;
    int64_t aLoopCntTotal = 0;
    int64_t aSplitChunkCnt = 0;
    int64_t aBigCoreLoopCnt = 0;
    int64_t aSmallCoreLoopCnt = 0;
    int64_t rLoopCntTotal = 0;
    int64_t rGroupCnt = 0;
    int64_t aUnit = 0;
    int64_t maxDtypeSize = 4;
    int64_t preBufSize = 0;
    int64_t postBufSize = 0;
    int64_t redBufSize = 0;
};

// 预处理产出（合轴后 pattern）
struct PreInfo {
    int32_t axisNum = 0;
    int64_t axisShape[MAX_PATTERN_RANK] = {0};
    int64_t aDim = 0;
    int64_t rDim = 0;
};

static inline int64_t CeilAlign(int64_t v, int64_t a)
{
    return (a <= 0) ? v : ((v + a - 1) / a) * a;
}
static inline int64_t FloorAlign(int64_t v, int64_t a)
{
    return (a <= 0) ? v : (v / a) * a;
}
static inline int64_t AxisStrideOf(const PreInfo& pp, int32_t i)
{
    int64_t s = 1;
    for (int32_t k = i + 1; k < pp.axisNum; k++) {
        s *= pp.axisShape[k];
    }
    return s;
}

// int64_t → long：OP_LOGI 的变参只接受 long，就地 static_cast 会让调用行宽超限。
static inline long ToLong(int64_t v)
{
    return static_cast<long>(v);
}

static void ComputeUbSizes(const DuaQuantizeAddLayerNormCompileInfo& plat, BaseTilingVars& v)
{
    const int64_t rPadded = v.rUbFactorAlign * v.innerRProdAlign;
    v.preBufSize  = v.aUnit * rPadded * v.maxDtypeSize;               // 2D dense，尾轴已对齐
    v.postBufSize = v.aUnit * rPadded * v.maxDtypeSize;              // N1 变体：post 同 2D 含 R 维
    v.redBufSize  = CeilAlign(v.aUnit * static_cast<int64_t>(sizeof(float)), plat.blockSize);  // mu/rstd 1D fp32
}

static ge::graphStatus ComputeAUbFactor(const DuaQuantizeAddLayerNormCompileInfo& plat,
                                        const PreInfo& pp, int64_t dTypeSize, BaseTilingVars& v)
{
    const int64_t bsElem       = plat.blockSize / dTypeSize;
    v.maxDtypeSize             = std::max(dTypeSize, static_cast<int64_t>(sizeof(float)));
    const int64_t cachelineTmp = FloorAlign(plat.cacheLineSize / dTypeSize, bsElem);
    int64_t product = 1;
    int32_t idx = static_cast<int32_t>(pp.axisNum) - 1;
    while (idx >= 0) {
        int64_t axisSize = (idx == pp.axisNum - 1) ? CeilAlign(pp.axisShape[idx], bsElem) : pp.axisShape[idx];
        if (product * axisSize > cachelineTmp) {        // 用 > 保 tail-A 的 aUnit 对齐
            break;
        }
        product *= axisSize;
        idx--;
    }
    if (idx < 0) {
        v.aSplitIdx = 0;
        v.aUbFactor = pp.axisShape[0];
    } else if (idx % 2 == 0) {
        v.aSplitIdx = idx;
        v.aUbFactor = std::min(cachelineTmp / product, pp.axisShape[idx]);
    } else {
        v.aSplitIdx = idx - 1;
        v.aUbFactor = 1;
    }
    return ge::GRAPH_SUCCESS;
}

static bool ShouldUseGroup(int64_t aLoopCntTotal, int64_t coreNum, int64_t rLoopCntTotal)
{
    return (aLoopCntTotal <= coreNum / 2) && (rLoopCntTotal >= 2);
}

// 字段名与 tiling_data.h 一致
static void FillTilingData(DuaQuantizeAddLayerNormTilingData* td, const PreInfo& pp,
                           const BaseTilingVars& v, float epsilon, bool hasZp1, bool hasZp2)
{
    td->axisNum = pp.axisNum;
    for (int32_t i = 0; i < MAX_PATTERN_RANK; i++) {
        td->axisShape[i]  = pp.axisShape[i];
        td->axisStride[i] = AxisStrideOf(pp, i);
    }
    td->aDim = pp.aDim;
    td->rDim = pp.rDim;
    td->aLoopCntTotal     = v.aLoopCntTotal;
    td->aSplitChunkCnt    = v.aSplitChunkCnt;
    td->aBigCoreLoopCnt   = v.aBigCoreLoopCnt;
    td->aSmallCoreLoopCnt = v.aSmallCoreLoopCnt;
    td->aBigCoreCnt       = v.aBigCoreCnt;
    td->usedCoreNum       = v.usedCoreNum;
    td->aSplitIdx         = v.aSplitIdx;
    td->rSplitIdx         = v.rSplitIdx;
    td->aUbFactor         = v.aUbFactor;
    td->rUbFactor         = v.rUbFactor;
    td->rUbFactorAlign    = v.rUbFactorAlign;
    td->innerAProdAlign   = v.innerAProdAlign;
    td->innerRProdAlign   = v.innerRProdAlign;
    td->rLoopCntTotal     = v.rLoopCntTotal;
    td->preBufSize        = v.preBufSize;
    td->postBufSize       = v.postBufSize;
    td->redBufSize        = v.redBufSize;
    td->cacheBufUbSize    = kCacheBufBytes;         // 恒定
    td->rGroupCnt         = v.rGroupCnt;            // base 恒 0；group 填真值
    td->invRTotal         = 1.0f / static_cast<float>(pp.rDim);   // host 保证 rDim>0
    td->epsilon           = epsilon;
    td->hasZp1            = hasZp1 ? 1 : 0;
    td->hasZp2            = hasZp2 ? 1 : 0;
    // 平台五项与 TilingData 分别由 LogPlatformInfo / LogTilingData 打印，三条路径各自调用。
    // ⚠ 注意 OP_LOGI 走 CANN plog，默认日志级别过滤 INFO；需 `ASCEND_GLOBAL_LOG_LEVEL=1` 才可见。
}

// 平台五项（coreNum/ubSize/block/cacheline/vector）经 OP_LOGI 输出，便于定位平台相关切分差异。
static void LogPlatformInfo(const gert::TilingContext* context, const DuaQuantizeAddLayerNormCompileInfo& ci)
{
    OP_LOGI(context,
            "DuaQuantizeAddLayerNorm platform: coreNum=%ld ubSize=%ld blockSize=%ld cacheLineSize=%ld vectorSize=%ld",
            ToLong(ci.coreNum), ToLong(ci.ubSize), ToLong(ci.blockSize), ToLong(ci.cacheLineSize),
            ToLong(ci.vectorSize));
}

// 逐字段全量打印 DuaQuantizeAddLayerNormTilingData（28 字段；与 tiling_data.h 同序）
static void LogTilingData(const gert::TilingContext* context, const DuaQuantizeAddLayerNormTilingData* td,
                          bool isGroup, bool isMulMode)
{
    OP_LOGI(context, "DuaQuantizeAddLayerNorm tiling: isGroup=%d isMulMode=%d", static_cast<int>(isGroup),
            static_cast<int>(isMulMode));
    // pattern 描述
    OP_LOGI(context, "  axisNum=%d axisShape=[%ld,%ld,%ld] axisStride=[%ld,%ld,%ld] aDim=%ld rDim=%ld",
            td->axisNum, ToLong(td->axisShape[0]), ToLong(td->axisShape[1]), ToLong(td->axisShape[2]),
            ToLong(td->axisStride[0]), ToLong(td->axisStride[1]), ToLong(td->axisStride[2]), ToLong(td->aDim),
            ToLong(td->rDim));
    // 多核切分
    OP_LOGI(context,
            "  aLoopCntTotal=%ld aSplitChunkCnt=%ld aBigCoreLoopCnt=%ld aSmallCoreLoopCnt=%ld "
            "aBigCoreCnt=%d usedCoreNum=%d",
            ToLong(td->aLoopCntTotal), ToLong(td->aSplitChunkCnt), ToLong(td->aBigCoreLoopCnt),
            ToLong(td->aSmallCoreLoopCnt), td->aBigCoreCnt, td->usedCoreNum);
    // UB 切分
    OP_LOGI(context,
            "  aSplitIdx=%d rSplitIdx=%d aUbFactor=%ld rUbFactor=%ld rUbFactorAlign=%ld "
            "innerAProdAlign=%ld innerRProdAlign=%ld rLoopCntTotal=%ld",
            td->aSplitIdx, td->rSplitIdx, ToLong(td->aUbFactor), ToLong(td->rUbFactor), ToLong(td->rUbFactorAlign),
            ToLong(td->innerAProdAlign), ToLong(td->innerRProdAlign), ToLong(td->rLoopCntTotal));
    // buffer 尺寸
    OP_LOGI(context, "  preBufSize=%ld postBufSize=%ld redBufSize=%ld cacheBufUbSize=%ld",
            ToLong(td->preBufSize), ToLong(td->postBufSize), ToLong(td->redBufSize), ToLong(td->cacheBufUbSize));
    // group 字段 + 算子自定义
    OP_LOGI(context, "  rGroupCnt=%ld invRTotal=%f epsilon=%f hasZp1=%d hasZp2=%d", ToLong(td->rGroupCnt),
            td->invRTotal, td->epsilon, static_cast<int>(td->hasZp1), static_cast<int>(td->hasZp2));
}

// 输入序：x1(0) x2(1) gamma(2) beta(3) bias(4) scales1(5) scales2(6) zero_points1(7) zero_points2(8)
static const char* const kInNames[] = {"x1",     "x2",      "gamma",  "beta",      "bias",
                                       "scales1", "scales2", "zero_points1", "zero_points2"};

// 输出序：y1(0) y2(1) x(2)
static const char* const kOutNames[] = {"y1", "y2", "x"};

// 形状转字符串（日志用），形如 "[2, 3]"
static std::string ShapeToStr(const gert::Shape& s)
{
    std::string out = "[";
    for (size_t i = 0; i < s.GetDimNum(); ++i) {
        if (i > 0) {
            out += ", ";
        }
        out += std::to_string(s.GetDim(i));
    }
    return out + "]";
}

// 异常值校验（顺序不可换：dtype → format → 维度 → attr → shape，任一失败 return GRAPH_FAILED）。
// 覆盖非广播兼容 shape 与 rank=0 标量两类拒收路径。
// 用户可触发的失败点一律经 OP_LOGE_FOR_* 上报结构化预定义错误码（EZ00xx）；
// 纯防御性分支（框架未下发必选输入等，非用户输入错误）保持静默 return。
static ge::graphStatus CheckSupported(gert::TilingContext* context)
{
    const char* opName = context->GetNodeName();

    // —— 1. dtype 校验：x1..scales2 仅支持 bf16/fp16/fp32；已给出的输入 dtype 必须一致 ——
    // 【防御性，实测不可达】OpDef 已按 .DataType(…) 逐输入声明 dtype，违规在**框架层**即被拦
    // （实测报文 "The dtype or format of the actual input or output parameter ... inconsistent
    // with that defined in the operator prototype OpDef"），到不了本函数。保留作防御，勿当主校验。
    // Dtype/Format 一律取 desc：GetInputTensor 在某些场景下可能返回无效数据
    const auto* x1Desc = context->GetInputDesc(0);
    if (x1Desc == nullptr) {                            // 防御：框架未下发必选输入，非用户可触发
        return ge::GRAPH_FAILED;
    }
    const ge::DataType refDt = x1Desc->GetDataType();
    if (refDt != ge::DT_FLOAT16 && refDt != ge::DT_BF16 && refDt != ge::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE(opName, "x1", ge::TypeUtils::DataTypeToSerialString(refDt).c_str(),
                                  "FLOAT, FLOAT16 or BF16");
        return ge::GRAPH_FAILED;
    }
    for (int32_t i = 0; i < 9; ++i) {
        // 必选输入走 desc；可选输入（i>=7）的 desc 由框架以默认值填充（实测 GetDataType() 返回
        // DT_FLOAT，与真实张量 dtype 不符，会把 fp16/bf16 用例误判为 dtype 不一致），故取运行时张量。
        const gert::Tensor* t = context->GetInputTensor(i);
        if (t == nullptr) {                             // 可选输入缺省
            continue;
        }
        const ge::DataType dt = t->GetDataType();
        if (dt != ge::DT_FLOAT16 && dt != ge::DT_BF16 && dt != ge::DT_FLOAT) {
            OP_LOGE_FOR_INVALID_DTYPE(opName, kInNames[i], ge::TypeUtils::DataTypeToSerialString(dt).c_str(),
                                      "FLOAT, FLOAT16 or BF16");
            return ge::GRAPH_FAILED;
        }
        // 全部输入须同 dtype：OpDef 对 10 个输入声明同一 dtype 列表，可选输入同样受此约束
        if (dt != refDt) {
            const std::string dtypes = ge::TypeUtils::DataTypeToSerialString(refDt) + " and " +
                                       ge::TypeUtils::DataTypeToSerialString(dt);
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(opName, ("x1 and " + std::string(kInNames[i])).c_str(),
                                                   dtypes.c_str(),
                                                   "All inputs must share the same dtype");
            return ge::GRAPH_FAILED;
        }
    }

    // —— 2. format 校验：仅 ND ——【防御性，同 §1：OpDef 已按 .Format(…) 声明，实测不可达】
    for (int32_t i = 0; i < 9; ++i) {
        const gert::Tensor* t = context->GetInputTensor(i);   // 同 §1：可选输入的 desc 不可靠
        if (t == nullptr) {                             // 可选输入缺省
            continue;
        }
        const ge::Format f = static_cast<ge::Format>(t->GetStorageFormat());
        if (f != ge::FORMAT_ND) {
            OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(opName, kInNames[i],
                                                    ge::TypeUtils::FormatToSerialString(f).c_str(),
                                                    "Only FORMAT_ND is supported");
            return ge::GRAPH_FAILED;
        }
    }

    // —— 3. 维度校验：rank=0 标量 → FAIL（独立分支，与设计 framework.md:128-133 一致）；
    //        其余 rank ∉ [1,8] → FAIL。两者均在一切归一化之前 ——
    const gert::StorageShape* s1 = context->GetInputShape(0);
    if (s1 == nullptr) {                                // 防御：框架未下发必选输入，非用户可触发
        return ge::GRAPH_FAILED;
    }
    const size_t rank = s1->GetStorageShape().GetDimNum();
    if (rank == 0) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(opName, "x1", "0",
                                               "shape_mismatch: rank=0 scalar input has no last dim to reduce; "
                                               "rank_range [0, 8] with rank 0 rejected");
        return ge::GRAPH_FAILED;
    }
    if (rank > 8) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(opName, "x1", std::to_string(rank).c_str(), "within the range [1, 8]");
        return ge::GRAPH_FAILED;
    }

    // —— 4. attr 校验：epsilon 必须为正 ——
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* eps = attrs->GetAttrPointer<float>(2);
        if (eps != nullptr && !(*eps > 0.0f)) {
            OP_LOGE_FOR_INVALID_VALUE(opName, "epsilon", std::to_string(*eps).c_str(), "greater than 0");
            return ge::GRAPH_FAILED;
        }
    }

    // —— 5. shape 校验：W > 0 硬校验；x2.shape == x1.shape；[W] 参数长度 == x1.shape[-1] ——
    const int64_t w = s1->GetStorageShape().GetDim(rank - 1);
    // W > 0 为硬校验：
    // 该校验在空 tensor 路由之前执行，
    // 故 W=0 属域外输入，应拒收——它到不了 empty 分支。
    // （「A==0 ∨ W==0」描述的是 Empty 模板支持 EMPTY_R 的能力，
    // 不是本算子的 host 路由：本算子的 empty 只由前导维 A==0 触发。）
    if (w <= 0) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(opName, "x1", std::to_string(w).c_str(),
                                                  "W (last dim) must be greater than 0");
        return ge::GRAPH_FAILED;
    }
    const gert::StorageShape* s2 = context->GetInputShape(1);
    if (s2 == nullptr) {                                // 防御：框架未下发必选输入，非用户可触发
        return ge::GRAPH_FAILED;
    }
    if (s2->GetStorageShape() != s1->GetStorageShape()) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(opName, "x2", ShapeToStr(s2->GetStorageShape()).c_str(),
                                               "x2.shape must equal x1.shape");
        return ge::GRAPH_FAILED;
    }
    for (int32_t i = 2; i < 9; ++i) {                   // gamma/beta/bias/scales1/2/zp1/zp2 均为 [W]
        const gert::StorageShape* si = context->GetInputShape(i);
        if (si == nullptr) {                            // 可选输入缺省
            continue;
        }
        const gert::Shape& ps = si->GetStorageShape();
        if (ps.GetDimNum() != 1) {
            OP_LOGE_FOR_INVALID_SHAPEDIM(opName, kInNames[i], std::to_string(ps.GetDimNum()).c_str(), "1");
            return ge::GRAPH_FAILED;
        }
        if (ps.GetDim(0) != w) {
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(opName, kInNames[i], std::to_string(ps.GetDim(0)).c_str(),
                                                      ("expected W = " + std::to_string(w)).c_str());
            return ge::GRAPH_FAILED;
        }
    }

    // —— 6. 输出校验：三输出 shape 均 == x1.shape；y1/y2 固定 INT8，x 随 x1 dtype ——
    // 调用方传入的输出缓冲若小于 tiling 写入量，kernel 会越界写，故必须拦截。
    // 可达性：**shape 分支可达**（实测三输出各自形状非法均在此拦下）；
    //         **dtype 分支为防御性**——OpDef 已声明输出 dtype，违规在框架层先被拦。
    for (int32_t i = 0; i < 3; ++i) {
        const gert::StorageShape* os = context->GetOutputShape(i);
        if (os == nullptr) {                            // 防御：框架未下发必选输出，非用户可触发
            return ge::GRAPH_FAILED;
        }
        if (os->GetStorageShape() != s1->GetStorageShape()) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(opName, kOutNames[i],
                                                   ShapeToStr(os->GetStorageShape()).c_str(),
                                                   "output shape must equal x1.shape");
            return ge::GRAPH_FAILED;
        }
        const auto* od = context->GetOutputDesc(i);     // const gert::CompileTimeTensorDesc*
        if (od == nullptr) {                            // 防御，同上
            return ge::GRAPH_FAILED;
        }
        const ge::DataType want = (i < 2) ? ge::DT_INT8 : refDt;   // y1/y2 固定 INT8；x 随 x1
        const ge::DataType got = od->GetDataType();
        if (got != want) {
            OP_LOGE_FOR_INVALID_DTYPE(opName, kOutNames[i],
                                      ge::TypeUtils::DataTypeToSerialString(got).c_str(),
                                      ge::TypeUtils::DataTypeToSerialString(want).c_str());
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

// 四步合轴（去1→合轴→补leadingA→补R增广）+ 空 tensor 判定。
// 本算子归约轴固定为最后一维 W
// 把 x1 的前导各维压成 A（∏ 前导维），最后一维为 R(=W) → pattern [A, R]（axisNum=2, AR）。
// A==1 且需保持 AR 形态（轴类型由位置奇偶隐含：i 偶→A，i 奇→R）→ 轴序 [A=1, R] 已满足。
// W==1 退化时 A>1 → 前置 [A=1, R=1] 变 ARA（axisNum=3）。
static ge::graphStatus PreProcessFuseAxis(gert::TilingContext* context, PreInfo& pp, bool& isEmpty)
{
    const gert::StorageShape* ss = context->GetInputShape(0);   // x1
    if (ss == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape& s = ss->GetStorageShape();
    const size_t rank = s.GetDimNum();
    if (rank < 1) {                                     // rank=0 标量 → 无归约维
        return ge::GRAPH_FAILED;
    }

    // 1~2. 去 1 维 + 合轴：前导各维连乘为 A，最后一维为 W
    int64_t aProd = 1;
    for (size_t i = 0; i + 1 < rank; ++i) {
        const int64_t d = s.GetDim(i);
        if (d == 0) {
            isEmpty = true;
        }
        aProd *= d;
    }
    const int64_t w = s.GetDim(rank - 1);
    // W==0 不经此路：已被 CheckSupported 的 `W > 0` 硬校验拒收（该校验先于本函数执行）。
    // 故本函数的空 tensor 短路只由前导维 A==0 触发，勿把 W==0 也算进空分支。
    if (isEmpty) {                                      // 空 tensor 短路（后续不再算切分）
        return ge::GRAPH_SUCCESS;
    }

    // 3~4. 补 leading A / 补 R 增广（轴序须 A 起头、A/R 严格交替；i 偶→A，i 奇→R）
    if (w == 1 && aProd > 1) {
        // W==1 退化：前置 [A=1, R=1] → ARA（axisNum=3）
        pp.axisNum       = 3;
        pp.axisShape[0]  = 1;          // A
        pp.axisShape[1]  = 1;          // R
        pp.axisShape[2]  = aProd;      // A（有效元素都在此）
        pp.aDim = aProd;
        pp.rDim = 1;
    } else {
        // 常路：[A, R]（axisNum=2, AR）
        pp.axisNum       = 2;
        pp.axisShape[0]  = aProd;
        pp.axisShape[1]  = w;
        pp.aDim = aProd;
        pp.rDim = w;
    }
    for (int32_t i = pp.axisNum; i < MAX_PATTERN_RANK; ++i) {
        pp.axisShape[i] = 1;
    }
    return ge::GRAPH_SUCCESS;
}

// rIMax 反解：满足 5×preBufSize + 6×postBufSize + 2×redBufSize ≤ ubSize − 16KB 的最大 rUbFactor。
// pre = post = aUnit × rUbFactorAlign × innerRProdAlign × maxDtypeSize；red = CeilAlign(aUnit×4, blockSize)。
// AR/ARA 单 R 轴：innerAProdAlign = innerRProdAlign = 1（aSplitIdx 右侧无 A 轴、rSplitIdx 右侧无 R 轴）。
static ge::graphStatus ComputeRUbFactor(const DuaQuantizeAddLayerNormCompileInfo& plat,
                                        const PreInfo& pp, int64_t dTypeSize, BaseTilingVars& v)
{
    // R 切分轴 = 最大奇数下标（A 起头严格交替下即唯一的 R 轴）。
    // rSplitIdx = (axisNum % 2 == 0) ? axisNum - 1 : axisNum - 2（AR / ARA 均为 1）
    v.rSplitIdx       = (pp.axisNum % 2 == 0) ? (pp.axisNum - 1) : (pp.axisNum - 2);
    if (v.rSplitIdx < 0) {
        v.rSplitIdx = 0;
    }
    v.innerAProdAlign = 1;
    v.innerRProdAlign = 1;
    v.aUnit = v.aUbFactor * v.innerAProdAlign;
    if (v.aUnit <= 0) {
        return ge::GRAPH_FAILED;
    }

    const int64_t ubAvail = plat.ubSize - kCacheBufBytes;         // 扣固定 cacheBuf 16KB
    if (ubAvail <= 0) {
        return ge::GRAPH_FAILED;
    }
    // burst 对齐按输入 dtype（D_T 域）计算，不是 maxDtypeSize
    const int64_t bsElem  = plat.blockSize / dTypeSize;
    const int64_t redBuf  = CeilAlign(v.aUnit * static_cast<int64_t>(sizeof(float)), plat.blockSize);

    // kUbSlotCnt × aUnit × rUbAlign × maxDtypeSize + 2 × redBuf ≤ ubAvail
    const int64_t denom = kUbSlotCnt * v.aUnit * v.maxDtypeSize;
    int64_t rAlignMax = (ubAvail - 2 * redBuf) / (denom > 0 ? denom : 1);
    rAlignMax = FloorAlign(rAlignMax, bsElem > 0 ? bsElem : 1);
    if (rAlignMax < 1) {
        rAlignMax = 1;
    }

    int64_t rUb = std::min(rAlignMax, pp.rDim);                    // 不超过 R 轴总长
    if (rUb < 1) {
        rUb = 1;
    }
    if (rUb > pp.rDim) {
        rUb = pp.rDim;
    }
    v.rUbFactor = rUb;
    // burst 尾轴为 R（AR，axisNum 偶）且整轴装入时，
    // rUbFactorAlign = CeilAlign(rUbFactor, bsElem)（padded 列数），
    // （padded 列数），因为 UB 行 stride 必须是 block 对齐的。valid≠padded 时两者的分离正是
    // 因为 UB 行 stride 必须是 block 对齐的。valid ≠ padded 时两者的分离即为此用途。
    // 该缺陷的实际后果：非对齐 b16 行（如 W=65 fp16）`rowBytes=rUbFactorAlign*2=130B` 小于
    // 例：W=65 fp16 时 rowBytes=rUbFactorAlign×2=130B < copyBytes=CeilAlign(130,32)=160B
    // 只在 aUbFactor>1（多行）时暴露——这解释了「aUbFactor=1 通过、>1 崩溃」。
    const bool isBurstTailR = (pp.axisNum % 2 == 0) && (v.rSplitIdx == pp.axisNum - 1);
    if (isBurstTailR) {
        if (v.rUbFactor < pp.axisShape[v.rSplitIdx]) {              // 切多 chunk：尾轴方向 FloorAlign
            v.rUbFactor = FloorAlign(v.rUbFactor, bsElem);
            if (v.rUbFactor == 0) {
                return ge::GRAPH_FAILED;
            }
            v.rUbFactorAlign = v.rUbFactor;
        } else {                                                    // 整轴：CeilAlign 后校验预算
            v.rUbFactorAlign = CeilAlign(v.rUbFactor, bsElem);
            if (v.rUbFactorAlign * v.innerRProdAlign > rAlignMax) { // 放大超预算 → 退回切多 chunk
                v.rUbFactor = FloorAlign(v.rUbFactor, bsElem);
                if (v.rUbFactor == 0) {
                    return ge::GRAPH_FAILED;
                }
                v.rUbFactorAlign = v.rUbFactor;
            }
        }
    } else {
        v.rUbFactorAlign = v.rUbFactor;                             // 非 burst 尾轴（tail-A）不需对齐
    }

    // 高阶 ReduceSum<float, AR> 在 dimR < vlSize/2 (=32) 时改走 GroupReduce 分支
    // （CANN：reduce_common_ar_reuse_align_less_than_vl_3510_impl.h:178-188），该分支 dst 契约
    // 为「一次融合 blockNumInVl=8 个 A 行、写 8 个值」，而本 kernel 的 mu/rstd 消费者
    // （VF6/VF7/VF10）一律按「每行一标量」读 → dimR<32 时 mu/rstd 从第 1 行起全错
    // （且以 aUbFactor 为周期出现"段首行恰好正确"，laneA==1 时侥幸全对）。
    // 仅对 burst 尾轴（tail-R，AR 形态）施加：tail-A（RA 形态）的 dimR 语义不同，另行处理。
    // 32 是 bsElem（16 / 8）的整数倍，抬高后不破坏 burst 对齐。
    if (isBurstTailR) {
        const int64_t kRedMinDimR = plat.vectorSize / static_cast<int64_t>(sizeof(float)) / 2;
        if (v.rUbFactorAlign < kRedMinDimR) {
            v.rUbFactorAlign = kRedMinDimR;
        }
        if (v.rUbFactorAlign * v.innerRProdAlign > rAlignMax) {     // 抬高后必须重校预算
            return ge::GRAPH_FAILED;
        }
    }
    // 输出槽 32B 行距（UB 行 stride 的字节数须为 32 的整数倍）
    // 同一条 UB 槽位行宽 = rUbFactorAlign（元素），但各槽换成字节行距后不同：
    //   主/参数槽 = UF×sizeof(D_T)（bsElem 推导已保证 32 倍数）；归约/中间槽 = UF×4（同理）；
    //   输出槽 y1/y2 = UF×sizeof(int8) = UF —— 只有这一路要求 UF 本身是 32 的倍数。
    // 约束来源：MTE3 每个 burst 在 UB 侧固定占 CeilAlign(rLen×sizeof(ET),32) 字节
    // 而 DataCopyExtParams 的 UB 侧 stride
    // 不允许负值。UF 非 32 倍数且 UF < CeilAlign(rLen,32) 时行间 gap 为负，
    // 被 C++ 整数除法向零截断成 0 → 行 k 从 UB 偏移 CeilAlign(rLen,32)×k 读、真实位置 UF×k
    // → 每行偏移 (CeilAlign(rLen,32) − UF)×k 字节。仅 aUbFactor ≥ 2 时显现（blockCount>1）。
    // 实测反例：W=33/fp16 ⇒ UF=48、CeilAlign(33,32)=64 ⇒ 偏移 16 元素/行，Δmax 打满 int8 量程。
    // 32 是 bsElem（16 / 8）的整数倍，抬高后不破坏既有 burst 对齐（同上述 dimR 下界抬高的理由）。
    // 施加条件与上述 dimR 下界抬高一致（仅 burst 尾轴），且只在必要条件下施加：
    //   · tail-A（ARA/W==1 退化，isBurstTailR=false）走 1D 连续搬运，不经 2D 行距，且该路
    //     布局契约要求 `rUbFactorAlign ≡ 1`（design kernel_code.md §7「tail-A 用 1」），
    //     抬高会破坏它 —— 必须排除。
    //   · aUbFactor == 1 时 blockCount == aLen == 1，srcStride 不参与运算，抬高无收益却会
    //     徒增 UB 预算、可能把大 W 用例推入不必要的 R 再切分 —— 排除。
    if (isBurstTailR && v.aUbFactor > 1) {
        const int64_t kSlotAlignBytes = plat.blockSize;                     // 32
        v.rUbFactorAlign = CeilAlign(v.rUbFactorAlign, kSlotAlignBytes);
        if (v.rUbFactorAlign * v.innerRProdAlign > rAlignMax) {             // 抬高后超预算 → 退到 R 切多 chunk
            v.rUbFactor = FloorAlign(v.rUbFactor, kSlotAlignBytes);
            if (v.rUbFactor < 1) {
                return ge::GRAPH_FAILED;
            }
            v.rUbFactorAlign = v.rUbFactor;
        }
    }
    v.rLoopCntTotal  = (pp.rDim + v.rUbFactor - 1) / v.rUbFactor;
    if (v.rLoopCntTotal < 1) {
        v.rLoopCntTotal = 1;
    }
    return ge::GRAPH_SUCCESS;
}

// fused aLoop 大小核均衡：aLoopCntTotal = ∏(外层A整根) × aSplitChunkCnt（AR/ARA 外层 A 整根 = 1）。
static void MultiCoreSplit(int64_t coreNum, BaseTilingVars& v)
{
    if (v.aSplitChunkCnt <= 0) {
        v.aSplitChunkCnt = 1;
    }
    v.aLoopCntTotal = v.aSplitChunkCnt;                            // 外层 A 整根 = 1
    const int64_t total = v.aLoopCntTotal;
    const int64_t core  = (coreNum > 0) ? coreNum : 1;
    v.usedCoreNum        = static_cast<int32_t>(std::min(total, core));
    if (v.usedCoreNum < 1) {
        v.usedCoreNum = 1;
    }
    v.aSmallCoreLoopCnt  = total / v.usedCoreNum;
    v.aBigCoreCnt        = static_cast<int32_t>(total % v.usedCoreNum);
    v.aBigCoreLoopCnt    = v.aSmallCoreLoopCnt + (v.aBigCoreCnt > 0 ? 1 : 0);
}

// group 2D 分核
// totalOuter = aOuter × rLoopCntTotal（A/R 二维网格总块数）
// perCoreNum = CeilDiv(totalOuter, coreNum)；numBlocks = CeilDiv(totalOuter, perCoreNum)
// 对齐 aOuter（numBlocks % aOuter == 0）
// usedCoreNum = numBlocks（block_dim 必须 = 网格总核数，否则 rGroupIdx ≥ 1 的 R 组永不执行）
// rGroupCnt = numBlocks / aOuter
static void ComputeGroupSplit(BaseTilingVars& v, int64_t coreNum,
                              int64_t aTotal, int64_t& rGroupCnt, int64_t& workspaceBytes)
{
    const int64_t aOuter = (v.aSplitChunkCnt > 0) ? v.aSplitChunkCnt : 1;
    const int64_t core   = (coreNum > 0) ? coreNum : 1;
    const int64_t rLoop  = (v.rLoopCntTotal > 0) ? v.rLoopCntTotal : 1;
    const int64_t totalOuter = aOuter * rLoop;
    const int64_t perCoreNum = (totalOuter + core - 1) / core;
    int64_t numBlocks = (perCoreNum > 0) ? ((totalOuter + perCoreNum - 1) / perCoreNum) : aOuter;
    numBlocks = ((numBlocks + aOuter - 1) / aOuter) * aOuter;          // 对齐 aOuter
    if (numBlocks > (core / aOuter) * aOuter) {
        numBlocks = (core / aOuter) * aOuter;
    }
    if (numBlocks < aOuter) {
        numBlocks = aOuter;
    }

    v.usedCoreNum = static_cast<int32_t>(numBlocks);
    rGroupCnt = numBlocks / aOuter;
    if (rGroupCnt < 1) {
        rGroupCnt = 1;
    }
    v.rGroupCnt = rGroupCnt;
    // 用户 workspace = (rGroupCnt + 2) × aTotal × 4B（region1 psum/pvar 别名 + region2 mean/rstd）
    workspaceBytes = (rGroupCnt + 2) * aTotal * static_cast<int64_t>(sizeof(float));
}

// x1 实际 dtype 字节数（fp16/bf16=2, fp32=4）。缺省按 4（fp32）。
static int64_t GetDTypeSizeOf(gert::TilingContext* context)
{
    const auto* xDesc = context->GetInputDesc(0);       // Dtype 取 desc，与 CheckSupported 同口径
    const ge::DataType dt = (xDesc != nullptr) ? xDesc->GetDataType() : ge::DT_FLOAT;
    switch (dt) {
        case ge::DT_FLOAT16:
        case ge::DT_BF16:  return 2;
        case ge::DT_FLOAT: return 4;
        default:           return 4;
    }
}

// 分支自判短路链：group 与 base 各自判准入并在函数内部 SetTilingKey，链上不写。
// 两函数在不命中时不得有副作用，以便链上后继者干净执行。
// 共享前置（平台/校验/合轴/UB 切分）已在 TilingFunc 内完成，经 ci/pp/v 传入。

// group（tilingKey 1/5）：准入 `aLoopCntTotal ≤ coreNum/2 ∧ rLoopCntTotal ≥ 2`
static bool DuaQuantizeAddLayerNormGroupTiling(
    gert::TilingContext* context, const DuaQuantizeAddLayerNormCompileInfo& ci,
    const PreInfo& pp, BaseTilingVars& v, int64_t sysWsBytes,
    float epsilon, bool hasZp1, bool hasZp2, bool isMulMode)
{
    if (!ShouldUseGroup(v.aLoopCntTotal, ci.coreNum, v.rLoopCntTotal)) {               // 自判：不命中，零副作用
        return false;
    }

    int64_t wsUsr = 0;
    ComputeGroupSplit(v, ci.coreNum, pp.aDim, v.rGroupCnt, wsUsr);
    size_t* ws = context->GetWorkspaceSizes(1);
    // 总大小 = sys + 实际使用
    if (ws != nullptr) {
        ws[0] = static_cast<size_t>(wsUsr + sysWsBytes);
    }
    // SyncAll 前置——多核同步须设 ScheduleMode(1)，否则挂死
    if (context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
        return false;
    }

    auto* td = context->GetTilingData<DuaQuantizeAddLayerNormTilingData>();
    if (td == nullptr) {
        // 本函数返回 bool，失败必须返回 false：ge::GRAPH_FAILED 非 0，转 bool 会被当作「命中」
        OP_LOGE(context, "DuaQuantizeAddLayerNorm: group branch tiling data buffer is null or too small");
        return false;
    }
    FillTilingData(td, pp, v, epsilon, hasZp1, hasZp2);
    LogPlatformInfo(context, ci);
    LogTilingData(context, td, /*isGroup=*/true, isMulMode);
    context->SetBlockDim(static_cast<uint32_t>(v.usedCoreNum > 0 ? v.usedCoreNum : 1));
    context->SetTilingKey(GET_TPL_TILING_KEY(1, 0, isMulMode ? 1 : 0));   // 1 / 5
    return true;
}

// base（tilingKey 0/4）：让位式精确互补——group 不命中即本分支命中
static bool DuaQuantizeAddLayerNormBaseTiling(
    gert::TilingContext* context, const DuaQuantizeAddLayerNormCompileInfo& ci,
    const PreInfo& pp, BaseTilingVars& v, int64_t sysWsBytes,
    float epsilon, bool hasZp1, bool hasZp2, bool isMulMode)
{
    if (ShouldUseGroup(v.aLoopCntTotal, ci.coreNum, v.rLoopCntTotal)) {                // 让位式精确互补
        return false;
    }

    v.rGroupCnt = 0;
    // base 显式下发系统 workspace
    size_t* wsB = context->GetWorkspaceSizes(1);
    if (wsB != nullptr) {
        wsB[0] = static_cast<size_t>(sysWsBytes);
    }

    auto* td = context->GetTilingData<DuaQuantizeAddLayerNormTilingData>();
    if (td == nullptr) {
        // 本函数返回 bool，失败必须返回 false：ge::GRAPH_FAILED 非 0，转 bool 会被当作「命中」
        OP_LOGE(context, "DuaQuantizeAddLayerNorm: base branch tiling data buffer is null or too small");
        return false;
    }
    FillTilingData(td, pp, v, epsilon, hasZp1, hasZp2);
    LogPlatformInfo(context, ci);
    LogTilingData(context, td, /*isGroup=*/false, isMulMode);
    context->SetBlockDim(static_cast<uint32_t>(v.usedCoreNum > 0 ? v.usedCoreNum : 1));
    context->SetTilingKey(GET_TPL_TILING_KEY(0, 0, isMulMode ? 1 : 0));   // 0 / 4
    return true;
}

ge::graphStatus TilingFuncDuaQuantizeAddLayerNorm(gert::TilingContext* context)
{
    // runtime 调度路由的检测钩子：plog 命中本行即说明确实进了 arch35 这条 TilingFunc 分支
    OP_LOGI(context->GetNodeName(), "Enter TilingFuncDuaQuantizeAddLayerNorm");

    // 平台信息就地获取（与样例一致：本 op-build 流程只注册 .Tiling，不走 TilingParse/CompileInfo）
    DuaQuantizeAddLayerNormCompileInfo ciLocal;
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ciLocal.coreNum = platform.GetCoreNumAiv();
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    ciLocal.ubSize        = static_cast<int64_t>(ubBytes);
    // 平台常量一律走工具链权威 API。
    // blockSize / cacheLineSize / vectorSize 均取自工具链权威 API（Ops::Base::*），不写死：
    // 设计点名的是 `Ops::Base::` 命名空间，API 逐字存在——
    // include/op_common/op_host/util/platform_util.h:75/84/108。
    // cacheLineSize 参与
    // ComputeAUbFactor 的 cachelineTmp = FloorAlign(cacheLineSize/dTypeSize, bsElem)
    // 直接改变 aUbFactor 切分结果（不只是性能，会改变 kernel 走的路径）。
    ciLocal.blockSize     = static_cast<int64_t>(Ops::Base::GetUbBlockSize(context));
    ciLocal.cacheLineSize = static_cast<int64_t>(Ops::Base::GetCacheLineSize(context));
    ciLocal.vectorSize    = static_cast<int64_t>(Ops::Base::GetVRegSize(context));
    const DuaQuantizeAddLayerNormCompileInfo* compileInfo = &ciLocal;
    if (compileInfo->coreNum <= 0 || compileInfo->ubSize <= 0) {
        return ge::GRAPH_FAILED;
    }

    // 异常校验
    if (CheckSupported(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // 四步合轴 + 空 tensor 判定
    PreInfo pp;
    bool isEmpty = false;
    if (PreProcessFuseAxis(context, pp, isEmpty) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // 属性
    const auto* attrs = context->GetAttrs();
    const int64_t axisAttr = (attrs != nullptr && attrs->GetAttrPointer<int64_t>(1) != nullptr)
                             ? *attrs->GetAttrPointer<int64_t>(1) : -1;
    const float epsilon = (attrs != nullptr && attrs->GetAttrPointer<float>(2) != nullptr)
                          ? *attrs->GetAttrPointer<float>(2) : 1e-5f;
    const bool isMulMode = (axisAttr == MUL_MODE_AXIS);

    // 系统 workspace（AscendC API 预留；设计 base/empty/tiling_split.md 要求显式下发 usr+sys）
    const int64_t sysWsBytes = static_cast<int64_t>(platform.GetLibApiWorkSpaceSize());

    // 空 tensor 短路 → empty（key 2）
    if (isEmpty) {
        auto* emptyTd = context->GetTilingData<DuaQuantizeAddLayerNormEmptyTilingData>();
        if (emptyTd == nullptr) {
            OP_LOGE(context, "DuaQuantizeAddLayerNorm: empty branch tiling data buffer is null or too small");
            return ge::GRAPH_FAILED;
        }
        emptyTd->usedCoreNum = 0;
        context->SetBlockDim(1);                                   // 严禁 0
        context->SetTilingKey(GET_TPL_TILING_KEY(0, 1, 0));        // = 2
        size_t* wsE = context->GetWorkspaceSizes(1);               // empty 分支同样显式下发 sys
        if (wsE != nullptr) {
            wsE[0] = static_cast<size_t>(sysWsBytes);
        }
        // 日志
        LogPlatformInfo(context, *compileInfo);
        OP_LOGI(context, "DuaQuantizeAddLayerNorm tiling(empty): usedCoreNum=%d blockDim=1 tilingKey=2 wsBytes=%ld",
                emptyTd->usedCoreNum, static_cast<long>(sysWsBytes));
        return ge::GRAPH_SUCCESS;
    }

    // UB 切分 + 多核
    BaseTilingVars v;
    const int64_t dTypeSize = GetDTypeSizeOf(context);   // x1 实际 dtype 字节数（fp16/bf16=2, fp32=4）
    if (ComputeAUbFactor(*compileInfo, pp, dTypeSize, v) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ComputeRUbFactor(*compileInfo, pp, dTypeSize, v) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    // 切分范围用整根 A 跨度 pp.aDim，不用 axisShape[aSplitIdx]：
    // 旧式只在「aSplitIdx 那一轴就是整根 A」时成立（AR 路同值）；ARA 路（W==1 退化
    // axisShape=[1,1,aProd]、aSplitIdx=0、size=1）会算出 1 ⇒ 整个 A 维不被切分、aLoopCntTotal=1
    // ⇒ a-loop 只跑 1 轮、只写第 0 行（实测 (33,1)：row0 全对、row1..32 全错，读到 GM 残留）。
    // 本算子 A 轴在 GM 上恒连续（stride=rDim），a0 可直接当扁平 A 下标用（AR/ARA 均成立）。
    v.aSplitChunkCnt = (v.aUbFactor > 0)
        ? ((pp.aDim + v.aUbFactor - 1) / v.aUbFactor) : 1;
    MultiCoreSplit(compileInfo->coreNum, v);
    ComputeUbSizes(*compileInfo, v);

    // 可选输入存在性：zero_points1/2 缺省按全 0（判据同 DESIGN：shape + desc 双非空）
    const bool hasZp1 = (context->GetOptionalInputShape(7) != nullptr &&
                         context->GetOptionalInputDesc(7) != nullptr);
    const bool hasZp2 = (context->GetOptionalInputShape(8) != nullptr &&
                         context->GetOptionalInputDesc(8) != nullptr);

    // 分支自判短路链：准入条件与 SetTilingKey 均在各分支函数内部，链上不写。
    if (DuaQuantizeAddLayerNormGroupTiling(context, *compileInfo, pp, v, sysWsBytes,
                                           epsilon, hasZp1, hasZp2, isMulMode)) {
        return ge::GRAPH_SUCCESS;
    }
    if (DuaQuantizeAddLayerNormBaseTiling(context, *compileInfo, pp, v, sysWsBytes,
                                          epsilon, hasZp1, hasZp2, isMulMode)) {
        return ge::GRAPH_SUCCESS;
    }
    // 兜底：无人命中（group 准入与 base 让位精确互补，正常不应发生；照 merge.example 形态防御）
    OP_LOGE(context, "DuaQuantizeAddLayerNorm: no branch tiling matched (group/base complement broken)");
    return ge::GRAPH_FAILED;
}

// TilingPrepare：平台信息解析
// 本函数由文件末的 IMPL_OP_OPTILING 注册为 TilingParse。
// 注意：TilingFunc 仍就地获取平台信息（见 TilingFunc 入口的 ciLocal），不依赖此处解析结果——
// 两条路径口径一致（均走 `Ops::Base::Get*`），互不冲突。
ge::graphStatus TilingPrepareForDuaQuantizeAddLayerNorm(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<DuaQuantizeAddLayerNormCompileInfo>();
    if (compileInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    compileInfo->coreNum = platform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compileInfo->ubSize = static_cast<int64_t>(ubSize);
    // 与 TilingFunc 入口的 ciLocal 同口径（一律走 Ops::Base 权威 API）。
    compileInfo->blockSize = static_cast<int64_t>(Ops::Base::GetUbBlockSize(context));
    compileInfo->cacheLineSize = static_cast<int64_t>(Ops::Base::GetCacheLineSize(context));
    compileInfo->vectorSize = static_cast<int64_t>(Ops::Base::GetVRegSize(context));
    return ge::GRAPH_SUCCESS;
}

// host tiling 注册：Tiling 与 TilingParse 挂同一注册对象
// （gert::OpImplRegisterV2 提供 .TilingParse<T>(func)，见 register/op_impl_registry.h）。
// 平台信息在 TilingFunc 内就地获取，TilingParse 供框架侧 CompileInfo 构造使用。
IMPL_OP_OPTILING(DuaQuantizeAddLayerNorm)
    .Tiling(TilingFuncDuaQuantizeAddLayerNorm)
    .TilingParse<DuaQuantizeAddLayerNormCompileInfo>(TilingPrepareForDuaQuantizeAddLayerNorm);

} // namespace optiling
