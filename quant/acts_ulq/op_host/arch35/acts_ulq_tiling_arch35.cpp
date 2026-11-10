/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

#include "acts_ulq_tiling_arch35.h"
#include <algorithm>
#include <cstdint>
#include "register/op_impl_registry.h"
#include "op_common/log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/soc_spec.h"

using namespace ge;

namespace acts_ulq {

// clamp_min/clamp_max 仅支持标量: 每一维大小必须为 1（raw 域判定，与 broadcast 版
// padded 全 1 判定等价——pad 只补前导 1，raw 全 1 ⟺ padded 全 1；空 clamp (0,) 的
// 首维 0 != 1 在此被拒，case24/25 语义保留）
bool CheckClampScalar(const char* nodeName, const std::vector<int64_t>& clampShape)
{
    for (int64_t dim : clampShape) {
        if (dim != 1) {
            OP_LOGE(nodeName, "ActsULQ: clamp input must be scalar (every dim == 1)");
            return false;
        }
    }
    return true;
}

// 4 输出 shape 必须与 x 完全一致（前导补 1 至共同 rank 后逐维相等，与 broadcast 版
// padded 逐维比较同语义）
bool CheckOutputsEqualX(const char* nodeName, const std::vector<int64_t>& xShape,
                        const std::vector<std::vector<int64_t>>& outShapes)
{
    size_t maxRank = xShape.size();
    for (auto& s : outShapes) {
        maxRank = std::max(maxRank, s.size());
    }
    auto padded = [&](const std::vector<int64_t>& s) {
        std::vector<int64_t> p(maxRank - s.size(), 1);
        p.insert(p.end(), s.begin(), s.end());
        return p;
    };
    std::vector<int64_t> xPad = padded(xShape);
    for (size_t i = 0; i < outShapes.size(); i++) {
        std::vector<int64_t> oPad = padded(outShapes[i]);
        for (size_t d = 0; d < maxRank; d++) {
            if (oPad[d] != xPad[d]) {
                OP_LOGE(nodeName, "ActsULQ: output %zu shape must be the same as x", i);
                return false;
            }
        }
    }
    return true;
}

} // namespace acts_ulq

namespace optiling {

using namespace acts_ulq;

// x 的秩约束按原始形状判定（全 1 维的越界秩输入压缩/展平后不反映原始维度数）
static bool CheckRawRank(const char* nodeName, const std::vector<int64_t>& rawXShape)
{
    constexpr int64_t kMaxSupportedRank = 8;
    if ((int64_t)rawXShape.size() > kMaxSupportedRank) {
        OP_LOGE(nodeName, "ActsULQ: rank of x must be <= 8, but got %zu", rawXShape.size());
        return false;
    }
    return true;
}

// 计算并校验 x 元素总数。含 0 维的 shape 为空 Tensor（元素积恒为 0）：
// 先做全维零扫描（零维存在→元素数归零，跳过溢出检查，避免前缀积先于
// 尾部 0 维触发溢出被误拒），无零维再对正维做逐维溢出检查；溢出返回 false
static bool CalcXElemCount(const char* nodeName, const std::vector<int64_t>& rawXShape, int64_t& xElems)
{
    bool hasZeroDim = false;
    for (auto dim : rawXShape) {
        if (dim == 0) {
            hasZeroDim = true;
            break;
        }
    }
    if (hasZeroDim) {
        xElems = 0;
        return true;
    }
    xElems = 1;
    for (auto dim : rawXShape) {
        if (dim > 0 && xElems > INT64_MAX / dim) {
            OP_LOGE(nodeName, "ActsULQ: element count of x overflows int64");
            return false;
        }
        xElems *= dim;
    }
    return true;
}

// 占位 shape 判定：任一输入/输出 shape 携带动态标记（-1/-2）时为占位形态。
// GE 图编译期会对 PlaceHolder 子图调用一次 tiling（shape 为 -1/-2 占位），
// 校验与切分计算在该形态下无意义，运行期以具体化形状重走完整校验
static bool HasUnknownDim(const std::vector<std::vector<int64_t>>& inputShapes,
                          const std::vector<std::vector<int64_t>>& outputShapes)
{
    for (const auto& shape : inputShapes) {
        for (auto dim : shape) {
            if (dim < 0) {
                return true;
            }
        }
    }
    for (const auto& shape : outputShapes) {
        for (auto dim : shape) {
            if (dim < 0) {
                return true;
            }
        }
    }
    return false;
}

// clamp_min/clamp_max 的 dtype 须与 x 一致：kernel 按 x 的 dtype 解释 clamp
// 缓冲数据；输出 x 的 dtype 供每元素 UB 预算选择
static bool CheckClampDtypeMatch(gert::TilingContext* ctx, ge::DataType& xDtype)
{
    // dtype 取编译期 TensorDesc 元数据（GetInputTensor 未声明数据依赖时返回空，不可作为依据）
    const gert::CompileTimeTensorDesc* inputDesc = ctx->GetInputDesc(0);
    const gert::CompileTimeTensorDesc* clampMinDesc = ctx->GetInputDesc(1);
    const gert::CompileTimeTensorDesc* clampMaxDesc = ctx->GetInputDesc(2);
    OP_CHECK_IF(inputDesc == nullptr || clampMinDesc == nullptr || clampMaxDesc == nullptr,
                OP_LOGE(ctx->GetNodeName(), "ActsULQ: input desc of x/clamp_min/clamp_max must not be null"),
                return false);
    xDtype = inputDesc->GetDataType();
    OP_CHECK_IF(clampMinDesc->GetDataType() != xDtype || clampMaxDesc->GetDataType() != xDtype,
                OP_LOGE(ctx->GetNodeName(),
                        "ActsULQ: dtype of clamp_min/clamp_max must be the same as x, but got "
                        "x[%d], clamp_min[%d], clamp_max[%d]",
                        static_cast<int32_t>(xDtype), static_cast<int32_t>(clampMinDesc->GetDataType()),
                        static_cast<int32_t>(clampMaxDesc->GetDataType())),
                return false);
    return true;
}

// num_bits 仅支持 8：kernel 的量化步长按 8bit 语义实现
static bool CheckNumBits(int64_t numBits, const char* nodeName)
{
    if (numBits != 8) {
        OP_LOGE(nodeName, "ActsULQ: num_bits only supports 8, but got %ld", numBits);
        return false;
    }
    return true;
}

// 溢出安全的向上取整除法（无 a+b-1 中间和溢出）
static int64_t CeilDivSafe(int64_t a, int64_t b) { return a / b + ((a % b) != 0 ? 1 : 0); }

static void LogTilingData(const char* nodeName, const ActsUlqTilingData* tiling)
{
    OP_LOGI(nodeName,
            "TilingData: dim0=%lld blockFormer=%lld blockNum=%lld ubFormer=%lld "
            "ubLoopOfFormerBlock=%lld ubTailOfFormerBlock=%lld ubLoopOfTailBlock=%lld "
            "ubTailOfTailBlock=%lld fixed_min=%lld num_bits=%lld",
            tiling->dim0, tiling->blockFormer, tiling->blockNum, tiling->ubFormer, tiling->ubLoopOfFormerBlock,
            tiling->ubTailOfFormerBlock, tiling->ubLoopOfTailBlock, tiling->ubTailOfTailBlock, tiling->fixedMin,
            tiling->numBits);
}

ActsUlqTiling::ActsUlqTiling(gert::TilingContext* ctx) : ctx_(ctx) {}

ge::graphStatus ActsUlqTiling::GetShapeInfo()
{
    for (size_t i = 0; i < ctx_->GetComputeNodeInfo()->GetInputsNum(); ++i) {
        auto shape = ctx_->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, shape);
        std::vector<int64_t> dims;
        gert::Shape s = shape->GetStorageShape();
        for (size_t d = 0; d < s.GetDimNum(); ++d)
            dims.push_back(s.GetDim(d));
        raw_input_shapes_.push_back(dims);
    }
    for (size_t i = 0; i < ctx_->GetComputeNodeInfo()->GetOutputsNum(); ++i) {
        auto shape = ctx_->GetOutputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, shape);
        std::vector<int64_t> dims;
        gert::Shape s = shape->GetStorageShape();
        for (size_t d = 0; d < s.GetDimNum(); ++d)
            dims.push_back(s.GetDim(d));
        raw_output_shapes_.push_back(dims);
    }

    // 占位 tiling 走空 Tensor 同款空切分形态（全 0 字段 + blockDim 1），
    // 具体化后由运行期 tiling 重走完整校验（元素个数等约束语义保留）
    if (HasUnknownDim(raw_input_shapes_, raw_output_shapes_)) {
        is_empty_ = true;
        dim0_ = 0;
        return GRAPH_SUCCESS;
    }

    // V1: x 原始秩 <= 8（展平/压缩前的原始维度数）
    if (!CheckRawRank(ctx_->GetNodeName(), raw_input_shapes_[0])) {
        return ge::GRAPH_FAILED;
    }

    // V2: clamp 两输入仅支持标量（每维 == 1）
    if (!CheckClampScalar(ctx_->GetNodeName(), raw_input_shapes_[1]) ||
        !CheckClampScalar(ctx_->GetNodeName(), raw_input_shapes_[2])) {
        return ge::GRAPH_FAILED;
    }

    // V3: 四输出 shape 与 x 完全一致
    if (!CheckOutputsEqualX(ctx_->GetNodeName(), raw_input_shapes_[0], raw_output_shapes_)) {
        return ge::GRAPH_FAILED;
    }

    // V6: 元素总数（零维预扫描 + 逐维溢出守卫）
    int64_t xElems = 0;
    if (!CalcXElemCount(ctx_->GetNodeName(), raw_input_shapes_[0], xElems)) {
        return ge::GRAPH_FAILED;
    }
    dim0_ = xElems;
    is_empty_ = (xElems == 0);

    return GRAPH_SUCCESS;
}

ge::graphStatus ActsUlqTiling::DoTilingAndSet()
{
    auto* tiling = ctx_->GetTilingData<ActsUlqTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(ctx_, tiling);

    auto* compileInfo = static_cast<const ActsUlqCompileInfo*>(ctx_->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(ctx_, compileInfo);
    int64_t ubSize = (int64_t)compileInfo->ubSize;

    // V4: 三输入 dtype 一致性（编译期元数据）
    ge::DataType xDtype = ge::DT_UNDEFINED;
    if (!CheckClampDtypeMatch(ctx_, xDtype)) {
        return ge::GRAPH_FAILED;
    }

    // V9/V5: 属性读取与 num_bits==8 校验（fixed_min 透传，bool 属性域即 0/1）
    const gert::RuntimeAttrs* attrs = ctx_->GetAttrs();
    if (attrs != nullptr) {
        const bool* fixed_min_ptr = attrs->GetBool(0);
        tiling->fixedMin = (fixed_min_ptr != nullptr) ? static_cast<int64_t>(*fixed_min_ptr) : 0;
        const int64_t* num_bits_ptr = attrs->GetInt(1);
        tiling->numBits = (num_bits_ptr != nullptr) ? *num_bits_ptr : 8;
    } else {
        tiling->fixedMin = 0;
        tiling->numBits = 8;
    }
    if (!CheckNumBits(tiling->numBits, ctx_->GetNodeName())) {
        return ge::GRAPH_FAILED;
    }

    // V7/V8: 空 tensor/占位走空切分（全 0 字段 + blockDim 1，kernel 空守卫直接返回）
    if (is_empty_) {
        tiling->dim0 = 0;
        tiling->blockFormer = 0;
        tiling->blockNum = 0;
        tiling->ubFormer = 0;
        tiling->ubLoopOfFormerBlock = 0;
        tiling->ubTailOfFormerBlock = 0;
        tiling->ubLoopOfTailBlock = 0;
        tiling->ubTailOfTailBlock = 0;
        ctx_->SetBlockDim(1);
        LogTilingData(ctx_->GetNodeName(), tiling);
        return GRAPH_SUCCESS;
    }

    // ---- elewise 一维切分（每核 blockFormer 基块 512 对齐 + UB 段 ubFormer 256B 对齐）----
    const bool isFp16 = (xDtype == ge::DataType::DT_FLOAT16);
    const int64_t minDtypeBits = isFp16 ? 16 : 32;
    const int64_t bytesPerElem = isFp16 ? kBytesPerElemFp16 : kBytesPerElemFp32;
    const int64_t dim0 = dim0_;

    // 1) 多核切分: 每核至少 4KB(bits) 数据
    int64_t coreNum = 1;
    if (dim0 <= (INT64_MAX - (kMinTilingBitsPerCore - 1)) / minDtypeBits) {
        coreNum = CeilDivSafe(dim0 * minDtypeBits, kMinTilingBitsPerCore);
    } else {
        coreNum = INT64_MAX; // 饱和，随后钳到可用核数（dim0*bits 溢出域必然超核数）
    }
    coreNum = std::min(std::max(coreNum, (int64_t)1), std::max((int64_t)compileInfo->coreNum, (int64_t)1));

    // 2) 每核基础元素数，512 对齐
    const int64_t quot = CeilDivSafe(dim0, coreNum);
    const int64_t blockFormer = (quot <= INT64_MAX - kElemAlignFactor) ?
                                    CeilDivSafe(quot, kElemAlignFactor) * kElemAlignFactor :
                                    INT64_MAX;

    // 3) 虚拟 block 数与尾 block 原始数据量
    const int64_t blockNum = CeilDivSafe(dim0, blockFormer);
    const int64_t blockTail = dim0 - (blockNum - 1) * blockFormer;

    // 4) UB 切分: ubFormer 256B 对齐（float 计），尾段 LoadAlign 整 256B 物理读界由对齐保证
    const int64_t maxElemNum = (ubSize - kUbFixedBytes) / bytesPerElem;
    const int64_t alignFactor = kUbAlignBytes / (int64_t)sizeof(float);
    const int64_t ubFormer = (maxElemNum / alignFactor) * alignFactor;
    // 极小 UB（容不下单段 256B 对齐缓冲）无法切分，按平台参数异常拒绝
    OP_CHECK_IF(ubFormer <= 0,
                OP_LOGE(ctx_->GetNodeName(),
                        "ActsULQ: UB size %ld too small for one 256B-aligned "
                        "segment",
                        ubSize),
                return ge::GRAPH_FAILED);

    // 5) 首/尾 block 的 UB 循环四元组（kernel.h 头注释契约: tail==0 时无尾段全满段）
    const int64_t ubLoopOfFormerBlock = CeilDivSafe(blockFormer, ubFormer);
    const int64_t ubTailOfFormerBlock = blockFormer - (ubLoopOfFormerBlock - 1) * ubFormer;
    const int64_t ubLoopOfTailBlock = CeilDivSafe(blockTail, ubFormer);
    const int64_t ubTailOfTailBlock = blockTail - (ubLoopOfTailBlock - 1) * ubFormer;

    tiling->dim0 = dim0;
    tiling->blockFormer = blockFormer;
    tiling->blockNum = blockNum;
    tiling->ubFormer = ubFormer;
    tiling->ubLoopOfFormerBlock = ubLoopOfFormerBlock;
    tiling->ubTailOfFormerBlock = ubTailOfFormerBlock;
    tiling->ubLoopOfTailBlock = ubLoopOfTailBlock;
    tiling->ubTailOfTailBlock = ubTailOfTailBlock;

    ctx_->SetBlockDim(blockNum);
    LogTilingData(ctx_->GetNodeName(), tiling);

    return GRAPH_SUCCESS;
}

ge::graphStatus ActsUlqTiling::RunTiling()
{
    ge::graphStatus ret = GetShapeInfo();
    if (ret != GRAPH_SUCCESS)
        return ret;

    // 单形态: RANK 模板分叉取消，TilingKey 钉 0（无 ASCENDC_TPL 二进制的默认派发键；
    // 不显式设置时框架读取侧为未初始化值）
    ctx_->SetTilingKey(0);
    return DoTilingAndSet();
}

static ge::graphStatus TilingFuncActsUlq(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin the tiling process for Arch35 architecture");
    ActsUlqTiling tiling(context);
    auto ret = tiling.RunTiling();
    if (ret != GRAPH_SUCCESS)
        return ret;
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = sysWorkspaceSize;
    return GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForActsUlq(gert::TilingParseContext* context)
{
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    auto compileInfo = context->GetCompiledInfo<ActsUlqCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto ap = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ap.GetCoreNumAiv();
    ap.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    OP_CHECK_IF(compileInfo->coreNum <= 0,
                OP_LOGE(context->GetNodeName(), "ActsULQ: invalid AIV core number %ld", (int64_t)compileInfo->coreNum),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(compileInfo->ubSize == 0, OP_LOGE(context->GetNodeName(), "ActsULQ: invalid UB size 0"),
                return ge::GRAPH_FAILED);
    return GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ActsULQ).Tiling(TilingFuncActsUlq).TilingParse<ActsUlqCompileInfo>(TilingPrepareForActsUlq);

} // namespace optiling
