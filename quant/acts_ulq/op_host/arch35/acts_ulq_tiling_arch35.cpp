/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ActsULQ Host Tiling：REGISTER_NONE_TILING（tilingKey 恒 0，dtype 分发在 FE 二进制选择层）；
// 线性扁平切分 + 恒双缓冲（tileLength 按形态份额预算反推）+ AIV 多核均摊
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "exe_graph/runtime/tiling_context.h"
#include "../../op_kernel/arch35/acts_ulq_tiling_data.h"

namespace optiling {

// 编译信息：coreNum/ubSize 运行时平台查询（TilingParse 模板契约：必须定义）
struct ActsUlqCompileInfo {
    int64_t coreNum = 0;
    uint64_t ubSize = 0;
};

constexpr uint32_t ALIGN_ELEM = 128U;             // 主 tile 128 元素对齐（向量对齐下限）
constexpr uint64_t TOTAL_ELEM_LIMIT = 1ULL << 31; // totalElements 取值域 [0, 2^31)
constexpr size_t WORKSPACE_NUM = 1;
constexpr size_t WS_SYS_SIZE = 0U;

// 逐元素 UB 份额（字节/元素，恒双缓冲口径）：
// fp32·浮点 mask=24；fp32·BOOL mask=18；fp16·浮点 mask=26；fp16·BOOL mask=20
static uint32_t BytesPerElement(bool isFp16, bool maskBool)
{
    if (isFp16) {
        return maskBool ? 20U : 26U; // 形态 2 / 形态 1（mask 不经 BC / 含 BC Cast 中转）
    }
    return maskBool ? 18U : 24U; // 形态 4 / 形态 3（B1b/B2b 1 字节 / B1–B4 fp32）
}

// 静态 shape 判定（-1/-2 为未知维标记，动态 shape 跳过标量校验）
static bool ShapeHasUnknownDim(const gert::Shape& s)
{
    for (int64_t d = 0; d < s.GetDimNum(); d++) {
        if (s.GetDim(d) == -1 || s.GetDim(d) == -2) {
            return true;
        }
    }
    return false;
}

static int64_t ShapeStaticSize(const gert::Shape& s)
{
    int64_t sz = 1;
    for (int64_t d = 0; d < s.GetDimNum(); d++) {
        int64_t dim = s.GetDim(d);
        if (dim < 0) {
            return -1;
        }
        sz *= dim;
    }
    return sz;
}

class ActsUlqTiling {
public:
    explicit ActsUlqTiling(gert::TilingContext* context) : ctx_(context) {}

    ge::graphStatus Prepare()
    {
        fe::PlatFormInfos* platformInfoPtr = ctx_->GetPlatformInfo();
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, platformInfoPtr);
        platform_ascendc::PlatformAscendC ascendcPlatform(platformInfoPtr);
        coreNum_ = ascendcPlatform.GetCoreNumAiv();
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
        OP_CHECK_IF(coreNum_ <= 0, OP_LOGE(ctx_, "ActsULQ: coreNum invalid: %ld", static_cast<long>(coreNum_)),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(ubSize_ == 0, OP_LOGE(ctx_, "ActsULQ: ubSize is 0"), return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus DoTiling()
    {
        bool isFp16 = false;
        bool maskBool = false;
        auto ret = ValidateInputs(isFp16, maskBool);
        OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(ctx_, "ActsULQ: tiling validate failed"), return ret);

        // ---- 线性合轴（未知维 -1/-2 保守取 0 → 空 Tensor 短路；dynamicCompileStatic 口径）----
        const auto* shapeStorage = ctx_->GetInputShape(0);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, shapeStorage);
        const gert::Shape& shape = shapeStorage->GetOriginShape(); // 合轴取 origin（ND 连续视图）
        uint64_t total = 1;
        for (int64_t d = 0; d < shape.GetDimNum(); d++) {
            int64_t dim = shape.GetDim(d);
            OP_CHECK_IF(dim < -2, OP_LOGE(ctx_, "ActsULQ: invalid dim %ld of x", static_cast<long>(dim)),
                        return ge::GRAPH_FAILED);
            total *= (dim < 0) ? 0 : static_cast<uint64_t>(dim);
        }
        OP_CHECK_IF(total >= TOTAL_ELEM_LIMIT,
                    OP_LOGE(ctx_, "ActsULQ: totalElements %llu exceeds domain [0, 2^31)",
                            static_cast<unsigned long long>(total)),
                    return ge::GRAPH_FAILED);
        totalElements_ = total;

        // ---- workspace slot 声明（即使为 0 也必须声明，否则运行时不绑定 workspace 指针）----
        size_t* currentWorkspace = ctx_->GetWorkspaceSizes(WORKSPACE_NUM);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, currentWorkspace);
        currentWorkspace[0] = WS_SYS_SIZE;

        // ---- 空 Tensor 短路（tileCount=0、usedCore=1；kernel 入口 totalElements==0 结构短路）----
        if (totalElements_ == 0) {
            OP_CHECK_IF(FillTilingData(TilePlan{0, 0, 0, 0, 0, 1}) != ge::GRAPH_SUCCESS,
                        OP_LOGE(ctx_, "ActsULQ: fill tiling data failed"), return ge::GRAPH_FAILED);
            ctx_->SetBlockDim(1);
            OP_LOGI(ctx_->GetNodeName(), "ActsULQ tiling: empty tensor short-circuit (totalElements=0).");
            return ge::GRAPH_SUCCESS;
        }

        // ---- UB/多核切分 + 填 TilingData + SetBlockDim（tilingKey 已在入口置 0：REGISTER_NONE_TILING）----
        const TilePlan plan = ComputeTiles(ubSize_, coreNum_, totalElements_, isFp16, maskBool);
        OP_CHECK_IF(FillTilingData(plan) != ge::GRAPH_SUCCESS, OP_LOGE(ctx_, "ActsULQ: fill tiling data failed"),
                    return ge::GRAPH_FAILED);
        ctx_->SetBlockDim(static_cast<uint32_t>(plan.usedCore));

        OP_LOGI(ctx_->GetNodeName(),
                "ActsULQ tiling: totalElements=%llu tileLength=%llu tileCount=%llu usedCore=%llu bpe=%u",
                static_cast<unsigned long long>(totalElements_), static_cast<unsigned long long>(plan.tileLength),
                static_cast<unsigned long long>(plan.tileCount), static_cast<unsigned long long>(plan.usedCore),
                BytesPerElement(isFp16, maskBool));
        return ge::GRAPH_SUCCESS;
    }

private:
    // 切分结果（纯数据，两路径共用）
    struct TilePlan {
        uint64_t tileLength;
        uint64_t tileTail;
        uint64_t tileCount;
        uint64_t tilesPerCore;
        uint64_t coresTail;
        uint64_t usedCore;
    };

    // ---- 输入/输出/attr 校验（顺序：dtype→format→维度→attr→shape→输出 dtype 防御）----
    ge::graphStatus ValidateInputs(bool& isFp16, bool& maskBool)
    {
        const auto* xDesc = ctx_->GetInputDesc(0);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, xDesc);
        auto xDtype = xDesc->GetDataType();
        isFp16 = (xDtype == ge::DT_FLOAT16);
        OP_CHECK_IF(xDtype != ge::DT_FLOAT16 && xDtype != ge::DT_FLOAT,
                    OP_LOGE(ctx_, "ActsULQ: unsupported dtype of x, got %d", static_cast<int>(xDtype)),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(xDesc->GetFormat().GetOriginFormat() != ge::FORMAT_ND,
                    OP_LOGE(ctx_, "ActsULQ: unsupported format of x, only ND is supported"), return ge::GRAPH_FAILED);
        for (int64_t i = 1; i <= 2; i++) {
            const auto* clampDesc = ctx_->GetInputDesc(i);
            OP_CHECK_NULL_WITH_CONTEXT(ctx_, clampDesc);
            OP_CHECK_IF(
                clampDesc->GetDataType() != xDtype,
                OP_LOGE(ctx_, "ActsULQ: dtype mismatch: input %ld dtype must equal x dtype", static_cast<long>(i)),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                clampDesc->GetFormat().GetOriginFormat() != ge::FORMAT_ND,
                OP_LOGE(ctx_, "ActsULQ: unsupported format of input %ld, only ND is supported", static_cast<long>(i)),
                return ge::GRAPH_FAILED);
        }

        // ---- 输出 dtype 防御性校验（mask 边 dtype 决定 UB 份额选择，越域拒绝）----
        // y/x_clamped_loss 恒 x.dtype；mask ∈ {x.dtype, DT_BOOL} 且两 mask 一致
        const auto* yDesc = ctx_->GetOutputDesc(0);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, yDesc);
        OP_CHECK_IF(yDesc->GetDataType() != xDtype,
                    OP_LOGE(ctx_, "ActsULQ: output y dtype must be x dtype %d", static_cast<int>(xDtype)),
                    return ge::GRAPH_FAILED);
        const auto* maskMinDesc = ctx_->GetOutputDesc(1);
        const auto* maskMaxDesc = ctx_->GetOutputDesc(2);
        const auto* lossDesc = ctx_->GetOutputDesc(3);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, maskMinDesc);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, maskMaxDesc);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, lossDesc);
        OP_CHECK_IF(lossDesc->GetDataType() != xDtype,
                    OP_LOGE(ctx_, "ActsULQ: output x_clamped_loss dtype must be x dtype %d", static_cast<int>(xDtype)),
                    return ge::GRAPH_FAILED);
        ge::DataType maskMinDtype = maskMinDesc->GetDataType();
        ge::DataType maskMaxDtype = maskMaxDesc->GetDataType();
        if (maskMinDtype == ge::DT_UNDEFINED) { // 未显式声明：按规范形态（x.dtype）
            maskMinDtype = xDtype;
        }
        if (maskMaxDtype == ge::DT_UNDEFINED) {
            maskMaxDtype = xDtype;
        }
        OP_CHECK_IF(maskMinDtype != maskMaxDtype, OP_LOGE(ctx_, "ActsULQ: mask outputs dtype must be consistent"),
                    return ge::GRAPH_FAILED);
        // tiling 只区分「BOOL/浮点」两种 UB 份额（具体 IO dtype 组合是否命中二进制由 FE
        // 二进制选择层拒绝）；这里仅防御 UB 份额越域值（如 INT32），不强制浮点 mask 与 x 同宽。
        const bool maskIsFloat = (maskMinDtype == ge::DT_FLOAT || maskMinDtype == ge::DT_FLOAT16);
        OP_CHECK_IF(maskMinDtype != ge::DT_BOOL && !maskIsFloat,
                    OP_LOGE(ctx_, "ActsULQ: mask output dtype must be a float dtype or DT_BOOL, got %d",
                            static_cast<int>(maskMinDtype)),
                    return ge::GRAPH_FAILED);
        maskBool = (maskMinDtype == ge::DT_BOOL);

        const auto* shapeStorage = ctx_->GetInputShape(0);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, shapeStorage);
        const gert::Shape& shape = shapeStorage->GetOriginShape(); // 合轴取 origin（ND 连续视图）
        for (int64_t i = 1; i <= 2; i++) {
            const auto* clampStorage = ctx_->GetInputShape(i);
            OP_CHECK_NULL_WITH_CONTEXT(ctx_, clampStorage);
            const gert::Shape& clampShape = clampStorage->GetOriginShape();
            if (!ShapeHasUnknownDim(clampShape)) {
                OP_CHECK_IF(ShapeStaticSize(clampShape) != 1,
                            OP_LOGE(ctx_, "ActsULQ: clamp_min/clamp_max must be scalar with size 1"),
                            return ge::GRAPH_FAILED);
            } // 动态 shape（-1/-2）跳过标量校验
        }

        const auto* attrs = ctx_->GetAttrs();
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, attrs);
        const auto* fixedMinAttr = attrs->GetAttrPointer<bool>(0);
        const auto* numBitsAttr = attrs->GetAttrPointer<int64_t>(1);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, fixedMinAttr);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, numBitsAttr);
        OP_CHECK_IF(*numBitsAttr != 8,
                    OP_LOGE(ctx_, "ActsULQ: num_bits only supports 8, got %ld", static_cast<long>(*numBitsAttr)),
                    return ge::GRAPH_FAILED);
        fixedMin_ = (*fixedMinAttr) ? 1U : 0U;
        return ge::GRAPH_SUCCESS;
    }

    // ---- 纯切分计算（bpe→ubTileCap→tileLength→tileCount/tail→多核均摊）----
    static TilePlan ComputeTiles(uint64_t ubSize, int64_t coreNum, uint64_t totalElements, bool isFp16, bool maskBool)
    {
        const uint32_t bpe = BytesPerElement(isFp16, maskBool);
        const uint64_t ubTileCap = ubSize / bpe;
        uint64_t tileLength = std::min<uint64_t>(ubTileCap, totalElements) / ALIGN_ELEM * ALIGN_ELEM;
        if (tileLength == 0) {
            tileLength = std::min<uint64_t>(ubTileCap, static_cast<uint64_t>(ALIGN_ELEM)); // 退化保护
        }
        const uint64_t tileCount = (totalElements + tileLength - 1) / tileLength;
        const uint64_t tileTail = totalElements - (tileCount - 1) * tileLength;
        const uint64_t usedCore = std::max<uint64_t>(1, std::min<uint64_t>(coreNum, tileCount));
        const uint64_t tilesPerCore = tileCount / usedCore;
        const uint64_t coresTail = tileCount % usedCore;
        return TilePlan{tileLength, tileTail, tileCount, tilesPerCore, coresTail, usedCore};
    }

    // ---- 填 TilingData（基础字段 + 切分字段，两路径共用）----
    ge::graphStatus FillTilingData(const TilePlan& plan)
    {
        auto* td = ctx_->GetTilingData<ActsUlqTilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, td);
        td->totalElements = static_cast<uint32_t>(totalElements_);
        td->fixedMin = fixedMin_;
        td->numBits = 8U;
        td->tileLength = static_cast<uint32_t>(plan.tileLength);
        td->tileTail = static_cast<uint32_t>(plan.tileTail);
        td->tileCount = static_cast<uint32_t>(plan.tileCount);
        td->tilesPerCore = static_cast<uint32_t>(plan.tilesPerCore);
        td->coresTail = static_cast<uint32_t>(plan.coresTail);
        td->usedCoreNum = static_cast<uint32_t>(plan.usedCore);
        return ge::GRAPH_SUCCESS;
    }

private:
    gert::TilingContext* ctx_ = nullptr;
    int64_t coreNum_ = 0;
    uint64_t ubSize_ = 0;
    uint64_t totalElements_ = 0;
    uint32_t fixedMin_ = 0;
};

static ge::graphStatus ActsUlqTilingParse([[maybe_unused]] gert::TilingParseContext* context)
{
    // 编译信息占位（模板契约：必须定义，入图场景依赖）；实际平台查询在 TilingFunc 内进行
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ActsUlqTilingFunc(gert::TilingContext* context)
{
    // nullptr 守卫（A10 豁免行锚点 "context is nullptr"）
    if (context == nullptr) {
        OP_LOGE("ActsUlq", "ActsULQ: tiling context is nullptr");
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(0);
    ActsUlqTiling tiling(context);
    auto ret = tiling.Prepare();
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "ActsULQ: tiling prepare failed"), return ret);
    return tiling.DoTiling();
}

IMPL_OP_OPTILING(ActsUlq).Tiling(ActsUlqTilingFunc).TilingParse<ActsUlqCompileInfo>(ActsUlqTilingParse);

} // namespace optiling
