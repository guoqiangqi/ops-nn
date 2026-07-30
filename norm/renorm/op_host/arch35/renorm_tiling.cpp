/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "exe_graph/runtime/runtime_attrs.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../op_kernel/arch35/renorm_tiling_data.h"
#include "../../op_kernel/arch35/renorm_tiling_key.h"

#include <cmath>
#include <set>

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr size_t WS_SYS_SIZE = 0U;
constexpr int64_t BUFFER_NUM = 2;
constexpr int64_t MIN_UB_ALIGN = 32;

// System workspace reserved by CANN framework for SyncAll() and other system intrinsics.
// Must be included at the beginning of workspace; user workspace starts after this.
// Reference: scatter_update, nll_loss_grad, fake_quant_with_min_max_vars_per_channel_gradient
constexpr uint64_t ASCENDC_TOOLS_WORKSPACE = 16UL * 1024UL * 1024UL;

// 模板编号 (与 tiling_key.h TEMPLATE 维度对应)
// 完整命名规则: <迭代顺序>_<特征>
//   迭代顺序: SliceMajor (外层遍历 sliceCount) / BlockMajor (外层遍历 numBlocks)
//   特征: Continuous (连续加载) / TwoLevel (两级切分) / CrossCoreReduction (跨核归约)
//         Stride (跨步加载) / VectorDirect (向量直存) / VectorGrouped (向量分组)
constexpr uint32_t TEMPLATE_SLICE_MAJOR_CONTINUOUS = 0;          // 原 A (SM-CT)
constexpr uint32_t TEMPLATE_SLICE_MAJOR_TWO_LEVEL = 1;           // 原 B (SM-TL)
constexpr uint32_t TEMPLATE_SLICE_MAJOR_CROSS_CORE_REDUCTION = 2;// 原 C (SM-CR)
constexpr uint32_t TEMPLATE_SLICE_MAJOR_STRIDE = 3;              // 原 D (SM-ST)
constexpr uint32_t TEMPLATE_BLOCK_MAJOR_VECTOR_DIRECT = 4;       // 原 E (BM-VD)
constexpr uint32_t TEMPLATE_BLOCK_MAJOR_VECTOR_GROUPED = 5;      // 原 F (BM-VG)

// Compare/Select 对齐要求: 32 字节 = 8 个 FP32 (与 kernel 中 CMP_ALIGN 一致)
constexpr int64_t CMP_ALIGN_ELEMENTS = 8;
// SetAtomicAdd/Max cache line 对齐: 64 字节 = 16 个 FP32
// 参考 lp_norm_v3 SLOT_STRIDE=16: "多核在64B内同时操作会导致随机覆写"
constexpr int64_t ATOMIC_ALIGN_ELEMENTS = 16;
// Template B uses SetAtomicAdd/Max pattern (参考 lp_norm_v3):
//   - 所有核原子累加到同一个 64B 对齐的 norm slot
//   - SetAtomicAdd 原子写直接到达 GM/L2，跨 cluster 可见性由硬件保证
//   - 64B 对齐避免多核写同一条 cache line 的 partial write 竞态
// 所有核均可安全使用，无 core count 限制。

// === canndev reduce 框架对齐常量 (reduce_tiling_v3.h) ===
// SMALL_SHAPE_THRESHOLD: canndev 中用于 atomic/group 判断的基础阈值
constexpr int64_t SMALL_SHAPE_THRESHOLD = 1024;
// BASE_2: canndev 通用常量
constexpr int64_t BASE_2 = 2;
// REDUCE_PRODUCT_COEFFICIENT: group reduce 的 reduceProduct 门槛系数
constexpr int64_t REDUCE_PRODUCT_COEFFICIENT = 64;

// Template D (SM-ST) 触发阈值: numBlocks <= 此值时使用 stride 模式
// stride 访问适合 numBlocks 较小 (一个 stride tile 能装下) 的场景
constexpr int64_t STRIDE_NUMBLOCKS_THRESHOLD = 256;

// normMode 常量
constexpr int32_t NORM_MODE_P_POSITIVE = 0;
constexpr int32_t NORM_MODE_P_ZERO = 1;
constexpr int32_t NORM_MODE_P_INF = 2;
constexpr int32_t NORM_MODE_MAXNORM_ZERO = 3;

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetShapeAttrsInfo(
    gert::TilingContext* context, int64_t& totalElements, int64_t& dimPositive,
    int64_t& sliceCount, int64_t& blockSize, int64_t& numBlocks, ge::DataType& dataType)
{
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    auto storageShape = inputShape->GetStorageShape();
    int64_t dimNum = static_cast<int64_t>(storageShape.GetDimNum());
    OP_CHECK_IF(dimNum < 2, OP_LOGE(context, "Renorm: dim num must be >= 2, got %lld", dimNum),
        return ge::GRAPH_FAILED);

    totalElements = storageShape.GetShapeSize();
    OP_CHECK_IF(totalElements <= 0, OP_LOGE(context, "Renorm: totalElements must be > 0"),
        return ge::GRAPH_FAILED);

    // 获取 attrs: p (float), dim (int64_t), maxnorm (float)
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* pPtr = attrs->GetAttrPointer<float>(0);
    const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, pPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, dimPtr);

    int64_t dim = *dimPtr;
    // 归一化 dim（负值 → 正值）
    if (dim < 0) {
        dim += dimNum;
    }
    OP_CHECK_IF(dim < 0 || dim >= dimNum,
        OP_LOGE(context, "Renorm: dim out of range, dim=%lld, dimNum=%lld", dim, dimNum),
        return ge::GRAPH_FAILED);
    dimPositive = dim;

    sliceCount = storageShape.GetDim(dim);
    OP_CHECK_IF(sliceCount <= 0, OP_LOGE(context, "Renorm: sliceCount must be > 0"),
        return ge::GRAPH_FAILED);

    // blockSize = prod(shape[dim+1:])
    blockSize = 1;
    for (int64_t i = dim + 1; i < dimNum; ++i) {
        blockSize *= storageShape.GetDim(i);
    }

    // numBlocks = prod(shape[:dim])
    numBlocks = 1;
    for (int64_t i = 0; i < dim; ++i) {
        numBlocks *= storageShape.GetDim(i);
    }

    // 校验 totalElements == sliceCount * blockSize * numBlocks
    OP_CHECK_IF(totalElements != sliceCount * blockSize * numBlocks,
        OP_LOGE(context, "Renorm: shape mismatch, totalElements=%lld, expected=%lld",
            totalElements, sliceCount * blockSize * numBlocks),
        return ge::GRAPH_FAILED);

    // 获取 dtype
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();

    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "Renorm: unsupported dtype");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetScalarParams(
    gert::TilingContext* context, float& p, float& maxNorm, int32_t& normMode)
{
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* pPtr = attrs->GetAttrPointer<float>(0);
    const float* maxnormPtr = attrs->GetAttrPointer<float>(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, pPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, maxnormPtr);

    p = *pPtr;
    maxNorm = *maxnormPtr;

    OP_CHECK_IF(p < 0.0f, OP_LOGE(context, "Renorm: p must be >= 0, got %f", p),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(maxNorm < 0.0f, OP_LOGE(context, "Renorm: maxNorm must be >= 0, got %f", maxNorm),
        return ge::GRAPH_FAILED);

    // 确定 normMode
    if (maxNorm == 0.0f) {
        normMode = NORM_MODE_MAXNORM_ZERO;
    } else if (p == 0.0f) {
        normMode = NORM_MODE_P_ZERO;
    } else if (std::isinf(p)) {
        normMode = NORM_MODE_P_INF;
    } else {
        normMode = NORM_MODE_P_POSITIVE;
    }

    return ge::GRAPH_SUCCESS;
}

static float GetEpsByDtype(ge::DataType dataType)
{
    switch (dataType) {
        case ge::DT_FLOAT:
            return 1e-12f;
        case ge::DT_FLOAT16:
            return 1e-7f;
        case ge::DT_BF16:
            return 1e-5f;
        default:
            return 1e-12f;
    }
}

// === canndev reduce 框架对齐: 模式判断函数 ===
// 参考 canndev reduce_tiling_v3.cc 的决策链:
//   ChooseArHighPrecision / ChooseAraHighPrecision → ChooseAtomic → ChooseGroupAxis
//   TilingProcess 优先级: highPrecision > atomic > groupReduce > normal
//
// renorm 的 reduce_axis = 除 dim 外的所有轴
//   totalOutputCount = sliceCount * blockSize  (A 轴, 非归约轴乘积)
//   totalReduceCount = numBlocks               (R 轴, 归约轴乘积)

// ChooseHighPrecision (对应 canndev ChooseAraHighPrecision)
// ARA 高精度触发条件 (对齐 canndev CheckIsAraHighPrecisionCase):
//   canndev 的 EliminateOne + FusedReduceAxis 会将 shape 变换为 3 维 ARA pattern:
//     1. EliminateOne: 移除值为 1 的轴
//     2. FusedReduceAxis: 若 reduceAxisOri[0]==0 (reduce 从轴0开始), padding A=1 → [1, R, A]
//     3. CheckIsAraHighPrecisionCase: inputShapeSize==3 && inputShape[0]==1 && !isLastAxisReduce
//   renorm 中 reduce_axis = 除 dim 外所有轴, 当 blockSize==1 (dim 是最后一维) 时:
//     reduce 轴 = [0..dim-1], 从轴0开始 → padding A=1 → 3维 ARA → 满足条件
//   因此 blockSize==1 等价于 ARA HighPrecision case
// 优化: 当 numBlocks(R轴) < sliceCount(A轴) 时, 沿 A 轴分核 (Template E) 并行度更高,
//       不走 HighPrecision (Template B) 避免 workspace 聚合开销
// 对应 Template B (SLICE_MAJOR_TWO_LEVEL)
static bool ChooseHighPrecision(int64_t blockSize, int64_t numBlocks, int64_t sliceCount)
{
    // ARA pattern: blockSize==1 时 reduce 轴从轴0开始, canndev padding 成 ARA
    if (blockSize != 1) {
        return false;
    }
    // 当 R轴(numBlocks) < A轴(sliceCount) 时, 沿 A 轴分核并行度更高, 走 Template E
    if (numBlocks < sliceCount) {
        return false;
    }
    // sc<=16 允许走 Template B (精度已修复)
    // 原限制: sc<=16 时 workspace <=1 cache line, L2 cache 一致性问题导致偶发精度失败
    // 已修复: 改用 SetAtomicAdd/Max 原子操作，原子写直接到达 GM/L2，
    //         跨 cluster 可见性由硬件保证 (参考 lp_norm_v3)
    // if (sliceCount <= ATOMIC_ALIGN_ELEMENTS) {
    //     return false;
    // }
    return true;
}

// ChooseAtomic (对应 canndev ChooseAtomicAR)
// AR atomic 触发条件 (reduce_tiling_v3.cc:256-263):
//   条件1: A < cores && R > A * 512  (SMALL_SHAPE_THRESHOLD / 2)
//   条件2: cores <= A && A%cores!=0 && R > A * 4096 (SMALL_SHAPE_THRESHOLD * 4)
// 对应 Template C (SM-CR)
static bool ChooseAtomic(int64_t totalOutputCount, int64_t totalReduceCount, int64_t coreNum)
{
    // AR atomic 条件1: A < cores && R > A * 512
    if (totalOutputCount < coreNum) {
        return totalReduceCount > totalOutputCount * SMALL_SHAPE_THRESHOLD / BASE_2;
    }
    // AR atomic 条件2: cores <= A && A%cores!=0 && R > A * 512
    // 注: canndev 原始阈值为 A*4096, 但 renorm 场景 R/A 较大时
    // Template A 的逐 slice 遍历效率低, 降低阈值到 A*512 提前触发 Template C
    if (totalOutputCount >= coreNum &&
        coreNum != 0 && totalOutputCount % coreNum != 0) {
        return totalReduceCount > totalOutputCount * SMALL_SHAPE_THRESHOLD / BASE_2;
    }
    return false;
}

// ChooseGroupAxis (对应 canndev ChooseGroupAxis)
// group reduce 触发条件 (reduce_tiling_v3.cc:338-406):
//   1. !EnableAtomic && !highPrecision (互斥)
//   2. commonProductExceptLastA < coreNum/2 (公共部分小)
//   3. reduceProduct >= coreNum * REDUCE_PRODUCT_COEFFICIENT(64) (R 轴足够大)
// renorm 简化: commonProductExceptLastA = 1 (只有 sliceCount*blockSize 一个 A 轴)
// 对应 Template F (BM-VG)
static bool ChooseGroupAxis(int64_t totalOutputCount, int64_t totalReduceCount, int64_t coreNum)
{
    // renorm: commonProductExceptLastA = 1 (单 A 轴), 恒 < coreNum/2
    // AR group: reduceProduct >= coreNum * 64
    if (totalReduceCount >= coreNum * REDUCE_PRODUCT_COEFFICIENT) {
        return true;
    }
    return false;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context, size_t wsSize)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = wsSize;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus RenormTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    int64_t totalElements;
    int64_t dimPositive;
    int64_t sliceCount;
    int64_t blockSize;
    int64_t numBlocks;
    ge::DataType dataType;
    OP_CHECK_IF(GetShapeAttrsInfo(context, totalElements, dimPositive,
        sliceCount, blockSize, numBlocks, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    float p;
    float maxNorm;
    int32_t normMode;
    OP_CHECK_IF(GetScalarParams(context, p, maxNorm, normMode) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetScalarParams error"), return ge::GRAPH_FAILED);

    // === 模板选择逻辑 (对齐 canndev reduce_tiling_v3.cc 决策链) ===
    // canndev renorm 的 reduce_axis = 除 dim 外的所有轴
    //   totalOutputCount = sliceCount * blockSize  (A 轴, 非归约轴)
    //   totalReduceCount = numBlocks               (R 轴, 归约轴)
    //
    // canndev 决策链 (优先级从高到低, 互斥):
    //   1. highPrecision → Template B (SM-TL)      [R >= 1000000]
    //   2. atomic        → Template C (SM-CR)      [A < cores && R > A*512]
    //   3. groupReduce   → Template F (BM-VG)      [R >= cores*64]
    //   4. normal        → Template A/E (SM-CT/BM-VD) [默认]
    //
    // 当前实现状态:
    //   - Template A/E: 已实现 (normal)
    //   - Template B/C/F: 未实现, fallback 到 A/E
    uint32_t templateId = TEMPLATE_SLICE_MAJOR_CONTINUOUS;
    size_t workspaceSize = WS_SYS_SIZE;

    int64_t typeSize = ge::GetSizeByDataType(dataType);
    int64_t ubBlockSize = GetUbBlockSize(context);
    if (typeSize <= 0 || ubBlockSize <= 0) {
        OP_LOGE(context, "Renorm: invalid typeSize=%lld or ubBlockSize=%lld",
            static_cast<long long>(typeSize), static_cast<long long>(ubBlockSize));
        return ge::GRAPH_FAILED;
    }

    // canndev 对齐: 计算 A 轴/R 轴规模
    int64_t totalOutputCount = sliceCount * blockSize;  // A 轴
    int64_t totalReduceCount = numBlocks;                // R 轴

    // canndev 决策链 (互斥, 优先级: highPrecision > atomic > group > normal)
    // ARA HighPrecision: blockSize==1 时, canndev padding A=1 变成 3维 ARA pattern
    bool needHighPrecision = ChooseHighPrecision(blockSize, numBlocks, sliceCount);
    // atomic/group 仅在非 HighPrecision (blockSize>1) 时判断
    bool needAtomic = !needHighPrecision && ChooseAtomic(totalOutputCount, totalReduceCount, coreNum);
    bool needGroup = !needHighPrecision && !needAtomic &&
                     ChooseGroupAxis(totalOutputCount, totalReduceCount, coreNum);

    // 模板路由 (按 canndev 优先级)
    if (needHighPrecision) {
        // canndev ARA HighPrecision 模式: workspace 二分归约
        // 触发条件: blockSize==1 → canndev padding A=1 → 3维 ARA pattern
        // 对应 Template B (SLICE_MAJOR_TWO_LEVEL): ARA HighPrecision BigDim Workspace
        templateId = TEMPLATE_SLICE_MAJOR_TWO_LEVEL;
        // Only launch cores with data (no idle cores) — required for SyncAll()
        // Pattern: batch_norm_v3 (SetBlockDim(usedCoreNum) + SetScheduleMode(1) + SyncAll)
        // SetAtomicAdd pattern: all cores atomically add/max to the same norm slot.
        int64_t effectiveCoreNum = coreNum;
        int64_t blocksPerCore = CeilDiv(numBlocks, effectiveCoreNum);
        if (blocksPerCore <= 0) {
            blocksPerCore = 1;
        }
        int64_t usedCoreNum = CeilDiv(numBlocks, blocksPerCore);
        // User workspace: [wsStride] (norm slot, Pass1 SetAtomicAdd output)
        //                 + [wsStride] (scale factors, Pass2 output, Pass3 input)
        // SetAtomicAdd pattern: all cores atomically add/max to the same slot.
        // Reference: lp_norm_v3 (SetAtomicAdd + SyncAll).
        // wsStride aligned to 64B (16 FP32) for DCache cache line safety
        int64_t wsStride = (sliceCount + ATOMIC_ALIGN_ELEMENTS - 1) / ATOMIC_ALIGN_ELEMENTS * ATOMIC_ALIGN_ELEMENTS;
        // Workspace: [wsStride] (norm slot) + [wsStride] (scale)
        // SetAtomicAdd pattern: all cores atomically add/max to the same norm slot.
        size_t userWsSize = static_cast<size_t>(2) * static_cast<size_t>(wsStride) *
                        static_cast<size_t>(sizeof(float));
        // Total workspace = system workspace (16MB for SyncAll) + user workspace
        workspaceSize = ASCENDC_TOOLS_WORKSPACE + userWsSize;
        OP_LOGI(context, "Renorm: ARA HighPrecision case (blockSize=1, reduceCount=%lld), "
            "use Template B (SM-TL), usedCoreNum=%lld, userWsSize=%zu, totalWsSize=%zu",
            static_cast<long long>(totalReduceCount), static_cast<long long>(usedCoreNum),
            userWsSize, workspaceSize);
    } else if (needAtomic) {
        // canndev atomic 模式: 沿 R 轴(numBlocks)分核 + 跨核聚合
        // 对应 Template C (SM-CR): 多核沿 R 轴分核, SetAtomicAdd 聚合 partial norm
        templateId = TEMPLATE_SLICE_MAJOR_CROSS_CORE_REDUCTION;
        int64_t blocksPerCore = CeilDiv(numBlocks, coreNum);
        if (blocksPerCore <= 0) {
            blocksPerCore = 1;
        }
        int64_t usedCoreNum = CeilDiv(numBlocks, blocksPerCore);
        // SetAtomicAdd pattern: all cores atomically add to a single norm slot.
        // Workspace: [wsStride] (single norm slot for SetAtomicAdd)
        // No per-core slots needed - hardware guarantees atomic visibility.
        int64_t wsStride = (sliceCount + ATOMIC_ALIGN_ELEMENTS - 1) / ATOMIC_ALIGN_ELEMENTS * ATOMIC_ALIGN_ELEMENTS;
        size_t userWsSize = static_cast<size_t>(wsStride) * sizeof(float);
        workspaceSize = ASCENDC_TOOLS_WORKSPACE + userWsSize;
        OP_LOGI(context, "Renorm: atomic case (outputCount=%lld, reduceCount=%lld), "
            "use Template C (SM-CR) SetAtomicAdd, usedCoreNum=%lld, coreNum=%lld, blocksPerCore=%lld, "
            "userWsSize=%zu, totalWsSize=%zu",
            static_cast<long long>(totalOutputCount), static_cast<long long>(totalReduceCount),
            static_cast<long long>(usedCoreNum), static_cast<long long>(coreNum),
            static_cast<long long>(blocksPerCore),
            userWsSize, workspaceSize);
    } else if (needGroup) {
        // canndev groupReduce 模式: R >= cores*64
        // blockSize > 1 → Template F (BM-VG): block-major 向量分组归约
        // blockSize == 1 → Template D (SM-ST) 或 E (BM-VD)
        if (blockSize > 1) {
            templateId = TEMPLATE_BLOCK_MAJOR_VECTOR_GROUPED;
            OP_LOGI(context, "Renorm: groupReduce case (reduceCount=%lld >= %lld), "
                "use Template F (BM-VG), blockSize=%lld",
                static_cast<long long>(totalReduceCount),
                static_cast<long long>(coreNum * REDUCE_PRODUCT_COEFFICIENT),
                static_cast<long long>(blockSize));
        } else if (numBlocks <= STRIDE_NUMBLOCKS_THRESHOLD) {
            templateId = TEMPLATE_SLICE_MAJOR_STRIDE;
            OP_LOGI(context, "Renorm: groupReduce case (reduceCount=%lld >= %lld), "
                "use Template D (SM-ST), numBlocks=%lld <= %lld",
                static_cast<long long>(totalReduceCount),
                static_cast<long long>(coreNum * REDUCE_PRODUCT_COEFFICIENT),
                static_cast<long long>(numBlocks),
                static_cast<long long>(STRIDE_NUMBLOCKS_THRESHOLD));
        } else {
            templateId = TEMPLATE_BLOCK_MAJOR_VECTOR_DIRECT;
            OP_LOGI(context, "Renorm: groupReduce case (reduceCount=%lld >= %lld), "
                "use Template E (BM-VD)",
                static_cast<long long>(totalReduceCount),
                static_cast<long long>(coreNum * REDUCE_PRODUCT_COEFFICIENT));
        }
    } else {
        // canndev normal 模式: 沿 A 轴(sliceCount)分核
        if (blockSize == 1) {
            // blockSize==1: 选择 Template D (stride) 或 Template E (vector direct)
            // D 适合 numBlocks 较小的场景 (stride 访问开销低)
            // E 适合 numBlocks 较大的场景 (向量累加效率高)
            if (numBlocks <= STRIDE_NUMBLOCKS_THRESHOLD) {
                templateId = TEMPLATE_SLICE_MAJOR_STRIDE;
                OP_LOGI(context, "Renorm: normal case (outputCount=%lld, reduceCount=%lld), "
                    "use Template D (SM-ST), numBlocks=%lld <= %lld",
                    static_cast<long long>(totalOutputCount), static_cast<long long>(totalReduceCount),
                    static_cast<long long>(numBlocks),
                    static_cast<long long>(STRIDE_NUMBLOCKS_THRESHOLD));
            } else {
                templateId = TEMPLATE_BLOCK_MAJOR_VECTOR_DIRECT;
                OP_LOGI(context, "Renorm: normal case (outputCount=%lld, reduceCount=%lld), "
                    "use Template E (BM-VD)",
                    static_cast<long long>(totalOutputCount), static_cast<long long>(totalReduceCount));
            }
        } else {
            // blockSize > 1: Template F (BM-VG) 向量分组归约, 比 Template A 标量逐 slice 更高效
            // Template A 逐 slice 标量 ReduceSum, 小 blockSize 时 GM 访问碎片化严重
            // Template F block-major 遍历 + Pattern Reduce, 向量化处理多 slice
            templateId = TEMPLATE_BLOCK_MAJOR_VECTOR_GROUPED;
            OP_LOGI(context, "Renorm: normal case (outputCount=%lld, reduceCount=%lld), "
                "use Template F (BM-VG), blockSize=%lld",
                static_cast<long long>(totalOutputCount), static_cast<long long>(totalReduceCount),
                static_cast<long long>(blockSize));
        }
    }

    // 设置 workspace (Template C 需要 workspace)
    OP_CHECK_IF(GetWorkspaceSize(context, workspaceSize) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    RenormTilingData* tiling = context->GetTilingData<RenormTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(RenormTilingData), 0, sizeof(RenormTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    // 填充公共 tiling 数据
    tiling->totalElements = totalElements;
    tiling->dim = dimPositive;
    tiling->sliceCount = sliceCount;
    tiling->blockSize = blockSize;
    tiling->numBlocks = numBlocks;
    tiling->p = p;
    tiling->maxNorm = maxNorm;
    tiling->eps = GetEpsByDtype(dataType);
    tiling->normMode = normMode;

    // === 按模板填充特定 tiling 数据 ===
    if (templateId == TEMPLATE_SLICE_MAJOR_TWO_LEVEL) {
        // Template B: SM-TL (ARA HighPrecision BigDim Workspace)
        // blockSize==1, GM layout: [numBlocks, sliceCount]
        // 多核沿 numBlocks(R轴) 分核, SetAtomicAdd/Max 聚合
        // Pass1: 每核累加 |x|^p → SetAtomicAdd/Max 到 workspace[sliceIdx] (同一位置)
        // Pass2 (block_idx==0): 读 workspace 聚合结果 → norm → scale → scaleGM
        // Pass3: 每核读 scaleGM, 应用 scale 到自己负责的 blocks
        // Only launch cores with data (no idle cores) — required for SyncAll()
        // Pattern: batch_norm_v3 (SetBlockDim(usedCoreNum) + SetScheduleMode(1) + SyncAll)
        // SetAtomicAdd pattern: all cores atomically add/max to the same norm slot.
        int64_t effectiveCoreNum = coreNum;
        int64_t blocksPerCore = CeilDiv(numBlocks, effectiveCoreNum);
        if (blocksPerCore <= 0) {
            blocksPerCore = 1;
        }
        int64_t usedCoreNum = CeilDiv(numBlocks, blocksPerCore);
        context->SetBlockDim(usedCoreNum);
        // SetScheduleMode(1): batch mode, all cores start simultaneously
        // Required for SyncAll() correctness (batch_norm_v3 pattern)
        context->SetScheduleMode(1);

        // sliceTileLength: sliceCount 方向的 tile 大小 (UB 切分)
        // Buffer 规划 (双缓冲): dataBuf0(typeSize) + dataBuf1(typeSize) + workBuf(4)
        //                       + normBuf(4) + scaleBuf(4) + tmpBuf(4) + maskBuf(1)
        //                       + zerosBuf(4) + onesBuf(4) + maxNormBuf(4)
        // 共 7 个 FP32 buffer + 2 个 dataBuf + 1 个 maskBuf
        int64_t bytesPerElement = typeSize * 2 + 4 * 7 + 1;
        int64_t availableUb = static_cast<int64_t>(ubSize) - 512;
        int64_t sliceTileLength = availableUb / bytesPerElement;
        sliceTileLength = FloorAlign(sliceTileLength, CMP_ALIGN_ELEMENTS);
        if (sliceTileLength <= 0) {
            OP_LOGE(context, "Renorm: invalid sliceTileLength=%lld for Template B, ubSize=%u, typeSize=%lld",
                static_cast<long long>(sliceTileLength), ubSize, static_cast<long long>(typeSize));
            return ge::GRAPH_FAILED;
        }
        tiling->sliceTileLength = sliceTileLength;
        tiling->tileLength = sliceTileLength;  // 复用 tileLength 字段
        tiling->reduceSplitsPerCore = blocksPerCore;
        // Store USER workspace size (excluding 16MB system workspace) for kernel SetGlobalBuffer
        tiling->workspaceSize = static_cast<int64_t>(workspaceSize - ASCENDC_TOOLS_WORKSPACE);

        OP_LOGI(context, "Renorm: Template B tiling, sliceCount=%lld, numBlocks=%lld, usedCoreNum=%lld, "
            "blocksPerCore=%lld, sliceTileLength=%lld, userWsSize=%lld, totalWsSize=%zu",
            static_cast<long long>(sliceCount), static_cast<long long>(numBlocks),
            static_cast<long long>(usedCoreNum), static_cast<long long>(blocksPerCore),
            static_cast<long long>(sliceTileLength),
            static_cast<long long>(tiling->workspaceSize), workspaceSize);
    } else if (templateId == TEMPLATE_SLICE_MAJOR_CROSS_CORE_REDUCTION) {
        // Template C: SM-CR (Slice-Major Cross-Core Reduction)
        // blockSize>=1, GM layout: [numBlocks, sliceCount, blockSize]
        // 多核沿 numBlocks(R轴) 分核, workspace 聚合 partial norm
        // 需要系统 workspace (16MB for SyncAll) + 用户 workspace
        int64_t blocksPerCore = CeilDiv(numBlocks, coreNum);
        if (blocksPerCore <= 0) {
            blocksPerCore = 1;
        }
        int64_t usedCoreNum = CeilDiv(numBlocks, blocksPerCore);
        context->SetBlockDim(usedCoreNum);
        // SetScheduleMode(1): batch mode, all cores start simultaneously
        // Required for SyncAll() correctness (batch_norm_v3 pattern)
        context->SetScheduleMode(1);

        // alignedBlockSize: 对齐到 32 字节 (UB 对齐要求), 确保逐 slice 加载时
        // dataLocal[sliceIdx * alignedBlockSize] 地址 32 字节对齐
        int64_t ubAlignElements = MIN_UB_ALIGN / typeSize;  // FP32: 8, FP16/BF16: 16
        int64_t alignedBlockSize = (blockSize + ubAlignElements - 1) / ubAlignElements * ubAlignElements;

        // batchBlocks: 每次迭代处理的 block 数, 批量加载减少循环开销
        // UB 布局: [sliceCount, batchBlocks * alignedBlockSize]
        // 每元素开销: dataBuf(typeSize) + workBuf(4) + maskBuf(1) + zerosBuf(4) + onesBuf(4) + tmpBuf(4)
        int64_t perElementBytes = typeSize + 17;
        int64_t reservedUb = 8192;  // pipe overhead + fixed buffers + alignment + safety
        int64_t availableUb = static_cast<int64_t>(ubSize) - reservedUb;
        int64_t maxBatchElements = availableUb / perElementBytes;
        int64_t batchBlocks = maxBatchElements / (sliceCount * alignedBlockSize);
        if (batchBlocks > blocksPerCore) {
            batchBlocks = blocksPerCore;
        }
        if (batchBlocks > 64) {
            batchBlocks = 64;  // cap for safety
        }
        if (batchBlocks < 1) {
            batchBlocks = 1;
        }

        tiling->tileLength = batchBlocks * sliceCount * alignedBlockSize;  // [sliceCount, batchBlocks*alignedBlockSize]
        tiling->reduceSplitsPerCore = blocksPerCore;
        tiling->blockFactor = batchBlocks;  // 传递 batchBlocks 给 kernel
        // Store USER workspace size (excluding 16MB system workspace) for kernel SetGlobalBuffer
        tiling->workspaceSize = static_cast<int64_t>(workspaceSize - ASCENDC_TOOLS_WORKSPACE);

        OP_LOGI(context, "Renorm: Template C tiling, sliceCount=%lld, blockSize=%lld, numBlocks=%lld, "
            "usedCoreNum=%lld, blocksPerCore=%lld, batchBlocks=%lld, userWsSize=%lld (coreNum=%lld slots)",
            static_cast<long long>(sliceCount), static_cast<long long>(blockSize),
            static_cast<long long>(numBlocks), static_cast<long long>(usedCoreNum),
            static_cast<long long>(blocksPerCore), static_cast<long long>(batchBlocks),
            static_cast<long long>(tiling->workspaceSize),
            static_cast<long long>(coreNum));
    } else if (templateId == TEMPLATE_BLOCK_MAJOR_VECTOR_DIRECT) {
        // Template E: BM-VD
        // canndev normal 模式: 沿 A 轴(sliceCount)分核
        int64_t usedCoreNum = std::min(sliceCount, coreNum);
        if (usedCoreNum <= 0) {
            usedCoreNum = 1;
        }
        tiling->slicesPerCore = CeilDiv(sliceCount, usedCoreNum);
        usedCoreNum = CeilDiv(sliceCount, tiling->slicesPerCore);
        context->SetBlockDim(usedCoreNum);

        OP_LOGI(context, "Renorm: Template E tiling, sliceCount=%lld, numBlocks=%lld, usedCoreNum=%lld, "
            "slicesPerCore=%lld, mode=%s",
            static_cast<long long>(sliceCount), static_cast<long long>(numBlocks),
            static_cast<long long>(usedCoreNum), static_cast<long long>(tiling->slicesPerCore),
            needHighPrecision ? "highPrecision" : (needAtomic ? "atomic" :
            (needGroup ? "groupReduce" : "normal")));

        // sliceTileLength 计算 (DESIGN.md §10.6.5)
        // Buffer: dataBuf0(typeSize) + dataBuf1(typeSize) + workBuf(4) + normBuf(4) + scaleBuf(4) + maskBuf(1)
        //         + zerosBuf(4) + onesBuf(4) + maxNormBuf(4) + tmpBuf(4)
        // 总计: typeSize*2 + 7*4 + 1 = typeSize*2 + 29 bytes/element
        int64_t bytesPerSlice = typeSize * 2 + 4 * 7 + 1;  // 2x dataBuf (双缓冲) + 7 FP32 buffers + mask
        int64_t availableUb = static_cast<int64_t>(ubSize) - 512;  // 预留 512B for pipe overhead
        int64_t sliceTileLength = availableUb / bytesPerSlice;
        sliceTileLength = FloorAlign(sliceTileLength, CMP_ALIGN_ELEMENTS);
        if (sliceTileLength <= 0) {
            OP_LOGE(context, "Renorm: invalid sliceTileLength=%lld, ubSize=%u, typeSize=%lld",
                static_cast<long long>(sliceTileLength), ubSize, static_cast<long long>(typeSize));
            return ge::GRAPH_FAILED;
        }
        tiling->sliceTileLength = sliceTileLength;
        tiling->tileLength = sliceTileLength;  // 复用 tileLength 字段
    } else if (templateId == TEMPLATE_SLICE_MAJOR_STRIDE) {
        // Template D: SM-ST (Slice-Major, Single Buffer)
        // blockSize==1, 沿 sliceCount 分核, 单缓冲 block-major 遍历
        int64_t usedCoreNum = std::min(sliceCount, coreNum);
        if (usedCoreNum <= 0) {
            usedCoreNum = 1;
        }
        tiling->slicesPerCore = CeilDiv(sliceCount, usedCoreNum);
        usedCoreNum = CeilDiv(sliceCount, tiling->slicesPerCore);
        context->SetBlockDim(usedCoreNum);

        // sliceTileLength: sliceCount 方向的 tile 大小 (单缓冲)
        // UB: dataBuf(typeSize) + workBuf(4) + normBuf(4) + scaleBuf(4)
        //     + maskBuf(1) + zerosBuf(4) + onesBuf(4) + maxNormBuf(4) + tmpBuf(4)
        //     = typeSize + 25 bytes/element (单缓冲, 比 Template E 少一个 dataBuf)
        int64_t overhead = 512;
        int64_t bytesPerElement = typeSize + 4 + 4 + 4 + 1 + 4 + 4 + 4 + 4;
        int64_t availableUb = static_cast<int64_t>(ubSize) - overhead;
        int64_t sliceTileLength = availableUb / bytesPerElement;
        sliceTileLength = FloorAlign(sliceTileLength, CMP_ALIGN_ELEMENTS);
        if (sliceTileLength <= 0) {
            OP_LOGE(context, "Renorm: invalid sliceTileLength=%lld for Template D, ubSize=%u, typeSize=%lld",
                static_cast<long long>(sliceTileLength), ubSize, static_cast<long long>(typeSize));
            return ge::GRAPH_FAILED;
        }
        tiling->sliceTileLength = sliceTileLength;

        OP_LOGI(context, "Renorm: Template D tiling, sliceCount=%lld, numBlocks=%lld, usedCoreNum=%lld, "
            "slicesPerCore=%lld, sliceTileLength=%lld, mode=%s",
            static_cast<long long>(sliceCount), static_cast<long long>(numBlocks),
            static_cast<long long>(usedCoreNum), static_cast<long long>(tiling->slicesPerCore),
            static_cast<long long>(sliceTileLength),
            needGroup ? "groupReduce" : "normal");
    } else if (templateId == TEMPLATE_BLOCK_MAJOR_VECTOR_GROUPED) {
        // Template F: BM-VG (Block-Major Vector Grouped)
        // blockSize > 1, 沿 sliceCount 分核, block-major 遍历 + 组内 Pattern Reduce
        int64_t usedCoreNum = std::min(sliceCount, coreNum);
        if (usedCoreNum <= 0) {
            usedCoreNum = 1;
        }
        tiling->slicesPerCore = CeilDiv(sliceCount, usedCoreNum);
        usedCoreNum = CeilDiv(sliceCount, tiling->slicesPerCore);
        context->SetBlockDim(usedCoreNum);

        // alignedBlockSize: blockSize 对齐到 CMP_ALIGN (8), 与 kernel 中一致
        int64_t alignedBlockSize = (blockSize + CMP_ALIGN_ELEMENTS - 1) / CMP_ALIGN_ELEMENTS * CMP_ALIGN_ELEMENTS;

        // sliceTileLength: sliceCount 方向的 tile 大小
        // UB 布局: [sliceTile, alignedBlockSize] per buffer
        //   dataBuf(typeSize) + workBuf(4) + scaleTensorBuf(4) + maskBuf(1) + zerosBuf(4) + onesBuf(4)
        //   = (typeSize + 13) * alignedBlockSize bytes per slice element
        //   + normBuf(4) + scaleBuf(4) + maxNormBuf(4) + tmpBuf(4) = 16 bytes per slice element
        int64_t overhead = 512;
        int64_t availableUb = static_cast<int64_t>(ubSize) - overhead;
        int64_t bytesPerSlice = alignedBlockSize * (typeSize + 4 + 4 + 1 + 4 + 4) + 4 * 4;
        int64_t sliceTileLength = availableUb / bytesPerSlice;
        sliceTileLength = FloorAlign(sliceTileLength, CMP_ALIGN_ELEMENTS);
        if (sliceTileLength <= 0) {
            OP_LOGE(context, "Renorm: invalid sliceTileLength=%lld for Template F, ubSize=%u, typeSize=%lld, blockSize=%lld",
                static_cast<long long>(sliceTileLength), ubSize, static_cast<long long>(typeSize),
                static_cast<long long>(blockSize));
            return ge::GRAPH_FAILED;
        }
        tiling->sliceTileLength = sliceTileLength;

        OP_LOGI(context, "Renorm: Template F tiling, sliceCount=%lld, blockSize=%lld, numBlocks=%lld, "
            "usedCoreNum=%lld, slicesPerCore=%lld, sliceTileLength=%lld, alignedBlockSize=%lld",
            static_cast<long long>(sliceCount), static_cast<long long>(blockSize),
            static_cast<long long>(numBlocks), static_cast<long long>(usedCoreNum),
            static_cast<long long>(tiling->slicesPerCore), static_cast<long long>(sliceTileLength),
            static_cast<long long>(alignedBlockSize));
    } else {
        // Template A: SM-CT (默认, blockSize > 1)
        // canndev normal 模式: 沿 A 轴(sliceCount)分核
        int64_t usedCoreNum = std::min(sliceCount, coreNum);
        if (usedCoreNum <= 0) {
            usedCoreNum = 1;
        }
        tiling->slicesPerCore = CeilDiv(sliceCount, usedCoreNum);
        usedCoreNum = CeilDiv(sliceCount, tiling->slicesPerCore);
        context->SetBlockDim(usedCoreNum);

        OP_LOGI(context, "Renorm: Template A tiling, sliceCount=%lld, blockSize=%lld, numBlocks=%lld, "
            "usedCoreNum=%lld, slicesPerCore=%lld, mode=%s",
            static_cast<long long>(sliceCount), static_cast<long long>(blockSize),
            static_cast<long long>(numBlocks), static_cast<long long>(usedCoreNum),
            static_cast<long long>(tiling->slicesPerCore),
            needHighPrecision ? "highPrecision" : (needAtomic ? "atomic" :
            (needGroup ? "groupReduce" : "normal")));

        // 计算 tileLength（chunk 大小）
        // Buffer 规划: dataBuf(typeSize) + workBuf(4) + maskBuf(1) + zerosBuf(4) + onesBuf(4) + reduceBuf(32) + scaleBuf(32)
        int64_t overhead = 64;
        int64_t availableUb = static_cast<int64_t>(ubSize) - overhead;
        int64_t bytesPerElement = typeSize + 4 + 1 + 4 + 4;
        int64_t tileLength = availableUb / bytesPerElement;
        tileLength = FloorAlign(tileLength, ubBlockSize);
        if (tileLength <= 0) {
            OP_LOGE(context, "Renorm: invalid tileLength=%lld, ubSize=%u, typeSize=%lld",
                static_cast<long long>(tileLength), ubSize, static_cast<long long>(typeSize));
            return ge::GRAPH_FAILED;
        }
        if (tileLength > blockSize && blockSize > 0) {
            tileLength = FloorAlign(blockSize, ubBlockSize);
            if (tileLength <= 0) {
                tileLength = blockSize;
            }
        }
        tiling->tileLength = tileLength;
    }

    // 设置 APT 模板参数
    uint32_t dType = static_cast<uint32_t>(dataType);
    ASCENDC_TPL_SEL_PARAM(context, dType, templateId);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForRenorm([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct RenormCompileInfo {};

IMPL_OP_OPTILING(Renorm).Tiling(RenormTilingFunc).TilingParse<RenormCompileInfo>(TilingParseForRenorm);

} // namespace optiling
