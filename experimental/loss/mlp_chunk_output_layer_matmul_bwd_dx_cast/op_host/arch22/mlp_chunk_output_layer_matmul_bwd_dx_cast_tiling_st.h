/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef _MLP_CHUNK_MATMUL_LAYER_MM_BWDDX_CAST_TILING_ST_
#define _MLP_CHUNK_MATMUL_LAYER_MM_BWDDX_CAST_TILING_ST_

#include <cmath>

#include "mlp_chunk_output_layer_matmul_bwd_dx_cast_tiling.h"
#include <type_traits>

#include "log/log.h"
#include "register/op_impl_registry.h"

namespace optiling {

template <typename T, typename U = T>
inline auto ceil_div(T a, U b) ->
    typename std::enable_if<std::is_integral<T>::value && std::is_integral<U>::value, decltype(a + b)>::type
{
    return (a + b - 1) / b;
}

template <typename T, typename U = T>
inline auto round_up(T a, U b) ->
    typename std::enable_if<std::is_integral<T>::value && std::is_integral<U>::value, decltype((a + b) * b)>::type
{
    return ceil_div(a, b) * b;
}

struct BwdDXCastTilingSetting {
    // BASE M, N, K
    static constexpr int32_t BASE_M = 128;
    static constexpr int32_t BASE_N = 256;
    static constexpr int32_t BASE_K = 128;

    // Single M, N
    static constexpr int32_t SINGLE_M = 256;
    static constexpr int32_t SINGLE_N = 512;

    // Double Buffer for L0, official recommendation DBL0A / DBL0B = 2
    static constexpr int32_t DBL0A = 2;
    static constexpr int32_t DBL0B = 2;
    static constexpr int32_t DBL0C = 1;
    // L0_STAGES must equal 2
    static constexpr int32_t L0_STAGES = 2;

    // Double Buffer for L1
    static constexpr int32_t L1_STAGES = 2;

    // For NZ layout aligned
    static constexpr int32_t NZ_AM_NUM = 16;
    static constexpr int32_t NZ_BN_NUM = NZ_AM_NUM;

    // Wave ratio to control singleM
    static constexpr float TAIL_PERCENT = 1.2;

    // Diagonal Optimization
    static constexpr bool USE_DIAG_OPT = true;
    static constexpr int32_t DIAG_WINDOW_SIZE = 8;

    // Control split N for tile block swizzle
    static constexpr bool USE_BLOCK_SWIZZLE_OPT = !USE_DIAG_OPT;
    // L2 cache size
    static constexpr int32_t L2_CACHE_SIZE = 180 * 1024 * 1024; // 180 MB
    static constexpr int32_t SPLIT_N = 2;

    static constexpr int32_t L1BufferSize = 512 * 1024;
    static constexpr bool MIX_MODE = true;
};

struct PlatformSizeInfo {
    uint64_t ubSize;
    uint64_t l1Size;
    uint64_t l0CSize;
    uint64_t l0ASize;
    uint64_t l0BSize;

    static PlatformSizeInfo GetSizeFromPlatform(platform_ascendc::PlatformAscendC* platform)
    {
        PlatformSizeInfo info{0, 0, 0, 0, 0};
        platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, info.ubSize);
        platform->GetCoreMemSize(platform_ascendc::CoreMemType::L1, info.l1Size);
        platform->GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, info.l0CSize);
        platform->GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, info.l0ASize);
        platform->GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, info.l0BSize);
        return info;
    }
};

class ChunkMatmulBwdDXCastTiling {
public:
    using GraphStatus = ge::graphStatus;
    using Context = gert::TilingContext;

    enum TilingKey {
        // A=fp32, B=bf16, C=fp32 (Mixed模式，B矩阵需要转换)
        MIXED_0_0_CFP32 = 0, // transA=false, transB=false
        MIXED_0_1_CFP32,     // transA=false, transB=true
        MIXED_1_0_CFP32,     // transA=true,  transB=false
        MIXED_1_1_CFP32,     // transA=true,  transB=true
    };

public:
    explicit ChunkMatmulBwdDXCastTiling(Context* ctx) : ctx(ctx), platform(ctx->GetPlatformInfo())
    {
        deviceMemInfo_ = PlatformSizeInfo::GetSizeFromPlatform(&platform);

        // 只验证A和C，B矩阵外部保证是bf16
        auto AType = ctx->GetInputDesc(0)->GetDataType();
        auto CType = ctx->GetOutputDesc(0)->GetDataType();

        if (AType != ge::DT_FLOAT) {
            OP_LOGE(ctx->GetNodeName(), "A matrix must be fp32, but got %d", static_cast<int>(AType));
            return;
        }
        if (CType != ge::DT_FLOAT) {
            OP_LOGE(ctx->GetNodeName(), "C matrix must be fp32, but got %d", static_cast<int>(CType));
            return;
        }

        // 固定元素大小
        inputElementSize_ = 4;  // A矩阵始终是fp32
        outputElementSize_ = 4; // C矩阵始终是fp32
    }

    GraphStatus SetTiling()
    {
        bool mixed = BwdDXCastTilingSetting::MIX_MODE;

        // Get AicCoreNum
        auto aicCoreNum = platform.GetCoreNumAic();
        auto aivCoreNum = platform.GetCoreNumAiv();
        auto coreNum = mixed ? aivCoreNum : aicCoreNum;

        if (aicCoreNum == 0 || aivCoreNum == 0 || deviceMemInfo_.ubSize == 0 || deviceMemInfo_.l1Size == 0 ||
            deviceMemInfo_.l0CSize == 0 || deviceMemInfo_.l0ASize == 0 || deviceMemInfo_.l0BSize == 0) {
            OP_LOGE(ctx->GetNodeName(),
                    "platform info is invalid, aicCoreNum_=%u, aivCoreNum = %d, ubSize=%lu, l1Size=%lu, l0CSize=%lu, "
                    "l0ASize=%lu, l0BSize=%lu",
                    aicCoreNum, aivCoreNum, deviceMemInfo_.ubSize, deviceMemInfo_.l1Size, deviceMemInfo_.l0CSize,
                    deviceMemInfo_.l0ASize, deviceMemInfo_.l0BSize);
            return ge::GRAPH_FAILED;
        }

        ctx->SetBlockDim(platform.CalcTschBlockDim(aivCoreNum, aicCoreNum, aivCoreNum));

        if (SetBaseTiling(coreNum) != ge::GRAPH_SUCCESS)
            return ge::GRAPH_FAILED;
        if (SetCubeTiling(aicCoreNum) != ge::GRAPH_SUCCESS)
            return ge::GRAPH_FAILED;

        //
        bool transA = tiling_.get_transA();
        bool transB = tiling_.get_transB();

        if (!transA && !transB)
            ctx->SetTilingKey(TilingKey::MIXED_0_0_CFP32);
        else if (!transA && transB)
            ctx->SetTilingKey(TilingKey::MIXED_0_1_CFP32);
        else if (transA && !transB)
            ctx->SetTilingKey(TilingKey::MIXED_1_0_CFP32);
        else if (transA && transB)
            ctx->SetTilingKey(TilingKey::MIXED_1_1_CFP32);

        // Single M N
        auto singleM = BwdDXCastTilingSetting::SINGLE_M;
        auto singleN = BwdDXCastTilingSetting::SINGLE_N;

        // Workspace
        if (mixed) {
            size_t* workspace = ctx->GetWorkspaceSizes(1);
            size_t systemWorkspaceSize = static_cast<size_t>(platform.GetLibApiWorkSpaceSize());

            // workspace：mmRes + tmpC
            size_t mmResSize = aivCoreNum * singleM * singleN * sizeof(float);
            size_t tmpCSize = aivCoreNum * singleM * singleN * sizeof(float);

            // B
            size_t convertBSize = aivCoreNum * singleN * tiling_.get_K() * sizeof(float);

            workspace[0] = systemWorkspaceSize + mmResSize + tmpCSize + convertBSize;
        }

        // Save tilingData
        tiling_.SaveToBuffer(ctx->GetRawTilingData()->GetData(), ctx->GetRawTilingData()->GetCapacity());
        ctx->GetRawTilingData()->SetDataSize(tiling_.GetDataSize());
        return ge::GRAPH_SUCCESS;
    }

private:
    Context* ctx;
    platform_ascendc::PlatformAscendC platform;
    PlatformSizeInfo deviceMemInfo_;

    // Set tiling data except cubeTiling
    GraphStatus SetBaseTiling(uint32_t coreNum)
    {
        const auto& AShape = ctx->GetInputShape(0)->GetStorageShape();
        const auto& BShape = ctx->GetInputShape(1)->GetStorageShape();
        const auto& CShape = ctx->GetOutputShape(0)->GetStorageShape();

        if (AShape.GetDimNum() != 3) {
            OP_LOGE(ctx->GetNodeName(), "Only support matmul left input tensor with 3 dimension, but got %d dimensions",
                    AShape.GetDimNum());
            return ge::GRAPH_FAILED;
        }

        if (BShape.GetDimNum() != 3) {
            OP_LOGE(ctx->GetNodeName(),
                    "Only support matmul right input tensor with 3 dimension, but got %d dimensions",
                    AShape.GetDimNum());
            return ge::GRAPH_FAILED;
        }

        if (CShape.GetDimNum() != 2) {
            OP_LOGE(ctx->GetNodeName(), "Only support matmul output tensor with 2 dimension, but got %d dimensions",
                    CShape.GetDimNum());
            return ge::GRAPH_FAILED;
        }

        bool transA = *(ctx->GetAttrs()->GetAttrPointer<bool>(0));
        bool transB = *(ctx->GetAttrs()->GetAttrPointer<bool>(1));
        //

        size_t startDimA = AShape.GetDimNum() - 2;
        size_t startDimB = BShape.GetDimNum() - 2;
        size_t startDimC = CShape.GetDimNum() - 2;
        size_t a_m_dim = transA ? (startDimA + 1) : startDimA;
        size_t a_k_dim = transA ? startDimA : (startDimA + 1);
        size_t b_n_dim = transB ? startDimB : (startDimB + 1);
        size_t b_k_dim = transB ? (startDimB + 1) : startDimB;
        size_t c_m_dim = startDimC;
        size_t c_n_dim = startDimC + 1;

        auto BatchA = AShape.GetDim(0);
        auto BatchB = BShape.GetDim(0);
        auto M = AShape.GetDim(a_m_dim);
        auto Ka = AShape.GetDim(a_k_dim);
        auto N = BShape.GetDim(b_n_dim);
        auto Kb = BShape.GetDim(b_k_dim);

        if (Ka != Kb) {
            OP_LOGE(ctx->GetNodeName(), "Ka != Kb");
            return ge::GRAPH_FAILED;
        }

        if (BatchA != BatchB) {
            OP_LOGE(ctx->GetNodeName(), "Batch dimension of A and B not equal.");
            return ge::GRAPH_FAILED;
        }

        auto Batch = BatchA;

        if (M != CShape.GetDim(c_m_dim) || N != CShape.GetDim(c_n_dim)) {
            OP_LOGE(ctx->GetNodeName(), "The m and n dimensions do not match the dimensions of the output tensor.");
            return ge::GRAPH_FAILED;
        }

        // Single M N
        auto singleM = BwdDXCastTilingSetting::SINGLE_M;
        auto singleN = BwdDXCastTilingSetting::SINGLE_N;
        // TileNum
        auto tileNumM = ceil_div(M, singleM);
        auto tileNumN = ceil_div(N, singleN);
        uint32_t tileNum = tileNumM * tileNumN;
        coreNum = std::min(tileNum, coreNum);
        int32_t wave = tileNum / coreNum;

        // Has tail block
        if (tileNum % coreNum) {
            float wave_ratio = static_cast<float>((wave + 1) / wave);
            if (wave_ratio >= BwdDXCastTilingSetting::TAIL_PERCENT) {
                singleM = 128;
                tileNumM = ceil_div(M, singleM);
            }
        }

        //
        auto ASize = M * Ka * sizeof(float); // A矩阵：fp32
        auto BSize = N * Kb * sizeof(float); // B矩阵转换后：fp32
        auto CSize = M * N * sizeof(float);  // C矩阵：fp32
        int32_t windowSize = 1;

        bool useDiagOpt = tileNumM > 1 ? BwdDXCastTilingSetting::USE_DIAG_OPT : false;
        if (!useDiagOpt && (ASize + BSize >= BwdDXCastTilingSetting::L2_CACHE_SIZE) && wave >= 2 &&
            tileNumM < tileNumN) {
            windowSize = BwdDXCastTilingSetting::SPLIT_N;
        }
        if (useDiagOpt) {
            windowSize = BwdDXCastTilingSetting::DIAG_WINDOW_SIZE;
        }

        // Set tiling data
        tiling_.set_B(Batch);
        tiling_.set_M(M);
        tiling_.set_N(N);
        tiling_.set_K(Ka);
        tiling_.set_transA(transA);
        tiling_.set_transB(transB);
        tiling_.set_usedCoreNum(coreNum);
        tiling_.set_singleM(singleM);
        tiling_.set_singleN(singleN);
        tiling_.set_useDiag(useDiagOpt);
        tiling_.set_windowSize(windowSize);

        return ge::GRAPH_SUCCESS;
    }

private:
    MlpChunkOutputLayerMatmulBwdDXCastTilingData tiling_;
    int32_t inputElementSize_ = 4;  // fp32固定大小
    int32_t outputElementSize_ = 4; // fp32固定大小
    int32_t accElementSize_;

    // L0 scope
    uint32_t baseM_;
    uint32_t baseN_;
    uint32_t baseK_;

    GraphStatus CalBaseMNK()
    {
        int32_t l0Stages = BwdDXCastTilingSetting::L0_STAGES;
        int32_t l0ASize = deviceMemInfo_.l0ASize;
        int32_t l0BSize = deviceMemInfo_.l0BSize;
        int32_t l0CSize = deviceMemInfo_.l0CSize;
        int32_t mmadStages = BwdDXCastTilingSetting::DBL0C;
        baseN_ = BwdDXCastTilingSetting::BASE_N;

        // 使用固定的fp32大小计算
        baseK_ = BwdDXCastTilingSetting::DBL0B == 2 ? ((l0BSize / l0Stages) / (baseN_ * 4)) // 4 = sizeof(float)
                                                      :
                                                      (l0BSize / (baseN_ * 4));
        if (baseK_ == 0) {
            OP_LOGE(ctx->GetNodeName(), "baseK can not be zero.");
            return ge::GRAPH_FAILED;
        }

        uint32_t maxBaseM = l0CSize / (baseN_ * sizeof(float) * mmadStages);
        baseM_ = BwdDXCastTilingSetting::DBL0A == 2 ? ((l0ASize / l0Stages) / (baseK_ * 4)) // 4 = sizeof(float)
                                                      :
                                                      (l0ASize / (baseK_ * 4));
        baseM_ = std::min(std::min(maxBaseM, baseM_), tiling_.get_singleM());
        baseM_ = baseM_ & ~15; // Alignment of 16 for ND format
        if (baseM_ == 0) {
            OP_LOGE(ctx->GetNodeName(), "baseM can not be zero.");
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }

    // After SetBasetiling function
    GraphStatus SetCubeTiling(uint32_t aicCoreNum)
    {
        auto status = CalBaseMNK();
        if (status != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }

        matmul_tiling::MatmulApiTiling mm;

        // A和B都使用fp32（B转换后）
        auto CType = ctx->GetOutputDesc(0)->GetDataType();
        matmul_tiling::DataType mmInDType = static_cast<matmul_tiling::DataType>(ge::DT_FLOAT); // 转换后都是fp32
        matmul_tiling::DataType mmOutDType = static_cast<matmul_tiling::DataType>(CType);       // fp32

        mm.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmInDType, tiling_.get_transA());
        mm.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmInDType, tiling_.get_transB());
        mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmOutDType);

        // Set full matrix A B C shape
        mm.SetOrgShape(tiling_.get_M(), tiling_.get_N(), tiling_.get_K());
        // Set the shape for single-core matrix computation
        mm.SetShape(tiling_.get_singleM(), tiling_.get_singleN(), tiling_.get_K());
        mm.SetFixSplit(baseM_, baseN_, baseK_);
        mm.SetBufferSpace(deviceMemInfo_.l1Size, deviceMemInfo_.l0CSize);
        // Not set bias
        mm.SetBias(false);

        if (mm.GetTiling(tiling_.cubeTilingData) == -1) {
            OP_LOGE(ctx->GetNodeName(), "Matmul GetTiling function failed");
            return ge::GRAPH_FAILED;
        }

        // 使用固定的fp32大小计算stepK
        int32_t stepKa = (BwdDXCastTilingSetting::L1BufferSize >> 1) /
                         (baseM_ * baseK_ * 4 * BwdDXCastTilingSetting::L1_STAGES); // 4 = sizeof(float)
        int32_t stepKb = (BwdDXCastTilingSetting::L1BufferSize >> 1) /
                         (baseN_ * baseK_ * 4 * BwdDXCastTilingSetting::L1_STAGES); // 4 = sizeof(float)

        if (stepKa > stepKb) {
            stepKa = stepKa / stepKb * stepKb;
        } else {
            stepKb = stepKb / stepKa * stepKa;
        }

        int32_t depthA = stepKa * BwdDXCastTilingSetting::L1_STAGES;
        int32_t depthB = stepKb * BwdDXCastTilingSetting::L1_STAGES;

        tiling_.cubeTilingData.set_shareMode(0);
        tiling_.cubeTilingData.set_shareL1Size(deviceMemInfo_.l1Size);
        tiling_.cubeTilingData.set_shareL0CSize(deviceMemInfo_.l0CSize);
        tiling_.cubeTilingData.set_baseM(baseM_);
        tiling_.cubeTilingData.set_baseN(baseN_);
        tiling_.cubeTilingData.set_baseK(baseK_);
        // Set L1 db
        tiling_.cubeTilingData.set_depthA1(depthA);
        tiling_.cubeTilingData.set_depthB1(depthB);
        tiling_.cubeTilingData.set_stepKa(stepKa);
        tiling_.cubeTilingData.set_stepKb(stepKb);
        // Set L0 db
        tiling_.cubeTilingData.set_dbL0C(1);
        tiling_.cubeTilingData.set_dbL0A(BwdDXCastTilingSetting::DBL0A);
        tiling_.cubeTilingData.set_dbL0B(BwdDXCastTilingSetting::DBL0B);
        tiling_.cubeTilingData.set_dbL0C(BwdDXCastTilingSetting::DBL0C);

        // Set StepM and StepN equal 1
        tiling_.cubeTilingData.set_stepM(1);
        tiling_.cubeTilingData.set_stepN(1);

        // Set aicCoreNum
        tiling_.cubeTilingData.set_usedCoreNum(platform.GetCoreNumAic());

        return ge::GRAPH_SUCCESS;
    }
};

} // namespace optiling

#endif // _MLP_CHUNK_MATMUL_LAYER_MM_BWDDX_CAST_TILING_ST_
