/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file weight_quant_batch_matmul_v2_mc62_tiling.cpp
 * \brief WeightQuantBatchMatmulV2 面向 1952 芯片（编译单元 mc62，host 侧 arch 为 NpuArch::DAV_RESV）的
 *        A16W4 pergroup NZ tiling 模板
 *
 * 数据流约定（与 mc62 kernel 配套）：
 *   - 每个任务块为 baseM x baseN 的 C 矩阵 tile，K 方向在核内循环；
 *   - L1 上 A/B tile 为 (baseM x baseK) / (baseN x baseK)，depthA1/depthB1=2 双缓冲；
 *   - L0 上 K 方向窗口为 stepK（stepKa/stepKb），保证 baseM*stepK 与 baseN*stepK 的 fp16 双缓冲窗口均不超过 64KB；
 *   - M/N/K 方向尾块由 kernel 侧 SetTail 处理，host 侧不做尾块重切分
 *     （firstTailBlockCount/secondTailBlockCount/firstTailBlockL1Size/secondTailBlockL1Size 置 0，
 *       mainBlockCount 置为任务总数，mainBlockL1Size/aPreloadSize 置 0）。
 */

#include "weight_quant_batch_matmul_v2_mc62_tiling.h"

#include <algorithm>
#include <array>
#include <iostream>

#include "op_host/tiling_templates_registry.h"
#include "matmul/common/op_host/math_util_nn.h"
#include "../../../op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h"

namespace optiling {
namespace weight_quant_batch_matmul_v2 {

// 注册到 TilingRegistry 的优先级，与 weight_quant_batch_matmul_v2_tiling_registry.cpp 中路由使用的 MC62_PRIORITY 保持一致
constexpr int32_t MC62_PRIORITY = 10;

constexpr uint64_t MC62_CUBE_BLOCK = 16UL;   // cube 基本块对齐粒度
constexpr uint64_t MC62_MAX_DIM_SIZE = 65535UL;
constexpr uint64_t MC62_MIN_DIM_NUM = 2UL;
constexpr uint64_t MC62_MAX_DIM_NUM = 6UL;
constexpr uint64_t MC62_L0C_DTYPE_SIZE = sizeof(float);
constexpr uint64_t MC62_L1_BUFFER_NUM = 2UL; // L1 双缓冲
constexpr uint64_t MC62_L0_BUFFER_NUM = 2UL; // L0 双缓冲
constexpr uint64_t MC62_FP16_SIZE = 2UL;
// UB 固定开销校核项：W4 输入按 ubMte2K 内轴双包载入，W16 反量化输出按 ubVfK 内轴 4 buf，
// antiquant 参数共 16KB（scale fp32 暂存 8KB + scale fp16 4KB + offset fp16 4KB）
constexpr uint64_t MC62_UB_MTE2_K = 512UL;
constexpr uint64_t MC62_UB_VF_K = 256UL;
constexpr uint64_t MC62_UB_ANTIQUANT_PARAMS_SIZE = 4UL * 4UL * 1024UL;
constexpr uint64_t MC62_UB_LIMIT = 248UL * 1024UL; // 1952 UB 256KB，预留 8KB
constexpr size_t MC62_WORKSPACE_SIZE = 16UL * 1024UL * 1024UL; // asc 要求 workspace 最低 16MB
constexpr uint64_t MC62_BIAS_INPUT_INDEX = 6UL; // bias 为第 6 个输入
constexpr uint64_t NUM_TWO = 2UL;

const std::array<uint64_t, 6> MC62_SUPPORTED_GROUP_SIZE = {128UL, 256UL, 512UL, 1024UL, 192UL, 384UL};
const std::array<uint64_t, 4> MC62_BASE_M_LIST = {128UL, 64UL, 32UL, 16UL};
const std::array<uint64_t, 4> MC62_BASE_N_LIST = {128UL, 64UL, 32UL, 16UL};
const std::array<uint64_t, 3> MC62_BASE_K_LIST = {512UL, 256UL, 128UL};

struct Mc62BaseBlockCandidate {
    uint64_t baseM = 0;
    uint64_t baseN = 0;
    uint64_t baseK = 0;
    uint64_t stepK = 0;
    uint64_t numBlocksM = 0;
    uint64_t numBlocksN = 0;
    uint64_t totalBlocks = 0;
};

bool WeightQuantBatchMatmulV2TilingMc62::IsCapable()
{
    std::cout << "[MC62_DEBUG] IsCapable enter: aDtype[" <<
        ge::TypeUtils::DataTypeToAscendString(matmulInfoPtr_->aDtype).GetString() << "] aFormat[" <<
        ge::TypeUtils::FormatToAscendString(matmulInfoPtr_->aFormat).GetString() << "] bDtype[" <<
        ge::TypeUtils::DataTypeToAscendString(matmulInfoPtr_->bDtype).GetString() << "] bFormat[" <<
        ge::TypeUtils::FormatToAscendString(matmulInfoPtr_->bFormat).GetString() << "] c0Size[" <<
        matmulInfoPtr_->c0Size << "] cDtype[" <<
        ge::TypeUtils::DataTypeToAscendString(matmulInfoPtr_->cDtype).GetString() << "] antiQuantType[" <<
        static_cast<uint32_t>(matmulInfoPtr_->antiQuantType) << "] scaleDtype[" <<
        ge::TypeUtils::DataTypeToAscendString(matmulInfoPtr_->antiQuantScaleDtype).GetString() << "] transA[" <<
        matmulInfoPtr_->transA << "] transB[" << matmulInfoPtr_->transB << "] groupSize[" <<
        matmulInfoPtr_->groupSize << "] M[" << matmulInfoPtr_->mSize << "] K[" << matmulInfoPtr_->kSize << "] N[" <<
        matmulInfoPtr_->nSize << "] batchX[" << matmulInfoPtr_->batchX << "] batchWeight[" <<
        matmulInfoPtr_->batchWeight << "] hasOffset[" << matmulInfoPtr_->hasAntiQuantOffset << "] hasBias[" <<
        matmulInfoPtr_->hasBias << "]" << std::endl;
    OP_TILING_CHECK(matmulInfoPtr_->aDtype != ge::DT_FLOAT16 || matmulInfoPtr_->aFormat != ge::FORMAT_ND,
                    OP_LOGI(opName_, "mc62 template only supports fp16 ND x, but dtype is [%s]",
                            ge::TypeUtils::DataTypeToAscendString(matmulInfoPtr_->aDtype).GetString());
                    std::cout << "[MC62_DEBUG] IsCapable reject: x not fp16 ND" << std::endl,
                    return false);
    OP_TILING_CHECK(matmulInfoPtr_->bDtype != ge::DT_INT4 || matmulInfoPtr_->bFormat != ge::FORMAT_FRACTAL_NZ,
                    OP_LOGI(opName_, "mc62 template only supports int4 FRACTAL_NZ weight");
                    std::cout << "[MC62_DEBUG] IsCapable reject: weight not int4 FRACTAL_NZ" << std::endl,
                    return false);
    OP_TILING_CHECK(matmulInfoPtr_->c0Size != MC62_CUBE_BLOCK,
                    OP_LOGI(opName_, "mc62 template only supports NZ c0Size 16, but is [%lu]", matmulInfoPtr_->c0Size);
                    std::cout << "[MC62_DEBUG] IsCapable reject: c0Size[" << matmulInfoPtr_->c0Size << "] != 16" <<
                        std::endl,
                    return false);
    OP_TILING_CHECK(matmulInfoPtr_->cDtype != ge::DT_FLOAT16,
                    OP_LOGI(opName_, "mc62 template only supports fp16 y");
                    std::cout << "[MC62_DEBUG] IsCapable reject: y not fp16" << std::endl, return false);
    OP_TILING_CHECK(matmulInfoPtr_->antiQuantType != QuantType::PER_GROUP,
                    OP_LOGI(opName_, "mc62 template only supports per-group antiquant");
                    std::cout << "[MC62_DEBUG] IsCapable reject: not per-group" << std::endl, return false);
    OP_TILING_CHECK(matmulInfoPtr_->antiQuantScaleDtype != ge::DT_FLOAT,
                    OP_LOGI(opName_, "mc62 template only supports fp32 antiquant scale");
                    std::cout << "[MC62_DEBUG] IsCapable reject: scale not fp32" << std::endl, return false);
    OP_TILING_CHECK(matmulInfoPtr_->transA || matmulInfoPtr_->transB,
                    OP_LOGI(opName_, "mc62 template only supports transA=false and transB=false");
                    std::cout << "[MC62_DEBUG] IsCapable reject: transA[" << matmulInfoPtr_->transA << "] transB[" <<
                        matmulInfoPtr_->transB << "]" << std::endl,
                    return false);

    // groupSize 仅支持 {128, 256, 512, 1024, 192, 384}，且 K 必须按 groupSize 整除、groupSize 严格小于 K
    OP_TILING_CHECK(std::find(MC62_SUPPORTED_GROUP_SIZE.begin(), MC62_SUPPORTED_GROUP_SIZE.end(),
                              matmulInfoPtr_->groupSize) == MC62_SUPPORTED_GROUP_SIZE.end(),
                    OP_LOGI(opName_, "mc62 template only supports groupSize in {128, 256, 512, 1024, 192, 384}, "
                                     "but is [%lu]", matmulInfoPtr_->groupSize);
                    std::cout << "[MC62_DEBUG] IsCapable reject: groupSize[" << matmulInfoPtr_->groupSize <<
                        "] not in supported set" << std::endl,
                    return false);
    OP_TILING_CHECK(matmulInfoPtr_->groupSize >= matmulInfoPtr_->kSize ||
                        matmulInfoPtr_->kSize % matmulInfoPtr_->groupSize != 0,
                    OP_LOGI(opName_, "mc62 template requires groupSize < K and K %% groupSize == 0, "
                                     "but groupSize is [%lu], K is [%lu]", matmulInfoPtr_->groupSize,
                            matmulInfoPtr_->kSize);
                    std::cout << "[MC62_DEBUG] IsCapable reject: groupSize[" << matmulInfoPtr_->groupSize <<
                        "] >= K[" << matmulInfoPtr_->kSize << "] or K % groupSize != 0" << std::endl,
                    return false);

    // 不支持 batch 广播（v1 边界），x/weight 逻辑维度 2~6 维
    OP_TILING_CHECK(matmulInfoPtr_->batchX != matmulInfoPtr_->batchWeight,
                    OP_LOGI(opName_, "mc62 template does not support batch broadcast, batchX is [%lu], "
                                     "batchWeight is [%lu]", matmulInfoPtr_->batchX, matmulInfoPtr_->batchWeight);
                    std::cout << "[MC62_DEBUG] IsCapable reject: batchX[" << matmulInfoPtr_->batchX <<
                        "] != batchWeight[" << matmulInfoPtr_->batchWeight << "]" << std::endl,
                    return false);
    size_t xDimNum = context_->GetInputShape(0)->GetOriginShape().GetDimNum();
    size_t weightDimNum = context_->GetInputShape(1)->GetOriginShape().GetDimNum();
    OP_TILING_CHECK(xDimNum < MC62_MIN_DIM_NUM || xDimNum > MC62_MAX_DIM_NUM || weightDimNum < MC62_MIN_DIM_NUM ||
                        weightDimNum > MC62_MAX_DIM_NUM,
                    OP_LOGI(opName_, "mc62 template only supports 2~6 dims x/weight, but x is [%zu], weight is [%zu]",
                            xDimNum, weightDimNum);
                    std::cout << "[MC62_DEBUG] IsCapable reject: xDimNum[" << xDimNum << "] weightDimNum[" <<
                        weightDimNum << "] out of [2,6]" << std::endl,
                    return false);

    OP_TILING_CHECK(matmulInfoPtr_->kSize > MC62_MAX_DIM_SIZE || matmulInfoPtr_->nSize > MC62_MAX_DIM_SIZE,
                    OP_LOGI(opName_, "mc62 template requires K and N not more than 65535, but K is [%lu], N is [%lu]",
                            matmulInfoPtr_->kSize, matmulInfoPtr_->nSize);
                    std::cout << "[MC62_DEBUG] IsCapable reject: K[" << matmulInfoPtr_->kSize << "] or N[" <<
                        matmulInfoPtr_->nSize << "] > 65535" << std::endl,
                    return false);
    OP_TILING_CHECK(matmulInfoPtr_->mSize == 0, OP_LOGI(opName_, "mc62 template requires M > 0");
                    std::cout << "[MC62_DEBUG] IsCapable reject: M == 0" << std::endl, return false);
    bool optionalOk = CheckOptionalInputs();
    std::cout << "[MC62_DEBUG] IsCapable " << (optionalOk ? "pass" : "reject: optional inputs (offset/bias)") <<
        std::endl;
    return optionalOk;
}

bool WeightQuantBatchMatmulV2TilingMc62::CheckOptionalInputs() const
{
    if (matmulInfoPtr_->hasAntiQuantOffset) {
        auto antiQuantOffsetDesc = context_->GetOptionalInputDesc(3);
        OP_TILING_CHECK(antiQuantOffsetDesc == nullptr || antiQuantOffsetDesc->GetDataType() != ge::DT_FLOAT16,
                        OP_LOGI(opName_, "mc62 template only supports fp16 antiquant offset");
                        std::cout << "[MC62_DEBUG] CheckOptionalInputs reject: offset not fp16" << std::endl,
                        return false);
        auto antiQuantOffsetShape = context_->GetOptionalInputShape(3);
        OP_TILING_CHECK(antiQuantOffsetShape == nullptr || antiQuantOffsetShape->GetStorageShape() !=
                                context_->GetInputShape(2)->GetStorageShape(),
                        OP_LOGI(opName_, "mc62 template requires antiquant offset and scale have the same shape");
                        std::cout << "[MC62_DEBUG] CheckOptionalInputs reject: offset shape != scale shape" <<
                            std::endl,
                        return false);
    }
    if (matmulInfoPtr_->hasBias) {
        auto biasDesc = context_->GetOptionalInputDesc(MC62_BIAS_INPUT_INDEX);
        OP_TILING_CHECK(biasDesc == nullptr || biasDesc->GetDataType() != ge::DT_FLOAT16,
                        OP_LOGI(opName_, "mc62 template only supports fp16 bias");
                        std::cout << "[MC62_DEBUG] CheckOptionalInputs reject: bias not fp16" << std::endl,
                        return false);
        auto biasShape = context_->GetOptionalInputShape(MC62_BIAS_INPUT_INDEX);
        size_t biasDimNum = biasShape->GetStorageShape().GetDimNum();
        OP_TILING_CHECK(biasDimNum == 0 || static_cast<uint64_t>(biasShape->GetStorageShape().GetDim(biasDimNum - 1)) !=
                                matmulInfoPtr_->nSize,
                        OP_LOGI(opName_, "mc62 template requires bias last dim equals N [%lu]", matmulInfoPtr_->nSize);
                        std::cout << "[MC62_DEBUG] CheckOptionalInputs reject: bias last dim != N[" <<
                            matmulInfoPtr_->nSize << "]" << std::endl,
                        return false);
    }
    return true;
}

ge::graphStatus WeightQuantBatchMatmulV2TilingMc62::InstantiateTilingData()
{
    if (tilingData_ == nullptr) {
        try {
            tilingData_ = std::make_unique<wqbmmv2_tiling::WeightQuantBatchMatmulV2ASTilingDataParams>();
        } catch (std::bad_alloc&) {
            tilingData_ = nullptr;
            OP_LOGE(opName_, "tiling data memory allocation failed");
            return ge::GRAPH_FAILED;
        }
    }
    OPS_CHECK_NULL_WITH_CONTEXT(context_, tilingData_);
    OP_TILING_CHECK(context_->GetRawTilingData()->GetCapacity() < tilingDataSize_,
                    OP_LOGE(opName_, "tiling data capacity %zu < actual tiling data size %zu",
                            context_->GetRawTilingData()->GetCapacity(), tilingDataSize_);
                    std::cout << "[MC62_DEBUG] InstantiateTilingData reject: capacity[" <<
                        context_->GetRawTilingData()->GetCapacity() << "] < tilingDataSize[" << tilingDataSize_ <<
                        "]" << std::endl,
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

/*
 * 选块评分规则（1952 每核资源：L1 1MB / L0A / L0B 64KB / L0C 256KB / UB 256KB，8 个 AIC）：
 *   1. 优先用满全部核：任务总数（ceil(M/baseM)*ceil(N/baseN)）>= aicNum 的候选优先；
 *   2. 同为用满或同未用满时，波次（ceil(任务总数 / aicNum)）最少者优先；
 *   3. 同波次时 baseN 大者优先（NZ 格式 N 为连续请求方向，大 baseN 搬运效率更高）；
 *   4. 再同分则 baseK 大者优先（减少 L1->L0 往返次数），最后以 baseM 大者收尾保证确定性。
 */
static bool Mc62CandidateBetter(const Mc62BaseBlockCandidate& cand, const Mc62BaseBlockCandidate& best,
                                uint64_t aicNum)
{
    bool candFull = cand.totalBlocks >= aicNum;
    bool bestFull = best.totalBlocks >= aicNum;
    if (candFull != bestFull) {
        return candFull;
    }
    uint64_t candWaves = ops::CeilDiv(cand.totalBlocks, aicNum);
    uint64_t bestWaves = ops::CeilDiv(best.totalBlocks, aicNum);
    if (candWaves != bestWaves) {
        return candWaves < bestWaves;
    }
    if (cand.baseN != best.baseN) {
        return cand.baseN > best.baseN;
    }
    if (cand.baseK != best.baseK) {
        return cand.baseK > best.baseK;
    }
    return cand.baseM > best.baseM;
}

bool WeightQuantBatchMatmulV2TilingMc62::SelectBaseBlock()
{
    uint64_t aicNum = compileInfoPtr_->aicNum;
    uint64_t mAlign = ops::CeilAlign(matmulInfoPtr_->mSize, MC62_CUBE_BLOCK);
    uint64_t nAlign = ops::CeilAlign(matmulInfoPtr_->nSize, MC62_CUBE_BLOCK);
    uint64_t kAlign = ops::CeilAlign(matmulInfoPtr_->kSize, MC62_CUBE_BLOCK);
    std::cout << "[MC62_DEBUG] SelectBaseBlock: aicNum[" << aicNum << "] mAlign[" << mAlign << "] nAlign[" << nAlign <<
        "] kAlign[" << kAlign << "] l1Size[" << compileInfoPtr_->l1Size << "] l0a[" << compileInfoPtr_->l0aSize <<
        "] l0b[" << compileInfoPtr_->l0bSize << "] l0c[" << compileInfoPtr_->l0cSize << "] ubLimit[" <<
        MC62_UB_LIMIT << "]" << std::endl;
    Mc62BaseBlockCandidate best;
    bool found = false;
    for (uint64_t baseN : MC62_BASE_N_LIST) {
        // 候选块不超过对应轴 16 对齐上取整，尾块由 kernel 侧 SetTail 处理
        if (baseN > nAlign) {
            std::cout << "[MC62_DEBUG] skip baseN[" << baseN << "]: > nAlign[" << nAlign << "]" << std::endl;
            continue;
        }
        // UB 校核：W4 输入 baseN*ubMte2K/2*2 + W16 输出 baseN*ubVfK*2*4buf + antiquant 参数 16KB <= 248KB
        uint64_t ubUsed = baseN * MC62_UB_MTE2_K / NUM_TWO * NUM_TWO +
                          baseN * MC62_UB_VF_K * MC62_FP16_SIZE * 4UL + MC62_UB_ANTIQUANT_PARAMS_SIZE;
        if (ubUsed > MC62_UB_LIMIT) {
            std::cout << "[MC62_DEBUG] skip baseN[" << baseN << "]: ubUsed[" << ubUsed << "] > ubLimit[" <<
                MC62_UB_LIMIT << "]" << std::endl;
            continue;
        }
        for (uint64_t baseM : MC62_BASE_M_LIST) {
            if (baseM > mAlign) {
                std::cout << "[MC62_DEBUG] skip baseM[" << baseM << "] baseN[" << baseN << "]: baseM > mAlign[" <<
                    mAlign << "]" << std::endl;
                continue;
            }
            // L0C 校核：baseM*baseN 的 fp32 累加结果不超过 L0C
            if (baseM * baseN * MC62_L0C_DTYPE_SIZE > compileInfoPtr_->l0cSize) {
                std::cout << "[MC62_DEBUG] skip baseM[" << baseM << "] baseN[" << baseN << "]: l0c need[" <<
                    baseM * baseN * MC62_L0C_DTYPE_SIZE << "] > l0cSize[" << compileInfoPtr_->l0cSize << "]" <<
                    std::endl;
                continue;
            }
            // L0 上 K 方向窗口：baseM/baseN 的 fp16 双缓冲窗口均不超过 L0A/L0B
            uint64_t maxL0K = std::min(compileInfoPtr_->l0aSize, compileInfoPtr_->l0bSize) /
                              (MC62_L0_BUFFER_NUM * MC62_FP16_SIZE * std::max(baseM, baseN));
            if (maxL0K == 0) {
                std::cout << "[MC62_DEBUG] skip baseM[" << baseM << "] baseN[" << baseN << "]: maxL0K == 0" <<
                    std::endl;
                continue;
            }
            for (uint64_t baseK : MC62_BASE_K_LIST) {
                if (baseK > kAlign) {
                    std::cout << "[MC62_DEBUG] skip baseM[" << baseM << "] baseN[" << baseN << "] baseK[" << baseK <<
                        "]: baseK > kAlign[" << kAlign << "]" << std::endl;
                    continue;
                }
                // L1 校核：(baseM+baseN)*baseK 的 fp16 双缓冲 + bias(baseN fp16) 不超过 L1
                uint64_t l1Used = MC62_L1_BUFFER_NUM * (baseM + baseN) * baseK * MC62_FP16_SIZE +
                                  (matmulInfoPtr_->hasBias ? baseN * MC62_FP16_SIZE : 0UL);
                if (l1Used > compileInfoPtr_->l1Size) {
                    std::cout << "[MC62_DEBUG] skip baseM[" << baseM << "] baseN[" << baseN << "] baseK[" << baseK <<
                        "]: l1Used[" << l1Used << "] > l1Size[" << compileInfoPtr_->l1Size << "]" << std::endl;
                    continue;
                }
                uint64_t stepK = std::min(baseK, maxL0K);
                while (baseK % stepK != 0) { // stepK 需整除 baseK，保证 L1->L0 均匀切分
                    stepK = stepK / NUM_TWO;
                }
                if (stepK == 0) {
                    std::cout << "[MC62_DEBUG] skip baseM[" << baseM << "] baseN[" << baseN << "] baseK[" << baseK <<
                        "]: stepK == 0" << std::endl;
                    continue;
                }
                Mc62BaseBlockCandidate cand;
                cand.baseM = baseM;
                cand.baseN = baseN;
                cand.baseK = baseK;
                cand.stepK = stepK;
                cand.numBlocksM = ops::CeilDiv(matmulInfoPtr_->mSize, baseM);
                cand.numBlocksN = ops::CeilDiv(matmulInfoPtr_->nSize, baseN);
                cand.totalBlocks = cand.numBlocksM * cand.numBlocksN;
                bool better = !found || Mc62CandidateBetter(cand, best, aicNum);
                std::cout << "[MC62_DEBUG] candidate baseM[" << baseM << "] baseN[" << baseN << "] baseK[" << baseK <<
                    "] stepK[" << stepK << "] blocks[" << cand.numBlocksM << " x " << cand.numBlocksN << " = " <<
                    cand.totalBlocks << "] waves[" << ops::CeilDiv(cand.totalBlocks, aicNum) << "] -> " <<
                    (better ? "accept" : "keep best") << std::endl;
                if (better) {
                    best = cand;
                    found = true;
                }
            }
        }
    }
    if (!found) {
        OP_LOGE(opName_, "mc62 template cannot find a valid base block for M[%lu] K[%lu] N[%lu]",
                matmulInfoPtr_->mSize, matmulInfoPtr_->kSize, matmulInfoPtr_->nSize);
        std::cout << "[MC62_DEBUG] SelectBaseBlock failed: no valid base block" << std::endl;
        return false;
    }
    baseM_ = best.baseM;
    baseN_ = best.baseN;
    baseK_ = best.baseK;
    stepK_ = best.stepK;
    std::cout << "[MC62_DEBUG] SelectBaseBlock winner: baseM[" << baseM_ << "] baseN[" << baseN_ << "] baseK[" <<
        baseK_ << "] stepK[" << stepK_ << "] blocks[" << best.numBlocksM << " x " << best.numBlocksN << " = " <<
        best.totalBlocks << "]" << std::endl;
    tilingData_->cubeNumBlocksM = static_cast<uint32_t>(best.numBlocksM);
    tilingData_->cubeNumBlocksN = static_cast<uint32_t>(best.numBlocksN);
    // mainBlockCount 记录任务总数，不做尾块重切分
    tilingData_->mainBlockCount = best.totalBlocks;
    return true;
}

void WeightQuantBatchMatmulV2TilingMc62::SetMatmulTiling() const
{
    uint64_t totalBlocks = static_cast<uint64_t>(tilingData_->cubeNumBlocksM) * tilingData_->cubeNumBlocksN;
    uint64_t usedCoreNum = std::min(totalBlocks, static_cast<uint64_t>(compileInfoPtr_->aicNum));
    auto& mm = tilingData_->matmulTiling;
    mm.usedCoreNum = static_cast<int32_t>(usedCoreNum);
    mm.M = static_cast<int32_t>(matmulInfoPtr_->mSize);
    mm.N = static_cast<int32_t>(matmulInfoPtr_->nSize);
    mm.Ka = static_cast<int32_t>(matmulInfoPtr_->kSize);
    mm.Kb = static_cast<int32_t>(matmulInfoPtr_->kSize);
    // 每个任务块即一个 base tile，singleCoreM/N 与 baseM/baseN 一致，尾块由 kernel 侧 SetTail 处理
    mm.singleCoreM = static_cast<int32_t>(baseM_);
    mm.singleCoreN = static_cast<int32_t>(baseN_);
    mm.singleCoreK = static_cast<int32_t>(matmulInfoPtr_->kSize);
    mm.baseM = static_cast<int32_t>(baseM_);
    mm.baseN = static_cast<int32_t>(baseN_);
    mm.baseK = static_cast<int32_t>(baseK_);
    mm.stepM = 1;
    mm.stepN = 1;
    mm.stepKa = static_cast<int32_t>(stepK_);
    mm.stepKb = static_cast<int32_t>(stepK_);
    mm.depthA1 = static_cast<int32_t>(MC62_L1_BUFFER_NUM);
    mm.depthB1 = static_cast<int32_t>(MC62_L1_BUFFER_NUM);
    mm.dbL0A = static_cast<int32_t>(MC62_L0_BUFFER_NUM);
    mm.dbL0B = static_cast<int32_t>(MC62_L0_BUFFER_NUM);
    mm.dbL0C = 1;
    mm.isBias = static_cast<int32_t>(matmulInfoPtr_->hasBias);
    mm.iterateOrder = 0;
    mm.shareL0CSize = static_cast<int32_t>(baseM_ * baseN_ * MC62_L0C_DTYPE_SIZE);
    std::cout << "[MC62_DEBUG] SetMatmulTiling: usedCoreNum[" << usedCoreNum << "] singleCoreM[" << mm.singleCoreM <<
        "] singleCoreN[" << mm.singleCoreN << "] singleCoreK[" << mm.singleCoreK << "] stepKa/Kb[" << mm.stepKa <<
        "] depthA1/B1[" << mm.depthA1 << "] dbL0A/B[" << mm.dbL0A << "] dbL0C[" << mm.dbL0C << "] isBias[" <<
        mm.isBias << "] shareL0CSize[" << mm.shareL0CSize << "]" << std::endl;
}

ge::graphStatus WeightQuantBatchMatmulV2TilingMc62::DoOpTiling()
{
    OP_TILING_CHECK(InstantiateTilingData() == ge::GRAPH_FAILED,
                    OP_LOGE(opName_, "unable to get pointer of tiling data"), return ge::GRAPH_FAILED);
    tilingData_->mSize = matmulInfoPtr_->mSize;
    tilingData_->kSize = matmulInfoPtr_->kSize;
    tilingData_->nSize = matmulInfoPtr_->nSize;
    tilingData_->hasBias = matmulInfoPtr_->hasBias;
    tilingData_->groupSize = matmulInfoPtr_->groupSize;
    tilingData_->weightL2Cacheable = 1; // 默认开启 weight L2 缓存
    OP_TILING_CHECK(!SelectBaseBlock(), OP_LOGE(opName_, "mc62 template select base block failed"),
                    return ge::GRAPH_FAILED);
    SetMatmulTiling();
    OP_LOGI(opName_, "mc62 tiling: MKN[%lu, %lu, %lu], baseMKN[%lu, %lu, %lu], stepK[%lu], blockM[%u], blockN[%u]",
            matmulInfoPtr_->mSize, matmulInfoPtr_->kSize, matmulInfoPtr_->nSize, baseM_, baseN_, baseK_, stepK_,
            tilingData_->cubeNumBlocksM, tilingData_->cubeNumBlocksN);
    std::cout << "[MC62_DEBUG] DoOpTiling done: MKN[" << matmulInfoPtr_->mSize << ", " << matmulInfoPtr_->kSize <<
        ", " << matmulInfoPtr_->nSize << "] baseMKN[" << baseM_ << ", " << baseN_ << ", " << baseK_ << "] stepK[" <<
        stepK_ << "] blockM[" << tilingData_->cubeNumBlocksM << "] blockN[" << tilingData_->cubeNumBlocksN <<
        "] groupSize[" << tilingData_->groupSize << "]" << std::endl;
    return ge::GRAPH_SUCCESS;
}

// 5、计算TilingKey
uint64_t WeightQuantBatchMatmulV2TilingMc62::GetTilingKey() const
{
    // mc62（1952）平台即 supportMmadS8S4 平台，芯片大类与 ASW 参考实现保持一致
    uint64_t socVersionType = WQBMMV2_SOC_SUPPORT_MMAD_S8S4;
    uint64_t subSocVersionType = WQBMMV2_DEFAULT;
    uint64_t antiquantScenario = WQBMMV2_DEFAULT;
    uint64_t algorithm = 0UL; // VECTOR_ANTIQUANT
    uint64_t subAlgorithm = static_cast<uint64_t>(OptimizationAlgorithmSubCategory::MC62_A16W4_NZ);
    uint64_t templateCustom = static_cast<uint64_t>(Mte2Configuration::MTE2_INNER_SIZE_512_BUF_NUM_4);
    uint64_t apiConstexpr = 0UL;
    bool transA = matmulInfoPtr_->transA;
    bool transB = matmulInfoPtr_->transB;
    uint64_t antiquantType = static_cast<uint64_t>(QuantType::PER_GROUP);
    uint64_t quantType = static_cast<uint64_t>(QuantType::PER_TENSOR);
    bool hasAntiquantOffset = matmulInfoPtr_->hasAntiQuantOffset;
    bool hasBias = matmulInfoPtr_->hasBias;
    bool isBiasFp32 = false;
    bool isWeightNz = true;
    uint64_t tilingKey = GET_TPL_TILING_KEY(socVersionType, subSocVersionType, antiquantScenario, algorithm,
                                            subAlgorithm, templateCustom, apiConstexpr, transA, transB, antiquantType,
                                            quantType, hasAntiquantOffset, hasBias, isBiasFp32, isWeightNz);
    OP_LOGD(opName_, "mc62 tiling key params: socVersionType[%lu], subAlgorithm[%lu], templateCustom[%lu], "
                     "hasAntiquantOffset[%s], hasBias[%s], tilingKey[%lu]",
            socVersionType, subAlgorithm, templateCustom, hasAntiquantOffset ? "true" : "false",
            hasBias ? "true" : "false", tilingKey);
    std::cout << "[MC62_DEBUG] GetTilingKey: socVersionType[" << socVersionType << "] subAlgorithm[" << subAlgorithm <<
        "] templateCustom[" << templateCustom << "] transA[" << transA << "] transB[" << transB << "] hasOffset[" <<
        hasAntiquantOffset << "] hasBias[" << hasBias << "] tilingKey[" << tilingKey << "]" << std::endl;
    return tilingKey;
}

// 6、计算Workspace 大小
ge::graphStatus WeightQuantBatchMatmulV2TilingMc62::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = MC62_WORKSPACE_SIZE;
    std::cout << "[MC62_DEBUG] GetWorkspaceSize: workspace[" << MC62_WORKSPACE_SIZE << "]" << std::endl;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus WeightQuantBatchMatmulV2TilingMc62::PostTiling()
{
    OP_LOGD(opName_, "final tiling data size: %zu", tilingDataSize_);
    OP_TILING_CHECK(tilingDataSize_ % sizeof(uint64_t) != 0,
                    OP_LOGE(opName_, "tiling data size[%zu] not aligned to 8", tilingDataSize_),
                    return ge::GRAPH_FAILED);
    context_->GetRawTilingData()->SetDataSize(tilingDataSize_);
    // blockDim 为任务总数（m方向分核*n方向分核），但不超过 aicNum
    uint64_t totalBlocks = static_cast<uint64_t>(tilingData_->cubeNumBlocksM) * tilingData_->cubeNumBlocksN;
    context_->SetBlockDim(static_cast<uint32_t>(std::min(totalBlocks, static_cast<uint64_t>(compileInfoPtr_->aicNum))));
    std::cout << "[MC62_DEBUG] PostTiling: tilingDataSize[" << tilingDataSize_ << "] totalBlocks[" << totalBlocks <<
        "] blockDim[" << context_->GetBlockDim() << "]" << std::endl;
    errno_t ret = memcpy_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(),
                           static_cast<const void*>(tilingData_.get()), tilingDataSize_);
    if (ret != EOK) {
        OP_LOGE(context_->GetNodeName(), "memcpy_s failed, ret=%d", ret);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("WeightQuantBatchMatmulV2", WeightQuantBatchMatmulV2TilingMc62, MC62_PRIORITY);
} // namespace weight_quant_batch_matmul_v2
} // namespace optiling
