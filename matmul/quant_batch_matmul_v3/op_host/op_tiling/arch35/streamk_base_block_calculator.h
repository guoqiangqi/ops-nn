/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See
 * LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file streamk_base_block_calculator.h
 * \brief
 */
#ifndef STREAMK_BASE_BLOCK_CALCULATOR_H
#define STREAMK_BASE_BLOCK_CALCULATOR_H
#include "../quant_batch_matmul_v3_tiling_base.h"
#include "op_host/tiling_base.h"
#include "matmul/common/op_host/math_util_nn.h"

namespace optiling {
enum class StreamkBaseBlockMode : uint32_t {
    DEFAULT = 0x0U,
    LOAD_BALANCE_MODE = 0x1U,
    STREAMK_MODE = 0x1U << 1,
    A8W4_MODE = 0x1U << 2,
};

constexpr uint64_t GHZ_TO_MHZ = 1000UL;

struct StreamkBaseBlockRes {
    uint64_t baseM;
    uint64_t baseN;
    uint64_t baseK;
    uint64_t kCnt;
    uint64_t skSingleCoreK;
};

// defaul v121
struct SocSpecifyParams {
    double hbmBw = 0;                  // HBM带宽 TB/s
    double l2Bw = 0;                   // L2带宽  TB/s
    double freq = 0;                   // 1.8GHz
    double singleCoreComputePower = 0; // 单核算力
    double l0Bw = 256;                 // B/c
    double l0BwB4KoutterAxis = 128;    // B/c
    double l0mxBw = 64;                // B/c
    uint64_t mmadFracM = 16;           // 元素数
    uint64_t mmadFracN = 16;           // 元素数
    uint64_t mmadFracK = 32;           // 32B
    void CalSingleCoreComputePower()
    {
        singleCoreComputePower = mmadFracM * mmadFracN * mmadFracK * freq / 1024; // 1024: KB to B
    }
};

class StreamkBaseBlockCalculator {
public:
    StreamkBaseBlockCalculator(const QuantBatchMatmulInfo& inputInfo, const QuantBatchMatmulV3CompileInfo& compileInfo,
                               fe::PlatFormInfos* platformInfo);
    bool Compute(StreamkBaseBlockMode mode);
    StreamkBaseBlockRes GetOutput() const { return baseBlockRes_; };
    bool IsSmallShapeAdjustValid() const { return isSmallShapeAdjustValid_; };
    bool UseTailWinLogic() const { return useTailWinLogic_; };
    void SetBasicApi(bool isUsingBasicApi) { isUsingBasicApi_ = isUsingBasicApi; };
    uint32_t CalShortWinLen() const;
    bool GetSocSpecAdjustBalanceInfo(SocSpecifyParams& outInfo) const;

private:
    // 计算baseM, baseN, baseK
    // 1. 最朴素的
    // 2. 基于负载均衡的
    // 3. streamK
    bool ComputeBaseBlockDefualt();
    bool ComputeBaseBlockLoadBalance();
    bool ComputeBaseBlockStreamk();
    bool ComputeBasicBlockA8W4();
    StreamkBaseBlockRes ComputeBaseBlockPlain();

    StreamkBaseBlockRes AdjustBasicBlock(const StreamkBaseBlockRes& baseBlockInit);
    bool RearrangeBasicBlock(StreamkBaseBlockRes baseBlockInit);
    uint64_t CalMaxBasicBlockLimited(uint64_t shapeSize, uint64_t alignUnit, uint64_t l0BufferSize,
                                     bool isSplite) const;
    double CalBalanceRate(uint64_t baseM, uint64_t baseN) const;
    bool CheckBaseDimNum(const StreamkBaseBlockRes& baseBlockTemp) const;
    void GetBaseK(StreamkBaseBlockRes& baseBlockTemp);
    bool IsDoubleEqual(double a, double b) const;
    bool IsBalanceAFullLoad(uint64_t baseM, uint64_t baseN) const;
    bool IsMxKOdd() const;
    bool IsMxBackwardTrans() const;
    bool IsBaseK64Aligned(const ge::DataType dtype) const;
    uint64_t GetBatchCoreCnt() const { return isUsingBasicApi_ ? inputParams_.batchC : 1UL; };

    uint64_t AdjustBaseBlockToFitL0AForK(StreamkBaseBlockRes& baseBlockInit, uint64_t& skSingleCoreK,
                                         uint64_t baseKAlignNum, uint64_t baseMAlignNum, uint64_t baseNAlignNum);
    // 最基础的 baseM, baseK, baseN 的对齐要求
    uint64_t GetBaseMAlignUnit() const;
    uint64_t GetBaseNAlignUnit() const;
    uint64_t GetBaseKAlignUnit() const;

    const QuantBatchMatmulInfo& inputParams_;
    const QuantBatchMatmulV3CompileInfo& compileInfo_;
    fe::PlatFormInfos* platformInfo_;

    StreamkBaseBlockRes baseBlockRes_;
    bool isSmallShapeAdjustValid_ = false;
    bool isUsingBasicApi_ = false;
    bool useTailWinLogic_ = true;
};
} // namespace optiling
#endif
