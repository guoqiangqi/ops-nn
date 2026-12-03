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
 * \file tiling_cost_evaluator.h
 * \brief
 */
#ifndef TILING_COST_EVALUATOR_H
#define TILING_COST_EVALUATOR_H

#include <cstdint>
#include <string>
#include "../quant_batch_matmul_v3_compile_info.h"
#include "platform/platform_infos_def.h"
#include "../../../op_kernel/arch35/quant_batch_matmul_v3_tiling_data.h"

namespace optiling {

struct QuantBatchMatmulInfo;

struct AicTimeCost {
    double mmadTotalTime;
    double mmadLastRoundMaxtime;

    double mte1TotalTime;
    double mte1LastRoundMaxtime;

    double mte2TotalTime;
    double mte2LastRoundMaxtime;

    double fixpipeTotalTime;
    double fixpipeLastRoundMaxtime;

    double totalTime;
};

struct StreamKTimeCost {
    // AIV后处理耗时（仅streamK有效）
    AicTimeCost dpAicCost;
    AicTimeCost skAicCost;
    double aicCost = 0;

    double aivTotalTime = 0;
    double vectorHeadCost = 0;
    double workspace2UBCost = 0;
    double vecCalCost = 0;
    double ub2GMCost = 0;
    double totalTime;
};

struct CaseInfo {
    uint64_t mSize;
    uint64_t nSize;
    uint64_t kSize;
    uint64_t baseM;
    uint64_t baseN;
    uint64_t baseK;
    uint64_t usedCoreNum;
    uint64_t kL1;
    uint64_t outTypeSize;
};

class TilingCostEvaluator {
public:
    TilingCostEvaluator(const SocSpecifyParams& socParmas);
    ~TilingCostEvaluator() = default;

    bool EvaluateAicTime(const CaseInfo& caseInfo, const QuantBatchMatmulInfo& inputInfo,
                         const QuantBatchMatmulV3CompileInfo& compileInfo, AicTimeCost& res);

    bool EvaluateStreamkCost(const CaseInfo& caseInfo, uint64_t skSingleCoreK, const QuantBatchMatmulInfo& inputInfo,
                             const QuantBatchMatmulV3CompileInfo& compileInfo, StreamKTimeCost& res);

private:
    bool IsValidCaseInfo(const CaseInfo& caseInfo) const;
    bool IsValidSocParams() const;
    double GetRealL2Bw(const CaseInfo& caseInfo, const QuantBatchMatmulV3CompileInfo& compileInfo);
    double GetRealHbmBw(const CaseInfo& caseInfo, const QuantBatchMatmulV3CompileInfo& compileInfo);
    void EsitmateMmadTime(const CaseInfo& caseInfo, const QuantBatchMatmulInfo& inputInfo, AicTimeCost& res);

    // 单轮MTE1耗时，主要B4时如果有MTE1指令拆分，需要看是增加了mte1的好时，还是由于issueque问题反压了mte2
    void EstimateMte1Time(const CaseInfo& caseInfo, const QuantBatchMatmulInfo& inputInfo, AicTimeCost& res);
    double CalcTileMte1Time(const QuantBatchMatmulInfo& inputInfo, uint64_t mDim, uint64_t nDim, uint64_t kDim) const;

    // l2/hbm 带宽由启动核数决定；拆包开销由 EstimateMte2TimeWithBurstMisalign 按流量建模，带宽不折损
    void EstimateMte2Time(const CaseInfo& caseInfo, const QuantBatchMatmulInfo& inputInfo,
                          const QuantBatchMatmulV3CompileInfo& compileInfo, AicTimeCost& res);

    // MTE2 耗时评估：burst_len 未 128B 对齐每笔尾部补齐；src_stride 未对齐起始相位漂移、
    // 跨行 burst 整行搬运；读取数据连续（burst 内轴覆盖整行）且行距不超过指令上限
    // （dn2nz 128B / nd2nz 256B）时整个矩阵按一个连续数据块拆分（仅尾部一次补齐）。
    // A/B 数据走 nd2nz(B8)；per-group scale 走 B16，转置侧镜像布局走 nd2nz、
    // 非转置侧整 K 拷入走 dn2nz
    double EstimateMte2TimeWithBurstMisalign(const CaseInfo& caseInfo, const QuantBatchMatmulInfo& inputInfo,
                                             const QuantBatchMatmulV3CompileInfo& compileInfo);

    // 单笔 burst 字节数、burst 起始间行距与笔数下，MTE2 实际搬运量与名义搬运量之比
    static double CalcMte2TileMisalignRatio(uint64_t burstBytes, uint64_t stepBytes, uint64_t repeat);

    // dn2nz/nd2nz 连续整块拆分：整块字节数下实际搬运量（仅尾部一次补齐）与名义量之比
    static double CalcMte2ContiguousBlockRatio(uint64_t matrixBytes);

    // 实际的fix带宽，v200=128B/c，总带宽其实不到l2带宽；
    // 每轮所有核的fix 耗时最长的可能不是传输数据量最大的，可能主块fixN 128B对齐带宽高，耗时反而比尾块非对齐的耗时短
    // 需要考虑对齐非对齐对拆包的影响
    void EstimateFixpTime(const CaseInfo& caseInfo, const QuantBatchMatmulV3CompileInfo& compileInfo, AicTimeCost& res);

    void EstimateStreamkAivTime(const CaseInfo& caseInfo, const QuantBatchMatmulInfo& inputInfo,
                                const QuantBatchMatmulV3CompileInfo& compileInfo, uint64_t kCnt, StreamKTimeCost& res);

    SocSpecifyParams socParams_;
};

} // namespace optiling

#endif // TILING_COST_EVALUATOR_H
