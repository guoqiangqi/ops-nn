/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details on how to use this file in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/* !
 * \file group_norm_grad_small_group_simt.h
 * \brief smallGroupSimt模板kernel（两组合架构，tilingKey 631~635）：
 *   组合1 cpg==1&&hw==1：VfL1线程逐组快路径（全程零加法，数学精确，不落UB）
 *   组合2 cpg<=8且hw<=8（两轴各自判定）：VfTree8线程逐组+寄存器两级8槽halving折叠（不落UB）
 *   其余shape不在SIMT适配范围（2026-10-30拍板：cpg/hw≤256的stage-major三VF流水
 *   Phased路径整体删除，退出SIMT门限回落bigNG(120)/mix；后续按新逻辑另行开发）
 * 数值公式与g_full_load/bigNG家族逐序对齐：
 *   sum1=Σ_c γ[c]·Σ_hw x·dy、sum2=Σ_c γ[c]·Σ_hw dy（raw x形式，均值项在C2/C3内校正）
 *   C2=(m·sum2−sum1)·r³·sInv、K3=C3=−m·C2−r·sInv·sum2
 *   dx=r·γ·dy+C2·x+K3、dg=r·(xdy−m·db)、db=Σ_hw dy
 * 累加语义（精度硬要求）：组内一切累加必须二分树（家族lngv3折叠同构），禁用顺序长链累加。
 *   VfL1零加法；VfTree8两级8槽halving（hw维8槽折叠→c维组级γ加权和8槽折叠）。
 * 全程GM直读直写（SIMT官方推荐形态，DC合并访存），无queue往返/事件同步/原子；
 * N==1时directWrite直写dgamma/dbeta输出（每channel单写者）跳过工作区与stage C。
 * 管道编排：单VF→SyncAll→stage C（ra_reduce_common公共件做N轴reduce）。
 * workspace布局（float元素）：wsDb[NC] | wsDg[NC]（stage C的[N][C]输入约定）。
 */

#ifndef GROUP_NORM_GRAD_SMALL_GROUP_SIMT_H
#define GROUP_NORM_GRAD_SMALL_GROUP_SIMT_H
#pragma once

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "group_norm_grad_base.h"
#include "group_norm_grad_ra_reduce_common.h"

namespace GroupNormGrad {
using namespace AscendC;

// 组合1/2 VF线程数（每核；32的整数倍）
constexpr uint32_t SMALL_GROUP_SIMT_THREAD_NUM = 512;
constexpr int32_t SMALL_GROUP_SIMT_WARP_SIZE = 32;

/* !
 * 组合1（cpg==1&&hw==1）快路径：一线程一组，全程零加法（db=dy、xdy=x·dy、
 * sum1=γ·xdy均单元素单乘），数学精确无累加；warp内32 lane处理相邻32组，
 * 相邻线程组数据连续保持合并访存。requires开关全组合支持；N==1直写跳过工作区。
 */
template <typename T, typename U>
__simt_vf__ __aicore__ LAUNCH_BOUND(SMALL_GROUP_SIMT_THREAD_NUM) inline void GroupNormGradSmallGroupSimtVfL1(
    __gm__ T* dyGm, __gm__ T* xGm, __gm__ U* meanGm, __gm__ U* rstdGm, __gm__ U* gammaGm, __gm__ T* dxGm,
    __gm__ float* wsDbGm, __gm__ float* wsDgGm, __gm__ U* dgammaGm, __gm__ U* dbetaGm, int32_t usedCore,
    int32_t perCore, int32_t lastCore, int32_t gInN, int32_t cpg, int32_t hw, int32_t dxIsRequire,
    int32_t dgammaIsRequire, int32_t dbetaIsRequire, int32_t directWrite, float sInv)
{
    const uint64_t blockIdx = static_cast<uint64_t>(AscendC::Simt::GetBlockIdx());
    if (blockIdx >= static_cast<uint64_t>(usedCore)) {
        return; // 非参与核（blockDim按VF与stage C最大核数下发）
    }
    const uint64_t threadIdx = static_cast<uint64_t>(AscendC::Simt::GetThreadIdx());
    const uint64_t threadNum = static_cast<uint64_t>(AscendC::Simt::GetThreadNum());
    const uint64_t segLen = (blockIdx == static_cast<uint64_t>(usedCore) - 1U) ? static_cast<uint64_t>(lastCore) :
                                                                                 static_cast<uint64_t>(perCore);
    const uint64_t segStart = blockIdx * static_cast<uint64_t>(perCore);
    const uint64_t segEnd = segStart + segLen;
    const int64_t l = static_cast<int64_t>(cpg) * static_cast<int64_t>(hw);
    for (uint64_t g = segStart + threadIdx; g < segEnd; g += threadNum) {
        const int64_t gi = static_cast<int64_t>(g);
        const int64_t dataBase = gi * l;                      // x/dy/dx组内数据基址（T元素）
        const int64_t ncRow = gi * static_cast<int64_t>(cpg); // wsDb/wsDg行基址（=NC下标）
        const int64_t gammaBase = (gi % static_cast<int64_t>(gInN)) * static_cast<int64_t>(cpg);
        const float m = static_cast<float>(meanGm[gi]);
        const float r = static_cast<float>(rstdGm[gi]);
        float sum1 = 0.0f;
        float sum2 = 0.0f;
        for (int32_t c = 0; c < cpg; c++) {
            const float gammaV = static_cast<float>(gammaGm[gammaBase + c]);
            const int64_t idx = dataBase + static_cast<int64_t>(c) * static_cast<int64_t>(hw);
            float db = 0.0f;
            float xdy = 0.0f;
            for (int32_t h = 0; h < hw; h++) {
                const float dv = static_cast<float>(dyGm[idx + h]);
                const float xv = static_cast<float>(xGm[idx + h]);
                db += dv;
                xdy += xv * dv;
            }
            if (dxIsRequire != 0) {
                sum1 += gammaV * xdy;
                sum2 += gammaV * db;
            }
            if (directWrite != 0) {
                // N==1：无N轴reduce，每channel单写者直写输出（跳过工作区与stage C）
                if (dbetaIsRequire != 0) {
                    dbetaGm[gammaBase + c] = static_cast<U>(db);
                }
                if (dgammaIsRequire != 0) {
                    dgammaGm[gammaBase + c] = static_cast<U>(r * (xdy - m * db));
                }
            } else {
                if (dbetaIsRequire != 0) {
                    wsDbGm[ncRow + c] = db;
                }
                if (dgammaIsRequire != 0) {
                    wsDgGm[ncRow + c] = r * (xdy - m * db);
                }
            }
        }
        if (dxIsRequire != 0) {
            const float c2 = (m * sum2 - sum1) * (r * r * r) * sInv;
            // C3=−m·C2−r·sInv·sum2（与g_full_load/bigNG家族c3逐序一致；dx=C2·x+rγ·dy+C3）
            const float k3 = -(m * c2 + r * sInv * sum2);
            for (int32_t c = 0; c < cpg; c++) {
                const float rg = r * static_cast<float>(gammaGm[gammaBase + c]);
                const int64_t idx = dataBase + static_cast<int64_t>(c) * static_cast<int64_t>(hw);
                for (int32_t h = 0; h < hw; h++) {
                    const float dv = static_cast<float>(dyGm[idx + h]);
                    const float xv = static_cast<float>(xGm[idx + h]);
                    // 与g_full_load家族FMA结构逐序一致：((x*C2 + dy*(γ*r)) + K3)
                    dxGm[idx + h] = static_cast<T>(rg * dv + c2 * xv + k3);
                }
            }
        }
    }
}

/* !
 * 8槽halving折叠树（编译期索引，寄存器内）：8→4→2→1，与家族lngv3二分折叠逐序同构；
 * 数组为引用传入，全部访问编译期化（unroll后无动态索引，不落栈）
 */
__simt_callee__ __aicore__ inline void SmallGroupHalving8(float (&a)[8])
{
    a[0] = a[0] + a[4];
    a[1] = a[1] + a[5];
    a[2] = a[2] + a[6];
    a[3] = a[3] + a[7];
    a[0] = a[0] + a[2];
    a[1] = a[1] + a[3];
    a[0] = a[0] + a[1];
}

/* !
 * 组合2（门限cpg<=8且hw<=8，两轴各自判定）：线程一组，寄存器内两级8槽halving折叠，
 * 全程不落UB：per-c部分和（hw维8槽折叠）→ 寄存器持有 → c维组级γ加权和（8槽折叠）→
 * dx双循环纯逐元素。映射保持线程逐组，零shuffle零屏障。
 */
template <typename T, typename U>
__simt_vf__ __aicore__ LAUNCH_BOUND(SMALL_GROUP_SIMT_THREAD_NUM) inline void GroupNormGradSmallGroupSimtVfTree8(
    __gm__ T* dyGm, __gm__ T* xGm, __gm__ U* meanGm, __gm__ U* rstdGm, __gm__ U* gammaGm, __gm__ T* dxGm,
    __gm__ float* wsDbGm, __gm__ float* wsDgGm, __gm__ U* dgammaGm, __gm__ U* dbetaGm, int32_t usedCore,
    int32_t perCore, int32_t lastCore, int32_t gInN, int32_t cpg, int32_t hw, int32_t dxIsRequire,
    int32_t dgammaIsRequire, int32_t dbetaIsRequire, int32_t directWrite, float sInv)
{
    const uint64_t blockIdx = static_cast<uint64_t>(AscendC::Simt::GetBlockIdx());
    if (blockIdx >= static_cast<uint64_t>(usedCore)) {
        return; // 非参与核（blockDim按VF与stage C最大核数下发）
    }
    const uint64_t threadIdx = static_cast<uint64_t>(AscendC::Simt::GetThreadIdx());
    const uint64_t threadNum = static_cast<uint64_t>(AscendC::Simt::GetThreadNum());
    const uint64_t segLen = (blockIdx == static_cast<uint64_t>(usedCore) - 1U) ? static_cast<uint64_t>(lastCore) :
                                                                                 static_cast<uint64_t>(perCore);
    const uint64_t segStart = blockIdx * static_cast<uint64_t>(perCore);
    const uint64_t segEnd = segStart + segLen;
    const int32_t l = cpg * hw; // cpg与hw均<=8（门限两轴各自判定）
    for (uint64_t g = segStart + threadIdx; g < segEnd; g += threadNum) {
        const int64_t gi = static_cast<int64_t>(g);
        const int64_t dataBase = gi * l;
        const int64_t ncRow = gi * static_cast<int64_t>(cpg);
        const int64_t gammaBase = (gi % static_cast<int64_t>(gInN)) * static_cast<int64_t>(cpg);
        const float m = static_cast<float>(meanGm[gi]);
        const float r = static_cast<float>(rstdGm[gi]);
        // ===== per-c部分和（hw维8槽折叠），寄存器内持有供c维树复用（cpg<=8编译期unroll） =====
        float dbC[8];
        float xdC[8];
#pragma unroll
        for (int32_t c = 0; c < 8; c++) {
            if (c < cpg) {
                const int64_t off = dataBase + static_cast<int64_t>(c) * static_cast<int64_t>(hw);
                float vd[8];
                float vp[8];
#pragma unroll
                for (int32_t k = 0; k < 8; k++) {
                    if (k < hw) { // 组内统一shape，warp一致分支
                        const float dv = static_cast<float>(dyGm[off + k]);
                        const float xv = static_cast<float>(xGm[off + k]);
                        vd[k] = dv;
                        vp[k] = xv * dv;
                    } else {
                        vd[k] = 0.0f;
                        vp[k] = 0.0f;
                    }
                }
                SmallGroupHalving8(vd); // hw维8槽二分折叠
                SmallGroupHalving8(vp);
                dbC[c] = vd[0];
                xdC[c] = vp[0];
                if (directWrite != 0) {
                    if (dbetaIsRequire != 0) {
                        dbetaGm[gammaBase + c] = static_cast<U>(vd[0]);
                    }
                    if (dgammaIsRequire != 0) {
                        dgammaGm[gammaBase + c] = static_cast<U>(r * (vp[0] - m * vd[0]));
                    }
                } else {
                    if (dbetaIsRequire != 0) {
                        wsDbGm[ncRow + c] = vd[0];
                    }
                    if (dgammaIsRequire != 0) {
                        wsDgGm[ncRow + c] = r * (vp[0] - m * vd[0]);
                    }
                }
            } else {
                dbC[c] = 0.0f;
                xdC[c] = 0.0f;
            }
        }
        // ===== c维组级γ加权和（8槽折叠）→ C2/K3 =====
        if (dxIsRequire != 0) {
            float p1[8];
            float p2[8];
#pragma unroll
            for (int32_t c = 0; c < 8; c++) {
                if (c < cpg) {
                    const float gv = static_cast<float>(gammaGm[gammaBase + c]);
                    p1[c] = gv * xdC[c];
                    p2[c] = gv * dbC[c];
                } else {
                    p1[c] = 0.0f;
                    p2[c] = 0.0f;
                }
            }
            SmallGroupHalving8(p1); // c维8槽二分折叠
            SmallGroupHalving8(p2);
            const float sum1 = p1[0];
            const float sum2 = p2[0];
            const float c2 = (m * sum2 - sum1) * (r * r * r) * sInv;
            const float k3 = -(m * c2 + r * sInv * sum2);
            // ===== dx：编译期c×运行时h双循环，纯逐元素无累加 =====
#pragma unroll
            for (int32_t c = 0; c < 8; c++) {
                if (c < cpg) {
                    const float rg = r * static_cast<float>(gammaGm[gammaBase + c]);
                    const int64_t off = dataBase + static_cast<int64_t>(c) * static_cast<int64_t>(hw);
                    for (int32_t h = 0; h < hw; h++) {
                        const float dv = static_cast<float>(dyGm[off + h]);
                        const float xv = static_cast<float>(xGm[off + h]);
                        dxGm[off + h] = static_cast<T>(rg * dv + c2 * xv + k3);
                    }
                }
            }
        }
    }
}

template <typename T, typename U>
class GroupNormGradSmallGroupSimt : public GroupNormGradBase {
public:
    __aicore__ inline GroupNormGradSmallGroupSimt() : GroupNormGradBase(){};
    __aicore__ inline ~GroupNormGradSmallGroupSimt() {};

    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x, GM_ADDR gamma, GM_ADDR dx,
                                GM_ADDR dgamma, GM_ADDR dbeta, GM_ADDR workspace, GM_ADDR tilingData, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    __aicore__ inline void BaseInit();

private:
    TPipe* pipe_ = nullptr;
    GM_ADDR tilingDataAddr_ = nullptr;
    GM_ADDR workspaceAddr_ = nullptr;
    // base
    int64_t C = 0;
    int64_t NxC = 0;
    uint32_t ubSizeSimd = 0;
    bool dxIsRequire = true;
    bool dgammaIsRequire = true;
    bool dbetaIsRequire = true;
    // shape派生
    int32_t gInN_ = 1;
    int64_t baseNG_ = 1;
    // VF分段（tiling下发；主核perCore组连续段/尾核lastCore组）
    int32_t vfUsedCoreNum = 0;
    int32_t vfGroupsPerCore = 0;
    int32_t vfLastCoreGroups = 0;
    // VF直传GM指针
    __gm__ T* dyPtr = nullptr;
    __gm__ T* xPtr = nullptr;
    __gm__ U* meanPtr = nullptr;
    __gm__ U* rstdPtr = nullptr;
    __gm__ U* gammaPtr = nullptr;
    __gm__ T* dxPtr = nullptr;
    __gm__ float* wsDbPtr = nullptr;
    __gm__ float* wsDgPtr = nullptr;
    __gm__ U* dgammaPtr = nullptr;
    __gm__ U* dbetaPtr = nullptr;
    // stage C（ra_reduce_common；GlobalTensor口径）
    GlobalTensor<float> dbWorkspaceGM;
    GlobalTensor<float> dgWorkspaceGM;
    GlobalTensor<U> dgammaOutTensorGM;
    GlobalTensor<U> dbetaOutTensorGM;
    NlaseReduceBufPool baseBufPool;
    GroupNormGradNlaseReduceCommon<U> nlaseReduce_;
};

template <typename T, typename U>
__aicore__ inline void GroupNormGradSmallGroupSimt<T, U>::BaseInit()
{
    GET_TILING_DATA_MEMBER(GroupNormGradSmallGroupSimtTilingData, simtBase, baseTd, tilingDataAddr_);
    ubSizeSimd = static_cast<uint32_t>(baseTd.ubSizeSimd);
    dxIsRequire = (baseTd.dxIsRequire != 0);
    dgammaIsRequire = (baseTd.dgammaIsRequire != 0);
    dbetaIsRequire = (baseTd.dbetaIsRequire != 0);
    vfUsedCoreNum = baseTd.vfUsedCoreNum;
    vfGroupsPerCore = baseTd.vfGroupsPerCore;
    vfLastCoreGroups = baseTd.vfLastCoreGroups;
    C = baseTd.C;
    NxC = baseTd.N * baseTd.C;
    // base pool持有SIMD侧UB区域（已扣SIMT DataCache预留），供stage C的ra_reduce挂载
    pipe_->InitBufPool(baseBufPool, ubSizeSimd);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradSmallGroupSimt<T, U>::Init(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x,
                                                               GM_ADDR gamma, GM_ADDR dx, GM_ADDR dgamma,
                                                               GM_ADDR dbeta, GM_ADDR workspace,
                                                               GM_ADDR tilingData, TPipe* pipeIn)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    pipe_ = pipeIn;
    tilingDataAddr_ = tilingData;
    workspaceAddr_ = workspace;
    BaseInit();

    // VF直传GM指针（纯SIMT算子约定：GM_ADDR直接转换，避免GlobalTensor中转）
    dyPtr = (__gm__ T*)dy;
    xPtr = (__gm__ T*)x;
    meanPtr = (__gm__ U*)mean;
    rstdPtr = (__gm__ U*)rstd;
    gammaPtr = (__gm__ U*)gamma;
    dxPtr = (__gm__ T*)dx;
    dgammaPtr = (__gm__ U*)dgamma;
    dbetaPtr = (__gm__ U*)dbeta;
    // workspace布局（float元素）：wsDb[NC] | wsDg[NC]
    __gm__ float* wsBase = (__gm__ float*)workspaceAddr_;
    wsDbPtr = wsBase;
    wsDgPtr = wsBase + NxC;
    // stage C的GlobalTensor口径（ra_reduce输入[N][C] fp32、输出[C] U类型）
    dbWorkspaceGM.SetGlobalBuffer(wsDbPtr, NxC);
    dgWorkspaceGM.SetGlobalBuffer(wsDgPtr, NxC);
    dgammaOutTensorGM.SetGlobalBuffer((__gm__ U*)dgamma, C);
    dbetaOutTensorGM.SetGlobalBuffer((__gm__ U*)dbeta, C);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradSmallGroupSimt<T, U>::Process()
{
    if (!dxIsRequire && !dgammaIsRequire && !dbetaIsRequire) {
        return; // requires全false（各核一致分支，无同步问题）
    }

    // ---------- VF：两组合分发（组内一切累加均二分树，家族lngv3折叠同构） ----------
    GET_TILING_DATA_MEMBER(GroupNormGradSmallGroupSimtTilingData, simtBase, baseTd, tilingDataAddr_);
    const int32_t cpg = baseTd.CPerG;
    const int32_t hw = static_cast<int32_t>(baseTd.HW);
    const float sInv = 1.0f / static_cast<float>(cpg * hw);
    const int32_t dxReq = dxIsRequire ? 1 : 0;
    const int32_t dgammaReq = dgammaIsRequire ? 1 : 0;
    const int32_t dbetaReq = dbetaIsRequire ? 1 : 0;
    // N==1时dgamma/dbeta直写输出（每channel单写者），工作区与stage C整体跳过
    const int32_t directWrite = (baseTd.N == 1 && (dgammaIsRequire || dbetaIsRequire)) ? 1 : 0;
    gInN_ = static_cast<int32_t>(baseTd.G);
    baseNG_ = static_cast<int64_t>(baseTd.N) * gInN_;
    if (cpg == 1 && hw == 1) {
        // 组合1：cpg==1&&hw==1，线程逐组快路径（全程零加法，数学精确）
        Simt::VF_CALL<GroupNormGradSmallGroupSimtVfL1<T, U>>(
            Simt::Dim3(SMALL_GROUP_SIMT_THREAD_NUM), dyPtr, xPtr, meanPtr, rstdPtr, gammaPtr, dxPtr, wsDbPtr, wsDgPtr,
            dgammaPtr, dbetaPtr, vfUsedCoreNum, vfGroupsPerCore, vfLastCoreGroups, gInN_, cpg, hw, dxReq, dgammaReq,
            dbetaReq, directWrite, sInv);
    } else {
        // 组合2：cpg<=8且hw<=8（两轴各自判定，tiling门限保证），线程逐组+寄存器两级8槽折叠
        Simt::VF_CALL<GroupNormGradSmallGroupSimtVfTree8<T, U>>(
            Simt::Dim3(SMALL_GROUP_SIMT_THREAD_NUM), dyPtr, xPtr, meanPtr, rstdPtr, gammaPtr, dxPtr, wsDbPtr, wsDgPtr,
            dgammaPtr, dbetaPtr, vfUsedCoreNum, vfGroupsPerCore, vfLastCoreGroups, gInN_, cpg, hw, dxReq, dgammaReq,
            dbetaReq, directWrite, sInv);
    }

    // ---------- stage C：NC reduce成C（dgamma/dbeta，复用ra_reduce_common） ----------
    if (directWrite != 0 || (!dgammaIsRequire && !dbetaIsRequire)) {
        return;
    }
    // 前置屏障：VF写入的工作区需全核落地后才能被stage C的MTE搬入读取；SyncAll需全核参与
    SyncAll();
    GET_TILING_DATA_MEMBER(GroupNormGradSmallGroupSimtTilingData, raReduceCommon, stageCTd, tilingDataAddr_);
    nlaseReduce_.Init(&stageCTd, pipe_, ubSizeSimd, baseBufPool);
    if (dgammaIsRequire) {
        nlaseReduce_.Process(dgWorkspaceGM, dgammaOutTensorGM);
    }
    if (dbetaIsRequire) {
        nlaseReduce_.Process(dbWorkspaceGM, dbetaOutTensorGM);
    }
}
} // namespace GroupNormGrad
#endif // GROUP_NORM_GRAD_SMALL_GROUP_SIMT_H
