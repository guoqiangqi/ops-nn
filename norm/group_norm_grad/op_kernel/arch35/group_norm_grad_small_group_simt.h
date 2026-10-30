/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details on how to use this file in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR IMPLIED PURPOSE.
 */

/* !
 * \file group_norm_grad_small_group_simt.h
 * \brief smallGroupSimt模板kernel（四组合架构，tilingKey 631~635）：
 *   组合1 cpg==1&&hw==1：VfL1线程逐组快路径（全程零加法，数学精确，不落UB）
 *   组合2 cpg<=8且hw<=8（两轴各自判定）：VfTree8线程逐组+寄存器两级8槽halving折叠（不落UB）
 *   组合3/4 其余cpg<=256且hw<=256：Stage-major三VF流水——stage间SyncAll（全核仅3次）：
 *     stage1 VF1（每核一VF覆盖全段：x/dy/mean/rstd GM直读，per-(n,g,c)部分和直写wsDb/wsDg）
 *     → SyncAll → stage2 VF2（partials/gamma/mean/rstd GM直读，组内c维树得c2/k3直写wsC2/wsK3、
 *     wsDg原位变换ds）→ SyncAll → stage3 VF3（x/dy/c2/k3/rstd/gamma GM直读，rg=rstd·γ即时算，
 *     dx=rg·dy+c2·x+k3直写GM）→ SyncAll（Process收尾，兼stage4前置屏障）→ stage4=stage C
 *     （ra_reduce公共件，NC reduce成C）
 *   全程无MTE staging队列、无批循环、无UB中继：SIMT GM直读直写为官方推荐形态（连续/规则
 *   访存硬件自动合并+32K DataCache复用）；VF GM直写→SyncAll→跨核MTE读的可见性链已被
 *   组合1/2（wsDb/wsDg直写+stage C）实测证明。累加树结构与v12逐槽逐序一致（bit级不变）。
 *   N==1时directWrite：stage1直写dgamma/dbeta输出（U类型），跳过ds变换与stage C。
 * 数值公式与g_full_load/bigNG家族逐序对齐：
 *   sum1=Σ_c γ[c]·Σ_hw x·dy、sum2=Σ_c γ[c]·Σ_hw dy（raw x形式，均值项在C2/C3内校正）
 *   C2=(m·sum2−sum1)·r³·sInv、K3=C3=−m·C2−r·sInv·sum2
 *   dx=r·γ·dy+C2·x+K3、dg=r·(xdy−m·db)、db=Σ_hw dy
 * 累加语义（精度硬要求）：组内一切累加必须二分树（家族lngv3折叠同构），禁用顺序长链累加。
 *   VfL1零加法；VfTree8两级8槽halving；Phased hw维为8槽分块旋转折叠（链长hw/8、
 *   深度log2(hw/8)+3）+halving折叠+asc_reduce_add蝴蝶，c维树同构。
 * workspace布局（float元素）：wsDb[NC] | wsDg[NC] | wsC2[NG] | wsK3[NG]。
 */

#ifndef GROUP_NORM_GRAD_SMALL_GROUP_SIMT_H
#define GROUP_NORM_GRAD_SMALL_GROUP_SIMT_H
#pragma once

#include "kernel_operator.h"
#include "c_api/asc_simd.h"
#include "simt_api/asc_simt.h"
#include "group_norm_grad_base.h"
#include "group_norm_grad_ra_reduce_common.h"

namespace GroupNormGrad {
using namespace AscendC;

// 组合1/2 VF线程数（每核；32的整数倍）
constexpr uint32_t SMALL_GROUP_SIMT_THREAD_NUM = 512;
// 组合3/4 stage VF线程数（cooperative_groups上限2048，官方floor_mod样例取1024）
constexpr uint32_t SMALL_GROUP_SIMT_PHASED_THREAD_NUM = 1024;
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

/* !
 * Phased stage1（每核一VF覆盖全段，GM直读直写）：per-(n,g,c)部分和（hw维二分树）→
 * wsDb/wsDg（float raw，段基址并入指针）。x/dy/mean/rstd GM直读（DC缓存，段内连续，
 * warp合并访存）；hw==1特化分支（单元素直取零累加）、hw∈[2,8]快分支
 * （thread-per-position+8槽折叠零shuffle）、hw>8（warp-per-position，lane按hw交错+
 * 8槽分块旋转叶子+asc_reduce_add蝴蝶）。N==1 directWrite：dbeta/dgamma U类型直写输出。
 * ws行=(segStart+bi)*cpg+c：flat (n,g)段与NC行同构（C=G·cpg），段内偏移p=bi*cpg+c。
 */
template <typename T, typename U>
__simt_vf__ __aicore__ LAUNCH_BOUND(SMALL_GROUP_SIMT_PHASED_THREAD_NUM) inline void GroupNormGradSgsVfStage1(
    __gm__ T* xGm, __gm__ T* dyGm, __gm__ U* meanGm, __gm__ U* rstdGm, __gm__ float* pDbGm, __gm__ float* pXdGm,
    __gm__ U* dgammaGm, __gm__ U* dbetaGm, int32_t usedCore, int32_t perCore, int32_t lastCore, int32_t gInN,
    int32_t cpg, int32_t hw, int32_t dgammaReq, int32_t dbetaReq, int32_t directWrite)
{
    const uint64_t blockIdx = static_cast<uint64_t>(AscendC::Simt::GetBlockIdx());
    if (blockIdx >= static_cast<uint64_t>(usedCore)) {
        return; // 非参与核（blockDim按VF与stage C最大核数下发）
    }
    const uint64_t threadIdx = static_cast<uint64_t>(AscendC::Simt::GetThreadIdx());
    const uint64_t threadNum = static_cast<uint64_t>(AscendC::Simt::GetThreadNum());
    const uint32_t laneId = static_cast<uint32_t>(threadIdx % SMALL_GROUP_SIMT_WARP_SIZE);
    const uint32_t warpId = static_cast<uint32_t>(threadIdx / SMALL_GROUP_SIMT_WARP_SIZE);
    const uint32_t warpNum = static_cast<uint32_t>(threadNum / SMALL_GROUP_SIMT_WARP_SIZE);
    const uint64_t segLen = (blockIdx == static_cast<uint64_t>(usedCore) - 1U) ? static_cast<uint64_t>(lastCore) :
                                                                                static_cast<uint64_t>(perCore);
    const uint64_t segStart = blockIdx * static_cast<uint64_t>(perCore);
    const int64_t l = static_cast<int64_t>(cpg) * hw;
    const int64_t posNum = static_cast<int64_t>(segLen) * cpg;
    __gm__ T* xIn = xGm + static_cast<int64_t>(segStart) * l;
    __gm__ T* dyIn = dyGm + static_cast<int64_t>(segStart) * l;
    __gm__ float* pDb = pDbGm + static_cast<int64_t>(segStart) * cpg; // ws行=全局NC下标
    __gm__ float* pXd = pXdGm + static_cast<int64_t>(segStart) * cpg;
    if (hw == 1) {
        // hw==1特化分支：单元素直取，零累加零shuffle（l==cpg，位置p即数据偏移）
        for (int64_t p = static_cast<int64_t>(threadIdx); p < posNum; p += static_cast<int64_t>(threadNum)) {
            const int64_t bi = p / cpg;
            const int32_t c = static_cast<int32_t>(p - bi * cpg);
            const float dv = static_cast<float>(dyIn[p]);
            const float xv = static_cast<float>(xIn[p]);
            pDb[p] = dv;
            pXd[p] = xv * dv;
            if (directWrite != 0) {
                // N==1直写：输出行=gi%G的gamma行（gi=segStart+bi）
                const int64_t goBase = (static_cast<int64_t>(segStart) + bi) % gInN * cpg;
                if (dbetaReq != 0) {
                    dbetaGm[goBase + c] = static_cast<U>(dv);
                }
                if (dgammaReq != 0) {
                    const int64_t gi = static_cast<int64_t>(segStart) + bi;
                    const float m = static_cast<float>(meanGm[gi]);
                    const float r = static_cast<float>(rstdGm[gi]);
                    dgammaGm[goBase + c] = static_cast<U>(r * (xv * dv - m * dv));
                }
            }
        }
    } else if (hw <= 8) {
        // hw∈[2,8]快分支：thread-per-position + 8槽寄存器折叠（零shuffle）
        for (int64_t p = static_cast<int64_t>(threadIdx); p < posNum; p += static_cast<int64_t>(threadNum)) {
            const int64_t bi = p / cpg;
            const int32_t c = static_cast<int32_t>(p - bi * cpg);
            const int64_t off = bi * l + static_cast<int64_t>(c) * hw;
            float vd[8];
            float vp[8];
#pragma unroll
            for (int32_t k = 0; k < 8; k++) {
                if (k < hw) {
                    const float dv = static_cast<float>(dyIn[off + k]);
                    const float xv = static_cast<float>(xIn[off + k]);
                    vd[k] = dv;
                    vp[k] = xv * dv;
                } else {
                    vd[k] = 0.0f;
                    vp[k] = 0.0f;
                }
            }
            SmallGroupHalving8(vd);
            SmallGroupHalving8(vp);
            pDb[p] = vd[0];
            pXd[p] = vp[0];
            if (directWrite != 0) {
                const int64_t goBase = (static_cast<int64_t>(segStart) + bi) % gInN * cpg;
                if (dbetaReq != 0) {
                    dbetaGm[goBase + c] = static_cast<U>(vd[0]);
                }
                if (dgammaReq != 0) {
                    const int64_t gi = static_cast<int64_t>(segStart) + bi;
                    const float m = static_cast<float>(meanGm[gi]);
                    const float r = static_cast<float>(rstdGm[gi]);
                    dgammaGm[goBase + c] = static_cast<U>(r * (vp[0] - m * vd[0]));
                }
            }
        }
    } else {
        // hw>8：warp-per-position，lane按hw交错（8槽分块旋转叶子）+ 蝴蝶。
        // hw<=32快路径：全部元素落k=0槽（h=lane<hw），其余槽恒零——零值halving等价于
        // 直接蝴蝶（x+0.0f===x，-0/+0容差内等价；与hw<=8分支的零填充同构），省8k槽轮转
        // 与零值折叠的空转指令（bc33类cpg==1&hw==27实测VF1主导，约2×指令削减）。
        if (hw <= SMALL_GROUP_SIMT_WARP_SIZE) {
            for (int64_t p = static_cast<int64_t>(warpId); p < posNum; p += static_cast<int64_t>(warpNum)) {
                const int64_t bi = p / cpg;
                const int32_t c = static_cast<int32_t>(p - bi * cpg);
                const int64_t off = bi * l + static_cast<int64_t>(c) * hw;
                const int32_t h = static_cast<int32_t>(laneId);
                float db = 0.0f;
                float xdy = 0.0f;
                if (h < hw) {
                    const float dv = static_cast<float>(dyIn[off + h]);
                    const float xv = static_cast<float>(xIn[off + h]);
                    db = dv;
                    xdy = xv * dv;
                }
                db = asc_reduce_add(db); // hw维warp二分树蝴蝶（全lane同值）
                xdy = asc_reduce_add(xdy);
                if (laneId == 0) { // 每位置单写者
                    pDb[p] = db;
                    pXd[p] = xdy;
                    if (directWrite != 0) {
                        const int64_t goBase = (static_cast<int64_t>(segStart) + bi) % gInN * cpg;
                        if (dbetaReq != 0) {
                            dbetaGm[goBase + c] = static_cast<U>(db);
                        }
                        if (dgammaReq != 0) {
                            const int64_t gi = static_cast<int64_t>(segStart) + bi;
                            const float m = static_cast<float>(meanGm[gi]);
                            const float r = static_cast<float>(rstdGm[gi]);
                            dgammaGm[goBase + c] = static_cast<U>(r * (xdy - m * db));
                        }
                    }
                }
            }
        } else {
            for (int64_t p = static_cast<int64_t>(warpId); p < posNum; p += static_cast<int64_t>(warpNum)) {
                const int64_t bi = p / cpg;
                const int32_t c = static_cast<int32_t>(p - bi * cpg);
                const int64_t off = bi * l + static_cast<int64_t>(c) * hw;
                float vd[8];
                float vp[8];
#pragma unroll
                for (int32_t k = 0; k < 8; k++) {
                    vd[k] = 0.0f;
                    vp[k] = 0.0f;
                }
                for (int32_t blk = 0; blk < hw; blk += SMALL_GROUP_SIMT_WARP_SIZE * 8) {
#pragma unroll
                    for (int32_t k = 0; k < 8; k++) {
                        const int32_t h = blk + k * SMALL_GROUP_SIMT_WARP_SIZE + static_cast<int32_t>(laneId);
                        if (h < hw) {
                            const float dv = static_cast<float>(dyIn[off + h]);
                            const float xv = static_cast<float>(xIn[off + h]);
                            vd[k] += dv;
                            vp[k] += xv * dv;
                        }
                    }
                }
                SmallGroupHalving8(vd);
                SmallGroupHalving8(vp);
                const float db = asc_reduce_add(vd[0]); // hw维warp二分树（全lane同值）
                const float xdy = asc_reduce_add(vp[0]);
                if (laneId == 0) { // 每位置单写者
                    pDb[p] = db;
                    pXd[p] = xdy;
                    if (directWrite != 0) {
                        const int64_t goBase = (static_cast<int64_t>(segStart) + bi) % gInN * cpg;
                        if (dbetaReq != 0) {
                            dbetaGm[goBase + c] = static_cast<U>(db);
                        }
                        if (dgammaReq != 0) {
                            const int64_t gi = static_cast<int64_t>(segStart) + bi;
                            const float m = static_cast<float>(meanGm[gi]);
                            const float r = static_cast<float>(rstdGm[gi]);
                            dgammaGm[goBase + c] = static_cast<U>(r * (xdy - m * db));
                        }
                    }
                }
            }
        }
    }
}

/* !
 * Phased stage2（每核一VF覆盖全段，GM直读直写）：读wsDb/wsDg行+c维树（cpg<=8
 * thread-per-bi+8槽折叠；cpg>8 warp-per-bi+8槽×32轮转叶子+蝴蝶）→ sum1/sum2 →
 * c2/k3直写wsC2/wsK3（dxReq）；同时wsDg原位变换为ds（r·(xdy−m·db)，dsReq，
 * stage4的dgamma输入）。mean/rstd/gamma GM直读（gamma行=(gi%G)·cpg，DC驻留复用）。
 */
template <typename T, typename U>
__simt_vf__ __aicore__ LAUNCH_BOUND(SMALL_GROUP_SIMT_PHASED_THREAD_NUM) inline void GroupNormGradSgsVfStage2(
    __gm__ float* pDbGm, __gm__ float* pXdGm, __gm__ U* meanGm, __gm__ U* rstdGm, __gm__ U* gammaGm,
    __gm__ float* c2Gm, __gm__ float* k3Gm, int32_t usedCore, int32_t perCore, int32_t lastCore, int32_t gInN,
    int32_t cpg, float sInv, int32_t dxReq, int32_t dsReq)
{
    const uint64_t blockIdx = static_cast<uint64_t>(AscendC::Simt::GetBlockIdx());
    if (blockIdx >= static_cast<uint64_t>(usedCore)) {
        return; // 非参与核（blockDim按VF与stage C最大核数下发）
    }
    const uint64_t threadIdx = static_cast<uint64_t>(AscendC::Simt::GetThreadIdx());
    const uint64_t threadNum = static_cast<uint64_t>(AscendC::Simt::GetThreadNum());
    const uint32_t laneId = static_cast<uint32_t>(threadIdx % SMALL_GROUP_SIMT_WARP_SIZE);
    const uint32_t warpId = static_cast<uint32_t>(threadIdx / SMALL_GROUP_SIMT_WARP_SIZE);
    const uint32_t warpNum = static_cast<uint32_t>(threadNum / SMALL_GROUP_SIMT_WARP_SIZE);
    const uint64_t segLen = (blockIdx == static_cast<uint64_t>(usedCore) - 1U) ? static_cast<uint64_t>(lastCore) :
                                                                                static_cast<uint64_t>(perCore);
    const uint64_t segStart = blockIdx * static_cast<uint64_t>(perCore);
    __gm__ float* pDb = pDbGm + static_cast<int64_t>(segStart) * cpg;
    __gm__ float* pXd = pXdGm + static_cast<int64_t>(segStart) * cpg;
    if (cpg <= 8) {
        // 快分支：thread-per-bi + 8槽折叠（零shuffle）
        for (int64_t bi = static_cast<int64_t>(threadIdx); bi < static_cast<int64_t>(segLen);
             bi += static_cast<int64_t>(threadNum)) {
            const int64_t gi = static_cast<int64_t>(segStart) + bi;
            const int64_t goBase = gi % gInN * cpg;
            const int64_t row = bi * cpg;
            const float m = static_cast<float>(meanGm[gi]);
            const float r = static_cast<float>(rstdGm[gi]);
            float p1[8];
            float p2[8];
#pragma unroll
            for (int32_t c = 0; c < 8; c++) {
                if (c < cpg) {
                    const float gv = static_cast<float>(gammaGm[goBase + c]);
                    const float db = pDb[row + c];
                    const float xdy = pXd[row + c];
                    p1[c] = gv * xdy;
                    p2[c] = gv * db;
                    if (dsReq != 0) {
                        pXd[row + c] = r * (xdy - m * db); // 原位变换为ds
                    }
                } else {
                    p1[c] = 0.0f;
                    p2[c] = 0.0f;
                }
            }
            if (dxReq != 0) {
                SmallGroupHalving8(p1);
                SmallGroupHalving8(p2);
                const float sum1 = p1[0];
                const float sum2 = p2[0];
                const float c2 = (m * sum2 - sum1) * (r * r * r) * sInv;
                c2Gm[gi] = c2;
                k3Gm[gi] = -(m * c2 + r * sInv * sum2);
            }
        }
    } else {
        // cpg>8：warp-per-bi + 8槽×32轮转叶子 + 蝴蝶
        for (int64_t bi = static_cast<int64_t>(warpId); bi < static_cast<int64_t>(segLen);
             bi += static_cast<int64_t>(warpNum)) {
            const int64_t gi = static_cast<int64_t>(segStart) + bi;
            const int64_t goBase = gi % gInN * cpg;
            const int64_t row = bi * cpg;
            const float m = static_cast<float>(meanGm[gi]);
            const float r = static_cast<float>(rstdGm[gi]);
            float s1[8];
            float s2[8];
#pragma unroll
            for (int32_t k = 0; k < 8; k++) {
                s1[k] = 0.0f;
                s2[k] = 0.0f;
            }
            for (int32_t blk = 0; blk < cpg; blk += SMALL_GROUP_SIMT_WARP_SIZE * 8) {
#pragma unroll
                for (int32_t k = 0; k < 8; k++) {
                    const int32_t c = blk + k * SMALL_GROUP_SIMT_WARP_SIZE + static_cast<int32_t>(laneId);
                    if (c < cpg) {
                        const float gv = static_cast<float>(gammaGm[goBase + c]);
                        const float db = pDb[row + c];
                        const float xdy = pXd[row + c];
                        if (dxReq != 0) {
                            s1[k] += gv * xdy;
                            s2[k] += gv * db;
                        }
                        if (dsReq != 0) {
                            pXd[row + c] = r * (xdy - m * db); // 原位变换ds（lane各管自己元素）
                        }
                    }
                }
            }
            if (dxReq != 0) {
                SmallGroupHalving8(s1);
                SmallGroupHalving8(s2);
                const float sum1 = asc_reduce_add(s1[0]);
                const float sum2 = asc_reduce_add(s2[0]);
                if (laneId == 0) {
                    const float c2 = (m * sum2 - sum1) * (r * r * r) * sInv;
                    c2Gm[gi] = c2;
                    k3Gm[gi] = -(m * c2 + r * sInv * sum2);
                }
            }
        }
    }
}

/* !
 * Phased stage3（每核一VF覆盖全段，GM直读直写）：dx = rg·dy + c2·x + k3。
 * 三分支映射（逐元素算术/fma序均一致，bit级不变；按形态最小化warp指令数：
 * 逐元素7次访存指令的flat形态实测为LSU瓶颈）：
 *   ① segLen<warpNum（少组大l，N==1类）：hw>=32→pc-flat h-lane（(bi,c)对按warp
 *     平铺，全warp并行；单warp串行化实测数倍劣化）；hw<32→flat全段平铺
 *     （pc-flat解码无法摊销到<32元素，hw==1实测劣化2倍+）；
 *   ② hw>=32或cpg<32：warp-per-group h-lane（c外层，rg每c一次广播装载，h按lane平铺），
 *     每元素~3/32条指令；
 *   ③ hw<32且cpg>=32：warp-per-group c-lane（c按32分块lane各管一个c，h内层顺序），
 *     每元素~3/32条指令（h-lane此形态下每c仅hw个lane活跃，指令数4/hw暴涨）。
 */
template <typename T, typename U>
__simt_vf__ __aicore__ LAUNCH_BOUND(SMALL_GROUP_SIMT_PHASED_THREAD_NUM) inline void GroupNormGradSgsVfStage3(
    __gm__ T* xGm, __gm__ T* dyGm, __gm__ T* dxGm, __gm__ U* rstdGm, __gm__ U* gammaGm, __gm__ float* c2Gm,
    __gm__ float* k3Gm, int32_t usedCore, int32_t perCore, int32_t lastCore, int32_t gInN, int32_t cpg, int32_t hw)
{
    const uint64_t blockIdx = static_cast<uint64_t>(AscendC::Simt::GetBlockIdx());
    if (blockIdx >= static_cast<uint64_t>(usedCore)) {
        return; // 非参与核（blockDim按VF与stage C最大核数下发）
    }
    const uint64_t threadIdx = static_cast<uint64_t>(AscendC::Simt::GetThreadIdx());
    const uint64_t threadNum = static_cast<uint64_t>(AscendC::Simt::GetThreadNum());
    const uint32_t laneId = static_cast<uint32_t>(threadIdx % SMALL_GROUP_SIMT_WARP_SIZE);
    const uint32_t warpId = static_cast<uint32_t>(threadIdx / SMALL_GROUP_SIMT_WARP_SIZE);
    const uint32_t warpNum = static_cast<uint32_t>(threadNum / SMALL_GROUP_SIMT_WARP_SIZE);
    const uint64_t segLen = (blockIdx == static_cast<uint64_t>(usedCore) - 1U) ? static_cast<uint64_t>(lastCore) :
                                                                                static_cast<uint64_t>(perCore);
    const uint64_t segStart = blockIdx * static_cast<uint64_t>(perCore);
    const int64_t l = static_cast<int64_t>(cpg) * hw;
    __gm__ T* xIn = xGm + static_cast<int64_t>(segStart) * l;
    __gm__ T* dyIn = dyGm + static_cast<int64_t>(segStart) * l;
    __gm__ T* dxOut = dxGm + static_cast<int64_t>(segStart) * l;
    const bool fewWarps = static_cast<int64_t>(segLen) < static_cast<int64_t>(warpNum);
    if (fewWarps && hw >= SMALL_GROUP_SIMT_WARP_SIZE) {
        // ①a 少组大l且hw>=32（N==1类）：pc-flat h-lane——(bi,c)对按warp平铺
        //    （全warp并行，单组标量/rg每(bi,c)一次，解码除法摊销到>=32元素）；
        //    单warp串行化实测数倍劣化（segLen=1时单warp h-lane 100us级）
        const int64_t pcNum = static_cast<int64_t>(segLen) * cpg;
        for (int64_t pc = static_cast<int64_t>(warpId); pc < pcNum; pc += static_cast<int64_t>(warpNum)) {
            const int64_t bi = pc / cpg;
            const int32_t c = static_cast<int32_t>(pc - bi * cpg);
            const int64_t gi = static_cast<int64_t>(segStart) + bi;
            const int64_t gBase = gi % gInN * cpg;
            const float r = static_cast<float>(rstdGm[gi]);
            const float c2 = c2Gm[gi];
            const float k3 = k3Gm[gi];
            const float rg = r * static_cast<float>(gammaGm[gBase + c]);
            const int64_t cb = bi * l + static_cast<int64_t>(c) * hw;
            for (int32_t h = static_cast<int32_t>(laneId); h < hw; h += SMALL_GROUP_SIMT_WARP_SIZE) {
                const int64_t idx = cb + h;
                // 与g_full_load家族FMA结构逐序一致：((x*C2 + dy*(γ*r)) + K3)
                dxOut[idx] = static_cast<T>(rg * static_cast<float>(dyIn[idx]) +
                                           c2 * static_cast<float>(xIn[idx]) + k3);
            }
        }
        return;
    }
    if (fewWarps) {
        // ①b 少组且hw<32：flat全段平铺（hw<32时pc-flat每(bi,c)仅hw个元素，
        // 解码除法/标量装载无法摊销，实测hw==1劣化2倍+）
        const int64_t bl = static_cast<int64_t>(segLen) * l;
        for (int64_t e = static_cast<int64_t>(threadIdx); e < bl; e += static_cast<int64_t>(threadNum)) {
            const int64_t bi = e / l;
            const int64_t j = e - bi * l;
            const int32_t c = static_cast<int32_t>(j / hw);
            const int64_t gi = static_cast<int64_t>(segStart) + bi;
            const float rg = static_cast<float>(rstdGm[gi]) *
                             static_cast<float>(gammaGm[gi % gInN * cpg + c]);
            const float dv = static_cast<float>(dyIn[e]);
            const float xv = static_cast<float>(xIn[e]);
            dxOut[e] = static_cast<T>(rg * dv + c2Gm[gi] * xv + k3Gm[gi]);
        }
        return;
    }
    for (int64_t bi = static_cast<int64_t>(warpId); bi < static_cast<int64_t>(segLen);
         bi += static_cast<int64_t>(warpNum)) {
        const int64_t gi = static_cast<int64_t>(segStart) + bi;
        const int64_t gBase = gi % gInN * cpg;
        const float r = static_cast<float>(rstdGm[gi]); // 每组一次
        const float c2 = c2Gm[gi];
        const float k3 = k3Gm[gi];
        const int64_t base = bi * l;
        if (hw >= SMALL_GROUP_SIMT_WARP_SIZE || cpg < SMALL_GROUP_SIMT_WARP_SIZE) {
            // ② h-lane：c外层（rg每c广播装载），h按lane平铺（hw>=32全lane满载；
            //    cpg<32时c-lane仅cpg个lane活跃反而指令数4/hw暴涨，h-lane更优）
            for (int32_t c = 0; c < cpg; c++) {
                const float rg = r * static_cast<float>(gammaGm[gBase + c]);
                const int64_t cb = base + static_cast<int64_t>(c) * hw;
                for (int32_t h = static_cast<int32_t>(laneId); h < hw; h += SMALL_GROUP_SIMT_WARP_SIZE) {
                    const int64_t idx = cb + h;
                    // 与g_full_load家族FMA结构逐序一致：((x*C2 + dy*(γ*r)) + K3)
                    dxOut[idx] = static_cast<T>(rg * static_cast<float>(dyIn[idx]) +
                                               c2 * static_cast<float>(xIn[idx]) + k3);
                }
            }
        } else {
            // ③ c-lane（hw<32且cpg>=32）：c按32分块lane各管一个c，h内层顺序
            //    （每warp指令覆盖32个元素；h-lane此形态下每c仅hw个lane活跃，
            //    指令数4/hw×cpg暴涨，如cpg=256&hw=1为4/元素 vs 此处0.125/元素）
            for (int32_t cBlk = 0; cBlk < cpg; cBlk += SMALL_GROUP_SIMT_WARP_SIZE) {
                const int32_t c = cBlk + static_cast<int32_t>(laneId);
                if (c < cpg) {
                    const float rg = r * static_cast<float>(gammaGm[gBase + c]);
                    const int64_t cb = base + static_cast<int64_t>(c) * hw;
                    for (int32_t h = 0; h < hw; h++) {
                        const int64_t idx = cb + h;
                        dxOut[idx] = static_cast<T>(rg * static_cast<float>(dyIn[idx]) +
                                                   c2 * static_cast<float>(xIn[idx]) + k3);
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
    // 组合3/4：stage-major三VF流水（全GM直读直写）+ stage间SyncAll（全核3次）
    __aicore__ inline void RunPhased(int32_t cpg, int32_t hw, int32_t dxReq, int32_t dgammaReq, int32_t dbetaReq,
                                     int32_t directWrite, float sInv);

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
    // base pool持有SIMD侧UB区域（已扣SIMT DataCache预留），供stage C的ra_reduce挂载；
    // 组合1/2/3/4的VF全GM直访存，Phased路径不再占用TPipe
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
    // workspace布局（float元素）：wsDb[NC] | wsDg[NC] | wsC2[NG] | wsK3[NG]
    __gm__ float* wsBase = (__gm__ float*)workspaceAddr_;
    wsDbPtr = wsBase;
    wsDgPtr = wsBase + NxC;
    // stage C的GlobalTensor口径（ra_reduce输入[N][C] fp32、输出[C] U类型）
    dbWorkspaceGM.SetGlobalBuffer(wsDbPtr, NxC);
    dgWorkspaceGM.SetGlobalBuffer(wsDgPtr, NxC);
    dgammaOutTensorGM.SetGlobalBuffer((__gm__ U*)dgamma, C);
    dbetaOutTensorGM.SetGlobalBuffer((__gm__ U*)dbeta, C);
}

/* !
 * 组合3/4 host编排（stage-major三VF流水，全GM直读直写，stage间SyncAll全核共3次）：
 *   VF1（段内per-(n,g,c)部分和直写wsDb/wsDg）→ SyncAll（partials全核落地）→
 *   VF2（c2/k3直写wsC2/wsK3 + wsDg原位变换ds）→ SyncAll（c2/k3/ds落地）→
 *   VF3（dx=rg·dy+c2·x+k3直写GM）→ Process收尾SyncAll（=stage4前置屏障）→ stage C。
 *   非参与核与跳需求核仅跳过VF调用，三道SyncAll全核一致执行（防死锁）；
 *   requires/directWrite为op级全核一致量，早退路径全核同判。
 * 排水与可见性依据：SyncAll为async VF唯一可靠栅栏（实测）；VF GM直写→SyncAll→
 * 跨核MTE读链路已被组合1/2（wsDb/wsDg直写+stage C）全量精度实测证明；
 * 同核stage2读stage1落ws值经SyncAll后DC一致。
 */
template <typename T, typename U>
__aicore__ inline void GroupNormGradSmallGroupSimt<T, U>::RunPhased(int32_t cpg, int32_t hw, int32_t dxReq,
                                                                    int32_t dgammaReq, int32_t dbetaReq,
                                                                    int32_t directWrite, float sInv)
{
    const uint64_t blockIdx = static_cast<uint64_t>(GetBlockIdx());
    const bool participating = blockIdx < static_cast<uint64_t>(vfUsedCoreNum);
    // stage间中继区（float元素）：wsC2[NG] | wsK3[NG]（位于wsDb/wsDg之后）
    __gm__ float* c2Gm = wsDbPtr + 2 * NxC;
    __gm__ float* k3Gm = c2Gm + baseNG_;
    const int32_t dsReq = (directWrite == 0 && dgammaReq != 0) ? 1 : 0;

    // ---------- stage1：per-(n,g,c)部分和（GM直读x/dy/mean/rstd，直写wsDb/wsDg raw） ----------
    if (participating) {
        Simt::VF_CALL<GroupNormGradSgsVfStage1<T, U>>(
            Simt::Dim3(SMALL_GROUP_SIMT_PHASED_THREAD_NUM), xPtr, dyPtr, meanPtr, rstdPtr, wsDbPtr, wsDgPtr,
            dgammaPtr, dbetaPtr, vfUsedCoreNum, vfGroupsPerCore, vfLastCoreGroups, gInN_, cpg, hw, dgammaReq,
            dbetaReq, directWrite);
    }
    SyncAll(); // stage1完成排水（partials全核落地，stage2可读）
    // ---------- stage2：组内c维树 → c2/k3（直写wsC2/wsK3）+ wsDg原位变换ds ----------
    if (participating && (dxReq != 0 || dsReq != 0)) {
        Simt::VF_CALL<GroupNormGradSgsVfStage2<T, U>>(
            Simt::Dim3(SMALL_GROUP_SIMT_PHASED_THREAD_NUM), wsDbPtr, wsDgPtr, meanPtr, rstdPtr, gammaPtr, c2Gm,
            k3Gm, vfUsedCoreNum, vfGroupsPerCore, vfLastCoreGroups, gInN_, cpg, sInv, dxReq, dsReq);
    }
    SyncAll(); // stage2完成排水（c2/k3/ds落地，stage3与stage C可读）
    // ---------- stage3：dx = rg·dy + c2·x + k3（全GM直读直写，rg即时算） ----------
    if (participating && dxReq != 0) {
        Simt::VF_CALL<GroupNormGradSgsVfStage3<T, U>>(
            Simt::Dim3(SMALL_GROUP_SIMT_PHASED_THREAD_NUM), xPtr, dyPtr, dxPtr, rstdPtr, gammaPtr, c2Gm, k3Gm,
            vfUsedCoreNum, vfGroupsPerCore, vfLastCoreGroups, gInN_, cpg, hw);
    }
    // 第三道SyncAll在Process收尾（stage4前置屏障，与组合1/2共用）
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradSmallGroupSimt<T, U>::Process()
{
    if (!dxIsRequire && !dgammaIsRequire && !dbetaIsRequire) {
        return; // requires全false（各核一致分支，无同步问题）
    }

    // ---------- VF：四组合分发（组内一切累加均二分树，家族lngv3折叠同构） ----------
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
        // 组合1：线程逐组快路径（全程零加法，数学精确）
        Simt::VF_CALL<GroupNormGradSmallGroupSimtVfL1<T, U>>(
            Simt::Dim3(SMALL_GROUP_SIMT_THREAD_NUM), dyPtr, xPtr, meanPtr, rstdPtr, gammaPtr, dxPtr, wsDbPtr, wsDgPtr,
            dgammaPtr, dbetaPtr, vfUsedCoreNum, vfGroupsPerCore, vfLastCoreGroups, gInN_, cpg, hw, dxReq, dgammaReq,
            dbetaReq, directWrite, sInv);
    } else if (cpg <= 8 && hw <= 8) {
        // 组合2：cpg<=8且hw<=8（两轴各自判定），线程逐组+寄存器两级8槽折叠（不落UB）
        Simt::VF_CALL<GroupNormGradSmallGroupSimtVfTree8<T, U>>(
            Simt::Dim3(SMALL_GROUP_SIMT_THREAD_NUM), dyPtr, xPtr, meanPtr, rstdPtr, gammaPtr, dxPtr, wsDbPtr, wsDgPtr,
            dgammaPtr, dbetaPtr, vfUsedCoreNum, vfGroupsPerCore, vfLastCoreGroups, gInN_, cpg, hw, dxReq, dgammaReq,
            dbetaReq, directWrite, sInv);
    } else {
        // 组合3/4：stage-major三VF流水（全GM直读直写，stage间SyncAll全核共3次）
        RunPhased(cpg, hw, dxReq, dgammaReq, dbetaReq, directWrite, sInv);
    }

    // ---------- stage4/stage C：NC reduce成C（dgamma/dbeta，复用ra_reduce_common） ----------
    if (directWrite != 0 || (!dgammaIsRequire && !dbetaIsRequire)) {
        return;
    }
    // 前置屏障：VF写入的工作区需全核落地后才能被stage C的MTE搬入读取（亦即流水末道SyncAll）；
    // SyncAll需全核参与（requires为op级一致量，各核同判走到此处）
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
