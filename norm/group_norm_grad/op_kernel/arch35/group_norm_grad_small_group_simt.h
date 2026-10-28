/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file group_norm_grad_small_group_simt.h
 * \brief smallGroupSimt模板kernel（小CPG×小HW域SIMT逐组，tilingKey 631~635）
 * 该域（CPerG<=2VL && HxW<=2VL && L<=128 && NG<=2M）组内元素极少而组数巨大，SIMD模板
 * （gfullload逐组/bigNG逐行逐块）均退化为固定开销×NG；本模板改用SIMT"一线程一组"范式：
 * 一个SIMT线程串行处理一个(n,g)组的全部工作（db/xdy部分和、组标量C2/K3、dx、
 * dgamma/dbeta部分量），GM直接标量访问（相邻线程的组在内存连续，warp内天然合并访存），
 * 无queue往返/事件同步/对齐padding/原子，天然确定。stage C复用ra_reduce_common
 * （SIMD）做dgamma/dbeta的N轴reduce。
 * 数值公式与g_full_load/bigNG家族逐序对齐：
 *   sum1=Σ_c γ[c]·Σ_hw x·dy、sum2=Σ_c γ[c]·Σ_hw dy（raw x形式，均值项在C2/C3内校正）
 *   C2=(m·sum2−sum1)·r³·sInv、K3=C3=−m·C2−r·sInv·sum2
 *   dx=r·γ·dy+C2·x+K3、dg=r·(xdy−m·db)、db=Σ_hw dy
 * 累加语义（精度硬要求）：组内一切累加必须二分树（家族lngv3折叠同构），禁用顺序长链累加。
 *   L==1（cpg==1&&hw==1）：VfL1线程逐组快路径，全程零次加法（db=dy/sum1=γ*xdy均单元素
 *   单乘），数学精确无累加；warp内32 lane处理相邻32组保持最退化域的吞吐。
 *   L∈[2,48]：VfTree warp一组——per-c部分和按hw维warp二分树（asc_reduce_add），
 *   组级γ加权和按全组flat二分树；叶子<=2元素/lane，总树深~6，确定序。
 * dx二次读x/dy由SIMT DataCache承接（单组工作集L*2*sizeof(T)<=384B）。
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

// SIMT VF线程数（每核；32的整数倍，foreach/scatter系列同款取值）
constexpr uint32_t SMALL_GROUP_SIMT_THREAD_NUM = 512;

/* !
 * SIMT VF：线程逐组（模式二核内分块——每核认领连续group段，段内线程blockDim步进）。
 * 每组g（flat NG下标；mean/rstd/gamma/数据基址均可由g直接索引，无需算n）：
 *   数据基址=g*L（L=CPerG*HW，[NG,L]即[N,C,HW]展平）、NC行基址=g*CPerG（=[NC]下标）、
 *   gamma基址=(g%G)*CPerG
 * requires开关全组合支持：!dx时跳过sum1/sum2与dx段；!dgamma/!dbeta时跳过对应部分量写。
 * N==1直写：dgamma/dbeta无N轴reduce需求（每channel单写者），VF直接写输出GM并跳过
 * 工作区与stage C（对齐g_full_load的N<=1直写语义，消除微case的同步与reduce开销）。
 *
 * 累加语义（精度要求）：组内一切累加必须为二分树结构（家族lngv3折叠同构），禁用长链顺序累加。
 * 本VF为L==1专用快路径（cpg==1&&hw==1）：db=dy、xdy=x*dy、sum1=γ*xdy均为单元素单乘，
 * 全程零次加法，数学精确，无累加即无顺序累加问题；warp内32 lane各自处理相邻组，
 * 保持该最退化域（bc01/28等62~75×收益来源）的线程逐组映射。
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
 * SIMT VF（线程内二分树版）：线程一组，L=CPerG*HW∈[2,8]场景（warp树对<=8元素
 * 固定开销不划算：32-lane 5层shuffle vs 此处寄存器内3层折叠）。
 * 组内一切累加均为二分树：
 * - per-c部分和：hw==1单元素无累加（精确）；hw>=2每channel 8槽halving树（hw<=8，
 *   缺位0填充，0参与折叠不影响和）
 * - 组级γ加权和：flat 8槽halving树（c=k/hw运行时除法，k编译期）
 * - dx：flat运行时循环纯逐元素，无累加
 * 映射保持线程逐组（warp内32 lane处理相邻32组），与VfL1一致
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
    const int32_t l = cpg * hw; // ∈[2,8]
    for (uint64_t g = segStart + threadIdx; g < segEnd; g += threadNum) {
        const int64_t gi = static_cast<int64_t>(g);
        const int64_t dataBase = gi * l;
        const int64_t ncRow = gi * static_cast<int64_t>(cpg);
        const int64_t gammaBase = (gi % static_cast<int64_t>(gInN)) * static_cast<int64_t>(cpg);
        const float m = static_cast<float>(meanGm[gi]);
        const float r = static_cast<float>(rstdGm[gi]);
        // ===== per-c部分量（hw维二分树/单元素直取），写部分量或N==1直写 =====
        for (int32_t c = 0; c < cpg; c++) {
            const int64_t off = dataBase + static_cast<int64_t>(c) * static_cast<int64_t>(hw);
            float db;
            float xdy;
            if (hw == 1) {
                const float dv = static_cast<float>(dyGm[off]); // 单元素：无累加，精确
                const float xv = static_cast<float>(xGm[off]);
                db = dv;
                xdy = xv * dv;
            } else {
                float vd[8];
                float vp[8];
#pragma unroll
                for (int32_t k = 0; k < 8; k++) {
                    if (k < hw) { // warp内一致（hw为全组统一shape量）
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
                db = vd[0];
                xdy = vp[0];
            }
            if (directWrite != 0) {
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
        // ===== 组级γ加权和（flat 8槽二分树）→ C2/K3 → dx =====
        if (dxIsRequire != 0) {
            float s1[8];
            float s2[8];
#pragma unroll
            for (int32_t k = 0; k < 8; k++) {
                if (k < l) {
                    const int32_t c = k / hw;
                    const float gv = static_cast<float>(gammaGm[gammaBase + c]);
                    const float dv = static_cast<float>(dyGm[dataBase + k]);
                    const float xv = static_cast<float>(xGm[dataBase + k]);
                    s1[k] = gv * (xv * dv);
                    s2[k] = gv * dv;
                } else {
                    s1[k] = 0.0f;
                    s2[k] = 0.0f;
                }
            }
            SmallGroupHalving8(s1); // 组级flat二分折叠
            SmallGroupHalving8(s2);
            const float sum1 = s1[0];
            const float sum2 = s2[0];
            const float c2 = (m * sum2 - sum1) * (r * r * r) * sInv;
            const float k3 = -(m * c2 + r * sInv * sum2);
            for (int32_t j = 0; j < l; j++) { // dx纯逐元素，无累加
                const int32_t c = j / hw;
                const float rg = r * static_cast<float>(gammaGm[gammaBase + c]);
                const float dv = static_cast<float>(dyGm[dataBase + j]);
                const float xv = static_cast<float>(xGm[dataBase + j]);
                dxGm[dataBase + j] = static_cast<T>(rg * dv + c2 * xv + k3);
            }
        }
    }
}

/* !
 * SIMT VF（二分累加版）：warp一组，L=CPerG*HW∈[2,48]场景。组内一切累加均为二分树：
 * - Pass A（per-c部分和db_c/xdy_c，写入wsDb/wsDg或N==1直写输出）：
 *   hw==1时单元素无累加（精确），lane按channel分摊直取；
 *   hw>=2时每channel一轮：lane按hw维strided分摊（L<=48保证<=2元素/lane，1次加为树叶子），
 *   asc_reduce_add对hw维做warp二分树（5步shuffle，全lane取到同值）。
 * - Pass B（组级γ加权和sum1/sum2，喂C2/K3）：lane按组内flat元素strided分摊
 *   （<=2元素/lane），asc_reduce_add对全组做warp二分树。
 * - Pass C（dx）：flat元素strided，纯逐元素FMA无累加，单写者。
 * 树结构：叶子(<=2元素/lane) + warp内5层二分，总深度~6，与家族折叠同构且确定序；
 * 二级结构（hw树后组flat树）即lngv3式per-c行树+Cpg方向树的嵌套形态。
 * warp映射：每warp认领一组（组内跨核段内warp步进），保证每元素单读单写、全合并访存。
 */
template <typename T, typename U>
__simt_vf__ __aicore__ LAUNCH_BOUND(SMALL_GROUP_SIMT_THREAD_NUM) inline void GroupNormGradSmallGroupSimtVfTree(
    __gm__ T* dyGm, __gm__ T* xGm, __gm__ U* meanGm, __gm__ U* rstdGm, __gm__ U* gammaGm, __gm__ T* dxGm,
    __gm__ float* wsDbGm, __gm__ float* wsDgGm, __gm__ U* dgammaGm, __gm__ U* dbetaGm, int32_t usedCore,
    int32_t perCore, int32_t lastCore, int32_t gInN, int32_t cpg, int32_t hw, int32_t dxIsRequire,
    int32_t dgammaIsRequire, int32_t dbetaIsRequire, int32_t directWrite, float sInv)
{
    constexpr uint32_t SMALL_GROUP_WARP_SIZE = 32;
    const uint64_t blockIdx = static_cast<uint64_t>(AscendC::Simt::GetBlockIdx());
    if (blockIdx >= static_cast<uint64_t>(usedCore)) {
        return; // 非参与核（blockDim按VF与stage C最大核数下发）
    }
    const uint64_t threadIdx = static_cast<uint64_t>(AscendC::Simt::GetThreadIdx());
    const uint64_t threadNum = static_cast<uint64_t>(AscendC::Simt::GetThreadNum());
    const uint32_t laneId = static_cast<uint32_t>(threadIdx % SMALL_GROUP_WARP_SIZE);
    const uint32_t warpId = static_cast<uint32_t>(threadIdx / SMALL_GROUP_WARP_SIZE);
    const uint32_t warpNum = static_cast<uint32_t>(threadNum / SMALL_GROUP_WARP_SIZE);
    const uint64_t segLen = (blockIdx == static_cast<uint64_t>(usedCore) - 1U) ? static_cast<uint64_t>(lastCore) :
                                                                                 static_cast<uint64_t>(perCore);
    const uint64_t segStart = blockIdx * static_cast<uint64_t>(perCore);
    const uint64_t segEnd = segStart + segLen;
    const int32_t l = cpg * hw;
    for (uint64_t g = segStart + warpId; g < segEnd; g += warpNum) {
        const int64_t gi = static_cast<int64_t>(g);
        const int64_t dataBase = gi * l;                      // x/dy/dx组内数据基址（T元素）
        const int64_t ncRow = gi * static_cast<int64_t>(cpg); // wsDb/wsDg行基址（=NC下标）
        const int64_t gammaBase = (gi % static_cast<int64_t>(gInN)) * static_cast<int64_t>(cpg);
        const float m = static_cast<float>(meanGm[gi]);
        const float r = static_cast<float>(rstdGm[gi]);
        // ===== Pass A：per-c部分和（hw维二分树/单元素直取），写部分量或N==1直写 =====
        if (hw == 1) {
            for (int32_t c = static_cast<int32_t>(laneId); c < cpg; c += static_cast<int32_t>(SMALL_GROUP_WARP_SIZE)) {
                const int64_t idx = dataBase + c;
                const float dv = static_cast<float>(dyGm[idx]);
                const float xv = static_cast<float>(xGm[idx]);
                const float db = dv; // 单元素：无累加，精确
                const float xdy = xv * dv;
                if (directWrite != 0) {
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
        } else {
            for (int32_t c = 0; c < cpg; c++) {
                const int64_t off = dataBase + static_cast<int64_t>(c) * static_cast<int64_t>(hw);
                float ldb = 0.0f;
                float lxdy = 0.0f;
                for (int32_t h = static_cast<int32_t>(laneId); h < hw;
                     h += static_cast<int32_t>(SMALL_GROUP_WARP_SIZE)) { // L<=48：<=2元素/lane
                    const float dv = static_cast<float>(dyGm[off + h]);
                    const float xv = static_cast<float>(xGm[off + h]);
                    ldb += dv;
                    lxdy += xv * dv;
                }
                const float db = asc_reduce_add(ldb); // hw维warp二分树（全lane同值）
                const float xdy = asc_reduce_add(lxdy);
                if (laneId == 0) { // 每channel单写者
                    if (directWrite != 0) {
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
            }
        }
        // ===== Pass B：组级γ加权和sum1/sum2（全组flat二分树）→ C2/K3 =====
        if (dxIsRequire != 0) {
            float ls1 = 0.0f;
            float ls2 = 0.0f;
            for (int32_t j = static_cast<int32_t>(laneId); j < l;
                 j += static_cast<int32_t>(SMALL_GROUP_WARP_SIZE)) { // <=2元素/lane，树叶子
                const int32_t c = j / hw;
                const float gv = static_cast<float>(gammaGm[gammaBase + c]);
                const float dv = static_cast<float>(dyGm[dataBase + j]);
                const float xv = static_cast<float>(xGm[dataBase + j]);
                ls1 += gv * (xv * dv);
                ls2 += gv * dv;
            }
            const float sum1 = asc_reduce_add(ls1); // 全组二分树（全lane同值）
            const float sum2 = asc_reduce_add(ls2);
            const float c2 = (m * sum2 - sum1) * (r * r * r) * sInv;
            const float k3 = -(m * c2 + r * sInv * sum2);
            // ===== Pass C：dx逐元素（无累加，单写者） =====
            for (int32_t j = static_cast<int32_t>(laneId); j < l; j += static_cast<int32_t>(SMALL_GROUP_WARP_SIZE)) {
                const int32_t c = j / hw;
                const float rg = r * static_cast<float>(gammaGm[gammaBase + c]);
                const float dv = static_cast<float>(dyGm[dataBase + j]);
                const float xv = static_cast<float>(xGm[dataBase + j]);
                dxGm[dataBase + j] = static_cast<T>(rg * dv + c2 * xv + k3);
            }
        }
    }
}

template <typename T, typename U>
class GroupNormGradSmallGroupSimt : public GroupNormGradBase {
public:
    __aicore__ inline GroupNormGradSmallGroupSimt() : GroupNormGradBase(){};
    __aicore__ inline ~GroupNormGradSmallGroupSimt(){};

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
                                                               GM_ADDR gamma, GM_ADDR dx, GM_ADDR dgamma, GM_ADDR dbeta,
                                                               GM_ADDR workspace, GM_ADDR tilingData, TPipe* pipeIn)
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

    // ---------- VF：SIMT线程逐组（部分和/C2/K3/dx/dgamma·dbeta部分量一次完成） ----------
    GET_TILING_DATA_MEMBER(GroupNormGradSmallGroupSimtTilingData, simtBase, baseTd, tilingDataAddr_);
    const int32_t cpg = baseTd.CPerG;
    const int32_t hw = static_cast<int32_t>(baseTd.HW);
    const float sInv = 1.0f / static_cast<float>(cpg * hw);
    const int32_t dxReq = dxIsRequire ? 1 : 0;
    const int32_t dgammaReq = dgammaIsRequire ? 1 : 0;
    const int32_t dbetaReq = dbetaIsRequire ? 1 : 0;
    // N==1时dgamma/dbeta直写输出（每channel单写者），工作区与stage C整体跳过
    const int32_t directWrite = (baseTd.N == 1 && (dgammaIsRequire || dbetaIsRequire)) ? 1 : 0;
    // 累加语义三路分发（组内一切累加均二分树，家族lngv3折叠同构）：
    //   L==1：线程逐组快路径（全程零加法，数学精确）
    //   L∈[2,8]：线程逐组+寄存器内8槽halving折叠树（warp树对<=8元素固定开销不划算）
    //   L∈[9,48]：warp一组+asc_reduce_add树（per-c hw维树+组级flat树；合并访存最优）
    if (cpg == 1 && hw == 1) {
        Simt::VF_CALL<GroupNormGradSmallGroupSimtVfL1<T, U>>(
            Simt::Dim3(SMALL_GROUP_SIMT_THREAD_NUM), dyPtr, xPtr, meanPtr, rstdPtr, gammaPtr, dxPtr, wsDbPtr, wsDgPtr,
            dgammaPtr, dbetaPtr, vfUsedCoreNum, vfGroupsPerCore, vfLastCoreGroups, static_cast<int32_t>(baseTd.G), cpg,
            hw, dxReq, dgammaReq, dbetaReq, directWrite, sInv);
    } else if (cpg * hw <= 8) {
        Simt::VF_CALL<GroupNormGradSmallGroupSimtVfTree8<T, U>>(
            Simt::Dim3(SMALL_GROUP_SIMT_THREAD_NUM), dyPtr, xPtr, meanPtr, rstdPtr, gammaPtr, dxPtr, wsDbPtr, wsDgPtr,
            dgammaPtr, dbetaPtr, vfUsedCoreNum, vfGroupsPerCore, vfLastCoreGroups, static_cast<int32_t>(baseTd.G), cpg,
            hw, dxReq, dgammaReq, dbetaReq, directWrite, sInv);
    } else {
        Simt::VF_CALL<GroupNormGradSmallGroupSimtVfTree<T, U>>(
            Simt::Dim3(SMALL_GROUP_SIMT_THREAD_NUM), dyPtr, xPtr, meanPtr, rstdPtr, gammaPtr, dxPtr, wsDbPtr, wsDgPtr,
            dgammaPtr, dbetaPtr, vfUsedCoreNum, vfGroupsPerCore, vfLastCoreGroups, static_cast<int32_t>(baseTd.G), cpg,
            hw, dxReq, dgammaReq, dbetaReq, directWrite, sInv);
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
