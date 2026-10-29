/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file group_norm_grad_small_group_simt.h
 * \brief smallGroupSimt模板kernel（四组合架构，tilingKey 631~635）：
 *   组合1 cpg==1&&hw==1：VfL1线程逐组快路径（全程零次加法，数学精确）
 *   组合2 cpg<=8且hw<=8（两轴各自<=8，非乘积）：VfTree8线程逐组+寄存器两级8槽halving折叠
 *     （不落UB；此门限下L<=64为性质而非判据）
 *   组合3/4 cpg<=256&&hw<=256：VfPhased单VF三相位（__ubuf__中继+asc_syncthreads，
 *     按批组织：stage1位置平铺算db/xdy部分和→UB；stage2组内c维树得c2/k3→UB；
 *     stage3 flat算dx）——门限外回落bigNG/mix
 * 数值公式与g_full_load/bigNG家族逐序对齐：
 *   sum1=Σ_c γ[c]·Σ_hw x·dy、sum2=Σ_c γ[c]·Σ_hw dy（raw x形式，均值项在C2/C3内校正）
 *   C2=(m·sum2−sum1)·r³·sInv、K3=C3=−m·C2−r·sInv·sum2
 *   dx=r·γ·dy+C2·x+K3、dg=r·(xdy−m·db)、db=Σ_hw dy
 * 累加语义（精度硬要求）：组内一切累加必须二分树（家族lngv3折叠同构），禁用顺序长链累加。
 *   VfL1零加法；VfTree8两级8槽halving（per-c hw维树+c维树）；
 *   VfPhased叶子为8槽分块旋转折叠（链长hw/8、深度log2(hw/8)+3），组内c维树同构。
 * stage C复用ra_reduce_common（SIMD）做dgamma/dbeta的N轴reduce；
 * N==1时directWrite直写输出跳过工作区与stage C。
 * __ubuf__静态共享区与stage C的TPipe池分时复用（VF段用完→SyncAll→stage C启用）；
 * VfPhased每批2次asc_syncthreads（块级统一分支，无分歧风险）。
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

// 组合1/2 VF线程数（每核；32的整数倍；VfL1/VfTree8沿用512）
constexpr uint32_t SMALL_GROUP_SIMT_THREAD_NUM = 512;
// 组合3/4 Phased VF线程数（cooperative_groups上限2048，官方floor_mod样例取1024）
constexpr uint32_t SMALL_GROUP_SIMT_PHASED_THREAD_NUM = 1024;
// Phased批容量：位置数（B×cpg）与组数上限（__ubuf__静态区预算32KB+4KB）
constexpr int32_t SMALL_GROUP_SIMT_PHASED_PARTIAL_CAP = 8192;
constexpr int32_t SMALL_GROUP_SIMT_PHASED_GROUP_CAP = 512;
constexpr int32_t SMALL_GROUP_SIMT_WARP_SIZE = 32;

/* !
 * 组合1（cpg==1&&hw==1）快路径：一线程一组，全程零次加法（db=dy、xdy=x·dy、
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
 * 组合2（门限cpg<=8且hw<=8，两轴各自判定）：线程一组，寄存器内两级8槽halving折叠，全程不落UB：
 *   per-c部分和：每channel 8槽折叠（hw<=8，缺位0填充精确恒等）
 *   c维组级树：γ加权和8槽折叠（cpg<=8）
 *   dx：编译期c×运行时h双循环，纯逐元素无累加
 * 映射保持线程逐组（warp内32 lane处理相邻32组），快路径零shuffle零屏障。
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

/* !
 * 组合3/4（cpg<=256且hw<=256）：单VF三相位，__ubuf__中继+asc_syncthreads，按批组织。
 * 每批B组（B=min(GROUP_CAP, PARTIAL_CAP/cpg)），每批两次块级屏障：
 *   stage1（位置=(批内组bi,channel c)平铺）→ db_c/xdy_c（hw维二分树）写__ubuf__，
 *     并同步落盘工作区wsDb/wsDg（或N==1直写）：
 *     - hw==1快路径：thread-per-position单元素直取（零累加零shuffle）
 *     - hw<=8快路径：thread-per-position + 8槽寄存器折叠（零shuffle）
 *     - hw>8：warp-per-position，lane按hw交错（8槽分块旋转叶子，链长hw/8）+
 *       asc_reduce_add蝴蝶——warp每轮32 lane读连续32元素保持合并访存
 *   asc_syncthreads()
 *   stage2（组内c维树）→ sum1/sum2 → c2/k3 写__ubuf__ gC2/gK3：
 *     - cpg<=8：thread-per-bi + 8槽折叠（零shuffle）
 *     - cpg>8：warp-per-bi + 8槽×32轮转叶子 + asc_reduce_add蝴蝶
 *   asc_syncthreads()
 *   stage3（flat (bi,j)平铺）：dx=r·γ_c·dy+c2·x+k3（读gC2/gK3广播，γ/mean/rstd走DC）
 * 一切累加均为二分树结构（8槽分块旋转叶子链长hw/8 + 折叠3层 + 蝴蝶5层）。
 */
template <typename T, typename U>
__simt_vf__ __aicore__ LAUNCH_BOUND(SMALL_GROUP_SIMT_PHASED_THREAD_NUM) inline void GroupNormGradSgsVfPhased(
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
    const uint32_t laneId = static_cast<uint32_t>(threadIdx % SMALL_GROUP_SIMT_WARP_SIZE);
    const uint32_t warpId = static_cast<uint32_t>(threadIdx / SMALL_GROUP_SIMT_WARP_SIZE);
    const uint32_t warpNum = static_cast<uint32_t>(threadNum / SMALL_GROUP_SIMT_WARP_SIZE);
    const uint64_t segLen = (blockIdx == static_cast<uint64_t>(usedCore) - 1U) ? static_cast<uint64_t>(lastCore) :
                                                                                 static_cast<uint64_t>(perCore);
    const uint64_t segStart = blockIdx * static_cast<uint64_t>(perCore);
    const uint64_t segEnd = segStart + segLen;
    const int32_t l = cpg * hw;
    // __ubuf__静态共享区（块内全线程可见；与stage C的TPipe池分时复用）
    __ubuf__ float pDb[SMALL_GROUP_SIMT_PHASED_PARTIAL_CAP]; // [B×cpg] db_c
    __ubuf__ float pXd[SMALL_GROUP_SIMT_PHASED_PARTIAL_CAP]; // [B×cpg] xdy_c
    __ubuf__ float gC2[SMALL_GROUP_SIMT_PHASED_GROUP_CAP];   // [B] C2
    __ubuf__ float gK3[SMALL_GROUP_SIMT_PHASED_GROUP_CAP];   // [B] K3
    const int32_t bCap = (SMALL_GROUP_SIMT_PHASED_PARTIAL_CAP / cpg < SMALL_GROUP_SIMT_PHASED_GROUP_CAP) ?
                             SMALL_GROUP_SIMT_PHASED_PARTIAL_CAP / cpg :
                             SMALL_GROUP_SIMT_PHASED_GROUP_CAP;
    for (uint64_t g0 = segStart; g0 < segEnd; g0 += static_cast<uint64_t>(bCap)) {
        const int32_t b = static_cast<int32_t>(
            (segEnd - g0 < static_cast<uint64_t>(bCap)) ? (segEnd - g0) : static_cast<uint64_t>(bCap));
        const int32_t posNum = b * cpg;
        // ===== stage1：位置(bi,c)平铺，db/xdy部分和（hw维二分树）→ pDb/pXd + 工作区落盘 =====
        if (hw <= 8) {
            // 快路径（hw∈[2,8]；hw==1由VfTree路径接管）：thread-per-position，8槽寄存器折叠（零shuffle）
            for (int32_t p = static_cast<int32_t>(threadIdx); p < posNum; p += static_cast<int32_t>(threadNum)) {
                const int32_t bi = p / cpg;
                const int32_t c = p - bi * cpg;
                const int64_t gi = static_cast<int64_t>(g0) + bi;
                const int64_t off = gi * l + static_cast<int64_t>(c) * static_cast<int64_t>(hw);
                const int64_t ncRow = gi * cpg;
                const int64_t gammaBase = (gi % static_cast<int64_t>(gInN)) * cpg;
                const float m = static_cast<float>(meanGm[gi]);
                const float r = static_cast<float>(rstdGm[gi]);
                float vd[8];
                float vp[8];
#pragma unroll
                for (int32_t k = 0; k < 8; k++) {
                    if (k < hw) {
                        const float dv = static_cast<float>(dyGm[off + k]);
                        const float xv = static_cast<float>(xGm[off + k]);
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
            }
        } else {
            // hw>8：warp-per-position，lane按hw交错（8槽分块旋转叶子）+ 蝴蝶
            for (int32_t p = static_cast<int32_t>(warpId); p < posNum; p += static_cast<int32_t>(warpNum)) {
                const int32_t bi = p / cpg;
                const int32_t c = p - bi * cpg;
                const int64_t gi = static_cast<int64_t>(g0) + bi;
                const int64_t off = gi * l + static_cast<int64_t>(c) * static_cast<int64_t>(hw);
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
                        const int32_t h = blk + k * static_cast<int32_t>(SMALL_GROUP_SIMT_WARP_SIZE) +
                                          static_cast<int32_t>(laneId);
                        if (h < hw) {
                            const float dv = static_cast<float>(dyGm[off + h]);
                            const float xv = static_cast<float>(xGm[off + h]);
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
                    const int64_t ncRow = gi * cpg;
                    const int64_t gammaBase = (gi % static_cast<int64_t>(gInN)) * cpg;
                    if (directWrite != 0) {
                        if (dbetaIsRequire != 0) {
                            dbetaGm[gammaBase + c] = static_cast<U>(db);
                        }
                        if (dgammaIsRequire != 0) {
                            dgammaGm[gammaBase + c] =
                                static_cast<U>(static_cast<float>(rstdGm[gi]) *
                                               (xdy - static_cast<float>(meanGm[gi]) * db));
                        }
                    } else {
                        if (dbetaIsRequire != 0) {
                            wsDbGm[ncRow + c] = db;
                        }
                        if (dgammaIsRequire != 0) {
                            wsDgGm[ncRow + c] = static_cast<float>(rstdGm[gi]) *
                                                (xdy - static_cast<float>(meanGm[gi]) * db);
                        }
                    }
                }
            }
        }
        asc_syncthreads(); // partials全批可见后才可进stage2
        // ===== stage2：组内c维树 → c2/k3 → gC2/gK3 =====
        if (dxIsRequire != 0) {
            if (cpg <= 8) {
                // 快路径：thread-per-bi + 8槽折叠（零shuffle）
                for (int32_t bi = static_cast<int32_t>(threadIdx); bi < b;
                     bi += static_cast<int32_t>(threadNum)) {
                    const int64_t gi = static_cast<int64_t>(g0) + bi;
                    const int64_t gammaBase = (gi % static_cast<int64_t>(gInN)) * cpg;
                    float p1[8];
                    float p2[8];
#pragma unroll
                    for (int32_t c = 0; c < 8; c++) {
                        if (c < cpg) {
                            const float gv = static_cast<float>(gammaGm[gammaBase + c]);
                            p1[c] = gv * pXd[bi * cpg + c];
                            p2[c] = gv * pDb[bi * cpg + c];
                        } else {
                            p1[c] = 0.0f;
                            p2[c] = 0.0f;
                        }
                    }
                    SmallGroupHalving8(p1);
                    SmallGroupHalving8(p2);
                    const float sum1 = p1[0];
                    const float sum2 = p2[0];
                    const float m = static_cast<float>(meanGm[gi]);
                    const float r = static_cast<float>(rstdGm[gi]);
                    const float c2 = (m * sum2 - sum1) * (r * r * r) * sInv;
                    gC2[bi] = c2;
                    gK3[bi] = -(m * c2 + r * sInv * sum2);
                }
            } else {
                // cpg>8：warp-per-bi + 8槽×32轮转叶子 + 蝴蝶
                for (int32_t bi = static_cast<int32_t>(warpId); bi < b; bi += static_cast<int32_t>(warpNum)) {
                    const int64_t gi = static_cast<int64_t>(g0) + bi;
                    const int64_t gammaBase = (gi % static_cast<int64_t>(gInN)) * cpg;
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
                            const int32_t c = blk + k * static_cast<int32_t>(SMALL_GROUP_SIMT_WARP_SIZE) +
                                              static_cast<int32_t>(laneId);
                            if (c < cpg) {
                                const float gv = static_cast<float>(gammaGm[gammaBase + c]);
                                s1[k] += gv * pXd[bi * cpg + c];
                                s2[k] += gv * pDb[bi * cpg + c];
                            }
                        }
                    }
                    SmallGroupHalving8(s1);
                    SmallGroupHalving8(s2);
                    const float sum1 = asc_reduce_add(s1[0]);
                    const float sum2 = asc_reduce_add(s2[0]);
                    if (laneId == 0) {
                        const float m = static_cast<float>(meanGm[gi]);
                        const float r = static_cast<float>(rstdGm[gi]);
                        const float c2 = (m * sum2 - sum1) * (r * r * r) * sInv;
                        gC2[bi] = c2;
                        gK3[bi] = -(m * c2 + r * sInv * sum2);
                    }
                }
            }
            asc_syncthreads(); // c2/k3全批可见后才可进stage3
            // ===== stage3：全flat (bi×l)单轮平铺，dx逐元素（读gC2/gK3广播，γ/mean/rstd走DC） =====
            const int64_t bl = static_cast<int64_t>(b) * l;
            for (int64_t j2 = static_cast<int64_t>(threadIdx); j2 < bl;
                 j2 += static_cast<int64_t>(threadNum)) {
                const int32_t bi = static_cast<int32_t>(j2 / l);
                const int32_t j = static_cast<int32_t>(j2 - static_cast<int64_t>(bi) * l);
                const int32_t c = j / hw;
                const int64_t gi = static_cast<int64_t>(g0) + bi;
                const int64_t gammaBase = (gi % static_cast<int64_t>(gInN)) * cpg;
                const float rg = static_cast<float>(rstdGm[gi]) * static_cast<float>(gammaGm[gammaBase + c]);
                const float dv = static_cast<float>(dyGm[gi * l + j]);
                const float xv = static_cast<float>(xGm[gi * l + j]);
                dxGm[gi * l + j] = static_cast<T>(rg * dv + gC2[bi] * xv + gK3[bi]);
            }
        }
        // 下一批无需额外屏障：stage1对pDb/pXd每位置单写者直接覆盖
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
    if (cpg == 1 && hw == 1) {
        // 组合1：线程逐组快路径（全程零加法，数学精确）
        Simt::VF_CALL<GroupNormGradSmallGroupSimtVfL1<T, U>>(
            Simt::Dim3(SMALL_GROUP_SIMT_THREAD_NUM), dyPtr, xPtr, meanPtr, rstdPtr, gammaPtr, dxPtr, wsDbPtr, wsDgPtr,
            dgammaPtr, dbetaPtr, vfUsedCoreNum, vfGroupsPerCore, vfLastCoreGroups, static_cast<int32_t>(baseTd.G), cpg,
            hw, dxReq, dgammaReq, dbetaReq, directWrite, sInv);
    } else if (cpg <= 8 && hw <= 8) {
        // 组合2：cpg<=8且hw<=8（两轴各自判定），线程逐组+寄存器两级8槽折叠（不落UB）
        Simt::VF_CALL<GroupNormGradSmallGroupSimtVfTree8<T, U>>(
            Simt::Dim3(SMALL_GROUP_SIMT_THREAD_NUM), dyPtr, xPtr, meanPtr, rstdPtr, gammaPtr, dxPtr, wsDbPtr, wsDgPtr,
            dgammaPtr, dbetaPtr, vfUsedCoreNum, vfGroupsPerCore, vfLastCoreGroups, static_cast<int32_t>(baseTd.G), cpg,
            hw, dxReq, dgammaReq, dbetaReq, directWrite, sInv);
    } else if (hw == 1) {
        // hw==1且cpg∈[9,256]：VfTree warp一组lane-per-channel一遍数据流
        // （hw==1实测最优结构：472批hw=1大NG赢域0.55~0.86×，bc33域0.97~1.28×v1）
        Simt::VF_CALL<GroupNormGradSmallGroupSimtVfTree<T, U>>(
            Simt::Dim3(SMALL_GROUP_SIMT_THREAD_NUM), dyPtr, xPtr, meanPtr, rstdPtr, gammaPtr, dxPtr, wsDbPtr, wsDgPtr,
            dgammaPtr, dbetaPtr, vfUsedCoreNum, vfGroupsPerCore, vfLastCoreGroups, static_cast<int32_t>(baseTd.G), cpg,
            hw, dxReq, dgammaReq, dbetaReq, directWrite, sInv);
    } else {
        // 其余（hw>1且cpg>8，或cpg<=8且hw>8）：组合3/4 Phased单VF三相位
        Simt::VF_CALL<GroupNormGradSgsVfPhased<T, U>>(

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
