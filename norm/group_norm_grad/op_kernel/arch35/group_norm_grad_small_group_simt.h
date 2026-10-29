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
 *   组合1 cpg==1&&hw==1：VfL1线程逐组快路径（全程零次加法，数学精确，不落UB）
 *   组合2 cpg<=8且hw<=8（两轴各自判定）：VfTree8线程逐组+寄存器两级8槽halving折叠（不落UB）
 *   组合3/4 其余cpg<=256且hw<=256：MTE-Phased多层拆分——host按批编排
 *     MTE2预搬（x/dy tile双缓冲流水 + 批级gamma/mean/rstd）→ 3个独立SIMT VF
 *     （stage1位置平铺算db/xdy部分和→UB；stage2组内c维树得c2/k3+ds原位变换+rg→UB；
 *     stage3 flat算dx→UB out缓冲）→ MTE3搬出（dx tile + partials批量落workspace）
 *   一切GM读取经MTE2搬入UB、从UB读（不走DC直读）；门限外回落bigNG/mix
 * 数值公式与g_full_load/bigNG家族逐序对齐：
 *   sum1=Σ_c γ[c]·Σ_hw x·dy、sum2=Σ_c γ[c]·Σ_hw dy（raw x形式，均值项在C2/C3内校正）
 *   C2=(m·sum2−sum1)·r³·sInv、K3=C3=−m·C2−r·sInv·sum2
 *   dx=r·γ·dy+C2·x+K3、dg=r·(xdy−m·db)、db=Σ_hw dy
 * 累加语义（精度硬要求）：组内一切累加必须二分树（家族lngv3折叠同构），禁用顺序长链累加。
 *   VfL1零加法；VfTree8两级8槽halving；Phased叶子为8槽分块旋转折叠（链长hw/8、
 *   深度log2(hw/8)+3）+halving折叠，组内c维树同构（8槽×32轮转+asc_reduce_add蝴蝶）。
 * 管道编排（bigNG/ra_reduce同款队列机制，无手写事件无裸MTE intrinsic）：
 *   TQue深度2自动双缓冲+MTE同步（Alloc→CopyIn→EnQue→DeQue→VF/DSB_UB→Free；
 *   搬出侧Alloc→VF写→DSB_UB→EnQue→DeQue→CopyOut→Free），
 *   CopyIn/CopyOut为DataCopyPad整字节直传，处理任意shape tile边界。
 * __ubuf__静态区（~208KB，DC≈40K≥32K下限）与stage C的TPipe池分时复用
 * （VF段用完→SyncAll→stage C启用）；N==1时directWrite直写输出跳过flush与stage C。
 */
#ifndef GROUP_NORM_GRAD_SMALL_GROUP_SIMT_H
#define GROUP_NORM_GRAD_SMALL_GROUP_SIMT_H
#pragma once

#include "kernel_operator.h"
#include "c_api/asc_simd.h"
#include "simt_api/asc_simt.h"
#include "group_norm_grad_base.h"
#include "group_norm_grad_common.h"
#include "group_norm_grad_ra_reduce_common.h"

namespace GroupNormGrad {
using namespace AscendC;

// 组合1/2 VF线程数（每核；32的整数倍）
constexpr uint32_t SMALL_GROUP_SIMT_THREAD_NUM = 512;
// 组合3/4 stage VF线程数（cooperative_groups上限2048，官方floor_mod样例取1024）
constexpr uint32_t SMALL_GROUP_SIMT_PHASED_THREAD_NUM = 1024;
constexpr int32_t SMALL_GROUP_SIMT_WARP_SIZE = 32;
// Phased批容量：partials/rg位置数（B×cpg）与组数上限
constexpr int32_t SGS_PARTIAL_FLOATS = 4096;
constexpr int32_t SGS_GROUP_CAP = 512;
// Phased缓冲字节预算（TPipe池分配：TQue双缓冲×5 + TBuf×3，总204K≤ubSizeSimd=220184；
// 与stage C池同区分时复用）
constexpr int32_t SGS_MR_BUF_BYTES = 2048;        // mean/rstd staging（各2槽=8K）
constexpr int32_t SGS_GAMMA_BUF_BYTES = SGS_PARTIAL_FLOATS * 4; // gamma staging（2槽=32K）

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
 * Phased stage1：db/xdy部分和（hw维二分树）→ pDb/pXd（UB）。
 * x/dy直读GM（DC缓存，批内连续段——async VF下tile入队存在槽复用竞态，回退直读
 * 形态；staging队列仍承接mean/rstd/gamma小数据）；hw==1特化分支（单元素直取零累加）、
 * hw∈[2,8]快分支（thread-per-position+8槽折叠零shuffle）、
 * hw>8（warp-per-position，lane按hw交错+8槽分块旋转叶子+asc_reduce_add蝴蝶）。
 * 每批一个VF覆盖全部位置(bi,c)（posNum=b*cpg<=4096）；N==1 directWrite直写输出。
 */
template <typename T, typename U>
__simt_vf__ __aicore__ LAUNCH_BOUND(SMALL_GROUP_SIMT_PHASED_THREAD_NUM) inline void GroupNormGradSgsVfStage1(
    __gm__ T* xGm, __gm__ T* dyGm, __ubuf__ float* pDb, __ubuf__ float* pXd, __ubuf__ U* meanUb,
    __ubuf__ U* rstdUb, int32_t batchG0, int32_t b, int32_t cpg, int32_t hw, int32_t gInN, int32_t dgammaReq,
    int32_t dbetaReq, int32_t directWrite, __gm__ U* dgammaGm, __gm__ U* dbetaGm)
{
    const uint64_t threadIdx = static_cast<uint64_t>(AscendC::Simt::GetThreadIdx());
    const uint64_t threadNum = static_cast<uint64_t>(AscendC::Simt::GetThreadNum());
    const uint32_t laneId = static_cast<uint32_t>(threadIdx % SMALL_GROUP_SIMT_WARP_SIZE);
    const uint32_t warpId = static_cast<uint32_t>(threadIdx / SMALL_GROUP_SIMT_WARP_SIZE);
    const uint32_t warpNum = static_cast<uint32_t>(threadNum / SMALL_GROUP_SIMT_WARP_SIZE);
    const int32_t posNum = b * cpg;
    const int64_t l = static_cast<int64_t>(cpg) * hw;
    __gm__ T* xIn = xGm + static_cast<int64_t>(batchG0) * l;
    __gm__ T* dyIn = dyGm + static_cast<int64_t>(batchG0) * l;
    if (hw == 1) {
        // hw==1特化分支：单元素直取，零累加零shuffle
        for (int32_t p = static_cast<int32_t>(threadIdx); p < posNum; p += static_cast<int32_t>(threadNum)) {
            const int32_t bi = p / cpg;
            const int32_t c = p - bi * cpg;
            const int32_t biBatch = bi;
            const float dv = static_cast<float>(dyIn[p]);
            const float xv = static_cast<float>(xIn[p]);
            pDb[biBatch * cpg + c] = dv;
            pXd[biBatch * cpg + c] = xv * dv;
            if (directWrite != 0) {
                // N==1直写：输出行=gi%G的gamma行（gi=batchG0+bi）
                const int64_t goBase = (static_cast<int64_t>(batchG0 + bi) % gInN) * cpg;
                if (dbetaReq != 0) {
                    dbetaGm[goBase + c] = static_cast<U>(dv);
                }
                if (dgammaReq != 0) {
                    const float m = static_cast<float>(meanUb[biBatch]);
                    const float r = static_cast<float>(rstdUb[biBatch]);
                    dgammaGm[goBase + c] = static_cast<U>(r * (xv * dv - m * dv));
                }
            }
        }
    } else if (hw <= 8) {
        // hw∈[2,8]快分支：thread-per-position + 8槽寄存器折叠（零shuffle）
        for (int32_t p = static_cast<int32_t>(threadIdx); p < posNum; p += static_cast<int32_t>(threadNum)) {
            const int32_t bi = p / cpg;
            const int32_t c = p - bi * cpg;
            const int32_t biBatch = bi;
            const int64_t off = static_cast<int64_t>(bi) * l + static_cast<int64_t>(c) * hw;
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
            pDb[biBatch * cpg + c] = vd[0];
            pXd[biBatch * cpg + c] = vp[0];
            if (directWrite != 0) {
                const int64_t goBase = (static_cast<int64_t>(batchG0 + bi) % gInN) * cpg;
                if (dbetaReq != 0) {
                    dbetaGm[goBase + c] = static_cast<U>(vd[0]);
                }
                if (dgammaReq != 0) {
                    const float m = static_cast<float>(meanUb[biBatch]);
                    const float r = static_cast<float>(rstdUb[biBatch]);
                    dgammaGm[goBase + c] = static_cast<U>(r * (vp[0] - m * vd[0]));
                }
            }
        }
    } else {
        // hw>8：warp-per-position，lane按hw交错（8槽分块旋转叶子）+ 蝴蝶
        for (int32_t p = static_cast<int32_t>(warpId); p < posNum; p += static_cast<int32_t>(warpNum)) {
            const int32_t bi = p / cpg;
            const int32_t c = p - bi * cpg;
            const int32_t biBatch = bi;
            const int64_t off = static_cast<int64_t>(bi) * l + static_cast<int64_t>(c) * hw;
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
                pDb[biBatch * cpg + c] = db;
                pXd[biBatch * cpg + c] = xdy;
                if (directWrite != 0) {
                    const int64_t goBase = (static_cast<int64_t>(batchG0 + bi) % gInN) * cpg;
                    if (dbetaReq != 0) {
                        dbetaGm[goBase + c] = static_cast<U>(db);
                    }
                    if (dgammaReq != 0) {
                        const float m = static_cast<float>(meanUb[biBatch]);
                        const float r = static_cast<float>(rstdUb[biBatch]);
                        dgammaGm[goBase + c] = static_cast<U>(r * (xdy - m * db));
                    }
                }
            }
        }
    }
}

/* !
 * Phased stage2（每批一次）：读UB partials → 组内c维树（cpg<=8 thread-per-bi+8槽折叠；
 * cpg>8 warp-per-bi+8槽×32轮转叶子+蝴蝶）→ sum1/sum2 → c2/k3 写gC2/gK3；
 * 同时做两件批级预计算：pXd原位变换为ds（r·(xdy−m·db)，供MTE3 flush落wsDg）、
 * rgUb[bi*cpg+c]=r·γ_c（stage3直读免gamma/mod）。
 * staged gamma行r ↔ GM行(gBase+r)%G，批内组bi的行 = bi%G（数学恒等，见host注释）。
 */
template <typename T, typename U>
__simt_vf__ __aicore__ LAUNCH_BOUND(SMALL_GROUP_SIMT_PHASED_THREAD_NUM) inline void GroupNormGradSgsVfStage2(
    __ubuf__ float* pDb, __ubuf__ float* pXd, __ubuf__ U* gammaUb, __ubuf__ U* meanUb, __ubuf__ U* rstdUb,
    __ubuf__ float* gC2, __ubuf__ float* gK3, __ubuf__ float* rgUb, int32_t b, int32_t cpg,
    float sInv, int32_t dgammaReq, int32_t dxReq)
{
    const uint64_t threadIdx = static_cast<uint64_t>(AscendC::Simt::GetThreadIdx());
    const uint64_t threadNum = static_cast<uint64_t>(AscendC::Simt::GetThreadNum());
    const uint32_t laneId = static_cast<uint32_t>(threadIdx % SMALL_GROUP_SIMT_WARP_SIZE);
    const uint32_t warpId = static_cast<uint32_t>(threadIdx / SMALL_GROUP_SIMT_WARP_SIZE);
    const uint32_t warpNum = static_cast<uint32_t>(threadNum / SMALL_GROUP_SIMT_WARP_SIZE);
    if (dxReq == 0 && dgammaReq == 0) {
        return; // c2/k3/rg/ds均无需求（各线程一致分支）
    }
    if (cpg <= 8) {
        // 快分支：thread-per-bi + 8槽折叠（零shuffle）
        for (int32_t bi = static_cast<int32_t>(threadIdx); bi < b; bi += static_cast<int32_t>(threadNum)) {
            const int32_t row = bi; // staged gamma行（无跨界批约束：行号=bi）
            const float m = static_cast<float>(meanUb[bi]);
            const float r = static_cast<float>(rstdUb[bi]);
            float p1[8];
            float p2[8];
#pragma unroll
            for (int32_t c = 0; c < 8; c++) {
                if (c < cpg) {
                    const float gv = static_cast<float>(gammaUb[row * cpg + c]);
                    const float db = pDb[bi * cpg + c];
                    const float xdy = pXd[bi * cpg + c];
                    p1[c] = gv * xdy;
                    p2[c] = gv * db;
                    pXd[bi * cpg + c] = r * (xdy - m * db); // 原位变换为ds
                    rgUb[bi * cpg + c] = r * gv;
                } else {
                    p1[c] = 0.0f;
                    p2[c] = 0.0f;
                }
            }
            SmallGroupHalving8(p1);
            SmallGroupHalving8(p2);
            const float sum1 = p1[0];
            const float sum2 = p2[0];
            const float c2 = (m * sum2 - sum1) * (r * r * r) * sInv;
            gC2[bi] = c2;
            gK3[bi] = -(m * c2 + r * sInv * sum2);
        }
    } else {
        // cpg>8：warp-per-bi + 8槽×32轮转叶子 + 蝴蝶
        for (int32_t bi = static_cast<int32_t>(warpId); bi < b; bi += static_cast<int32_t>(warpNum)) {
            const int32_t row = bi; // 无跨界批约束：staged行号=bi
            const float m = static_cast<float>(meanUb[bi]);
            const float r = static_cast<float>(rstdUb[bi]);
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
                        const float gv = static_cast<float>(gammaUb[row * cpg + c]);
                        const float db = pDb[bi * cpg + c];
                        const float xdy = pXd[bi * cpg + c];
                        s1[k] += gv * xdy;
                        s2[k] += gv * db;
                        pXd[bi * cpg + c] = r * (xdy - m * db); // 原位变换ds（lane各管自己元素）
                        rgUb[bi * cpg + c] = r * gv;
                    }
                }
            }
            SmallGroupHalving8(s1);
            SmallGroupHalving8(s2);
            const float sum1 = asc_reduce_add(s1[0]);
            const float sum2 = asc_reduce_add(s2[0]);
            if (laneId == 0) {
                const float c2 = (m * sum2 - sum1) * (r * r * r) * sInv;
                gC2[bi] = c2;
                gK3[bi] = -(m * c2 + r * sInv * sum2);
            }
        }
    }
}

/* !
 * Phased stage3：dx = rg·dy + c2·x + k3。每批一个VF，全flat按批内元素单轮平铺
 * （warp内连续地址合并访存），x/dy直读GM（DC缓存）、dx直写GM（无核内消费者，
 * 核结束自然排水——async VF下out队列EnQue存在竞态，回退直写形态），
 * rg/c2/k3读UB（②栅栏保证VF2完成）。
 */
template <typename T, typename U>
__simt_vf__ __aicore__ LAUNCH_BOUND(SMALL_GROUP_SIMT_PHASED_THREAD_NUM) inline void GroupNormGradSgsVfStage3(
    __gm__ T* xGm, __gm__ T* dyGm, __gm__ T* dxGm, __ubuf__ float* rgUb, __ubuf__ float* gC2,
    __ubuf__ float* gK3, int32_t batchG0, int32_t b, int32_t cpg, int32_t hw)
{
    const uint64_t threadIdx = static_cast<uint64_t>(AscendC::Simt::GetThreadIdx());
    const uint64_t threadNum = static_cast<uint64_t>(AscendC::Simt::GetThreadNum());
    const int64_t l = static_cast<int64_t>(cpg) * hw;
    const int64_t bl = static_cast<int64_t>(b) * l;
    __gm__ T* xIn = xGm + static_cast<int64_t>(batchG0) * l;
    __gm__ T* dyIn = dyGm + static_cast<int64_t>(batchG0) * l;
    __gm__ T* dxOut = dxGm + static_cast<int64_t>(batchG0) * l;
    for (int64_t e = static_cast<int64_t>(threadIdx); e < bl; e += static_cast<int64_t>(threadNum)) {
        const int32_t bi = static_cast<int32_t>(e / l);
        const int32_t j = static_cast<int32_t>(e - static_cast<int64_t>(bi) * l);
        const int32_t c = j / hw;
        const float rg = rgUb[bi * cpg + c];
        const float dv = static_cast<float>(dyIn[e]);
        const float xv = static_cast<float>(xIn[e]);
        dxOut[e] = static_cast<T>(rg * dv + gC2[bi] * xv + gK3[bi]);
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
    // 组合3/4：MTE2预搬 + 3个独立VF + MTE3搬出（host按批逐stage编排）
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
    // Phased缓冲（bigNG/ra_reduce同款队列机制：TQue双缓冲+CopyIn/CopyOut+EnQue/DeQue
    // 内建MTE同步，GetPhyAddr转__ubuf__指针供VF访问；无手写事件、无裸MTE intrinsic）
    using SgsBufPool = TBufPool<TPosition::VECCALC, 16>;
    SgsBufPool sgsBufPool;
    TQue<QuePosition::VECIN, 2> sgsInQueMean; // 批级staged mean
    TQue<QuePosition::VECIN, 2> sgsInQueRstd; // 批级staged rstd
    TQue<QuePosition::VECIN, 2> sgsInQueGamma; // 批级staged gamma行（无跨界批，行号=bi）
    TQue<QuePosition::VECOUT, 2> sgsOutQueDb;  // pDb（stage1写→flush搬出wsDb）
    TQue<QuePosition::VECOUT, 2> sgsOutQueDs;  // pXd（原值→stage2变换ds→flush搬出wsDg）
    TBuf<TPosition::VECCALC> sgsRgBuf;      // r·γ_c（stage3直读）
    TBuf<TPosition::VECCALC> sgsC2K3Buf;    // c2|k3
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
    // 与__ubuf__静态区分时复用（VF段用完→SyncAll→stage C启用，探针A已实精度全PASS）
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

/* !
 * 组合3/4 host编排（批级三VF + 三道SyncAll排水 + staging/flush队列）：
 *   每批（b≤min(bCap,G−gBase)组，无跨界约束）：
 *     staging（mean/rstd/gamma：Alloc→CopyIn→EnQue→DeQue，MTE2内建同步）→
 *     VF1（x/dy直读GM，partial写pDb/pXd out队列tensor）→
 *     ①SyncAll（VF1完成）→ VF2（c2/k3+ds原位变换+rg）→ flush（EnQue→DeQue→
 *     CopyOut落wsDb/wsDg，MTE3内建同步）→ ②SyncAll（VF2/flush完成）→
 *     VF3（x/dy直读GM、dx直写GM，rg/c2/k3读UB）→ ③SyncAll（VF3完成，槽可复用）
 *   全核统一批次数=perCore上界（b≥1→核内批数≤段长；空批核三道栅栏对齐参与防死锁）。
 * 排水依据（实测）：async_invoke的SIMT线程，pipe_barrier(PIPE_V)/DSB_UB均不排空，
 * SyncAll为唯一可靠栅栏；x/dy的tile入队存在async槽复用竞态，故VF1/VF3回退
 * GM直读写（DC缓存）形态；staging/flush为小数据流，队列内建同步+批级栅栏下安全。
 */
template <typename T, typename U>
__aicore__ inline void GroupNormGradSmallGroupSimt<T, U>::RunPhased(int32_t cpg, int32_t hw, int32_t dxReq,
                                                                    int32_t dgammaReq, int32_t dbetaReq,
                                                                    int32_t directWrite, float sInv)
{
    const uint64_t blockIdx = static_cast<uint64_t>(GetBlockIdx());
    const bool participating = blockIdx < static_cast<uint64_t>(vfUsedCoreNum);
    // Phased缓冲池（bigNG同款：Reset→InitBufPool→InitBuffer）
    sgsBufPool.Reset();
    pipe_->InitBufPool(sgsBufPool, ubSizeSimd, baseBufPool);
    sgsBufPool.InitBuffer(sgsInQueMean, 2, SGS_MR_BUF_BYTES);
    sgsBufPool.InitBuffer(sgsInQueRstd, 2, SGS_MR_BUF_BYTES);
    sgsBufPool.InitBuffer(sgsInQueGamma, 2, SGS_GAMMA_BUF_BYTES);
    sgsBufPool.InitBuffer(sgsOutQueDb, 2, SGS_PARTIAL_FLOATS * sizeof(float));
    sgsBufPool.InitBuffer(sgsOutQueDs, 2, SGS_PARTIAL_FLOATS * sizeof(float));
    sgsBufPool.InitBuffer(sgsRgBuf, SGS_PARTIAL_FLOATS * sizeof(float));
    sgsBufPool.InitBuffer(sgsC2K3Buf, 2 * SGS_GROUP_CAP * sizeof(float));
    // GM视图（CopyIn/CopyOut用GlobalTensor口径）与常驻TBuf指针
    GlobalTensor<U> meanGm;
    GlobalTensor<U> rstdGm;
    GlobalTensor<U> gammaGm;
    const int64_t l = static_cast<int64_t>(cpg) * hw;
    const int64_t ngTotal = baseNG_;
    meanGm.SetGlobalBuffer(meanPtr, ngTotal);
    rstdGm.SetGlobalBuffer(rstdPtr, ngTotal);
    gammaGm.SetGlobalBuffer(gammaPtr, gInN_ * static_cast<int64_t>(cpg));
    __ubuf__ float* rgUb = (__ubuf__ float*)sgsRgBuf.Get<float>().GetPhyAddr();
    __ubuf__ float* c2Ub = (__ubuf__ float*)sgsC2K3Buf.Get<float>().GetPhyAddr();
    __ubuf__ float* k3Ub = c2Ub + SGS_GROUP_CAP;
    int32_t bCap = SGS_PARTIAL_FLOATS / cpg;
    if (bCap > SGS_GROUP_CAP) {
        bCap = SGS_GROUP_CAP;
    }
    uint64_t segLen = 0;
    uint64_t segStart = 0;
    uint64_t segEnd = 0;
    if (participating) {
        segLen = (blockIdx == static_cast<uint64_t>(vfUsedCoreNum) - 1U) ? static_cast<uint64_t>(vfLastCoreGroups) :
                                                                            static_cast<uint64_t>(vfGroupsPerCore);
        segStart = blockIdx * static_cast<uint64_t>(vfGroupsPerCore);
        segEnd = segStart + segLen;
    }
    const int64_t totalBatches = static_cast<int64_t>(vfGroupsPerCore); // 全核统一上界
    int64_t g0 = static_cast<int64_t>(segStart);
    for (int64_t batchIdx = 0; batchIdx < totalBatches; batchIdx++) {
        const int32_t gBase = static_cast<int32_t>(g0 % gInN_);
        int32_t b = 0;
        if (participating && g0 < static_cast<int64_t>(segEnd)) {
            b = static_cast<int32_t>((segEnd - g0 < static_cast<int64_t>(bCap)) ?
                                         (segEnd - g0) : static_cast<int64_t>(bCap));
            if (b > gInN_ - gBase) {
                b = gInN_ - gBase; // 无跨界批约束
            }
        }
        if (b <= 0) {
            SyncAll(); // 空批：三道栅栏对齐参与
            SyncAll();
            SyncAll();
            continue;
        }
        // ---------- 批级staging：mean/rstd/gamma行（MTE2队列内建同步） ----------
        LocalTensor<U> meanT = sgsInQueMean.AllocTensor<U>();
        CopyIn(meanT, meanGm[g0], b);
        sgsInQueMean.EnQue(meanT);
        LocalTensor<U> rstdT = sgsInQueRstd.AllocTensor<U>();
        CopyIn(rstdT, rstdGm[g0], b);
        sgsInQueRstd.EnQue(rstdT);
        LocalTensor<U> gammaT = sgsInQueGamma.AllocTensor<U>();
        CopyIn(gammaT, gammaGm[static_cast<int64_t>(gBase) * cpg], static_cast<int64_t>(b) * cpg);
        sgsInQueGamma.EnQue(gammaT);
        LocalTensor<U> meanU = sgsInQueMean.template DeQue<U>();
        LocalTensor<U> rstdU = sgsInQueRstd.template DeQue<U>();
        LocalTensor<U> gammaU = sgsInQueGamma.template DeQue<U>();
        __ubuf__ U* meanUb = (__ubuf__ U*)meanU.GetPhyAddr();
        __ubuf__ U* rstdUb = (__ubuf__ U*)rstdU.GetPhyAddr();
        __ubuf__ U* gammaUb = (__ubuf__ U*)gammaU.GetPhyAddr();
        // pDb/pDs：out队列tensor（VF1写→flush搬出）
        LocalTensor<float> dbT = sgsOutQueDb.AllocTensor<float>();
        LocalTensor<float> dsT = sgsOutQueDs.AllocTensor<float>();
        __ubuf__ float* pDb = (__ubuf__ float*)dbT.GetPhyAddr();
        __ubuf__ float* pXd = (__ubuf__ float*)dsT.GetPhyAddr();
        // ---------- VF1：x/dy直读GM，partial写UB ----------
        Simt::VF_CALL<GroupNormGradSgsVfStage1<T, U>>(
            Simt::Dim3(SMALL_GROUP_SIMT_PHASED_THREAD_NUM), xPtr, dyPtr, pDb, pXd, meanUb, rstdUb,
            static_cast<int32_t>(g0), b, cpg, hw, gInN_, dgammaReq, dbetaReq, directWrite, dgammaPtr, dbetaPtr);
        // ---------- ① SyncAll：VF1完成（partials可读） ----------
        SyncAll();
        // ---------- VF2：c2/k3 + ds原位变换 + rg ----------
        if (dxReq != 0 || dgammaReq != 0) {
            Simt::VF_CALL<GroupNormGradSgsVfStage2<T, U>>(
                Simt::Dim3(SMALL_GROUP_SIMT_PHASED_THREAD_NUM), pDb, pXd, gammaUb, meanUb, rstdUb, c2Ub, k3Ub, rgUb,
                b, cpg, sInv, dgammaReq, dxReq);
            asc_sync_data_barrier(mem_dsb_t::DSB_UB);
        }
        // ---------- partials flush：MTE3队列搬出落workspace ----------
        if (directWrite == 0 && (dgammaReq != 0 || dbetaReq != 0)) {
            sgsOutQueDb.EnQue(dbT);
            sgsOutQueDs.EnQue(dsT);
            LocalTensor<float> dbOut = sgsOutQueDb.template DeQue<float>();
            LocalTensor<float> dsOut = sgsOutQueDs.template DeQue<float>();
            CopyOut(dbWorkspaceGM[g0 * cpg], dbOut, static_cast<int64_t>(b) * cpg);
            CopyOut(dgWorkspaceGM[g0 * cpg], dsOut, static_cast<int64_t>(b) * cpg);
            sgsOutQueDb.FreeTensor(dbOut);
            sgsOutQueDs.FreeTensor(dsOut);
        } else {
            sgsOutQueDb.FreeTensor(dbT);
            sgsOutQueDs.FreeTensor(dsT);
        }
        // ---------- ② SyncAll：VF2/flush完成（c2/k3/rg可读） ----------
        SyncAll();
        // ---------- VF3：x/dy直读GM，dx直写GM ----------
        if (dxReq != 0) {
            Simt::VF_CALL<GroupNormGradSgsVfStage3<T, U>>(
                Simt::Dim3(SMALL_GROUP_SIMT_PHASED_THREAD_NUM), xPtr, dyPtr, dxPtr, rgUb, c2Ub, k3Ub,
                static_cast<int32_t>(g0), b, cpg, hw);
        }
        // ---------- ③ SyncAll：VF3完成（staging/partial槽可复用） ----------
        SyncAll();
        // 批级staging tensor回收
        sgsInQueMean.FreeTensor(meanU);
        sgsInQueRstd.FreeTensor(rstdU);
        sgsInQueGamma.FreeTensor(gammaU);
        g0 += b; // 按实际批大小推进
    }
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
        // 组合3/4：MTE2预搬 + 3个独立VF + MTE3搬出（host按批逐stage编排）
        RunPhased(cpg, hw, dxReq, dgammaReq, dbetaReq, directWrite, sInv);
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
