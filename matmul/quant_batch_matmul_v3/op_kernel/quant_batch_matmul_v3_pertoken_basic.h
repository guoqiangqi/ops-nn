// /**
//  * Copyright (c) 2025 Huawei Technologies Co., Ltd.
//  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
//  * CANN Open Software License Agreement Version 2.0 (the "License").
//  * Please refer to the License for details. You may not use this file except in compliance with the License.
//  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
//  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
//  * See LICENSE in the root of the software repository for the full text of the License.
//  */

// /*!
//  * \file quant_batch_matmul_v3_pertoken_basic.h
//  * \brief
//  */
// #ifndef QUANT_BATCH_MATMUL_V3_PERTOKEN_BASIC_H
// #define QUANT_BATCH_MATMUL_V3_PERTOKEN_BASIC_H

// #include "quant_batch_matmul_v3_block.h"
// #include "quant_batch_matmul_v3_update.h"
// #include "quant_batch_matmul_v3_basic_epilogue.h"

// namespace AscendC {

// template<FusedOpType OpType>
// struct EpilogueTypeTraits;

// template<>
// struct EpilogueTypeTraits<FusedOpType::GELU_TANH> {
//     using Type = EpilogueDequantGeluTanh;
// };

// template<>
// struct EpilogueTypeTraits<FusedOpType::GELU_ERF> {
//     using Type = EpilogueDequantGeluErf;
// };

// template <TemplateBasicTypeForClass>
// class BmmDequantPertokenBasic {
// public:
//     __aicore__ inline BmmDequantPertokenBasic() {}
//     __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR bias, GM_ADDR pertokenScale, GM_ADDR y,
//                                 GM_ADDR workSpace, const QuantBatchMatmulV3TilingData *__restrict tilingData,
//                                 TPipe *tPipe)
//     {
//         blockIdx_ = GetBlockIdx();
//         blockIdx_ /= GetTaskRation();
//         subBlockIdx_ = GetSubBlockIdx();
//         usedCoreNum_ = tilingData->matmulTiling.usedCoreNum;
//         if (blockIdx_ >= usedCoreNum_) {
//             return;
//         }
//         pipe_ = tPipe;
//         mm_.Init(&(tilingData->matmulTiling), pipe_);
//         InitTilingData(tilingData);

//         InitGlobalBuffers(x1, x2, scale, bias, pertokenScale, y, workSpace);
//         InitLocalBuffers();
//         offsetWorkspaceC_ = BUFFER_NUM * blockIdx_ * baseM_ * baseN_;

//         block_.Init(tilingData);
//         update_.template Init<x1Format, x2Format, aTrans, bTrans, x1Type, x2Type>(&tilingData->matmulTiling, block_.params_);
//         loop_ = 0;  // all_gather_quant_batch_mat_mul.h循环调Init和Process，管理CV同步的计数器每次都要清零
//     }

//     __aicore__ inline void UpdateBatchOffset(uint64_t batchIndex, QBmmBlockOffset &offset)
//     {
//         uint64_t batchAOffset = batchIndex % batchA_;
//         uint64_t batchBOffset = batchIndex % batchB_;
//         uint64_t batchCOffset = batchIndex;
//         offset.offsetA = offset.offsetA + batchAOffset * ka_ * m_;
//         offset.offsetB = offset.offsetB + batchBOffset * ka_ * n_;
//         offset.offsetC = offset.offsetC + batchCOffset * m_ * n_;
//         if (biasThreeDim_) {
//             offset.offsetBias = offset.offsetBias + batchCOffset * n_;
//         }
//     }

//     __aicore__ inline void Process()
//     {
//         if (blockIdx_ >= usedCoreNum_) {
//             return;
//         }
//         // 带batch场景只需要在最开始初始化offsetWorkspaceC_和控制同步的loop
//         bool pongSwitch = false;
//         offsetWorkspaceC_ = BUFFER_NUM * blockIdx_ * baseM_ * baseN_;
//         loop_ = 0;
//         uint64_t pingOffsetC = offsetWorkspaceC_;
//         for (uint64_t batchIndex = 0; batchIndex < batch_; batchIndex++) {
//             bool reverse = true;
//             // 首块计算，兼容无L2cache切分场景，减少scalar计算
//             block_.InitFirstTileBlockIndex();
//             OneTileCompute(0, 0, pingOffsetC, batchIndex, pongSwitch);

//             for (uint64_t mTileIndex = 0; mTileIndex < block_.params_.mTileCntL2; mTileIndex++) {
//                 reverse = !reverse;
//                 for (uint64_t nTileIndexTemp = 0; nTileIndexTemp < block_.params_.nTileCntL2; nTileIndexTemp++) {
//                     uint64_t nTileIndex = reverse ? (block_.params_.nTileCntL2 - nTileIndexTemp - 1) : nTileIndexTemp;
//                     if (mTileIndex > 0 || nTileIndex > 0) {  // 跳过首块
//                         block_.UpdateBlockCnt(mTileIndex, nTileIndex);
//                         block_.InitBlockIndex();
//                         OneTileCompute(mTileIndex, nTileIndex, pingOffsetC, batchIndex, pongSwitch);
//                     }
//                 }
//             }
//         }

//         End();
//     }

//     __aicore__ inline UPDATE_TYPE &GetUpdateObj()
//     {
//         return update_;
//     }

// private:
//     __aicore__ inline void InitTilingData(const QuantBatchMatmulV3TilingData *tilingData)
//     {
//         isPerTensor_ = tilingData->params.isPerTensor;
//         m_ = tilingData->matmulTiling.M;
//         n_ = tilingData->matmulTiling.N;
//         ka_ = tilingData->matmulTiling.Ka;

//         baseM_ = tilingData->matmulTiling.baseM;
//         baseN_ = tilingData->matmulTiling.baseN;
//         batchA_ = tilingData->params.batchA;
//         batchB_ = tilingData->params.batchB;
//         batch_ = tilingData->params.batchC;
//         biasThreeDim_ = tilingData->params.biasThreeDim;

//         hasBias_ = tilingData->matmulTiling.isBias;
//         biasDtype_ = tilingData->params.biasDtype;
//         if (biasDtype_ == DT_INT32 || biasDtype_ == DT_FLOAT) {
//             biasDtypeSize_ = sizeof(int32_t);
//         } else {
//             biasDtypeSize_ = sizeof(half);
//         }

//         ubCalcM_ = tilingData->params.ubCalcM;
//         ubCalcN_ = tilingData->params.ubCalcN;
//         ubTmpBuffer_ = tilingData->params.needUbBuffer;
//     }

//     __aicore__ inline void InitGlobalBuffers(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR bias, GM_ADDR pertokenScale,
//                                              GM_ADDR y, GM_ADDR workSpace)
//     {
//         if (isPerTensor_) {
//             scaleScalar_ = *((__gm__ scaleType *)scale);
//         }
//         xGm_.SetGlobalBuffer((__gm__ x1Type *)x1);
//         weightGm_.SetGlobalBuffer((__gm__ x2Type *)x2);
//         if (m_ <= baseM_) {
//             weightGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
//         }
//         if (hasBias_ != 0U) {
//             if (biasDtype_ == DT_BF16) {
//                 biasGmBf16_.SetGlobalBuffer((__gm__ bfloat16_t *)bias);
//             } else if (biasDtype_ == DT_FLOAT16) {
//                 biasGmFp16_.SetGlobalBuffer((__gm__ half *)bias);
//             } else if (biasDtype_ == DT_FLOAT) {
//                 biasGmFp32_.SetGlobalBuffer((__gm__ float *)bias);
//             } else {
//                 biasGmInt32_.SetGlobalBuffer((__gm__ int32_t *)bias);
//             }
//         }
//         yGm_.SetGlobalBuffer((__gm__ yType *)y);
//         scaleGm_.SetGlobalBuffer((__gm__ scaleType *)scale);
//         pertokenScaleGm_.SetGlobalBuffer((__gm__ float *)pertokenScale);
//         mmOutGm_.SetGlobalBuffer((__gm__ int32_t *)workSpace, BUFFER_NUM * usedCoreNum_ * baseM_ * baseN_);
//     }

//     __aicore__ inline void InitLocalBuffers()
//     {
//         pipe_->InitBuffer(vecQueSrc_, BUFFER_NUM, ubCalcM_ * ubCalcN_ * sizeof(int32_t));
//         pipe_->InitBuffer(vecQueTmp_, ubTmpBuffer_);
//         pipe_->InitBuffer(vecQueOut_, BUFFER_NUM, ubCalcM_ * ubCalcN_ * sizeof(yType));
//         if (biasDtype_ != DT_INT32) {
//             pipe_->InitBuffer(biasFp32Tmp_, ubCalcN_ * sizeof(float));
//             pipe_->InitBuffer(vecQueBias_, BUFFER_NUM, ubCalcN_ * biasDtypeSize_);
//         }
//         if (!isPerTensor_) {
//             pipe_->InitBuffer(vecQueScale_, BUFFER_NUM, ubCalcN_ * sizeof(scaleType));
//         }
//         pipe_->InitBuffer(outFp32Tmp_, ubCalcM_ * ubCalcN_ * sizeof(float));
//         pipe_->InitBuffer(vecQuePertokenScale_, BUFFER_NUM, DequantBmm::Align(ubCalcM_, 8U) * sizeof(float));
//         pipe_->InitBuffer(broadcastFp32Tmp_, ubCalcM_ * ubCalcN_ * sizeof(float));
//     }

//     __aicore__ inline void OneTileCompute(uint64_t mTileIndex, uint64_t nTileIndex, uint64_t pingOffsetC,
//                                           uint64_t batchIndex, bool &pongSwitch)
//     {
//         for (uint64_t j = 0; j < block_.realRound_; j++) {
//             // 更新此次基本块的大小和输入输出地址
//             update_.template UpdateBlockParamsAndCalcGmOffset<x1Format, x2Format, aTrans, bTrans, x1Type, x2Type>(
//                 block_.params_, offset_, mTileIndex, nTileIndex);

//             UpdateBatchOffset(batchIndex, offset_);
//             offsetWorkspaceC_ = pingOffsetC + pongSwitch * baseM_ * baseN_;
//             BasicMMCVFusionCompute(block_.params_.singleCoreM, block_.params_.singleCoreN,
//                                   C2V_PING_FLAG | pongSwitch, V2C_PING_FLAG | pongSwitch);
//             pongSwitch = !pongSwitch;
//             block_.UpdateBlockIndex();
//         }
//     }

//     __aicore__ inline EpilogueParams<yType, scaleType> InitEpilogueParams(uint32_t CurAicM, uint32_t CurAicN)
//     {
//         return EpilogueParams<yType, scaleType>(
//             mmOutGm_,
//             yGm_,
//             biasGmBf16_,
//             biasGmFp16_,
//             biasGmFp32_,
//             scaleGm_,
//             pertokenScaleGm_, // GlobalTensor

//             outFp32Tmp_,
//             vecQueTmp_,
//             biasFp32Tmp_,
//             broadcastFp32Tmp_, // TBuf

//             vecQueSrc_,
//             vecQueOut_,
//             vecQueBias_,
//             vecQueScale_,
//             vecQuePertokenScale_, // TQue

//             CurAicM,
//             CurAicN,
//             subBlockIdx_,
//             ubCalcM_,
//             ubCalcN_,
//             offsetWorkspaceC_,
//             biasDtype_,
//             biasDtypeSize_,
//             isPerTensor_,
//             scaleScalar_,
//             offset_,
//             n_ // 常量
//         );
//     }

//     __aicore__ inline void BasicMMCVFusionCompute(uint32_t CurAicM, uint32_t CurAicN, uint16_t v2cSyncFlag,
//                                                  uint16_t c2vSyncFlag)
//     {
//         if ASCEND_IS_AIC {
//             if (++loop_ > 2) {  // 2表示跳过第一次ping和第一次pong
//                 WaitEvent(v2cSyncFlag);
//             }
//             BasicMMCompute(CurAicM, CurAicN);

//             m_ = tilingData->matmulTiling.M;
//             n_ = tilingData->matmulTiling.N;
//             ka_ = tilingData->matmulTiling.Ka;

//             baseM_ = tilingData->matmulTiling.baseM;
//             baseN_ = tilingData->matmulTiling.baseN;
            
//             x1Format
//             x2Format

//             aTrans
//             bTrans
            
//             LayoutA layoutA = LayoutA::template MakeLayout<ElementA>(m_, ka_);
//             LayoutB layoutB = LayoutB::template MakeLayout<ElementB>(ka_, n_); 
//             LayoutC layoutC = LayoutC::template MakeLayout<ElementC>(m_, n_);

//             constexpr bool ENABLE_UNIT_FLAG = true;
//             constexpr bool ENABLE_SHUFFLE_K = false;

//             using DispatchPolicy = Gemm::MmadAtlasA2Preload<ENABLE_UNIT_FLAG, ENABLE_SHUFFLE_K>;
//             using BlockMmadOpt = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, ATypeMmad, BTypeMmad, CType, void, TileCopy>;
            
//             blockMmad(
//                 gmA[gmOffsetA], layoutA,
//                 gmB[gmOffsetB], layoutB,
//                 gmC[gmOffsetC], layoutC,
//                 gmA[gmOffsetNextA], gmB[gmOffsetNextB],
//                 actualBlockShape, nextActualBlockShape, isFirstBlock, hasNextBlock);
//             NotifyEvent<PIPE_FIX>(c2vSyncFlag);
//         }

//         if ASCEND_IS_AIV {
//             WaitEvent(c2vSyncFlag);
//             auto epilogueParams = InitEpilogueParams(CurAicM, CurAicN);
//             epilogue_.Process(epilogueParams);
//             NotifyEvent<PIPE_MTE2>(v2cSyncFlag);
//         }
//     }

//     __aicore__ inline void BasicMMCompute(uint32_t baseM, uint32_t baseN)
//     {
//         mm_.SetSingleShape(baseM, baseN, ka_);
//         mm_.SetTensorA(xGm_[offset_.offsetA], aTrans);
//         mm_.SetTensorB(weightGm_[offset_.offsetB], bTrans);

//         if (hasBias_ != 0 && biasDtype_ == DT_INT32) {
//             mm_.SetBias(biasGmInt32_[offset_.offsetBias]);
//         }
//         mm_.Iterate();
//         mm_.GetTensorC(mmOutGm_[offsetWorkspaceC_], 0, true);
//     }

//     __aicore__ inline void End()
//     {
//         if ASCEND_IS_AIC {
//             // AIC跳过前两次Wait，也就是一次ping一次pong，这里补上
//             if (loop_ > 0) {  // 大于0表示需要补上开头跳过的ping
//                 WaitEvent(C2V_PING_FLAG);
//             }

//             if (loop_ > 1) {  // 大于1表示需要补上开头跳过的pong
//                 WaitEvent(C2V_PONG_FLAG);
//             }
//             mm_.End();
//         }
//     }

// private:
//     GlobalTensor<x1Type> xGm_;
//     GlobalTensor<x2Type> weightGm_;
//     GlobalTensor<int32_t> biasGmInt32_;
//     GlobalTensor<bfloat16_t> biasGmBf16_;
//     GlobalTensor<half> biasGmFp16_;
//     GlobalTensor<float> biasGmFp32_;
//     GlobalTensor<yType> yGm_;
//     GlobalTensor<scaleType> scaleGm_;
//     GlobalTensor<float> pertokenScaleGm_;
//     GlobalTensor<int32_t> mmOutGm_;

//     TPipe *pipe_;
//     // define the que
//     TQue<QuePosition::VECIN, 1> vecQueSrc_;
//     TQue<QuePosition::VECIN, 1> vecQueScale_;
//     TQue<QuePosition::VECIN, 1> vecQueBias_;
//     TBuf<TPosition::VECCALC> vecQueTmp_;
//     TQue<QuePosition::VECOUT, 1> vecQueOut_;
//     // used when bias type is bf16/fp16/fp32, dequant result should be fp32
//     TBuf<TPosition::VECCALC> biasFp32Tmp_;
//     TBuf<TPosition::VECCALC> outFp32Tmp_;
//     TQue<QuePosition::VECIN, 1> vecQuePertokenScale_;
//     TBuf<TPosition::VECCALC> broadcastFp32Tmp_;

//     scaleType scaleScalar_;

//     // tilling data
//     bool isPerTensor_;
//     uint32_t usedCoreNum_;
//     uint32_t m_;
//     uint32_t n_;
//     uint32_t ka_;
//     uint32_t baseM_;
//     uint32_t baseN_;
//     uint32_t hasBias_;
//     uint32_t biasDtype_ = 0;
//     uint32_t biasDtypeSize_ = 0;
//     uint32_t batch_ = 1;
//     uint32_t batchA_ = 1;
//     uint32_t batchB_ = 1;
//     uint32_t biasThreeDim_;
//     // vector
//     uint32_t ubCalcM_;
//     uint32_t ubCalcN_;
//     uint32_t ubTmpBuffer_;

//     uint32_t blockIdx_;
//     uint32_t subBlockIdx_ = 0;
//     uint64_t offsetWorkspaceC_ = 0;
//     uint64_t loop_ = 0;

//     QuantBatchMatmulV3BaseBlock block_;
//     UPDATE_TYPE update_; // 量化mm或mc2的更新计算大小和地址的接口
//     QBmmBlockOffset offset_;
//     EpilogueType epilogue_;

//     using AMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, x1Type, aTrans>;
//     using BMatmulType = matmul::MatmulType<TPosition::GM, DequantBmm::GetFormat(x2Format), x2Type, bTrans>;
//     using BiasMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;
//     // notice: the TPos of ctype must be ub given by mm api when iterate<false>,
//     // but actually we can move data to gm then to ub.
//     using CMatmulType = matmul::MatmulType<TPosition::VECIN, CubeFormat::ND, int32_t>;
//     matmul::MatmulImpl<AMatmulType, BMatmulType, CMatmulType, BiasMatmulType, MM_DEFAULT_MDL_CFG> mm_;
// };

// }  // namespace AscendC

// #endif  // QUANT_BATCH_MATMUL_V3_PERTOKEN_BASIC_H

/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v3_pertoken_basic.h
 * \brief
 */
#ifndef QUANT_BATCH_MATMUL_V3_PERTOKEN_BASIC_H
#define QUANT_BATCH_MATMUL_V3_PERTOKEN_BASIC_H

#include "quant_batch_matmul_v3_block.h"
#include "quant_batch_matmul_v3_update.h"
#include "quant_batch_matmul_v3_basic_epilogue.h"

// ========== 新增：引入Catlass相关头文件 ==========
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"

namespace AscendC {

// ========== 新增：定义Catlass BlockMmad所需的模板参数 ==========
// 架构标签（根据硬件选择，以Atlas A2为例）
using ArchTag = Catlass::Arch::AtlasA2;
// 启用UNIT_FLAG和SHUFFLE_K优化
constexpr bool ENABLE_UNIT_FLAG = true;
constexpr bool ENABLE_SHUFFLE_K = true;
// DispatchPolicy（匹配Catlass示例中的配置）
using DispatchPolicy = Catlass::Gemm::MmadAtlasA2Preload<ENABLE_UNIT_FLAG, ENABLE_SHUFFLE_K>;

// TileShape配置（根据昇腾A2最佳实践，可根据实际需求调整）
using L1TileShape = Catlass::GemmShape<128, 256, 256>;  // M=128, N=256, K=256
using L0TileShape = Catlass::GemmShape<128, 256, 64>;   // M=128, N=256, K=64

// ========== 新增：自定义TileCopy（适配昇腾A2） ==========
template <class AType, class BType, class CType>
struct TileCopyOpt : public Catlass::Gemm::Tile::TileCopy<ArchTag, AType, BType, CType, void> {
    using Base = Catlass::Gemm::Tile::TileCopy<ArchTag, AType, BType, CType, void>;
    using CopyGmToL1A = typename Base::CopyGmToL1A;
    using CopyGmToL1B = typename Base::CopyGmToL1B;
    using CopyL1ToL0A = typename Base::CopyL1ToL0A;
    using CopyL1ToL0B = typename Base::CopyL1ToL0B;
    using CopyL0CToGm = typename Base::CopyL0CToGm;
};

template<FusedOpType OpType>
struct EpilogueTypeTraits;

template<>
struct EpilogueTypeTraits<FusedOpType::GELU_TANH> {
    using Type = EpilogueDequantGeluTanh;
};

template<>
struct EpilogueTypeTraits<FusedOpType::GELU_ERF> {
    using Type = EpilogueDequantGeluErf;
};

template <TemplateBasicTypeForClass>
class BmmDequantPertokenBasic {
public:
    __aicore__ inline BmmDequantPertokenBasic() {}
    
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR bias, GM_ADDR pertokenScale, GM_ADDR y,
                                GM_ADDR workSpace, const QuantBatchMatmulV3TilingData *__restrict tilingData,
                                TPipe *tPipe)
    {
        blockIdx_ = GetBlockIdx();
        blockIdx_ /= GetTaskRation();
        subBlockIdx_ = GetSubBlockIdx();
        usedCoreNum_ = tilingData->matmulTiling.usedCoreNum;
        if (blockIdx_ >= usedCoreNum_) {
            return;
        }
        pipe_ = tPipe;
        // ========== 修改：移除原matmulImpl初始化，新增Catlass资源初始化 ==========
        // mm_.Init(&(tilingData->matmulTiling), pipe_); // 注释掉原有matmul初始化
        InitCatlassResource();  // 初始化Catlass Resource和BlockMmad

        InitTilingData(tilingData);

        InitGlobalBuffers(x1, x2, scale, bias, pertokenScale, y, workSpace);
        InitLocalBuffers();
        offsetWorkspaceC_ = BUFFER_NUM * blockIdx_ * baseM_ * baseN_;

        block_.Init(tilingData);
        update_.template Init<x1Format, x2Format, aTrans, bTrans, x1Type, x2Type>(&tilingData->matmulTiling, block_.params_);
        loop_ = 0;  // all_gather_quant_batch_mat_mul.h循环调Init和Process，管理CV同步的计数器每次都要清零
    }

    __aicore__ inline void UpdateBatchOffset(uint64_t batchIndex, QBmmBlockOffset &offset)
    {
        uint64_t batchAOffset = batchIndex % batchA_;
        uint64_t batchBOffset = batchIndex % batchB_;
        uint64_t batchCOffset = batchIndex;
        offset.offsetA = offset.offsetA + batchAOffset * ka_ * m_;
        offset.offsetB = offset.offsetB + batchBOffset * ka_ * n_;
        offset.offsetC = offset.offsetC + batchCOffset * m_ * n_;
        if (biasThreeDim_) {
            offset.offsetBias = offset.offsetBias + batchCOffset * n_;
        }
    }

    __aicore__ inline void Process()
    {
        if (blockIdx_ >= usedCoreNum_) {
            return;
        }
        // 带batch场景只需要在最开始初始化offsetWorkspaceC_和控制同步的loop
        bool pongSwitch = false;
        offsetWorkspaceC_ = BUFFER_NUM * blockIdx_ * baseM_ * baseN_;
        loop_ = 0;
        uint64_t pingOffsetC = offsetWorkspaceC_;
        for (uint64_t batchIndex = 0; batchIndex < batch_; batchIndex++) {
            bool reverse = true;
            // 首块计算，兼容无L2cache切分场景，减少scalar计算
            block_.InitFirstTileBlockIndex();
            OneTileCompute(0, 0, pingOffsetC, batchIndex, pongSwitch);

            for (uint64_t mTileIndex = 0; mTileIndex < block_.params_.mTileCntL2; mTileIndex++) {
                reverse = !reverse;
                for (uint64_t nTileIndexTemp = 0; nTileIndexTemp < block_.params_.nTileCntL2; nTileIndexTemp++) {
                    uint64_t nTileIndex = reverse ? (block_.params_.nTileCntL2 - nTileIndexTemp - 1) : nTileIndexTemp;
                    if (mTileIndex > 0 || nTileIndex > 0) {  // 跳过首块
                        block_.UpdateBlockCnt(mTileIndex, nTileIndex);
                        block_.InitBlockIndex();
                        OneTileCompute(mTileIndex, nTileIndex, pingOffsetC, batchIndex, pongSwitch);
                    }
                }
            }
        }

        End();
    }

    __aicore__ inline UPDATE_TYPE &GetUpdateObj()
    {
        return update_;
    }

private:
    // ========== 新增：初始化Catlass资源 ==========
    __aicore__ inline void InitCatlassResource() {
        // 初始化Catlass架构资源
        resource_ = Catlass::Arch::Resource<ArchTag>();
        // 初始化BlockMmad（核心计算组件）
        blockMmad_ = BlockMmadType(resource_);
    }

    __aicore__ inline void InitTilingData(const QuantBatchMatmulV3TilingData *tilingData)
    {
        isPerTensor_ = tilingData->params.isPerTensor;
        m_ = tilingData->matmulTiling.M;
        n_ = tilingData->matmulTiling.N;
        ka_ = tilingData->matmulTiling.Ka;

        baseM_ = tilingData->matmulTiling.baseM;
        baseN_ = tilingData->matmulTiling.baseN;
        batchA_ = tilingData->params.batchA;
        batchB_ = tilingData->params.batchB;
        batch_ = tilingData->params.batchC;
        biasThreeDim_ = tilingData->params.biasThreeDim;

        hasBias_ = tilingData->matmulTiling.isBias;
        biasDtype_ = tilingData->params.biasDtype;
        if (biasDtype_ == DT_INT32 || biasDtype_ == DT_FLOAT) {
            biasDtypeSize_ = sizeof(int32_t);
        } else {
            biasDtypeSize_ = sizeof(half);
        }

        ubCalcM_ = tilingData->params.ubCalcM;
        ubCalcN_ = tilingData->params.ubCalcN;
        ubTmpBuffer_ = tilingData->params.needUbBuffer;

        // ========== 新增：初始化Catlass GemmType（映射原矩阵格式） ==========
        using ElementA = x1Type;
        using ElementB = x2Type;
        using ElementC = int32_t;  // 原mmOutGm_是int32类型
        
        // 映射原转置/格式到Catlass Layout
        using LayoutA = std::conditional_t<aTrans, Catlass::layout::ColumnMajor, Catlass::layout::RowMajor>;
        using LayoutB = std::conditional_t<bTrans, Catlass::layout::ColumnMajor, Catlass::layout::RowMajor>;
        using LayoutC = Catlass::layout::RowMajor;  // 输出格式固定为行优先
        
        // 定义GemmType（Catlass核心类型）
        using AType = Catlass::Gemm::GemmType<ElementA, LayoutA>;
        using BType = Catlass::Gemm::GemmType<ElementB, LayoutB>;
        using CType = Catlass::Gemm::GemmType<ElementC, LayoutC>;
        
        // 定义BlockMmad类型（匹配Catlass示例）
        using TileCopy = TileCopyOpt<AType, BType, CType>;
        BlockMmadType = Catlass::Gemm::Block::BlockMmad<
            DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType, void, TileCopy>;
    }

    __aicore__ inline void InitGlobalBuffers(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR bias, GM_ADDR pertokenScale,
                                             GM_ADDR y, GM_ADDR workSpace)
    {
        if (isPerTensor_) {
            scaleScalar_ = *((__gm__ scaleType *)scale);
        }
        xGm_.SetGlobalBuffer((__gm__ x1Type *)x1);
        weightGm_.SetGlobalBuffer((__gm__ x2Type *)x2);
        if (m_ <= baseM_) {
            weightGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        if (hasBias_ != 0U) {
            if (biasDtype_ == DT_BF16) {
                biasGmBf16_.SetGlobalBuffer((__gm__ bfloat16_t *)bias);
            } else if (biasDtype_ == DT_FLOAT16) {
                biasGmFp16_.SetGlobalBuffer((__gm__ half *)bias);
            } else if (biasDtype_ == DT_FLOAT) {
                biasGmFp32_.SetGlobalBuffer((__gm__ float *)bias);
            } else {
                biasGmInt32_.SetGlobalBuffer((__gm__ int32_t *)bias);
            }
        }
        yGm_.SetGlobalBuffer((__gm__ yType *)y);
        scaleGm_.SetGlobalBuffer((__gm__ scaleType *)scale);
        pertokenScaleGm_.SetGlobalBuffer((__gm__ float *)pertokenScale);
        mmOutGm_.SetGlobalBuffer((__gm__ int32_t *)workSpace, BUFFER_NUM * usedCoreNum_ * baseM_ * baseN_);
    }

    __aicore__ inline void InitLocalBuffers()
    {
        pipe_->InitBuffer(vecQueSrc_, BUFFER_NUM, ubCalcM_ * ubCalcN_ * sizeof(int32_t));
        pipe_->InitBuffer(vecQueTmp_, ubTmpBuffer_);
        pipe_->InitBuffer(vecQueOut_, BUFFER_NUM, ubCalcM_ * ubCalcN_ * sizeof(yType));
        if (biasDtype_ != DT_INT32) {
            pipe_->InitBuffer(biasFp32Tmp_, ubCalcN_ * sizeof(float));
            pipe_->InitBuffer(vecQueBias_, BUFFER_NUM, ubCalcN_ * biasDtypeSize_);
        }
        if (!isPerTensor_) {
            pipe_->InitBuffer(vecQueScale_, BUFFER_NUM, ubCalcN_ * sizeof(scaleType));
        }
        pipe_->InitBuffer(outFp32Tmp_, ubCalcM_ * ubCalcN_ * sizeof(float));
        pipe_->InitBuffer(vecQuePertokenScale_, BUFFER_NUM, DequantBmm::Align(ubCalcM_, 8U) * sizeof(float));
        pipe_->InitBuffer(broadcastFp32Tmp_, ubCalcM_ * ubCalcN_ * sizeof(float));
    }

    __aicore__ inline void OneTileCompute(uint64_t mTileIndex, uint64_t nTileIndex, uint64_t pingOffsetC,
                                          uint64_t batchIndex, bool &pongSwitch)
    {
        for (uint64_t j = 0; j < block_.realRound_; j++) {
            // 更新此次基本块的大小和输入输出地址
            update_.template UpdateBlockParamsAndCalcGmOffset<x1Format, x2Format, aTrans, bTrans, x1Type, x2Type>(
                block_.params_, offset_, mTileIndex, nTileIndex);

            UpdateBatchOffset(batchIndex, offset_);
            offsetWorkspaceC_ = pingOffsetC + pongSwitch * baseM_ * baseN_;
            BasicMMCVFusionCompute(block_.params_.singleCoreM, block_.params_.singleCoreN,
                                  C2V_PING_FLAG | pongSwitch, V2C_PING_FLAG | pongSwitch);
            pongSwitch = !pongSwitch;
            block_.UpdateBlockIndex();
        }
    }

    __aicore__ inline EpilogueParams<yType, scaleType> InitEpilogueParams(uint32_t CurAicM, uint32_t CurAicN)
    {
        return EpilogueParams<yType, scaleType>(
            mmOutGm_,
            yGm_,
            biasGmBf16_,
            biasGmFp16_,
            biasGmFp32_,
            scaleGm_,
            pertokenScaleGm_, // GlobalTensor

            outFp32Tmp_,
            vecQueTmp_,
            biasFp32Tmp_,
            broadcastFp32Tmp_, // TBuf

            vecQueSrc_,
            vecQueOut_,
            vecQueBias_,
            vecQueScale_,
            vecQuePertokenScale_, // TQue

            CurAicM,
            CurAicN,
            subBlockIdx_,
            ubCalcM_,
            ubCalcN_,
            offsetWorkspaceC_,
            biasDtype_,
            biasDtypeSize_,
            isPerTensor_,
            scaleScalar_,
            offset_,
            n_ // 常量
        );
    }

    __aicore__ inline void BasicMMCVFusionCompute(uint32_t CurAicM, uint32_t CurAicN, uint16_t v2cSyncFlag,
                                                 uint16_t c2vSyncFlag)
    {
        if ASCEND_IS_AIC {
            if (++loop_ > 2) {  // 2表示跳过第一次ping和第一次pong
                WaitEvent(v2cSyncFlag);
            }
            BasicMMCompute(CurAicM, CurAicN);  // 调用修改后的BasicMMCompute
            NotifyEvent<PIPE_FIX>(c2vSyncFlag);
        }

        if ASCEND_IS_AIV {
            WaitEvent(c2vSyncFlag);
            auto epilogueParams = InitEpilogueParams(CurAicM, CurAicN);
            epilogue_.Process(epilogueParams);
            NotifyEvent<PIPE_MTE2>(v2cSyncFlag);
        }
    }

    // ========== 核心修改：替换BasicMMCompute为BlockMmad调用 ==========
    __aicore__ inline void BasicMMCompute(uint32_t baseM, uint32_t baseN)
    {
        // 1. 定义Catlass所需的类型别名（匹配InitTilingData中的定义）
        using ElementA = x1Type;
        using ElementB = x2Type;
        using ElementC = int32_t;
        using LayoutA = std::conditional_t<aTrans, Catlass::layout::ColumnMajor, Catlass::layout::RowMajor>;
        using LayoutB = std::conditional_t<bTrans, Catlass::layout::ColumnMajor, Catlass::layout::RowMajor>;
        using LayoutC = Catlass::layout::RowMajor;
        using AType = Catlass::Gemm::GemmType<ElementA, LayoutA>;
        using BType = Catlass::Gemm::GemmType<ElementB, LayoutB>;
        using CType = Catlass::Gemm::GemmType<ElementC, LayoutC>;

        // 2. 构造Gemm坐标（问题形状和块形状）
        Catlass::GemmCoord problemShape(m_, n_, ka_);  // 全局矩阵形状
        Catlass::GemmCoord actualBlockShape(baseM, baseN, ka_);  // 当前核计算的块形状

        // 3. 构造GlobalTensor（映射原地址和偏移）
        Catlass::AscendC::GlobalTensor<ElementA> gmA(xGm_.GetGlobalBuffer() + offset_.offsetA);
        Catlass::AscendC::GlobalTensor<ElementB> gmB(weightGm_.GetGlobalBuffer() + offset_.offsetB);
        Catlass::AscendC::GlobalTensor<ElementC> gmC(mmOutGm_.GetGlobalBuffer() + offsetWorkspaceC_);

        // 4. 构造Layout（匹配矩阵格式和转置）
        LayoutA layoutA = LayoutA::template MakeLayout<ElementA>(m_, ka_);
        LayoutB layoutB = LayoutB::template MakeLayout<ElementB>(ka_, n_);
        LayoutC layoutC = LayoutC::template MakeLayout<ElementC>(baseM, baseN);

        // 5. BlockMmad参数配置（无next block场景）
        bool isFirstBlock = true;
        bool hasNextBlock = false;
        Catlass::GemmCoord nextActualBlockShape(0, 0, 0);
        Catlass::AscendC::GlobalTensor<ElementA> gmNextBlockA(nullptr);
        Catlass::AscendC::GlobalTensor<ElementB> gmNextBlockB(nullptr);

        // 6. 调用BlockMmad核心计算（替代原mm_.Iterate()）
        blockMmad_(
            gmA, layoutA,
            gmB, layoutB,
            gmC, layoutC,
            gmNextBlockA, gmNextBlockB,
            actualBlockShape, nextActualBlockShape,
            isFirstBlock, hasNextBlock
        );

        // 7. 兼容原有bias处理（int32 bias）
        if (hasBias_ != 0 && biasDtype_ == DT_INT32) {
            // 此处可扩展：将bias整合到BlockMmad的计算中，或保持原有bias叠加逻辑
            // 简易方案：在BlockMmad计算后叠加bias（如需高性能可修改BlockMmad支持bias）
            AddInt32Bias(gmC, biasGmInt32_.GetGlobalBuffer() + offset_.offsetBias, baseM, baseN);
        }
    }

    // ========== 新增：辅助函数 - 叠加int32 bias ==========
    __aicore__ inline void AddInt32Bias(Catlass::AscendC::GlobalTensor<int32_t> &gmC, 
                                       __gm__ int32_t *biasPtr, uint32_t m, uint32_t n) {
        for (uint32_t i = 0; i < m; i++) {
            for (uint32_t j = 0; j < n; j++) {
                gmC[i * n + j] += biasPtr[j];
            }
        }
    }

    __aicore__ inline void End()
    {
        if ASCEND_IS_AIC {
            // AIC跳过前两次Wait，也就是一次ping一次pong，这里补上
            if (loop_ > 0) {  // 大于0表示需要补上开头跳过的ping
                WaitEvent(C2V_PING_FLAG);
            }

            if (loop_ > 1) {  // 大于1表示需要补上开头跳过的pong
                WaitEvent(C2V_PONG_FLAG);
            }
            // ========== 修改：移除原mm_.End()，新增BlockMmad清理 ==========
            // mm_.End(); 
            blockMmad_.~BlockMmadType(); // 清理BlockMmad资源
        }
    }

private:
    // ========== 新增：Catlass相关成员 ==========
    Catlass::Arch::Resource<ArchTag> resource_;  // Catlass架构资源
    using BlockMmadType = typename Catlass::Gemm::Block::BlockMmadBase;  // 占位，实际类型在InitTilingData中初始化
    BlockMmadType blockMmad_;  // BlockMmad实例

    // 原有成员（保持不变）
    GlobalTensor<x1Type> xGm_;
    GlobalTensor<x2Type> weightGm_;
    GlobalTensor<int32_t> biasGmInt32_;
    GlobalTensor<bfloat16_t> biasGmBf16_;
    GlobalTensor<half> biasGmFp16_;
    GlobalTensor<float> biasGmFp32_;
    GlobalTensor<yType> yGm_;
    GlobalTensor<scaleType> scaleGm_;
    GlobalTensor<float> pertokenScaleGm_;
    GlobalTensor<int32_t> mmOutGm_;

    TPipe *pipe_;
    // define the que
    TQue<QuePosition::VECIN, 1> vecQueSrc_;
    TQue<QuePosition::VECIN, 1> vecQueScale_;
    TQue<QuePosition::VECIN, 1> vecQueBias_;
    TBuf<TPosition::VECCALC> vecQueTmp_;
    TQue<QuePosition::VECOUT, 1> vecQueOut_;
    // used when bias type is bf16/fp16/fp32, dequant result should be fp32
    TBuf<TPosition::VECCALC> biasFp32Tmp_;
    TBuf<TPosition::VECCALC> outFp32Tmp_;
    TQue<QuePosition::VECIN, 1> vecQuePertokenScale_;
    TBuf<TPosition::VECCALC> broadcastFp32Tmp_;

    scaleType scaleScalar_;

    // tilling data
    bool isPerTensor_;
    uint32_t usedCoreNum_;
    uint32_t m_;
    uint32_t n_;
    uint32_t ka_;
    uint32_t baseM_;
    uint32_t baseN_;
    uint32_t hasBias_;
    uint32_t biasDtype_ = 0;
    uint32_t biasDtypeSize_ = 0;
    uint32_t batch_ = 1;
    uint32_t batchA_ = 1;
    uint32_t batchB_ = 1;
    uint32_t biasThreeDim_;
    // vector
    uint32_t ubCalcM_;
    uint32_t ubCalcN_;
    uint32_t ubTmpBuffer_;

    uint32_t blockIdx_;
    uint32_t subBlockIdx_ = 0;
    uint64_t offsetWorkspaceC_ = 0;
    uint64_t loop_ = 0;

    QuantBatchMatmulV3BaseBlock block_;
    UPDATE_TYPE update_; // 量化mm或mc2的更新计算大小和地址的接口
    QBmmBlockOffset offset_;
    EpilogueType epilogue_;

    // ========== 注释掉原有matmulImpl相关成员 ==========
    // using AMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, x1Type, aTrans>;
    // using BMatmulType = matmul::MatmulType<TPosition::GM, DequantBmm::GetFormat(x2Format), x2Type, bTrans>;
    // using BiasMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;
    // using CMatmulType = matmul::MatmulType<TPosition::VECIN, CubeFormat::ND, int32_t>;
    // matmul::MatmulImpl<AMatmulType, BMatmulType, CMatmulType, BiasMatmulType, MM_DEFAULT_MDL_CFG> mm_;
};

}  // namespace AscendC

#endif  // QUANT_BATCH_MATMUL_V3_PERTOKEN_BASIC_H