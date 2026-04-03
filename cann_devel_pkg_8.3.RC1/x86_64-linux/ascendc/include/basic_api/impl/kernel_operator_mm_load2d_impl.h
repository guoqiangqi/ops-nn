/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file kernel_operator_mm_load2d_impl.h
 * \brief
 */
#ifndef ASCENDC_MODULE_OPERATOR_MM_LOAD2D_H
#define ASCENDC_MODULE_OPERATOR_MM_LOAD2D_H
#include "kernel_struct_mm.h"

namespace AscendC {
/* **************************************************************************************************
 * LoadData 2d                                             *
 * ************************************************************************************************* */
/*
 * @ingroup DataLoad
 * @brief Cube data loading
 * @param [out] dstLocal output LocalTensor
 * @param [in] srcLocal input LocalTensor
 * @param [in] loadDataParams.startIndex Fractal matrix ID
 * @param [in] loadDataParams.repeatTimes repeat times
 * @param [in] loadDataParams.srcStride src block stride
 * @param [in] loadDataParams.sid SMMU SID
 * @param [in] loadDataParams.dstGap interval between the previous tail and the next fractal head
 * @param [in] loadDataParams.ifTranspose enable parameters of transpose function
 */
template <typename T>
__aicore__ inline void LoadDataImpl(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal,
    const LoadData2DParams& loadDataParams)
{
#if ASCENDC_CPU_DEBUG
    if (!CheckFuncLoadData2d(dstLocal, srcLocal, loadDataParams, "LoadData with LoadData2DParams")) {
        ASCENDC_REPORT_CHECK_ERROR("LoadData with LoadData2DParams", KernelFuncType::NONE_MODE);
    }
#endif
    CheckTensorPos<T>(srcLocal, Hardware::L1, "srcLocal", "A1 / B1", "LoadData with LoadData2DParams");
    CheckTensorAlign<T>(srcLocal, ONE_BLK_SIZE, "srcLocal", "LoadData with LoadData2DParams");
    CheckTensorAlign<T>(dstLocal, VALUE_512, "dstLocal", "LoadData with LoadData2DParams");
    const Hardware dstScope = GetPhyType((TPosition)dstLocal.GetPosition());
    if (dstScope == Hardware::L0A) {
        LoadData2DL12L0ACal((__ca__ PrimT<T>*)dstLocal.GetPhyAddr(),
                            (__cbuf__ PrimT<T>*)srcLocal.GetPhyAddr(), loadDataParams);
    } else if (dstScope == Hardware::L0B) {
        LoadData2DL12L0BCal((__cb__ PrimT<T>*)dstLocal.GetPhyAddr(),
                            (__cbuf__ PrimT<T>*)srcLocal.GetPhyAddr(), loadDataParams);
    } else {
        ASCENDC_CHECK_TPOSITION(false, "dstLocal", "A2 / B2",
            "LoadData with LoadData2DParams",
            ConstDefiner::Instance().logicNameMap.at(static_cast<uint8_t>(dstLocal.GetPosition())));
    }
}

template <typename T>
__aicore__ inline __inout_pipe__(MTE2) void LoadDataImpl(const LocalTensor<T>& dstLocal,
    const GlobalTensor<T>& srcLocal, const LoadData2DParams& loadDataParams)
{
#if ASCENDC_CPU_DEBUG
    if (!CheckFuncLoadData2d(dstLocal, srcLocal, loadDataParams, "LoadData with LoadData2DParams")) {
        ASCENDC_REPORT_CHECK_ERROR("LoadData with LoadData2DParams", KernelFuncType::NONE_MODE);
    }
#endif
    const Hardware dstScope = GetPhyType((TPosition)dstLocal.GetPosition());
    if (dstScope == Hardware::L0A) {
        CheckTensorAlign<T>(dstLocal, VALUE_512, "dstLocal", "LoadData with LoadData2DParams");
        LoadData2DGM2L0ACal((__ca__ PrimT<T>*)dstLocal.GetPhyAddr(),
                            (__gm__ PrimT<T>*)srcLocal.GetPhyAddr(), loadDataParams);
    } else if (dstScope == Hardware::L0B) {
        CheckTensorAlign<T>(dstLocal, VALUE_512, "dstLocal", "LoadData with LoadData2DParams");
        LoadData2DGM2L0BCal((__cb__ PrimT<T>*)dstLocal.GetPhyAddr(),
                            (__gm__ PrimT<T>*)srcLocal.GetPhyAddr(), loadDataParams);
    } else if (dstScope == Hardware::L1) {
        CheckTensorAlign<T>(dstLocal, ONE_BLK_SIZE, "dstLocal",
            "LoadData with LoadData2DParams");
        LoadData2DGM2L1Cal((__cbuf__ PrimT<T>*)dstLocal.GetPhyAddr(),
                           (__gm__ PrimT<T>*)srcLocal.GetPhyAddr(), loadDataParams);
    } else {
        ASCENDC_CHECK_TPOSITION(false, "dstLocal", "A1 / B1 / A2 / B2",
            "LoadData with LoadData2DParams",
            ConstDefiner::Instance().logicNameMap.at(static_cast<uint8_t>(dstLocal.GetPosition())));
    }
}

/* **************************************************************************************************
 * LoadData 2d with transpose                                             *
 * ************************************************************************************************* */
/*
 * @ingroup DataLoad
 * @brief Cube data loading
 * @param [out] dstLocal output LocalTensor
 * @param [in] srcLocal input LocalTensor
 * @param [in] loadDataParams.startIndex Fractal matrix ID in unit of fractal nums depending on dtype
 * @param [in] loadDataParams.repeatTimes repeat times
 * @param [in] loadDataParams.srcStride src block stride in unit of fractal nums depending on dtype
 * @param [in] loadDataParams.dstGap interval between the previous tail and the next fractal head in unit of one 512byte
 * fractal
 * @param [in] loadDataParams.dstFracGap dst fractal gap in unit of one 512byte fractal
 */
template <typename T>
__aicore__ inline void LoadDataWithTransposeImpl(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal,
    const LoadData2dTransposeParams& loadDataParams)
{
#if ASCENDC_CPU_DEBUG
    if (!CheckFuncLoadDataTranspose(dstLocal, srcLocal, loadDataParams, "LoadDataWithTranspose")) {
        ASCENDC_REPORT_CHECK_ERROR("LoadDataWithTranspose with LoadData2dTransposeParams", KernelFuncType::NONE_MODE);
    }
#endif
    CheckTensorAlign<T>(srcLocal, ONE_BLK_SIZE, "srcLocal", "LoadDataWithTranspose"); // L1 32B align
#if __NPU_ARCH__ != 3102
    CheckTensorAlign<T>(dstLocal, VALUE_512, "dstLocal", "LoadDataWithTranspose");    // L0A/L0B 512B align
#endif
    CheckTensorPos<T>(srcLocal, Hardware::L1, "srcLocal", "A1 / B1", "LoadDataWithTranspose");
    const Hardware dstScope = GetPhyType((TPosition)dstLocal.GetPosition());
    if (dstScope == Hardware::L0A) {
        LoadData2DL12L0ATransposeCal((__ca__ PrimT<T>*)dstLocal.GetPhyAddr(),
            (__cbuf__ PrimT<T>*)srcLocal.GetPhyAddr(),
            loadDataParams);
    } else if (dstScope == Hardware::L0B) {
        LoadData2DL12L0BTransposeCal((__cb__ PrimT<T>*)dstLocal.GetPhyAddr(),
            (__cbuf__ PrimT<T>*)srcLocal.GetPhyAddr(),
            loadDataParams);
    } else {
        ASCENDC_CHECK_TPOSITION(false, "dstLocal", "A2/B2","LoadDataWithTranspose with LoadData2dTransposeParams",
            ConstDefiner::Instance().logicNameMap.at(static_cast<uint8_t>(dstLocal.GetPosition())));
    }
}

/*
 * @ingroup DataLoad
 * @brief Cube data loading
 * @param [out] dstLocal output LocalTensor
 * @param [in] srcLocal input LocalTensor
 * @param [in] loadDataParams.startIndex Fractal matrix ID in unit of one 512byte fractal
 * @param [in] loadDataParams.repeatTimes repeat times
 * @param [in] loadDataParams.srcStride src block stride in unit of one 512byte fractal
 * @param [in] loadDataParams.dstGap interval between the previous tail and the next fractal head in unit of one 512byte
 * fractal
 * @param [in] loadDataParams.dstFracGap dst fractal gap in unit of one 512byte fractal
 * @param [in] loadDataParams.srcFracGap src fractal gap in unit of one 512byte fractal
 */
template <typename T>
__aicore__ inline void LoadDataWithTransposeImpl(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal,
    const LoadData2dTransposeParamsV2& loadDataParams)
{
#if ASCENDC_CPU_DEBUG
    if (!CheckFuncLoadDataTranspose(dstLocal, srcLocal, loadDataParams, "LoadDataWithTranspose")) {
        ASCENDC_REPORT_CHECK_ERROR("LoadDataWithTranspose with LoadData2dTransposeParamsV2", KernelFuncType::NONE_MODE);
    }
#endif
    CheckTensorAlign<T>(srcLocal, ONE_BLK_SIZE, "srcLocal", "LoadDataWithTranspose"); // L1 32B align
#if __NPU_ARCH__ != 3102
    CheckTensorAlign<T>(dstLocal, VALUE_512, "dstLocal", "LoadDataWithTranspose");          // L0A/L0B 512B align
#endif
    CheckTensorPos<T>(srcLocal, Hardware::L1, "srcLocal", "A1 / B1", "LoadDataWithTranspose");
    const Hardware dstScope = GetPhyType((TPosition)dstLocal.GetPosition());
    if (dstScope == Hardware::L0B) {
        LoadData2DL12L0BTransposeCal((__cb__ PrimT<T>*)dstLocal.GetPhyAddr(),
            (__cbuf__ PrimT<T>*)srcLocal.GetPhyAddr(),
            loadDataParams);
    } else {
        ASCENDC_CHECK_TPOSITION(false, "dstLocal", "B2", "LoadDataWithTranspose with LoadData2dTransposeParamsV2",
            ConstDefiner::Instance().logicNameMap.at(static_cast<uint8_t>(dstLocal.GetPosition())));
    }
}

/* **************************************************************************************************
 * LoadData 2dV2                                             *
 * ************************************************************************************************* */
/*
 * @ingroup DataLoad
 * @brief Cube data loading
 * @param [out] dstLocal output LocalTensor
 * @param [in] srcLocal input LocalTensor/GlobalTensor
 * @param [in] loadDataParams.mStartPosition m start position
 * @param [in] loadDataParams.kStartPosition k start position
 * @param [in] loadDataParams.srcStride src block stride
 * @param [in] loadDataParams.dstStride dst block stride
 * @param [in] loadDataParams.mStep m step
 * @param [in] loadDataParams.kStep k step
 * @param [in] loadDataParams.sid SMMU SID
 * @param [in] loadDataParams.ifTranspose enable parameters of transpose function
 */
template <typename T>
__aicore__ inline void LoadDataImpl(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal,
    const LoadData2DParamsV2& loadDataParams)
{
#if ASCENDC_CPU_DEBUG
    if (!CheckFuncLoadData2dv2(dstLocal, srcLocal, loadDataParams, "LoadData with LoadData2DParamsV2")) {
        ASCENDC_REPORT_CHECK_ERROR("LoadData with LoadData2DParamsV2", KernelFuncType::NONE_MODE);
    }
#endif
    CheckTensorPos<T>(srcLocal, Hardware::L1, "srcLocal", "A1 / B1",
        "LoadData with LoadData2DParamsV2");
    const Hardware dstScope = GetPhyType((TPosition)dstLocal.GetPosition());
    if (dstScope == Hardware::L0A) {
        LoadData2DL12L0ACal((__ca__ PrimT<T>*)dstLocal.GetPhyAddr(),
                            (__cbuf__ PrimT<T>*)srcLocal.GetPhyAddr(), loadDataParams);
    } else if (dstScope == Hardware::L0B) {
        LoadData2DL12L0BCal((__cb__ PrimT<T>*)dstLocal.GetPhyAddr(),
                            (__cbuf__ PrimT<T>*)srcLocal.GetPhyAddr(), loadDataParams);
    } else {
        ASCENDC_CHECK_TPOSITION(false, "dstLocal", "A2 / B2",
            "LoadData with LoadData2DParamsV2",
            ConstDefiner::Instance().logicNameMap.at(static_cast<uint8_t>(dstLocal.GetPosition())));
    }
}

#if defined(__DAV_C310__) || defined(__DAV_310R6__) || (__NPU_ARCH__ == 5102)
template <typename T, typename U>
__aicore__ inline void LoadDataImpl(const LocalTensor<U>& dstLocal, const LocalTensor<T>& srcLocal,
    const LocalTensor<fp8_e8m0_t>& srcMxLocal, const LoadData2DParamsV2& loadDataParams,
    const LoadData2DMxParams& loadMxDataParams)
{
    CheckTensorPos<T>(srcLocal, Hardware::L1, "srcLocal", "A1 / B1",
        "LoadData with LoadData2DParamsV2");
    const Hardware dstScope = GetPhyType((TPosition)dstLocal.GetPosition());
    if (dstScope == Hardware::L0A) {
        LoadData2DL12L0ACal((__ca__ PrimT<U>*)dstLocal.GetPhyAddr(), (__cbuf__ PrimT<T>*)srcLocal.GetPhyAddr(),
            (__cbuf__ fp8_e8m0_t*)srcMxLocal.GetPhyAddr(), loadDataParams, loadMxDataParams);
    } else if (dstScope == Hardware::L0B) {
        LoadData2DL12L0BCal((__cb__ PrimT<U>*)dstLocal.GetPhyAddr(), (__cbuf__ PrimT<T>*)srcLocal.GetPhyAddr(),
            (__cbuf__ fp8_e8m0_t*)srcMxLocal.GetPhyAddr(), loadDataParams, loadMxDataParams);
    } else {
        ASSERT(false);
    }
}
#endif

template <typename T>
__aicore__ inline __inout_pipe__(MTE2) void LoadDataImpl(const LocalTensor<T>& dstLocal,
    const GlobalTensor<T>& srcLocal, const LoadData2DParamsV2& loadDataParams)
{
#if ASCENDC_CPU_DEBUG
    if (!CheckFuncLoadData2dv2(dstLocal, srcLocal, loadDataParams, "LoadData with LoadData2DParamsV2")) {
        ASCENDC_REPORT_CHECK_ERROR("LoadData with LoadData2DParamsV2", KernelFuncType::NONE_MODE);
    }
#endif
    const Hardware dstScope = GetPhyType((TPosition)dstLocal.GetPosition());
#if defined(__DAV_C310__) || defined(__DAV_310R6__) || (__NPU_ARCH__ == 5102)
    const uint8_t cacheMode = ExtractCacheMode(srcLocal);
    if (dstScope == Hardware::L0A) {
        LoadData2DGM2L0ACal((__ca__ PrimT<T>*)dstLocal.GetPhyAddr(),
                            (__gm__ PrimT<T>*)srcLocal.GetPhyAddr(), loadDataParams, cacheMode);
    } else if (dstScope == Hardware::L0B) {
        LoadData2DGM2L0BCal((__cb__ PrimT<T>*)dstLocal.GetPhyAddr(),
                            (__gm__ PrimT<T>*)srcLocal.GetPhyAddr(), loadDataParams, cacheMode);
    } else if (dstScope == Hardware::L1) {
        LoadData2DGM2L1Cal((__cbuf__ PrimT<T>*)dstLocal.GetPhyAddr(),
                           (__gm__ PrimT<T>*)srcLocal.GetPhyAddr(), loadDataParams, cacheMode);
    } else {
        ASCENDC_CHECK_TPOSITION(false, "dstLocal", "A1 / B1 / A2 / B2",
            "LoadData with LoadData2DParamsV2",
            ConstDefiner::Instance().logicNameMap.at(static_cast<uint8_t>(dstLocal.GetPosition())));
    }
#else
    if (dstScope == Hardware::L0A) {
        LoadData2DGM2L0ACal((__ca__ PrimT<T>*)dstLocal.GetPhyAddr(),
                            (__gm__ PrimT<T>*)srcLocal.GetPhyAddr(), loadDataParams);
    } else if (dstScope == Hardware::L0B) {
        LoadData2DGM2L0BCal((__cb__ PrimT<T>*)dstLocal.GetPhyAddr(),
                            (__gm__ PrimT<T>*)srcLocal.GetPhyAddr(), loadDataParams);
    } else if (dstScope == Hardware::L1) {
        LoadData2DGM2L1Cal((__cbuf__ PrimT<T>*)dstLocal.GetPhyAddr(),
                           (__gm__ PrimT<T>*)srcLocal.GetPhyAddr(), loadDataParams);
    } else {
        ASCENDC_CHECK_TPOSITION(false, "dstLocal", "A1 / B1 / A2 / B2",
            "LoadData with LoadData2DParamsV2",
            ConstDefiner::Instance().logicNameMap.at(static_cast<uint8_t>(dstLocal.GetPosition())));
    }
#endif
}
} // namespace AscendC
#endif // ASCENDC_MODULE_OPERATOR_MM_LOAD2D_H