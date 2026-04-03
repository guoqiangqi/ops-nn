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
 * \file kernel_acte_data_copy_two_dim_3101_gm_l1.h
 * \brief
 */
#ifndef IMPL_AICORE_ACTE_API_KERNEL_ACTE_DATA_COPY_TWO_DIM_3101_GM_L1_H
#define IMPL_AICORE_ACTE_API_KERNEL_ACTE_DATA_COPY_TWO_DIM_3101_GM_L1_H

#include "kernel_acte_data_copy_utils.h"

namespace AscendC {
namespace ACTE {

class DataCopyTwoDim3101GM2L1 {
public:
    template <typename T, typename U, const DataCopyConfig& config>
    __aicore__ inline void Run(const T& dst, const U& src) {
        auto params = GenDataCopyParams<T, U, config>(dst, src);
        DataCopyImpl<T, U, decltype(params), config>(dst, src, params);
    }

private:
    template <typename T, typename U, const DataCopyConfig& config>
    __aicore__ inline constexpr void CheckTemplate()
    {
        using srcType = typename U::LiteType;
        using dstType = typename T::LiteType;
        static_assert(is_layout_v<GetLayoutType<T>>, "dst data type only supports layout type.");
        static_assert(is_layout_v<GetLayoutType<U>>, "src data type only supports layout type.");
        static_assert(GetLayoutRank<T> == TWO_DIM_DATA, "The dimension of dst shape is not two-dimensional.");
        static_assert(GetLayoutRank<U> == TWO_DIM_DATA, "The dimension of src shape is not two-dimensional.");

        static_assert(Std::is_same_v<srcType, dstType>, "The source data and target data have inconsistent data types.");
#if defined(__NPU_ARCH__ ) && __NPU_ARCH__ == 3101
        static_assert(Std::is_one_of_v<srcType, bfloat16_t, half, float, int16_t, int32_t, int8_t, uint16_t, uint32_t, uint8_t>,
            "The source data type is not supported.");
#endif
    }

    template <typename T>
    __aicore__ inline uint8_t GetCacheMode(const GlobalTensor<T>& tensor) {
        if constexpr (__NPU_ARCH__ == ArchVersion::V3101) {
            return ExtractCacheMode(tensor);
        } else {
            return 0;
        }
    }

    template <typename T, typename U, const DataCopyConfig& config>
    __aicore__ inline auto GenDataCopyParams(const T& dst, const U& src)
    {
        CheckTemplate<GetTensorTraitType<T>, GetTensorTraitType<U>, config>();

        auto dstShapeRows = Std::get<0>(dst.GetTensorTrait().GetLayout().GetShape());
        auto dstShapeColumns = Std::get<1>(dst.GetTensorTrait().GetLayout().GetShape());
        auto dstStrideRows = Std::get<0>(dst.GetTensorTrait().GetLayout().GetStride()); 
        auto srcStrideRows = Std::get<0>(src.GetTensorTrait().GetLayout().GetStride());

        uint8_t leftPaddingCnt = 0;
        uint8_t rigntPaddingCnt = 0;
        uint8_t cacheMode = GetCacheMode(src);

        using srcType = typename GetTensorTraitType<U>::LiteType;
        using dstType = typename GetTensorTraitType<T>::LiteType;

        auto blockCount = dstShapeRows * dstShapeColumns / dstStrideRows;
        auto blockLen = dstShapeColumns * sizeof(dstType);
        auto srcStride = srcStrideRows * sizeof(srcType);
        auto dstStride = dstStrideRows * sizeof(dstType);

        auto params = Std::make_tuple(blockCount, blockLen, leftPaddingCnt, rigntPaddingCnt, cacheMode, srcStride, dstStride);
        return Std::make_tuple(CCECommand::AlignV2, params);
    }

    template <typename T, typename U, typename V, const DataCopyConfig& config>
    __aicore__ inline void DataCopyImpl(const T& dst, const U& src, const V& params)
    {
        if (Std::get<0>(params) == CCECommand::AlignV2) {
            DataCopyAlignV2Impl<T, U, decltype(Std::get<1>(params)), config>(dst, src, Std::get<1>(params),
                tuple_sequence<decltype(Std::get<1>(params))>{});
        }
    }

    template <typename T, typename U, typename V, const DataCopyConfig& config, size_t... Is>
    __aicore__ inline void DataCopyAlignV2Impl(const T& dst, const U& src, const V& tupleParams, Std::index_sequence<Is...>)
    {
        using srcType = typename GetTensorTraitType<U>::LiteType;
        // MTE2
        if constexpr (sizeof(srcType) == sizeof(uint32_t)) {
            CopyGmToCbufAlignV2((__cbuf__ uint32_t*)dst.GetPhyAddr(), (__gm__ uint32_t*)src.GetPhyAddr(), Std::get<Is>(tupleParams)...);
        } else if constexpr (sizeof(srcType) == sizeof(uint16_t)) {
            CopyGmToCbufAlignV2((__cbuf__ uint16_t*)dst.GetPhyAddr(), (__gm__ uint16_t*)src.GetPhyAddr(), Std::get<Is>(tupleParams)...);
        } else if constexpr (sizeof(srcType) == sizeof(uint8_t)) {
            CopyGmToCbufAlignV2((__cbuf__ uint8_t*)dst.GetPhyAddr(), (__gm__ uint8_t*)src.GetPhyAddr(), Std::get<Is>(tupleParams)...);
        }
    }

    template <typename T>
    __aicore__ inline void CopyGmToCbufAlignV2(__cbuf__ T* dst, __gm__ T* src, uint32_t blockCount, uint32_t blockLen, 
        uint8_t leftPaddingCnt, uint8_t rigntPaddingCnt, uint8_t cacheMode, int64_t srcStride, int64_t dstStride)
    {
        if ASCEND_IS_AIV {
            return;
        }

        if constexpr (__NPU_ARCH__ == ArchVersion::V3101) {
            copy_gm_to_cbuf_align_v2(dst, src, 0, blockCount, blockLen, leftPaddingCnt, rigntPaddingCnt, true,
                cacheMode, srcStride, dstStride);
        }
    }

private:
    enum class CCECommand : uint8_t {AlignV2, ND2NZ};
};

} // namespace ACTE
} // namespace AscendC

#endif // IMPL_AICORE_ACTE_API_KERNEL_ACTE_DATA_COPY_TWO_DIM_3101_GM_L1_H