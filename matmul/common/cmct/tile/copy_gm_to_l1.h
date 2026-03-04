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
* \file copy_gm_to_l1.h
* \brief
*/
#ifndef TILE_COPY_GM_TO_L1_H
#define TILE_COPY_GM_TO_L1_H

#include "include/experimental/tensor_api/utils/utils.h"
#include "impl/experimental/tensor_api/atom/copy_traits_impl.h"

using AscendC::Te::AttrInfo;
using AscendC::Te::C0_SIZE;
using AscendC::Te::DataCopyTrait;
using AscendC::Te::DEFAULT_DATA_COPY_TRAIT;
using AscendC::Te::FRACTAL_FIXED;
using AscendC::Te::GetCacheModeFromTensor;
using AscendC::Te::GetEleFromLayout;
using AscendC::Te::IsScaleANDFormat;
using AscendC::Te::IsScaleBNDFormat;
using AscendC::Te::IsZZFormat;
using AscendC::Te::ZeroCoord2DType;

namespace Cmct::Gemm::Tile {
// TODO: VerifyingDataCopyTemplate
struct CopyScaleGM2L1 {
    template <typename Tp, const Tp& traits, typename T, typename U>
    __aicore__ inline static void Copy(const T& dst, const U& src)
    {
        // Copy<Tp, traits, T, U>(dst, src, ZeroCoord2DType{});
        if constexpr (IsZZFormat<T>::value) {
            if constexpr (IsScaleANDFormat<U>::value) {
                CopyScaleADn2nz<Tp, traits, T, U>(dst, src);
            } else {
                CopyScaleANd2nz<Tp, traits, T, U>(dst, src);  // TODO: 未调
            }
        } else {
            // TODO: IsScaleBNDFormat实现对scaleBND的判断有问题，暂时先去掉
            if constexpr (IsScaleBNDFormat<U>::value) {
                CopyScaleBNd2nz<Tp, traits, T, U>(dst, src);
            } else {
                CopyScaleBDn2nz<Tp, traits, T, U>(dst, src);  // TODO: 未调
            }
        }
    }

    // template <typename Tp, const Tp& traits, typename T, typename U, typename Coord>
    // __aicore__ inline static void Copy(const T& dst, const U& src, const Coord& coord)
    // {
    //     // TODO: scale搬运的指令映射时反着来的
    //     if constexpr (IsNDFormat<U>::value && IsNZFormat<T>::value) {
    //         CopyGmToCbufMultiDn2nzBase dn2nz;
    //         dn2nz.Run<traits, T, U, Coord>(dst, src, coord);
    //     } else if constexpr (IsDNFormat<U>::value && IsNZFormat<T>::value) {
    //         CopyGmToCbufMultiNd2nzBase nd2nz;
    //         nd2nz.Run<traits, T, U, Coord>(dst, src, coord);
    //     }
    // }

    template <typename Tp, const Tp& traits, typename T, typename U>
    __aicore__ inline static void CopyScaleADn2nz(const T& dst, const U& src)
    {
        using type = typename U::elementType;
        static_assert(AscendC::Std::is_same_v<type, __gm__ fp8_e8m0_t>, "The data type is not supported.");

        auto dstLayout = dst.Layout();
        auto srcLayout = src.Layout();

        uint16_t dnNum = 1;
        // TODO: 注意nValue和的dValue数据类型
        uint32_t nValue =
            GetEleFromLayout<decltype(srcLayout), AttrInfo::SHAPE, AttrInfo::COLUMN, 1>(srcLayout) / sizeof(half);
        uint32_t dValue = GetEleFromLayout<decltype(srcLayout), AttrInfo::SHAPE, AttrInfo::ROW, 1>(srcLayout);
        uint64_t srcDnMatrixStride = 0;

        uint32_t srcRowStride =
            GetEleFromLayout<decltype(srcLayout), AttrInfo::STRIDE, AttrInfo::ROW, 1>(srcLayout) / sizeof(half);
        uint64_t srcDValue = srcRowStride;
        uint16_t dstNzC0Stride =
            GetEleFromLayout<decltype(dstLayout), AttrInfo::STRIDE, AttrInfo::ROW, 1>(dstLayout) / C0_SIZE;
        uint16_t dstNzNStride = 1;
        uint32_t dstNzMatrixStride = 0;

        uint64_t loop1SrcStride = srcDValue * sizeof(half);
        uint64_t loop4SrcStride = srcDnMatrixStride * sizeof(half);

        uint16_t loop2DstStride = dstNzNStride;  // loop2_dst_stride = dst_nz_n_stride
        uint16_t loop3DstStride = dstNzC0Stride; // loop3_dst_stride = dst_nz_c0_Stride
        // loop4_dst_stride: dst_nz_matrix_stride * size_of_dst_type / C0_size
        uint16_t loop4DstStride = static_cast<uint16_t>(dstNzMatrixStride * sizeof(half) / C0_SIZE);

        uint8_t cacheMode = GetCacheModeFromTensor(src.Data().Get());
        uint64_t mte2NzPara = static_cast<uint64_t>(loop4DstStride) << 48; // MTE2_NZ_PARA[63:48]
        mte2NzPara |= static_cast<uint64_t>(loop3DstStride) << 32;         // MTE2_NZ_PARA[47:32]
        mte2NzPara |= static_cast<uint64_t>(loop2DstStride) << 16;         // MTE2_NZ_PARA[31:16]
        mte2NzPara |= static_cast<uint64_t>(dnNum);                        // MTE2_NZ_PARA[15:0]
        set_mte2_nz_para(mte2NzPara); // CCE: store parameters for DN2NZ DMA instructions
        copy_gm_to_cbuf_multi_dn2nz(
            (__cbuf__ half*)dst.Data().Get(), (__gm__ half*)src.Data().Get(), 0, loop1SrcStride, cacheMode, nValue,
            dValue, loop4SrcStride, false);
    }

    template <typename Tp, const Tp& traits, typename T, typename U>
    __aicore__ inline static void CopyScaleANd2nz(const T& dst, const U& src)
    {
        using type = typename U::elementType;
        static_assert(AscendC::Std::is_same_v<type, __gm__ fp8_e8m0_t>, "The data type is not supported.");

        auto dstLayout = dst.Layout();
        auto srcLayout = src.Layout();

        uint16_t ndNum = 1;
        uint16_t nValue =
            GetEleFromLayout<decltype(srcLayout), AttrInfo::SHAPE, AttrInfo::ROW, 1>(srcLayout) / sizeof(half);
        uint32_t dValue = GetEleFromLayout<decltype(srcLayout), AttrInfo::SHAPE, AttrInfo::COLUMN, 1>(srcLayout);
        uint64_t srcNdMatrixStride = 0;

        auto srcRowStride = GetEleFromLayout<decltype(srcLayout), AttrInfo::STRIDE, AttrInfo::ROW, 1>(srcLayout);
        uint64_t srcDValue = srcRowStride;
        uint16_t dstNzC0Stride =
            GetEleFromLayout<decltype(dstLayout), AttrInfo::STRIDE, AttrInfo::COLUMN, 1>(dstLayout);
        uint16_t dstNzNStride = 1;
        uint32_t dstNzMatrixStride = 0;

        uint64_t loop1SrcStride = srcDValue * sizeof(half);
        uint64_t loop4SrcStride = srcNdMatrixStride * sizeof(half);

        uint16_t loop2DstStride = dstNzNStride;  // loop2_dst_stride = dst_nz_n_stride
        uint16_t loop3DstStride = dstNzC0Stride; // loop3_dst_stride = dst_nz_c0_Stride
        // loop4_dst_stride: dst_nz_matrix_stride * size_of_dst_type / C0_size
        uint16_t loop4DstStride = static_cast<uint16_t>(dstNzMatrixStride * sizeof(half) / C0_SIZE);

        uint8_t cacheMode = GetCacheModeFromTensor(src.Data().Get());
        uint64_t mte2NzPara = static_cast<uint64_t>(loop4DstStride) << 48; // MTE2_NZ_PARA[63:48]
        mte2NzPara |= static_cast<uint64_t>(loop3DstStride) << 32;         // MTE2_NZ_PARA[47:32]
        mte2NzPara |= static_cast<uint64_t>(loop2DstStride) << 16;         // MTE2_NZ_PARA[31:16]
        mte2NzPara |= static_cast<uint64_t>(ndNum);                        // MTE2_NZ_PARA[15:0]
        set_mte2_nz_para(mte2NzPara); // CCE: store parameters for ND2NZ DMA instructions
        copy_gm_to_cbuf_multi_nd2nz(
            (__cbuf__ half*)dst.Data().Get(), (__gm__ half*)src.Data().Get(), 0, loop1SrcStride, cacheMode, nValue,
            dValue, loop4SrcStride, false);
    }

    template <typename Tp, const Tp& traits, typename T, typename U>
    __aicore__ inline static void CopyScaleBDn2nz(const T& dst, const U& src)
    {
        using type = typename U::elementType;
        static_assert(AscendC::Std::is_same_v<type, __gm__ fp8_e8m0_t>, "The data type is not supported.");

        auto dstLayout = dst.Layout();
        auto srcLayout = src.Layout();

        uint16_t dnNum = 1;
        // TODO: 注意nValue和的dValue数据类型
        uint32_t nValue =
            GetEleFromLayout<decltype(srcLayout), AttrInfo::SHAPE, AttrInfo::COLUMN, 1>(srcLayout) / sizeof(half);
        uint32_t dValue = GetEleFromLayout<decltype(srcLayout), AttrInfo::SHAPE, AttrInfo::ROW, 1>(srcLayout);
        uint64_t srcDnMatrixStride = 0;

        uint32_t srcRowStride =
            GetEleFromLayout<decltype(srcLayout), AttrInfo::STRIDE, AttrInfo::ROW, 1>(srcLayout) / sizeof(half);
        uint64_t srcDValue = srcRowStride;
        uint16_t dstNzC0Stride =
            GetEleFromLayout<decltype(dstLayout), AttrInfo::STRIDE, AttrInfo::ROW, 1>(dstLayout) / C0_SIZE;
        uint16_t dstNzNStride = 1;
        uint32_t dstNzMatrixStride = 0;

        uint64_t loop1SrcStride = srcDValue * sizeof(half);
        uint64_t loop4SrcStride = srcDnMatrixStride * sizeof(half);

        uint16_t loop2DstStride = dstNzNStride;  // loop2_dst_stride = dst_nz_n_stride
        uint16_t loop3DstStride = dstNzC0Stride; // loop3_dst_stride = dst_nz_c0_Stride
        // loop4_dst_stride: dst_nz_matrix_stride * size_of_dst_type / C0_size
        uint16_t loop4DstStride = static_cast<uint16_t>(dstNzMatrixStride * sizeof(half) / C0_SIZE);

        uint8_t cacheMode = GetCacheModeFromTensor(src.Data().Get());
        uint64_t mte2NzPara = static_cast<uint64_t>(loop4DstStride) << 48; // MTE2_NZ_PARA[63:48]
        mte2NzPara |= static_cast<uint64_t>(loop3DstStride) << 32;         // MTE2_NZ_PARA[47:32]
        mte2NzPara |= static_cast<uint64_t>(loop2DstStride) << 16;         // MTE2_NZ_PARA[31:16]
        mte2NzPara |= static_cast<uint64_t>(dnNum);                        // MTE2_NZ_PARA[15:0]
        set_mte2_nz_para(mte2NzPara); // CCE: store parameters for DN2NZ DMA instructions
        copy_gm_to_cbuf_multi_dn2nz(
            (__cbuf__ half*)dst.Data().Get(), (__gm__ half*)src.Data().Get(), 0, loop1SrcStride, cacheMode, nValue,
            dValue, loop4SrcStride, false);
    }

    template <typename Tp, const Tp& traits, typename T, typename U>
    __aicore__ inline static void CopyScaleBNd2nz(const T& dst, const U& src)
    {
        using type = typename U::elementType;
        static_assert(AscendC::Std::is_same_v<type, __gm__ fp8_e8m0_t>, "The data type is not supported.");

        auto dstLayout = dst.Layout();
        auto srcLayout = src.Layout();

        uint16_t ndNum = 1;
        uint16_t nValue =
            GetEleFromLayout<decltype(srcLayout), AttrInfo::SHAPE, AttrInfo::COLUMN, 1>(srcLayout);
        uint32_t dValue = GetEleFromLayout<decltype(srcLayout), AttrInfo::SHAPE, AttrInfo::ROW, 0>(srcLayout);
        uint64_t srcNdMatrixStride = 0;

        auto srcRowStride =
            GetEleFromLayout<decltype(srcLayout), AttrInfo::STRIDE, AttrInfo::COLUMN, 1>(srcLayout) / sizeof(half);
        uint64_t srcDValue = srcRowStride;
        uint16_t dstNzC0Stride =
            GetEleFromLayout<decltype(dstLayout), AttrInfo::STRIDE, AttrInfo::COLUMN, 1>(dstLayout) / C0_SIZE;
        uint16_t dstNzNStride = 1;
        uint32_t dstNzMatrixStride = 0;

        uint64_t loop1SrcStride = srcDValue * sizeof(half);
        uint64_t loop4SrcStride = srcNdMatrixStride * sizeof(half);

        uint16_t loop2DstStride = dstNzNStride;  // loop2_dst_stride = dst_nz_n_stride
        uint16_t loop3DstStride = dstNzC0Stride; // loop3_dst_stride = dst_nz_c0_Stride
        // loop4_dst_stride: dst_nz_matrix_stride * size_of_dst_type / C0_size
        uint16_t loop4DstStride = static_cast<uint16_t>(dstNzMatrixStride * sizeof(half) / C0_SIZE);

        uint8_t cacheMode = GetCacheModeFromTensor(src.Data().Get());
        uint64_t mte2NzPara = static_cast<uint64_t>(loop4DstStride) << 48; // MTE2_NZ_PARA[63:48]
        mte2NzPara |= static_cast<uint64_t>(loop3DstStride) << 32;         // MTE2_NZ_PARA[47:32]
        mte2NzPara |= static_cast<uint64_t>(loop2DstStride) << 16;         // MTE2_NZ_PARA[31:16]
        mte2NzPara |= static_cast<uint64_t>(ndNum);                        // MTE2_NZ_PARA[15:0]
        set_mte2_nz_para(mte2NzPara); // CCE: store parameters for ND2NZ DMA instructions
        copy_gm_to_cbuf_multi_nd2nz(
            (__cbuf__ half*)dst.Data().Get(), (__gm__ half*)src.Data().Get(), 0, loop1SrcStride, cacheMode, nValue,
            dValue, loop4SrcStride, false);
    }
};
} // namespace Cmct::Gemm::Tile

namespace AscendC {
namespace Te {

template <typename TraitStruct>
struct CopyTraits<Cmct::Gemm::Tile::CopyScaleGM2L1, TraitStruct> {
    using TraitType = typename TraitStruct::TraitType;
    static constexpr const TraitType defaultTrait = TraitStruct::value;

    template <const TraitType& trait = defaultTrait, typename... Args>
    __aicore__ inline void CopyUnpack(const Args&... args) const
    {
        Cmct::Gemm::Tile::CopyScaleGM2L1::Copy<TraitType, trait, Args...>(args...);
    }

    template <typename... Args>
    __aicore__ inline constexpr CopyTraits<Cmct::Gemm::Tile::CopyScaleGM2L1, DataCopyTraitDefault> with(
        const Args&... args) const
    {
        return {args...};
    }
};

// template <>
// struct CopyTraits<CopyScaleGM2L1> : public CopyTraits<CopyScaleGM2L1, DataCopyTraitDefault> {};

} // namespace Te
} // namespace AscendC

#endif // TILE_COPY_GM_TO_L1_H