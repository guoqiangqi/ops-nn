#ifndef MATMUL_TILE_DATAMOVE_COPY_L1_TO_L0B_H
#define MATMUL_TILE_DATAMOVE_COPY_L1_TO_L0B_H
#include "impl/experimental/tensor_api/atom/cube_datamove/copy_l12l0.h"
#include "../utils/common_utils.h"

namespace Cmct::Gemm::Tile {
struct CopyL12L0MxScaleB3510 {
    template <typename Tp, const Tp& traits, typename T, typename U>
    __aicore__ inline static void Copy(const T& dst, const U& src)
    {
        using srcType = typename U::elementType;
        using dstType = typename T::elementType;
        // static_assert(
        //     AscendC::Std::is_one_of_v<Std::tuple<dstType, srcType>, AscendC::Std::tuple<__cb__ fp8_e8m0_t, __cbuf__
        //     fp8_e8m0_t>>,
        //   "The data type is not supported.");
        // (n1, k/64, n0, 2)
        // shape ((2, k/64), (n0, n1))
        // stride ((2, k/64*n0*2), (1, n0*2))
        // Nn -> Nn
        uint16_t nStartPosition = 0;
        uint16_t kStartPosition = 0;
        auto nStep = AscendC::Std::get<1>(AscendC::Std::get<1>(dst.Layout().Shape()));
        auto kStep = AscendC::Std::get<1>(AscendC::Std::get<0>(dst.Layout().Shape()));
        auto srcStride = AscendC::Std::get<1>(AscendC::Std::get<1>(src.Layout().Stride())) >> 5;
        auto dstStride = kStep;
        uint64_t mxDstAddr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst.Data().Get())) >> 4;
        AscendC::printf("[INFO] load_cbuf_to_cb_mx %p,%p,%d,%d,%d,%d,%d,%d\n", mxDstAddr, static_cast<__cbuf__ void*>(src.Data().Get()), nStartPosition, kStartPosition, nStep, kStep,
            srcStride, dstStride);
        load_cbuf_to_cb_mx(
            mxDstAddr, static_cast<__cbuf__ void*>(src.Data().Get()), nStartPosition, kStartPosition, nStep, kStep,
            srcStride, dstStride);
    }
};

// with方法返回的是trait的构造函数
} // namespace Cmct::Gemm::Tile

template <>
struct AscendC::Te::CopyTraits<Cmct::Gemm::Tile::CopyL12L0MxScaleB3510>
    : public CopyTraits<
        Cmct::Gemm::Tile::CopyL12L0MxScaleB3510, LoadDataTraitDefault, Cmct::Gemm::Tile::CopyL12L0MxScaleB3510,
        LoadDataTraitDefault> {};

namespace AscendC::Te {
constexpr LoadDataTrait LOAD_DATA_B_TRAIT{true};

struct LoadData2BTrait {
    using TraitType = LoadDataTrait;
    static constexpr const TraitType value = LOAD_DATA_B_TRAIT;
};
}

#endif