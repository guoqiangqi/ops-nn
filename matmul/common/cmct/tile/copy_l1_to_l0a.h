#ifndef MATMUL_TILE_DATAMOVE_COPY_L1_TO_L0A_H
#define MATMUL_TILE_DATAMOVE_COPY_L1_TO_L0A_H

#include "impl/experimental/tensor_api/atom/cube_datamove/copy_l12l0.h"
#include "../utils/common_utils.h"

namespace Cmct::Gemm::Tile {
struct CopyL12L0MxScaleA3510 {
    template <typename Tp, const Tp& traits, typename T, typename U, class Coord>
    __aicore__ inline static void Copy(const T& dst, const U& src, const Coord& coord)
    {
        using srcType = typename U::elementType;
        using dstType = typename T::elementType;
        static_assert(
            AscendC::Std::is_one_of_v<
                AscendC::Std::tuple<dstType, srcType>, AscendC::Std::tuple<__ca__ fp8_e8m0_t, __cbuf__ fp8_e8m0_t>>,
            "The data type is not supported.");
        // (m1, k/64, m0, 2)
        // shape ((m0, m1), (2, k/64))
        // stride ((2, k/64*m0*2), (1, m0*2))
        // Zz -> Zz
        uint16_t mStartPosition = Cmct::Gemm::CeilDiv(AscendC::Std::get<0>(coord), MATMUL_MNK_ALIGN);
        uint16_t kStartPosition = Cmct::Gemm::CeilDiv(AscendC::Std::get<1>(coord), MXFP_DIVISOR_SIZE);
        auto mStep = AscendC::Std::get<1>(Std::get<0>(dst.Layout().Shape()));
        auto kStep = AscendC::Std::get<1>(Std::get<1>(dst.Layout().Shape()));
        auto srcStride = AscendC::Std::get<1>(AscendC::Std::get<1>(src.Layout().Shape()));
        auto dstStride = kStep;
        uint64_t mxDstAddr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst.Data().Get())) / 16;
        load_cbuf_to_ca_mx(
            mxDstAddr, static_cast<__cbuf__ void*>(src.Data().Get()), mStartPosition, kStartPosition, mStep, kStep,
            srcStride, dstStride);
    }
};

// with方法返回的是trait的构造函数
} // namespace Cmct::Gemm::Tile
namespace AscendC {
namespace Te {
template <>
struct CopyTraits<CopyL12L0MxScaleA3510> : public CopyTraits<
                                               Cmct::Gemm::Tile::CopyL12L0MxScaleA3510, LoadDataTraitDefault,
                                               Cmct::Gemm::Tile::CopyL12L0MxScaleA3510, LoadDataTraitDefault> {};
} // namespace Te
} // namespace AscendC
#endif