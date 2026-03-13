#ifndef MATMUL_COMMON_CMCT_TILE_COMPUTE_H
#define MATMUL_COMMON_CMCT_TILE_COMPUTE_H
#include "impl/experimental/tensor_api/atom/cube_compute/mmad.h"
namespace Cmct::Gemm::Tile {

struct MmadMx {
    template <typename Tp, const Tp& traits, typename T, typename U, typename S>
    __aicore__ inline static void Mad(
        const T& dst, const U& fm, const S& filter, uint16_t m, uint16_t k, uint16_t n, uint8_t unitFlagCtrl,
        bool btBuffCtrl, bool initCMatrixCtrl)
    {
        AscendC::printf("[INFO] mad_mx %p,%p,%p,%d,%d,%d,%d,%d,%d,%d\n", dst.Data().Get(), fm.Data().Get(), filter.Data().Get(), m, k, n, unitFlagCtrl, true, btBuffCtrl,
            initCMatrixCtrl);
        mad_mx(
            dst.Data().Get(), fm.Data().Get(), filter.Data().Get(), m, k, n, unitFlagCtrl, true, btBuffCtrl,
            initCMatrixCtrl);
    }
};

struct MmadMxWithBias {
    template <typename Tp, const Tp& traits, typename T, typename U, typename S, typename V>
    __aicore__ inline static void Mad(
        const T& dst, const U& fm, const S& filter, const V& bias, uint16_t m, uint16_t k, uint16_t n,
        uint8_t unitFlagCtrl, bool btBuffCtrl, bool initCMatrixCtrl)
    {
        using dstType = typename T::elementType;
        using fmType = typename U::elementType;
        using filterType = typename S::elementType;
        uint64_t biasAddr = reinterpret_cast<uint64_t>(bias.Data().Get());
        uint64_t cAddr = reinterpret_cast<uint64_t>(dst.Data().Get());
        uint64_t xd = (cAddr) & 0xffffffffULL | ((biasAddr & 0xffffffffULL) << 32);
        mad_mx(
            (dstType*)xd, (fmType*)(fm.Data().Get()), (filterType*)(filter.Data().Get()), m, k, n, unitFlagCtrl, true, btBuffCtrl,
            initCMatrixCtrl);
    }
};
} // namespace Cmct::Gemm::Tile

namespace AscendC {
namespace Te {
template <typename Opration, typename TraitStruct>
struct MmadTraits<Opration, TraitStruct> {
    using TraitType = typename TraitStruct::TraitType;
    static constexpr const TraitType defaultTrait = TraitStruct::value;

    template <const TraitType& trait = defaultTrait, typename... Args>
    __aicore__ inline void MmadUnpack(const Args&... args) const
    {
        Opration::template Mad<TraitType, trait, Args...>(args..., m, k, n, unitFlagCtrl, btBuffCtrl, initCMatrixCtrl);
    }

    uint16_t m = 0;
    uint16_t k = 0;
    uint16_t n = 0;
    uint8_t unitFlagCtrl = 0;
    bool btBuffCtrl = false;
    bool initCMatrixCtrl = false;
};

template <>
struct MmadTraits<Cmct::Gemm::Tile::MmadMx>
    : public MmadTraits<Cmct::Gemm::Tile::MmadMx, MmadTraitDefault, Cmct::Gemm::Tile::MmadMx, MmadTraitDefault> {};

template <>
struct MmadTraits<Cmct::Gemm::Tile::MmadMxWithBias>
    : public MmadTraits<
        Cmct::Gemm::Tile::MmadMxWithBias, MmadTraitDefault, Cmct::Gemm::Tile::MmadMxWithBias, MmadTraitDefault> {};

} // namespace Te
} // namespace AscendC
#endif