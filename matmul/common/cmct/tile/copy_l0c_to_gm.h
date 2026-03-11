#ifndef MATMUL_TILE_DATAMOVE_COPY_L0C_TO_GM_H
#define MATMUL_TILE_DATAMOVE_COPY_L0C_TO_GM_H
#include "impl/experimental/tensor_api/atom/cube_datamove/copy_l0c2out.h"

namespace AscendC::Te {
constexpr FixpipeTrait MX_FIXPIPE_TRAIT_F16{
    QuantMode_t::F322F16, // quantPre
    false,                // enableRelu
    false,                // enableChannelSplit
    3,                    // unitFlag
    false                 // dualDstCtl
};

constexpr FixpipeTrait MX_FIXPIPE_TRAIT_BF16{
    QuantMode_t::F322BF16, // quantPre
    false,                // enableRelu
    false,                // enableChannelSplit
    3,                    // unitFlag
    false                 // dualDstCtl
};

constexpr FixpipeTrait MX_FIXPIPE_TRAIT_F32{
    QuantMode_t::NoQuant, // quantPre
    false,                // enableRelu
    false,                // enableChannelSplit
    3,                    // unitFlag
    false                 // dualDstCtl
};

template<typename T>
struct MxFixpipeTrait {
    using TraitType = FixpipeTrait;
    static constexpr const TraitType value = MX_FIXPIPE_TRAIT_F32;
};

template<>
struct MxFixpipeTrait<bfloat16_t> {
    using TraitType = FixpipeTrait;
    static constexpr const TraitType value = MX_FIXPIPE_TRAIT_BF16;
};

template<>
struct MxFixpipeTrait<half> {
    using TraitType = FixpipeTrait;
    static constexpr const TraitType value = MX_FIXPIPE_TRAIT_F16;
};
} // namespace AscendC::Te

#endif