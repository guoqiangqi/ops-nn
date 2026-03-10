#ifndef MATMUL_TILE_DATAMOVE_COPY_L0C_TO_GM_H
#define MATMUL_TILE_DATAMOVE_COPY_L0C_TO_GM_H
#include "impl/experimental/tensor_api/atom/cube_datamove/copy_l0c2out.h"

namespace AscendC::Te {
constexpr FixpipeTrait MX_FIXPIPE_TRAIT{
    QuantMode_t::F322F16, // quantPre
    false,                // enableRelu
    false,                // enableChannelSplit
    3,                    // unitFlag
    false                 // dualDstCtl
};

struct MxFixpipeTrait {
    using TraitType = FixpipeTrait;
    static constexpr const TraitType value = MX_FIXPIPE_TRAIT;
};
} // namespace AscendC::Te

#endif