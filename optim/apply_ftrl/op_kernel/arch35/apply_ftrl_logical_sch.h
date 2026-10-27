/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#ifndef APPLY_FTRL_LOGICAL_SCH_H_
#define APPLY_FTRL_LOGICAL_SCH_H_
#include "atvoss/elewise/elewise_sch.h"

namespace ApplyFtrlOp {
// Preserve the native scheduler's buffers/copies/partition; publish the logical
// tile position through its public Var API. A tile end is not a TF tensor tail.
template <uint64_t schMode, class Dag>
class LogicalElementwiseSch : public Ops::Base::ElementwiseSch<schMode, Dag> {
    using Parent = Ops::Base::ElementwiseSch<schMode, Dag>;
public:
    __aicore__ inline LogicalElementwiseSch(const Ops::Base::EleBaseTilingData* tiling,
                                           AscendC::TPipe* pipe)
        : Parent(tiling, pipe), tiling_(tiling) {}

    __aicore__ inline void Process()
    {
        const uint64_t blockStart = tiling_->blockFormer * AscendC::GetBlockIdx();
        const bool last = AscendC::GetBlockIdx() == tiling_->blockNum - 1;
        const uint64_t loops = last ? tiling_->ubLoopOfTailBlock : tiling_->ubLoopOfFormerBlock;
        const uint64_t tail = last ? tiling_->ubTailOfTailBlock : tiling_->ubTailOfFormerBlock;
        uint64_t offset = 0;
        for (uint64_t i = 0; i < loops; ++i) {
            const uint64_t count = i + 1 == loops ? tail : tiling_->ubFormer;
            this->template SetVar<uint64_t, 0>(blockStart + offset);
            this->template SetVar<uint64_t, 1>(tiling_->dim0);
            this->template Run<0>(offset, count, i & 1);
            offset += count;
        }
    }
private:
    const Ops::Base::EleBaseTilingData* tiling_;
};
} // namespace ApplyFtrlOp
#endif
