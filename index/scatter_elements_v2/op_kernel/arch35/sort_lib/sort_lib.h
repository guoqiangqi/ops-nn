/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * \file sort_lib.h
 * \brief SortLib public API — the only header an external operator needs to include.
 *        Include this file and call SortInvoke() to use the SIMD radix sort.
 *
 * \public
 */

#ifndef SORT_LIB_H
#define SORT_LIB_H

#include "kernel_operator.h"
#include "sort_lib/sort_lib_core.h"
#include "sort_lib/sort_lib_one_core.h"

namespace SortLib {

template <typename ValT, typename IdxT, typename CountT, bool isDescending>
__aicore__ inline void SortInvoke(
    AscendC::TPipe* pipe,
    __gm__ ValT*     x,
    __gm__ ValT*     sortedValues,
    __gm__ IdxT*     sortedIndices,
    __gm__ char*   workspace,
    const SortParams& p)
{
    if (p.isSingleCore == 1) {
        RadixSortSimdNs::SortRadixOneCore<ValT, IdxT, isDescending> op;
        op.Init(reinterpret_cast<GM_ADDR>(x),
                reinterpret_cast<GM_ADDR>(sortedValues),
                reinterpret_cast<GM_ADDR>(sortedIndices),
                reinterpret_cast<GM_ADDR>(workspace),
                p, pipe);
        op.Process();
        return;
    }

    RadixSortSimdNs::SortRadixMoreCore<ValT, IdxT, CountT, isDescending> op;
    op.Init(reinterpret_cast<GM_ADDR>(x),
            reinterpret_cast<GM_ADDR>(sortedValues),
            reinterpret_cast<GM_ADDR>(sortedIndices),
            reinterpret_cast<GM_ADDR>(workspace),
            p, pipe);
    op.Process();
}

} // namespace SortLib

#endif
