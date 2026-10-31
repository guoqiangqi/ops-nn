/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INDEX_PUT_V2_GLOBAL_SORT_H
#define INDEX_PUT_V2_GLOBAL_SORT_H
#include <type_traits>
#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "simt_api/asc_simt.h"
#include "../../sort_lib/arch35/sort_lib.h"
#include "index_put_v2_tiling_data.h"
namespace IndexPutV2 {
using namespace AscendC;
constexpr uint32_t GLOBAL_SORT_THREADS = 1024;
template <typename V>
__aicore__ inline V GlobalSortMin(V a, V b)
{
    return a < b ? a : b;
}
constexpr Reg::CastTrait GLOBAL_SORT_TO_FLOAT = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                 Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr Reg::CastTrait GLOBAL_SORT_FROM_FLOAT = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <HardEvent EVENT>
__aicore__ inline void GlobalSortEvent()
{
    const event_t id = static_cast<event_t>(GetTPipePtr()->FetchEventID(EVENT));
    SetFlag<EVENT>(id);
    WaitFlag<EVENT>(id);
}

template <typename IndexT, typename KeyT>
__simt_vf__ __aicore__ __launch_bounds__(GLOBAL_SORT_THREADS) inline void GlobalSortKeys(
    int64_t count, uint32_t dims, __ubuf__ const uint64_t* bases, __ubuf__ const int64_t* sizes,
    __ubuf__ const int64_t* strides, __gm__ KeyT* keys)
{
    for (int64_t p = int64_t(blockIdx.x) * GLOBAL_SORT_THREADS + threadIdx.x; p < count;
         p += int64_t(gridDim.x) * GLOBAL_SORT_THREADS) {
        int64_t key = 0;
        for (uint32_t j = 0; j < dims; ++j) {
            const int64_t raw = reinterpret_cast<__gm__ const IndexT*>(bases[j])[p];
            if (raw < -sizes[j] || raw >= sizes[j]) {
                key = -1; // Bounds reporting belongs to IndexCheck; never form an illegal GM address.
                break;
            }
            key += (raw < 0 ? raw + sizes[j] : raw) * strides[j];
        }
        keys[p] = static_cast<KeyT>(key);
    }
}

// SIMD lanes are slice columns. Each lane adds updates strictly in sorted-position order.
template <typename V>
__aicore__ inline void GlobalSortAdd(LocalTensor<float> sum, LocalTensor<V> value, uint32_t count)
{
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    auto* acc = reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr());
    auto* src = reinterpret_cast<__ubuf__ V*>(value.GetPhyAddr());
    const uint16_t loops = (count + 63) / 64;
    __VEC_SCOPE__
    {
        Reg::RegTensor<float> a, b;
        Reg::RegTensor<V> v;
        Reg::MaskReg mask;
        uint32_t remaining = count;
        for (uint16_t i = 0; i < loops; ++i) {
            mask = Reg::UpdateMask<float>(remaining);
            auto af = Reg::CreateAddrReg<float>(i, 64);
            auto av = Reg::CreateAddrReg<V>(i, 64);
            Reg::LoadAlign(a, acc, af);
            if constexpr (std::is_same<V, float>::value) {
                Reg::LoadAlign(b, src, av);
            } else {
                Reg::LoadAlign<V, Reg::LoadDist::DIST_UNPACK_B16>(v, src, av);
                Reg::Cast<float, V, GLOBAL_SORT_TO_FLOAT>(b, v, mask);
            }
            Reg::Add(a, a, b, mask);
            Reg::StoreAlign(acc, a, af, mask);
        }
    }
}

template <typename T>
__aicore__ inline void GlobalSortConvert(LocalTensor<T> dst, LocalTensor<float> sum, uint32_t count)
{
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    auto* acc = reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr());
    auto* out = reinterpret_cast<__ubuf__ T*>(dst.GetPhyAddr());
    const uint16_t loops = (count + 63) / 64;
    __VEC_SCOPE__
    {
        Reg::RegTensor<float> a;
        Reg::RegTensor<T> v;
        Reg::MaskReg mask;
        uint32_t remaining = count;
        for (uint16_t i = 0; i < loops; ++i) {
            mask = Reg::UpdateMask<float>(remaining);
            auto af = Reg::CreateAddrReg<float>(i, 64);
            auto at = Reg::CreateAddrReg<T>(i, 64);
            Reg::LoadAlign(a, acc, af);
            if constexpr (std::is_same<T, float>::value) {
                Reg::StoreAlign(out, a, at, mask);
            } else {
                Reg::Cast<T, float, GLOBAL_SORT_FROM_FLOAT>(v, a, mask);
                Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(out, v, at, mask);
            }
        }
    }
}

template <typename T, typename KeyT, typename PermT, bool ACCUMULATE>
class GlobalSortSimd {
public:
    __aicore__ inline GlobalSortSimd(TPipe& pipe, GM_ADDR values, GM_ADDR output, GM_ADDR workspace,
                                     const IndexPutV2GlobalSortTilingData& td)
        : td_(td)
    {
        keys_.SetGlobalBuffer(reinterpret_cast<__gm__ KeyT*>(workspace + td.wsSorted));
        perm_.SetGlobalBuffer(reinterpret_cast<__gm__ PermT*>(workspace + td.wsPerm));
        values_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(values));
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
        meta_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(workspace + td.wsEdgeMeta));
        partials_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + td.wsEdgeSum));
        pipe.InitBuffer(keyBuf_, Align32(td.indicesFactor * sizeof(KeyT)));
        pipe.InitBuffer(permBuf_, Align32(td.indicesFactor * sizeof(PermT)));
        pipe.InitBuffer(valueBuf_, Align32(td.ubFactor * sizeof(T)));
        pipe.InitBuffer(sumBuf_, Align32(td.ubFactor * sizeof(float)));
        keyLocal_ = keyBuf_.Get<KeyT>();
        permLocal_ = permBuf_.Get<PermT>();
        valueLocal_ = valueBuf_.Get<T>();
        sumLocal_ = sumBuf_.Get<float>();
        block_ = GetBlockIdx();
        q_ = block_;
        rowBegin_ = int64_t(q_) * td.rowBlockFactor;
        rowEnd_ = rowBegin_ + (q_ + 1 == td.rows ? td.rowTailBlockFactor : td.rowBlockFactor);
        colBegin_ = 0;
        colEnd_ = td.a;
    }

    __aicore__ inline void LocalRuns()
    {
        if (block_ >= td_.rows)
            return;
        if constexpr (ACCUMULATE) {
            if (td_.rows > 1) {
                Record(2 * q_, -1);
                Record(2 * q_ + 1, -1);
            }
        }
        const int64_t before = rowBegin_ ? keys_.GetValue(rowBegin_ - 1) : -1;
        const int64_t after = rowEnd_ < td_.m ? keys_.GetValue(rowEnd_) : -1;
        int64_t begin = rowBegin_;
        while (begin < rowEnd_) {
            const int64_t key = Key(begin);
            int64_t end = begin + 1;
            while (end < rowEnd_ && Key(end) == key)
                ++end;
            if (key >= 0) {
                const bool left = begin == rowBegin_ && before == key;
                const bool right = end == rowEnd_ && after == key;
                if constexpr (ACCUMULATE) {
                    if (left || right)
                        Record(2 * q_ + (right ? 1 : 0), key); // Whole-row runs occupy REAR only.
                }
                for (int64_t c = colBegin_; c < colEnd_; c += td_.ubFactor) {
                    const uint32_t n = GlobalSortMin<int64_t>(td_.ubFactor, colEnd_ - c);
                    if constexpr (ACCUMULATE) {
                        Accumulate(begin, end, key, c, n, left, right);
                    } else if (!left) {
                        const int64_t p = perm_.GetValue(begin); // Stable FIRST winner.
                        Load(values_, p * td_.indexedValueStride, c, n, td_.sliceValueStride);
                        Store(key, c, n);
                    }
                }
            }
            begin = end;
        }
    }

    __aicore__ inline void Merge()
    {
        // SyncAll before entry has drained Phase 3a's DMA/vector accesses.
        valueVectorPending_ = valueDmaPending_ = sumDmaPending_ = false;
        if (block_ >= td_.rows)
            return;
        const int64_t key = keys_.GetValue(rowEnd_ - 1);
        if (key < 0 || rowEnd_ == td_.m || keys_.GetValue(rowEnd_) != key ||
            (rowBegin_ && keys_.GetValue(rowBegin_ - 1) == key))
            return;
        for (int64_t c = colBegin_; c < colEnd_; c += td_.ubFactor) {
            const uint32_t n = GlobalSortMin<int64_t>(td_.ubFactor, colEnd_ - c);
            Zero(n);
            for (uint32_t r = q_; r < td_.rows; ++r) {
                // REAR means this run continues right, including a whole-row run.
                // A matching FRONT is the terminal partial; another REAR key is unrelated.
                uint64_t slot = 2ULL * r + 1;
                if (meta_.GetValue(slot * 16) != key) {
                    --slot;
                    if (meta_.GetValue(slot * 16) != key)
                        break;
                }
                // Reuse the exact T-sized value buffer; narrow dtypes need smaller FP32 DMA tiles.
                const uint32_t capacity = Align32(td_.ubFactor * sizeof(T)) / sizeof(float);
                auto partialLocal = valueBuf_.Get<float>();
                for (uint32_t offset = 0; offset < n; offset += capacity) {
                    const uint32_t count = GlobalSortMin<uint32_t>(capacity, n - offset);
                    PrepareValueDma();
                    CopyIn(partialLocal, partials_[slot * (td_.edgeSlotPitch / 4) + c + offset], count);
                    GlobalSortEvent<HardEvent::MTE2_V>();
                    GlobalSortAdd(sumLocal_[offset], partialLocal, count);
                    valueVectorPending_ = true;
                }
                if ((slot & 1) == 0)
                    break;
            }
            FinishSum(key, c, n);
        }
    }

    __aicore__ inline void Finish()
    {
        // Only outstanding stores need completion at kernel exit; no final cross-core barrier.
        if (valueDmaPending_ || sumDmaPending_)
            GlobalSortEvent<HardEvent::MTE3_S>();
    }

private:
    __aicore__ inline uint32_t Align32(uint32_t n) { return (n + 31) / 32 * 32; }
    template <typename V>
    __aicore__ inline void CopyIn(LocalTensor<V> dst, GlobalTensor<V> src, uint32_t n)
    {
        DataCopyExtParams copy{1, uint32_t(n * sizeof(V)), 0, 0, 0};
        DataCopyPadExtParams<V> pad{false, 0, 0, 0};
        DataCopyPad(dst, src, copy, pad);
    }
    template <typename V>
    __aicore__ inline void CopyOut(GlobalTensor<V> dst, LocalTensor<V> src, uint32_t n)
    {
        DataCopyExtParams copy{1, uint32_t(n * sizeof(V)), 0, 0, 0};
        DataCopyPad(dst, src, copy);
    }
    __aicore__ inline int64_t Offset(int64_t c, const int64_t* strides)
    {
        int64_t offset = 0;
        for (uint32_t i = td_.sliceDims; i-- > 0;) {
            offset += c % td_.sliceSize[i] * strides[i];
            c /= td_.sliceSize[i];
        }
        return offset;
    }
    __aicore__ inline bool Contiguous(int64_t c, uint32_t n, const int64_t* strides)
    {
        // F/G preserve the order of non-indexed ND axes, so every adjacent offset increases by >= 1.
        // An endpoint distance of n-1 therefore proves every lane is contiguous.
        return Offset(c + n - 1, strides) - Offset(c, strides) == n - 1;
    }
    __aicore__ inline int64_t Key(int64_t pos)
    {
        if (pos < keyBegin_ || pos >= keyEnd_) {
            const uint32_t n = GlobalSortMin<int64_t>(td_.indicesFactor, rowEnd_ - pos);
            CopyIn(keyLocal_, keys_[pos], n);
            GlobalSortEvent<HardEvent::MTE2_S>();
            keyBegin_ = pos;
            keyEnd_ = pos + n;
        }
        return keyLocal_.GetValue(pos - keyBegin_);
    }
    __aicore__ inline void Record(uint64_t slot, int64_t key)
    {
        meta_.SetValue(slot * 16, key);
        DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(meta_[slot * 16]);
    }
    __aicore__ inline void PrepareValueDma()
    {
        if (valueVectorPending_) {
            GlobalSortEvent<HardEvent::V_MTE2>();
            valueVectorPending_ = false;
        }
        if (valueDmaPending_) {
            GlobalSortEvent<HardEvent::MTE3_MTE2>();
            valueDmaPending_ = false;
        }
    }
    __aicore__ inline void Load(GlobalTensor<T> src, int64_t base, int64_t c, uint32_t n, const int64_t* strides)
    {
        if (Contiguous(c, n, strides)) {
            valueFromScalar_ = false;
            PrepareValueDma();
            CopyIn(valueLocal_, src[base + Offset(c, strides)], n);
            if constexpr (ACCUMULATE)
                GlobalSortEvent<HardEvent::MTE2_V>();
        } else {
            valueFromScalar_ = true;
            if (valueVectorPending_) {
                GlobalSortEvent<HardEvent::V_S>();
                valueVectorPending_ = false;
            }
            if (valueDmaPending_) {
                GlobalSortEvent<HardEvent::MTE3_S>();
                valueDmaPending_ = false;
            }
            for (uint32_t i = 0; i < n; ++i)
                valueLocal_.SetValue(i, src.GetValue(base + Offset(c + i, strides)));
            if constexpr (ACCUMULATE)
                GlobalSortEvent<HardEvent::S_V>();
        }
    }
    __aicore__ inline void Store(int64_t key, int64_t c, uint32_t n)
    {
        if (Contiguous(c, n, td_.sliceSelfStride)) {
            if constexpr (ACCUMULATE)
                GlobalSortEvent<HardEvent::V_MTE3>();
            else if (valueFromScalar_)
                GlobalSortEvent<HardEvent::S_MTE3>();
            else
                GlobalSortEvent<HardEvent::MTE2_MTE3>();
            CopyOut(output_[key + Offset(c, td_.sliceSelfStride)], valueLocal_, n);
            valueDmaPending_ = true;
        } else {
            // Typed, exact-byte DMA avoids cache-line RMW races between different narrow-element owners.
            // Position tile is dead here and supplies one aligned scalar DMA staging slot.
            if constexpr (ACCUMULATE)
                GlobalSortEvent<HardEvent::V_S>();
            else if (!valueFromScalar_)
                GlobalSortEvent<HardEvent::MTE2_S>();
            auto scalar = permLocal_.template ReinterpretCast<T>();
            for (uint32_t i = 0; i < n; ++i) {
                scalar.SetValue(0, valueLocal_.GetValue(i));
                GlobalSortEvent<HardEvent::S_MTE3>();
                CopyOut(output_[key + Offset(c + i, td_.sliceSelfStride)], scalar, 1);
                GlobalSortEvent<HardEvent::MTE3_S>();
            }
        }
    }
    __aicore__ inline void Zero(uint32_t n)
    {
        if (sumDmaPending_) {
            GlobalSortEvent<HardEvent::MTE3_V>();
            sumDmaPending_ = false;
        }
        Duplicate(sumLocal_, 0.0f, n);
    }
    __aicore__ inline void FinishSum(int64_t key, int64_t c, uint32_t n)
    {
        Load(output_, key, c, n, td_.sliceSelfStride);
        GlobalSortAdd(sumLocal_, valueLocal_, n); // Add old self exactly once.
        GlobalSortConvert(valueLocal_, sumLocal_, n);
        valueVectorPending_ = false;
        Store(key, c, n);
    }
    __aicore__ inline void Accumulate(int64_t begin, int64_t end, int64_t key, int64_t c, uint32_t n, bool left,
                                      bool right)
    {
        Zero(n);
        for (int64_t tile = begin; tile < end; tile += td_.indicesFactor) {
            const uint32_t len = GlobalSortMin<int64_t>(td_.indicesFactor, end - tile);
            CopyIn(permLocal_, perm_[tile], len);
            GlobalSortEvent<HardEvent::MTE2_S>();
            for (uint32_t i = 0; i < len; ++i) {
                const int64_t p = permLocal_.GetValue(i);
                Load(values_, p * td_.indexedValueStride, c, n, td_.sliceValueStride);
                GlobalSortAdd(sumLocal_, valueLocal_, n);
                valueVectorPending_ = true;
            }
        }
        if (!left && !right) {
            FinishSum(key, c, n);
        } else {
            GlobalSortEvent<HardEvent::V_MTE3>();
            const uint64_t slot = 2ULL * q_ + (right ? 1 : 0);
            CopyOut(partials_[slot * (td_.edgeSlotPitch / 4) + c], sumLocal_, n);
            sumDmaPending_ = true;
        }
    }
    const IndexPutV2GlobalSortTilingData& td_;
    TBuf<QuePosition::VECCALC> keyBuf_, permBuf_, valueBuf_, sumBuf_;
    LocalTensor<KeyT> keyLocal_;
    LocalTensor<PermT> permLocal_;
    LocalTensor<T> valueLocal_;
    LocalTensor<float> sumLocal_;
    GlobalTensor<KeyT> keys_;
    GlobalTensor<PermT> perm_;
    GlobalTensor<T> values_, output_;
    GlobalTensor<int64_t> meta_;
    GlobalTensor<float> partials_;
    uint32_t block_, q_;
    int64_t rowBegin_, rowEnd_, colBegin_, colEnd_;
    int64_t keyBegin_ = -1, keyEnd_ = -1;
    bool valueVectorPending_ = false, valueDmaPending_ = false, sumDmaPending_ = false;
    bool valueFromScalar_ = false;
};

// Only the compatibility path with disjoint output needs initialization. The normal in-place path skips it.
template <typename T>
__aicore__ inline void GlobalSortCopySelf(TPipe& pipe, GM_ADDR input, GM_ADDR output, int64_t numel)
{
    constexpr uint32_t COPY_TILE_BYTES = 1024;
    const uint64_t bytes = uint64_t(numel) * sizeof(T);
    const uint64_t perBlock = ((bytes / GetBlockNum() + (bytes % GetBlockNum() != 0)) + 31) / 32 * 32;
    const uint64_t begin = uint64_t(GetBlockIdx()) * perBlock;
    if (begin >= bytes)
        return;
    GlobalTensor<T> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> queue;
    pipe.InitBuffer(queue, 1, COPY_TILE_BYTES);
    const uint64_t end = GlobalSortMin<uint64_t>(bytes, begin + perBlock);
    for (uint64_t pos = begin; pos < end; pos += COPY_TILE_BYTES) {
        const uint32_t len = GlobalSortMin<uint64_t>(COPY_TILE_BYTES, end - pos);
        DataCopyExtParams copy{1, len, 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        auto local = queue.AllocTensor<T>();
        DataCopyPad(local, src[pos / sizeof(T)], copy, pad);
        queue.EnQue(local);
        local = queue.DeQue<T>();
        DataCopyPad(dst[pos / sizeof(T)], local, copy);
        queue.FreeTensor(local);
    }
    // The caller drains all pipelines once, synchronizes all blocks, then resets UB.
}

template <typename T, typename IndexT, typename KeyT, typename PermT, bool ACCUMULATE>
__aicore__ inline void GlobalSortProcess(GM_ADDR input, GM_ADDR values, GM_ADDR indices, GM_ADDR output,
                                         GM_ADDR workspace, const IndexPutV2GlobalSortTilingData& td)
{
    TPipe pipe;
    if (input != output) { // Same decision on every block; partial overlap is rejected by the caller contract.
        GlobalSortCopySelf<T>(pipe, input, output, td.selfNumel);
        SyncAll();
        pipe.Reset();
    }
    if (!td.m || !td.a)
        return;
    TBuf<QuePosition::VECCALC> basesBuf, sizesBuf, stridesBuf;
    pipe.InitBuffer(basesBuf, 64);
    pipe.InitBuffer(sizesBuf, 64);
    pipe.InitBuffer(stridesBuf, 64);
    auto bases = basesBuf.Get<uint64_t>();
    auto sizes = sizesBuf.Get<int64_t>();
    auto strides = stridesBuf.Get<int64_t>();
    ListTensorDesc list(reinterpret_cast<__gm__ void*>(indices));
    for (uint32_t j = 0; j < td.indexedDims; ++j) {
        bases.SetValue(j, reinterpret_cast<uint64_t>(list.GetDataPtr<IndexT>(j)));
        sizes.SetValue(j, td.indexedSize[j]);
        strides.SetValue(j, td.indexedSelfStride[j]);
    }
    DataSyncBarrier<MemDsbT::UB>();
    auto* keys = reinterpret_cast<__gm__ KeyT*>(workspace + td.wsLinear);
    asc_vf_call<GlobalSortKeys<IndexT, KeyT>>(dim3(GLOBAL_SORT_THREADS), td.m, td.indexedDims,
                                              reinterpret_cast<__ubuf__ uint64_t*>(bases.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ int64_t*>(sizes.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ int64_t*>(strides.GetPhyAddr()), keys);
    // Ascend950 default SyncAll includes PIPE_ALL: no additional V_S/MTE3_S is required.
    SyncAll();
    pipe.Reset();
    SortLib::SortParams sort{};
    sort.totalElements = td.m;
    sort.numTileData = td.numTileData;
    sort.tileCount = td.tileCount;
    sort.activeCores = td.activeCores;
    sort.tmpUbSize = td.tmpUbSize;
    sort.isSingleCore = td.isSingleCore;
    using CountT = std::conditional_t<sizeof(PermT) == 4, uint32_t, int64_t>;
    if (!td.isSingleCore || GetBlockIdx() == 0)
        SortLib::SortInvoke<KeyT, PermT, CountT, false>(
            &pipe, keys, reinterpret_cast<__gm__ KeyT*>(workspace + td.wsSorted),
            reinterpret_cast<__gm__ PermT*>(workspace + td.wsPerm), reinterpret_cast<__gm__ char*>(workspace), sort);
    SyncAll();
    pipe.Reset();
    GlobalSortSimd<T, KeyT, PermT, ACCUMULATE> op(pipe, values, output, workspace, td);
    op.LocalRuns();
    if constexpr (ACCUMULATE) {
        if (td.rows > 1) {
            SyncAll();
            op.Merge();
        }
    }
    op.Finish();
}

template <typename T, typename IndexT, bool ACCUMULATE>
__aicore__ inline void GlobalSortDispatch(GM_ADDR input, GM_ADDR values, GM_ADDR indices, GM_ADDR output,
                                          GM_ADDR workspace, const IndexPutV2GlobalSortTilingData& td)
{
    if (td.keyBytes == 4 && td.permBytes == 4)
        GlobalSortProcess<T, IndexT, int32_t, int32_t, ACCUMULATE>(input, values, indices, output, workspace, td);
    else if (td.keyBytes == 4)
        GlobalSortProcess<T, IndexT, int32_t, int64_t, ACCUMULATE>(input, values, indices, output, workspace, td);
    else if (td.permBytes == 4)
        GlobalSortProcess<T, IndexT, int64_t, int32_t, ACCUMULATE>(input, values, indices, output, workspace, td);
    else
        GlobalSortProcess<T, IndexT, int64_t, int64_t, ACCUMULATE>(input, values, indices, output, workspace, td);
}
} // namespace IndexPutV2
#endif
