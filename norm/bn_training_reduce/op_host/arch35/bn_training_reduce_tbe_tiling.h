/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2021. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef BN_TRAINING_REDUCE_TBE_TILING_H_
#define BN_TRAINING_REDUCE_TBE_TILING_H_

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>
#include "../../op_kernel/arch35/bn_training_reduce_tbe_tiling_data.h"

// Port of canndev 9e76f2ddf7, ops/built-in/op_tiling/tuple_reduce.{cc,h}.
// Keep the search, integer scoring and tie precedence identical to TBE.
// The BN adapter below supplies the unknown-shape TupleReduce compile info.
namespace optiling::BnTbe {
namespace TR {
typedef enum ScheduleType { NORMALCUT, REDUCECUT, HYBRIDCUT } ScheduleType;

typedef struct Tensor {
    std::int64_t dim{-1};
    std::int64_t shape[8];
    std::int64_t align{1};

    Tensor() = default;
    Tensor(std::vector<std::int64_t> V) { set(V); }
    void set(std::int64_t v)
    {
        for (std::int64_t i = 0; i < 8; ++i)
            shape[i] = v;
    };

    template <typename T>
    void set(std::vector<T> V)
    {
        dim = static_cast<std::int64_t>(V.size());
        for (std::int64_t i = 0; i < dim; ++i)
            shape[i] = static_cast<std::int64_t>(V[i]);
    };
} Tensor;

typedef struct Split {
    std::int64_t axis{-1};
    std::int64_t factor{-1};

    Split() = default;
    Split(std::int64_t a, std::int64_t b) { Set(a, b); };
    void Set(std::int64_t a, std::int64_t b)
    {
        axis = a;
        factor = b;
    };
    void Reset() { axis = factor = -1; };
} Split;

typedef struct Tile {
    Split block;
    Split ub;
    std::int64_t blockdim;
    ScheduleType sch;
    Tile() = default;
    Tile(Split Block, Split UB) { Set(Block, UB); };

    void Set(Split Block, Split UB)
    {
        block.Set(Block.axis, Block.factor);
        ub.Set(UB.axis, UB.factor);
    };
    void Set(Tile T) { Set(T.block, T.ub); };
    void Reset()
    {
        block.Reset();
        ub.Reset();
        blockdim = -1;
    }
} Tile;

typedef struct TripleTile {
    Split blocka;
    Split blockr;
    Split ub;
    std::int64_t blockdim;
    ScheduleType sch;
    TripleTile() = default;
    TripleTile(Split BlockA, Split BlockR, Split UB) { Set(BlockA, BlockR, UB); }
    void Set(Split BlockA, Split BlockR, Split UB)
    {
        blocka.Set(BlockA.axis, BlockA.factor);
        blockr.Set(BlockR.axis, BlockR.factor);
        ub.Set(UB.axis, UB.factor);
    }
    void Set(Tile T)
    {
        Set(T.block, T.block, T.ub);
        blockdim = T.blockdim;
        sch = T.sch;
    }
    void Set(TripleTile T)
    {
        Set(T.blocka, T.blockr, T.ub);
        blockdim = T.blockdim;
        sch = T.sch;
    };
    void Reset()
    {
        blocka.Reset();
        blockr.Reset();
        ub.Reset();
        blockdim = -1;
    }
} TripleTile;

inline std::int64_t TensorProduct(Tensor T);
inline std::int64_t BackwardProduct(const Tensor& T, const Split& Ti);
inline std::int64_t BlockDim(const Tensor& T, const Tensor& Axis, const Split& Ti);
inline bool Align(Tensor* T);
inline bool Tiled(const Tensor& T, const Split& Ti, Tensor* R);
inline bool MinimumTiling(const Split& A, const Split& B, Split* T);
inline bool MaximumTiling(const Split& A, const Split& B, Split* T);
inline bool BackwardTiled(const Tensor& T, const Split& S, Tensor* R);
inline bool ReduceTensor(const Tensor& T, const Tensor& Axis, Tensor* R);
inline bool ReducingTensor(const Tensor& T, const Tensor& Axis, Tensor* R);
inline bool ForwardTiling(Tensor T, const std::int64_t& Threshold, Split* Ti);
inline bool BackwardTiling(Tensor T, const std::int64_t& Threshold, Split* Ti);
inline bool ReorderTensor(const Tensor& T, const Tensor& Axis, Tensor* R, Tensor* M);
inline bool Tiled(const Tensor& T, const Split& Ti, const Tensor& Axis, Tensor* R, bool Mirror = false);
inline std::int64_t Score(const Tensor& T, const Tile& Ti, const Tensor& Axis, const Tensor& R, Tensor* TiledTensor,
                          Tensor* ReorderT, Tensor* ReorderM);
inline double TilingScore(const std::int64_t& block_dim, const std::int64_t& ub_usage, const std::int64_t& mte2,
                          const std::int64_t& mte3, const std::int64_t& atomic);
} // namespace TR

template <typename T>
inline T CeilDiv(T x, T y)
{
    return 1 + (x - 1) / y;
}

inline void SearchFactor(const std::int64_t& CoreNum, const std::int64_t& Ax, const std::int64_t& Rx,
                         std::pair<std::int64_t, std::int64_t>& factor, std::int64_t& hybrid_blockdim)
{
    for (std::int64_t p = CoreNum; p > 0; --p) {
        std::int64_t ai = CeilDiv(Ax, p);
        std::int64_t ao = CeilDiv(Ax, ai);
        std::int64_t ri = CeilDiv(Rx, CoreNum / ao);
        std::int64_t ro = CeilDiv(Rx, ri);
        if (hybrid_blockdim < ao * ro) {
            factor.first = ai;
            factor.second = ri;
            hybrid_blockdim = ao * ro;
            if (hybrid_blockdim == CoreNum) {
                return;
            }
        }
    }
    return;
}

inline std::int64_t TR::TensorProduct(Tensor T)
{
    std::int64_t product = {1};
    Align(&T);
    for (std::int64_t i = 0; i < T.dim; ++i) {
        product *= T.shape[i];
    }
    return product;
}

inline bool TR::Align(Tensor* T)
{
    T->shape[T->dim - 1] = CeilDiv(T->shape[T->dim - 1], T->align) * T->align;
    return true;
}

inline bool TR::ReduceTensor(const Tensor& T, const Tensor& Axis, Tensor* R)
{
    if (T.dim != Axis.dim) {
        return false;
    }
    R->dim = T.dim;
    for (std::int64_t i = 0; i < T.dim; ++i) {
        R->shape[i] = Axis.shape[i] ? 1 : T.shape[i];
    }
    return true;
}

inline bool TR::ReducingTensor(const Tensor& T, const Tensor& Axis, Tensor* R)
{
    if (T.dim != Axis.dim) {
        return false;
    }
    R->dim = T.dim;
    for (std::int64_t i = 0; i < T.dim; ++i) {
        R->shape[i] = Axis.shape[i] ? T.shape[i] : 1;
    }
    return true;
}

inline bool TR::ForwardTiling(Tensor T, const std::int64_t& Threshold, Split* Ti)
{
    std::int64_t tmp{1};
    std::int64_t r_ptr{-1};
    Align(&T);
    r_ptr = 0;
    tmp = T.shape[0];
    while (r_ptr < T.dim - 1 && tmp < Threshold) {
        tmp *= T.shape[++r_ptr];
    }
    Ti->axis = r_ptr;
    Ti->factor = std::min(T.shape[Ti->axis], CeilDiv(T.shape[r_ptr], Threshold / (tmp / T.shape[r_ptr])));

    // Optimize
    while (Ti->axis > 0 && Ti->factor == T.shape[Ti->axis]) {
        Ti->axis--;
        Ti->factor = 1;
    }
    return true;
}

inline bool TR::BackwardTiling(Tensor T, const std::int64_t& Threshold, Split* Ti)
{
    std::int64_t tmp{1};
    std::int64_t r_ptr = T.dim;
    Align(&T);
    while (r_ptr > 0 && tmp < Threshold) {
        tmp *= T.shape[--r_ptr];
    }
    Ti->axis = r_ptr;
    Ti->factor = std::min(T.shape[Ti->axis], Threshold / (tmp / T.shape[r_ptr]));

    // Optimize
    while (Ti->axis > 0 && Ti->factor == T.shape[Ti->axis]) {
        Ti->axis--;
        Ti->factor = 1;
    }
    return true;
}

inline bool TR::MinimumTiling(const Split& A, const Split& B, Split* T)
{
    if (A.axis != B.axis) {
        T->axis = A.axis < B.axis ? A.axis : B.axis;
        T->factor = A.axis < B.axis ? A.factor : B.factor;
    } else {
        T->axis = A.axis;
        T->factor = A.factor > B.factor ? A.factor : B.factor;
    }
    return true;
}

inline bool TR::MaximumTiling(const Split& A, const Split& B, Split* T)
{
    if (A.axis != B.axis) {
        T->axis = A.axis > B.axis ? A.axis : B.axis;
        T->factor = A.axis > B.axis ? A.factor : B.factor;
    } else {
        T->axis = A.axis;
        T->factor = A.factor < B.factor ? A.factor : B.factor;
    }
    return true;
}

inline bool TR::Tiled(const Tensor& T, const Split& Ti, Tensor* R)
{
    R->dim = T.dim;
    R->align = T.align;
    for (std::int64_t i = 0; i < Ti.axis; ++i) {
        R->shape[i] = 1;
    }
    for (std::int64_t i = Ti.axis + 1; i < T.dim; ++i) {
        R->shape[i] = T.shape[i];
    }
    R->shape[Ti.axis] = Ti.factor;
    return true;
}

inline bool TR::Tiled(const Tensor& T, const Split& Ti, const Tensor& Axis, Tensor* R, bool Mirror)
{
    R->dim = T.dim;
    R->align = T.align;
    for (std::int64_t i = 0; i < Ti.axis; ++i) {
        R->shape[i] = Axis.shape[i] ^ Mirror ? 1 : T.shape[i];
    }
    for (std::int64_t i = Ti.axis + 1; i < T.dim; ++i) {
        R->shape[i] = T.shape[i];
    }
    R->shape[Ti.axis] = Ti.factor;
    return true;
}

inline bool TR::BackwardTiled(const Tensor& T, const Split& S, Tensor* R)
{ // [X, X, f, 1, 1]
    R->dim = T.dim;
    R->align = T.align;
    R->shape[S.axis] = std::min(CeilDiv(T.shape[S.axis], S.factor), T.shape[S.axis]);
    for (std::int64_t i = 0; i < S.axis; ++i) {
        R->shape[i] = T.shape[i];
    }
    for (std::int64_t i = S.axis + 1; i < T.dim; ++i) {
        R->shape[i] = 1;
    }
    return true;
}

inline bool TR::ReorderTensor(const Tensor& T, const Tensor& Axis, Tensor* R, Tensor* M)
{
    if (T.dim != Axis.dim) {
        return false;
    }
    std::int64_t w_ptr{0};
    M->dim = R->dim = T.dim;
    for (std::int64_t i = 0; i < T.dim - 1; ++i) {
        if (!Axis.shape[i]) {
            R->shape[w_ptr] = T.shape[i];
            M->shape[w_ptr++] = i;
        }
    }
    for (std::int64_t i = 0; i < T.dim - 1; ++i) {
        if (Axis.shape[i]) {
            R->shape[w_ptr] = T.shape[i];
            M->shape[w_ptr++] = i;
        }
    }
    M->shape[T.dim - 1] = T.dim - 1;
    R->shape[T.dim - 1] = T.shape[T.dim - 1];
    R->align = T.align;
    return true;
}

inline std::int64_t TR::BlockDim(const Tensor& T, const Tensor& Axis, const Split& Ti)
{
    std::int64_t block_dim = CeilDiv(T.shape[Ti.axis], Ti.factor);
    for (std::int64_t i = 0; i < Ti.axis; ++i) {
        block_dim *= Axis.shape[i] == Axis.shape[Ti.axis] ? T.shape[i] : 1;
    }
    return block_dim;
}

inline std::int64_t TR::BackwardProduct(const Tensor& T, const Split& Ti)
{
    std::int64_t tmp = std::min(Ti.factor, T.shape[Ti.axis]);
    for (std::int64_t i = T.dim - 1; i > Ti.axis; --i) {
        tmp *= T.shape[i];
    }
    return tmp;
}

inline double TR::TilingScore(const std::int64_t& block_dim, const std::int64_t& ub_usage, const std::int64_t& mte2,
                              const std::int64_t& mte3, const std::int64_t& atomic)
{
    double score{0};
    double package_usage = (mte2 * 2 / 256.0) / CeilDiv(mte2 * 2, static_cast<std::int64_t>(256));
    score += block_dim * ub_usage * package_usage; // real data throughput
    score -= atomic * mte3 * block_dim;            // atomic add mte3 lock cache
    return score;
}

inline std::int64_t TR::Score(const Tensor& T, const Tile& Ti, const Tensor& Axis, const Tensor& R, Tensor* TiledTensor,
                              Tensor* ReorderT, Tensor* ReorderM)
{
    TR::Split cmp;
    TR::Split reorder;
    bool Atomic = Axis.shape[Ti.block.axis];
    Tiled(T, Ti.block, Axis, TiledTensor, !Atomic);
    ReorderTensor(*TiledTensor, Axis, ReorderT, ReorderM);
    MaximumTiling(Ti.block, Ti.ub, &cmp);
    for (std::int64_t i = 0; i < ReorderM->dim; ++i) {
        if (ReorderM->shape[i] == Ti.ub.axis) {
            reorder.axis = i;
            break;
        }
    }
    reorder.factor = Ti.ub.factor;

    std::int64_t atomic = Atomic ? 1 : 0;
    std::int64_t block_dim = BlockDim(T, Axis, Ti.block);
    std::int64_t ub_usage = BackwardProduct(*ReorderT, reorder);
    std::int64_t mte2 = BackwardProduct(T, cmp);
    std::int64_t mte3 = BackwardProduct(R, Ti.block);
    return TilingScore(block_dim, ub_usage, mte2, mte3, atomic);
}

class Solver {
public:
    bool Run(const int64_t* shape, int32_t rank, int64_t coreNum, int64_t ubBytes, bool inputFp32,
             BNTrainingReduceTbeTilingData& result)
    {
        if ((rank != 2 && rank != 3) || coreNum <= 0 || ubBytes < 4096) {
            return false;
        }
        coreNum_ = coreNum;
        tensor.dim = reduce_axis.dim = rank;
        int64_t total = 1;
        for (int32_t i = 0; i < rank; ++i) {
            if (shape[i] <= 0 || shape[i] > std::numeric_limits<int64_t>::max() / total / 32) {
                return false;
            }
            total *= shape[i];
            tensor.shape[i] = shape[i];
            reduce_axis.shape[i] = i == 1 ? 0 : 1;
        }
        tensor.align = inputFp32 ? 8 : 16;
        TR::ReduceTensor(tensor, reduce_axis, &reduced_tensor);
        TR::ReducingTensor(tensor, reduce_axis, &reducing_tensor);
        // BufferSize.dynamic_estimate: reserve 2048 B; grande/short ratio 2;
        // two short tuple outputs; live grande count 2 (fp32) or 3 (cast).
        const int64_t ubBlocks = (ubBytes - 2048) / 32;
        for (int32_t schedule = 0; schedule < 2; ++schedule) {
            const int64_t grandeCount = (inputFp32 ? 3 : 4) + schedule;
            const int64_t shortBlocks = CeilDiv(ubBlocks, 2 * grandeCount + 2);
            bufferElements_[schedule] = (ubBlocks - 2 * shortBlocks) / grandeCount * 8;
            shortElements_[schedule] = shortBlocks * 8;
        }
        Tiling();
        Profiling();
        if (ActualTile.blockdim <= 0 || ActualTile.blockdim > coreNum || ActualTile.ub.factor <= 0) {
            return false;
        }
        result = {};
        std::copy_n(shape, rank, result.shape);
        result.rank = rank;
        result.schedule = ActualTile.sch;
        result.blockAxis = ActualTile.blocka.axis;
        result.blockFactor = ActualTile.blocka.factor;
        result.blockAFactor = ActualTile.blocka.factor;
        result.blockRFactor = ActualTile.blockr.factor;
        result.ubAxis = ActualTile.ub.axis;
        result.ubFactor = ActualTile.ub.factor;
        result.blockDim = ActualTile.blockdim;
        const int32_t bufferKind = ActualTile.sch == TR::HYBRIDCUT ? 1 : 0;
        result.bufferElements = bufferElements_[bufferKind];
        result.shortBufferElements = shortElements_[bufferKind];
        return true;
    }

private:
    bool Tiling();
    bool Profiling();
    int64_t coreNum_ = 0;
    int64_t bufferElements_[2] = {};
    int64_t shortElements_[2] = {};
    int64_t CoreNum = 0;
    int64_t BlockSize = 32;
    int64_t BufferElem = 0;
    TR::Tensor tensor, reduce_axis, reduced_tensor, reducing_tensor;
    TR::Tensor tiled_tensor, temp_tensor, reorder_tensor, reorder_map;
    TR::Split UB, Block, Check;
    TR::Tile NormalCut, ReduceCut;
    TR::TripleTile HybridCut, ActualTile;
};
inline bool Solver::Tiling()
{
    CoreNum = coreNum_;
    BlockSize = 32;
    NormalCut.Reset();
    ReduceCut.Reset();
    HybridCut.Reset();

    { // Hybrid Cut Schedule
        BufferElem = bufferElements_[1];
        TR::BackwardTiling(tensor, BufferElem, &UB);
        HybridCut.ub.Set(UB.axis, UB.factor);
        HybridCut.blockdim = 1;
        TR::BackwardTiled(tensor, UB, &tiled_tensor);
        TR::ReducingTensor(tiled_tensor, reduce_axis, &temp_tensor);
        std::int64_t Rx = TR::TensorProduct(temp_tensor);
        TR::ReduceTensor(tiled_tensor, reduce_axis, &temp_tensor);
        std::int64_t Ax = TR::TensorProduct(temp_tensor);
        if (Rx == 1 || Ax == TR::TensorProduct(reduced_tensor)) {
            HybridCut.blockdim = -1;
        }
        if (HybridCut.blockdim > 0) {
            std::int64_t hybrid_blockdim = 0;
            std::pair<std::int64_t, std::int64_t> factor(1, 1);
            SearchFactor(CoreNum, Ax, Rx, factor, hybrid_blockdim);
            HybridCut.blocka.Set(0, factor.first);
            HybridCut.blockr.Set(1, factor.second);
            HybridCut.blockdim = hybrid_blockdim;
        }
        HybridCut.sch = TR::ScheduleType::HYBRIDCUT;
    }
    BufferElem = bufferElements_[0];
    std::int64_t double_times = 2;
    if (TR::TensorProduct(reduced_tensor) < BufferElem / double_times) {
        // Block Cut Reduce Axis
        TR::ForwardTiling(reducing_tensor, CoreNum, &Block);
        if (!reduce_axis.shape[Block.axis]) {
            while (!reduce_axis.shape[Block.axis] && Block.axis < reduce_axis.dim - 1 && Block.axis >= 0) {
                Block.axis++;
            }
            while (!reduce_axis.shape[Block.axis] && Block.axis > 0 && Block.axis <= reduce_axis.dim - 1) {
                Block.axis--;
            }
            Block.factor = reducing_tensor.shape[Block.axis];
        }
        TR::Tiled(tensor, Block, reduce_axis, &tiled_tensor, false);
        TR::ReorderTensor(tiled_tensor, reduce_axis, &reorder_tensor, &reorder_map);
        TR::BackwardTiling(reorder_tensor, BufferElem, &UB);
        std::int64_t refine = UB.factor;
        while (refine > 0 && reorder_tensor.shape[UB.axis] % refine != 0) {
            refine--;
        }
        if (UB.factor < double_times * refine) {
            UB.factor = refine;
        }
        UB.axis = reorder_map.shape[UB.axis];
        ReduceCut.Set(Block, UB);
        ReduceCut.blockdim = TR::BlockDim(tensor, reduce_axis, Block);
        ReduceCut.sch = TR::ScheduleType::REDUCECUT;
    }
    if (TR::TensorProduct(reduced_tensor) > BlockSize) { // Block Cut Normal Axis
        std::int64_t double_times = 2;
        TR::ForwardTiling(reduced_tensor, CoreNum, &Block);
        TR::BackwardTiling(reduced_tensor, BlockSize / 4, &Check);
        TR::MinimumTiling(Block, Check, &Block);
        TR::BackwardTiling(reduced_tensor, BufferElem / double_times, &Check);
        TR::MaximumTiling(Block, Check, &Block);
        if (reduce_axis.shape[Block.axis]) {
            while (reduce_axis.shape[Block.axis] && Block.axis < reduce_axis.dim - 1 && Block.axis >= 0) {
                Block.axis++;
            }
            while (reduce_axis.shape[Block.axis] && Block.axis > 0 && Block.axis <= reduce_axis.dim - 1) {
                Block.axis--;
            }
            Block.factor = reduced_tensor.shape[Block.axis];
        }
        TR::Tiled(tensor, Block, reduce_axis, &tiled_tensor, true);
        TR::ReorderTensor(tiled_tensor, reduce_axis, &reorder_tensor, &reorder_map);
        TR::BackwardTiling(reorder_tensor, BufferElem, &UB);
        UB.axis = reorder_map.shape[UB.axis];
        if (UB.axis < Block.axis && reduce_axis.shape[Block.axis] == reduce_axis.shape[UB.axis]) {
            UB.axis = Block.axis;
            UB.factor = Block.factor;
        }
        NormalCut.Set(Block, UB);
        NormalCut.blockdim = TR::BlockDim(tensor, reduce_axis, Block);
        NormalCut.sch = TR::ScheduleType::NORMALCUT;
    } else { // Single Core
        for (std::int64_t i = 0; i < reduce_axis.dim; ++i) {
            if (reduce_axis.shape[i] == 0) {
                Block.axis = i;
                Block.factor = tensor.shape[i];
                break;
            }
        }
        TR::Tiled(tensor, Block, reduce_axis, &tiled_tensor, true);
        TR::ReorderTensor(tiled_tensor, reduce_axis, &reorder_tensor, &reorder_map);
        TR::BackwardTiling(reorder_tensor, BufferElem, &UB);
        UB.axis = reorder_map.shape[UB.axis];
        NormalCut.Set(Block, UB);
        NormalCut.blockdim = TR::BlockDim(tensor, reduce_axis, Block);
        NormalCut.sch = TR::ScheduleType::NORMALCUT;
    }
    return true;
}

inline bool Solver::Profiling()
{
    std::int64_t mte2 = TR::BackwardProduct(tensor, HybridCut.ub);
    std::int64_t mte3 = HybridCut.blocka.factor * TR::BackwardProduct(reduced_tensor, HybridCut.ub);
    double NormalCutScore = NormalCut.blockdim < 0 ? -std::numeric_limits<double>::max() :
                                                     TR::Score(tensor, NormalCut, reduce_axis, reduced_tensor,
                                                               &tiled_tensor, &reorder_tensor, &reorder_map);
    double ReduceCutScore = ReduceCut.blockdim < 0 ? -std::numeric_limits<double>::max() :
                                                     TR::Score(tensor, ReduceCut, reduce_axis, reduced_tensor,
                                                               &tiled_tensor, &reorder_tensor, &reorder_map);
    double HybridCutScore = HybridCut.blockdim < 0 ? -std::numeric_limits<double>::max() :
                                                     TR::TilingScore(HybridCut.blockdim, mte2, mte2, mte3, 1);
    double MaximumScore = std::max({NormalCutScore, ReduceCutScore, HybridCutScore});

    ActualTile.Set(NormalCut);
    if (MaximumScore == HybridCutScore) {
        ActualTile.Set(HybridCut);
    }
    if (MaximumScore == ReduceCutScore) {
        ActualTile.Set(ReduceCut);
    }
    if (MaximumScore == NormalCutScore) {
        ActualTile.Set(NormalCut);
    }
    return true;
}

} // namespace optiling::BnTbe
#endif
