// [REF_SAMPLE] BEGIN: original sample kernel implementation (disabled)
#if 0
// =============================================================================
// bn_training_reduce_package/op_kernel/arch35/bn_training_reduce_kernel.h
// =============================================================================
//
// ROLE: Ascend C kernel implementation for BNTrainingReduce on arch35 (Ascend 950).
//   This file contains the complete device-side kernel logic for computing
//   y = x * scale + bias with broadcasting support. It implements:
//
//   1. BNTrainingReduceKernel<T, RANK> class — the main kernel orchestrator
//      - Init(): binds GM tensors, allocates UB buffers, computes NDDMA params
//      - Process(): dispatches to FP32 or Cast path based on dtype
//
//   2. FP32 computation path (ProcessFP32/TileFP32):
//      - Direct float computation without type casting
//      - Uses Mul for scale-only, MulAddDst wrapper for scale+bias
//      - Double-buffered pipeline with event synchronization
//
//   3. FP16/BF16 computation path (ProcessWithCast/TileCast):
//      - CopyIn from GM, Cast to FP32, compute, Cast back to original dtype
//      - Maintains higher precision during computation
//
//   4. Helper functions:
//      - GetCoreRange(): compute per-core tile range from multicore params
//      - GetUBSplitRange(): determine tile size for current outer-tile index
//      - FlatToEffectiveCoord(): map flat tile index to multi-dim coordinates
//      - CalcInputOffset/CalcOutputOffset(): compute GM offset from strides
//      - CopyInBrc(): NDDMA copy with broadcast support
//      - CopyOutOne(): DataCopyPad output from UB to GM
//      - BNTrainingReduceMulAddVF(): vector function for mul-add (called via asc_vf_call)
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : BNTrainingReduce   — BNTrainingReduceKernel class, BNTrainingReduceMulAddVF function
//   snake_case   : bn_training_reduce  — filename
//   UPPER_SNAKE  : BN_TRAINING_REDUCE  — (not directly used)
//
// NAME REPLACEMENT RULES (to create FooBar operator):
//   BNTrainingReduceKernel → FooBarKernel
//   BNTrainingReduceMulAddVF → FooBarMulAddVF
//   bn_training_reduce_kernel → foo_bar_kernel                     (filename)
//   kMaxInputSlots, kMaxOutputSlots, kPhysNodes: rename only if op changes
//   arch35 → appropriate arch directory for target hardware
//
// =============================================================================

#pragma once
#include "kernel_operator.h"                    // Ascend C core framework
#include "bn_training_reduce_tiling_struct.h"          // BNTrainingReduceTilingData<RANK>, SplitResult, etc.
#include "bn_training_reduce_struct.h"                 // BN_TRAINING_REDUCE_RANK_4/8 (not directly used here)

// ---------------------------------------------------------------------------
// Forward declaration of the vector function for mul-add
//
// BNTrainingReduceMulAddVF computes: dst = src0 * src1 + dst
// It is a wrapper around AscendC::Reg::MulAddDst that works on vector
// registers. The function loads src0, src1, and dst from UB, computes
// the fused multiply-add, and stores back to dst.
//
// T is float (the function signature is declared with T for genericity,
// but the implementation is instantiated only for float in this kernel).
//
// Parameters:
//   dstAddr  — address of destination buffer (also one of the operands)
//   src0Addr — address of first source (multiplier)
//   src1Addr — address of second source (multiplicand)
//   count    — total number of elements to process
//   oneRepeatSize — elements per repeat (typically VL_F32, the vector length)
//   repeatTimes   — number of repeat iterations
//
// asc_vf_call<F>(args...): Calls the vector function F with UB buffer pointers.
//   This is the Ascend C mechanism for invoking custom vector functions
//   on the vector processing unit.
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void BNTrainingReduceMulAddVF(
    __ubuf__ T* dstAddr, __ubuf__ T* src0Addr, __ubuf__ T* src1Addr,
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes);

// ---------------------------------------------------------------------------
// GetCoreRange — compute per-core tile range [start, end)
//
// Given the multicore distribution parameters, computes which tiles this
// core should process. First cores_tail cores get tiles_main+1 tiles;
// remaining cores get tiles_main tiles.
//
// Parameters:
//   core_id     — this core's block index (GetBlockIdx())
//   tiles_main   — base tiles per core
//   cores_tail   — number of cores that get an extra tile
//   start       — [OUT] first tile index for this core (inclusive)
//   end         — [OUT] last tile index for this core (exclusive)
// ---------------------------------------------------------------------------
__aicore__ inline void GetCoreRange(int64_t core_id, int64_t tiles_main, int64_t cores_tail,
    int64_t& start, int64_t& end)
{
    // Cores 0..cores_tail-1 get tiles_main+1 tiles each
    // Cores cores_tail.. get tiles_main tiles each
    if (core_id < cores_tail) {
        start = core_id * (tiles_main + 1);
        end = start + tiles_main + 1;
    } else {
        start = cores_tail * (tiles_main + 1) + (core_id - cores_tail) * tiles_main;
        end = start + tiles_main;
    }
}

// ---------------------------------------------------------------------------
// GetUBSplitRange — determine the inner chunk size for a given outer tile
//
// For the last outer tile (a_o_off == a_o - 1), returns a_i_tail
// (handling the remainder). For all other tiles, returns a_i.
//
// Parameters:
//   a_o_off    — current outer tile index (0..a_o-1)
//   a_o        — total number of outer tiles
//   a_i        — normal inner chunk size
//   a_i_tail   — inner chunk size for the last tile (handles remainder)
// ---------------------------------------------------------------------------
__aicore__ inline int64_t GetUBSplitRange(
    int64_t a_o_off, int64_t a_o, int64_t a_i, int64_t a_i_tail)
{
    return (a_o_off == a_o - 1) ? a_i_tail : a_i;
}

// ---------------------------------------------------------------------------
// FlatToEffectiveCoord — map flat tile index to multi-dimensional coordinates
//
// The flat tile index is decoded into effective coordinates for the broadcast
// shape. The split axis gets the current a_i offset; dimensions before the
// split axis are decoded from the flat index; dimensions after the split axis
// are set to 0 (filled by the NDDMA copy).
//
// Parameters:
//   flat        — flat tile index
//   max_bro_shape — broadcast shape dimensions
//   rank        — number of dimensions
//   split_axis  — the axis being split for tiling
//   a_i         — elements per tile along split axis
//   a_o         — number of tiles along split axis
//   eff_coord   — [OUT] effective coordinate array (size rank)
//
// Returns: bool — true on success
//
// Example:
//   max_bro_shape = [3, 5, 4], split_axis = 1, a_i = 2, a_o = 3 (5/2 ceiling)
//   For flat=5: a_o_off = 5%3 = 2, outer = 5/3 = 1
//     dimension 0 (before split): outer % 3 = 1 ⇒ eff_coord[0] = 1
//     dimension 1 (split axis): 2 * 2 = 4 ⇒ eff_coord[1] = 4
// ---------------------------------------------------------------------------
__aicore__ inline bool FlatToEffectiveCoord(int64_t flat, const int64_t* max_bro_shape,
    int64_t rank, int64_t split_axis, int64_t a_i, int64_t a_o, int64_t* eff_coord)
{
    // Initialize all coordinates to 0
    for (int64_t d = 0; d < rank; d++)
        eff_coord[d] = 0;
    if (a_o <= 0) return false;
    // Decompose flat index: a_o_off = flat % a_o, outer = flat / a_o
    int64_t a_o_off = flat % a_o;
    int64_t outer = flat / a_o;
    // Decode outer product into coordinates for dimensions before split_axis
    // (row-major order: outermost dim first)
    for (int64_t d = split_axis - 1; d >= 0; d--) {
        eff_coord[d] = outer % max_bro_shape[d];
        outer /= max_bro_shape[d];
    }
    // The split axis gets the starting offset within this outer tile
    eff_coord[split_axis] = a_o_off * a_i;
    return true;
}

// ---------------------------------------------------------------------------
// CalcInputOffset — compute flat GM offset for an input tensor
//
// Uses the effective coordinate and per-dimension strides to compute
// the flattened linear offset into the tensor's global memory buffer.
//
// offset = sum(eff_coord[d] * strides[d]) for d in 0..rank-1
//
// Note: CalcInputOffset and CalcOutputOffset are identical functions.
// They are kept separate for semantic clarity (reading inputs vs writing outputs).
// ---------------------------------------------------------------------------
__aicore__ inline int64_t CalcInputOffset(
    const int64_t* eff_coord, const int64_t* strides, int64_t rank)
{
    int64_t offset = 0;
    for (int64_t d = 0; d < rank; d++)
        offset += eff_coord[d] * strides[d];
    return offset;
}

__aicore__ inline int64_t CalcOutputOffset(
    const int64_t* eff_coord, const int64_t* strides, int64_t rank)
{
    int64_t offset = 0;
    for (int64_t d = 0; d < rank; d++)
        offset += eff_coord[d] * strides[d];
    return offset;
}

// ===========================================================================
// class BNTrainingReduceKernel<T, RANK>
//
// The main kernel class for BNTrainingReduce computation.
//
// Template parameters:
//   T    — data type (float, half/BFloat16)
//   RANK — compile-time rank (4 or 8)
//
// Class members:
//   ND              — NDDMA dimension count: min(RANK, 5) for the NDDMA engine
//   NEED_CAST       — true if T is not float (FP16/BF16 need cast to FP32 for compute)
//   VL_F32          — vector length in FP32 elements (= 256 bits / 32 bits = 8)
//   pipe_           — AscendC pipe object for UB buffer management and event synchronization
//   td_             — pointer to tiling data (read-only, populated by host tiling)
//   gmIn_           — array of GlobalTensor views for input tensors
//   gmOut_          — array of GlobalTensor views for output tensors
//   buf_            — array of kPhysNodes UB buffers (each per_buf_bytes)
//   nddmaParams_    — NDDMA parameters per input slot (for multi-dim copy)
//   nddmaOuterIters_ — number of outer loop iterations for NDDMA per input
//   nddma_dims_     — actual NDDMA dimension count
//
// To create FooBar:
//   - Rename class to FooBarKernel
//   - Adjust input/output counts if FooBar has different tensor counts
//   - Replace the computation logic (Mul/MulAddDst) with FooBar's logic
// ===========================================================================
template <typename T, int64_t RANK>
class BNTrainingReduceKernel {
    // ND: NDDMA supports up to 5 dimensions. If rank exceeds 5, we use 5 NDDMA
    // dims and handle remaining outer dims via software loop.
    static constexpr int64_t ND = (RANK <= 5) ? RANK : 5;

    // NEED_CAST: FP16/BF16 inputs need to be cast to FP32 for computation
    // (maintains higher precision), then cast back for output.
    static constexpr bool NEED_CAST = !std::is_same_v<T, float>;

    // VL_F32: Ascend C vector length in FP32 elements.
    // GetVecLen() returns the vector register width in bytes (typically 32).
    // VL_F32 = 32 / 4 = 8 FP32 elements per vector operation.
    static constexpr uint32_t VL_F32 = AscendC::GetVecLen() / sizeof(float);

    AscendC::TPipe pipe_;                                       // Pipe for buffer allocation and events
    const BNTrainingReduceTilingData<RANK>* td_;                      // Tiling data from host
    AscendC::GlobalTensor<T> gmIn_[kMaxInputSlots];             // Input tensor views (x, scale, bias)
    AscendC::GlobalTensor<T> gmOut_[kMaxOutputSlots];           // Output tensor views (y)
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_[kPhysNodes];// UB buffers (4 buffers for double-buffering)
    // NDDMA (Non-contiguous Data DMA) parameters for per-input broadcast copy
    AscendC::MultiCopyParams<T, ND> nddmaParams_[kMaxInputSlots];
    int64_t nddmaOuterIters_[kMaxInputSlots];                   // Outer loop iterations beyond NDDMA dims
    int64_t nddma_dims_;                                        // Actual NDDMA dimension count

public:
    // -----------------------------------------------------------------------
    // Init(inputs, outputs, td) — initialize kernel buffers and parameters
    //
    // Sets up:
    //   - GlobalTensor views for each input and output GM address
    //   - UB buffers (kPhysNodes buffers, each per_buf_bytes in size)
    //   - NDDMA parameters for efficient multi-dimensional copy with broadcast
    //
    // The NDDMA (Non-contiguous Data DMA) setup pre-computes loop sizes and
    // strides for copying data from GM to UB with broadcast support. This
    // avoids per-tile NDDMA parameter computation and enables hardware-optimal
    // data transfer patterns.
    //
    // Parameters:
    //   inputs  — array of kMaxInputSlots GM_ADDR values (GM pointers)
    //   outputs — array of kMaxOutputSlots GM_ADDR values
    //   td      — pointer to tiling data struct (contains shapes/splits/strides)
    // -----------------------------------------------------------------------
    __aicore__ inline void Init(GM_ADDR inputs[kMaxInputSlots], GM_ADDR outputs[kMaxOutputSlots],
                                const BNTrainingReduceTilingData<RANK>* td)
    {
        td_ = td;
        // SetGlobalBuffer: Wrap GM addresses as GlobalTensor objects.
        // (__gm__ T*) cast is needed to get the correct typed pointer.
        for (int i = 0; i < kMaxInputSlots; i++)
            gmIn_[i].SetGlobalBuffer((__gm__ T*)inputs[i]);
        for (int i = 0; i < kMaxOutputSlots; i++)
            gmOut_[i].SetGlobalBuffer((__gm__ T*)outputs[i]);

        // Allocate UB buffers via pipe_. Each buffer is per_buf_bytes in size.
        // TBuf<TPosition::VECCALC> places the buffer in the vector calculation
        // space of UB, optimized for vector arithmetic operations.
        for (int i = 0; i < kPhysNodes; i++)
            pipe_.InitBuffer(buf_[i], td_->per_buf_bytes);

        // Pre-compute NDDMA parameters for each input tensor.
        // NDDMA allows multi-dimensional copy from GM to UB with per-dimension
        // strides. This is more efficient than iterating and copying element-by-element.
        //
        // Dimensions from split_axis to the end are handled by NDDMA.
        // The last NDDMA dimension is the inner dimension (elements per tile).
        // Dimensions before split_axis are handled by the outer tiling loop.
        const int64_t* dstShape = td_->max_bro_shape;
        int64_t k = td_->split.axis;
        // nddma_dims_: number of dimensions handled by NDDMA
        // = RANK - split_axis, capped at ND (5)
        nddma_dims_ = (RANK - k <= ND) ? (RANK - k) : ND;

        for (int inp = 0; inp < kMaxInputSlots; inp++) {
            int64_t inner = 1;
            int64_t nd = 0;
            // Build NDDMA loop descriptor from innermost dimensions outward,
            // stopping at the split axis (k).
            for (int64_t d = RANK - 1; d >= k && nd < ND; d--) {
                // loopSize: number of elements in this dimension
                //   For the split axis (d == k): 0 initially (set per-tile in CopyInBrc)
                //   For inner dimensions: actual dimension size
                nddmaParams_[inp].loopInfo.loopSize[nd]      = (d == k) ? 0 : dstShape[d];
                // loopSrcStride: stride in source (GM) for this dimension
                nddmaParams_[inp].loopInfo.loopSrcStride[nd] = td_->input_strides[inp][d];
                // loopDstStride: stride in destination (UB) for this dimension
                //   UB is laid out contiguous, so inner=product of earlier dims
                nddmaParams_[inp].loopInfo.loopDstStride[nd] = inner;
                // loopLpSize/loopRpSize: 0 (no padding for left/right panning)
                nddmaParams_[inp].loopInfo.loopLpSize[nd]     = 0;
                nddmaParams_[inp].loopInfo.loopRpSize[nd]     = 0;
                // inner accumulates for UB stride calculation
                inner *= (d == k) ? td_->split.a_i : dstShape[d];
                nd++;
            }
            // Fill remaining NDDMA dimensions with size=1 (no-op dimensions)
            for (; nd < ND; nd++) {
                nddmaParams_[inp].loopInfo.loopSize[nd]      = 1;
                nddmaParams_[inp].loopInfo.loopSrcStride[nd] = 0;
                nddmaParams_[inp].loopInfo.loopDstStride[nd] = inner;
                nddmaParams_[inp].loopInfo.loopLpSize[nd]     = 0;
                nddmaParams_[inp].loopInfo.loopRpSize[nd]     = 0;
            }
            // nddmaOuterIters_: number of outer software-loop iterations
            // for dimensions between split_axis and (RANK - nddma_dims_).
            nddmaOuterIters_[inp] = 1;
            for (int64_t d = k; d < RANK - nddma_dims_; d++)
                nddmaOuterIters_[inp] *= (d == k) ? td_->split.a_i : dstShape[d];
        }
    }

    // -----------------------------------------------------------------------
    // Process() — main kernel execution entry
    //
    // Dispatches to the appropriate compute path based on data type:
    //   float → ProcessFP32 (direct computation)
    //   FP16/BF16 → ProcessWithCast (cast to FP32, compute, cast back)
    //
    // NEED_CAST is a compile-time constant, so the unused branch is eliminated.
    // -----------------------------------------------------------------------
    __aicore__ inline void Process()
    {
        if constexpr (NEED_CAST) {
            ProcessWithCast();
        } else {
            ProcessFP32();
        }
    }

private:
    // -----------------------------------------------------------------------
    // PipeEvents — holds event IDs for pipeline synchronization
    //
    // Ascend C uses event-based synchronization between MTE (Memory Transfer
    // Engine) and V (Vector) units:
    //   mte2toV: MTE2→V event (data arrived in UB from GM, ready for compute)
    //   vtoMte2: V→MTE2 event (UB buffer free, ready for next copy-in)
    //   vtoMte3: V→MTE3 event (computation done, ready for copy-out to GM)
    //   mte3toMte2: MTE3→MTE2 event (copy-out done, UB buffer can be reused)
    //
    // These events enable the double-buffered pipeline to overlap data transfer
    // with computation across multiple UB buffers.
    // -----------------------------------------------------------------------
    struct PipeEvents { int32_t mte2toV; int32_t vtoMte2; int32_t vtoMte3; int32_t mte3toMte2; };

    // FetchEvents: Allocates and returns 4 hardware event IDs for this iteration.
    // FetchEventID is a per-iteration allocation; events must be re-fetched for
    // each pipeline stage.
    __aicore__ inline PipeEvents FetchEvents()
    {
        return {
            static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V)),
            static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE2)),
            static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3)),
            static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2)),
        };
    }

    // ComputeInnerCount: Returns the product of dimensions after the split axis.
    // This is the number of "inner" elements per split-axis element.
    __aicore__ inline int64_t ComputeInnerCount()
    {
        int64_t inner_count = 1;
        for (int64_t d = td_->split.axis + 1; d < RANK; d++) inner_count *= td_->max_bro_shape[d];
        return inner_count;
    }

    // =======================================================================
    // FP32 PATH: Direct float computation (no type casting needed)
    //
    // For FP32 inputs, the computation is:
    //   If no bias: buf3 = buf0 * buf1 (Mul)
    //   If bias:    buf2 = buf0 * buf1 + buf2 (MulAddDst via BNTrainingReduceMulAddVF)
    // =======================================================================

    // -----------------------------------------------------------------------
    // ProcessFP32() — main loop for FP32 computation
    //
    // Iterates over tiles assigned to this core ([start, end)).
    // For each tile:
    //   1. Wait for previous tile's copy-out to finish (MTE3→MTE2 event)
    //   2. Compute inner-chunk size for this outer tile (GetUBSplitRange)
    //   3. Map flat tile index to effective coordinates
    //   4. Call TileFP32 to copy in, compute, and copy out
    // -----------------------------------------------------------------------
    __aicore__ inline void ProcessFP32()
    {
        PipeEvents ev = FetchEvents();
        int64_t start, end;
        GetCoreRange(AscendC::GetBlockIdx(), td_->multicore.tiles_main,
                     td_->multicore.cores_tail, start, end);
        int64_t inner_count = ComputeInnerCount();
        int64_t coord[8] = {};
        for (int64_t flat = start; flat < end; flat++) {
            int64_t a_i_seg = GetUBSplitRange(flat % td_->split.a_o, td_->split.a_o,
                                              td_->split.a_i, td_->split.a_i_tail);
            int64_t count = a_i_seg * inner_count;
            FlatToEffectiveCoord(flat, td_->max_bro_shape, RANK,
                                 td_->split.axis, td_->split.a_i, td_->split.a_o, coord);
            // Wait for previous tile's MTE3→MTE2 (copy-out complete, UB buffer free)
            if (flat != start) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev.mte3toMte2);
            TileFP32(coord, count, a_i_seg, ev, flat != end - 1);
        }
    }

    // -----------------------------------------------------------------------
    // TileFP32(coord, count, a_i_seg, ev, not_last) — process one tile (FP32)
    //
    // Double-buffered pipeline for a single tile:
    //   Buffer usage: B0=x, B1=scale, B2=bias, B3=result (or B2=result if no bias)
    //
    // Steps:
    //   1. Copy x to B0 via CopyInBrc (broadcast-aware NDDMA copy)
    //   2. Signal MTE2→V (x data ready), wait for V
    //   3. Copy scale to B1
    //   4. Signal MTE2→V (scale data ready), wait for V
    //   5. If has_bias: copy bias to B2, signal+wait, compute mul-add on B2
    //   6. If no_bias: Mul(B3, B0, B1) — element-wise multiply
    //   7. Signal V→MTE3 (computation done), wait for V
    //   8. CopyOutOne: copy B2/B3 result to GM output
    //   9. If not_last: signal MTE3→MTE2 (next tile can start copy-in)
    // -----------------------------------------------------------------------
    __aicore__ inline void TileFP32(const int64_t* coord, int64_t count, int64_t a_i_seg,
                                    const PipeEvents& ev, bool not_last)
    {
        // UB buffer indices
        constexpr int B0 = 0, B1 = 1, B2 = 2, B3 = 3;
        // Input/output slot indices
        constexpr int IN_X = 0, IN_SCALE = 1, IN_BIAS = 2, OUT_Y = 0;

        // Step 1-2: Copy x → B0
        CopyInBrc(coord, IN_X, B0, a_i_seg);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev.mte2toV);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev.mte2toV);

        // Step 3-4: Copy scale → B1
        CopyInBrc(coord, IN_SCALE, B1, a_i_seg);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev.mte2toV);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev.mte2toV);

        int outBuf = B3;
        if (td_->has_bias) {
            // Step 5a: Copy bias → B2, then compute B2 = B0 * B1 + B2 (mul-add)
            CopyInBrc(coord, IN_BIAS, B2, a_i_seg);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev.mte2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev.mte2toV);
            // CeilDivision(count, VL_F32): number of vector repeats needed
            uint16_t rep = AscendC::CeilDivision(count, VL_F32);
            // asc_vf_call<BNTrainingReduceMulAddVF<float>>: invoke the custom vector
            // function to compute dst = src0 * src1 + dst on UB buffers.
            // B2 (dst) = B0 (x) * B1 (scale) + B2 (bias)
            asc_vf_call<BNTrainingReduceMulAddVF<float>>(
                (__ubuf__ float*)buf_[B2].Get<float>().GetPhyAddr(),
                (__ubuf__ float*)buf_[B0].Get<float>().GetPhyAddr(),
                (__ubuf__ float*)buf_[B1].Get<float>().GetPhyAddr(),
                count, VL_F32, rep);
            outBuf = B2;
        } else {
            // Step 5b: No bias — simple element-wise multiply: B3 = B0 * B1
            AscendC::Mul(buf_[B3].Get<float>(), buf_[B0].Get<float>(), buf_[B1].Get<float>(), count);
        }

        // Step 7-8: Copy result to GM output
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev.vtoMte3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev.vtoMte3);
        CopyOutOne(coord, OUT_Y, outBuf, a_i_seg);

        // Step 9: Signal that copy-out is done (allows next tile's copy-in to start)
        if (not_last) AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev.mte3toMte2);
    }

    // =======================================================================
    // CAST PATH: FP16/BF16 computation with cast to/from FP32
    //
    // For non-float dtypes, we cast each input to FP32, compute in FP32
    // (higher precision), and cast the result back to the original dtype.
    //
    // Buffer usage: B0=GM copy temp, B1=FP32(x), B2=FP32(scale),
    //               B3=FP32(bias/result), B0=output cast
    // =======================================================================

    // -----------------------------------------------------------------------
    // ProcessWithCast() — main loop for FP16/BF16 computation
    //
    // Similar to ProcessFP32 but calls TileCast instead of TileFP32.
    // Each tile copies input in original dtype, casts to FP32, computes,
    // casts back to original dtype, and copies out.
    // -----------------------------------------------------------------------
    __aicore__ inline void ProcessWithCast()
    {
        PipeEvents ev = FetchEvents();
        int64_t start, end;
        GetCoreRange(AscendC::GetBlockIdx(), td_->multicore.tiles_main,
                     td_->multicore.cores_tail, start, end);
        int64_t inner_count = ComputeInnerCount();
        int64_t coord[8] = {};
        for (int64_t flat = start; flat < end; flat++) {
            int64_t a_i_seg = GetUBSplitRange(flat % td_->split.a_o, td_->split.a_o,
                                              td_->split.a_i, td_->split.a_i_tail);
            int64_t count = a_i_seg * inner_count;
            FlatToEffectiveCoord(flat, td_->max_bro_shape, RANK,
                                 td_->split.axis, td_->split.a_i, td_->split.a_o, coord);
            if (flat != start) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev.mte3toMte2);
            TileCast(coord, count, a_i_seg, ev, flat != end - 1);
        }
    }

    // -----------------------------------------------------------------------
    // TileCast(coord, count, a_i_seg, ev, not_last) — process one tile (CAST)
    //
    // Pipeline with type conversion:
    //   1. Copy x in original dtype → B0 (UB temp buffer)
    //   2. Cast B0 → B1 (FP32): AscendC::Cast(B1<float>, B0<T>, CAST_NONE, count)
    //   3. Signal V→MTE2 (B0 free for reuse), wait for MTE2→V
    //   4. Copy scale in original dtype → B0
    //   5. Cast B0 → B2 (FP32)
    //   6. If has_bias: signal V→MTE2, copy bias → B0, cast B0 → B3 (FP32),
    //      compute mul-add: B3 = B1 * B2 + B3
    //   7. If no_bias: Mul(B3<float>, B1<float>, B2<float>)
    //   8. Cast B3 (FP32) → B0 (original dtype) with rounding
    //   9. Signal V→MTE3, copy B0 result to GM output
    //   10. If not_last: signal MTE3→MTE2
    // -----------------------------------------------------------------------
    __aicore__ inline void TileCast(const int64_t* coord, int64_t count, int64_t a_i_seg,
                                    const PipeEvents& ev, bool not_last)
    {
        constexpr int B0 = 0, B1 = 1, B2 = 2, B3 = 3;
        constexpr int IN_X = 0, IN_SCALE = 1, IN_BIAS = 2, OUT_Y = 0;

        // Step 1-2: Copy x → B0 (in original dtype), then cast to B1 (FP32)
        CopyInBrc(coord, IN_X, B0, a_i_seg);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev.mte2toV);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev.mte2toV);
        // Cast<Tout>(dst, src, mode, count): type conversion
        //   CAST_NONE: nearest-even tie-to-even rounding (no special rounding mode)
        AscendC::Cast(buf_[B1].template Get<float>(), buf_[B0].template Get<T>(),
                      AscendC::RoundMode::CAST_NONE, count);

        // Step 3: Signal B0 buffer is free (can be reused for next copy-in)
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev.vtoMte2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev.vtoMte2);

        // Step 4-5: Copy scale → B0, cast to B2 (FP32)
        CopyInBrc(coord, IN_SCALE, B0, a_i_seg);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev.mte2toV);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev.mte2toV);
        AscendC::Cast(buf_[B2].template Get<float>(), buf_[B0].template Get<T>(),
                      AscendC::RoundMode::CAST_NONE, count);

        if (td_->has_bias) {
            // Signal B0 free, copy bias → B0, cast to B3 (FP32), compute mul-add
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev.vtoMte2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev.vtoMte2);
            CopyInBrc(coord, IN_BIAS, B0, a_i_seg);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev.mte2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev.mte2toV);
            AscendC::Cast(buf_[B3].template Get<float>(), buf_[B0].template Get<T>(),
                          AscendC::RoundMode::CAST_NONE, count);
            uint16_t rep = AscendC::CeilDivision(count, VL_F32);
            asc_vf_call<BNTrainingReduceMulAddVF<float>>(
                (__ubuf__ float*)buf_[B3].template Get<float>().GetPhyAddr(),
                (__ubuf__ float*)buf_[B1].template Get<float>().GetPhyAddr(),
                (__ubuf__ float*)buf_[B2].template Get<float>().GetPhyAddr(),
                count, VL_F32, rep);
        } else {
            // No bias: B3 = B1 * B2 (both FP32)
            AscendC::Mul(buf_[B3].template Get<float>(), buf_[B1].template Get<float>(),
                         buf_[B2].template Get<float>(), count);
        }
        // Cast result B3 (FP32) → B0 (original dtype T)
        //   CAST_RINT: round to nearest integer (for float→int) or nearest-even (for float→float)
        AscendC::Cast(buf_[B0].template Get<T>(), buf_[B3].template Get<float>(),
                      AscendC::RoundMode::CAST_RINT, count);

        // Copy result B0 → GM output and signal completion
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev.vtoMte3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev.vtoMte3);
        CopyOutOne(coord, OUT_Y, B0, a_i_seg);
        if (not_last) AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev.mte3toMte2);
    }

    // =======================================================================
    // COPY-IN: Broadcast-aware NDDMA copy from GM to UB
    //
    // Uses the NDDMA (Non-contiguous Data DMA) engine for efficient
    // multi-dimensional data transfer with per-dimension strides.
    // The NDDMA parameters were pre-computed in Init().
    //
    // For RANK > 5, an outer software loop handles dimensions beyond
    // the NDDMA engine's 5-dimensional limit.
    // =======================================================================

    __aicore__ inline void CopyInBrc(
        const int64_t* coord, int inputIdx, int slot, int64_t a_i_seg)
    {
        int64_t k = td_->split.axis;
        // Compute linear GM offset from effective coordinates and strides
        int64_t off = CalcInputOffset(coord, td_->input_strides[inputIdx], RANK);
        const int64_t* dstShape = td_->max_bro_shape;

        // Copy NDDMA params and update loopSize for split-axis dimension
        auto params = nddmaParams_[inputIdx];
        int64_t k_nd = RANK - 1 - k;  // NDDMA dimension index for the split axis
        int64_t inner = 1;
        for (int64_t nd = 0; nd < ND; nd++) {
            // Set the split-axis dimension to the actual inner-chunk size
            if (nd == k_nd) params.loopInfo.loopSize[nd] = a_i_seg;
            params.loopInfo.loopDstStride[nd] = inner;
            inner *= params.loopInfo.loopSize[nd];
        }

        // NDDMA configuration: no padding, use hardware-optimal data transfer
        static constexpr AscendC::NdDmaConfig cfg = { false, AscendC::NdDmaConfig::unsetPad,
                                                       AscendC::NdDmaConfig::unsetPad, false };

        if constexpr (RANK <= 5) {
            // Simple case: all dimensions fit in NDDMA's 5-dim limit
            // DataCopy<T, ND, cfg>(dstUB, srcGM[off], params):
            //   Copies data from GM at offset `off` to UB buffer `slot`,
            //   using the NDDMA loop descriptor for multi-dim transfer.
            AscendC::DataCopy<T, ND, cfg>(
                buf_[slot].template Get<T>(), gmIn_[inputIdx][off], params);
        } else {
            // Rank > 5 case: outer dimensions beyond NDDMA's limit are handled
            // by a software loop over nddmaOuterIters_[inputIdx].
            AscendC::LocalTensor<T> buf = buf_[slot].template Get<T>();
            int64_t elem_base = off;
            for (int64_t oi = 0; oi < nddmaOuterIters_[inputIdx]; oi++) {
                // Compute the adjustment to elem_base for this outer iteration:
                // decode oi into multi-dim indices for dimensions [k, RANK-nddma_dims_-1]
                // and add each dimension's contribution to the offset.
                int64_t elem_adj = 0, tmp = oi;
                for (int64_t d = RANK - nddma_dims_ - 1; d >= k; d--) {
                    int64_t sz = (d == k) ? a_i_seg : dstShape[d];
                    elem_adj += (tmp % sz) * td_->input_strides[inputIdx][d];
                    tmp /= sz;
                }
                // Copy one NDDMA chunk at elem_base + elem_adj to UB offset oi * inner
                AscendC::DataCopy<T, ND, cfg>(
                    buf[oi * inner], gmIn_[inputIdx][elem_base + elem_adj], params);
            }
        }
    }

    // =======================================================================
    // COPY-OUT: Data copy from UB to GM
    //
    // Uses DataCopyPad for efficient data transfer with per-tile parameters.
    // The copy parameters include block-len (bytes to copy), source/destination
    // strides, and block count.
    // =======================================================================

    __aicore__ inline void CopyOutOne(
        const int64_t* coord, int outputIdx, int slot, int64_t a_i_seg)
    {
        int64_t off = CalcOutputOffset(coord, td_->output_strides[outputIdx], RANK);
        int64_t split_elems = a_i_seg;
        int64_t inner_elems = 1;
        for (int64_t d = td_->split.axis + 1; d < RANK; d++)
            inner_elems *= td_->output_shapes[outputIdx][d];
        // Total elements to copy: split_elems * inner_elems
        int64_t cnt = split_elems * inner_elems;

        // DataCopyExtParams: Extended parameters for DataCopyPad.
        //   blockCount = 1: single contiguous block
        //   blockLen   = cnt * sizeof(T): total bytes to copy
        //   srcStride  = 0: contiguous source (UB)
        //   dstStride  = 0: contiguous destination (GM, since we pre-computed `off`)
        AscendC::DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen   = cnt * sizeof(T);
        extParams.srcStride  = 0;
        extParams.dstStride  = 0;
        AscendC::DataCopyPad(gmOut_[outputIdx][off], buf_[slot].template Get<T>(), extParams);
    }
};

// ===========================================================================
// BNTrainingReduceMulAddVF — vector function for fused multiply-add
//
// This is the implementation of the forward-declared BNTrainingReduceMulAddVF.
// It uses AscendC Reg (register) API to load two source operands and one
// destination operand from UB into vector registers, compute MulAddDst
// (dst = src0 * src1 + dst), and store the result back to UB.
//
// The function is called via asc_vf_call, which provides the UB buffer
// pointers. The function operates on aligned vector registers for maximum
// throughput.
//
// Template parameter T: typically float (FP32 computation).
//
// Parameters:
//   dstAddr       — UB buffer receiving the result (also used as input for add)
//   src0Addr      — UB buffer of the first multiplier
//   src1Addr      — UB buffer of the second multiplier
//   count         — total elements to process
//   oneRepeatSize — elements per repeat iteration (= VL_F32)
//   repeatTimes   — number of repeat iterations
// ===========================================================================
template <typename T>
__simd_vf__ inline void BNTrainingReduceMulAddVF(
    __ubuf__ T* dstAddr, __ubuf__ T* src0Addr, __ubuf__ T* src1Addr,
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    // Reg::RegTensor<T>: a vector register tensor
    // Reg::MaskReg: bitmask for partial vector operations (handles remainder)
    // Reg::AddrReg: address register for loading/storing at offsets
    AscendC::Reg::RegTensor<T> srcReg0, srcReg1, dstReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        // Create address register at offset i * oneRepeatSize
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        // Calculate remaining elements for the last iteration
        uint32_t remain = count - (uint32_t)i * oneRepeatSize;
        // UpdateMask: creates a mask that selects min(remain, oneRepeatSize) elements
        mask = AscendC::Reg::UpdateMask<T>(remain);

        // Load src0, src1, and dst from UB at the current offset
        AscendC::Reg::LoadAlign(srcReg0, src0Addr, aReg);
        AscendC::Reg::LoadAlign(srcReg1, src1Addr, aReg);
        AscendC::Reg::LoadAlign(dstReg, dstAddr, aReg);

        // MulAddDst: dst = src0 * src1 + dst (fused multiply-add in one instruction)
        // The mask ensures we only process valid elements.
        AscendC::Reg::MulAddDst(dstReg, srcReg0, srcReg1, mask);

        // StoreAlign: write result back to UB at the current offset with the mask
        AscendC::Reg::StoreAlign(dstAddr, dstReg, aReg, mask);
    }
}
#endif
// [REF_SAMPLE] END: original sample kernel implementation
