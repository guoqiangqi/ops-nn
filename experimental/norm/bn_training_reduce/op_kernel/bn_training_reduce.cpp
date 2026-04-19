#include "kernel_operator.h"
#include "bn_training_reduce_tiling_key.h"

using namespace AscendC;

template <typename T>
class KernelBnTrainingReduce {
public:
    __aicore__ inline KernelBnTrainingReduce() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR sum, GM_ADDR squareSum,
                                uint32_t block_idx, const BnTrainingReduceTilingData& tiling_data) {
        auto reduce_dim = tiling_data.reduceDim;
        auto core_data = tiling_data.core_data;
        auto core_tail = tiling_data.core_tail;
        auto tail_chan = tiling_data.tail_chan;
        
        // Compute the channels for this block
        if (block_idx < tail_chan) {
            this->channels_ = core_data;
            this->chan_offset_ = block_idx * core_data;
        } else {
            this->channels_ = core_tail;
            this->chan_offset_ = tail_chan * core_data + (block_idx - tail_chan) * core_tail;
        }
        this->reduce_dim_ = reduce_dim;
        this->tile_num_ = tiling_data.tile_num;
        this->tile_len_ = tiling_data.tile_len;
        this->tail_len_ = tiling_data.tail_len;
        this->is_double_buffer_ = tiling_data.is_double_buffer;

        // Alignment to 32B block (8 floats/16 halfs/bfloat16s)
        this->align_len_ = 32 / sizeof(T);
        this->align_len_fp32_ = 32 / sizeof(float);
        
        uint32_t max_tile_elems = this->tile_len_ == 0 ? this->tail_len_ : this->tile_len_;
        if (max_tile_elems < this->tail_len_) max_tile_elems = this->tail_len_;
        
        uint32_t alloc_len = AlignUp(max_tile_elems, align_len_);
        uint32_t alloc_len_fp32 = AlignUp(max_tile_elems, align_len_fp32_);

        x_gm_.SetGlobalBuffer((__gm__ T*)x, tiling_data.channels * reduce_dim);
        sum_gm_.SetGlobalBuffer((__gm__ float*)sum, tiling_data.channels);
        squareSum_gm_.SetGlobalBuffer((__gm__ float*)squareSum, tiling_data.channels);

        pipe_.InitBuffer(in_queue_x_, is_double_buffer_ ? 2 : 1, alloc_len * sizeof(T));
        if constexpr (sizeof(T) != sizeof(float)) {
             pipe_.InitBuffer(buf_fp32_, is_double_buffer_ ? 2 : 1, alloc_len_fp32 * sizeof(float));
        }
        pipe_.InitBuffer(buf_sums_, alloc_len_fp32 * sizeof(float));
        pipe_.InitBuffer(buf_sq_sums_, alloc_len_fp32 * sizeof(float));
        pipe_.InitBuffer(buf_ones_, alloc_len_fp32 * sizeof(float));
    }

    __aicore__ inline void Process() {
        if (this->channels_ == 0 || this->reduce_dim_ == 0) return;
        
        // Initialize ones buffer for ReduceSum equivalent behavior
        LocalTensor<float> ones_local = buf_ones_.Get<float>();
        uint32_t max_tile_elems = this->tile_len_ == 0 ? this->tail_len_ : this->tile_len_;
        if (max_tile_elems < this->tail_len_) max_tile_elems = this->tail_len_;
        Duplicate(ones_local, 1.0f, AlignUp(max_tile_elems, align_len_fp32_));

        for (uint32_t c = 0; c < channels_; ++c) {
            uint32_t c_idx = chan_offset_ + c;
            float sum_val = 0.0f;
            float sq_sum_val = 0.0f;

            uint32_t offset = 0;
            for (uint32_t t = 0; t < tile_num_; ++t) {
                ComputeTile(c_idx, offset, tile_len_, ones_local, sum_val, sq_sum_val);
                offset += tile_len_;
            }
            if (tail_len_ > 0) {
                ComputeTile(c_idx, offset, tail_len_, ones_local, sum_val, sq_sum_val);
            }

            // Write output to GM
            sum_gm_.SetValue(c_idx, sum_val);
            squareSum_gm_.SetValue(c_idx, sq_sum_val);
        }
    }

private:
    __aicore__ inline uint32_t AlignUp(uint32_t val, uint32_t align) {
        return (val + align - 1) / align * align;
    }

    __aicore__ inline void ComputeTile(uint32_t c_idx, uint32_t offset, uint32_t len, LocalTensor<float>& ones_local, float& sum_val, float& sq_sum_val) {
        uint32_t copy_len = AlignUp(len, align_len_);
        uint32_t copy_len_fp32 = AlignUp(len, align_len_fp32_);
        uint32_t valid_len = len;

        LocalTensor<T> x_local = in_queue_x_.AllocTensor<T>();
        DataCopy(x_local, x_gm_[c_idx * reduce_dim_ + offset], copy_len);
        in_queue_x_.EnQue(x_local);

        LocalTensor<T> x_comp = in_queue_x_.DeQue<T>();
        LocalTensor<float> x_fp32;
        LocalTensor<float> x_sq_fp32 = buf_sq_sums_.Get<float>();
        LocalTensor<float> sums_local = buf_sums_.Get<float>();

        if constexpr (sizeof(T) != sizeof(float)) {
            x_fp32 = buf_fp32_.Get<float>();
            Cast(x_fp32, x_comp, RoundUp(valid_len, align_len_), copy_len);
        } else {
            x_fp32 = x_comp;
        }
        
        // Calculate squares
        Mul(x_sq_fp32, x_fp32, x_fp32, copy_len_fp32);

        LocalTensor<float> shared_tmp = buf_ones_.Get<float>();
        ReduceSum(sums_local, x_fp32, shared_tmp, valid_len);
        
        LocalTensor<float> sq_sums_local = buf_sq_sums_.Get<float>();
        // We reuse the x_sq_fp32 buffer offset by some amount, wait buf_sq_sums_ size is alloc_len_fp32,
        // Wait, x_sq_fp32 *is* buf_sq_sums_.Get<float>().
        // If we reduce x_sq_fp32 and place the result in some other buffer, we could use sums_local which we already read!
        // But let's avoid overriding. Let's just use part of shared_tmp for dst.
        LocalTensor<float> sq_sums_dst = shared_tmp[16]; // just somewhat offset to avoid taking space of x_sq_fp32, actually we can just read from sums_local.

        sum_val += sums_local.GetValue(0);
        
        ReduceSum(sums_local, x_sq_fp32, shared_tmp, valid_len);
        sq_sum_val += sums_local.GetValue(0);

        in_queue_x_.FreeTensor(x_comp);
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> in_queue_x_;
    TBuf<TPosition::VECCALC> buf_fp32_;
    TBuf<TPosition::VECCALC> buf_sums_;
    TBuf<TPosition::VECCALC> buf_sq_sums_;
    TBuf<TPosition::VECCALC> buf_ones_;
    
    GlobalTensor<T> x_gm_;
    GlobalTensor<float> sum_gm_;
    GlobalTensor<float> squareSum_gm_;
    
    uint32_t channels_;
    uint32_t chan_offset_;
    uint32_t reduce_dim_;
    uint32_t tile_num_;
    uint32_t tile_len_;
    uint32_t tail_len_;
    uint32_t is_double_buffer_;

    uint32_t align_len_;
    uint32_t align_len_fp32_;
};

extern "C" __global__ __aicore__ void bn_training_reduce(
    GM_ADDR x, GM_ADDR sum, GM_ADDR squareSum, 
    GM_ADDR workspace, GM_ADDR tiling) {
    
    GET_TILING_DATA(tiling_data, tiling);
    uint32_t block_idx = GetBlockIdx();
    
    if (TILING_KEY_IS(0)) {
        KernelBnTrainingReduce<float> op;
        op.Init(x, sum, squareSum, block_idx, tiling_data);
        op.Process();
    } else if (TILING_KEY_IS(1)) {
        KernelBnTrainingReduce<half> op;
        op.Init(x, sum, squareSum, block_idx, tiling_data);
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        KernelBnTrainingReduce<bfloat16> op;
        op.Init(x, sum, squareSum, block_idx, tiling_data);
        op.Process();
    } else if (TILING_KEY_IS(4)) { // other formats with group bits? Wait, tilingKey uses bits
        // In tiling.cpp: formatGroup * 4 + castFlag * 2 + sizeClass
        // But then overridden by:
        // if (dtype == ge::DT_FLOAT16) { tilingKey = 1; }
        // else if (dtype == ge::DT_BF16) { tilingKey = 2; }
        // else { tilingKey = 0; }
    }
}
