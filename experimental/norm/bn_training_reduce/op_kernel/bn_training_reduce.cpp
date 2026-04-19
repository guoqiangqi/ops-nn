#include "kernel_operator.h"
#include "bn_training_reduce_tiling_key.h"

using namespace AscendC;

template <typename T>
class KernelBnTrainingReduce {
public:
    __aicore__ inline KernelBnTrainingReduce() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR sum, GM_ADDR squareSum,
                                uint32_t block_idx, const BnTrainingReduceTilingData& tiling_data) {
        this->block_idx_ = block_idx;
        this->core_num_ = tiling_data.core_num;
        this->reduce_dim_ = tiling_data.reduceDim;
        this->batch_ = tiling_data.batch;
        this->inner_size_ = tiling_data.inner_size;
        this->total_channels_ = tiling_data.channels;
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

        x_gm_.SetGlobalBuffer((__gm__ T*)x, static_cast<uint64_t>(tiling_data.channels) * batch_ * inner_size_);
        sum_gm_.SetGlobalBuffer((__gm__ float*)sum, tiling_data.channels);
        squareSum_gm_.SetGlobalBuffer((__gm__ float*)squareSum, tiling_data.channels);

        pipe_.InitBuffer(in_queue_x_, is_double_buffer_ ? 2 : 1, alloc_len * sizeof(T));
        if constexpr (sizeof(T) != sizeof(float)) {
             pipe_.InitBuffer(buf_fp32_, alloc_len_fp32 * sizeof(float));
        }
        pipe_.InitBuffer(buf_sums_, alloc_len_fp32 * sizeof(float));
        pipe_.InitBuffer(buf_squares_, alloc_len_fp32 * sizeof(float));
        pipe_.InitBuffer(buf_tmp_, alloc_len_fp32 * sizeof(float));
        pipe_.InitBuffer(out_queue_sum_, 1, 8 * sizeof(float));
        pipe_.InitBuffer(out_queue_sq_, 1, 8 * sizeof(float));
    }

    __aicore__ inline void Process() {
        if (this->core_num_ == 0 || this->block_idx_ >= this->core_num_ || this->reduce_dim_ == 0 || this->inner_size_ == 0) return;

        uint32_t BLK_CHANNELS = 8;
        uint32_t total_blks = (total_channels_ + BLK_CHANNELS - 1) / BLK_CHANNELS;

        for (uint32_t blk_idx = block_idx_; blk_idx < total_blks; blk_idx += core_num_) {
            uint32_t c_start = blk_idx * BLK_CHANNELS;
            uint32_t c_end = (c_start + BLK_CHANNELS) > total_channels_ ? total_channels_ : (c_start + BLK_CHANNELS);

            LocalTensor<float> out_sum = out_queue_sum_.AllocTensor<float>();
            LocalTensor<float> out_sq = out_queue_sq_.AllocTensor<float>();

            for (uint32_t i = 0; i < BLK_CHANNELS; ++i) {
                out_sum.SetValue(i, 0.0f);
                out_sq.SetValue(i, 0.0f);
            }

            for (uint32_t c_idx = c_start; c_idx < c_end; ++c_idx) {
                float sum_val = 0.0f;
                float sq_sum_val = 0.0f;

                for (uint32_t b = 0; b < batch_; ++b) {
                    uint64_t base = (static_cast<uint64_t>(b) * total_channels_ + c_idx) * inner_size_;
                    uint32_t offset = 0;
                    while (offset < inner_size_) {
                        uint32_t step = tile_len_ > 0 ? tile_len_ : inner_size_;
                        uint32_t len = inner_size_ - offset < step ? (inner_size_ - offset) : step;
                        ComputeTile(base + offset, len, sum_val, sq_sum_val);
                        offset += len;
                    }
                }
                out_sum.SetValue(c_idx - c_start, sum_val);
                out_sq.SetValue(c_idx - c_start, sq_sum_val);
            }

            out_queue_sum_.EnQue(out_sum);
            out_queue_sq_.EnQue(out_sq);
            LocalTensor<float> out_sum_dq = out_queue_sum_.DeQue<float>();
            LocalTensor<float> out_sq_dq = out_queue_sq_.DeQue<float>();

            DataCopy(sum_gm_[c_start], out_sum_dq, BLK_CHANNELS);
            DataCopy(squareSum_gm_[c_start], out_sq_dq, BLK_CHANNELS);

            out_queue_sum_.FreeTensor(out_sum_dq);
            out_queue_sq_.FreeTensor(out_sq_dq);
        }
    }

private:
    __aicore__ inline uint32_t AlignUp(uint32_t val, uint32_t align) {
        return (val + align - 1) / align * align;
    }

    __aicore__ inline void ComputeTile(uint64_t gm_offset, uint32_t len, float& sum_val, float& sq_sum_val) {
        uint32_t copy_len = AlignUp(len, align_len_);
        uint32_t valid_len = len;

        LocalTensor<T> x_local = in_queue_x_.AllocTensor<T>();
        DataCopy(x_local, x_gm_[gm_offset], copy_len);
        in_queue_x_.EnQue(x_local);

        LocalTensor<T> x_comp = in_queue_x_.DeQue<T>();
        LocalTensor<float> x_fp32;
        LocalTensor<float> x_sq_fp32 = buf_squares_.Get<float>();
        LocalTensor<float> sums_local = buf_sums_.Get<float>();
        LocalTensor<float> tmp_local = buf_tmp_.Get<float>();

        if constexpr (sizeof(T) != sizeof(float)) {
            x_fp32 = buf_fp32_.Get<float>();
            Cast(x_fp32, x_comp, RoundMode::CAST_NONE, copy_len);
        } else {
            x_fp32 = x_comp;
        }
        
        // Calculate squares only on valid elements
        Mul(x_sq_fp32, x_fp32, x_fp32, valid_len);

        ReduceSum(sums_local, x_fp32, tmp_local, valid_len);

        sum_val += sums_local.GetValue(0);
        
        ReduceSum(sums_local, x_sq_fp32, tmp_local, valid_len);
        sq_sum_val += sums_local.GetValue(0);

        in_queue_x_.FreeTensor(x_comp);
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> in_queue_x_;
    TQue<QuePosition::VECOUT, 1> out_queue_sum_;
    TQue<QuePosition::VECOUT, 1> out_queue_sq_;
    TBuf<TPosition::VECCALC> buf_fp32_;
    TBuf<TPosition::VECCALC> buf_sums_;
    TBuf<TPosition::VECCALC> buf_squares_;
    TBuf<TPosition::VECCALC> buf_tmp_;
    
    GlobalTensor<T> x_gm_;
    GlobalTensor<float> sum_gm_;
    GlobalTensor<float> squareSum_gm_;
    
    uint32_t block_idx_;
    uint32_t core_num_;
    uint32_t reduce_dim_;
    uint32_t batch_;
    uint32_t inner_size_;
    uint32_t total_channels_;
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
        KernelBnTrainingReduce<bfloat16_t> op;
        op.Init(x, sum, squareSum, block_idx, tiling_data);
        op.Process();
    } else if (TILING_KEY_IS(4)) {
        KernelBnTrainingReduce<float> op;
        op.Init(x, sum, squareSum, block_idx, tiling_data);
        op.Process();
    } else if (TILING_KEY_IS(5)) {
        KernelBnTrainingReduce<half> op;
        op.Init(x, sum, squareSum, block_idx, tiling_data);
        op.Process();
    } else if (TILING_KEY_IS(6)) {
        KernelBnTrainingReduce<bfloat16_t> op;
        op.Init(x, sum, squareSum, block_idx, tiling_data);
        op.Process();
    }
}
