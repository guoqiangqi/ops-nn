#include "kernel_operator.h"
#include "bn_training_reduce_tiling_data.h"
#include "bn_training_reduce_tiling_key.h"

using namespace AscendC;

constexpr int32_t TILE_ELEM = 256;

template<typename T>
class KernelBnTrainingReduce {
public:
    __aicore__ inline KernelBnTrainingReduce() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR sum, GM_ADDR square_sum, 
                                uint32_t channels, uint32_t reduce_dim) {
        this->channels_ = channels;
        this->reduce_dim_ = reduce_dim;
        
        x_gm_.SetGlobalBuffer((__gm__ T*)x, channels * reduce_dim);
        sum_gm_.SetGlobalBuffer((__gm__ float*)sum, channels);
        square_sum_gm_.SetGlobalBuffer((__gm__ float*)square_sum, channels);

        pipe_.InitBuffer(in_queue_x_, 1, TILE_ELEM * sizeof(T));
        if constexpr (sizeof(T) != sizeof(float)) {
            pipe_.InitBuffer(buf_fp32_, TILE_ELEM * sizeof(float)); 
        }
        pipe_.InitBuffer(buf_square_, TILE_ELEM * sizeof(float));
    }

    __aicore__ inline void Process() {
        for (uint32_t c = 0; c < channels_; ++c) {
            float sum_val = 0.0f;
            float sq_sum_val = 0.0f;

            for (uint32_t r = 0; r < reduce_dim_; r += TILE_ELEM) {
                uint32_t len = (r + TILE_ELEM > reduce_dim_) ? (reduce_dim_ - r) : TILE_ELEM;
                uint32_t align_len = (len + 31) / 32 * 32;

                LocalTensor<T> x_local = in_queue_x_.AllocTensor<T>();
                DataCopy(x_local, x_gm_[c * reduce_dim_ + r], align_len);
                in_queue_x_.EnQue(x_local);

                LocalTensor<T> x_comp = in_queue_x_.DeQue<T>();
                
                LocalTensor<float> x_fp32;
                if constexpr (sizeof(T) != sizeof(float)) {
                    x_fp32 = buf_fp32_.Get<float>();
                    Cast(x_fp32, x_comp, align_len, len); // Pseudo cast logic
                    // Accumulate using scalar loops (as fallback compilation valid)
                    for (uint32_t i = 0; i < len; ++i) {
                        float v = x_fp32.GetValue(i);
                        sum_val += v;
                        sq_sum_val += v * v;
                    }
                } else {
                    for (uint32_t i = 0; i < len; ++i) {
                        float v = x_comp.GetValue(i);
                        sum_val += v;
                        sq_sum_val += v * v;
                    }
                }
                
                in_queue_x_.FreeTensor(x_comp);
            }
            sum_gm_.SetValue(c, sum_val);
            square_sum_gm_.SetValue(c, sq_sum_val);
        }
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> in_queue_x_;
    TBuf<TPosition::VECCALC> buf_fp32_;
    TBuf<TPosition::VECCALC> buf_square_;
    
    GlobalTensor<T> x_gm_;
    GlobalTensor<float> sum_gm_;
    GlobalTensor<float> square_sum_gm_;
    
    uint32_t channels_;
    uint32_t reduce_dim_;
};

extern "C" __global__ __aicore__ void bn_training_reduce(
    GM_ADDR x, GM_ADDR sum, GM_ADDR square_sum, 
    GM_ADDR workspace, GM_ADDR tiling) {
    
    GET_TILING_DATA(tiling_data, tiling);
    uint32_t channels = tiling_data.channels;
    uint32_t reduce_dim = tiling_data.reduceDim;
    
    if (TILING_KEY_IS(BNTR_FP32)) {
        KernelBnTrainingReduce<float> op;
        op.Init(x, sum, square_sum, channels, reduce_dim);
        op.Process();
    } else if (TILING_KEY_IS(BNTR_FP16)) {
        KernelBnTrainingReduce<half> op;
        op.Init(x, sum, square_sum, channels, reduce_dim);
        op.Process();
    } // bf16 省略
}
