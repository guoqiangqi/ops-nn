# CUDA / PyTorch / TensorFlow 策略参考

> 针对 5 个新 Pattern 对应的场景，总结 CUDA 生态中的成熟实现策略及其在 AscendC SIMT 上的等价实现。

---

## 一、Scatter 场景的 CUDA 策略

### 1.1 PyTorch 的做法

#### 默认路径：atomicAdd（非确定性）
```cuda
// pytorch/aten/src/ATen/native/cuda/ScatterGatherKernel.cu
__global__ void scatter_add_kernel(...) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int dst_idx = index[idx];
    atomicAdd(&output[dst_idx], src[idx]);  // 直接 atomic
}
```

#### 确定性路径（torch.use_deterministic_algorithms）
- 对 ScatterAdd：排序 index → segment reduce → 无冲突写入
- 对 Resample Grad：反转为 Input-driven Gather（见下方 1.2）

### 1.2 Resample Grad 的 PyTorch 策略

#### 默认：Output-driven + atomicAdd
```cuda
// pytorch/aten/src/ATen/native/cuda/UpSampleBilinear2d.cu
__global__ void upsample_bilinear2d_backward_kernel(...) {
    int dst_idx = blockIdx.x * blockDim.x + threadIdx.x;
    float src_y = dst_y * scale_y;
    float src_x = dst_x * scale_x;
    int y0 = floor(src_y), y1 = y0 + 1;
    int x0 = floor(src_x), x1 = x0 + 1;
    float wy = src_y - y0, wx = src_x - x0;

    float grad = grad_output[dst_idx];
    atomicAdd(&grad_input[y0*W + x0], (1-wy)*(1-wx) * grad);
    atomicAdd(&grad_input[y0*W + x1], (1-wy)* wx    * grad);
    atomicAdd(&grad_input[y1*W + x0],  wy   *(1-wx) * grad);
    atomicAdd(&grad_input[y1*W + x1],  wy   * wx    * grad);
}
```

#### 确定性：Input-driven Gather（反转并行维度）
```cuda
__global__ void upsample_bilinear2d_backward_deterministic(...) {
    int src_idx = blockIdx.x * blockDim.x + threadIdx.x;  // 按输入位置并行
    float sum = 0;
    // 反向映射：哪些输出点会贡献到 src_idx
    for (int dst in reverse_mapped_range(src_idx, scale)) {
        float weight = compute_weight(src_idx, dst, scale);
        sum += weight * grad_output[dst];
    }
    grad_input[src_idx] = sum;  // 无冲突写入
}
```

### 1.3 TensorFlow 的做法
- 默认与 PyTorch 相同（atomicAdd）
- 确定性模式使用 segment sort + reduce

### 1.4 AscendC 等价实现

| CUDA 策略 | AscendC 等价 | 备注 |
|-----------|-------------|------|
| atomicAdd to global memory | Workspace atomic_add | 所有核可见 |
| atomicAdd to shared memory | UB atomic_add | 核内可见 |
| CAS loop | Workspace CAS | 通用但慢 |
| 排序去冲突 | 复用 Sort pattern 基础设施 | 需额外 workspace |
| Input-driven Gather | 反转 Tiling（按 dst 分片） | 确定性，推荐 |

---

## 二、Variable-Length 场景的 CUDA 策略

### 2.1 策略 A：固定上界 + Early Exit（最常用）

```cuda
// PointNet++ ball_query
__global__ void ball_query_kernel(int max_sample, float radius, ...) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int cnt = 0;
    for (int j = 0; j < num_candidates; j++) {
        if (distance(query[idx], candidate[j]) < radius) {
            output[idx * max_sample + cnt] = j;
            if (++cnt >= max_sample) break;
        }
    }
}
```
**靠 GPU 海量 warp 调度掩盖不均衡。**

### 2.2 策略 B：Two-Pass

```cuda
// Pass 1: 计数
__global__ void count_kernel(...) {
    counts[idx] = count_neighbors(query[idx], radius);
}

// Host: thrust::exclusive_scan(counts, counts + N, offsets);

// Pass 2: 填值
__global__ void fill_kernel(...) {
    int offset = offsets[idx];
    fill_neighbors(query[idx], radius, &output[offset]);
}
```

### 2.3 策略 C：Warp 协作

```cuda
__global__ void ball_query_warp(...) {
    int query_idx = blockIdx.x;  // 每 block 一个查询点
    __shared__ int cnt;
    if (threadIdx.x == 0) cnt = 0;
    __syncthreads();
    
    for (int j = threadIdx.x; j < num_candidates; j += blockDim.x) {
        if (distance(query[query_idx], candidate[j]) < radius) {
            int pos = atomicAdd(&cnt, 1);
            if (pos < max_sample)
                output[query_idx * max_sample + pos] = j;
        }
    }
}
```

### 2.4 策略 D：Work Stealing

```cuda
__device__ int work_counter = 0;

__global__ void dynamic_kernel(...) {
    while (true) {
        int idx = atomicAdd(&work_counter, 1);
        if (idx >= total_work) break;
        process(work_items[idx]);
    }
}
```

### 2.5 YOLO NMS 的 CUDA 实现（检测后处理）

```cuda
// torchvision/csrc/ops/cuda/nms_kernel.cu
// Step 1: 按 score 排序（thrust::sort）
// Step 2: 计算 IoU 矩阵（N×N pairwise）
// Step 3: 逐个检查是否被抑制（贪心，位掩码标记）
__global__ void nms_kernel(int64_t* mask, float* boxes, float threshold, int n) {
    // 每个 block 处理 64×64 的 box pair
    // 用 64-bit mask 标记哪些 box 被抑制
}
```

### 2.6 AscendC 等价实现

| CUDA 策略 | AscendC 等价 | 性能特征 |
|-----------|-------------|---------|
| 策略 A（warp 掩盖） | 同（64 warp 掩盖） | 相同 |
| 策略 B（Two-Pass + thrust::scan） | Two-Pass + Scan pattern 实现 prefix sum | 需自行实现 scan |
| 策略 C（shared atomic） | UB atomic | 相同 |
| 策略 D（global atomic counter） | Workspace atomic counter | 相同 |
| thrust::sort（NMS 预排序） | 复用 Sort pattern | 已有 |

---

## 三、Sequential Recurrence 场景的 CUDA 策略

### 3.1 cuDNN 融合 RNN Kernel

cuDNN 的 `cudnnRNNForward` 实现：
- 时间步串行（T 步顺序执行）
- 每步内：Tensor Core 做 MatMul（GEMM）→ 自定义 kernel 做 pointwise activation
- 多层 RNN：层间也是串行，层内 batch 并行

```
for t = 0 to T-1:
    // GEMM: cuBLAS/Tensor Core
    linear = W @ x[t] + U @ h[t-1]   // 高效矩阵乘
    // Pointwise kernel
    h[t] = activation(linear)          // 简单 element-wise
```

### 3.2 PyTorch 自定义 RNN（无 cuDNN）

```cuda
// 手写 GRU kernel：每步调用两次 GEMM + 一次 pointwise
for (int t = 0; t < seq_len; t++) {
    // GEMM（调用 cuBLAS）
    cublasSgemm(..., W_gates, x_t, ..., linear_gates);
    cublasSgemm(..., U_gates, h_prev, ..., &linear_gates[offset]);
    
    // Pointwise kernel（自定义 CUDA kernel）
    gru_pointwise_kernel<<<...>>>(linear_gates, h_prev, h_t);
    
    h_prev = h_t;
}
```

### 3.3 纯 CUDA 无 cuBLAS 的 MatVec（参考做法）

```cuda
// 当 batch=1 时，GEMM 退化为 GEMV
// 每个 warp 计算一行的 dot product
__global__ void matvec_kernel(float* W, float* x, float* y, int M, int N) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;  // 每 warp 一行
    if (row >= M) return;
    
    float sum = 0;
    for (int j = threadIdx.x; j < N; j += 32) {  // warp 内 32 线程分摊
        sum += W[row * N + j] * x[j];
    }
    // warp reduce
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    
    if (threadIdx.x == 0) y[row] = sum;
}
```

### 3.4 AscendC 等价实现

| cuDNN/CUDA 策略 | AscendC SIMT 等价 |
|----------------|------------------|
| Tensor Core GEMM | 不可用（无 Cube） → 用 warp 协作 dot product |
| cuBLAS GEMV | 每 warp 一行 dot product + warp reduce_sum |
| Pointwise kernel | Broadcast pattern（sigmoid/tanh/gate mixing） |
| 时间步循环 | 核内 for 循环 / 多次 asc_vf_call |
| Batch 并行 | 核间分 batch |
| W 矩阵缓存 | W 常驻 UB（如果够大） |

### 3.5 LRU 特殊优化（对角矩阵）

LRU 的递归为 `h[t] = diag(A) * h[t-1] + B * x[t]`：
- `diag(A) * h` = 逐元素乘（Broadcast，非 MatVec！）
- 如果 A 是对角矩阵，整个递归退化为 **逐元素的一阶线性递归**
- 可用 **parallel scan**（结合律成立：`(a, b) ⊕ (c, d) = (a*c, a*d + b)`）

```
// LRU 实际上可以用 Scan pattern！
// 定义 monoid: (scale, bias) where h[t] = scale * h[0] + bias
// 这满足结合律 → Kogge-Stone 并行 scan
```

---

## 四、Sliding Window 场景的 CUDA 策略

### 4.1 标准 Pooling

```cuda
// pytorch/aten/src/ATen/native/cuda/AveragePool2d.cu
__global__ void avg_pool2d_kernel(...) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int ow = idx % output_width;
    int oh = (idx / output_width) % output_height;
    int c = (idx / output_width / output_height) % channels;
    int n = idx / output_width / output_height / channels;
    
    int ih_start = oh * stride_h - pad_h;
    int iw_start = ow * stride_w - pad_w;
    
    float sum = 0;
    int count = 0;
    for (int kh = 0; kh < kernel_h; kh++) {
        for (int kw = 0; kw < kernel_w; kw++) {
            int ih = ih_start + kh;
            int iw = iw_start + kw;
            if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                sum += input[n*C*H*W + c*H*W + ih*W + iw];
                count++;
            }
        }
    }
    output[idx] = sum / count;
}
```

### 4.2 cuDNN Pooling（高度优化）
- 针对常见 kernel size (2×2, 3×3) 做循环展开
- 利用 shared memory 缓存输入 tile（含 halo）
- NCHW vs NHWC 内存布局优化

### 4.3 Dilation2D（形态学）

```cuda
__global__ void dilation2d_kernel(float* input, float* filter, float* output, ...) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // ... 坐标解码 ...
    
    float max_val = -INFINITY;
    for (int kh = 0; kh < kernel_h; kh++) {
        for (int kw = 0; kw < kernel_w; kw++) {
            int ih = oh * stride_h - pad_h + kh * dilation_h;
            int iw = ow * stride_w - pad_w + kw * dilation_w;
            if (valid(ih, iw)) {
                float val = input[...] + filter[kh * kernel_w + kw];  // 加结构元素
                max_val = fmaxf(max_val, val);
            }
        }
    }
    output[idx] = max_val;
}
```

### 4.4 AscendC 等价实现

| CUDA 策略 | AscendC 等价 |
|-----------|-------------|
| 每线程一个输出点 + 内循环遍历窗口 | 同（每线程独立处理） |
| Shared memory 缓存输入 tile | UB 缓存输入 tile（含 halo） |
| 小 kernel 循环展开 | constexpr / TilingKey 特化 kernel_size |
| 坐标解码 | UintDiv（复用 Broadcast 基础设施） |

---

## 五、Sparse Indexed Update 场景的 CUDA 策略

### 5.1 TensorFlow 的 SparseApply 实现

```cuda
// tensorflow/core/kernels/training_ops_gpu.cu.cc
template <typename T>
__global__ void SparseApplyAdagradKernel(
    T* var, T* accum, const T* grad, const int64* indices,
    T lr, int64 inner_dim, int64 num_indices) {
    
    // 每 block 处理一个 index
    int64 idx = blockIdx.x;
    if (idx >= num_indices) return;
    
    int64 row = indices[idx];
    
    // block 内线程并行处理 D 维（inner_dim）
    for (int64 j = threadIdx.x; j < inner_dim; j += blockDim.x) {
        T g = grad[idx * inner_dim + j];
        T a = accum[row * inner_dim + j];
        a += g * g;
        accum[row * inner_dim + j] = a;
        var[row * inner_dim + j] -= lr * g / sqrt(a);
    }
}
```

**特点**：
- 每个 block 处理一个 index（一行）
- Block 内线程沿 D 维并行（类似 Broadcast）
- **不处理 index 重复**（非确定性，依赖 TF 框架层面保证唯一或接受竞态）

### 5.2 PyTorch 的 Sparse Optimizer

PyTorch 的 sparse optimizer 通常在 Python 层处理：
```python
# 先 coalesce（合并相同 index）再调 dense kernel
grad = grad.coalesce()  # 排序 + 相同 index 的值相加
# 然后按 unique index 调用 dense update kernel
```

### 5.3 CUDA 的 index 去重策略

```cuda
// 方案 1：thrust::sort + thrust::unique + thrust::reduce_by_key
thrust::sort_by_key(indices, indices + N, grads);
thrust::reduce_by_key(indices, indices + N, grads, unique_indices, reduced_grads);
// 然后 unique_indices 保证唯一，无冲突 update

// 方案 2：atomic（不去重，接受竞态）
// 对于 Adagrad：atomic 正确性不受影响（加法可交换）
// 对于 FTRL：atomic 会导致非确定性结果
```

### 5.4 AscendC 等价实现

| CUDA/TF 策略 | AscendC 等价 |
|-------------|-------------|
| 每 block 一个 index + 线程沿 D 并行 | 每核一批 index + warp 沿 D 并行 |
| thrust::sort + reduce_by_key | Sort pattern 排序 + Scan/Reduce 做 segment reduce |
| Python 层 coalesce | Host Tiling 阶段预排序去重 |
| atomic update（不去重） | Workspace atomic（D 大时不适用）→ 按行分桶到核 |

---

## 六、总结：CUDA 策略到 AscendC 的映射完整性

| CUDA 机制 | AscendC 等价 | 状态 |
|-----------|-------------|------|
| atomicAdd/Max/Min (global) | Workspace atomic | ✅ 可用 |
| atomicAdd (shared memory) | UB atomic | ✅ 可用 |
| atomicCAS | Workspace CAS | ✅ 可用 |
| Warp shuffle (__shfl_*) | asc_shfl_up/down/xor | ✅ 可用 |
| Warp reduce | asc_reduce_sum/max/min | ✅ 可用 |
| Warp vote (__ballot) | 待确认 | ⚠️ |
| thrust::sort | Sort pattern | ✅ 已有 |
| thrust::scan (prefix sum) | Scan pattern | ✅ 已有 |
| thrust::reduce_by_key | Scan + Reduce 组合 | ✅ 可实现 |
| Dynamic Parallelism | asc_vf_call（核内启动 VF） | ✅ 可用 |
| Shared memory（块级共享） | UB | ✅ 可用 |
| Global memory（全局可见） | Workspace (GM) | ✅ 可用 |
| cuBLAS GEMM/GEMV | 无 Cube → warp 协作 dot product | ⚠️ 性能差距大 |
| Tensor Core | 无 | ❌ 不可用 |

**结论**：除矩阵乘法（Cube/Tensor Core）外，CUDA 生态中所有变长/scatter/稀疏更新的策略在 AscendC SIMT 上均有等价实现机制。设计范式文档只需将这些 CUDA 策略翻译为 AscendC 的 API 和设计模式即可。
