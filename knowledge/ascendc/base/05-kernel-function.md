# 核函数（Kernel Function）

## SIMD 核函数

### 定义规则

- 必须使用 `__global__ __aicore__` 函数类型限定符
- 返回类型必须为 `void`
- 指针参数必须使用 `__gm__` 变量类型限定符（推荐使用 `GM_ADDR` 宏，即 `__gm__ uint8_t*`）
- 支持模板核函数

### 示例

```cpp
__global__ __aicore__ void add_custom(__gm__ uint8_t* x, __gm__ uint8_t* y, __gm__ uint8_t* z)
{
    KernelAdd op;
    op.Init(x, y, z);
    op.Process();
}
```

### 启动语法

```cpp
kernel_name<<<numBlocks, l2ctrl, stream>>>(args...);
```

3 个执行配置参数：Block 数量、L2 Cache 控制、Stream。

### 内置变量

- `block_num` / `GetBlockNum()`：当前任务使用的核数
- `block_idx` / `GetBlockIdx()`：当前核索引（用于多核数据划分）

## SIMT 核函数

### 定义规则

- 必须使用 `__global__`（SIMT 不需要 `__aicore__`）
- 返回类型必须为 `void`
- 参数：基本类型（int32_t、float 等）和指向基本类型的指针（指向 GM）

### 启动语法

```cpp
kernel_name<<<numBlocks, threadsPerBlock, dynUBufSize, stream>>>(args...);
```

4 个执行配置参数：Block 数量、每 Block 线程数、动态 UB 大小、Stream。

### 内置变量

- `gridDim`：dim3 结构，总 thread block 数
- `blockDim`：dim3 结构，每 block 线程数（最大 2048）
- `blockIdx`：当前 block 在 grid 中的索引
- `threadIdx`：当前线程在 block 中的索引
- `warpSize`：每 warp 线程数（固定 32）

## 函数调用层级

- Host 函数可调用其他 Host 函数，并通过 `<<<>>>` 启动 kernel
- Kernel 函数可调用 Device 端函数（标记为 `__aicore__`）
- Device 端函数可调用其他 Device 端函数
