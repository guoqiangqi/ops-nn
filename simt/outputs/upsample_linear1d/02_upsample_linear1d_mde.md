# AscendC SIMT 算子详细设计文档

## 文档信息

| 项目 | 内容 |
|-----|------|
| 算子名称 | upsample_linear1d |
| 文档版本 | v1.1（同步SE v1.1：补充下采样语义、scales类型映射、产品版本标注） |
| 创建日期 | 2026-06-08 |
| 依赖需求文档 | 01_upsample_linear1d_se.md |
| 芯片类型 | ascend950（本版本仅针对Ascend950/950PR/950DT，A2/A3不在当前开发范围） |

---

## 1. 设计概述

### 1.1 设计目标

基于 SE 需求文档，设计 AscendC SIMT 算子 `UpsampleLinear1d`，实现对 3D 张量 `[N, C, L]` 在最后一个维度上的线性插值长度调整（支持上采样和下采样）。

**算子特点分析**：
- **计算类算子**：每个输出元素需要源索引计算（含条件分支）+ 两次输入读取 + 浮点插值运算，属于轻量计算类
- **逐输出位置独立计算**：各输出元素之间无数据依赖，适合 Grid-Stride 并行
- **含条件逻辑**：alignCorners=True/False 导致不同的源索引公式，但通过 Host 侧预计算 `srcOffset` 可将分支消除
- **精度提升需求**：float16/bfloat16 输入需提升到 float32 进行中间计算，与竞品 accscalar_t 策略一致
- **特殊场景**：`L == outputSize` 时为纯搬运（直接复制），可单独走高效搬运路径

**核心设计思路**：
1. 将 alignCorners 分支上提至 Host 侧：预计算 `srcOffset` 参数，kernel 内统一用 `src_idx = rwidth * w2 + srcOffset + clamp>=0`，消除 warp 分化分支
2. 区分两种场景模式：`MODE_COPY`（纯复制）和 `MODE_INTERP`（插值计算），通过 TilingKey 编码分派到不同 VF kernel
3. 使用 UintDiv 快除替代 `idx / outputLength` 硬件除法
4. 采用 float 作为统一中间精度类型（与竞品 float16/bf16 → float32 的 accscalar_t 策略对齐）

### 1.2 关键设计决策

| 决策点 | 选择 | 原因 |
|-------|-----|------|
| 编程模型 | SIMT | 算子含源索引计算、条件 clamp、边缘像素复制等不规则逻辑，SIMT 直接读写 GM 更自然 |
| 内存访问 | 直接访问GM | 每个输出位置仅需读取 2 个输入值（插值左右端点），无需 UB 缓冲，直接 GM 访问更高效 |
| 场景分派 | 双模式 TilingKey | L==outputSize 时纯复制走搬运路径（1024线程），L!=outputSize 时走插值路径（512线程），各路径线程数可独立优化 |
| alignCorners 处理 | Host侧预计算srcOffset | 将 True/False 分支上提至 Host，kernel 内统一公式 `src_idx = rwidth*w2 + srcOffset`，消除 VF 内分支分化 |
| 累加方式 | 无累加（逐元素独立） | 前向逐输出位置独立计算，无原子累加，天然确定性 |
| 索引除法 | UintDiv快除 | `idx / outputLength` 除数固定，用 magic+shift 替代硬件除法指令，显著提升吞吐 |
| 中间精度 | float32 统一 | 与竞品 accscalar_t=float32 策略一致，half/bf16 提升到 float 计算后截断回原精度 |

### 1.3 竞品精度关键点

从 SE 文档第 3 章"竞品实现分析"提取的精度关键点：

| # | 竞品实现细节 | AscendC 对齐措施 |
|---|-------------|----------------|
| 1 | **中间精度提升**：float16/bfloat16 使用 `accscalar_t=float32` 做插值计算 | kernel 内 `static_cast<float>(input_gm[...])` 提升到 float32 计算，`static_cast<T>(result)` 截断回原精度 |
| 2 | **源索引公式**：alignCorners=True 用 `src_idx = rwidth * w2`；False 用 `src_idx = rwidth*(w2+0.5)-0.5` | Host 侧预计算 `srcOffset`（True=0.0，False=rwidth*0.5-0.5），kernel 内统一 `src_idx = rwidth*w2 + srcOffset` |
| 3 | **负索引 clamp**：非 alignCorners 模式 `src_idx < 0` 时 clamp 到 0 | kernel 内 `if (src_idx_f < 0.0f) src_idx_f = 0.0f`，对 alignCorners=True 也执行（此时 src_idx>=0，clamp 无副作用） |
| 4 | **末端像素复制**：`w1p = (w1 < width1-1) ? 1 : 0`，当 w1=L-1 时右侧取与左侧相同值 | kernel 内 `int64_t w1p = (w1 < inputLength - 1) ? 1 : 0`，完全对齐 |
| 5 | **rwidth 精度**：float32 输入时 CUDA 使用 double 计算 rwidth | Host 侧 rwidth 在 double 精度下计算后 cast 到 float 存入 TilingData；srcOffset 同理 |
| 6 | **特殊情况 outputSize==1**：alignCorners=True 时 rwidth=0，输出为 input[:,:,0] 的复制 | Host 侧特殊处理：outputSize>1 时 rwidth=(L-1)/(outputSize-1)，outputSize==1 时 rwidth=0；kernel 内公式自然正确 |
| 7 | **确定性**：前向逐像素独立计算，无 atomicAdd，天然确定性 | 与竞品一致，无原子操作，结果确定性 |

### 1.4 精度风险与规避

| 风险点 | 影响 | 规避措施 |
|-------|-----|---------|
| rwidth 从 double 截断到 float | 缩放因子精度损失可能导致源索引微小偏差 | Host 侧在 double 精度下计算 rwidth 和 srcOffset，仅最后一步 cast 到 float；对于极端大尺寸场景偏差在 1e-7 以内，不影响最终插值结果 |
| float16/bfloat16 → float32 → float16/bfloat16 截断 | 半精度输入的插值结果可能因截断产生舍入误差 | 与竞品行为一致（accscalar_t=float32），截断误差在 BF16 精度范围（~1e-2）和 FP16 精度范围（~1e-3）内，满足精度要求 |
| src_idx 浮点计算后 truncation 到 int64 | 浮点 src_idx 接近整数边界时，truncation 可能与 floor 有细微差异 | src_idx >= 0 时 truncation = floor（数学等价）；clamp 保证 src_idx >= 0，无风险 |
| outputSize==1 且 alignCorners=True 的除零 | (L-1)/(outputSize-1) = (L-1)/0 除零 | Host 侧特殊判断：outputSize==1 时直接设置 rwidth=0，避免除零 |

### 1.5 精度测试建议

- 对比基准: PyTorch CUDA 实现（`torch.nn.functional.interpolate(x, size=outputSize, mode="linear", align_corners=...)`）
- 度标准:
  - float32: 最大相对误差 < 1e-6
  - float16: 最大绝对误差 < 1e-3
  - bfloat16: 最大绝对误差 < 1e-2
- 重点测试场景:
  - alignCorners=True 和 False 两种模式（验证 srcOffset 预计算正确性）
  - 边界值：outputSize==1（验证 rwidth=0 特殊处理）、L==outputSize（验证复制路径）
  - 大尺寸张量（验证 rwidth 精度、UintDiv 正确性）
  - 特殊值：NaN 输入（验证 NaN 传播）、Inf 输入（验证 Inf 按权重传播）
  - 源索引在边缘位置（w1=L-1，验证末端像素复制 w1p=0）
  - 负源索引场景（非 alignCorners 模式小 outputSize，验证 clamp>=0）

---

## 2. 切分策略设计

### 2.1 多核切分策略

#### 核数计算公式

```
totalElements = N * C * outputLength  // outputLength为infershape推导后的值（scales>0时=floor(L*scales)，scales<=0时=outputSize[0]）
minPerCoreElements = 1024  // 对齐到 warp(32)
needCoreNum = ceil(totalElements / minPerCoreElements)
needCoreNum = min(needCoreNum, maxCoreNum)  // 不超过最大可用核数
```

#### 切分参数说明

| 参数名 | 计算方式 | 说明 |
|-------|---------|------|
| maxCoreNum | 平台 AIV 核数 | 最大可用核数，从 `PlatformAscendC.GetCoreNumAiv()` 获取 |
| needCoreNum | `min(ceil(totalNum / 1024), maxCoreNum)` | 实际使用核数 |
| totalNum | `N * C * outputSize` | 输出总元素数 |
| minPerCoreElements | 1024 | 单核最少处理元素数，对齐到 warp(32) |

**多核并行方式**：各核独立处理分配到的输出元素区间，核间无数据依赖，无需 workspace 或 SyncAll。Grid-Stride 循环自动将输出元素均匀分配到所有核的所有线程。

### 2.2 线程切分策略

#### 线程数设置

| 模式 | 参数名 | 值 | 说明 |
|------|-------|-----|------|
| MODE_COPY（搬运路径） | THREAD_NUM_COPY | 1024 | 搬运类算子建议 1024/2048，纯复制无需复杂计算，用更多线程提升吞吐 |
| MODE_INTERP（插值路径） | THREAD_NUM_INTERP | 512 | 计算类算子建议 512/1024，每个线程做索引解码+源索引计算+2次GM读取+浮点插值+1次GM写入，512线程每线程64寄存器足够 |

> ⚠️ **关键约束**：
> - `THREAD_NUM_COPY` 和 `THREAD_NUM_INTERP` 分别定义为独立 `constexpr` 常量
> - `__launch_bounds__(THREAD_NUM)` 和 `dim3(THREAD_NUM)` 必须使用同一个 constexpr 常量
> - **严禁将线程数放入 TilingData 结构体**，VF 线程数是 kernel 侧的编译期常量
> - 如果数据量较小导致线程空转过多，应通过调整**核数**（`SetBlockDim`）来适配

#### 线程选择依据

- **MODE_COPY**：纯元素复制，无计算开销，瓶颈在 GM 访存带宽。1024 线程可充分利用带宽，每线程 32 寄存器足够（513~1024 范围）。
- **MODE_INTERP**：每个线程需完成：UintDiv 快除（1次）→ src_idx 计算（2次浮点乘加+1次 clamp）→ 2 次 GM 读取 → 1 次浮点乘加 → 1 次 GM 写入。计算量轻但非零，512 线程每线程 64 寄存器（257~512 范围）可容纳所有局部变量，无栈溢出风险。

---

## 3. Tiling数据结构设计

### 3.1 Tiling参数定义

```cpp
struct UpsampleLinear1dTilingData {
    int32_t needCoreNum;        // 实际使用核数
    int64_t totalNum;           // 输出总元素数 = N * C * outputSize
    int64_t inputLength;        // 输入长度 L（最后一维尺寸）
    int64_t outputLength;       // 输出长度 outputSize（最后一维尺寸）
    float rwidth;               // 缩放因子（Host侧double精度计算后cast到float）
    float srcOffset;            // 源索引偏移（alignCorners=True=0.0, False=rwidth*0.5-0.5）
    // ⚠️ 注意：不要在此处添加 threadNum/blockDimX 等线程数参数
    // ⚠️ 注意：UintDiv 的 magic/shift 在 Process() 中动态计算，不存入 TilingData
};
```

**参数说明**：

| 参数 | 类型 | 来源 | 说明 |
|------|------|------|------|
| needCoreNum | int32_t | Tiling 计算 | `min(ceil(totalNum/1024), maxCoreNum)` |
| totalNum | int64_t | Shape 推导 | `N * C * outputLength`（outputLength 为 infershape 推导后的值） |
| inputLength | int64_t | Input Shape | `x.shape[2]` |
| outputLength | int64_t | ATTR outputSize | `outputSize[0]`，当 scales>0 时为 `floor(L * scales)` |
| rwidth | float | Host 计算 | double 精度计算后截断到 float |
| srcOffset | float | Host 计算 | 消除 alignCorners 分支的预计算偏移 |

**rwidth 和 srcOffset 的 Host 侧计算逻辑**：

```cpp
// 在 Tiling 函数中计算（double 精度）
double rwidth_d;
if (alignCorners) {
    if (outputSize > 1) {
        rwidth_d = static_cast<double>(inputLength - 1) / static_cast<double>(outputSize - 1);
    } else {
        rwidth_d = 0.0;  // outputSize==1 特殊处理，避免除零
    }
} else {
    if (scales > 0.0) {
        rwidth_d = 1.0 / scales;
    } else {
        rwidth_d = static_cast<double>(inputLength) / static_cast<double>(outputSize);
    }
}

tiling.rwidth = static_cast<float>(rwidth_d);

if (alignCorners) {
    tiling.srcOffset = 0.0f;
} else {
    tiling.srcOffset = static_cast<float>(rwidth_d * 0.5 - 0.5);  // 用 double rwidth 计算以保持精度
}
```

### 3.2 Tiling参数计算伪代码

```cpp
void ComputeTiling(UpsampleLinear1dTilingData& tiling, int64_t N, int64_t C,
                   int64_t inputLength, int64_t outputLength,
                   bool alignCorners, double scales, int64_t maxCoreNum) {
    // 1. 计算输出总元素数
    tiling.totalNum = N * C * outputLength;
    
    // 2. 计算需要的核数
    int64_t minPerCore = 1024;
    tiling.needCoreNum = static_cast<int32_t>(min(CeilDiv(tiling.totalNum, minPerCore), maxCoreNum));
    
    // 3. 存储维度信息
    tiling.inputLength = inputLength;
    tiling.outputLength = outputLength;
    
    // 4. 计算 rwidth 和 srcOffset（见 3.1 中的详细逻辑）
    ComputeRwidthAndOffset(tiling, inputLength, outputLength, alignCorners, scales);
}
```

### 3.3 TilingKey 设计

**⚠️ TilingKey 仅编码场景模式，禁止枚举 dtype。dtype 由 `DTYPE_` 宏自动实例化。**

| schMode 值 | 模式名 | 判断条件 | 说明 |
|------------|--------|---------|------|
| 0 | MODE_COPY | `inputLength == outputLength` | 纯复制路径，无插值计算 |
| 1 | MODE_INTERP | `inputLength != outputLength` | 插值计算路径，含源索引计算和线性插值 |

**TilingKey 定义（tiling_key.h）**：

```cpp
#define UPSAMPLE_LINEAR1D_TPL_SCH_MODE_COPY 0
#define UPSAMPLE_LINEAR1D_TPL_SCH_MODE_INTERP 1

ASCENDC_TPL_ARGS_DECL(
    UpsampleLinear1d,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST,
        UPSAMPLE_LINEAR1D_TPL_SCH_MODE_COPY,
        UPSAMPLE_LINEAR1D_TPL_SCH_MODE_INTERP));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
        UPSAMPLE_LINEAR1D_TPL_SCH_MODE_COPY,
        UPSAMPLE_LINEAR1D_TPL_SCH_MODE_INTERP)));
```

**Tiling 函数中设置 TilingKey**：

```cpp
uint64_t tilingKey;
if (inputLength == outputLength) {
    tilingKey = GET_TPL_TILING_KEY(UPSAMPLE_LINEAR1D_TPL_SCH_MODE_COPY);
} else {
    tilingKey = GET_TPL_TILING_KEY(UPSAMPLE_LINEAR1D_TPL_SCH_MODE_INTERP);
}
context->SetTilingKey(tilingKey);
```

**dtype 实例化**：通过 `_def.cpp` 中 `DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})` 注册，框架为每种 dtype 自动生成独立 binary，`_apt.cpp` 中使用 `DTYPE_X` 宏获取输入 dtype 对应的 C++ 类型。

---

## 4. 数据搬入搬出设计

### 4.1 内存访问模式

- [x] 直接访问GM (推荐，本算子为计算类，每个输出位置仅需读取 2 个输入值)
- [ ] 使用UB缓冲 (不需要，无连续访存模式，无 workspace 需求)

### 4.2 GM地址获取

```cpp
// 在 Process 函数中获取 GM 地址
__gm__ T* input_gm = (__gm__ T*) x;
__gm__ T* output_gm = (__gm__ T*) y;
```

**输入访问模式**：
- 每个输出位置读取 2 个输入值：`input_gm[nc * inputLength + w1]` 和 `input_gm[nc * inputLength + w1 + w1p]`
- 输入按 3D 连续布局 `[N, C, L]`，偏移量 `nc * L + w`（`AutoContiguous()` 保证连续性）

**输出访问模式**：
- 每个输出位置写入 1 个值：`output_gm[idx]`
- 输出按 3D 连续布局 `[N, C, outputSize]`，flat index `idx` 即为输出偏移

### 4.3 UB缓冲规划

本算子不使用 UB 缓冲。所有计算直接在 GM 上完成，中间变量使用寄存器。

UintDiv 的 magic/shift 参数在 `Process()` 函数（`__aicore__` 作用域）中通过 `GetUintDivMagicAndShift` 预计算，直接作为 VF 标量参数传递，无需 UB 中转。

### 4.4 DCache设置

DCache 大小保持默认（≥32KB）。本算子不使用 UB 动态分配，不调用 `SetLocalMemory`，UB 全部留给 DCache。

```cpp
// Tiling 函数中不设置 SetLocalMemorySize
// DCache = 256KB - 8KB(reserved) - 0(static) - 0(dynamic) = 248KB，满足 ≥32KB 约束
```

---

## 5. 计算逻辑设计

### 5.1 SIMT Kernel函数签名

#### MODE_COPY（搬运路径）

```cpp
static constexpr uint32_t THREAD_NUM_COPY = 1024;

template <typename T>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM_COPY)
inline void UpsampleLinear1dCopySimt(
    int64_t totalNum,
    __gm__ T* input_gm,
    __gm__ T* output_gm
);
```

#### MODE_INTERP（插值路径）

```cpp
static constexpr uint32_t THREAD_NUM_INTERP = 512;

template <typename T>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM_INTERP)
inline void UpsampleLinear1dInterpSimt(
    int64_t totalNum,           // 输出总元素数
    int64_t inputLength,        // 输入长度 L
    int64_t outputLength,       // 输出长度 outputSize
    float rwidth,               // 缩放因子
    float srcOffset,            // 源索引偏移（预计算消除 alignCorners 分支）
    uint64_t outLenMagic,       // UintDiv magic（outputLength 除法）
    uint64_t outLenShift,       // UintDiv shift（outputLength 除法）
    __gm__ T* input_gm,        // 输入 GM 地址
    __gm__ T* output_gm         // 输出 GM 地址
);
```

> VF 参数总计 14 个 32-bit slot（totalNum=2, inputLength=2, outputLength=2, rwidth=1, srcOffset=1, outLenMagic=2, outLenShift=2, input_gm=2, output_gm=2），远低于 28-slot 上限。

### 5.2 核心计算流程

#### MODE_COPY 计算流程

```cpp
template <typename T>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM_COPY)
inline void UpsampleLinear1dCopySimt(
    int64_t totalNum, __gm__ T* input_gm, __gm__ T* output_gm)
{
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x * blockDim.x + threadIdx.x);
         idx < totalNum;
         idx += static_cast<uint32_t>(blockDim.x * gridDim.x)) {
        output_gm[idx] = input_gm[idx];  // 直接复制
    }
}
```

#### MODE_INTERP 计算流程

```cpp
template <typename T>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM_INTERP)
inline void UpsampleLinear1dInterpSimt(
    int64_t totalNum, int64_t inputLength, int64_t outputLength,
    float rwidth, float srcOffset,
    uint64_t outLenMagic, uint64_t outLenShift,
    __gm__ T* input_gm, __gm__ T* output_gm)
{
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x * blockDim.x + threadIdx.x);
         idx < totalNum;
         idx += static_cast<uint32_t>(blockDim.x * gridDim.x)) {
        
        // ── Step 1: 索引解码 ──
        // 将 flat index idx 解码为 (nc, w2)
        // nc = idx / outputLength  (UintDiv 快除)
        // w2 = idx - nc * outputLength  (取余)
        uint64_t nc = Simt::UintDiv<uint64_t>(idx, outLenMagic, outLenShift);
        uint64_t w2 = idx - nc * static_cast<uint64_t>(outputLength);
        
        // ── Step 2: 源索引计算 ──
        // 统一公式: src_idx = rwidth * w2 + srcOffset
        // alignCorners=True: srcOffset=0.0 → src_idx = rwidth * w2
        // alignCorners=False: srcOffset=rwidth*0.5-0.5 → src_idx = rwidth*(w2+0.5)-0.5
        float src_idx_f = rwidth * static_cast<float>(static_cast<int64_t>(w2)) + srcOffset;
        
        // clamp 到 >= 0（对 alignCorners=True 无副作用，因为 src_idx>=0）
        if (src_idx_f < 0.0f) {
            src_idx_f = 0.0f;
        }
        
        // ── Step 3: 插值权重计算 ──
        int64_t w1 = static_cast<int64_t>(src_idx_f);  // truncation = floor（src_idx>=0）
        int64_t w1p = (w1 < inputLength - 1) ? 1 : 0;  // 末端像素复制
        float lambda = src_idx_f - static_cast<float>(w1);   // 右侧权重
        float w0lambda = 1.0f - lambda;                      // 左侧权重
        
        // ── Step 4: 读取输入值并提升精度 ──
        int64_t inputOffset = static_cast<int64_t>(nc) * inputLength;
        float v0 = static_cast<float>(input_gm[inputOffset + w1]);         // 左端点
        float v1 = static_cast<float>(input_gm[inputOffset + w1 + w1p]);   // 右端点
        
        // ── Step 5: 线性插值计算（float32 精度） ──
        float result = w0lambda * v0 + lambda * v1;
        
        // ── Step 6: 写入输出，截断回原精度 ──
        output_gm[idx] = static_cast<T>(result);
    }
}
```

**计算流程关键说明**：

| 步骤 | 操作 | 精度处理 | 与竞品对齐点 |
|------|------|---------|-------------|
| Step 1 | UintDiv 快除索引解码 | uint64_t 整数运算 | 无精度风险 |
| Step 2 | 源索引计算 | float 运算，Host 侧 double→float | srcOffset 预计算消除 alignCorners 分支，clamp>=0 与竞品 `area_pixel_compute_source_index` 一致 |
| Step 3 | 插值权重 | float 运算 | truncation=floor（src_idx>=0），w1p 末端复制与竞品 `(w1 < width1-1) ? 1 : 0` 一致 |
| Step 4 | 输入读取+精度提升 | half/bf16→float（`static_cast`） | 与竞品 `accscalar_t` 提升策略一致 |
| Step 5 | 线性插值 | float 乘加 | 与竞品 `w0lambda * idata[n][c][w1] + w1lambda * idata[n][c][w1+w1p]` 一致 |
| Step 6 | 输出截断 | float→half/bf16（`static_cast`） | 与竞品输出截断行为一致 |

### 5.3 Process 函数设计

```cpp
namespace NsUpsampleLinear1d {

using namespace AscendC;

static constexpr uint32_t THREAD_NUM_COPY = 1024;
static constexpr uint32_t THREAD_NUM_INTERP = 512;

// MODE_COPY: 纯复制路径
template <typename T>
__aicore__ inline void ProcessCopy(GM_ADDR x, GM_ADDR y,
                                    const UpsampleLinear1dTilingData* tilingData) {
    __gm__ T* input_gm = (__gm__ T*) x;
    __gm__ T* output_gm = (__gm__ T*) y;
    asc_vf_call<UpsampleLinear1dCopySimt<T>>(
        dim3(THREAD_NUM_COPY), tilingData->totalNum, input_gm, output_gm);
}

// MODE_INTERP: 插值计算路径
template <typename T>
__aicore__ inline void ProcessInterp(GM_ADDR x, GM_ADDR y,
                                      const UpsampleLinear1dTilingData* tilingData) {
    __gm__ T* input_gm = (__gm__ T*) x;
    __gm__ T* output_gm = (__gm__ T*) y;
    
    // 在 __aicore__ 作用域预计算 UintDiv 参数（scalar 指令，禁止在 VF 内调用）
    uint64_t outLenMagic = 0;
    uint64_t outLenShift = 0;
    GetUintDivMagicAndShift<uint64_t>(outLenMagic, outLenShift,
                                       static_cast<uint64_t>(tilingData->outputLength));
    
    asc_vf_call<UpsampleLinear1dInterpSimt<T>>(
        dim3(THREAD_NUM_INTERP),
        tilingData->totalNum,
        tilingData->inputLength,
        tilingData->outputLength,
        tilingData->rwidth,
        tilingData->srcOffset,
        outLenMagic,
        outLenShift,
        input_gm,
        output_gm);
}

}  // namespace NsUpsampleLinear1d
```

### 5.4 使用的SIMT API

| API | 用途 | 代码示例 | 来源 |
|-----|-----|---------|------|
| `threadIdx.x` | 获取当前线程索引 | `uint64_t tid = threadIdx.x;` | simt_api/common_functions.h |
| `blockDim.x` | 获取线程总数 | `uint32_t totalThreads = blockDim.x;` | simt_api/common_functions.h |
| `blockIdx.x` | 获取当前核索引 | `uint64_t coreIdx = blockIdx.x;` | simt_api/common_functions.h |
| `gridDim.x` | 获取核总数 | `uint32_t totalCores = gridDim.x;` | simt_api/common_functions.h |
| `asc_vf_call` | 启动SIMT VF函数 | `asc_vf_call<KernelFunc>(dim3(THREAD_NUM), args...);` | kernel_operator.h |
| `Simt::UintDiv<uint64_t>` | 快除替代硬件除法 | `uint64_t nc = Simt::UintDiv<uint64_t>(idx, magic, shift);` | simt_api/common_functions.h |
| `GetUintDivMagicAndShift<uint64_t>` | 预计算快除参数 | `GetUintDivMagicAndShift<uint64_t>(magic, shift, divisor);` | scalar 端（__aicore__ 作用域） |
| `static_cast<float>` | half/bf16→float 精度提升 | `float v0 = static_cast<float>(input_gm[offset]);` | C++ 标准转换 |
| `static_cast<T>` | float→half/bf16 截断回原精度 | `output_gm[idx] = static_cast<T>(result);` | C++ 标准转换 |

---

## 6. 线程排布设计

### 6.1 数据索引计算

**MODE_INTERP 线程→数据映射（Grid-Stride 循环）**：

```
全局输出索引 idx ∈ [0, totalNum)
每个线程处理: idx = blockIdx.x * blockDim.x + threadIdx.x + k * (blockDim.x * gridDim.x)
                                              (k = 0, 1, 2, ... 直到 idx >= totalNum)

索引解码:
  nc = idx / outputLength    (UintDiv 快除)
  w2 = idx - nc * outputLength  (取余)
  
  其中 nc = n * C + c  (合并的 batch-channel 索引)
  w2 = 输出宽度位置    (最后一维的输出坐标)

输入偏移:
  inputOffset = nc * inputLength
  → input_gm[inputOffset + w1]       = input[n][c][w1]
  → input_gm[inputOffset + w1 + w1p] = input[n][c][w1+w1p]
```

**MODE_COPY 线程→数据映射（Grid-Stride 循环）**：

```
全局索引 idx ∈ [0, totalNum)
每个线程处理: output_gm[idx] = input_gm[idx]
```

### 6.2 索引示意图

```
以 MODE_INTERP 为例, N=2, C=3, L=10, outputSize=20, totalNum=120
THREAD_NUM_INTERP=512, needCoreNum=1 (120 < 1024, 单核即可)

Flat index layout:
  idx 0~19:   [n=0, c=0, w2=0~19]
  idx 20~39:  [n=0, c=1, w2=0~19]
  idx 40~59:  [n=0, c=2, w2=0~19]
  idx 60~79:  [n=1, c=0, w2=0~19]
  idx 80~99:  [n=1, c=1, w2=0~19]
  idx 100~119:[n=1, c=2, w2=0~19]

Grid-Stride 循环 (单核, 512线程):
  Thread 0:   idx = 0, 512, ...  (超出 totalNum 后停止)
  Thread 1:   idx = 1, 513, ...
  Thread 2:   idx = 2, 514, ...
  ...
  Thread 119: idx = 119 (仅1次迭代)
  Thread 120~511: idx >= totalNum, 无迭代 (空转)
```

**线程连续访问保证**：Grid-Stride 循环中，连续线程处理连续的 flat index，对应 GM 中连续的输出位置，满足连续访存要求。

---

## 7. 代码文件规划

### 7.1 文件列表

| 文件路径 | 说明 |
|---------|------|
| `op_kernel/arch35/upsample_linear1d_simt.h` | SIMT kernel 实现（含 CopySimt + InterpSimt 两个 VF + ProcessCopy/ProcessInterp） |
| `op_kernel/arch35/upsample_linear1d_tiling_data.h` | Tiling 数据结构定义 |
| `op_kernel/arch35/upsample_linear1d_tiling_key.h` | TilingKey 定义（schMode: COPY/INTERP） |
| `op_kernel/upsample_linear1d_apt.cpp` | 算子入口（根据 schMode 分派到 ProcessCopy 或 ProcessInterp） |
| `op_host/arch35/upsample_linear1d_tiling.cpp` | Tiling 实现（含 rwidth/srcOffset 计算、UintDiv 参数预计算位置说明） |
| `op_host/upsample_linear1d_def.cpp` | 算子定义（REG_OP 参数、DataType 配置） |
| `op_host/upsample_linear1d_infershape.cpp` | Shape/Dtype 推导实现 |

### 7.2 Kernel类设计

采用 **SIMT 简洁模式**（Process + asc_vf_call），避免传统 AscendC 类式写法。

#### _apt.cpp 入口设计

```cpp
template <uint32_t schMode>
__global__ __aicore__ void upsample_linear1d(
    GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(UpsampleLinear1dTilingData);
    GET_TILING_DATA_WITH_STRUCT(UpsampleLinear1dTilingData, tilingData, tiling);
    
    using T = DTYPE_X;  // 框架自动根据输入 dtype 实例化
    
    if constexpr (schMode == UPSAMPLE_LINEAR1D_TPL_SCH_MODE_COPY) {
        NsUpsampleLinear1d::ProcessCopy<T>(x, y, &tilingData);
    }
    if constexpr (schMode == UPSAMPLE_LINEAR1D_TPL_SCH_MODE_INTERP) {
        NsUpsampleLinear1d::ProcessInterp<T>(x, y, &tilingData);
    }
}
```

#### _def.cpp DataType 配置

```cpp
class UpsampleLinear1d : public OpDef {
public:
    explicit UpsampleLinear1d(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})  // 3组 dtype 组合
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})  // 输出 dtype 与输入一致
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        
        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "upsample_linear1d_apt");
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};
OP_ADD(UpsampleLinear1d);
```

> ⚠️ **DataType 配置必须覆盖 SE 文档 5.7 节的全部 3 组 dtype 组合**：float32、float16、bfloat16。`DTYPE_X` 宏将根据实际输入 dtype 自动选择对应的模板实例化。

#### _infershape.cpp 设计

**⚠️ scales>0 时 outputSize 重算逻辑说明**：

根据 SE 文档第 1.2 节和决策 #5/#11，当 scales>0 时，infershape 需根据 scales 重新计算 outputSize = floor(L * scales)，而非直接使用传入的 outputSize ATTR 值。当 scales<=0 时，直接使用 outputSize ATTR 值。此逻辑与 PyTorch 的 `output_size = floor(input_length * scale_factor)` 行为完全一致。

```cpp
static ge::graphStatus InferShapeUpsampleLinear1d(gert::InferShapeContext* context)
{
    // 获取输入 shape
    const gert::Shape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    
    // 校验: 输入必须为 3D
    OP_CHECK_IF(xShape->GetDimNum() != 3,
        OP_LOGE(context, "Input must be 3D, got %zuD", xShape->GetDimNum()),
        return ge::GRAPH_FAILED);
    
    // 校验: 不支持空 tensor（shape 含 0 维）
    for (size_t i = 0; i < xShape->GetDimNum(); i++) {
        OP_CHECK_IF(xShape->GetDim(i) == 0,
            OP_LOGE(context, "Empty tensor not supported, dim[%zu]=0", i),
            return ge::GRAPH_FAILED);
    }
    
    // 获取 outputSize 属性（REQUIRED_ATTR, ListInt, index=0）
    const gert::ArrayValue<int64_t>* outputSize = context->GetAttrs()->GetArrayInt(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputSize);
    OP_CHECK_IF(outputSize->GetSize() != 1,
        OP_LOGE(context, "outputSize must have size 1, got %zu", outputSize->GetSize()),
        return ge::GRAPH_FAILED);
    int64_t outLen = outputSize->GetValue(0);
    
    // 获取 scales 属性（ATTR, Float, index=2, 默认值0.0）
    // ⚠️ 关键逻辑：当 scales > 0 时，重新计算 outputSize = floor(L * scales)
    //              当 scales <= 0 时，直接使用传入的 outputSize ATTR 值
    // 此逻辑与 SE 文档第1.2节"outputSize 与 scales 二选一"及决策#5/#11一致
    float scales = context->GetAttrs()->GetFloat(2);
    int64_t inputLength = xShape->GetDim(2);  // 输入长度 L
    
    if (scales > 0.0f) {
        // scales>0 时：outputSize = floor(L * scales)
        // 使用 double 精度计算避免 float 精度损失，确保整数截断结果与竞品一致
        outLen = static_cast<int64_t>(floor(static_cast<double>(inputLength) * static_cast<double>(scales)));
    }
    // scales<=0 时：outLen 保持为 outputSize ATTR 值，无需重算
    
    OP_CHECK_IF(outLen <= 0,
        OP_LOGE(context, "outputSize must be > 0, got %ld (inputLength=%ld, scales=%f)", outLen, inputLength, scales),
        return ge::GRAPH_FAILED);
    
    // 设置输出 shape: [N, C, outLen]
    gert::Shape* yShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    yShape->SetDimNum(3);
    yShape->SetDim(0, xShape->GetDim(0));  // N
    yShape->SetDim(1, xShape->GetDim(1));  // C
    yShape->SetDim(2, outLen);             // outputSize（scales>0时为重算值，scales<=0时为ATTR值）
    
    return ge::GRAPH_SUCCESS;
}
```

**infershape 中 scales>0 重算逻辑的关键说明**：

| 场景 | outLen 来源 | 计算公式 | 对齐依据 |
|------|------------|---------|---------|
| scales <= 0 | 直接使用 outputSize ATTR 值 | `outLen = outputSize[0]` | SE文档第1.2节：scales<=0使用outputSize |
| scales > 0 | 根据 scales 重新计算 | `outLen = floor(L * scales)`，double精度乘法后截断 | SE文档第1.2节：scales>0时outputSize=floor(L*scales)；PyTorch `output_size = floor(input_length * scale_factor)` |

> ⚠️ **注意**：REG_OP ATTR `scale` 为 Float（32bit），但 aclnn 接口 `scales` 为 double（64bit）。infershape 使用 REG_OP ATTR 的 Float 值，并通过 `static_cast<double>(scales)` 提升到 double 精度计算 `floor(L * scales)`，以减少浮点截断误差。Tiling 函数中获取的 scales 来自 aclnn double 接口，精度更高，rwidth 计算自然使用 double。

---

## 8. 性能预估

### 8.1 理论性能

**MODE_INTERP（典型场景：N=1, C=128, L=16000, outputSize=32000）**：

| 指标 | 预估值 | 计算依据 |
|-----|-------|---------|
| 输出总元素数 | 4,096,000 | 1 × 128 × 32000 |
| needCoreNum | ~4000 | ceil(4096000/1024)，取决于平台核数上限 |
| 核利用率 | ~100% | 假设 ascend950 有足够 AIV 核 |
| 每线程迭代次数 | ~2 | 4096000 / (512 × 4000) ≈ 2 |
| 单次迭代计算量 | 2 GM 读 + 5 float 运算 + 1 GM 写 | 源索引计算 + 插值 |
| 理论计算时间 | ~0.5 ms | GM 访存带宽约 200GB/s，数据量 32MB → 0.16ms；计算开销更小 |

**MODE_COPY（典型场景：L == outputSize）**：

| 指标 | 预估值 | 计算依据 |
|-----|-------|---------|
| 计算时间 | 纯搬运时间 | 无计算开销，瓶颈在 GM 带宽 |
| 核利用率 | 高 | 1024 线程充分利用带宽 |

### 8.2 优化空间

1. **合批优化**：当 N*C 较大且 outputSize 较小时，当前设计每个线程仍需 UintDiv 解码索引。可考虑将 (N, C) 维度合批为 nc，减少索引计算开销（当前已采用此方式）。
2. **Warp 级优化**：同一 warp 内的连续线程处理连续的 w2 位置，可利用 GM 连续访存特性。当前 Grid-Stride 设计已保证线程连续访问。
3. **inputLength 特化**：对于常见的小 L 值（如 L=2, 4, 8），可将 inputLength 作为编译期常量特化，消除 `w1 < inputLength - 1` 的条件判断。但增加 binary 数量，暂不实施。
4. **双精度 rwidth**：当前 rwidth 为 float。对于 float32 输入的大尺寸场景，可考虑将 rwidth 和 srcOffset 存为 double 并在 kernel 内用 double 计算源索引。但 SIMT VF 不支持 double 参数，需要通过 UB 传递，增加复杂度，暂不实施。

---

## 9. 风险与注意事项

### 9.1 已知限制

| 限制项 | 说明 | 规避方案 |
|-------|-----|---------|
| 最大线程数 | 单核 2048 | MODE_COPY 用 1024，MODE_INTERP 用 512，均在安全范围 |
| 栈空间 | 64字节/线程（512线程时每线程64寄存器） | VF 内局部变量仅 6 个 float + 4 个 int64 + 2 个 uint64，约 56 字节，在 64 寄存器限额内 |
| rwidth 精度 | float 存储，double 计算后截断 | Host 侧 double 精度计算，仅存储时截断；对绝大多数场景精度影响 < 1e-7 |
| UintDiv 值域 | UintDiv<uint64_t> 被除数无上限限制 | 使用 uint64_t 索引，安全覆盖所有场景 |
| 空 tensor | 不支持，报错 | infershape 和 tiling 侧均校验 shape 不含 0 维 |
| scales 属性 | REG_OP 中 scale 为 Float(32bit)，aclnn 中 scales 为 double | Host 侧从 aclnn 接口获取 double 类型的 scales，计算 rwidth 时使用 double 精度；REG_OP ATTR 中的 Float 类型用于序列化，不影响计算精度 |

### 9.2 待确认事项

- [ ] ascend950 的 AIV 核数需确认（影响 needCoreNum 上限和性能预估）
- [ ] `GetUintDivMagicAndShift<uint64_t>` 的调用位置确认：在 Process() `__aicore__` 作用域中调用是否符合规范（当前设计假设可以，需 DEV 阶段验证）
- [ ] `static_cast<float>(half)` 和 `static_cast<float>(bfloat16_t)` 在 SIMT VF 内的行为确认：是否与 CUDA 的 `static_cast<accscalar_t>(scalar_t)` 精度等价
- [ ] scales 属性在 REG_OP 中为 Float 类型，但 aclnn 接口为 double：tiling 函数中获取 scales 的实际精度需确认

---

## 10. 设计确认

- [x] 切分策略已确认（Grid-Stride 循环，双模式分派）
- [x] Tiling数据结构已确认（needCoreNum, totalNum, inputLength, outputLength, rwidth, srcOffset）
- [x] **TilingKey 未枚举 dtype，已使用 DTYPE_ 宏**（schMode 仅编码 COPY/INTERP，dtype 由框架自动实例化）
- [x] 计算逻辑已确认（srcOffset 预计算消除分支，UintDiv 快除，float 中间精度）
- [x] 线程排布已确认（Grid-Stride，MODE_COPY=1024线程，MODE_INTERP=512线程）
- [x] **精度对齐方案已确认**（rwidth/srcOffset Host 侧 double 计算，kernel 内 float 统一中间精度，clamp/w1p 与竞品一致）
- [x] 文件规划已确认（7 个文件，SIMT 简洁模式）
- [x] **DataType 配置覆盖全部 3 组 dtype 组合**（float32, float16, bfloat16）
- [x] **kernel 函数签名与原型 INPUT/OUTPUT 一致**（x→y，ATTR 通过 TilingData 传递）
- [x] **Shape/Dtype 推导与 SE 5.4/5.5 节一致**（y=[N,C,outputSize], y.dtype=x.dtype）