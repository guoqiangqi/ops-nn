# AdaptiveMaxPool2D 设计文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本 | 2026-05-16 | CANNBot |
| v1.1 | 修复 DESIGN-API-2/2b: CopyOut 尾批对齐处理策略（DataCopyPad）+ UB 预算对齐余量说明 | 2026-05-16 | CANNBot |

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
|-----|------|
| 算子名称 | AdaptiveMaxPool2D |
| 算子类别 | 逐输出点窗口规约（Reduction with variable window per output point） |
| 支持数据类型 | float16 / bfloat16 / float32 |
| **目标芯片** | Ascend950DT / Ascend950PR |
| **目标架构** | arch35 (DAV_3510) |
| 编程框架 | 手写 AscendC（RegBase + MemBase 混合） |

**框架选择依据**：本算子属于「逐输出点窗口规约」类型，具有以下特征使得 atvoss 不适用：
- 带索引归约（Max + ArgMax）
- 多输出（output + indices）
- 变窗口大小（每个输出点对应不同尺寸的输入窗口）

### 1.2 算子功能

给定输入特征图和目标输出空间大小 (H_out, W_out)，对每个输出位置计算对应输入窗口内的最大值及其在 H_in x W_in 平面上的展平索引。支持上采样场景（H_out > H_in）。

### 1.3 数学公式

窗口边界计算（PyTorch 标准）：

```
startH = floor(oh * H_in / H_out)
endH   = ceil((oh + 1) * H_in / H_out)
startW = floor(ow * W_in / W_out)
endW   = ceil((ow + 1) * W_in / W_out)
```

输出计算：

```
output[n][c][oh][ow]  = max{ input[n][c][h][w] | startH <= h < endH, startW <= w < endW }
indices[n][c][oh][ow] = h* * W_in + w*
```

其中 (h\*, w\*) 是取得最大值的位置坐标。

### 1.4 需求追溯

| 需求编号 | 需求规格（REQUIREMENTS） | 设计承接位置 |
|---------|----------------------|------------|
| REQ-4.2-input | 输入: (N,C,H_in,W_in) 或 (C,H_in,W_in), fp16/bf16/fp32 | 1.1 支持数据类型 + 3.1 TilingKey + Kernel 模板参数 |
| REQ-4.2-output | output 与 input 同 dtype; indices: int32/int64 | 3.2 TilingData + Kernel 双输出写回 |
| REQ-4.3 | 输入 dtype: fp16, bf16, fp32 | 3.1 TilingKey D_T_X 参数 |
| REQ-4.4-output | 浮点社区精度标准 MERE/MARE | 5.2 精度风险 |
| REQ-4.4-indices | 整数二进制一致 | 3.3 Compute 索引计算 |
| REQ-5 | ACLNN 两段式接口 | 2.4 用户视图 |
| REQ-8.1 | 多最大值时任意索引合法 | 3.3 NaN/多最大值语义 |
| REQ-8.2 | 32 字节对齐; 禁止写死核数 | 3.3 NDDMA 搬运 + Tiling 动态核数 |
| REQ-8.4 | 上采样场景支持 | 3.3 窗口边界计算 + 分支覆盖 |

---

## 2. 架构设计

### 2.1 逻辑视图

**模块职责**：

| 模块 | 职责 | 核心文件 |
|------|------|---------|
| **op_api** | ACLNN 接口层：对外暴露算子调用接口，处理输入校验、类型转换、内存管理 | `aclnn_adaptive_max_pool2d.h/.cpp`, `adaptive_max_pool2d.h/.cpp` |
| **op_host** | Host 侧逻辑：算子定义、Tiling 切分、Shape 推导 | `adaptive_max_pool2d_def.cpp`, `arch35/adaptive_max_pool2d_tiling.cpp` |
| **op_kernel** | Kernel 侧实现：NPU 计算逻辑（RegBase + MemBase 混合） | `adaptive_max_pool2d_arch35.cpp`, `arch35/adaptive_max_pool2d.h`, `arch35/adaptive_max_pool2d_base.h` |
| **op_graph** | 图模式适配，定义算子 IR 原型和类型推导 | `adaptive_max_pool2d_proto.h` |

**模块依赖**：

```
op_api (ACLNN接口层)
 +-- aclnnAdaptiveMaxPool2DGetWorkspaceSize() --> op_host (Tiling)
 +-- aclnnAdaptiveMaxPool2D() --> op_kernel (Kernel执行)
```

### 2.2 开发视图

```
adaptive_max_pool2d/
+-- CMakeLists.txt
+-- README.md
+-- docs/
|   +-- REQUIREMENTS.md
|   +-- DESIGN.md
|   +-- PLAN.md
|   +-- aclnnAdaptiveMaxPool2D.md
+-- examples/
|   +-- test_aclnn_adaptive_max_pool2d.cpp
+-- op_host/
|   +-- adaptive_max_pool2d_def.cpp
|   +-- adaptive_max_pool2d_infershape.cpp
|   +-- arch35/
|       +-- adaptive_max_pool2d_tiling.cpp
+-- op_kernel/
|   +-- adaptive_max_pool2d_arch35.cpp       # Kernel 入口
|   +-- arch35/
|       +-- adaptive_max_pool2d.h            # 子类（ComputeMax + 索引管理）
|       +-- adaptive_max_pool2d_base.h       # 父类（窗口计算、数据搬运、批量搬出）
|       +-- adaptive_max_pool2d_tiling_data.h
|       +-- adaptive_max_pool2d_tiling_key.h
+-- op_api/
|   +-- aclnn_adaptive_max_pool2d.h
|   +-- aclnn_adaptive_max_pool2d.cpp
|   +-- adaptive_max_pool2d.h
|   +-- adaptive_max_pool2d.cpp
+-- op_graph/
|   +-- adaptive_max_pool2d_proto.h
+-- tests/
    +-- ut/
    +-- st/
```

### 2.3 运行视图

**数据流**：

```
GM (input[N,C,H_in,W_in])
  |
  | NDDMA DataCopy (GM -> UB)，逐窗口搬入，紧凑排列
  v
UB (window data, 对齐后连续)
  |
  | RegBase Compute（VF 函数内完成 Max+ArgMax 规约）
  v
UB (output buffer: maxVal + maxIdx 暂存)
  |
  | 累积 1024 个输出点后批量搬出
  v
GM (output[N,C,H_out,W_out] + indices[N,C,H_out,W_out])
```

**执行流程**：

```
aclnnAdaptiveMaxPool2DGetWorkspaceSize()
     |
     +---> op_host: 获取算子定义
     +---> op_host/arch35: 计算 Tiling 参数
     |     - 计算总输出点数 = N * C * H_out * W_out
     |     - 计算最大窗口尺寸 kernelHMax * kernelWMax
     |     - 计算 maxCount（UB 可容纳元素数）
     |     - 分核: blockFactor / blockTail
     |
     v
aclnnAdaptiveMaxPool2D()
     |
     +---> NPU Device 执行
     |     +---> 读取 TilingData
     |     +---> 计算核间偏移 (beginIdx, endIdx)
     |     +---> 逐输出点循环:
     |     |     +---> 解码 (n, c, oh, ow)
     |     |     +---> 计算窗口边界 (startH, endH, startW, endW)
     |     |     +---> 判断切分模式 (NO_SPLIT / SPLIT_H / SPLIT_W)
     |     |     +---> NDDMA CopyIn 窗口数据
     |     |     +---> VF ComputeMax 规约 (Max + ArgMax)
     |     |     +---> 坐标还原 + 写入输出 buffer
     |     +---> 输出 buffer 满或无更多点时 CopyOut
```

### 2.4 用户视图

| 调用方式 | 说明 |
|---------|------|
| **ACLNN 调用** | 通过 `aclnnAdaptiveMaxPool2D` 两段式接口直接调用 |
| **图模式调用** | 通过 GE 图引擎调用 |

---

## 3. 实现方案

### 3.1 模板划分总览

**模板参数定义**：

| 参数 | 类型 | 取值范围 | 说明 |
|-----|------|---------|------|
| D_T_X | DATATYPE | {C_DT_FLOAT16, C_DT_BF16, C_DT_FLOAT} | 输入数据类型 |
| IDX_TYPE | UINT | {0, 1} | 索引类型: 0=int32, 1=int64 |

**TilingKey 定义** (`adaptive_max_pool2d_tiling_key.h`)：

```cpp
ASCENDC_TPL_ARGS_DECL(AdaptiveMaxPool2D,
    ASCENDC_TPL_DATATYPE_DECL(D_T_X, C_DT_FLOAT16, C_DT_BF16, C_DT_FLOAT, ASCENDC_TPL_INPUT(0)),
    ASCENDC_TPL_UINT_DECL(IDX_TYPE, 8, ASCENDC_TPL_UI_LIST, 0, 1)
);
```

**模板划分表**：

| 模板 | 触发条件 | 模板参数 | 适用场景 |
|-----|---------|---------|---------|
| 模板一 | float16 + int32 indices | `D_T_X=half, IDX_TYPE=0` | fp16 输入、int32 索引 |
| 模板二 | float16 + int64 indices | `D_T_X=half, IDX_TYPE=1` | fp16 输入、int64 索引 |
| 模板三 | bfloat16 + int32 indices | `D_T_X=bfloat16_t, IDX_TYPE=0` | bf16 输入、int32 索引 |
| 模板四 | bfloat16 + int64 indices | `D_T_X=bfloat16_t, IDX_TYPE=1` | bf16 输入、int64 索引 |
| 模板五 | float32 + int32 indices | `D_T_X=float, IDX_TYPE=0` | fp32 输入、int32 索引 |
| 模板六 | float32 + int64 indices | `D_T_X=float, IDX_TYPE=1` | fp32 输入、int64 索引 |

### 3.2 TilingData 结构体

**文件位置**：`op_kernel/arch35/adaptive_max_pool2d_tiling_data.h`

```cpp
struct AdaptiveMaxPool2DTilingData {
    // 输入 shape
    uint32_t nDim = 0;       // batch 维度（3D 输入时为 1）
    uint32_t cDim = 0;       // channel 维度
    uint32_t hInDim = 0;     // 输入高度
    uint32_t wInDim = 0;     // 输入宽度

    // 输出 shape
    uint32_t hOutDim = 0;    // 输出高度
    uint32_t wOutDim = 0;    // 输出宽度

    // 多核切分
    uint32_t totalIdx = 0;   // 总输出点数 = N * C * H_out * W_out
    uint32_t blockFactor = 0; // 每核基础点数
    uint32_t blockTail = 0;  // 前 blockTail 核各多 1 点

    // UB 切分
    uint32_t maxCount = 0;   // 单次搬入 UB 可容纳的最大元素数（对齐后）

    // 窗口信息
    uint32_t kernelHMax = 0; // 最大窗口高度
    uint32_t kernelWMax = 0; // 最大窗口宽度
};
```

**设计说明**：

- `totalIdx` = N * C * H_out * W_out，是按 NC*HW 输出点数来度量的总任务量
- `blockFactor` / `blockTail` 用于核间均分
- `maxCount` 是 UB 中输入 buffer 可容纳的最大元素数（已对齐），用于 Kernel 内逐输出点判断切分模式
- 窗口切分路径（NO_SPLIT / SPLIT_H / SPLIT_W）**不**作为 TilingData 字段，而是在 Kernel 内逐输出点根据实际窗口大小与 `maxCount` 比较决定

---

### 3.3 兜底模板：逐输出点窗口规约

本算子当前仅实现兜底模板（覆盖所有场景），不做 shape 特化优化。

#### 3.3.1 Host 侧 Tiling

**文件**: `op_host/arch35/adaptive_max_pool2d_tiling.cpp`

**Tiling 计算流程**：

```
1. 获取平台信息（ubSize, coreNum）
2. 获取输入 shape 和属性（N, C, H_in, W_in, H_out, W_out, indicesDtype）
3. 计算最大窗口尺寸:
   kernelHMax = CalKernelSizeOneDimMax(H_in, H_out)
   kernelWMax = CalKernelSizeOneDimMax(W_in, W_out)
4. 计算总输出点数: totalIdx = N * C * H_out * W_out
5. 分核:
   blockFactor = totalIdx / coreNum
   blockTail   = totalIdx % coreNum
   usedCoreNum = (blockFactor == 0) ? totalIdx : coreNum
6. UB 切分:
   outputBufSize  = 1024 * (sizeof(COMPUTE_T) + sizeof(IDX_T))
   auxiliarySize  = 依据 RegBase 规约所需临时空间
   inputBufSize   = ubSize - outputBufSize - auxiliarySize
   maxCount       = FloorAlign(inputBufSize / sizeof(COMPUTE_T), ubBlockSize)
7. 空 Tensor 检查（totalIdx == 0 时直接返回）
8. 设置 TilingKey + TilingData + BlockDim
```

其中 `COMPUTE_T` 是计算精度类型：
- fp16 / fp32 -> 计算精度为其自身类型
- bf16 -> 计算精度提升为 float

**最大窗口尺寸计算**（Host 侧）：

```cpp
uint64_t CalKernelSizeOneDimMax(uint64_t inSize, uint64_t outSize) {
    if (outSize == 0) return 0;
    if (outSize > 10000) {
        return (inSize + outSize - 1) / outSize + 1;  // 快速近似
    }
    uint64_t kernelSize = 1;
    for (uint64_t i = 0; i < outSize; i++) {
        auto left  = (i * inSize) / outSize;
        auto right = ((i + 1) * inSize + outSize - 1) / outSize;
        kernelSize = std::max(kernelSize, right - left);
    }
    return kernelSize;
}
```

#### 3.3.2 Kernel 侧架构

**父子类分层设计**：

```
AdaptiveMaxPool2DBase<T_X, T_IDX>    (父类)
  |-- 职责: 窗口计算、数据搬运、批量搬出、核间/核内偏移
  |-- 方法: Init(), Process(), CopyIn(), CopyOut(), CalcWindow()
  |
  +-- AdaptiveMaxPool2D<T_X, T_IDX>  (子类)
      |-- 职责: 规约核心（ComputeMax VF 函数）、索引管理
      |-- 方法: Compute(), ComputeMax(), HandleSplitUpdate()
```

**类定义**：

```cpp
// 父类
template <typename T_X, typename T_IDX>
class AdaptiveMaxPool2DBase {
public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR output,
                                GM_ADDR indices, GM_ADDR workspace,
                                const AdaptiveMaxPool2DTilingData* tiling);
    __aicore__ inline void Process();

protected:
    // 窗口边界计算
    __aicore__ inline void CalcWindow(uint32_t oh, uint32_t ow,
                                      uint32_t& startH, uint32_t& endH,
                                      uint32_t& startW, uint32_t& endW);
    // 数据搬入（NDDMA）
    __aicore__ inline void CopyIn(uint32_t n, uint32_t c,
                                   uint32_t startH, uint32_t startW,
                                   uint32_t kH, uint32_t kW);
    // 批量搬出
    __aicore__ inline void CopyOut();
    // 解码输出点索引 -> (n, c, oh, ow)
    __aicore__ inline void DecodeIdx(uint32_t flatIdx, uint32_t& n,
                                      uint32_t& c, uint32_t& oh, uint32_t& ow);

    // GM tensor
    GlobalTensor<T_X> inputGm_;
    GlobalTensor<T_X> outputGm_;
    GlobalTensor<T_IDX> indicesGm_;

    // UB buffer
    TPipe pipe_;
    TBuf<TPosition::VECCALC> inBuf_;   // 输入窗口数据
    TBuf<TPosition::VECCALC> outBuf_;  // 输出暂存（maxVal + maxIdx）

    // Tiling 参数
    const AdaptiveMaxPool2DTilingData* tiling_;
    uint32_t beginIdx_;  // 本核起始输出点
    uint32_t endIdx_;    // 本核结束输出点
    uint32_t outCount_;  // 输出 buffer 已累积的点数
};

// 子类
template <typename T_X, typename T_IDX>
class AdaptiveMaxPool2D : public AdaptiveMaxPool2DBase<T_X, T_IDX> {
public:
    // 单窗口规约（整窗或子切片）
    __aicore__ inline void Compute(uint32_t kH, uint32_t kW,
                                    uint32_t curOffset, bool isFirstSlice);
private:
    // VF 规约函数（ComputeMax）
    // 在 __simd_vf__ 内完成: 对齐填充 -> 逐块Max比较 -> 寄存器内最终规约
    // -> NaN语义处理 -> 索引坐标转换
};
```

#### 3.3.3 Kernel 主体流程

```
Process():
  for idx = beginIdx to endIdx:
    1. DecodeIdx(idx) -> (n, c, oh, ow)
    2. CalcWindow(oh, ow) -> (startH, endH, startW, endW)
    3. kH = endH - startH; kW = endW - startW
    4. alignedHW = CeilAlign(kH * kW, ubBlockSize)

    5. if (alignedHW <= maxCount):
         // NO_SPLIT: 整窗口一次搬入
         curOffset = n*C*H_in*W_in + c*H_in*W_in + startH*W_in + startW
         CopyIn(n, c, startH, startW, kH, kW)
         Compute(kH, kW, curOffset, true)

    6. else if (CeilAlign(kW, ubBlockSize) <= maxCount):
         // SPLIT_H: 沿 H 轴切分
         hPerSlice = maxCount / CeilAlign(kW, ubBlockSize)
         for hOff = 0; hOff < kH; hOff += hPerSlice:
           actualH = min(hPerSlice, kH - hOff)
           curOffset = n*C*H_in*W_in + c*H_in*W_in + (startH+hOff)*W_in + startW
           CopyIn(n, c, startH+hOff, startW, actualH, kW)
           Compute(actualH, kW, curOffset, hOff == 0)

    7. else:
         // SPLIT_W: 沿 H*W 切分（极端大窗口）
         wPerSlice = maxCount
         for h = startH; h < endH; h++:
           for wOff = 0; wOff < kW; wOff += wPerSlice:
             actualW = min(wPerSlice, kW - wOff)
             curOffset = n*C*H_in*W_in + c*H_in*W_in + h*W_in + (startW+wOff)
             CopyIn(n, c, h, startW+wOff, 1, actualW)
             Compute(1, actualW, curOffset, (h==startH && wOff==0))

    8. 将 (maxVal, maxIdx) 写入 outBuf_ 对应位置
    9. outCount_++
   10. if (outCount_ == 1024 || idx == endIdx - 1):
         CopyOut()
         outCount_ = 0
```

#### 3.3.4 核间偏移与核内偏移

**核间偏移**（Init 阶段计算）：

```cpp
uint32_t blockIdx = GetBlockIdx();
if (blockIdx < tiling_->blockTail) {
    beginIdx_ = blockIdx * (tiling_->blockFactor + 1);
    endIdx_   = beginIdx_ + tiling_->blockFactor + 1;
} else {
    beginIdx_ = blockIdx * tiling_->blockFactor + tiling_->blockTail;
    endIdx_   = beginIdx_ + tiling_->blockFactor;
}
```

**核内偏移**（逐输出点解码）：

```cpp
void DecodeIdx(uint32_t flatIdx, uint32_t& n, uint32_t& c,
               uint32_t& oh, uint32_t& ow) {
    uint32_t hwOut = tiling_->hOutDim * tiling_->wOutDim;
    uint32_t ncIdx = flatIdx / hwOut;
    uint32_t hwIdx = flatIdx % hwOut;
    n  = ncIdx / tiling_->cDim;
    c  = ncIdx % tiling_->cDim;
    oh = hwIdx / tiling_->wOutDim;
    ow = hwIdx % tiling_->wOutDim;
}
```

**GM 地址计算**：

```
输入: inputGm_[n * C * H_in * W_in + c * H_in * W_in + h * W_in + w]
输出: outputGm_[flatIdx]  (连续存储)
索引: indicesGm_[flatIdx] (连续存储)
```

#### 3.3.5 数据搬入（NDDMA）

采用 NDDMA 多维搬运（`DataCopy<T, 2>` with `NdDmaParams`），自动处理 W 方向跨行跳读和 32 字节对齐。

**2D 搬运参数配置**：

```cpp
void CopyIn(uint32_t n, uint32_t c,
            uint32_t hStart, uint32_t wStart,
            uint32_t kH, uint32_t kW) {
    NdDmaDci();  // 刷新 NDDMA cache

    NdDmaLoopInfo<2> loopInfo;
    // 维度 0 (W 方向): 连续搬 kW 个元素
    loopInfo.loopSize[0]      = kW;
    loopInfo.loopSrcStride[0] = 1;   // 源连续
    loopInfo.loopDstStride[0] = 1;   // 目的连续

    // 维度 1 (H 方向): 搬 kH 行，源跳 W_in，目的紧凑排列
    loopInfo.loopSize[1]      = kH;
    loopInfo.loopSrcStride[1] = tiling_->wInDim;   // 源行间距 = W_in
    loopInfo.loopDstStride[1] = kW;                 // 目的紧凑

    NdDmaParams<T_X, 2> params{loopInfo};

    uint64_t srcOffset = (uint64_t)n * tiling_->cDim * tiling_->hInDim * tiling_->wInDim
                       + (uint64_t)c * tiling_->hInDim * tiling_->wInDim
                       + (uint64_t)hStart * tiling_->wInDim
                       + wStart;

    LocalTensor<T_X> inLocal = inBuf_.Get<T_X>();
    DataCopy<T_X, 2>(inLocal, inputGm_[srcOffset], params);
}
```

**NDDMA 优势**：
- 自动处理 32 字节对齐（无需 DataCopyPad）
- 自动处理多行跳读
- UB 内紧凑排列，无间隙

#### 3.3.6 RegBase 规约设计（ComputeMax VF 函数）

**计算精度策略**：

| 输入 dtype | 计算精度 | 索引比较精度 | 说明 |
|-----------|---------|------------|------|
| float16 (half) | float16 | int16 | 直接计算；索引位宽必须与数值位宽一致 |
| bfloat16 | float32 | int32 | 加载时 DIST_UNPACK + Cast 提升为 float，写回时 Cast 回 bf16 |
| float32 | float32 | int32 | 直接计算 |

**fp16 特殊约束**：half reduce 使用 int16 做内部索引，必须限制搬入单个窗口数据量 <= 32640 元素。Host 侧 Tiling 需确保 `maxCount` 不超过此限制。

**六步规约流程**（在 `__simd_vf__` ComputeMax 函数内）：

**Step 1 - 对齐填充**：

```
有效数据量 = kH * kW
对齐数据量 = CeilAlign(kH * kW, VL)  // VL = 向量长度
填充值 = -inf（Max 的单位元）
```

使用 `Duplicate` 将填充区域设为 -inf。

**Step 2 - 寄存器初始化**：

```
maxValReg = Duplicate(-inf)     // 结果寄存器初始化为 -inf
maxIdxReg = Arange(0,1,...,VL-1) // 索引计数器递增序列
counterReg = Arange(0,1,...,VL-1) // 位置基准
```

**Step 3 - 逐块 Max 规约**（循环处理每个 repeat）：

```
for each repeat block:
  1. LoadAlign(curDataReg, ubAddr + offset)
  2. Compare<NE>(nanMask, curDataReg, curDataReg)     // NaN 检测
  3. Compare<GT>(gtMask, curDataReg, maxValReg)        // 大于比较
  4. Xor(updateMask, nanMask, gtMask)                  // 掩码修正
  5. Select(maxValReg, curDataReg, maxValReg, updateMask)  // 条件更新值
  6. Select(maxIdxReg, counterReg, maxIdxReg, updateMask)  // 条件更新索引
  7. Adds(counterReg, counterReg, VL)                  // 计数器递增
```

**NaN 掩码修正真值表**：

| NaN掩码 | GT掩码 | Xor结果 | 含义 |
|---------|--------|---------|------|
| 1 | 0 | 1 | 当前是 NaN，需更新 |
| 0 | 1 | 1 | 当前更大，需更新 |
| 0 | 0 | 0 | 不更新 |
| 1 | 1 | 0 | 两者都是 NaN，不更新（保留历史 NaN 位置） |

**Step 4 - 寄存器内最终规约**（三阶段，兼容 PyTorch NaN 语义）：

```
阶段 A (NaN 索引定位):
  nanMask = Compare<NE>(maxValReg, maxValReg)
  nanIdxReg = Select(maxIdxReg, -1, nanMask)  // NaN 位取实际索引，非 NaN 取 -1
  nanBestIdx = Reduce<MAX>(nanIdxReg)          // 最后一个 NaN 位置

阶段 B (正常最大值定位):
  normalValReg = Select(maxValReg, -inf, Not(nanMask))  // 过滤 NaN
  normalMax = Reduce<MAX>(normalValReg)
  Duplicate(normalMaxBrc, normalMax)
  eqMask = Compare<EQ>(maxValReg, normalMaxBrc)
  eqIdxReg = Select(maxIdxReg, INT_MAX, eqMask)
  normalBestIdx = Reduce<MIN>(eqIdxReg)       // 第一个最大值位置

阶段 C (优先级合并):
  if (nanBestIdx != -1):
    finalIdx = nanBestIdx       // NaN 优先
    finalVal = Reduce<MAX>(maxValReg)  // NaN 自然传播
  else if (normalMax == -inf):
    finalIdx = 0                // 全 -inf 回落
    finalVal = -inf
  else:
    finalIdx = normalBestIdx
    finalVal = normalMax
```

**Step 5 - 索引坐标转换**：

`flatIndex` 是 UB 内紧凑排列的平坦索引。根据搬入模式还原为 GM 坐标：

```
// NO_SPLIT 和 SPLIT_H 场景: UB 内按 [H0-W, H1-W, ...] 紧凑排列
hOffset = flatIndex / kW
wOffset = flatIndex % kW
realIndex = (startH + hOffset) * W_in + (startW + wOffset)

// SPLIT_W 场景: 单行搬入
realIndex = curH * W_in + (startW + wOff + flatIndex)
```

**切分模式下的历史结果比较更新**：

```
if (isFirstSlice):
  outBuf[outCount].maxVal = currentMax
  outBuf[outCount].maxIdx = currentIdx
else:
  if (currentMax > outBuf[outCount].maxVal ||
      isnan(currentMax)):   // NaN 覆盖非 NaN
    outBuf[outCount].maxVal = currentMax
    outBuf[outCount].maxIdx = currentIdx
```

**Step 6 - 结果写回**：将 `(maxVal, maxIdx)` 写入 outBuf 中对应位置。

#### 3.3.7 批量搬出（CopyOut）

输出 buffer 采用批量搬出策略：累积 1024 个输出点后统一搬出，减少 MTE3 调用次数。

```
outBuf 布局 (1024 个输出点):
  [maxVal_0, maxVal_1, ..., maxVal_1023 | maxIdx_0, maxIdx_1, ..., maxIdx_1023]
   ^-- output 区域 (sizeof(T_X)*1024) --^  ^-- indices 区域 (sizeof(T_IDX)*1024) --^
```

CopyOut 时分两次搬出：
1. output 数据: 搬出 `outCount_` 个 `T_X` 元素
2. indices 数据: 搬出 `outCount_` 个 `T_IDX` 元素

**[修订 v1.1] 尾批对齐处理策略（修复 DESIGN-API-2）**：

基础 `DataCopy(GM, UB, count)` 要求 `count * sizeof(T)` 必须 32 字节对齐，否则搬运量向下取整截断。当 `outCount_` 为满批（1024）时天然满足对齐（1024 是所有对齐因子的倍数）；但尾批（最后一批不满 1024 个输出点）可能不满足对齐条件。

各 dtype 对齐因子：

| 数据类型 | sizeof(T) | 对齐元素数 (32/sizeof(T)) | 说明 |
|---------|-----------|-------------------------|------|
| float16 | 2B | 16 | outCount_ 需为 16 的倍数 |
| bfloat16 | 2B | 16 | outCount_ 需为 16 的倍数 |
| float32 | 4B | 8 | outCount_ 需为 8 的倍数 |
| int32 | 4B | 8 | outCount_ 需为 8 的倍数 |
| int64 | 8B | 4 | outCount_ 需为 4 的倍数 |

**采用方案**：尾批使用 `DataCopyPad` 替代基础 `DataCopy`，非尾批（满 1024）继续使用 `DataCopy`。

```cpp
void CopyOut() {
    constexpr uint32_t BATCH_SIZE = 1024;
    constexpr uint32_t ALIGN_FACTOR_X = 32 / sizeof(T_X);
    constexpr uint32_t ALIGN_FACTOR_IDX = 32 / sizeof(T_IDX);

    LocalTensor<T_X> outValLocal = outBuf_.Get<T_X>();
    LocalTensor<T_IDX> outIdxLocal = outValLocal.ReinterpretCast<T_IDX>()
                                     [BATCH_SIZE * sizeof(T_X) / sizeof(T_IDX)];

    uint32_t gmOffset = /* 已搬出的累计点数 */;

    bool valAligned = (outCount_ % ALIGN_FACTOR_X == 0);
    bool idxAligned = (outCount_ % ALIGN_FACTOR_IDX == 0);

    // output 数据搬出
    if (valAligned) {
        DataCopy(outputGm_[gmOffset], outValLocal, outCount_);
    } else {
        DataCopyParams valParams{1, static_cast<uint32_t>(outCount_ * sizeof(T_X)), 0, 0};
        DataCopyPad(outputGm_[gmOffset], outValLocal, valParams);
    }

    // indices 数据搬出
    if (idxAligned) {
        DataCopy(indicesGm_[gmOffset], outIdxLocal, outCount_);
    } else {
        DataCopyParams idxParams{1, static_cast<uint32_t>(outCount_ * sizeof(T_IDX)), 0, 0};
        DataCopyPad(indicesGm_[gmOffset], outIdxLocal, idxParams);
    }
}
```

**方案优势**：
- `DataCopyPad` 在 UB->GM 方向自动处理非对齐，搬出时丢弃 dummy 字节，仅写入有效数据到 GM
- 满批走 `DataCopy` 保持最优性能，仅尾批走 `DataCopyPad` 兼容非对齐
- 无需在 outBuf 中预留额外对齐余量，不增加 UB 开销

#### 3.3.8 分支场景覆盖

| 条件 | 切分模式 | 含义 | Compute 调用次数 |
|------|---------|------|----------------|
| CeilAlign(kH*kW) <= maxCount | NO_SPLIT | 整窗口一次搬入 | 1 次 |
| CeilAlign(kW) <= maxCount | SPLIT_H | 沿 H 轴切分 | ceil(kH / hPerSlice) 次 |
| 其他 | SPLIT_W | 沿 H*W 切分 | kH * ceil(kW / wPerSlice) 次 |

**逐输出点判断**：由于自适应池化中每个输出点的窗口大小不同，切分模式在 Kernel 内逐输出点根据实际窗口大小与 maxCount 比较决定。同一 Kernel 执行中不同输出点可能走不同切分路径。

#### 3.3.9 API 映射

| 计算步骤 | Ascend C API | 平台验证 | 约束说明 |
|---------|-------------|---------|---------|
| NDDMA 搬入 | `DataCopy<T, 2>(LocalTensor, GlobalTensor, NdDmaParams<T,2>)` | DAV_3510 | NDDMA cache 需先调 NdDmaDci(); srcStride 范围 [0, 2^40) |
| NDDMA cache 刷新 | `NdDmaDci()` | DAV_3510 | 每次 DataCopy 前必须调用 |
| 数据搬出 | `DataCopy(GlobalTensor, LocalTensor, count)` | DAV_3510 | Level 2 基础搬运；满批搬出（count*sizeof(T) 32B 对齐） |
| 数据搬出(尾批) | `DataCopyPad(GlobalTensor, LocalTensor, DataCopyParams)` | DAV_3510 | [修订 v1.1] 尾批非对齐搬出，自动处理对齐 |
| 对齐加载 | `Reg::LoadAlign<T, DIST_NORM>(RegTensor, ubAddr)` | DAV_3510 | RegBase；对齐到向量宽度 |
| 对齐存储 | `Reg::StoreAlign<T, DIST_NORM>(ubAddr, RegTensor, mask)` | DAV_3510 | RegBase |
| bf16 解包加载 | `Reg::LoadAlign<bfloat16_t, DIST_UNPACK_B16>(RegTensor<float>, ubAddr)` | DAV_3510 | bf16 -> float 解包 |
| 向量比较 | `Reg::Compare<T, CMPMODE>(MaskReg, RegTensor, RegTensor, mask)` | DAV_3510 | NE(NaN检测), GT(大于比较), EQ(等值比较) |
| 向量选择 | `Reg::Select<T>(RegTensor, RegTensor, RegTensor, MaskReg)` | DAV_3510 | 条件更新 |
| 掩码异或 | `Reg::Xor(MaskReg, MaskReg, MaskReg, mask)` | DAV_3510 | NaN/GT 掩码合并 |
| 标量广播 | `Reg::Duplicate<T>(RegTensor, scalar)` | DAV_3510 | 填充 -inf、广播标量 |
| 索引生成 | `Reg::Arange<T, INCREASE_ORDER>(RegTensor, 0)` | DAV_3510 | 生成 0,1,2,...,VL-1 |
| 标量加 | `Reg::Adds<T>(RegTensor, RegTensor, scalar, mask)` | DAV_3510 | 计数器递增 |
| 归约 | `Reg::Reduce<MAX/MIN, T>(scalar, RegTensor, mask)` | DAV_3510 | 寄存器内最终规约 |
| 掩码创建 | `Reg::CreateMask<T, ALL>()` / `Reg::UpdateMask<T>(count)` | DAV_3510 | 全掩码 / 尾部掩码 |
| 内存屏障 | `Reg::LocalMemBar<VEC_STORE, VEC_LOAD>()` | DAV_3510 | Store-Load 排序 |
| Cast | `Reg::Cast<float, bfloat16_t, trait>(dstReg, srcReg, mask)` | DAV_3510 | bf16->float / float->bf16 |
| 掩码取反 | `Reg::Not(MaskReg, MaskReg, mask)` | DAV_3510 | 非 NaN 掩码 |

#### 3.3.10 API 验证记录

| API 名称 | 官方文档路径 | 验证状态 | 备注 |
|---------|-------------|---------|------|
| DataCopy (NDDMA, dim=2) | `docs/api/SIMD-API/基础API/Memory数据搬运/DataCopy/多维数据搬运（ISASI）.md` | 已验证 | 仅 Ascend 950PR/950DT 支持; loopSrcStride 范围 [0, 2^40) |
| NdDmaDci | 同上文档内说明 | 已验证 | 多核场景必须在 DataCopy 前调用 |
| DataCopy (Level 2) | `docs/api/SIMD-API/基础API/Memory数据搬运/DataCopy/基础数据搬运.md` | 已验证 | 通用 GM<->UB 搬运；count*sizeof(T) 需 32B 对齐，非对齐向下取整截断 |
| DataCopyPad (UB->GM) | `docs/api/SIMD-API/基础API/Memory数据搬运/DataCopyPad/` | 已验证 | [修订 v1.1] UB->GM 方向自动处理非对齐，搬出时丢弃 dummy 字节；参数: blockCount=1, blockLen=outCount_*sizeof(T) |
| Reg::LoadAlign | RegBase 参考: `ascendc-adaptive-pool-template/references/ascendc/regbase/03-load-store.md` | 已验证 | 支持 DIST_NORM / DIST_UNPACK_B16 等分布模式 |
| Reg::StoreAlign | 同上 | 已验证 | 需 MaskReg 谓词化 |
| Reg::Compare | RegBase 参考: `ascendc-adaptive-pool-template/references/ascendc/regbase/06-reduce-compare-convert.md` | 已验证 | CMPMODE: EQ/NE/GT/GE/LT/LE |
| Reg::Select | 同上 | 已验证 | mask==1 选 src0，否则选 src1 |
| Reg::Reduce | 同上 | 已验证 | ReduceType: SUM/MAX/MIN |
| Reg::Arange | 同上 | 已验证 | IndexOrder: INCREASE_ORDER |
| Reg::Duplicate | 同上 | 已验证 | 标量广播到所有 lane |
| Reg::Cast | 同上 | 已验证 | CastTrait 控制布局和饱和模式 |
| Reg::Xor (MaskReg) | RegBase 参考: `ascendc-adaptive-pool-template/references/ascendc/regbase/05-mask-operations.md` | 已验证 | 掩码逻辑异或 |
| Reg::Not (MaskReg) | 同上 | 已验证 | 掩码取反 |
| Reg::UpdateMask | 同上 | 已验证 | 根据剩余元素数生成尾部掩码 |
| Reg::CreateMask | 同上 | 已验证 | MaskPattern::ALL 全掩码 |
| Reg::LocalMemBar | RegBase 参考: `ascendc-adaptive-pool-template/references/ascendc/regbase/03-load-store.md` | 已验证 | VEC_STORE -> VEC_LOAD 排序 |
| Reg::Adds | RegBase 参考: `ascendc-adaptive-pool-template/references/ascendc/regbase/04-vector-computation.md` | 已验证 | 向量-标量加法 |

**验证检查清单**：
- [x] 已确认所有 NDDMA API 在 DAV_3510 上可用（仅 Ascend950 支持）
- [x] 已确认 RegBase API 在 DAV_3510 上可用（`__NPU_ARCH__ == 3510`）
- [x] 已确认 API 支持所需的数据类型（half, bfloat16_t, float, int32_t, int64_t）
- [x] 已确认 NDDMA 参数范围约束（loopSrcStride < 2^40, loopDstStride < 2^20）
- [x] 如 bf16 需要 DIST_UNPACK 加载 + Cast 提升精度
- [x] [修订 v1.1] 已确认 DataCopyPad(UB->GM) 自动处理非对齐搬出，尾批场景适用
- [x] [修订 v1.1] 已确认 DataCopy(Level 2) 的 32B 对齐约束，满批场景天然满足

#### 3.3.11 内存管理

**UB Buffer 规划**：

| Buffer 名称 | 用途 | 大小计算 | 说明 |
|------------|------|---------|------|
| inBuf_ | 输入窗口数据 | maxCount * sizeof(T_X) | 搬入一个窗口（或窗口子切片）的数据 |
| outBuf_ (maxVal 区) | 输出值暂存 | 1024 * sizeof(T_X) | 批量搬出前累积的输出最大值 |
| outBuf_ (maxIdx 区) | 索引暂存 | 1024 * sizeof(T_IDX) | 批量搬出前累积的输出索引 |

**RegBase 计算不占额外 UB**：所有中间结果保留在寄存器中（RegTensor），不需要额外的 UB tmpBuf。

#### 3.3.12 UB 容量验证

| 平台 | 总 UB | 可用 | 验证 |
|------|-------|------|------|
| DAV_3510 (Ascend950) | 248 KB | 248 KB | 见下 |

**以 float32 + int64 场景为例（最大 UB 占用）**：

```
outBuf maxVal: 1024 * 4B (float32)          =   4 KB
outBuf maxIdx: 1024 * 8B (int64)            =   8 KB
inBuf:         剩余空间 = 248 - 4 - 8       = 236 KB
maxCount = floor(236KB / 4B) = 60416 个 float32 元素
```

**以 float16 + int32 场景为例**：

```
outBuf maxVal: 1024 * 2B (float16)          =   2 KB
outBuf maxIdx: 1024 * 4B (int32)            =   4 KB
inBuf:         剩余空间 = 248 - 2 - 4       = 242 KB
maxCount = floor(242KB / 2B) = 124928 个 half 元素
注意: fp16 还受 int16 索引限制 maxCount <= 32640
实际 maxCount = min(124928, 32640) = 32640
```

**以 bfloat16 + int64 场景为例（bf16 计算提升为 float）**：

```
outBuf maxVal: 1024 * 2B (bfloat16 存储)    =   2 KB
outBuf maxIdx: 1024 * 8B (int64)            =   8 KB
inBuf:         剩余空间 = 248 - 2 - 8       = 238 KB
maxCount = floor(238KB / 2B) = 122880 个 bfloat16 元素
```

所有场景下 `sum(buffers) <= 248 KB`，验证通过。

**[修订 v1.1] 尾批对齐余量说明（修复 DESIGN-API-2b）**：

采用 `DataCopyPad` 方案（见 3.3.7 修订）后，尾批搬出无需对 outBuf 做向上对齐填充，`DataCopyPad` 内部自动处理非对齐字节。因此 outBuf 大小仍为 `1024 * (sizeof(T_X) + sizeof(T_IDX))`，**无需预留额外对齐余量**，上述 UB 预算表不变。

补充验证：满批场景（outCount_ = 1024）下各 dtype 均天然 32 字节对齐：
- fp16: 1024 * 2B = 2048B，2048 / 32 = 64，对齐
- bf16: 1024 * 2B = 2048B，对齐
- fp32: 1024 * 4B = 4096B，4096 / 32 = 128，对齐
- int32: 1024 * 4B = 4096B，对齐
- int64: 1024 * 8B = 8192B，8192 / 32 = 256，对齐

因此仅尾批需走 `DataCopyPad` 路径，满批走 `DataCopy` 路径性能无损。

---

## 4. 性能优化

### 4.1 并行策略

**多核切分**：按 N\*C\*H_out\*W_out 总输出点数均分到所有可用 AI Core。
- 使用 `GetBlockDim()` 动态获取核数，禁止写死
- 前 blockTail 核各多处理 1 个输出点
- 当输出点数不足核数时缩减使用核数：`usedCoreNum = min(totalIdx, coreNum)`

**核内并行**：RegBase VF 函数内 SIMD 向量化，每个 repeat 处理一个向量长度的数据。

### 4.2 流水线设计

**当前方案（兜底模板）**：单缓冲逐点处理。
- 每个输出点: CopyIn -> Compute -> 写入 outBuf -> (满 1024 个后) CopyOut
- 批量搬出减少 MTE3 调用次数

**后续优化方向**（迭代二/三）：
- 双缓冲流水：CopyIn 和 Compute 重叠执行
- 窗口预取：提前搬入下一个窗口的数据

### 4.3 RegBase VF 融合优化

- 整个 Max + ArgMax 规约在 `__simd_vf__` 函数内完成
- 中间结果（比较结果、掩码、更新后的最大值）全部保持在寄存器中
- 仅在最终写回 outBuf 时才 Store 到 UB
- 消除大量 UB 读写，显著提升计算密度

---

## 5. 风险评估

### 5.1 API 风险

| 风险 | 影响 | 缓解措施 |
|------|------|---------|
| NDDMA 仅 DAV_3510 支持 | 不影响（目标芯片就是 DAV_3510） | 仅生成 arch35 代码 |
| NDDMA cache 一致性 | 多核读写同一 GM 地址可能数据错误 | 每次 CopyIn 前调用 NdDmaDci() |
| RegBase Compare NaN 语义 | NaN 参与比较结果可能不符合预期 | 采用 NE 自比较检测 NaN + Xor 掩码修正 |

### 5.2 精度风险

| 风险 | 影响 | 缓解措施 |
|------|------|---------|
| Max 操作本身是精确比较 | 无精度损失 | output 精度风险极低 |
| bf16 提升 float 计算 | 比较在 float 精度下完成，无损 | bf16 加载时自动提升精度 |
| indices 精确性 | 多最大值时索引不唯一 | 需求允许返回任意最大值位置；ST 中特殊处理 |
| fp16 索引 int16 溢出 | 搬入元素数 > 32767 时溢出 | Host 侧限制 maxCount <= 32640 |

### 5.3 应对措施

1. **NaN 处理**：严格按 PyTorch 语义实现三阶段规约（NaN 优先，取最后 NaN 位置）
2. **上采样边界**：Host 侧 CalcWindow 使用 floor/ceil 公式保证 endH > startH, endW > startW
3. **大 shape indices 溢出**：根据 indicesDtype 属性选择 int32 或 int64
4. **fp16 索引限制**：Host 侧 Tiling 强制 maxCount <= 32640

---

## 6. 交付件清单

| 类别 | 文件 | 说明 |
|------|------|------|
| 算子定义 | `op_host/adaptive_max_pool2d_def.cpp` | OpDef 注册 |
| Shape 推导 | `op_host/adaptive_max_pool2d_infershape.cpp` | InferShape |
| Tiling | `op_host/arch35/adaptive_max_pool2d_tiling.cpp` | Host 侧 Tiling |
| TilingData | `op_kernel/arch35/adaptive_max_pool2d_tiling_data.h` | Tiling 数据结构 |
| TilingKey | `op_kernel/arch35/adaptive_max_pool2d_tiling_key.h` | 模板参数定义 |
| Kernel 入口 | `op_kernel/adaptive_max_pool2d_arch35.cpp` | 模板实例化入口 |
| Kernel 子类 | `op_kernel/arch35/adaptive_max_pool2d.h` | ComputeMax 实现 |
| Kernel 父类 | `op_kernel/arch35/adaptive_max_pool2d_base.h` | 通用搬运/调度 |
| L0 API | `op_api/adaptive_max_pool2d.h/.cpp` | 内部实现接口 |
| L2 API | `op_api/aclnn_adaptive_max_pool2d.h/.cpp` | 对外 ACLNN 接口 |
| 图模式 | `op_graph/adaptive_max_pool2d_proto.h` | GE IR 原型 |
| 调用示例 | `examples/test_aclnn_adaptive_max_pool2d.cpp` | ACLNN 调用示例 |
| UT 测试 | `tests/ut/` | 单元测试 |
| ST 测试 | `tests/st/` | 系统测试 |
| 构建配置 | `CMakeLists.txt` | CMake 配置 |

---

## 7. 迭代规划

| 迭代 | 目标 | 代码开发 | UT开发 | ST用例 |
|------|------|---------|--------|-------|
| 迭代一 | 骨架搭建 + 穿刺验证 | 单 TilingKey (fp16+int32) + 完整搬运/规约流程 + NO_SPLIT 路径 | Tiling UT + Kernel 基础路径 | L0 标准用例（基础 shape + fp16） |
| 迭代二 | 策略完善 | 三种切分路径 (NO_SPLIT/SPLIT_H/SPLIT_W) + NaN 处理 + 批量搬出 | 切分路径覆盖 + NaN 边界 | 多 shape 用例（含上采样 + 大窗口） |
| 迭代三 | 规格完整 | 全 dtype (fp16/bf16/fp32) + 全 indices dtype (int32/int64) + 3D 输入 + 边界处理 | 全覆盖用例 | 全 dtype + 边界 + 3D 输入 + 空 tensor |
