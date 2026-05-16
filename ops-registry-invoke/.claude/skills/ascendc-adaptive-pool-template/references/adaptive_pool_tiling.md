# 自适应池化类算子 - Tiling 详细设计

> **适用场景**: 滑动窗口 Shape 需要通过输入和输出计算得到
> **适用架构**：arch35（DAV_3510 / A5 / Ascend950）
---

## 核心思想
将 **每个输出点视为独立任务**，均分到多核；每个核逐点处理：计算输入窗口 → 装入 UB → 规约求 max/min/sum/avg → 写回输出。窗口超出 UB 容量时沿 D（如有）/H/W 维切分，跨块追踪全局最值。

以滑动窗口是3维为例：
```
output[nc, do, ho, wo] = reduce( input[nc, startD..endD, startH..endH, startW..endW] )
```

**维度特殊约定**：如果窗口是2维时，D轴不特例为1，而是直接省略

## 函数定义规范
**原则 1**：单一职责，若一个方法承担了多种职责，应将部分职责剥离
**原则 2**：独立单元测试，被提取的函数应该可编写专用的单元测试

## 自适应窗口计算
- **窗口个数**：也称总输出点数，等于输出shape的乘积，用于计算实际每个核处理多少个窗口（默认使用满核）。
- **最大窗口尺寸**：host 侧计算所有窗口的start和end索引位置，找到最大的窗口大小，用于准入判断和 UB Buffer 规划
以AdaptiveMaxPool3D为例，计算最大窗口尺寸：
```cpp
// 每个窗口各维度索引位置计算
startD = floor(d * Di / Do);       endD = ceil((d+1) * Di / Do);
startH = floor(h * Hi / Ho);       endH = ceil((h+1) * Hi / Ho);
startW = floor(w * Wi / Wo);       endW = ceil((w+1) * Wi / Wo);

// 最大窗口尺寸计算
uint64_t CalKernelSizeOneDimMax(uint64_t inSize, uint64_t outSize) {
    if (outSize > 10000) {
        return (inSize + outSize - 1) / outSize + 1;  // 快速近似
    }
    uint64_t kernelSize = 1;
    for (uint64_t i = 0; i < outSize; i++) {
        auto left  = (i * inSize) / outSize;
        auto right = ((i + 1) * inSize + outSize - 1) / outSize;
        kernelSize = max(kernelSize, right - left);
    }
    return kernelSize;
}

kernelDMax = CalKernelSizeOneDimMax(dIn, dOut);
kernelHMax = CalKernelSizeOneDimMax(hIn, hOut);
kernelWMax = CalKernelSizeOneDimMax(wIn, wOut);
kernelMaxDHW = kernelDMax * kernelHMax * kernelWMax;
```

## TilingData & TilingKey
- 使用标准 CPP 语法定义 Tiling 结构体
- 禁止使用过时的 Tiling 注册方式：REGISTER_TILING_DATA_CLASS
- 如果是运行时需要计算得到的数据，禁止当作Tiling Key参数使用

## Tiling切分
### 步骤 1：计算总输出点数
### 步骤 2：分核
```cpp
blockFactor = totalIdx / coreNum;     // 每核基础点数
blockTail   = totalIdx % coreNum;     // 前 blockTail 核各多 1 点
```

**Kernel 侧分配**：
```cpp
if (GetBlockIdx() < blockTail) {
    beginIdx = GetBlockIdx() * (blockFactor + 1);
    endIdx   = beginIdx + blockFactor + 1;
} else {
    beginIdx = GetBlockIdx() * blockFactor + blockTail;
    endIdx   = beginIdx + blockFactor;
}
```

**核数不够分时缩减**：`coreNums = (blockFactor == 0) ? totalIdx : coreNum;`

## 步骤 3：分UB
- 单次搬出buffer大小：每个输出按照1024个元素计算。
- 单次搬入buffer大小：总 UB - 输出 buffer 预留 - 辅助 buffer 预留

|场景|处理方式|
|----|----|
|最大窗口大小 <= 单次搬入buffer| 单个窗口搬入到 UB 内计算最大值，并放到输出Buffer。当输出Buffer累计计算1024个数或者无可计算窗口后，统一搬出 |
|最大窗口大小 > 单次搬入buffer| 按照窗口从高到低维度尝试切分循环次数，分批计算最大值，直到整个窗口全部计算完毕后，更新到输出Buffer。输出Buffer累计计算1024个数或者无可计算窗口后，统一搬出 |

**fp16 特殊约束**：half reduce 使用 int16 做内部索引，必须限制 `搬入单个窗口数据量 <= 32640`