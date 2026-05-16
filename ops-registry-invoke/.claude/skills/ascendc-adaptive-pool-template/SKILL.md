---
name: ascendc-adaptive-pool-template
description: Use this skill when implementing an Ascend C arch35 (DAV_3510) operator that maps every output point to a dynamically-sized input window and needs a reduction (max / min / sum / argmax / topk) plus an optional index output. Triggers include adaptive/fixed pooling, region-wise softmax/normalization, ROI reduce, scatter-reduce style operators. Skip for: elementwise / point-wise ops; not arch35 targets.
---

# 自适应池化算子 · Ascend C 算子开发 skill

## 何时调用

满足以下**全部**条件再用本 skill：

1. 算子语义可以描述为：`output[i] = reduce(window(input, i))`，其中 `window(input, i)` 是动态尺寸的 ND 子区域。
2. 目标硬件支持 arch35 regbase：`__VEC_SCOPE__` / `MicroAPI::*` / `MultiCopyParams<DIM3>` / NDDMA / SIMT 协同。
3. 单窗口元素数典型规模 ≥ 128，或可能 > UB（需要 split-D/H/W）。
4. dtype 包含 fp32 / fp16 / bf16 中至少一个；indices（如有）为 int32 或 int64。

不要用：

- 全 elementwise / broadcast 类算子（用 ND broadcast 模板）
- 目标平台非arch35 / DAV_3510

## 输入

调用者需要提供（如果有缺失，向用户确认后再开始）：

- 算子名（驼峰，如 `AdaptiveMaxPool3d`）与命名空间
- 输入 / 输出张量布局（默认 NCDHW；其他布局需说明）
- reduce 类型（max / min / sum / argmax / topk）
- 窗口计算规则（自适应公式 / 固定 kernel-stride-pad / 自定义）
- 是否输出 index、index dtype（int32 / int64）
- 支持的数据类型（fp32 / fp16 / bf16 哪些必须支持）

**AscendC 算子开发的核心编程知识**：按照实际需要阅读 references/ascendc 路径下的文档。

## 算子分类体系

| 类别 | 特征 | 典型算子 | 设计指南 |
|------|------|---------|---------|
| **自适应池化** | 窗口大小由输入和输出动态决定 | AdaptiveMaxPool3D、AdaptiveAvgPool3D | ✅ [Tiling 设计](references/adaptive_pool_tiling.md)、✅ [Kernel 设计](references/adaptive_pool_kernel.md)（⚠️ 必须先读）|
| 非自适应池化 | 窗口大小由属性决定 | MaxPool、AvgPool | 📋 规划中 |

## 设计要素
### Tiling 设计
#### 1. 多核切分策略

**核心问题**：任务如何分配给多个 AI Core？

**设计要点**：
- 负载均衡：每个核处理的窗口数量尽量相等
- 数据局部性：相邻数据尽量分配给同一核
- 粒度适中：tile 不能太小（调度开销大），不能太大（并行度低）

**输出**：
- [ ] 总任务切分方式（按哪个维度切）
- [ ] 使用的 AI Core 数量
- [ ] 每个 AI Core 处理的任务量
- [ ] 每个 AI Core 输入数据的划分

#### 2. UB 切分策略

**核心问题**：单次能处理多少数据？

**设计要点**：
- UB 容量限制（DAV_3510: 248KB）
- 单次处理数据量
- 是否需要分 chunk 处理

**输出**：
- [ ] 单次处理的数据量（maxCount 计算公式）
- [ ] 切分路径判断必须在 Kernel 内**逐输出点**根据实际窗口大小与 maxCount 比较决定，禁止作为全局 TilingData 字段
- [ ] 是否需要分 chunk
- [ ] chunk 大小计算公式

**不要从参考实现中引入未在输出清单中列出的字段（如 batchCount、全局 splitMode）。**

#### 3. Buffer 规划

**核心问题**：需要哪些 UB buffer？各多大？

**内存层级说明**：

```
GM ──(DataCopy)──→ UB ──(LoadAlign)──→ VF Reg ──(Compute)──→ VF Reg ──(StoreAlign)──→ UB ──(DataCopy)──→ GM
                   ↑                     ↑ 寄存器, 不占 UB
                   占 UB 空间
```

**设计要点**：
- 输入 buffer（inQueue）
- 输出 buffer（outQueue）
- 中间计算 buffer（tmpBuf, workBuf 等）
- Double Buffer 优化

**输出**：
- [ ] Buffer 列表及用途
- [ ] 各 Buffer 大小计算公式
- [ ] 总 UB 使用量
- [ ] 各 Buffer间数据流图
- [ ] 以满核场景为例，画出正常核和尾核数据搬运和处理示意图

#### 4. 分支场景覆盖

**核心问题**：需要处理哪些不同场景？
当前仅实现兜底模板，不考虑其他因素。

### Kernel 设计
#### 1. Kernel 主干流程
**核心问题**：Kernel 内数据处理流程如何规划？

**设计要点**：
- 明确功能函数封装和主体执行流程

**输出**：
- [ ] UML 类图、类定义和函数接口定义
- [ ] Kernel 主体功能流程图

#### 2. 核间偏移和核内偏移
**核心问题**：每个核处理输入和输出数据的偏移？

**设计要点**：
- 明确每个核在 GM 上输入和输出数据的偏移
- 明确每个核在两次 UB 循环处理间的数据偏移

**输出**：
- [ ] 核间偏移计算公式（输入和输出点在 GM 上的分配）
- [ ] 核内偏移计算公式：每轮输入和输出点的 **GM 地址** 偏移计算方式

#### 3. RegBase 数据流
**核心问题**： 每个核在 UB <-> 寄存器间数据如何流转？

**设计要点**：
- 明确每个 RegBase 运算函数流程

**输出**：
- [ ] 每个 RegBase 运算函数流程图

#### 4. Kernel API 分析
**核心问题**：需要使用哪些 Ascendc API ？

**设计要点**：
- 明确功能实现要使用的 Ascendc API，包括 MemBase 和 RegBase 接口
- 确认使用的 API 是否需要额外的 UB 空间
- 计算流程必须使用 RegBase 编程

**输出**：
- [ ] 具体使用的 API 功能和约束