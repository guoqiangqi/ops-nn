# 现有 Pattern 能力边界分析

## 一、现有 4 个 Pattern 概览

| Pattern | 典型算子 | 核心计算特征 |
|---------|---------|------------|
| Broadcast | add/sub/mul/max/min/div | 逐元素运算 + 广播语义，核心在坐标分解与偏移计算 |
| Reduce | reduce_sum/max/min/mean/prod/argmax | 沿指定轴归约（Full/Continuous/Discontinuous） |
| Scan | cumsum/cumprod/cummax/cummin | 沿指定轴前缀累积（Innermost/Outer） |
| Sort/Compare/Rearrange | sort/argsort/topk/partition/unique | 元素比较、排序或重排（Select+Gather+Sort） |

---

## 二、4 个隐含基本假设

现有 4 个 Pattern 共同满足以下 4 个基本假设。**这 4 个假设构成了现有 Pattern 体系的能力边界**：

### 假设 1：确定性单写（Write Determinism）

> 每个输出位置被且仅被唯一一个线程/work-item 写入。写入地址由输出索引确定性推导。

| Pattern | 如何满足 |
|---------|---------|
| Broadcast | thread_id → output[thread_id]，1:1 映射 |
| Reduce | 每个 reduce group 产出一个结果，写入对应 keep 坐标位置 |
| Scan | 每个位置的前缀结果只有一个线程负责写入 |
| Sort | 排序后位置确定，每线程写各自负责的输出位置 |

**边界**：当写入地址由 `index` 数据张量决定时（如 Scatter），多个线程可能写同一位置 → **写冲突**。现有 Pattern 完全没有冲突处理机制。

---

### 假设 2：工作量可预知（Work Predictability）

> 每个 work-item 的计算量由 tensor shape / axes 配置决定，在 Host Tiling 阶段即可精确估算。

| Pattern | 工作量来源 |
|---------|-----------|
| Broadcast | 固定 1 次运算/元素 |
| Reduce | reduce_axis_size 次运算/输出元素（由 shape 决定） |
| Scan | prefix_length 次运算/元素（由 shape 决定） |
| Sort | O(N log N) 或 O(N log K)（由 N, K 决定） |

**边界**：当每个 work-item 的迭代次数由**数据值**决定时（如 BallQuery 的 `distance < radius`），Host 无法预知实际工作量 → **Tiling 均分策略失效**。

---

### 假设 3：可并行化（Parallelizability）

> 输出元素间无依赖，或依赖关系可通过数学性质（结合律）并行化。

| Pattern | 并行化方式 |
|---------|-----------|
| Broadcast | 完全无依赖，全并行 |
| Reduce | 同 group 内用 warp reduce 树形并行，group 间无依赖 |
| Scan | 运算符满足结合律 → Kogge-Stone 并行树（O(log N)） |
| Sort | 比较无关联性 → 双调排序/基数排序并行 |

**边界**：当步间依赖的运算符**不满足结合律**时（如 RNN 的 `h[t] = sigmoid(W·h[t-1] + U·x[t])`），无法用并行树 → **必须串行**。现有 Pattern 全部围绕"如何并行化"设计，没有"如何优化不可并行计算"的指导。

---

### 假设 4：规律访问（Regular Access Pattern）

> 输入数据的访问地址由输出坐标确定性推导，访问模式为连续或固定 stride。

| Pattern | 访问模式 |
|---------|---------|
| Broadcast | 坐标分解 → 广播偏移计算（规律） |
| Reduce | 沿 reduce 轴连续/stride 遍历（规律） |
| Scan | 沿 scan 轴顺序访问（连续） |
| Sort | 先读取全部数据到 UB，再内部操作（连续读取） |

**边界**：当访问地址由 `index` 数据张量决定时（如 IndexByTensor、SparseApply），访问模式为**随机/不规则** → cache 不友好，DMA 效率低。现有 Pattern 的坐标计算框架不包含"间接寻址"概念。

---

## 三、4 个假设被突破的对应关系

| 新 Pattern | 突破假设 1（写冲突） | 突破假设 2（工作量不可知） | 突破假设 3（不可并行） | 突破假设 4（不规则访问） |
|------------|:---:|:---:|:---:|:---:|
| Scatter | **✓** | | | **✓** |
| Variable-Length | | **✓** | | |
| Sequential Recurrence | | | **✓** | |
| Sliding Window | | | | |
| Sparse Indexed Update | **✓** | | | **✓** |

注：Sliding Window 不突破任何假设，它是 Reduce 的参数化扩展（局部窗口归约），本质上是"现有概念的组合"缺少文档化。

---

## 四、现有基础设施能力清单

| 基础设施组件 | 能力描述 | 被哪些 Pattern 使用 |
|-------------|---------|-------------------|
| UintDiv 坐标分解 | 线性索引 → 多维坐标（快除取模） | Broadcast/Reduce/Scan |
| 输出驱动 Tiling | 按 output 元素数均分到多核 | 全部 |
| TilingKey 编译期分派 | ndim/dtype/场景 组合 → 特化 kernel | 全部 |
| Warp reduce | asc_reduce_sum/max/min（32 线程树形归约） | Reduce |
| Warp shuffle | asc_shfl_up/down/xor（线程间数据交换） | Scan |
| LocalMemAllocator | UB 动态分配 | 全部 |
| Workspace | 核间 GM 通信空间 | Reduce（多核中间结果）/Sort（segment merge） |
| Atomic（UB + GM） | 原子操作（add/max/min/CAS） | **未被任何现有 Pattern 使用** |
| asc_vf_call | 核内启动 SIMT VF | **未被任何现有 Pattern 使用** |

**关键发现**：Atomic 和 asc_vf_call 虽然硬件支持，但现有 Pattern 文档中完全未涉及使用方法和策略。这正是新 Pattern 需要填补的。

---

## 五、Tiling 管线的局限

现有 Tiling 管线是：

```
Host 侧：
  1. 读取 input shape/dtype/axes
  2. 合轴降维
  3. 计算 tiling 参数（每核处理元素数、UB 分配方案）
  4. 均匀分片到 coreNum 个核
  
Device 侧：
  5. 每核按分配的范围顺序处理
```

**局限**：
- 步骤 4 假设"均分 = 均衡"（假设 2）
- 步骤 5 假设"顺序处理一遍即可"（无 Two-Pass 概念）
- 无"Device 侧动态调度"（无 work stealing）
- 无"Device 侧计数 → Host 再分配"（无 Two-Pass 回调）

---

## 六、结论

现有 Pattern 体系的设计哲学是：

> **"对规则形状的张量，沿确定性方向做可并行化的计算，结果写入确定性位置。"**

任何偏离这一哲学的算子（数据驱动写入、数据决定工作量、不可并行的串行依赖、间接寻址），都会落入现有 Pattern 的能力盲区。这不是硬件限制（AscendC 有 atomic、有 warp 调度、有 VF 动态启动），而是**设计范式文档的覆盖缺失**。
