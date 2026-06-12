# 新增 5 个 Pattern 设计大纲

---

## Pattern 1：Scatter（索引写入）类算子设计模式

### 一、Scatter 计算模型

#### 1.1 问题描述
- 核心：将 source 数据按 index 张量写入 destination 的指定位置
- 通用公式：`dst[index[i]] = op(dst[index[i]], src[i])`
- 与 Broadcast 的本质区别：Broadcast 是"每个输出只被一个线程写"，Scatter 是"多个线程可能写同一个输出位置"

#### 1.2 核心挑战
- 写冲突：多个 index 指向同一位置
- 运算符约束：atomic 原生支持 add/max/min，不支持 div/mul/sub
- 不规则内存访问：index 随机分布，cache 不友好
- Grad 反向：Resample/ROI 的梯度回传本质也是 Scatter

#### 1.3 算子到范式映射表

| 算子 | op | 冲突处理策略 | 备注 |
|------|-----|------------|------|
| ScatterNonAliasingAdd / InplaceScatterAdd | + | atomic_add | 最简单 |
| ScatterMaxWithArgmax | max | atomic_max 或 CAS | 需返回 argindex |
| ScatterNdSub | - | atomic_add(负值) | 多维 index 解码 |
| DynamicQuantUpdateScatter | quant+add | CAS 或 deterministic | 量化场景 |
| IndexByTensor / ReadSelect | gather（读） | 无冲突 | 反向是 Scatter |
| WriteSelect / StridedSliceAssignV2 | assign | 按 index 直写 | 需确认唯一性 |
| Resample Grad 系列 | + | atomic_add | 坐标→源位置映射 |

### 二、冲突处理策略选型

#### 2.1 策略 A：Atomic 直写
- 适用条件：op 有原生 atomic 支持（add/max/min）
- 实现：每线程直接 atomic_op 写入 GM/Workspace
- 优点：实现简单
- 缺点：高冲突时性能退化

#### 2.2 策略 B：CAS（Compare-And-Swap）循环
- 适用条件：op 无原生 atomic（div/mul）
- 实现：read old → compute new → CAS → 失败重试
- 优点：通用
- 缺点：高冲突时性能极差

#### 2.3 策略 C：Deterministic（排序去冲突）
- 适用条件：需要确定性结果（训练可复现）
- 实现：先按 index 排序 → 同 index 的 src 顺序归约 → 无冲突写入
- 优点：结果确定
- 缺点：需额外排序 pass

#### 2.4 策略 D：反转为 Gather（Input-driven）
- 适用条件：Resample Grad 等已知反向映射范围的场景
- 实现：按 dst 位置并行，每位置收集所有贡献者
- 优点：确定性 + 无 atomic
- 缺点：需计算反向映射范围

#### 2.5 决策树
```
index 保证唯一？ ──YES──→ 直写（无冲突）
       │NO
       ▼
op 有 atomic？ ──YES──→ 需要确定性？ ──YES──→ 策略 C
       │NO                    │NO
       ▼                      ▼
反向映射范围已知？            策略 A（atomic 直写）
  ──YES──→ 策略 D
  ──NO───→ 策略 B（CAS）
```

### 三、Tiling 策略

#### 3.1 按 source 分片（Index-driven）
- 每核处理一批 index，直接写入 dst（需 atomic）
- 适用：dst 很大无法整体缓存

#### 3.2 按 destination 分片（Output-driven）
- 每核负责 dst 的一个区间，只处理落在该区间的 index
- 前置：Host Tiling 阶段按 dst 区间对 index 分桶
- 适用：index 可预排序

#### 3.3 Two-Pass（计数 + 填充）
- Pass 1：按 dst 分桶计数
- Host：prefix sum → 每桶起始偏移
- Pass 2：按桶无冲突写入

### 四、编译期分派（TilingKey）
- op_type：add/max/min/mul/div/assign
- index_dim：1D scatter vs Nd scatter
- conflict_strategy：atomic/CAS/deterministic/gather-reverse

### 五、UB 资源规划
- Index buffer：缓存当前批次的 index
- Source buffer：缓存当前批次的 src 值
- Dst cache（可选）：Output-driven 模式下缓存 dst 片段
- 排序辅助空间（策略 C/D）

### 六、性能优化
- Index 预排序提升 cache 命中率
- Warp 内同 index 聚合（warp vote + warp reduce 后单次 atomic）
- 批量 atomic（同一 cache line 的 index 聚合为一次写入）

---

## Pattern 2：Variable-Length（变长迭代）类算子设计模式

### 一、计算模型

#### 1.1 问题描述
- 核心：每个 work-item 的迭代次数或输出元素数由 tensor 数据值决定
- 与 Reduce 的区别：Reduce 的循环次数由 shape 决定（静态），Variable-Length 由数据决定（动态）
- 典型表现：data-dependent early exit、variable output count

#### 1.2 算子到范式映射表

| 算子 | 变长维度 | 上界 | 决定因素 |
|------|---------|------|---------|
| StackBallQuery | 每查询点邻居数 | max_sample | distance < radius |
| MoeTutelDispatch | 每 expert token 数 | total_tokens | gate routing |
| YoloV5DetectionOutputD | 检测框数 | max_det | score > threshold |
| RaggedBinCount | 每行元素数 | max_row_len | ragged offsets |
| SearchN | 匹配结果数 | max_results | 匹配条件 |

#### 1.3 核心挑战
- 负载不均：work-item 间计算量差异可达 100x
- 输出空间不确定：紧凑输出需 prefix sum 定位
- Tiling 困难：Host 无法预知 device 数据 → 无法静态均分

### 二、五种策略

#### 2.1 策略 A：固定上界 + Early Exit
- 原理：分配 max 空间，64 warp 调度掩盖不均衡
- 实现：每线程处理一个 work-item，满 max 则 break
- 适用：不均衡 < 4x，max_sample 较小

#### 2.2 策略 B：Two-Pass（计数 → Prefix Sum → 填充）
- VF 1：count_kernel → counts[]
- Device/Host：exclusive_scan(counts) → offsets[]
- VF 2：fill_kernel 按 offsets 写入
- 适用：输出需紧凑存储

#### 2.3 策略 C：Warp/Block 协作
- 多线程协作处理单个 work-item 的大候选集
- UB atomic 汇总结果
- 适用：单 work-item 候选集 > 1K

#### 2.4 策略 D：Work Stealing（动态取任务）
- Workspace atomic counter，线程做完一个取下一个
- 适用：work-item 间计算量差异 > 10x

#### 2.5 策略 E：核内动态 VF 启动
- 根据第一遍结果在核内 asc_vf_call 启动新 VF
- 适用：子任务本身需并行处理

#### 2.6 决策树
```
不均衡 < 4x 且 max 小？ ──→ 策略 A
输出需紧凑？ ──→ 策略 B
单 work-item 候选集大？ ──→ 策略 C
不均衡 > 10x 且 work-item 多？ ──→ 策略 D
子任务需内部并行？ ──→ 策略 E
```

### 三、Device-Side Prefix Sum 组件
- 单核 Prefix Sum（UB 内）：warp-shuffle Kogge-Stone（复用 Scan pattern）
- 多核 Prefix Sum：各核局部 scan → workspace 交换 → carry-back
- Host-Side Prefix Sum：counts 拷回 host → scan → offsets 传回

### 四、Tiling 策略
- 静态均分（策略 A 专用）
- 预估均分（Host 有先验信息时，如 jagged offsets 在 host）
- 动态调度（策略 D，全局队列）

### 五、UB 资源规划
- Query buffer：当前 work-item 数据
- Candidate buffer：候选集（可能分批加载）
- Output buffer：变长输出
- Counter（UB atomic）：协作模式计数器

### 六、性能优化
- 候选集预排序（空间局部性）
- 截断后 early exit
- Warp vote 快速跳过无效候选
- 输入预过滤

---

## Pattern 3：Sequential Recurrence（时序递归）类算子设计模式

### 一、计算模型

#### 1.1 问题描述
- 核心：h[t] = f(h[t-1], x[t])，时间步间有串行依赖
- 与 Scan 的区别：Scan 的运算符满足结合律可并行树，RNN 的 f 含 sigmoid/tanh 不满足
- 纯 SIMT 约束：矩阵-向量乘需拆解为批量 Reduce（dot product）

#### 1.2 算子到范式映射表

| 算子 | 门数 | 状态张量 | MatVec 规模 |
|------|------|---------|-------------|
| DynamicRNN | 1 | h | [H,H]×[H,1] |
| DynamicGRU | 3(z,r,h̃) | h | [H,H]×[H,1] ×3 |
| DynamicLSTM | 4(i,f,o,g) | h,c | [H,H]×[H,1] ×4 |
| LRU | 线性 | h | 对角矩阵×[H,1]（可优化） |
| CTCLossV3 | DP 转移 | alpha | 稀疏转移矩阵 |
| AddLora | 无循环 | — | [r,D]×[D,1]（r 很小） |

#### 1.3 核心挑战
- T 步串行：总延迟 = T × 单步延迟，无法并行
- 纯 SIMT MatVec 效率：远低于 Cube（约 10~100x）
- 隐状态依赖：h[t-1] 必须等上一步完成

### 二、纯 SIMT MatVec 实现

#### 2.1 方案 A：行并行 Reduce
- 每个 warp 处理 W 的一行，做 dot product
- 64 warp 同时处理 64 行
- 适用：hidden_dim ≤ 几百

#### 2.2 方案 B：Warp 协作 dot product
- 一个 warp 的 32 线程协作完成一个 dot product（warp reduce_sum）
- 64 warp 同时做 64 个 dot → 一次处理 64 行
- 需 hidden_dim / 64 轮处理完全部行

#### 2.3 方案 C：分块外积累加
- 将 x 分块加载到 UB
- 每块与 W 对应列做外积累加
- 适用：input_dim 很大

### 三、时间步循环调度

#### 3.1 单核 T 步串行
- 所有 T 步在同一核内串行执行
- 核间并行度来自 batch 维度
- 适用：batch_size ≥ coreNum

#### 3.2 流水线优化
- 当前步 activation（Broadcast）与下一步 DMA 预取 x[t+1] 重叠
- W 矩阵常驻 UB（如果够大）

#### 3.3 BPTT 反向
- 时间反向遍历 T → 0
- 每步：dh[t-1] = dh[t] × ∂f/∂h → 转置 MatVec（Reduce）
- 权重梯度：dW += dgate[t] ⊗ x[t] → 外积 + 累加

### 四、Tiling 策略
- Batch 维分核（各 sample 独立）
- hidden_dim 分片（单步内，当 UB 不足时）
- W 矩阵驻留策略（全量常驻 vs 分块加载）

### 五、编译期分派
- rnn_type：vanilla/gru/lstm/lru
- hidden_dim 范围：small(≤128)/medium(≤512)/large(>512)
- dtype：float/half/bf16

### 六、特殊优化
- LRU：对角矩阵 → 逐元素乘法（退化为 Broadcast，无需 MatVec）
- CTCLoss：稀疏转移矩阵 → gather + sum（非 dense matmul）
- AddLora：r 很小（8~64）→ 两次小规模 Reduce 即可

---

## Pattern 4：Sliding Window（滑动窗口/形态学）类算子设计模式

### 一、计算模型

#### 1.1 问题描述
- 核心：对输入在空间维度滑动固定大小窗口，窗口内执行聚合运算
- 通用公式：`output[n,c,oh,ow] = Agg_{kh,kw}(input[n,c, oh*s-p+kh*d, ow*s-p+kw*d] ⊕ filter[kh,kw])`
- 与 Reduce 的区别：Reduce 沿整个轴归约，Sliding Window 是局部子区域

#### 1.2 算子到范式映射表

| 算子 | Agg | 有 filter？ | 特殊点 |
|------|-----|-----------|--------|
| Pooling/AvgPool | avg | 否 | 标准池化 |
| MaxPoolExt2 | max | 否 | 扩展 max pool |
| MaxPoolV3Grad | max grad | 否 | 需 argmax 索引 |
| MaxPoolGradGradWithArgmax | max grad grad | 否 | 二阶梯度 |
| Dilation2D | max(in + filter) | 是 | 形态学膨胀 |
| Dilation2DBackpropFilter | grad | 是 | 对 filter 求梯度 |
| Dilation2DBackpropInput | grad | 是 | 对 input 求梯度 |
| ExtractImagePatches | gather | 否 | im2col 展开 |

#### 1.3 核心挑战
- 窗口坐标公式：`ih = oh * stride - padding + kh * dilation`
- 边界处理：超出 input 范围的访问（pad zero / clamp / skip）
- Argmax 追踪：MaxPool 反向需记录窗口内最大值位置
- 参数组合爆炸：kernel_size × stride × padding × dilation

### 二、窗口坐标映射

#### 2.1 输出坐标 → 窗口起始
```
ih_start = oh * stride_h - pad_h
iw_start = ow * stride_w - pad_w
```

#### 2.2 窗口内遍历
```
for kh in [0, kernel_h):
    for kw in [0, kernel_w):
        ih = ih_start + kh * dilation_h
        iw = iw_start + kw * dilation_w
        if 0 <= ih < H and 0 <= iw < W:
            // 有效位置，参与计算
```

#### 2.3 与 Broadcast 坐标分解的复用
- output index → (n, c, oh, ow)：UintDiv 坐标分解（直接复用 Broadcast 基础设施）
- 窗口内坐标 (kh, kw)：固定小循环

### 三、Tiling 策略
- 按输出空间分片（每核处理一批 output 位置）
- 输入 halo 区域处理：相邻核的输入窗口有重叠（每核多加载 kernel_size-1 行/列）

### 四、编译期分派
- kernel_size：常见值（1/2/3/5/7）特化
- stride/dilation：常见组合特化
- pool_mode：avg/max/dilation

### 五、UB 资源规划
- Input tile：输出 tile 对应的输入区域（含 halo）
- Filter（Dilation）：kernel_size² 大小
- Output tile：当前批次输出
- Argmax buffer（MaxPool 反向）

### 六、性能优化
- 输入数据复用：滑动方向上相邻输出共享大部分输入
- 小 kernel 循环全展开（kernel_size ≤ 5 时 constexpr 展开）
- 窗口内向量化（kw 方向连续，可用向量指令）

---

## Pattern 5：Sparse Indexed Update（稀疏索引更新）类算子设计模式

### 一、计算模型

#### 1.1 问题描述
- 输入：index[N]（稀疏索引）、grad[N, D]（梯度）、var[V, D] / accum[V, D] / linear[V, D]
- 计算：对每个 index[i]，读取状态行 → 应用优化器公式 → 写回
- 核心：多张量 Read-Modify-Write + 数据驱动地址

#### 1.2 算子到范式映射表

| 算子 | 状态张量数 | 公式核心 |
|------|-----------|---------|
| SparseApplyAdagrad | 2 (var, accum) | accum += grad²; var -= lr * grad / √accum |
| SparseApplyFtrl | 3 (var, accum, linear) | L1/L2 正则化 FTRL |
| SparseApplyRMSProp | 3 (var, ms, mom) | ms = ρ*ms + (1-ρ)*grad²; mom = μ*mom + lr*grad/√ms |
| SparseApplyAdadelta | 3 (var, accum, accum_update) | 两个 accum 交替更新 |
| SparseApplyProximalAdagrad | 2 (var, accum) | proximal 步 + L1 阈值 |
| LarsV2Update | 2 (var, mom) | LARS 层自适应学习率 |

#### 1.3 核心挑战
- Index 重复：同一行可能被多个 index 引用，顺序影响结果
- 多张量原子性：var 和 accum 必须基于同一快照更新
- 行宽度 D：D 可能很大（embedding dim = 4096），单行无法 atomic
- 内存带宽：多张量 × 大 D = 大量 GM 读写

### 二、Index 重复处理策略

#### 2.1 策略 A：忽略重复（非确定性）
- 直接按 index 并行处理
- 适用：推理 / index 保证唯一

#### 2.2 策略 B：排序 + 分段归约
- index 排序 → 相同 index 的 grad 先归约 → 单次更新
- 适用：训练需确定性

#### 2.3 策略 C：核间按 index 范围分桶
- 每核负责一个 var 行范围
- 同一行的所有更新落到同一核 → 核内无冲突

#### 2.4 决策树
```
index 保证唯一？ ──YES──→ 策略 A（最快）
       │NO
       ▼
需要确定性？ ──YES──→ 策略 B
       │NO
       ▼
D 大 + 核间带宽够？ ──YES──→ 策略 C
       │NO
       ▼
策略 A（接受竞态）
```

### 三、Tiling 策略

#### 3.1 按 index 分片
- 每核处理 N/coreNum 个 index
- 每个 index 对应 D 维完整 Read-Modify-Write

#### 3.2 按 index + D 分片（D 过大时）
- 外层按 index 分核，内层按 D 分 tile

#### 3.3 Multi-Tensor Batching
- 多张量同一行一次性 load 到 UB
- UB 需同时容纳 var_row + accum_row + linear_row + grad_row

### 四、Load-Compute-Store 管线
```
Load:    GM[var[idx], accum[idx], grad[i]] → UB（3 次 DMA）
Compute: 优化器公式（SIMT 线程沿 D 维并行，纯 Broadcast）
Store:   UB → GM[var[idx], accum[idx]]（2 次 DMA）
```

### 五、编译期分派
- optimizer_type：adagrad/ftrl/rmsprop/adadelta/proximal/lars
- num_states：2/3
- dtype：float/half/bf16
- D 范围：small/medium/large

### 六、性能优化
- Index 排序后连续行利用 cache line
- D 维 SIMT 并行（线程沿 D 展开，类似 Broadcast）
- 多 index batch load（连续多行一次 DMA）
- Double buffering：当前行 compute 重叠下一行 DMA
