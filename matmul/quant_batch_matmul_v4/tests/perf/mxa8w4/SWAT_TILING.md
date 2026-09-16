# MX A8W4 SWAT tiling

本方案以 v34 kernel 为基线，优化 NZ、转置 weight、无 bias 路径的 host 求解。
顺序是：规则选基本块 → SWAT 划窗与负载统计 → 有界调整基本块和 L1/UB 资源。
这里的评分用于候选排序，不是设备耗时预测。

## 1. 规则基本块

`CalcBasicBlock` 从 `min(M,256) × min(N,256) × min(K,128)` 开始，遵守 M/N 的 16 对齐、
MX K 对齐以及 L0A/L0B 双缓冲和 L0C 容量。当任务不足一轮时，`AdjustBasicBlock`
按长边分核，并增大可行的 baseK，减少小任务的 MMAD 和操作数搬运指令。

## 2. SWAT 调度与候选生成

`OptimizeEdgeBasicBlock` 合并并均分边缘块，`CalcTailBasicBlock` 将最后一轮分配给可用核。
`GetGeometryWork` 按实际 SWAT 次序统计每核最大 MAC 面积、weight 转换量、A 搬运量及 tile 数，
而不是用 `ceil(tile数/核数) × baseM × baseN` 代替尾块工作量。

当前 kernel 和 host 均使用 4 行 M tile 窗口。32 核在完整窗口内形成 4×8 的 tile 排布；
相邻窗口反向遍历 N，复用窗口边界的 B。最后一个 M 窗口合入余行后可能有 4–7 行。
M tile 不足 4 行时使用实际行数。窗口宽度属于调度契约，不能只修改 host 的常量而不修改 kernel。

`CollectBasicBlocks` 仅考虑规则 baseM、它的 ±16 邻居及 L0 可容纳的最大 M。
对每个 M，`GetBaseNCandidates` 按以下规则生成 N：

1. 保留规则 N 和资源允许的最大 N。
2. 取资源最少轮数、规则轮数及各自下一轮，令目标 tile 数为 `轮数 × 核数 ± 一个SWAT窗口`。
3. 用 `baseN = Align16(ceil(N / floor(目标tile数 / M方向块数)))` 反推 N，并检查 ±16 邻居。
4. 按 N 降序去重，过滤 L0 不可行和超过轮数预算的候选。一轮小任务的预算仍是一轮。

M 至多 4 个，N 在去重前至多 42 个，几何候选上界为 168；不再扫描整个 M/N 对齐网格。
候选先保存逻辑网格；重复 M 搬运和轮数检查通过后，`CompleteGeometry` 才完成 SWAT 几何与
工作量统计。同一列表由资源选择和保守参考共用，每个需要统计的候选只完成一次，无 `std::map` 缓存。
调度统计仍与 M 窗口数和核数相关，不应将整个 Solve 描述为常数时间。

## 3. 有界资源选择

`SelectResources` 对每个几何尝试 2/4 buffer，每种最多 8 个 baseK 步长。
`FindBubSize` 根据实际 UB 约束分配两个 AIV 的 K 片段；`CalcMaxScaleFactor` 用数据 buffer
占用后剩余的 L1 空间直接计算 scaleKL1 的最大整数倍，不再枚举 scale 倍数。
scale 保持双缓冲，数据 buffer 和 scale buffer 的容量分别校验。

例如主用例 `M=64,K=7168,N=36864` 选择 `64×256×128`、KL1=256、scaleKL1=7168、4 buffer。
固定 L1 半区内，数据占用 `(4/2)×(64+256)×256 = 160 KiB`，scale 占用
`(64+256)×7168/32 = 70 KiB`，合计 230 KiB，小于 256 KiB；UB 占用 192 KiB。
因此既能维持 4 buffer，又能全载 scale。改变基本块后仍要重新计算这两项预算，不能独立增大 buffer 数。

候选比较考虑 Cube、AIV MTE2/转换/MTE3、AIC 操作数供给、整卡读流量、buffer 深度以及
流水首尾和 Fixpipe 工作。PR 1.6 TB/s、DT 4.0 TB/s 两个带宽假设都不变差时才接受评分改进；
已删除原来的 9 组几何敏感性矩阵。延迟和指令吞吐常量是估计，不能视为 DT 实测。

两条额外规则保护已验证的流水：

- 缩小 baseK 前，减少 tile 必须抵消新增的操作数/MMAD 等指令；不能仅凭更大的 N 接受它。
- 非驻留 B 不增加 M 分块和实际重复 weight 搬运量，也不丢失已有的 cache bypass 条件。

指令比较使用逻辑 L0 步和 DMA 提交数的近似计数；v34 内部合并或拆分路径的实际描述符数
仍需通过 kernel 分析或 profiling 确认，不能将该计数直接解释为 Scalar 周期。

驻留输入的保守参考使用同一份几何列表，保持初始 baseK，按最大 MAC、AIV 转换量和指令数
选择可行方案。模型候选同时劣于参考的关键计算工作时，保留完整参考资源组合。
ND、有 bias、大网格和资源失败兜底沿用原路径；112 字节 kernel tiling ABI 不变。

## 验证口径

host 成本使用每次新建 solver 并执行真实 `Solve` 的 CPU 计时，不能用设备 Task 或 tiling cache
命中时间代替。设备比较使用同一 v34 ELF、同一输入和真实 AUTO 112B，交替执行 A/B/A/B/A，
统计关闭性能计数器后的 device Task。变化用例须检查精度和完整输出。

本次 950PR 的 38 例中，36 例完整 tiling 与 v34 一致，包括主三例；D542 和 G13 改用 KL256
并全载 scale，相同输入的保守 Task 降幅分别约 2.0% 和 2.8%。三种平台资源配置的 1638 项
调度/容量校验通过，这些 CPU 校验不代表 950DT 性能验收，也不代表所有泛化 shape 的性能不回退。
