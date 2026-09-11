# P0-26 排查方案：N>1 驻留精度损失根因

## 1. 案情回顾

- 症状：整图驻留路径在 N>1（或每核多 loop）时输出精度损失，N==1 完全正常
- 缓解：驻留门加 `highAxisOuter==1 && normalCoreProcessNum==1`（等价于
  "每核恰一个 Process loop"）——**症状缓解，从未破案**
- 阻塞：P0-39 多核 = 每核必然多 loop = 踩同一片雷，动工前必须排查

## 2. 今晚核实的新事实（TBufPool 实现源码级）

`kernel_tbufpool_impl.h` 逐行核实 `Reset()`：

```cpp
void Reset() {
    for (每个已分配 buffer) WaitFlagImpl(freeBufEvt);   // ✓ 等待 pending free event
    ResetPool();                                          // curBufSize_ = 0
}
```

两个推论：
1. **跨 pipe 同步有做**：Reset 会等 ques 的 free event 链（MTE3→? 等），
   单纯"Reset 是纯记账"的假设排除
2. **交替状态被归零**（关键）：Reset 后 `curBufSize_=0`，下一 loop 的
   `InitBuffer(inputQue_, ...)` 从池基址重新分配——**loop 2 的 inputQue_ 大概率
   拿到与 loop 1 相同的物理 buffer**。P0-25 靠 BUFFER_NUM=2 交替获得的
   "一轮迭代余量"**不跨 loop 存在**

## 3. 假设矩阵（按嫌疑排序，带判别指纹）

| # | 假设 | 机制 | 判别指纹（错误输出的长相） |
|---|---|---|---|
| H1 | **跨 loop MTE2 写 / VEC 读竞争**（经 pool 别名） | loop1 反向的 y-tile VEC scatter（Gather/Add/Scatter 链）尚未全落，loop2 前向 CopyInMultiRows_3D 的 MTE2 大块写（整 tile，窗口最大）经别名物理区覆盖之 | y 中**混入输入数据样子的值**（x range 特征），错位集中在 y tile 与 input tile 重叠区；n=1 的输出错、n=0 对 |
| H1' | **Reset 归零交替 → 双缓冲保护失效** | 同 H1 的具体触发路径：loop2 首个 AllocTensor 拿回 loop1 同一 buffer | 同 H1 指纹；且只在多 loop 出现 = 完全吻合 |
| H2 | y-tile Duplicate(0) 与 scatter 竞争 | loop 内：outputQue_ Alloc→Duplicate(0)→scatter，若 0 未落先 gather 读到上一 loop 残留 | y 含**上一 n 的残留贡献**（值=grad 求和型，非 x 样子）；首窗口区域错 |
| H3 | argmaxBuff 跨 loop 污染 | 持久 buffer 非 pool 管理；loop2 的 Duplicate(0)（VEC 写）vs loop1 反向 gather（VEC 读）乱序 | scatter 落点错（argmax 值错）但 y 数值=正确 grad 值去了错误位置 |

## 4. 复现矩阵（2026-09-11 修正：N=2 单 loop 不构成跨 loop 场景）

原方案 (2,6,6,6,32) 有设计缺陷：N=2 → 2 blocks → 每 core 单 loop——
复现不了 H1/H1'（跨 loop 竞争）。正确矩阵是三档 N 对照（fp16 (6,6,6,32)
k=(6,6,6) VALID，驻留形状 inputBufferSize==wholeTileBytes==13824 恒真）：

| case | N | blocks | loops/核 | 场景 | 判别价值 |
|---|---|---|---|---|---|
| 87 | 2 | 2 | 1 | 多核并发、单 loop | **若失败 → H1/H1'（跨 loop）当场排除**，方向转向多核并发本身/其他 |
| 1 | 8 | 8 | 1 | 多核并发、单 loop | 同上（历史 N=8 case，当时若即失败可反推机制） |
| 39 | 64 | 64 | 2 | **真跨 loop**（31 核 ×2） | H1/H1' 正面战场：TBufPool Reset 归零交替状态 → loop2 拿回同 buffer |

每档 ×20 次（竞争类 bug 偶发，需采样率）。门已去：仅保留
`inputBufferSize == wholeTileBytes`（p0-26-repro 分支 18574094e）。

## 4.5 指纹读取（从输出 diff，先于内部探针）

失败时抓 y 与 golden 的 diff 元素分布：

| 指纹 | 观感 | 归因 |
|---|---|---|
| F-x | y 混入**输入数据样子的值**（x range 特征），错位集中重叠区 | H1/H1'：loop2 前向 MTE2 写穿 loop1 y-tile |
| F-g | y 含**上一 n 的多余贡献**（值=grad 求和型） | H2：Duplicate(0) 与 scatter 竞争 |
| F-p | y 数值正确但**位置错**（正确值去了错误位置） | H3：argmaxBuff 跨 loop 污染 |
| 仅 N=64 挂 | — | H1/H1' 确认（跨 loop 专利） |
| N=2/8 也挂 | — | 跨 loop 假设全灭 → 多核并发/其他机制，回炉重分析 |

内部探针（P-A/P-B/P-C，DumpTensor）仅在输出指纹不足以定位时启用。

## 5. 探针矩阵（复用探针 101-107 手法，DumpTensor 不得入循环）

| 探针 | 位置 | 抓什么 |
|---|---|---|
| P-A | loop1 BackwardScatter 完成后、pool Reset 前 | y tile 全量：是否已有 x 样子数据（H1/H1' 直接证据） |
| P-B | loop2 CopyInGrad 后、scatter 前 | grad cache 是否被 loop2 前向 input 写穿（别名区） |
| P-C | loop2 ForwardBigKernel 起 | argmaxBuff 在 Duplicate(0) 前的残留内容（对照 loop1 应写入区） |
| P-D | 输出对比指纹 | 错误元素值分布：x-like（H1/H1'）/ grad-sum-like（H2）/ 位置错值对（H3） |

## 6. 候选修复（破案后按指纹选）

| # | 方案 | 代价 | 库内参照 |
|---|---|---|---|
| F0 | **免 per-loop Reset/InitBuffer**：同 shape 的 n 尺寸恒定，loop 间不 Reset 池、让 ques 保留交替状态（双缓冲保护自动跨 loop） | 最小；需核对 que 事件链跨 loop 仍成立 | — |
| F1 | phase 边界显式 SetFlag/WaitFlag（V→MTE2/MTE3 对） | 中；事件 ID 管理 | `pool_3d_big_kernel_ndhwc.h:342/544`（V_MTE3/MTE3_V 对） |
| F2 | pool 物理分区：forward/backward 各占独立区不重叠 | UB 预算 ×2（大概率超） | — |

## 7. 与 P0-39 的衔接

- 破案 → 修复进 kernel，多核 loop 直接继承安全保证
- 不破案（超 2 天止损）→ P0-39 多核路径每 loop 全量状态重置（含 argmaxBuff
  重零化 + 显式 barrier 链）+ 专项偶发率 case（20 连跑）兜底
