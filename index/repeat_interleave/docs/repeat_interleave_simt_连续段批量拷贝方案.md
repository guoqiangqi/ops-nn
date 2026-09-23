# RepeatInterleave SIMT 主拷贝 — 连续段批量拷贝方案

> 状态：**已实施**（分支 `simt-contig-seg-copy`，kernel 侧无新 tiling 字段）。
> 动机：行连续子块视图（3D，dim0 从大 storage 切块、dim1/dim2 为 storage 中稠密行、尾轴 > 64B）
> 在逐元素 SIMT 主拷贝下慢于 aclnn 物化路径（Contiguous+Norm）——瓶颈是"每元素标量地址重算 +
> 标量搬运"的执行粒度，而非 DRAM 模式（该视图族读侧本就连续）。
> 关联：`repeat_interleave_simt_无状态逐元素映射方案.md` §8/§16、`repeat_interleave_simt_里程计方案.md`。

## 1. 问题与观察

逐元素主拷贝每元素固定付：`rank-1` 次快除 + `rank` 次乘加 + 1 次 `srcRowTab` 查表 +
1 次标量 load + 1 次标量 store（估算 ~15-25 条指令/元素）。而 aclnn 物化路径的
`Contiguous`（ops-math `conversion/slice` MoveAlign/NDDMA 模板）用**一条 DMA 描述符搬一整行**
（`blockLen=行字节, srcStride=块间距`），Norm 内核再在 UB 内向量展开——量级差距来自执行粒度。

关键观察：**repeat 轴之后若存在"输入视图按行主序连续"的后缀维，则该后缀内源地址逐元素 +1**，
可以按段批量处理：

```
视图 [a, b, C] strides [B*C, C, 1]（storage 中切一块）、axis=0
→ 连续段 = 每个 (i0, i1) 对应的 C 个元素(源地址连续), 段长 = b*C
```

## 2. 连续段识别（kernel Init，标量一次）

```
inDim[j]: j == axis → repeatAxisSize；否则由 outStrides 反推（outStrides[j-1]/outStrides[j]）
segStartDim = rank；segElemNum = 1
for dim = rank-1 down to axis+1:            // 只看 repeat 轴之后
    dimSize = outStrides[dim-1] / outStrides[dim]
    if dimSize == 1: segStartDim = dim; continue      // 大小 1 维恒连续
    if xStrides[dim] != segElemNum: break             // 该维不连续, 段从下一维起
    segElemNum *= dimSize; segStartDim = dim
启用条件: segStartDim < rank 且 segElemNum × sizeof(T) ≥ SIMT_CONTIG_SEG_MIN_BYTES(64B)
```

- `segElemNum` 即"源地址连续段"元素数（循环退出时的稠密步长累积值），并预计算段长快除参数；
- axis == rank-1 时循环不执行 → 无连续段 → 自动回退逐元素表版（该场景是"段内广播"，见 §7 后续）；
- 视图为"行连续子块"时命中；真散乱 stride（转置等）不命中，仍走逐元素表版。

## 3. 主拷贝 VF：chunk 划分 + 一次分解 + 宽字节拷贝

```
segChunkElemNum = min(32 × (16B/元素大小), 段长)      // 保证 chunk 至多跨 1 个段边界
chunkNum = ceil(本核元素数 / segChunkElemNum)
for chunk = warpId; chunk < chunkNum; chunk += warpNum:
    chunkBegin/chunkEnd = 本 chunk 输出区间(裁到 outEnd)
    segInnerOff = chunkBegin - (chunkBegin / 段长) × 段长  // 段内偏移(魔数快除)
    copyElemNum = min(chunk 长度, 段长 - segInnerOff)      // 不跨段
    CopyContigSegPart(chunkBegin, copyElemNum)             // 一次坐标分解 + 字节宽拷
    if 仍有剩余(跨段): CopyContigSegPart(剩余起点, 剩余数)   // 后半段属下一段, 再分解一次
```

- **每段只做一次坐标分解**（复用 outStrides/outMagic，repeat 轴查 srcRowTab），段内元素不再重算；
- 大段由多 warp/多核按 chunk 切开并行（避免"1 段 1 warp"空转），小段时 chunk 与段对齐；
- 跨段边界最多拆两段（chunk ≤ 段长），第二段独立分解。

### 3.1 坑：分解必须用元素下标（段空间步长 ≠ 元素步长）

首版曾按"段号"分解（`段空间步长 = outStrides/段长` 未换算），rank≥3 且段长 < 尾维乘积时全部错位：
host 仿真第 62 例（3D、axis=1、seg=8、outStrides=[112,8,1]）即捕获——`segIdx=out/8` 后用
`outStrides` 分解得到 dim0 坐标 0（应为 1）。改为**对段内起始输出下标做一次完整元素坐标分解**
（与逐元素表版同构），段内后续元素源地址天然 +1，无需段空间步长表。

### 3.2 字节宽拷贝（`CopyContigSegBytes`）

纯字节搬运，与 dtype 无关（元素只在地址步进意义上存在）：

```
宽度阶梯: 16/8/4/2/1B —— 取"src/dst 地址差可整除"的最大档(两地址可同时对齐)
① 头部: 逐字节搬到 dst 按宽度对齐(≤ 宽度-1 字节)
② 主体: 每 lane 一档宽(32×宽 字节/轮, 全 warp 参与)
③ 尾部: 剩余不足一轮 → 每 lane 一档宽拷(连续覆盖) + 最后不足一档逐字节
```

- 读 `asc_ldca`（L1 可缓存：源行可能被重复展开复用）、写 `asc_stcg`（绕过 L1：输出流式不占缓存）；
- 宽类型 `uint4/uint2/uint32/uint16/uint8` 经 `asc_ldca/asc_stcg` 重载访问，地址对齐由阶梯保证。

## 4. 分派与回退（`RepeatInterleaveLaunchCopyMain` 四级路由）

| 条件 | 路径 |
|---|---|
| M == 1 | 广播特化（不变） |
| 连续段启用（段长 ≠ 0） | **连续段批量**（新增，bound 两档） |
| 其余 | 逐元素表版（rank×axis 编译期特化，不变） |
| 段长 < 64B / 无连续段 | 自动回退逐元素表版 |

前缀和/expand/srcRowTab 三引擎、M==1 广播、key 301/302、workspace 布局全部不变；
无新 tiling 字段（段长/快除参数 kernel Init 由 strides 现算）。

## 5. 命名对照（接地气）

| 代码名 | 含义 |
|---|---|
| `contigSegElemNum_` | 连续段元素数（0 = 不启用） |
| `contigSegMagic_/Shift_` | 段长快除参数（段边界划分用） |
| `segChunkElemNum` | 每 warp 一轮拷贝元素数（≤ 段长） |
| `CopyContigSegBytes` | 连续段字节批量拷贝（宽度阶梯 + 头尾收尾） |
| `CopyContigSegPart` | 连续段内一段：一次坐标分解 + 字节宽拷 |
| `SIMT_CONTIG_SEG_MIN_BYTES` | 段长下限（64B），低于则回退 |

## 6. 成本模型与预期

fp32、段长 ≥ 128、axis=0（每 128 元素）：

| | 指令数 | LSU 事务/元素 |
|---|---|---|
| 逐元素表版 | ~2000-3200（128×15-25） | 1 load + 1 store（4B 标量） |
| 连续段批量 | ~90（1 次段划分 + 1 次分解 + 32×16B load + 32×16B store） | 1/4 load + 1/4 store（16B 宽） |

指令量降 1 个数量级以上；读侧 warp 合并 512B/条。对 avgRep 小（1~2）的中大形状，预期由
"输给物化路径"转为**优于**（省一次 x 全量往返 + 第二次 kernel launch）；avgRep 大时两侧同为写带宽受限。

## 7. 验证

- **host 仿真**（`tests/sim/contig_seg_sim.cpp`，`g++ -O2 -std=c++17 -o sim contig_seg_sim.cpp && ./sim 200000 12345`；
  `./sim demo` 打印识别结果；镜像识别/chunk/分解/宽度阶梯，逐字节写计数校验）：
  - 随机 sweep 5 seed × 200k 用例（rank 1-4 × axis 全位 × 行连续子块/随机 strides × 4 种元素宽度 ×
    viewOffset 0-3 × src/dst pad 0-15B 对齐组合 × 随机分核/tail）× 随机 repeats（含 0）：**1M 用例 0 失败**；
  - 段路径覆盖 62k 用例；`segPart` 调用 1325 万次、头部 peel 457 万次；宽度阶梯 1/2/4/8/16B
    全部命中（640万/341万/169万/91万/84万）；
  - 首轮即捕获 §3.1 段空间步长 bug（改元素下标分解后全绿）。
- **识别结果 demo**（`sim demo`，storage [4,7,32] 切 [3,5,32]）：

  | 用例 | 段长 | 路由 |
  |---|---|---|
  | rank3 axis=0 fp32 xStrides=[224,32,1] | 160 元素(640B) | 连续段批量 |
  | rank3 axis=1 fp32 同上 | 32 元素(128B) | 连续段批量 |
  | rank3 axis=2（末维为 repeat 轴） | 0 | 回退逐元素表版 |
  | 列跳取 xStrides=[224,32,2] | 0 | 回退逐元素表版 |
  | int8 段长 40B < 64B | 0 | 回退逐元素表版 |

- **构建**：`build.sh --opkernel --soc=ascend950 --ops=repeat_interleave` SUCCESS（无 warning）。
- **真机 A/B 待做**：ST NonContiguous 15 例 + 定向 perf 矩阵（rank3 子块 × axis 0/1 × 尾轴 64B/128B/1KB ×
  avgRep 1/2/64 × fp32/fp16/int8），三方对照：逐元素 SIMT / 连续段批量 / 关闭 isSimt 的物化路径；
  profiling 看 LSU 指令数、L2 sector、各相位耗时。

## 8. 风险与后续

| 项 | 说明 |
|---|---|
| 视图偏移导致 src/dst 模 16 不同余 | 宽度阶梯 16→8→4→2→1，最坏退化逐字节（正确性兜底，仿真已覆盖） |
| 段长偏小（64B 级）开销占比 | `SIMT_CONTIG_SEG_MIN_BYTES` 可调；chunk 与段对齐避免跨段浪费 |
| 大段 + 少核并行度 | chunk 切分（run 内多 warp）+ 跨核元素划分双保险 |
| 后续（v2） | ① axis==末维 dup 特化（标量取源元素 + 重复值宽存）；② 成本模型路由（真散乱 stride 回落物化路径）；③ 阈值/缓存提示真机调优 |

## 9. 涉及文件

| 文件 | 说明 |
|---|---|
| `op_kernel/arch35/repeat_interleave_simt.h` | 新增：`SimtWideUIntT/CopyWideBytes/CopyContigSegAligned/CopyContigSegBytes/CopyContigSegPart`、VF `RepeatInterleaveSimtCopyMainContigSeg`、`CalcContigSegCopyInfo`、Launch 分派与 Process 接线 |
| `docs/repeat_interleave_simt_连续段批量拷贝方案.md` | 本文档 |
| `tests/sim/contig_seg_sim.cpp` | host 仿真（独立小程序，未接入构建/CMake，手动编译运行） |
