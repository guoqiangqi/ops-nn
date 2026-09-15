# RepeatInterleave SIMT 非连续输入支持 — 方案一：无状态逐元素映射

> 状态：**v1.1（两步构建 rowMap）已实施**（分支 simt-rowmap-prefix）。构建拆为
> "阶段3 填 prefix[M+1] → 阶段4 按行粒度展开 rowMap"两步，主拷贝保持无状态逐元素映射；
> v1 融合式构建见提交 7e815813a；方案二（里程计）见分支 simt-odometer
> （`repeat_interleave_simt_里程计方案.md`）。

## 1. 背景与目标

RepeatInterleave 现有实现基于 VF（向量）指令，要求输入连续：

- aclnn 层无条件调用 `l0op::Contiguous(x)`，非连续视图会先物化一份连续拷贝（一次全量额外搬运 + 额外内存）；
- kernel 层按 `mergedDims`（batch/repeat/cp 三段合轴）用 `DataCopy` 搬运，要求 cp 段内存连续。

本方案使用 **SIMT（标量多线程）** 实现，逐元素计算输入地址，天然支持任意 stride 的视图输入：

- 支持任意 rank（1~8 维）、任意 axis、任意非零 strides（转置/切片/permute 视图）；
- 典型场景：2 维输入 dim0 连续、dim1 非连续（跳取），repeat 在 dim0；3 维输入 dim1/dim2 同时非连续；
- `repeats` 支持 1D tensor（长度等于 axis 维大小）与单元素 tensor（标量语义）；
- 12 种数据类型全支持（BOOL 走原始字节拷贝，不做 cast）；
- stride=0 的 broadcast（expand）视图回退老路径（aclnn 层检测）。

## 2. 核心思想

输出 `y` 是连续分配的，因此每个输出元素有一个连续的全局线性编号 `out ∈ [0, totalOut)`。
对每个输出元素独立完成三步推导（**无任何跨元素状态**）：

```
① 全局下标 → 输出多维坐标：  用整数除法除以输出各行主序 stride（魔数快除为可选升级，见 §3）
② repeat 轴坐标 r → 源行 i：  查预构建的 rowMap[r]（O(1)，一次 GM 读）
③ 输入地址：                  addr = Σ_{k≠axis} coord[k]·s[k] + i·s[axis]
```

其中 `s[k]` 是输入视图的 strides（元素单位，来自 `gert::TilingContext::GetInputStride`）。

正确性按构造成立：每个元素的坐标分解与地址计算相互独立，无进位链、无状态初始化问题，
任意划分方式（按核分块、grid-stride）均正确，负载按输出元素数天然均衡。

## 3. 坐标分解

输出 shape 与输入相同，仅 axis 维替换为 `R = Σ repeats`。记输出各行主序 stride：

```
outStride[k] = ∏_{j>k} outDims[j]     （outDims[axis] = R，其余 = inDims[k]）
```

则分解为（rank-1 次整数除法，最后一维直接取余数，coord存的就是每一维的坐标）：

```cpp
uint64_t rem = out;
for (k = 0; k + 1 < rank; k++) {
    coord[k] = rem / outStride[k];
    rem -= coord[k] * outStride[k];
}
coord[rank-1] = rem;
```

普通整数除法即可满足正确性（bisheng 对 64 位除法生成软件模拟，约几十条指令）。
若后续 profiling 显示主拷贝 ALU 受限，可升级为魔数快除
（`Simt::UintDiv(n, magic, shift) = (n + umulhi(n, magic)) >> shift`，仅 3 条指令，
魔数由 tiling 按 `magic = floor((2^s−d)·2^64/d)+1` 预计算，与设备端
`GetUintDivMagicAndShift` 算法逐位一致），属于局部可替换优化。

## 4. r → i 源行映射（rowMap）

repeat 语义：`y[..., r, ...] = x[..., i, ...]`，其中 `i` 满足 `prefix[i] ≤ r < prefix[i+1]`
（`prefix` 为 repeats 的不含自身前缀和，`prefix[M] = R`）。

本方案预构建 `rowMap[R]`（int32），**构建分两步**（v1.1）：

```
第1步  算前缀和 prefix[M+1]:  prefix[i] = 行 i 的区间起点, prefix[M] = R
第2步  逐行展开:              对每个源行 i, 其重复区间 [prefix[i], prefix[i+1]) 内全部填 i
```

- 区间由相邻两个 prefix 唯一确定，**展开阶段无需再读 repeats**；
- repeats 含 0 的行：prefix 前后相等，区间为空自然跳过；
- 单元素 repeats（标量语义）：第 1 步构建时统一读 `repeats[0]`；
- 主拷贝每元素一次 O(1) 读（DCache 友好），替代二分查找（每元素 log₂M 次读）。

**前提约定**：`outputSize == Σ repeats` 由框架调用方保证（aclnn 的 outputSize 即按此计算），
与老路径对 `yShape[axis]` 的信任程度一致。构建阶段仍带 `r < R` 越界保护，防止错误输入写穿 workspace。

## 5. 分阶段流程（多阶段 VF_CALL + SyncAll）

```
┌─ 阶段1  分块求和    所有核的线程组并行，把 repeats 按 G 块求段和 → partials[g]    聚合成64个数，每核的repeat核
│         （gid = threadIdx·coreNum + coreIdx，核间交错认领(发牌式)：
│           G < 总线程数时块均匀散到所有核，避免负载集中在低编号核）
   SyncAll
├─ 阶段2  扫描段偏移   仅核 0 单线程，对 partials[0..G) 做不含自身扫描（原位）        还是64个数，变成了每核在输出的起始偏移
   SyncAll
├─ 阶段3  填 prefix    各线程以与阶段1相同的块映射重扫自己的块，
│         以 partials[g]（已变为基础偏移）为起点填 prefix[i]，末块补 prefix[M] = R
   SyncAll
├─ 阶段4  展开 rowMap  行粒度核间交错认领：每源行 i 填 [prefix[i], prefix[i+1]) = i，  核内再遍历输入的repeat，每个repeat  填repeat个格子
│         M 行摊给全部核×线程（发牌式），rep=0 空行区间为空自然跳过
   SyncAll
└─ 阶段5  主拷贝       按核分块并行，线程组轮转遍历本核输出区间，逐元素"分解→查表→拷贝"
```

- 块数 `G = min(4096, M)`，`chunkRows = ceil(M / G)`，串行扫描规模 ≤ 4096 次（微秒级）；
- 阶段 1/3 对 repeats 两遍读、prefix 一遍写(M)、rowMap 一遍写(R)，均为 O(M)/O(R)，远小于主拷贝 O(totalOut)；
- rowMap 展开按行粒度认领（v1 按块粒度，长尾更明显），单行巨量 rep 仍受限于单线程（已知取舍，见 §9）。

## 6. 分核方式（全部在 tiling 阶段决定）

主拷贝按输出元素均分（tiling 计算好，kernel 只消费）：

```
formerCoreOutNum = ceil(totalOut / usedCoreNum)
usedCoreNum      = ceil(totalOut / formerCoreOutNum)
tailCoreOutNum   = totalOut - formerCoreOutNum × (usedCoreNum - 1)
```

- **核间偏移在 Init 时直接烘焙进 y 的 GM 地址**：`yGm_.SetGlobalBuffer(y + coreIdx × formerCoreOutNum)`，
  VF 内只用本核局部下标 `yGm[local]` 写出；全局编号 `out = outBase + local` 仅用于坐标分解；
- 线程组按 `local = threadIdx.x; local += blockDim.x` 遍历本核区间（相邻线程写相邻地址）；
- 每核线程数按 rank 选取（寄存器压力）：rank ≤ 3 → 2048，rank ≤ 5 → 1024，否则 512。

## 7. tiling 阶段预计算的变量（全部随 tiling data 下发）

| 类别 | 字段 |
|---|---|
| 形状/stride | `rank, axis, outStrides[8], xStrides[8], repeatAxisSize(M), totalRepeatSum(R), totalOutSize` |
| 分核 | `usedCoreNum, formerCoreOutNum, tailCoreOutNum, threadNum` |
| 扫描 | `scanChunkTotal(G), scanChunkRows, isRepeatScalar` |
| workspace | `prefixOffset, rowMapOffset, partialsOffset`（userWs 内字节偏移，32B 对齐） |

kernel 侧把这些数组一次性装入 128B 的 UB 参数区（`TBuf<VECCALC>` + `DataSyncBarrier`，
参考 gather_elements_no_contiguos.h 的 B64 变体），VF 内经 `__ubuf__ uint64_t*` 访问。

workspace 布局（用户区）：

```
[partials: G × 8B] [prefix: (M+1) × 8B] [rowMap: R × 4B]，均 32B 对齐
```

## 8. 主拷贝伪码（kernel 侧真实形态）

```cpp
__simt_vf__ __aicore__ LAUNCH_BOUND(2048) inline void MainCopy(
    __gm__ T* xGm, __gm__ int32_t* rowMap, __gm__ T* yGm /*已带核偏移*/,
    __ubuf__ uint64_t* params /*outStrides/xStrides*/,
    uint64_t outBase, uint64_t coreOutNum, uint64_t rank, uint64_t axis)
{
    for (uint64_t local = threadIdx.x; local < coreOutNum; local += blockDim.x) {
        uint64_t out = outBase + local;          // 全局编号（用于分解）
        uint64_t rem = out, addr = 0;
        for (uint64_t k = 0; k + 1 < rank; k++) {
            uint64_t stride = params[OUTSTRIDE + k];
            uint64_t c = rem / stride;            // 坐标分解
            rem -= c * stride;
            uint64_t src = (k == axis) ? (uint64_t)rowMap[c] : c;   // repeat 轴换源行
            addr += src * params[XSTRIDE + k];
        }
        uint64_t src = (rank - 1 == axis) ? (uint64_t)rowMap[rem] : rem;
        addr += src * params[XSTRIDE + rank - 1];
        yGm[local] = xGm[addr];                  // 1 读 1 写
    }
}
```

## 9. 成本与已知取舍

每元素摊销：`rank-1` 次整数除法（软件模拟，约几十条指令）+ `rank` 次乘加（点积）
+ 1 次 rowMap 读 + 1 读 1 写。
相比方案二（里程计，~3 次 ALU/元素）慢，但：

- 无跨元素状态，无进位链边界条件，正确性易于审计；
- 任意划分/任意起点都正确，免初始化；
- 稳态仍是访存受限（1 读 1 写/元素），ALU 开销大部分可被内存延迟隐藏。

已知取舍：

| 项 | 说明 |
|---|---|
| rowMap 构建 | v1.1 按行粒度展开，行间负载均衡；单行巨量 rep 仍是长尾（区间不可分） |
| rowMap 空间 | prefix (M+1)×8B + rowMap R×4B workspace（R ≤ INT32_MAX 由 aclnn 门控） |
| 散乱读 | 视图本身固有，任何正确实现等价；相比 Contiguous 老路径反而少一次全量物化 |

## 10. 路由与回退规则

```
aclnn 层（WithDim / IntWithDim 入口）:
    x 非连续(IsContiguous==false) 且无零 stride 且 R ≤ INT32_MAX 且 M ≤ INT32_MAX
        → CreateView 透传视图（不做 Contiguous、不做 BOOL cast），直接下发 RepeatInterleave
    否则 → 老路径（Contiguous + VF kernel，tiling key 101/102/201/202）

tiling 层:
    InputIsView(0) 且 GetInputStride(0) 有效 且 strides 确实非连续
        → SIMT tiling（key 301）
    否则 → Norm tiling（老路径）
    （两处判定同源于视图 stride 元数据，保持一致；tiling 侧对视图做防御性硬校验）
```

## 11. 涉及文件

| 文件 | 说明 |
|---|---|
| `op_host/arch35/repeat_interleave_tiling_simt.h/.cpp` | 新增：tiling 结构 + 实现 |
| `op_host/arch35/repeat_interleave_tiling_arch35.cpp` | 修改：SIMT 优先路由，`GRAPH_PARAM_INVALID` 回退 Norm |
| `op_kernel/arch35/repeat_interleave_simt.h` | 新增：5 阶段 VF kernel |
| `op_kernel/repeat_interleave_apt.cpp` | 修改：TILING_KEY 301 分支 |
| `op_api/aclnn_repeat_interleave.cpp` | 修改：WithDim/IntWithDim 视图分支 |
| `tests/st/aclnnRepeatInterleaveWithDimNonContiguous/` | 新增：非连续 st 用例 |
