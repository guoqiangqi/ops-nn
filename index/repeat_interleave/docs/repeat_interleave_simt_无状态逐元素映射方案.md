# RepeatInterleave SIMT 非连续输入支持 — 方案一：无状态逐元素映射

> 状态：**v1.1（两步构建 srcRowTab）已实施**（分支 simt-rowmap-prefix）。构建拆为
> "阶段3 填 prefix[M+1] → 阶段4 按行粒度展开 srcRowTab"两步，主拷贝保持无状态逐元素映射；
> v1 融合式构建见提交 7e815813a；方案二（里程计）见分支 simt-odometer
> （`repeat_interleave_simt_里程计方案.md`）。
> 全链路流程图（aclnn→tiling→kernel 逐层判定与双路径）：`repeat_interleave_simt_flow.html`。
> 另：M ≤ 2048 的 UB 快速路径（层级 warp-scans + `asc_shfl_up`）**已实施**，见 §12。

## 1. 背景与目标

RepeatInterleave 现有实现基于 VF（向量）指令，要求输入连续：

- aclnn 层无条件调用 `l0op::Contiguous(x)`，非连续视图会先物化一份连续拷贝（一次全量额外搬运 + 额外内存）；
- kernel 层按 `mergedDims`（batch/repeat/cp 三段合轴）用 `DataCopy` 搬运，要求 cp 段内存连续。

本方案使用 **SIMT（标量多线程）** 实现，逐元素计算输入地址，天然支持任意 stride 的视图输入：

- 支持 rank 1~4 维、任意 axis、任意非零 strides（转置/切片/permute 视图）；
- 典型场景：2 维输入 dim0 连续、dim1 非连续（跳取），repeat 在 dim0；3 维输入 dim1/dim2 同时非连续；
- `repeats` 支持 1D tensor（长度等于 axis 维大小）与单元素 tensor（标量语义）；
- 12 种数据类型全支持（BOOL 走原始字节拷贝，不做 cast）；
- stride=0 的 broadcast（expand）视图回退老路径（aclnn 层检测）。

## 2. 核心思想

输出 `y` 是连续分配的，因此每个输出元素有一个连续的全局线性编号 `out ∈ [0, totalOut)`。
对每个输出元素独立完成三步推导（**无任何跨元素状态**）：

```
① 全局下标 → 输出多维坐标：  用整数除法除以输出各行主序 stride（魔数快除为可选升级，见 §3）
② repeat 轴坐标 r → 源行 i：  查预构建的 srcRowTab[r]（O(1)，一次 GM 读）
③ 输入地址：                  addr = Σ_{k≠axis} dimIdx[k]·s[k] + i·s[axis]
```

其中 `s[k]` 是输入视图的 strides（元素单位，来自 `gert::TilingContext::GetInputStride`）。

正确性按构造成立：每个元素的坐标分解与地址计算相互独立，无进位链、无状态初始化问题，
任意划分方式（按核分块、grid-stride）均正确，负载按输出元素数天然均衡。

## 3. 坐标分解

输出 shape 与输入相同，仅 axis 维替换为 `R = Σ repeats`。记输出各行主序 stride：

```
outStride[k] = ∏_{j>k} outDims[j]     （outDims[axis] = R，其余 = inDims[k]）
```

则分解为（rank-1 次整数除法，最后一维直接取余数，dimIdx 存的就是每一维的坐标）：

```cpp
IdxT rem = out;   // IdxT: int32(key 301)/int64(key 302), 32 位时除法明显更快
for (k = 0; k + 1 < rank; k++) {
    dimIdx[k] = rem / outStride[k];
    rem -= dimIdx[k] * outStride[k];
}
dimIdx[rank-1] = rem;
```

普通整数除法即可满足正确性（bisheng 对 64 位除法生成软件模拟，约几十条指令；
32 位实例下除法为原生指令）。
若后续 profiling 显示主拷贝 ALU 受限，可升级为魔数快除
（`Simt::UintDiv(n, magic, shift) = (n + umulhi(n, magic)) >> shift`，仅 3 条指令，
魔数由 tiling 按 `magic = floor((2^s−d)·2^64/d)+1` 预计算，与设备端
`GetUintDivMagicAndShift` 算法逐位一致），属于局部可替换优化。

## 4. r → i 源行映射（srcRowTab）

repeat 语义：`y[..., r, ...] = x[..., i, ...]`，其中 `i` 满足 `prefix[i] ≤ r < prefix[i+1]`
（`prefix` 为 repeats 的不含自身前缀和，`prefix[M] = R`）。

本方案预构建 `srcRowTab[R]`（int32），**构建分两步**（v1.1）：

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

> 2026-09-18 起大 M 路径阶段 1-3 已替换为 **SIMD 前缀和相位**（移植自 PR #10057，见 §13）；
> 下图为替换前旧实现（五阶段），保留作历史与回退参考（git 历史 / simt-rowmap-prefix 分支）。
>
> 2026-09-18 新增 **M == 1 广播退化路径**（见 §14）：repeat 轴形状为 1 时 prefix 恒 [0, R]、
> 全部输出行源行恒 0，跳过前缀和/srcRowTab 全部机制与全部 SyncAll 直落主拷贝（axis 维 srcIdx
> 编译期折叠为 0，免 srcRowTab 读），workspace 用户区归零。三级路由：M==1 广播 / M≤2048 小M
> 快速路径（§12）/ 大M SIMD 相位（§13）。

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
├─ 阶段4  展开 srcRowTab  行粒度核间交错认领：每源行 i 填 [prefix[i], prefix[i+1]) = i，  核内再遍历输入的repeat，每个repeat  填repeat个格子
│         M 行摊给全部核×线程（发牌式），rep=0 空行区间为空自然跳过
   SyncAll
└─ 阶段5  主拷贝       按核分块并行，线程组轮转遍历本核输出区间，逐元素"分解→查表→拷贝"
```

**当前大 M 流程（SIMD 相位 + 展开 + 拷贝，3 次 SyncAll）**：

```
┌─ SIMD 前缀和相位   VF 相位(DMA 批量 + 矩阵双扫描, repeat_interleave_prefix_simd.h):
│   Phase A 各核扫自身 repeats 切片(哨兵移位存局部排他布局, 核总和 → coreSum)
│   SyncAll(扫描核数>1)
│   Phase B 各核冗余归约前序核和, 读回自身切片加偏移原位写回 = 全局排他前缀
│   尾核补写 prefix[M] = R
   SyncAll
├─ 阶段4  展开 srcRowTab  行粒度核间交错认领(同下, 原样保留)
   SyncAll
└─ 阶段5  主拷贝       按核分块并行(原样保留)
```

- 块数 `G = min(4096, M)`，`chunkRows = ceil(M / G)`，串行扫描规模 ≤ 4096 次（微秒级）；
- 阶段 1/3 对 repeats 两遍读、prefix 一遍写(M)、srcRowTab 一遍写(R)，均为 O(M)/O(R)，远小于主拷贝 O(totalOut)；
- srcRowTab 展开按行粒度认领（v1 按块粒度，长尾更明显），单行巨量 rep 仍受限于单线程（已知取舍，见 §9）；
- M ≤ 2048 时本流程退化（G=M 每块 1 行，阶段 1/3 沦为搬运），规划中的 UB 快速路径见 §12。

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
- 各相位线程数按工作量自适应 + CopyMain 的 LAUNCH_BOUND 分档（见 §15）：scan/expand 按 M、
  copy 按本核 coreOutNum，均 warp 对齐封顶 2048；threads ≤ 512 时 copy 选低 bound 实例化
  （每线程寄存器 ×4）。旧结论"运行时降线程换不来寄存器"仅在所有档共享同一 bound 时成立
  （历史上 rank 三档因此废弃）；bound 随档位重设后该限制解除。

## 7. tiling 阶段预计算的变量（全部随 tiling data 下发）

| 类别 | 字段 |
|---|---|
| 形状/stride | `rank, axis, outStrides[8], xStrides[8], repeatAxisSize(M), totalRepeatSum(R), totalOutSize` |
| 分核 | `usedCoreNum, formerCoreOutNum, tailCoreOutNum, threadNum`（threadNum=2048 恒定，仅作小M门控基准/扫描上限，kernel 各相位自行缩放） |
| 扫描 | `isRepeatScalar, prefixInUb, ubPrefixN, prefixTileNum, prefixOffset, coreSumOffset, srcRowTabOffset` |

> 2026-09-20 字段类型：小值字段（usedCoreNum/threadNum/rank/axis/repeatAxisSize/totalRepeatSum/
> isRepeatScalar/prefixInUb/ubPrefixN/prefixTileNum）已由 int64 改 **uint32**——值域 ≤ INT32_MAX
> 由门控保证，kernel 侧免窄化 cast；former/tailCoreOutNum/totalOutSize（key 302 可超 int32）、
> workspace 偏移与 strides（视图跨度可超 int32）保持 int64。仅改非连续（SIMT）结构体，
> Norm/Small 结构不动；host 侧 setter 单点补 cast（成员保持 int64 共用）。
| workspace | `prefixOffset, srcRowTabOffset, partialsOffset`（userWs 内字节偏移，32B 对齐） |

kernel 侧把两组 stride 装入两个具名 UB 缓冲（`TBuf<VECCALC>` + `DataSyncBarrier`，
参考 gather_elements_no_contiguos.h 的 B64 变体），VF 内经 `__ubuf__ IdxT*` 访问；
IdxT 由 tiling 按输出元素总数与 x 视图跨度是否 ≤ INT32_MAX 选 int32(key 301)/int64(key 302)。

workspace 布局（用户区）：

```
[partials: G × 4B] [prefix: (M+1) × 4B] [srcRowTab: R × 4B]，均 32B 对齐
（prefix/partials 值域 ≤ R ≤ INT32_MAX，恒 uint32）
```

## 8. 主拷贝伪码（kernel 侧真实形态）

```cpp
// IdxT: tiling 按输出元素总数/x 视图跨度是否 ≤ INT32_MAX 选 int32(key 301)/int64(key 302)
__simt_vf__ __aicore__ LAUNCH_BOUND(2048) inline void MainCopy(
    __gm__ T* xGm, __gm__ int32_t* srcRowTab, __gm__ T* yGm /*已带核偏移*/,
    __ubuf__ IdxT* outStrides, __ubuf__ IdxT* xStrides,
    IdxT outBase, IdxT coreOutNum, uint32_t rank, uint32_t axis)
{
    for (IdxT outIdx = threadIdx.x; outIdx < coreOutNum; outIdx += blockDim.x) {
        IdxT out = outBase + outIdx;         // 全局编号（用于分解）
        IdxT rem = out, srcOffset = 0;
        for (uint32_t k = 0; k + 1 < rank; k++) {
            IdxT stride = outStrides[k];
            IdxT c = rem / stride;            // 坐标分解
            rem -= c * stride;
            IdxT src = (k == axis) ? (IdxT)srcRowTab[c] : c;   // repeat 轴换源行
            srcOffset += src * xStrides[k];
        }
        IdxT src = (rank - 1 == axis) ? (IdxT)srcRowTab[rem] : rem;
        srcOffset += src * xStrides[rank - 1];
        yGm[outIdx] = xGm[srcOffset];            // 1 读 1 写
    }
}
```

## 9. 成本与已知取舍

每元素摊销：`rank-1` 次整数除法（软件模拟，约几十条指令）+ `rank` 次乘加（点积）
+ 1 次 srcRowTab 读 + 1 读 1 写。
相比方案二（里程计，~3 次 ALU/元素）慢，但：

- 无跨元素状态，无进位链边界条件，正确性易于审计；
- 任意划分/任意起点都正确，免初始化；
- 稳态仍是访存受限（1 读 1 写/元素），ALU 开销大部分可被内存延迟隐藏。

已知取舍：

| 项 | 说明 |
|---|---|
| srcRowTab 构建 | v1.1 按行粒度展开，行间负载均衡；单行巨量 rep 仍是长尾（区间不可分） |
| srcRowTab 空间 | prefix (M+1)×4B + srcRowTab R×4B workspace（R ≤ INT32_MAX 由 aclnn 门控） |
| 散乱读 | 视图本身固有，任何正确实现等价；相比 Contiguous 老路径反而少一次全量物化 |

## 10. 路由与回退规则

```
aclnn 层（WithDim / IntWithDim 入口, isSimt 嵌入公共流程, 无独立分支函数）:
    门控 = DAV_3510(arch35) 且 x 非连续(IsContiguous==false) 且无零 stride 且 rank ≤ 4
           且 R ≤ INT32_MAX 且 M ≤ INT32_MAX（IsSimtNonContiguousPath）
    isSimt=true  → CreateView 透传视图（不做 Contiguous、不做 BOOL cast），下发 RepeatInterleave(V1)
    isSimt=false → 原 Contiguous 物化 + BOOL cast 流程
    V1/V2 选择   → !isSimt && IsRepeatInterleaveV2Support（SIMT 为 950 专属、V2 为 910B 专属，
                   平台互斥；视图不进 V2，!isSimt 为显式不变量）
    repeats 预处理(InitializeTensor)/形状校验/ViewCopy/收尾两路共用

tiling 层（公共流程 TilingBaseClass::DoTiling 唯一, 非连续判断嵌入各阶段）:
    GetShapeAttrsInfo  → 共用解析(视图感知), 填 rank_/isView_/xStrides_
    IsCapable          → isSimt_ = 视图 且 rank ∈ [1,4] 且 strides 非连续（判断槽位）
    DoOpTiling         → isSimt_ ? DoSimtOpTiling(防御校验+分块+索引宽度) : 原 Norm 分块
    GetTilingKey       → isSimt_ ? 301/302 : 101/102/201/202
    GetWorkspaceSize   → isSimt_ ? 系统区+srcRowTab/partials/prefix : 系统区
    PostTiling         → isSimt_ ? 下发 Simt 结构(UB 扣 DCache) : 下发 Norm/Small 结构
    （两处判定同源于视图 stride 元数据, 保持一致; SIMT 分支内对 rank/R/M 做防御性硬校验）
```

## 11. 涉及文件

| 文件 | 说明 |
|---|---|
| `op_host/arch35/repeat_interleave_tiling_normal.h/.cpp` | 修改：SIMT 结构(301/302)、状态成员与分支点嵌入 Norm tiling 类公共流程各阶段 |
| `op_host/arch35/repeat_interleave_tiling_simt.cpp` | 新增：Norm 类 SIMT 成员函数实现单放（无独立流程/无单独头文件） |
| `op_host/arch35/repeat_interleave_tiling_arch35.cpp` | 修改：入口仅构造 Norm 类走公共流程（无 SIMT 分流） |
| `op_kernel/arch35/repeat_interleave_simt.h` | 修改：srcRowTab 双路径 kernel（小M warp-scans / 大M SIMD 相位 + 展开 + gather） |
| `op_kernel/arch35/repeat_interleave_prefix_simd.h` | 新增：大M SIMD 前缀和相位（移植自 PR #10057，见 §13） |
| `op_kernel/repeat_interleave_apt.cpp` | 修改：TILING_KEY 301 分支 |
| `op_api/aclnn_repeat_interleave.cpp` | 修改：WithDim/IntWithDim 公共流程嵌入 isSimt 分支（视图直传 + V1/V2 短路 + DAV_3510 arch 门控） |
| `tests/st/aclnnRepeatInterleaveWithDimNonContiguous/` | 新增：非连续 st 用例 |

## 12. 小 M UB 快速路径（层级 warp-scans + asc_shfl_up）— 已退役（2026-09-23）

> **退役说明**：本节为历史设计记录。真机 A/B 实测 SIMD 矩阵扫描（§13 同源引擎）优于本节
> warp-scans 方案：`RepeatInterleaveSmallMPrefixExpand` VF、prefixUbBuf/groupSums 缓冲、
> `ubPrefixN` tiling 字段已全部删除，小 M 路由由 SIMD-UB 版承接（§17）。

> 门控 `repeatAxisSize(M) ≤ 2048` 时启用，与 §5 五阶段**双路径共存**（tiling 以
> `prefixInUb` 标志路由；M > 2048 仍走五阶段）。前置研究结论：Ascend950 系映射
> `dav-3510`（`__NPU_ARCH__ == 3510`），`asc_shfl_up`（uint32 原生重载）经 ccec
> 编译级验证可在 `__simt_vf__` 内使用（需显式 `#include "simt_api/device_warp_functions.h"`，
> 该头不被 asc_simt.h 默认引入）；`warpSize = 32` 为编译器内置常量。

### 12.1 动机

M ≤ 2048 时五阶段退化：`G = min(4096, M) = M`、每块 1 行，阶段 1/3 沦为逐元素搬运，
真正的计算全压在阶段 2 核 0 单线程上，却仍要付满 4 次 SyncAll 与 partials/prefix 的
GM 往返——小形状场景下这些固定开销是主要成本。

### 12.2 结构（2 次 VF + 1 次 SyncAll）

每核**冗余**计算完整 prefix 到自己的 UB（(M+1+W)×4B ≤ ~8.5KB，W = threadNum/32 ≤ 64），
prefix 部分跨核零同步：

```
┌─ VF_A: SmallMPrefixExpand（每核独立，核内 3 次 asc_syncthreads）:
│   ① 每线程 1 元素载入（threadNum=2048 恒 ≥ M，空线程 local=0）
│   ② warp 内 5 轮 asc_shfl_up 扫描（纯寄存器，零 barrier）
│   ③ 末 lane 写组总和 → 线程0 小扫描组基 → 各线程 buf[t+1] = 组基 + inc 落 prefix
│   ④ 行粒度发牌展开 srcRowTab（读 UB prefix，写 GM srcRowTab，同 §5 阶段4）
└─ SyncAll                                    ← 全 kernel 仅此一次跨核同步（srcRowTab 需全员完成）
VF_B: 主拷贝（不变，两路径共用）
```

对比五阶段（5 VF + 4 SyncAll）：GM workspace 仅剩 srcRowTab（R×4B），partials/prefix
区间消失；每核冗余读 M×4B（≤8KB×核数，可忽略）。

### 12.3 核内层级 warp-scans 算法（CUB BLOCK_SCAN_WARP_SCANS 结构）

```cpp
// ① 每线程 1 个元素: 门控保证 M ≤ threadNum=2048（threadNum 固定 2048 后恒 chunk=1,
//    旧版 chunk=⌈M/threadNum⌉ 连续段归约已随之删除）; 空线程 local=0, 全员参与扫描
uint32_t local = (t < M) ? rep[t] : 0;               // GM→寄存器, isRepeatScalar 统一读 [0]
// ② warp 内 Hillis-Steele: 5 轮 asc_shfl_up + lane>=d guard, 纯寄存器零 barrier
uint32_t inc = local;
for (d = 1; d < 32; d <<= 1)
    if (lane >= d) inc += asc_shfl_up(inc, d);        // uint32 原生重载
// ③ 末 lane 写组总和(inclusive 即组内总和) → 线程0 原位独占扫描 W ≤ 64 项 → 组基
// ④ 各线程直接落 prefix: buf[t+1] = 组基 + inc —— inclusive 前缀和即到本元素为止的 prefix
//    (段基视角: 段基 = 组基 + (inc − local), 落笔值 = 段基 + local, 两项相消);
//    buf[0]=0 由线程0补写; buf[M]=R 由末线程自然落笔
// ⑤ 行粒度发牌展开 srcRowTab: gid = threadIdx*coreNum + coreIdx, 区间 [buf[i], buf[i+1]) 填 i
```

四个关键细节（实施时最易错处，均经 host 仿真验证）：

1. **warp 扫的是"每线程 1 个元素"**——partial warp/非 32 整除全部消解（空线程贡献 0）；
   旧版"每线程连续段"（chunk = ⌈M/threadNum⌉）在 threadNum 三档时代存在，
   threadNum 固定 2048 后 chunk 恒为 1，已特化删除（门控 `min(UB_MAX, threadNum)` 保不变式）；
2. **线程号序 = 元素序**（lane t 对应元素 t），warp 间才能直接用"前缀 warp 总和"作基；
3. **落笔值 = 组基 + inc**（即"段基 + local"，段基漏加 inc−local 项是仿真首轮捕获的 bug：
   M=2 时 prefix[2] 少加 rep[0]——特化后该 bug 类随串行段一起消失）；
4. **barrier 精确计数：核内 3 次 asc_syncthreads**（③组总和后 / ④组基后 / ⑤prefix写完后）。

### 12.4 同构回退项（未实施，留作真机异常时的逃生舱）

结构完全不变，仅 ② 的"warp 内 shfl 扫描"替换实现：

- **层级-UB**：组内 5 轮 Hillis-Steele 走 UB ping-pong（每轮 1 次 syncthreads，约 +5 barrier）；
- **Raking-lite**：前 64 线程私有连续段串行归约 + 段和小数组 + 单线程 64 项扫描（4 barrier）。

均为 ~20 行局部替换，不触碰 ①④⑤ 与门控/路由。

### 12.5 门控与边界

- 门控（tiling `CalcSmallMPartition`）：`repeatAxisSize ≤ min(2048, threadNum)`
  （SMALL_M_PREFIX_UB_MAX 与"每线程 1 元素"不变式）且
  `(M+1+W)×4B + 256B ≤ ubSize_`；经 `prefixInUb`/`ubPrefixN`(=M+1) 下发，
  PostTiling 两条路径均显式 set（大 M 置 0，防未初始化值进 kernel）；
- 该路径 workspace 只申请 srcRowTab；isRepeatScalar 统一读 repeats[0]；
- M=1：仅线程 0 有活，其余 local=0 参与扫描，成立；
- **st 用例**：现有用例 M 全 ≤ 2048 走新路径，id 14（M=5000）保五阶段路径覆盖。

### 12.6 与各扫描方案对照（M = 2048，threadNum = 2048）

| 方案 | 新接口 | barrier | 串行深度 | 备注 |
|---|---|---|---|---|
| 现行五阶段（小 M 退化） | 无 | 4 次 SyncAll | M（核0 单线程） | 阶段 1/3 沦为搬运 |
| 预载 + 单线程 UB 扫描 | 无 | 2 | ~2048 | 最简备选（~15 行） |
| 全宽 Hillis-Steele | 无 | ~11 | log₂M | sparse_slice 先例；barrier 吃掉深度优势 |
| Raking-lite（§12.4 回退） | 无 | 4 | ~130 | warp 原语不可用时首选回退 |
| **层级 warp-scans + shfl（已实施）** | asc_shfl_up | **3+1 SyncAll** | **~65（仅 W 项小扫描）** | L1 纯寄存器零 barrier，全员参与 |

选型结论：小扫描段是**延迟受限**而非吞吐受限，以"串行深度 × barrier × UB 流量"组合择优；
warp 原语经编译级验证可用后，层级 warp-scans 即最优（曾担心的接口风险由
"编译验证 + 仿真 + 同构回退"三层兜底）。

### 12.7 实施记录

- host 仿真（/tmp/opencode/smallm_sim）：shfl_up 语义数组模拟，Part A 前缀和聚焦
  （M ∈ {1..2048} 16 档边界 × threadNum {512,1024,2048} × 4 rep 模式）+ Part B 端到端
  （rank/axis/形状/strides 穷举），共 **1836 用例全过**（首轮捕获段基漏加 bug，见 12.3 细节3）；
- 构建：`build.sh --pkg --soc=ascend950` 全过（ophost/binary/package），asc_shfl_up
  在真实 kernel 构建链中编译通过；
- 真机 st：15 用例待跑（14 例走新路径 + id 14 大 M 走五阶段）；
- 2026-09 追记：threadNum 三档改固定 2048（寄存器预算由编译期 LAUNCH_BOUND 决定，
  运行时降线程换不来寄存器）→ 小 M 恒 chunk=1，①⑤ 特化为每线程 1 元素（串行段删除，
  落笔简化为 buf[t+1]=组基+inc）；门控加 min(SMALL_M_PREFIX_UB_MAX, threadNum)；
  仿真移植后重跑 **1720 用例全过**。曾评估 UB srcRowTab（各核冗余、可去掉唯一 SyncAll），
  因 srcRowTab 大小由 R（输出轴长，上限 INT32_MAX）而非 M 决定、UB 装不下一般情形而放弃。

### 12.8 备忘：扩展步骤同构收敛（未实施，以后再说）

`FillSrcRowTab`（阶段4，k:127）与 `SmallMPrefixExpand` ⑥（k:197）是同一条行粒度发牌算法
（gid = t×coreNum+coreIdx 交错认领 + 区间填值 + r<totalRepeatSum 越界防御），唯一差别是
prefix 读地址空间：大M 读 GM（M>2048 装不进 UB），小M 读本核 UB（冗余驻留）。可抽
`__simt_callee__` inline helper（双 prefix 指针 + flag，两处调用），gid 认领逻辑单一事实源，
约 12 行去重；代价是重构已验证代码，故暂缓。

### 12.9 追记：CalcSimtOutStrides off-by-one 修复（2026-09-17）

- **缺陷**：tiling 侧 outStrides 公式 `dim = (k == axis_) ? R : xDim[k+1]` 的 axis 条件
  错判 `k`（stride[k] 的乘数是**第 k+1 维**，应判 `k+1 == axis_`）——R 落进 stride[axis]、
  M 落进 stride[axis-1]，**rank ≥ 2 全部算错**（如 input (8,480,34)/axis=1 输出 (8,R,34)：
  得 (480R, R, 1)，正确 (34R, 34, 1)）；rank=1 幸免（循环不执行）。
- **来源**：首个 SIMT 提交 7e815813a 即存在，历次重构原样搬运。
- **未检出原因**：rowmap_sim/smallm_sim 对该公式**独立实现且实现正确**（outDims 构造式），
  sim 从不调用 tiling 代码；st 需真机未跑。真机上所有 rank≥2 非连续用例将输出错位结果。
- **修复**：改为 outDims 先构造输出形状（axis 维替换为 R）再求行主序 strides，与两个 sim
  同构；穷举暴力对照（rank 1-4 × axis 全位 × 尺寸组合 × R，kernel 分解约定 vs 里程计，
  /tmp/opencode/outstrides_check）**7680 case 全过**；构建过，两 sim 回归全过（8040+1720）。
- **配套**：DumpSimtTilingInfo 补 outStrides/xStrides 字段（若有此 dump，真机日志可直接
  看出本次错位）。
- **教训**：host sim 不覆盖 tiling 实现是覆盖盲区（spec 正确 + 实现漂移 = sim 全绿但真机
  必挂）；后续可补 tiling UT（mock TilingContext 直调各 Calc* 函数）堵住该类缺口。

## 13. 大M 前缀和 SIMD 相位（移植自 PR #10057）— 已实施（分支 simt-prefix-simd，2026-09-18）

### 13.1 动机与收益模型

大M 路径旧阶段 1-3 的三处短板：① repeats 两遍 SIMT 标量 4B GM 读（LSU 粒度）；
② 阶段 2 核0 单线程串行扫 G≤4096 项（最长依赖链）；③ O(M) 标量加。SIMD 相位以
`DataCopyPad` 整 tile MTE 批量读（双缓冲流水）+ 矩阵双扫描（[vfLen×cols] 矩阵，列向
Gather 扫 + 行携带，约 `(rows+cols)` 向量操作/tile）+ 前序核和冗余归约（并行替代串行
段基扫描）替换。GM 字节流量持平略增（prefix 写 3 遍 vs 1 遍），收益在读/写粒度与并行度。

### 13.2 结构（见 op_kernel/arch35/repeat_interleave_prefix_simd.h）

```
Phase A  各核扫自身 repeats 切片(矩阵双扫描, tile 间标量携带)
         哨兵移位写出: 存包含式前缀但目的地址+1, 切片起点写 0 → 局部排他布局
         核总和 → coreSum[coreIdx]
         (末 tile 存 dataLen-1 个: 丢弃末元素=核总和, dataLen==1 时存 0 个)
SyncAll  (仅扫描核数 > 1; 全员核到达, 含空切片核)
Phase B  核 1..N-1: 冗余归约 coreSum[0..coreIdx) → 读回自身切片加偏移原位写回
         (核 0 的值已是全局量, 跳过)
尾核     补写 prefix[M] = R(FillSrcRowTab 区间 [prefix[i], prefix[i+1]) 最后一端)
```

- 核划分: `scanCoreNum = min(usedCoreNum, M)`(大M 恒 = usedCoreNum), floor 制
  (前 N-1 核各 `M/N` 行, 尾核 = `M/N + 余量`, 恒 ≥ 1);
- tile = `prefixTileNum`(tiling: avail/(2×dtype+4B), int32 ≈ 10K/int64 ≈ 6.5K 项);
- isRepeatScalar(标量 repeats): 仿射直填 `prefix[p] = p×r0`(全局值, 免扫描免 PhaseB),
  U=int64 防御路径为标量扫描窄化(aclnn 已统一 cast, 仅直调 op 绕过时到达)。

### 13.3 移植适配清单（相对 PR 原码, 寄存器指令序列逐字保留）

1. V=int32 钉死(R ≤ INT32_MAX 双重门控); PR 的 `castTraitB322B64` 本仓不存在,
   且 PR 只支持加宽 cast——改为 **aclnn SIMT 分支把 int64 repeats 统一 `l0op::Cast`
   int32** 后下发(值 ≤ R 保证安全), kernel 热路径只剩 U==V 原位扫描(其最简路径);
2. 全员核参与(scanCoreNum = blockDim), 无 PR 的早退核——结构性消灭其 SyncAll
   语义风险与 coreSum 越界读两个 WIP 缺陷;
3. M+1 布局: 哨兵移位产 M 项与 `prefix[i]=excl(i)` 逐位相同, 尾核补写 prefix[M]=R;
4. 单次 InitBuffer(repeats 双缓冲×dtype + VECOUT tile×4B + coreSum 小暂存),
   无 PR 的 `pipe_.Reset()`——strides 缓冲不被冲掉, Phase B 免重配;
5. 参数命名对齐(PR 的形参对调写法已还原为清晰语义: scanAddr/transposeAddr);
6. 归约 DMA 按 scanCoreNum 精确读(PR 按 GetBlockNum 读越界)。

### 13.4 tiling/workspace 变更

- 字段净 -1: 删 `scanChunkTotal/scanChunkRows/partialsOffset`, 增 `prefixTileNum/coreSumOffset`;
- workspace 大M 布局: `[prefix (M+1)×4B][coreSum 核数×4B][srcRowTab R×4B]`(均 32B 对齐);
- `SIMT_UB_RESERVED` 256→512(strides 双缓冲 + 杂项)。

### 13.5 验证记录

- 语义模型仿真(/tmp/opencode/rowmap_sim `SimdPrefixSim`): 核划分 × tile 划分 ×
  哨兵/PhaseA/B × 仿射路径逐级模拟, M ∈ {1..1000} × 核数 {1..50} × tile
  {1..4096 含 64/65/128/129 边界} × rep 模式(随机含 0/首行巨量/全零)——
  **10500 case 全绿**(8040 旧 + 2460 新); smallm_sim 1720 回归全过;
- 构建 ascend950 SUCCESS(AscendC::Reg 全套内建在真实 kernel 编译链通过;
  途中修复 GetPhyAddr const 限定的 cast);
- **未覆盖**: 矩阵双扫描的 Reg 机制级正确性(语义模型按黑盒处理)——真机 st 验证
  (id14 M=5000 天然走本路径), 异常回退路径为 simt-rowmap-prefix 分支(旧 SIMT 扫描)。

### 13.6 与 PR #10057 的能力边界差异

本移植仅取其前缀和相位; PR 的消费端(源驱动散射/二分搜索/in-UB 变体/9 个 tiling key)
不引入——我们的 srcRowTab 输出驱动 gather(负载与 repeats 分布无关) + 双 key 结构保持不变。

## 14. M == 1 广播退化路径 — 已实施（2026-09-18）

### 14.1 原理

repeat 轴形状 M = 1 时：`prefix = [0, R]`（唯一源行 i = 0，区间 [0, R)），
故所有输出行 j 的源行恒为 0——整个算子退化为 **axis 切片广播**：
`y[..., j, ...] = x[..., 0, ...]` 对全部 j ∈ [0, R)。前缀和、srcRowTab 物化、
gather 内 srcRowTab 逐元素读全部无意义，可整体跳过。

### 14.2 实现（0 新 tiling 字段 / 0 新 key）

tiling data 已携带 `repeatAxisSize`，kernel 自行判断：

- **Process**（simt.h）: `repeatAxisSize == 1` → 跳过小M/SIMD 两分支与全部 SyncAll，
  直落主拷贝；核间零依赖（源直读 x，输出按核分区），广播拷贝无任何跨核屏障；
- **主拷贝 M==1 独立广播特化**（2026-09-21，替代旧 axisOne 运行时三元方案）：
  独立 VF `RepeatInterleaveSimtCopyMainBroadcast`，启动入口按 axisOne 四路分发
  （broadcast/general × bound）。**零步长技巧**：Init 在屏障前将 `xStrides[axis]` 置零，
  轴维贡献 `dimIdx*0` 自动归零——广播循环塌缩为无表无谓词的均匀 strided-gather，
  `srcRowTab` 不进签名（未物化表**结构上不可达**，取代旧三元短路保护），axis/axisOne
  形参皆免；rank==1 退化为纯填充 `y[out] = x[0]`（rem*0 恒 0）。通用版 CopyMain 相应删除
  axisOne 参数与三元（恒有表可查）。旧方案（axisOne 运行时参数 + 三元短路，代价广播路径
  每元素一条谓词化 load 槽位）已废弃；
- **Init**: M==1 跳过 prefixUbBuf/cumSum 缓冲初始化（strides UB 保留，拷贝要用）；
- **workspace**（tiling_simt.cpp `CalcSimtWorkspaceUserSize`）: M==1 → 用户区归零
  （prefix 8B + coreSum + srcRowTab 4R 全免）。安全性：total = 16MB 系统区 + 0 仍非空，
  runtime 必传非空 workspace；设备侧 `GetUserWorkspace = sysPtr + RESERVED_WORKSPACE`
  恒非空（apt.cpp 双守卫通过），且与非 SIMT 路径（用户区恒 0）同构。

### 14.3 性能含义

补上性能模型缺口：旧判据"SIMT 赢 ⟺ D·es > 4·avgRep"在 M=1 时 avgRep=R，
R 大则 SIMT 必输（D=1、R=1M：老路径物化 extra≈2·es，SIMT extra=8MB srcRowTab 流量）。
广播化后 SIMT extra = 0（同源 D 元素驻缓存，读侧仅 1 次 DRAM），M=1 场景
SIMT 严格占优，另省 4R workspace。

### 14.4 验证

- 语义模型（rowmap_sim）: `CopyMainAddr` 加 axisOne 镜像；M==1 不物化 prefix/srcRowTab
  （空表 + `.at()` 访问，误读立即抛错），10500 case 全绿；smallm_sim 1720 回归过；
- 构建 ascend950 SUCCESS；st case 12（base=[5,1] 转置 → view=[1,5], M=1）天然覆盖。

### 14.5 同族未实施想法

标量 repeats（isRepeatScalar=1）时 srcRowTab[j] = j/r0 闭式，同样免 4R 物化，
但需往 gather 内层塞整数除法，收益不确定——留待真机数据后再议。

## 15. 相位线程数自适应 + CopyMain LAUNCH_BOUND 分档 — 已实施（2026-09-20）

### 15.1 机制事实（工具链实证）

- `LAUNCH_BOUND(N)` = `__attribute__((cce_launch_bounds(N)))`（`__clang_cce_defines.h:39`），
  **编译期**决定该 VF 的每线程寄存器预算（寄存器文件 / N）；另有 `__maxnreg__(N)` 可直接设上限；
- bound 是**函数级**属性：多个 `__simt_vf__` 各用各的 bound 完全合法（独立编译、独立启动）；
  同一 VF 经模板参数实例化多档 bound 亦合法（cce 15 接受模板依赖的 attribute 参数，本节构建已验证）；
- 运行时 `dim3(n)` 低于 bound 合法（`asc_vf_call → cce::async_invoke` 无一致性校验，bound 为上限语义）；
- **历史教训**：rank 三档(2048/1024/512)废弃的真因是所有档共享同一 `LAUNCH_BOUND(2048)`——
  运行时降线程不改变已分配寄存器，只损失并行度；bound 随档位重设后该限制解除。

### 15.2 实现

各相位线程数 kernel 内本地推导（0 新 tiling 字段；threadNum 仍下发 2048，仅作小M门控基准）：

| 相位 | 公式 | 说明 |
|---|---|---|
| SmallMPrefixExpand | `scanThreads = AlignUp(M, 32)` | 每线程 1 元素（≥M），M=8 时 1 warp 替代 64 |
| FillSrcRowTab | `expandThreads = AlignUp(min(2048, M), 32)` | 发牌总量 = M 行（大M路径实际恒 2048，防御式） |
| CopyMain | `copyThreads = AlignUp(min(coreOutNum, 2048), 32)`，每核独立 | grid-stride 总量 = 本核输出数；coreOutNum=0 跳过启动 |

CopyMain 加模板参数 `uint32_t kBound`（LAUNCH_BOUND(kBound)）与 VF 运行时参数 `axisOne`；
统一启动入口（`RepeatInterleaveLaunchCopyMain`）单级分发——axisOne 直传 VF（免模板分发，
单实例族），仅 bound 档走模板实例化（`threads ≤ SIMT_COPY_BOUND_LOW(512)` 低档每线程
寄存器 ×4，否则 2048 档；LAUNCH_BOUND 是编译期寄存器分配，物理上不可运行时参数化）；
与小M门控一致，`groupSums` 恒按 64 warp 预留（scanThreads ≤ 2048），Init 无需改动。

### 15.3 验证与待办

- rowmap_sim 镜像每相位公式 + sweep 补 512 档：12100+ case 全绿；smallm_sim 1720 回归过；
- 构建 ascend950 SUCCESS（模板依赖 attribute 可编译性实证）；st 15 用例待真机回归；
- **档位阈值 512 为初值**，真机扫描（小/中/大 coreOutNum × 301/302 key）后调优；
  若要验证"全量低档"策略（大输出也用低 bound 换寄存器），改 `SIMT_COPY_BOUND_LOW` 与
  `copyThreads` 封顶即可，单点改动；
- scan/expand 未分档（寄存器轻量，仅运行时缩放消空转）；若真机证明 scan 也受益再补档。

## 16. 坐标分解优化（借鉴 gather_elements_no_contiguos.h）— 已实施（2026-09-20）

### 16.1 魔数除法（commit 1）

- **原状**：CopyMain 每元素坐标分解做 rank-1 次 `rem / stride` 硬件整除（除法 20-40+ 周期）
- **借鉴**（gather_elements 同款，均为工具链官方 API）：
  `Simt::UintDiv(n, magic, shift)` = `(n + __umulhi(n, magic)) >> shift`（~3-5 周期），
  魔数由 `GetUintDivMagicAndShift` 标量代码每核计算一次（仅 k+1&lt;rank 的维参与除法）；
  该参考算子作为已发布调优实现选择 UintDiv，是"3510 整除昂贵"的最强旁证
- **实现**：分解全程切无符号域 `SimtUDivT<IdxT>`（被除数/坐标/偏移恒非负）；
  outStrides/outMagic/outShift 三张 UB 表分立（步长表 + 快除参数表）；魔数经局部变量中转写入
  （LocalTensor operator() 返回代理类型无法直接绑 `T&`——gather 用成员数组同因）
- **约束**（已核实）：UintDiv/magic 仅 unsigned（非负域 ✓）；32 位路径 divisor ≤ INT32_MAX
  由 key 301 门控天然保证（totalOutSize ≤ INT32_MAX ⟹ outStrides ≤ INT32_MAX）
- **验证**：rowmap_sim 逐行移植魔数算法（32/64 双宽度 UintDivSim/GetMagicSim），
  专用等价网格（38 除数 × 6000 被除数，含 1/2 的幂/非 2 幂/INT32_MAX 边界/倍数邻域）
  + CopyMainAddr 全网格改走 UintDivSim 与 RefAddr 精确除法对照——12108 case 全绿；
  构建 + 打包 SUCCESS；真机 A/B 待做（预期计算受限形状收益最大）

### 16.2 coreOffset 循环起点（commit 2）；axis=0 特化已回退（2026-09-21）

- **coreOffset 烘焙进循环起点**（gather 模式）：`for (out = coreOffset + tid; out < outEnd;
  out += blockDim)`——全局编号直用于坐标分解与写出，免每元素一次 `outBase + local` 加法；
  y 基址不再烘焙核偏移（Init 简化），outEnd = outBase + coreOutNum 启动时算好；
- **axis=0 特化（已回退）**：曾实现独立 VF 函数 `RepeatInterleaveSimtCopyMainAxisZero`
  （rank==1 免分解直查表；rank>1 dim0 查表剥离、余维纯坐标，免每元素 axis 谓词），回退原因：
  量化后收益仅 (rank-1)+1 条 VF 一致比较/元素（ALU 层面 ~15-20%），而 gather 拷贝核大概率
  带宽受限、墙钟收益存疑；实例数翻倍（8/dtype）+ launch 4 路分发的代价不成立。
  真机 A/B 若证明计算受限可重新评估；
- 验证：语义不变（覆盖集与地址计算等价），rowmap_sim 12108 回归全绿；
  构建 + 打包 SUCCESS；真机 A/B 待做。

## 17. 前缀和引擎定案：SIMD 一统 + UB/GM 16K 字节路由（2026-09-23 实测定案）

三引擎 A/B（warp-scan / SIMD-UB / SIMD-GM，机制见 git 03c47e2bf）真机实测结论：
**SIMD 矩阵扫描优于 SIMT warp-scan**。warp-scan 退役（§12），A/B 选择器
（`SIMT_PREFIX_ENGINE`/`PrefixEngine()`）随定案删除——"正式 MR 前移除"待办就此了结。

### 17.1 最终路由（tiling `CalcSimtPrefixRouting`，prefixInUb 0/1）

| 版本 | 门控 | 机制 |
|---|---|---|
| **SIMD-UB**（prefixInUb=1） | int32 repeats（MatrixScanVf 限定，aclnn 已统一 cast）∧ **M × dtype < 16KB**（PR #10057 isCumSumInUb 同款门槛，int32 → M < 4096）∧ UB 预算（repeats 双缓冲 2×M×4B + 转置暂存 M×4B + 预留 ≤ simtUbSize） | 每核冗余：DMA repeats 进 UB TQue → 一次性 `MatrixScanVf` 原位包容式扫描 → `ExpandSrcRowTabUb` 展开（i==0 分支替代 PR 前置零块哨兵）；核间零依赖，仅展开后一次 SyncAll |
| **SIMD-GM**（prefixInUb=0） | 兜底（任意 M；int64 直调旁路） | 多核分片矩阵双扫描 + 两遍式核间合并（§13），prefix[M+1] 驻 GM |

- R ≤ INT32_MAX 由 DoSimtOpTiling 全局强制，UB 版 int32 inclusive 值域天然安全，无需单独门控
- **expand 线程数统一封顶 2048**：M 门槛从 2048 放宽到 4096 后 UB 版展开必须封顶
  （原引擎-1 路径 `SimtAlignWarp(M)` 未封顶，本次一并修正）；两版展开共用同一公式
- `ubPrefixN` tiling 字段删除（warp-scan 专用死字段）；`prefixInUb` 语义 = SIMD-UB 路由位

### 17.2 验证

- 构建 + 打包 SUCCESS；rowmap_sim 12108 / contig_seg_sim 20000 全绿（数学不变）；
  smallm_sim（warp-scan 镜像）随引擎退役停跑
- ophost UT：18 失败 = force-SIMT 既有集合，**零新增**（ubPrefixN 删除改变 Simt 结构
  序列化字节，红集合不变；11 通过不变）
- 真机回归：小 M 用例（M ≤ 128）走 SIMD-UB，case 14（M=5000 > 4096）走 SIMD-GM

## 18. 表版主拷贝 rank×axis 编译期特化 — 已实施（2026-09-22）

gather 式全特化的**简洁写法**：特化维度全部走模板参数，源码零乘法。

- **CopyMain 加 `kRank/kAxis` 模板参数**（10 合法组合：rank1:1 + rank2:2 + rank3:3 + rank4:4），
  运行时 rank/axis 形参删除；前 rank-1 维逐维 `if constexpr` **手动展开**（≤3 轮，不赌编译器
  unroll 折叠）：轴维谓词编译期折叠（轴维 `srcRowTab[dimIdx]` 查表、其余维坐标直用），末维
  `if constexpr (kAxis == kRank-1)` 折叠；**rank==1 简并免费获得**（分解三块全灭，直查表）
- **分发用模板阶梯**：`LaunchAxis<kRank, kTry, T, IdxT>`（`axis == kTry` 命中 bound 两档，否则
  编译期递归 kTry-1，门控保证必命中）+ rank 平铺四档；替代手写 28 个 call 站点
- **构建实证教训**：`SimtUDivT<IdxT>` 是 non-deduced context（typename），阶梯调用必须
  **显式写全模板实参** `<kRank, kTry, T, IdxT>`，只给前两个会挂 `couldn't infer IdxT`
- **广播版不动**：axis 无关（零步长）无谓词可折叠，rank 保持运行时
- **账**：源码净增 ~40 行（1 个函数体改造 + 1 个 6 行阶梯模板 + 4 行平铺）；实例
  表版 10×2×2×12 = 480 + 广播 48 = 528（原 96，×5.5）——五个模板维度
  (T/IdxT/kBound/kRank/kAxis) 对源码都是零成本，只乘实例
- **决策依据**：收益 = 每元素 2~4 条 VF 一致比较（ALU ~15-20%），是否兑现取决于真机
  计算/带宽受限结论（§17 三引擎 A/B 顺带回答）；若带宽受限本节整体回退
- 验证：仿真数学不变（CopyMainAddr 镜像本就覆盖全 rank×axis），12108 + 1720 全绿；
  构建 + 打包 SUCCESS

## 19. 主拷贝回退全部组合特化 — 回归单一通用 VF（2026-09-22）

为先把方案主干看清爽，主拷贝的全部组合特化回退为**单一通用 VF**
（rank/axis/M==1 全运行时，每元素"分解→查表/直用→点积"三步）：

| 回退项 | 引入 commit | 归宿 |
|---|---|---|
| axis=0 独立 VF | 69d9844b8/771806f87 | 早已回退（b68747cba，§16.2） |
| LAUNCH_BOUND 分档（512/2048） | d6418e893 | CopyMain 单档 2048 |
| M==1 广播独立 VF（零步长） | cffc0cc3e | **广播退化机制保留**（免前缀和/srcRowTab/SyncAll），主拷贝回归 axisOne 三元承接 |
| rank×axis 编译期特化（10 组合 + LaunchAxis 阶梯） | 2189946a3 | 回归运行时循环 |
| ~~连续段批量主拷贝~~ | d93661bc0 | **保留（通用方案非组合特化）**：运行时段识别 + 双路路由，见下 |

- **保留的主干与性能件**：魔数除法、outStrides/outMagic/outShift 三表无符号域、coreOffset
  烘焙、三前缀和引擎 A/B（§17）、M==1 广播退化（§14）、相位线程数自适应、
  **连续段批量主拷贝**（运行时识别"repeat 轴后源地址连续的稠密后缀段"，每段一次坐标分解 +
  段内 16/8/4/2/1B 阶梯宽字节拷贝；无段/段短/广播时自动路由回逐元素表版——与回退项不同，
  它是单一通用 VF 的运行时分支而非组合特化，随本次一并恢复，去 kBound 单档化）
- **实例账**：主拷贝 表版+连续段 2 VF × 2 IdxT × 12 dtype = **48**（回退前 528+）
- **取回方式**：各特化为独立 commit，真机 A/B 定去留后按需 cherry-pick/重放；重加优先级看
  瓶颈类型——计算受限 → rank×axis/bound 分档；带宽受限 → 连续段批量方向
- 验证：rowmap_sim 12108 + smallm_sim 1720 全绿；构建 + 打包 SUCCESS
