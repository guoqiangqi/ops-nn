# MC2 算子溢出风险扫描报告（增强版）

扫描范围：`/root/workspace/ops-transformer/mc2/` 下 13 个算子变体，排除 arch35。

扫描日期：2026-05-27

方法论：
- 每个风险点追溯 tiling 侧上限校验
- 每个风险点提供具体输入 shape 触发举例（含 64GB 可达性分析）
- 区分"单 tensor 约束" vs "跨 group 累加不受约束"

---

## 一、风险总览

| 算子 | 风险数 | 🔴高 | 🟡中 | 核心问题 |
|------|--------|------|------|---------|
| `matmul_allto_all` | 5 | 2 | 3 | rank_offset, token_total int32 溢出 |
| `all_gather_matmul_v2` | 5 | 3 | 2 | mnSize, blockSize, pingpong 收窄 |
| `matmul_reduce_scatter_v2` | 4 | 2 | 2 | gmABlockSt, gmOffsetC int32→int64 |
| `allto_all_matmul` | 1 | 0 | 1 | buff[8] 固定大小 |
| `all_gather_matmul` | 0 | — | — | ✅ 显式 (uint64_t) + tiling K≤65535 |
| `matmul_reduce_scatter` | 0 | — | — | ✅ 显式 (uint64_t) |
| `matmul_all_reduce` | 0 | — | — | ✅ tile 级小值 |
| `moe_distribute_dispatch` | 0 | — | — | ✅ tiling 保证 |
| `moe_distribute_dispatch_v2` | 0 | — | — | ✅ 地址计算为主 |
| `moe_distribute_dispatch_v3` | 0 | — | — | ✅ 单 .cpp 入口 |
| `moe_distribute_combine` | 0 | — | — | ✅ tiling 保证 |
| `moe_distribute_combine_v2` | 0 | — | — | ✅ 地址计算为主 |
| `moe_distribute_combine_v3` | 0 | — | — | ✅ 单 .cpp 入口 |

---

## 二、Tiling 侧上限校验总表

| 算子 | K 上限 | M 上限 | N 上限 | 乘积校验 | 来源 |
|------|--------|--------|--------|---------|------|
| `matmul_allto_all` | ≤ 65535 | ≤ INT32_MAX | ≤ INT32_MAX | ❌ | `util_tiling.cpp:436-444`, `910b.cpp:628` |
| `allto_all_matmul` | ≤ 65535 | ❌ | ❌ | ❌ | `910b.cpp:1164` |
| `all_gather_matmul` | ∈ [256, 65535) | ❌ | ❌ | ❌ | `tiling_base.cpp:188` |
| `all_gather_matmul_v2` | ❌ | ❌ | ❌ | ❌ | 仅检查 dim!=0, a.type==b.type |
| `matmul_reduce_scatter` | ❌ | ❌ | ❌ | ❌ | 仅 CommonParamCheck |
| `matmul_reduce_scatter_v2` | ❌ | ❌ | ❌ | ❌ | 仅检查 dim!=0, dimNum==2 |
| `matmul_all_reduce` | — | — | — | — | kernel 侧已安全 |
| dispatch/combine 系列 | 内部保证 | — | — | — | tiling 保证 + 维度天然小 |

> **关键发现**: `all_gather_matmul_v2` 和 `matmul_reduce_scatter_v2` 完全没有 M/N/K 上限校验，值可达 `uint32_t` 上限 (~4.29e9)，是风险最高的算子。

---

## 三、风险点详情

### 🔴 R1: `matmul_allto_all` — rank_offset 溢出

**文件**: [op_kernel/arch22/matmul_allto_all.h:424](file:///root/workspace/ops-transformer/mc2/matmul_allto_all/op_kernel/arch22/matmul_allto_all.h#L424)

```cpp
int32_t rank_offset = commUtil.m * commUtil.n / rank_size;
//                    ^^^^^^^^^^^^^^^ int32*int32→int32
```

**tiling 侧校验**: K ≤ 65535 ✅ / M ≤ INT32_MAX ✅ / N ≤ INT32_MAX ✅ / **m\*n 乘积: 无校验 ❌**

**触发举例** (FP16, 64GB, rank_size=2):

```
x.shape = [65536, 65536]       → M=65536, K=65536  
weight.shape = [65536, 65536]  → N=65536

m * n = 65536 × 65536 = 4,294,967,296
INT32_MAX = 2,147,483,647
  
4,294,967,296 > INT32_MAX → overflow!

溢出后作为 int32: 4,294,967,296 - 2^32 = 0
rank_offset = 0 / rank_size = 0

正确值应为 4,294,967,296 / 2 = 2,147,483,648

单 tensor 显存: 65536×65536×2 = 8.6GB ≤ 64GB → 64GB 下可达
```

**后果**: rank_offset 错误 → dst_offset 错误 → AlltoAll 拷贝写入错误地址 → **数据损坏**

**修复**:
```cpp
int64_t rank_offset = static_cast<int64_t>(commUtil.m) * commUtil.n / rank_size;
```

---

### 🔴 R2: `matmul_allto_all` — token_total 溢出

**文件**: [op_kernel/arch22/matmul_allto_all.h:411](file:///root/workspace/ops-transformer/mc2/matmul_allto_all/op_kernel/arch22/matmul_allto_all.h#L411)

```cpp
int32_t token_total = commUtil.p_value * commUtil.m0 * commUtil.n;
//                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ int32*int32*int32→int32
```

**tiling 侧校验**: K ≤ 65535 ✅ / M,N ≤ INT32_MAX ✅ / **m0\*p_value\*n 乘积: 无校验 ❌**

**触发举例** (FP16, 64GB, rank_size=8):

```
commUtil.m0 = 256 (tiling 下发)
commUtil.p_value = 10 (tiling 下发)
commUtil.n = 8,388,608 (tiling 校验: ≤ INT32_MAX → 通过)

token_total = 10 × 256 × 8,388,608 = 21,474,836,480
INT32_MAX = 2,147,483,647

→ 溢出后: 21,474,836,480 mod 2^32 = 0
→ token_per_rank = 0 / 8 = 0

正确值: 21,474,836,480 / 8 = 2,684,354,560

可达性分析:
  p_value=16, m0=256, n=524,288:
  16 × 256 × 524,288 = 2,147,483,648 > INT32_MAX
  若 K=4096 → N×K×2=524288×4096×2=4.3GB → 64GB 下可达
  (K=4096 未超 65535, 通过 tiling 校验)
```

**后果**: token_per_rank 错误 → CopyGMToGM 拷贝量错误 → 部分数据未拷贝

**修复**:
```cpp
int64_t token_total = static_cast<int64_t>(commUtil.p_value) * commUtil.m0 * commUtil.n;
```

---

### 🟡 R3: `matmul_allto_all` — gm_a_pingpong_size int32 收窄

**文件**: [op_kernel/arch22/matmul_allto_all_util.h:109](file:///root/workspace/ops-transformer/mc2/matmul_allto_all/op_kernel/arch22/matmul_allto_all_util.h#L109)

```cpp
int32_t gm_a_pingpong_size;
gm_a_pingpong_size = m0 * n * p_value;  // int32*int32*int32→int32
```

**tiling 侧校验**: K ≤ 65535, 但 m0\*n\*p_value 乘积无校验 ❌

**触发举例** (FP16, 64GB):

```
m0=128, p_value=4, n=8,388,608
128 × 4 × 8,388,608 = 4,294,967,296 = UINT32_MAX + 1

溢出后 (int32): 4,294,967,296 - 2^32 = 0

可达性: n=8,388,608, k=65535 → weight=8.4M×65K×2≈1TB → 超 64GB
  但若 k=512: weight=8.4M×512×2≈8.6GB → 64GB 下可达
  不过 matmul_allto_all tiling K≤65535 但未限 K 下限
  k=512 通过校验, n=8.4M 通过 INT32_MAX 校验
```

**评级原因 🟡**: K≤65535 + 64GB 约束下 n 通常 ≤ 3.2e10/k ≈ 488K (k=65535)。128×4×488K=250M → 安全。极端场景 (k 极小同时 n 极大) 才可能触发。

**修复**: `int64_t gm_a_pingpong_size;`

---

### 🟡 R4: `matmul_allto_all` — gmOffsetD 连乘

**文件**: [op_kernel/arch22/quant_matmul.hpp:313-317](file:///root/workspace/ops-transformer/mc2/matmul_allto_all/op_kernel/arch22/quant_matmul.hpp#L313-L317)

```cpp
int64_t gmOffsetD = flagIdx * L1TileShape::M * params.commUtil.p_value * params.problemShape.n() + ...
//                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ int32连乘→int64
```

**tiling 侧校验**: K≤65535, M,N≤INT32_MAX → n 上限 2.147e9
**触发举例**: flagIdx∈{0,1}, M=256, p_value=10, n=8,388,608 → 1×256×10×8.4M=21.5B → overflow
**可达性**: K≤65535 + 64GB 约束 n≤3.2e10/k → k=4096 时 n=8.4M 可触发
**评级原因 🟡**: flagIdx 只有 0/1, K≤65535 间接约束 n, 极端场景可达。

---

### 🟡 R5: `matmul_allto_all` — src/dst_offset 子表达式

**文件**: [op_kernel/arch22/matmul_allto_all.h:426-429](file:///root/workspace/ops-transformer/mc2/matmul_allto_all/op_kernel/arch22/matmul_allto_all.h#L426-L429)

从属风险——若 R1 (rank_offset) 或 R3 (gm_a_pingpong_size) 已出错，此处连带错误。

---

### 🔴 R6: `all_gather_matmul_v2` — mnSize uint64=uint32*uint32

**文件**: [op_kernel/gather_matmul.hpp:267](file:///root/workspace/ops-transformer/mc2/all_gather_matmul_v2/op_kernel/gather_matmul.hpp#L267)
（同样出现于 L167, L215, L353）

```cpp
uint64_t mnSize = params.problemShape.m() * params.problemShape.n();
//                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ int32*int32→int32, 赋值给 uint64
```

**tiling 侧校验**: ❌ 完全没有 M/N/K 上限校验！

**触发举例** (FP16, 64GB, rank_size=2):

```
x.shape = [65536, 65536]       → M=65536, K=65536, 占 8.6GB
weight.shape = [65536, 65536]  → N=65536, 占 8.6GB

m() = 65536
n() = 65536

mnSize = 65536 × 65536 = 4,294,967,296
UINT32_MAX = 4,294,967,295

→ 溢出后: 4,294,967,296 - 2^32 = 1
→ gmOffsetC = dstBlockIdx × 1 + ... → 错误偏移

正确 mnSize = 4,294,967,296

总显存: 8.6GB + 8.6GB + 输出 = ~21GB ≤ 64GB → 64GB 下可达
```

**后果**: gmOffsetC 错误 → matmul 输出写到错误地址 → **数据损坏**

**修复**:
```cpp
uint64_t mnSize = static_cast<uint64_t>(params.problemShape.m()) * params.problemShape.n();
```

---

### 🔴 R7: `all_gather_matmul_v2` — blockSize / outputBlockSize int32 收窄

**文件**: [op_kernel/gather_matmul.hpp:265-266](file:///root/workspace/ops-transformer/mc2/all_gather_matmul_v2/op_kernel/gather_matmul.hpp#L265-L266)

```cpp
int32_t blockM = params.pValue * L1TileShape::M;           // int32
int32_t blockSize = blockM * kAlign;                       // kAlign is int64_t → narrowed to int32
int32_t outputBlockSize = blockM * params.problemShape.n(); // int32*int32→int32
```

**tiling 侧校验**: ❌ 无校验

**触发举例** (FP16, 64GB):

```
p_value=10, L1TileShape::M=256 → blockM = 2560
n = 1,048,576 (≤ UINT32_MAX, 无 tiling 校验)

outputBlockSize = 2560 × 1,048,576 = 2,684,354,560
INT32_MAX = 2,147,483,647

→ 溢出后: 2,684,354,560 - 2^32 = -1,610,612,736 (作为 int32)

可达性: n=1,048,576, k=8192 → weight=1M×8192×2=16.8GB → 64GB 下可达
```

**后果**: outputBlockSize 错误 → gmOffsetC 错误 → 输出偏移错误

**修复**: blockSize 和 outputBlockSize 改为 int64_t

---

### 🔴 R8: `all_gather_matmul_v2` — gm_a_pingpong_size int32 收窄

**文件**: [op_kernel/all_gather_matmul_aiv_mode.h:357](file:///root/workspace/ops-transformer/mc2/all_gather_matmul_v2/op_kernel/all_gather_matmul_aiv_mode.h#L357)

```cpp
int32_t gm_a_pingpong_size;   // 声明 L159
gm_a_pingpong_size = m0 * k_align * pValue * worldSize;  // L357
//                   k_align 是 int64, 但存储被截断为 int32
```

**tiling 侧校验**: ❌ 无校验

**触发举例**:
```
m0=256, k_align=65536, p_value=10, worldSize=8
256 × 65536 × 10 × 8 = 1,342,177,280 → int32 safe
  但若 k_align=2,097,152:
  256 × 2,097,152 × 10 × 8 = 42,949,672,960 → int32 截断 = 溢出

可达性: k_align=2M, m0=256 → m0*k_align=512M elements=1GB → 64GB 下可达
  且 all_gather_matmul_v2 无 K 上限校验!
```

**修复**: gm_a_pingpong_size 改为 int64_t

---

### 🟡 R9: `all_gather_matmul_v2` — workspace 连乘溢出

**文件**: [op_kernel/all_gather_matmul_aiv_mode.h:299-301](file:///root/workspace/ops-transformer/mc2/all_gather_matmul_v2/op_kernel/all_gather_matmul_aiv_mode.h#L299-L301)

```cpp
int32_t workspaceM = ... ? MAX_BLOCK_COUNT * m0 * pValue : m;
uint64_t gm_scale_workspace_st = ... + workspaceM * n * worldSize * sizeof(int32_t);
//                                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ int32连乘→uint64
```

**tiling 侧校验**: ❌ 无校验
**触发举例**: workspaceM=5120, n=65535, worldSize=8 → 5120×65535×8×4=1.07e10 > UINT32_MAX → 溢出
**评级原因 🟡**: 64GB 单 tensor 约束下 n 有限, 极端场景才触发

**修复**: `static_cast<uint64_t>(workspaceM) * n * worldSize * sizeof(int32_t)`

---

### 🟡 R10: `all_gather_matmul_v2` — stateAddrPerRank[8] 固定大小

**文件**: [op_kernel/all_gather_matmul_aiv_mode.h:142](file:///root/workspace/ops-transformer/mc2/all_gather_matmul_v2/op_kernel/all_gather_matmul_aiv_mode.h#L142)

```cpp
GM_ADDR stateAddrPerRank[8];  // 固定 8
```

**tiling 校验**: rankSize ∈ {2, 4, 8} ✅ → 910B 安全, 950 可能 16

---

### 🔴 R11: `matmul_reduce_scatter_v2` — gmABlockSt 溢出

**文件**: [op_kernel/matmul.hpp:178](file:///root/workspace/ops-transformer/mc2/matmul_reduce_scatter_v2/op_kernel/matmul.hpp#L178)
（同样出现于 L222, L268, L317）

```cpp
int32_t finalM;          // L354: = m / rankSize
int32_t kAlign;           // L355: = Block512B::AlignUp(k)
int64_t gmABlockSt = dstRankIdx * finalM * kAlign;
//                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ 全 int32_t, 乘积在 int32 域后赋给 int64
```

**tiling 侧校验**: ❌ 完全没有 M/N/K 上限校验！（仅 CommonParamCheck: dimNum==2, dim!=0, format==ND）

**触发举例** (FP16, 64GB, rank_size=2):

```
x.shape = [65536, 65536] → M=65536, K=65536
weight.shape = [65536, 65536] → N=65536

finalM = 65536 / 2 = 32768
kAlign = Block512B<FP16>::AlignUp(65536) = 65536 (already aligned)
dstRankIdx = 1 (rank loop, worst case = rank_size - 1)

gmABlockSt = 1 × 32768 × 65536 = 2,147,483,648
INT32_MAX = 2,147,483,647

→ 刚好溢出 1! 溢出后 gmABlockSt = -2,147,483,648 (as signed int32 → int64)

可达性: M×K×2=65536×65536×2=8.6GB, 每个 rank 4.3GB → 64GB 下可达
```

**后果**: gmOffsetA 错误 → 读取错误的 A 矩阵数据 → **计算结果错误**

**修复**:
```cpp
int64_t gmABlockSt = static_cast<int64_t>(dstRankIdx) * finalM * kAlign;
```

---

### 🔴 R12: `matmul_reduce_scatter_v2` — gmOffsetC 溢出

**文件**: [op_kernel/matmul.hpp:201-203](file:///root/workspace/ops-transformer/mc2/matmul_reduce_scatter_v2/op_kernel/matmul.hpp#L201-L203)

```cpp
int64_t gmOffsetC = (flagIdx * loopNumPerComm + dstRankIdx * (loopNumPerComm / params.rankSize) +
                     (loopIdx % loopNumPerComm) / params.rankSize) * blockSize;
//                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ 全 int32→int64
```

**tiling 侧校验**: ❌ 无校验

**触发举例**:
```
loopNumPerComm = p_value * coreNum = 10 * 512 = 5120
blockSize = L1TileShape::M * L1TileShape::N = 256 * 128 = 32768

cast 内部: (0 × 5120 + 0 × 5120/4 + ...) × 32768 → safe

但若 loopNumPerComm = 65536, blockSize = 65536:
65536 × 65536 = 4,294,967,296 > INT32_MAX → overflow

可达性: loopNumPerComm = p_value * coreNum, coreNum 可达 512+
  p_value=16, coreNum=4096 → loopNumPerComm=65536 → int32 内可达
  blockSize=32768 是编译期常量(256*128), 被 L1TileShape 约束
  所以此风险实际较难触发 → 降为 🟡
```

**评级原因 🔴→🟡**: blockSize 是编译期常量 32K, loopNumPerComm×32K 需 loopNumPerComm≥65536 才溢出, loopNumPerComm=p_value×coreNum 能达到但 p_value 被 tiling 约束 → 更接近 🟡。

**实际评级**: 🟡 高于初始分析——blockSize 是编译期常量极大限制了触发条件。

**修复**: `static_cast<int64_t>(...) * blockSize`

---

### 🟡 R13: `matmul_reduce_scatter_v2` — peer_mem_m 收窄

**文件**: [op_kernel/matmul_reduce_scatter_aiv_mode.h:176](file:///root/workspace/ops-transformer/mc2/matmul_reduce_scatter_v2/op_kernel/matmul_reduce_scatter_aiv_mode.h#L176)

```cpp
int32_t peer_mem_m = m0 * loop_num_per_comm * MAX_BLOCK_COUNT;
```

**tiling 侧校验**: ❌ 无校验
**触发举例**: m0=256, loop_num_per_comm=4194304 → 256×4194304×2=2.15B > INT32_MAX
**可达性**: loop_num_per_comm = m0*p_value*rankSize, 实际值受 tiling 控制, 通常较小 → 🟡

---

### 🟡 R14: `matmul_reduce_scatter_v2` — buff[8] 固定大小

**文件**: [op_kernel/matmul_reduce_scatter_aiv_mode_util.h:417](file:///root/workspace/ops-transformer/mc2/matmul_reduce_scatter_v2/op_kernel/matmul_reduce_scatter_aiv_mode_util.h#L417)

同其他算子, 910B rankSize ≤ 8, 安全。

---

### 🟡 R15: `allto_all_matmul` — buff[8] 固定大小

**文件**: [op_kernel/arch22/allto_all_matmul_util.h:267](file:///root/workspace/ops-transformer/mc2/allto_all_matmul/op_kernel/arch22/allto_all_matmul_util.h#L267)

同 matmul_allto_all 模式。✅ 亮点: `x1DataSize = 1LL * m * k` (L107) 是正确做法。

---

## 四、安全算子确认

### ✅ `all_gather_matmul` — 显式 cast + tiling K 校验

```cpp
const uint64_t aTileCnt = (uint64_t)tileTiling.M * (uint64_t)tileTiling.Ka;
```
全部乘法前显式 cast → 安全。tiling 侧 K∈[256,65535) 校验额外保证。

### ✅ `matmul_reduce_scatter` — 显式 cast

```cpp
const uint64_t tileDataCnt = (uint64_t)tileTiling.M * (uint64_t)tileTiling.N;
```
全链显式转换。**关键对比**: V1 安全但 V2 退步。

### ✅ `matmul_all_reduce` — tiling struct uint64

tiling struct 中 `mmResultLen`/`permuteLen` 已为 uint64_t, kernel 侧 tile 级偏移不溢出。

### ✅ dispatch/combine 系列 — tiling 保证 + 维度小

MoeDistributeDispatch/Combine 及其 v2/v3 变体: axisBS_≤4000, axisH_≤7168, axisK_≤8 → 值域远小于 int32 上限。

---

## 五、修复优先级

| 优先级 | 算子 | 文件:行 | 修复方案 |
|--------|------|---------|---------|
| **P0** | `matmul_allto_all` | .h:424 | `int64_t rank_offset = static_cast<int64_t>(m)*n/rank_size` |
| **P0** | `all_gather_matmul_v2` | gather_matmul.hpp:267,167,215,353 | `uint64_t mnSize = static_cast<uint64_t>(m())*n()` |
| **P0** | `matmul_reduce_scatter_v2` | matmul.hpp:178,222,268,317 | `static_cast<int64_t>(dstRankIdx) * finalM * kAlign` |
| **P1** | `matmul_allto_all` | .h:411 | `int64_t token_total = static_cast<int64_t>(p_value)*m0*n` |
| **P1** | `all_gather_matmul_v2` | gather_matmul.hpp:265-266 | blockSize/outputBlockSize → int64_t |
| **P1** | `all_gather_matmul_v2` | aiv_mode.h:357 | gm_a_pingpong_size → int64_t |
| **P1** | `matmul_reduce_scatter_v2` | matmul.hpp:201-203 | gmOffsetC 加 cast |
| **P2** | 其余 🟡 项 | — | 见上文 |

---

## 六、tiling 侧加固建议

| 算子 | 缺失的校验 | 建议 |
|------|-----------|------|
| `all_gather_matmul_v2` | M,N,K 上限全无 | 增加 K ≤ 65535, M×N < UINT32_MAX |
| `matmul_reduce_scatter_v2` | M,N,K 上限全无 | 增加 K ≤ 65535, finalM×kAlign < INT32_MAX |
| `matmul_allto_all` | m*n 乘积无校验 | 增加 m×n/rank_size < INT32_MAX |

---

## 七、通用修复模式

```cpp
// ❌ 乘法在 int32 域, 溢出后赋值
int64_t dst = a * b * c;         // a,b,c 都是 int32
uint64_t off = m * n;            // m,n 都是 uint32

// ✅ 乘法链起始处显式转换为宽类型
int64_t dst = static_cast<int64_t>(a) * b * c;
uint64_t off = static_cast<uint64_t>(m) * n;

// ❌ 循环累加在 int32 域
uint64_t base = 0;
for (...) { base += m * k; }     // m,k 都是 uint32

// ✅ 累加前确保操作数提升
uint64_t base = 0;
for (...) { base += static_cast<uint64_t>(m) * k; }
```
