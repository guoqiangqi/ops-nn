# BatchNorm 系列 4 算子 VL 写死检视报告

> 检视范围：`norm/batch_norm`、`norm/batch_norm_v3`、`norm/batch_norm_grad`、`norm/batch_norm_grad_v3`
> 检视目标：定位代码中与 VL(Vector Length / VReg 大小) 相关的写死常量，并参考近三个月已有的 VL 派生化整改提交给出结论。
> 检视依据：每条结论均附带具体文件路径与行号，所有引用代码均来自当前工作树。

---

## 0. 总体结论

| 算子 | host 侧 VL 来源 | kernel 侧 VL 来源 | 是否存在 VL 写死 |
|---|---|---|---|
| `batch_norm` | 动态（`compileInfo->vectorLength` ← `Ops::Base::GetVRegSize`） | 动态（`platform::GetVRegSize()`） | **有（间接）**：`batch_norm_rar_block_split_r.h:1469` 与 `batch_norm_tiling_rar_block_split_r_arch35.cpp:40` 的 `FIRST_VCADD_RESULT_MAX_NUM = 128`（= `2*VL_FP32`，初版遗漏 host 一处，见 2.5 节位置 D） |
| `batch_norm_v3` | 动态（`compileInfoPtr->vectorLength` ← `Ops::Base::GetVRegSize`） | **存在 `return 256U;` 写死回退分支** | **有**：`batch_norm_v3.h:58` 在 `__CCE_AICORE__ != 310 && __NPU_ARCH != 5102` 时返回写死的 `256U`；非 arch35 路径的 `ELEM_PER_REP_FP32 = 64` 等也是写死 |
| `batch_norm_grad` | 动态（`compileInfo->vlFp32` ← `Ops::Base::GetVRegSize`） | 动态（`platform::GetVRegSize()`） | **有（间接）**：`batch_norm_grad_common.h` 多个 cache 常量按 VL=256B/64 写死 |
| `batch_norm_grad_v3` | 动态（`compileInfo->vlFp32` ← `Ops::Base::GetVRegSize`） | 动态（`platform::GetVRegSize()`） | **有（间接）**：`batch_norm_grad_v3_split_r1_regbase.h` 复制同一组 cache 常量；非 arch35 路径的 `batch_norm_grad_v3_base_common.h` 中 `ELEM_PER_REP_FP32 = 64` 等也是写死 |

四个算子的 **host 侧 tiling** 已全部通过 `Ops::Base::GetVRegSize(context) / sizeof(float)` 派生 VL，无写死。问题集中在 **kernel 侧**：要么在 `GetVRegSize()` 的回退分支里写死 `256U`，要么把 VL 派生量（如 64、256、768、1536 等）当作 cache 容量/索引字面量直接写死。host 侧另有 `FIRST_VCADD_RESULT_MAX_NUM = 128`（2.5 节位置 C/D）属 VL 派生量写死，以及一批「值恰好等于 VL 倍数」的策略阈值（2.7 节，经核实非 VL 写死，无需修改）。

---

## 1. Host 侧 VL 来源（已全部派生，无写死）

四个算子的 host tiling 在 `TilingPrepareForXxx` 阶段统一调用平台接口写入 `compileInfo->vlFp32 / vectorLength`，tiling 运行时再读 `compileInfo->vlFp32`。

### 1.1 `batch_norm`

`norm/batch_norm/op_host/arch35/batch_norm_tiling_base.cpp:299-300`
```cpp
vlFp32_ = static_cast<uint64_t>(compileInfo->vectorLength) / FLOAT32_BYTES;
vlFp16_ = static_cast<uint64_t>(compileInfo->vectorLength) / FLOAT16_BYTES;
```
`compileInfo->vectorLength` 来自平台接口，见 `batch_norm_tiling.cpp:50`：
```cpp
compileInfo->vectorLength = Ops::Base::GetVRegSize(context);
```

### 1.2 `batch_norm_v3`

`norm/batch_norm_v3/op_host/batch_norm_v3_tiling_arch35.cpp:73`
```cpp
vl = compileInfoPtr->vectorLength / sizeof(float);
```
`compileInfoPtr->vectorLength` 来自 `batch_norm_v3_tiling.cpp:50`：
```cpp
compileInfo->vectorLength = Ops::Base::GetVRegSize(context);
```

### 1.3 `batch_norm_grad`

`norm/batch_norm_grad/op_host/batch_norm_grad_tiling.cpp:928`
```cpp
compileInfo->vlFp32 = Ops::Base::GetVRegSize(context) / sizeof(float);
```
tiling 中使用：`batch_norm_grad_tiling.cpp:52` `vlFp32 = static_cast<uint64_t>(compileInfo->vlFp32);`

### 1.4 `batch_norm_grad_v3`

`norm/batch_norm_grad_v3/op_host/batch_norm_grad_v3_tiling.cpp:962`
```cpp
compileInfo->vlFp32 = Ops::Base::GetVRegSize(context) / sizeof(float);
```
tiling 中使用：`batch_norm_grad_v3_tiling.cpp:142` `vlFp32 = static_cast<uint64_t>(compileInfo->vlFp32);`

---

## 2. Kernel 侧 VL 写死问题（核心发现）

### 2.1 【高危】`batch_norm_v3` kernel 中 `GetVRegSize()` 存在写死 `256U` 回退分支

**位置**：`norm/batch_norm_v3/op_kernel/arch35/batch_norm_v3.h:53-60`

```cpp
__aicore__ inline constexpr uint32_t GetVRegSize()
{
#if __CCE_AICORE__ == 310 || __NPU_ARCH == 5102
    return AscendC::VECTOR_REG_WIDTH;
#else
    return 256U;
#endif
}
```

**问题**：
- 当编译宏 `__CCE_AICORE__ != 310` 且 `__NPU_ARCH != 5102` 时，**直接返回写死的 `256U`**。
- 当前 Ascend 950（arch35）下 `__CCE_AICORE__ == 310` 命中动态分支，故现网行为正确；但一旦未来新增架构未及时更新这两个宏判断，就会静默回落到 256B，可能导致 VL 不匹配。

**影响范围**：该 `GetVRegSize()` 被 5 个 infer kernel 文件 include 并用于派生 `VECTOR_LENGTH` / `VL_FP32`：
- `batch_norm_v3_infer.h:37-38`
- `batch_norm_v3_infer_last_channel.h:36-37`
- `batch_norm_v3_infer_last_channel_continuous_a.h:36-37`
- `batch_norm_v3_infer_last_channel_small_a.h:35-36`
- `batch_norm_v3_infer_small_ab1.h:35-36`

每个文件均按以下模式派生：
```cpp
static constexpr uint16_t VECTOR_LENGTH = GetVRegSize();
static constexpr uint16_t VL_FP32 = VECTOR_LENGTH / sizeof(float);
```

**对比参考**：四个算子中只有 `batch_norm_v3` 自己定义了这个带写死回退的 `GetVRegSize()`；其余三个算子都直接调用 `platform::GetVRegSize()`（无写死回退）。建议统一改用 `platform::GetVRegSize()`，或将回退分支改为编译期 `static_assert(false, "unsupported arch")`，至少改成与 `norm_common/op_kernel/reduce_common_regbase.h:31-38` 一致的写法。

### 2.2 【中危】`norm_common` 公共 `GetVRegSize()` 也存在同样的写死 `256U` 回退

**位置**：`norm/norm_common/op_kernel/reduce_common_regbase.h:31-38`

```cpp
namespace NormCommonRegbase {
__aicore__ inline constexpr uint32_t GetVRegSize()
{
#if __CCE_AICORE__ == 310
    return AscendC::VECTOR_REG_WIDTH;
#else
    return 256U;
#endif
}
```

**问题**：
- 与 2.1 类似，`else` 分支写死 `256U`。
- **比 2.1 更窄**：只判 `__CCE_AICORE__ == 310`，未补 `__NPU_ARCH == 5102` 分支。也就是说在 DAV_5102 架构上，`norm_common` 这条路径会走 `return 256U;`，而 `batch_norm_v3.h` 的路径会走 `AscendC::VECTOR_REG_WIDTH`，**同一编译单元内对 VL 的取值可能不一致**。
- 紧接着该文件第 71 行还有独立的写死常量：
  ```cpp
  constexpr uint32_t ONCE_VECTOR_SIZE = 256;   // 写死 VL_BYTES
  ```
  近三个月的整改提交 `b55fcd4f2` 已在描述中点名此处为「残留风险，本 PR 未消除，需后续整改」，理由是被约 15 个 norm 算子的 arch35 kernel 共用，回归面过大。

**对四个算子的影响**：
- `batch_norm/op_kernel/arch35/batch_norm_base.h:22` 直接 include `reduce_common_regbase.h`。
- `batch_norm_grad/op_kernel/arch35/batch_norm_grad_common.h:21` 直接 include。
- `batch_norm_grad_v3/op_kernel/arch35/batch_norm_grad_v3_common.h:21` 直接 include。
- `batch_norm_v3` 经由 `batch_norm_v3_regbase_common.h` 等间接 include。

但经全仓 grep 验证，**四个算子的 kernel 代码均未直接使用 `NormCommon::ONCE_VECTOR_SIZE`**（grep `ONCE_VECTOR_SIZE` 在四个算子目录下零命中），所以 `ONCE_VECTOR_SIZE = 256` 这个写死量对四个算子是「间接依赖未使用」状态，可暂缓但仍需关注。

### 2.3 【中危】`batch_norm_grad` / `batch_norm_grad_v3` kernel 中存在一组按 VL=256B/64 派生的 cache 常量字面量

**位置 A**：`norm/batch_norm_grad/op_kernel/arch35/batch_norm_grad_common.h:45-53`

```cpp
static constexpr uint32_t CACHE_BUFF_SIZE = 6 * 1024 + 2 * 256;     // 6KB + 2*VL_BYTES
static constexpr uint32_t DGAMA_CACHE_INDEX = 768;                  // 3*VL_BYTES
static constexpr uint32_t CACHE_LEVEL0_INDEX = 0;
static constexpr uint32_t CACHE_LEVEL1_INDEX = 256;                 // 1*VL_BYTES
static constexpr uint32_t CACHE_LEVEL2_INDEX = 512;                 // 2*VL_BYTES
static constexpr uint32_t DBETA_FOLD_CACHE_INDEX = 1536;            // 6*VL_BYTES
static constexpr uint32_t DGAMA_FOLD_CACHE_INDEX = 1536 + 64;       // 6*VL_BYTES + VL_FP32
static constexpr uint32_t FOLD_CACHE_CAPACITY = 64;                 // VL_FP32
static constexpr uint32_t ONE_LEVEL_BINARRY_ADD_CACHE_CAPACITY = 256; // VL_BYTES
```

**位置 B**：`norm/batch_norm_grad_v3/op_kernel/arch35/batch_norm_grad_v3_split_r1_regbase.h:28-36`（完全相同的一组常量，复制粘贴）

```cpp
constexpr uint32_t CACHE_BUFF_SIZE = 6 * 1024 + 2 * 256;
constexpr uint32_t DGAMA_CACHE_INDEX = 768;
constexpr uint32_t CACHE_LEVEL0_INDEX = 0;
constexpr uint32_t CACHE_LEVEL1_INDEX = 256;
constexpr uint32_t CACHE_LEVEL2_INDEX = 512;
constexpr uint32_t DBETA_FOLD_CACHE_INDEX = 1536;
constexpr uint32_t DGAMA_FOLD_CACHE_INDEX = 1536 + 64;
constexpr uint32_t FOLD_CACHE_CAPACITY = 64;
constexpr uint32_t ONE_LEVEL_BINARRY_ADD_CACHE_CAPACITY = 256;
```

**问题**：这一组常量在语义上是按 `VL_BYTES = 256B`、`VL_FP32 = 64` 派生的多级二分归约 cache 布局：
- `ONE_LEVEL_BINARRY_ADD_CACHE_CAPACITY = 256` 对应一个 VL 的字节数（用作 `(basiBlockIdx + 1) & (ONE_LEVEL_BINARRY_ADD_CACHE_CAPACITY - 1)` 的二分掩码，必须是 2 的幂且等于 VL_BYTES）；
- `FOLD_CACHE_CAPACITY = 64` 是 VL_FP32，用作 `Add(..., FOLD_CACHE_CAPACITY)` 的归约长度；
- 三个 `CACHE_LEVELX_INDEX` 是 VL_BYTES 步进的偏移；
- `CACHE_BUFF_SIZE = 6 * 1024 + 2 * 256` 中的 `2 * 256` 直接是 `2 * VL_BYTES`。

**关键使用点**（`batch_norm_grad_split_r1_regbase.h`）：
- line 100: `pipe_->InitBuffer(cacheBuf_, CACHE_BUFF_SIZE);` —— UB buffer 直接按这个写死容量申请
- line 113: `Duplicate(cacheLocal_, 0.0f, CACHE_BUFF_SIZE / sizeof(float));`
- line 199-207: 用 `ONE_LEVEL_BINARRY_ADD_CACHE_CAPACITY` 与 `FOLD_CACHE_CAPACITY` 控制多级归约的层级切换
- line 415/483/561/579/638/726/844/874（共 8 处）: `idxInLevel0Cache = idx & (ONE_LEVEL_BINARRY_ADD_CACHE_CAPACITY - 1);` 直接把 `idx` 按 `VL_BYTES - 1` 掩码，**强耦合 VL_BYTES = 256**

同一文件中的 `batch_norm_grad_infer.h` 第 976、994、1034、1096、1103 等行也是同一套使用模式。

**与 VL 的耦合关系**：若未来平台 VL 不是 256B，这些常量虽不会立即崩，但 cache 容量与一次向量操作长度不匹配，归约语义会出错（cache 装不下一个完整 VL 的数据，或二分掩码丢高位）。

**整改建议**：参照近三个月 `b1cb72bde` / `b55fcd4f2` 提交的整改范式，把字面量改为 VL 派生表达式：

```cpp
static constexpr uint32_t VL_BYTES = platform::GetVRegSize();
static constexpr uint32_t VL_FP32_LOCAL = VL_BYTES / sizeof(float);
static constexpr uint32_t ONE_LEVEL_BINARRY_ADD_CACHE_CAPACITY = VL_BYTES;
static constexpr uint32_t FOLD_CACHE_CAPACITY = VL_FP32_LOCAL;
static constexpr uint32_t CACHE_LEVEL0_INDEX = 0;
static constexpr uint32_t CACHE_LEVEL1_INDEX = VL_BYTES;
static constexpr uint32_t CACHE_LEVEL2_INDEX = 2 * VL_BYTES;
static constexpr uint32_t DGAMA_CACHE_INDEX = 3 * VL_BYTES;
static constexpr uint32_t DBETA_FOLD_CACHE_INDEX = 6 * VL_BYTES;
static constexpr uint32_t DGAMA_FOLD_CACHE_INDEX = 6 * VL_BYTES + VL_FP32_LOCAL;
static constexpr uint32_t CACHE_BUFF_SIZE = 6 * 1024 + 2 * VL_BYTES;
```

并附 `static_assert` 校验当前平台取值与原字面量一致（参考 `b55fcd4f2` 描述中的「所有新引入的 constexpr 派生表达式抽出到独立 `static_assert` 程序校验」做法）。

### 2.4 【中危】`batch_norm_grad` / `batch_norm_grad_v3` 的 `UB_ADD_BUF` / `UB_ADD_LEN` 也是 VL 派生量写死

**位置 A**：`norm/batch_norm_grad/op_kernel/arch35/batch_norm_grad_recompute_split_r0_regbase.h:26-27`

```cpp
static constexpr int64_t UB_ADD_BUF = 3 * 1024;              // ub间二分累加固定buf
static constexpr uint32_t UB_ADD_LEN = 1024 / sizeof(float); // ub内二分累加每级存放个数 = 256
```

**位置 B**：`norm/batch_norm_grad/op_kernel/arch35/batch_norm_grad_infer.h:32-33`（同一对常量复制粘贴）

```cpp
static constexpr int64_t UB_ADD_BUF = 3 * 1024;
static constexpr uint32_t UB_ADD_LEN = 1024 / sizeof(float);
```

**位置 C**：`norm/batch_norm_grad_v3/op_kernel/arch35/batch_norm_grad_v3_recompute_split_r0_regbase.h:26-27`（同一对常量再次复制）

```cpp
static constexpr int64_t UB_ADD_BUF = 3 * 1024;
static constexpr uint32_t UB_ADD_LEN = 1024 / sizeof(float);
```

**问题**：
- `UB_ADD_LEN = 1024 / sizeof(float) = 256`，恰好等于 `4 * VL_BYTES`（即 4 个 VL 的 FP32 元素数），用作多级二分累加每级容量；
- `UB_ADD_BUF = 3 * 1024 = 3072`，等于 `3 * 4 * VL_BYTES`（即 `3 * UB_ADD_LEN * sizeof(float)`），是 `dbetaOutQue_` / `dgammaOutQue_` 的 UB buffer 申请大小（`pipe_.InitBuffer(dbetaOutQue_, 1, UB_ADD_BUF);` 见 line 90-91）。
- 用法上 `level1Idx = totalLoop % UB_ADD_LEN;` 把循环索引按 `UB_ADD_LEN` 取模分级，强依赖 `UB_ADD_LEN` 是 2 的幂且与 VL 对齐。

**整改建议**：改为 `constexpr uint32_t UB_ADD_LEN = 4 * platform::GetVRegSize() / sizeof(float);`、`constexpr int64_t UB_ADD_BUF = 3 * UB_ADD_LEN * sizeof(float);`，等价于 `3 * 4 * VL_BYTES = 3072`。

### 2.5 【低危】`batch_norm` / `batch_norm_v3` 的 `FIRST_VCADD_RESULT_MAX_NUM = 128` 是 `2 * VL_FP32` 写死

**位置 A**：`norm/batch_norm/op_kernel/arch35/batch_norm_rar_block_split_r.h:1469`

```cpp
static constexpr uint32_t FIRST_VCADD_RESULT_MAX_NUM = 128;
```

**位置 B**：`norm/batch_norm_v3/op_kernel/arch35/batch_norm_v3_rar_block_split_r.h:1084`

```cpp
static constexpr uint32_t FIRST_VCADD_RESULT_MAX_NUM = 128;
```

**位置 C**：`norm/batch_norm_v3/op_host/batch_norm_v3_tiling_rar_block_split_r_arch35.cpp:43`

```cpp
constexpr int64_t FIRST_VCADD_RESULT_MAX_NUM = 128;
```

**位置 D**（初版遗漏，复核时补充）：`norm/batch_norm/op_host/arch35/batch_norm_tiling_rar_block_split_r_arch35.cpp:40`

```cpp
constexpr int64_t FIRST_VCADD_RESULT_MAX_NUM = 128;
```

与位置 C 同一模式（`batch_norm` 与 `batch_norm_v3` 的 RAR BlockSplitR tiling 是对称实现），用作 `Ops::Base::CeilAlign(FIRST_VCADD_RESULT_MAX_NUM, fp32EleNumPerBlock)` 申请 `tmpbuffer3AlignSize`（见 `batch_norm_tiling_rar_block_split_r_arch35.cpp:245`）。

**问题**：`128 = 2 * VL_FP32`，是 RAR BlockSplitR 模板中第一次 VCADD 后的结果上限，用作 `pipe->InitBuffer(tmpTbuf3, ... CEIL_ALIGN(FIRST_VCADD_RESULT_MAX_NUM, FP32_BLOCK_ALIGN_SIZE) ...)` 申请 UB buffer（见 `batch_norm_rar_block_split_r.h:174`）。

**风险**：当前平台正确；未来 VL 变化时该 buffer 可能容不下 2 个 VL 的归约结果。

**整改建议**：
- kernel 侧（位置 A/B）：改为 `static constexpr uint32_t FIRST_VCADD_RESULT_MAX_NUM = 2 * VL_F32;`（同文件已有 `VL_F32 = VECTOR_REG_WIDTH / sizeof(float)` 在 line 1458/1149 定义）。
- host 侧（位置 C/D）：删除匿名命名空间的写死常量，使用处改为 `2 * vl`（`batch_norm_v3` 基类 `BatchNormV3RegbaseTilingBase::vl = vectorLength / sizeof(float)`）或 `2 * vlFp32_`（`batch_norm` 基类 `BatchNormTilingBase::vlFp32_`）。

### 2.6 【低危】`batch_norm_v3` / `batch_norm_grad_v3` 非 arch35 路径的 `ELEM_PER_REP_FP32 = 64` 等字面量

**位置 A**：`norm/batch_norm_v3/op_kernel/batch_norm_v3_full_reduce.h:632-647`

```cpp
constexpr static uint32_t BLOCK_SIZE = 32;
constexpr static uint32_t ELEM_PER_REP_FP32 = 64;
constexpr static uint32_t BLOCK_NUM_PER_REP = 8;
constexpr static uint32_t B32_BLOCK_ALIGN_NUM = 8;
```

**位置 B**：`norm/batch_norm_v3/op_kernel/batch_norm_v3_welford.h:632-639`（同一组常量）

**位置 C**：`norm/batch_norm_grad_v3/op_kernel/batch_norm_grad_v3_base_common.h:111-121`

```cpp
constexpr uint32_t ONE_BLK_SIZE = 32U;
constexpr uint32_t ELEM_PER_REP_FP32 = 64;
constexpr int64_t B32_BLOCK_ALIGN_NUM = 8;
constexpr int64_t B16_BLOCK_ALIGN_NUM = 16;
constexpr int64_t BLOCK_SIZE = 32U;
```

**问题**：这组常量是「VL_BYTES = 256、VL_FP32 = 64、UB block = 32B、B32 元素数 = 8」全套写死。文件路径在 `op_kernel/` 而非 `op_kernel/arch35/`，是 910/910B（A2/A3）平台使用的 base 路径。

**风险**：与 arch35 路径行为不对称。arch35 路径已全部派生（`platform::GetVRegSize()` / `platform::GetUbBlockSize()`），base 路径仍是字面量。当前 A2/A3 平台 VL 也是 256B，行为正确；未来若 A2/A3 后续平台 VL 变化，base 路径会失配。

**整改建议**：参照 `b1cb72bde` 的整改范式（其描述中的表格正是把 `B32_BLOCK_NUM = 8` 改为 `BLOCK_SIZE / sizeof(float)`、`ONCE_VECTOR_SIZE = 256` 改为 `LEVEL_MERGE_PARALLEL * vecLength`），把这一组字面量统一改为 `platform::GetUbBlockSize()` / `platform::GetVRegSize()` 派生。需注意 base 路径被 A2/A3 共用，回归面比 arch35 大。

### 2.7 【核实结论】host 侧其他「值恰好等于 VL 倍数」的字面量（均非 VL 写死，无需修改）

对四个算子 arch35 host 侧 `.cpp` 全量 grep `constexpr.*=\s*(64|128|256|512|768|1024|1536)\b` 后，除 2.5 节已列的 `FIRST_VCADD_RESULT_MAX_NUM = 128` 外，还命中以下字面量。逐个核实其语义与使用方式，结论为**均非 VL 写死**，记录如下以避免后续误整改。

| 常量 | 值 | 位置 | 用法 | 与 VL 的关系 | 结论 |
|---|---|---|---|---|---|
| `ULONG_BIT_LEN` | 64 | `batch_norm_grad_tiling.cpp:36`、`batch_norm_grad_tiling_ra_split_r.cpp:30`、`batch_norm_grad_tiling_rar_split_core_r0.cpp:26`、`batch_norm_grad_tiling_rar_split_core_r1.cpp:28`、`batch_norm_grad_tiling_infer.cpp:28`、`batch_norm_grad_tiling_infer_channel_last.cpp:24`、`batch_norm_grad_v3_tiling.cpp:49`、`batch_norm_grad_v3_tiling_ra_split_r.cpp:29`、`batch_norm_grad_v3_tiling_rar_split_core_r1.cpp:28` | 用作 `1L << (ULONG_BIT_LEN - 1 - __builtin_clzl(...))` 计算「不大于某值的最大 2 的幂」（foldPoint） | 值等于 `sizeof(uint64_t) * 8`，与 VL 无关 | **非 VL**，是 uint64 位数 |
| `CACHE_LINE_SIZE` | 256 | `batch_norm_tiling_block_split_r_arch35.cpp:36`、`batch_norm_v3_tiling_block_split_r_arch35.cpp:42` | `aUbFactor = CACHE_LINE_SIZE / elemSize`，是 A 轴 UB 切分粒度 | 语义是「一次处理的 cacheline 字节数」，与 UB block（32B）对齐而非与 VL 对齐；kernel 侧 `batch_norm_block_split_r.h:91` 用 `aUbFactor` 申请 UB buffer，但 buffer 大小由 tiling 下发而非由 VL 派生 | **非 VL**，是 tiling 策略阈值 |
| `SPLIT_R_TEMPLATE_A_THRESHOLD` | 512/256 | `batch_norm_tiling_block_split_r_arch35.cpp:37`、`batch_norm_v3_tiling_block_split_r_arch35.cpp:43` | `IsCapable` 中 `if (a_ > SPLIT_R_TEMPLATE_A_THRESHOLD) return false;` 模板路由阈值 | 纯策略阈值，与 VL 无关 | **非 VL** |
| `SPLIT_R_TEMPLATE_R_THRESHOLD` | 256*16 | `batch_norm_v3_tiling_block_split_r_arch35.cpp:44` | 同上，R 轴模板路由阈值 | 纯策略阈值 | **非 VL** |
| `SPLIT_R_TEMPLATE_BIG_A_THRESHOLD` | 512 | `batch_norm_v3_tiling_block_split_r_arch35.cpp:45` | 同上 | 纯策略阈值 | **非 VL** |
| `CACHE_LINE` | 512 | `batch_norm_grad_tiling_rar_split_core_r0.cpp:31` | `cacheLineFp32Nums_ = CACHE_LINE / FLOAT32_BYTES = 128`，用作 `dyBaseLen_` 控制 R0 切分粒度 | 值为 `2 * VL_BYTES`，但语义是「一次 cache 行处理的字节数」；kernel 侧 `batch_norm_grad_rar_split_core_r0.h` 用 `r0InnerInnerStg0`（tiling 下发）而非直接用 VL | **非 VL**，是 tiling 策略阈值（与 `CACHE_LINE_SIZE` 同类） |
| `MAX_COMMON_PARELLEL` | 256 | `batch_norm_tiling_welford_arch35.cpp:26`、`batch_norm_v3_tiling_welford_arch35.cpp:37` | `aGatherLimit = min(aBlockFactor, MAX_COMMON_PARELLEL)`，限制 Welford 模板 A 轴并行度上限 | 值等于 VL_BYTES，但语义是「A 轴并行度策略上限」；kernel 侧 `batch_norm_welford.h:61` 读 tiling 下发的 `aGatherLimit`，不与 VL 直接耦合 | **非 VL**，是 tiling 策略阈值 |
| `BASIC_FACTOR` | 64 | `batch_norm_grad_tiling.cpp:40`、`batch_norm_grad_v3_tiling.cpp:53` | `aLoopFactor = BASIC_FACTOR`，RARecompute 模板的 A/R 轴循环因子 | 值等于 VL_FP32，但语义是「tiling 循环粒度策略值」；同函数 `BatchNormGradTilingBase::DoOpTiling` 后续用 `vlFp32` 计算 `binaryAddNum = vcaddNum / vlFp32`（line 377），VL 的使用是独立的 | **非 VL**，是 tiling 策略阈值（参照 `b55fcd4f2` 对 `ROW_FACTOR = 128` 的判据） |
| `R_LOOP_FACTOR` | 64 | `batch_norm_grad_tiling_ra_split_r.cpp:31`、`batch_norm_grad_v3_tiling_ra_split_r.cpp:30` | `IsCapable` 中 `r1Dim < R_LOOP_FACTOR` 拒收 + `blockFactor_ = max(R_LOOP_FACTOR, blockFactor)` | 同 `BASIC_FACTOR`，是 R 轴循环因子策略值 | **非 VL**，是 tiling 策略阈值 |
| `BNG_PER_CORE_PROCESS_MIN_UB_SIZE` | 1024 | `batch_norm_grad_tiling.cpp:27`、`batch_norm_grad_v3_tiling.cpp:35` | `minADimPerCore = CeilDiv(BNG_PER_CORE_PROCESS_MIN_UB_SIZE, onceProcUbNeed)`，每核最小处理 UB 量 | 值等于 `4 * VL_BYTES`，但语义是「每核最小负载的 UB 字节数」；用于多核负载均衡，与 VL 容量无关 | **非 VL**，是负载均衡阈值 |
| `RECOMPUTE_OR_SPLITR_SHAPE` | 1024 | `batch_norm_grad_tiling_ra_split_r.cpp:39` | `IsCapable` 中 `r1Dim > RECOMPUTE_OR_SPLITR_SHAPE && aDim < ...` 模板路由阈值 | 纯策略阈值 | **非 VL** |
| `A_UB_SIZE_LIMIT` | 512 | `batch_norm_v3_welford_tiling.cpp:29` | UB 申请上限 | 纯策略阈值 | **非 VL** |
| `MIN_CONTINUOUS_A_LEN` | 64 | `batch_norm_tiling_infer_last_channel_arch35.cpp:24`、`batch_norm_v3_tiling_infer_last_channel_arch35.cpp:26` | infer last channel 模板的最小连续 A 长度 | 纯策略阈值 | **非 VL** |
| `CHANGE_TO_WELFORD_THRESHOLD` | 64 | `batch_norm_tiling_ra_full_reduce_arch35.cpp:30`、`batch_norm_v3_tiling_arch35.cpp:43` | 切换到 Welford 模板的阈值 | 纯策略阈值 | **非 VL** |
| `FR_MIN_ELEMS_PER_CORE` | 256 | `batch_norm_v3_tiling_arch35.cpp:548` | 每核最少元素数 | 纯策略阈值 | **非 VL** |
| `DEFAULT_BIN_ADD_R_FACTOR` | 128 | `batch_norm_grad_tiling_infer_channel_last.cpp:25` | infer channel last 的二分加 R 因子 | 纯策略阈值 | **非 VL** |
| `MAX_CHANNEL_SIZE` | 1024 | `batch_norm_grad_v3_splitload_tiling.cpp:28`、`batch_norm_grad_v3_splitload_crosscore_tiling.cpp:28` | split load 最大通道数 | 纯策略阈值 | **非 VL** |
| `PATTERN_A_MIN` | 64 | `batch_norm_v3/op_host/op_api/aclnn_batch_norm.cpp:45` | pattern A 最小值 | 纯策略阈值 | **非 VL** |

**判据说明**：以上常量虽值恰好等于 VL 或 VL 的倍数（64/128/256/512/1024），但满足以下任一条件即判为「非 VL 写死」：
1. 语义是 uint64 位数、cacheline 字节数、tiling 策略阈值、模板路由阈值、负载均衡阈值等，与 VL 容量/长度无关；
2. kernel 侧不直接读该字面量，而是读 host tiling 下发的派生值（如 `aUbFactor` / `aGatherLimit` / `r0InnerInnerStg0`），host 的字面量只影响 tiling 决策不影响 kernel 的 VL 相关计算；
3. 参照 `b55fcd4f2` 描述中的「未改动判据表」，`ROW_FACTOR = 128`（tiling 策略起点）、`ALIGN_FACTOR_512`（cacheline 对齐）均判为非 VL 写死，本表中的 `BASIC_FACTOR` / `R_LOOP_FACTOR` / `CACHE_LINE_SIZE` / `MAX_COMMON_PARELLEL` 同类。

---

## 3. 边界情况：命名误导但语义正确（无需修改）

### 3.1 `VL_DOUBLE = 2` 是类型字节数比，不是 VL 写死

**位置 A**：`norm/batch_norm_grad/op_host/batch_norm_grad_tiling_infer_base.cpp:22, 84`

```cpp
constexpr int64_t VL_DOUBLE = 2;
...
vlFp32_ = compileInfo->vlFp32;
vlFp16_ = vlFp32_ * VL_DOUBLE;
```

**位置 B**：`norm/batch_norm_grad_v3/op_host/batch_norm_grad_v3_tiling_infer_base.cpp:23, 85`（完全相同）

**分析**：
- `vlFp32 = VRegBytes / sizeof(float)`、`vlFp16 = VRegBytes / sizeof(half)`，因此 `vlFp16 = vlFp32 * sizeof(float) / sizeof(half) = vlFp32 * 2`。
- 这里的 `2` 是 `sizeof(float) / sizeof(half)` 的类型字节数比，**与 VL 本身无关**，对任意 VRegBytes 都成立。
- 命名 `VL_DOUBLE` 具有误导性（容易被误读为「VL 被翻倍写死」），建议重命名为 `FLOAT_HALF_SIZE_RATIO` 或直接写 `vlFp16_ = vlFp32_ * sizeof(float) / sizeof(half);` 提高可读性，但语义正确，不计入 VL 写死问题。

---

## 4. 近三个月相关提交参考

近三个月（2026-05 至 2026-08）共有 **34 个提交**触及这四个算子，其中与 VL/平台参数派生化直接相关的参考提交如下：

### 4.1 `b1cb72bde` — AddRmsNormQuant / RmsNormQuantV2 去除 UB block 与 VL 硬编码

**提交信息**：`fix(norm): AddRmsNormQuant / RmsNormQuantV2 arch35 tiling/kernel 去除 UB block 与 VL 硬编码`（2026-08-14，作者 raoliang_sac）

**核心范式**（直接可作为本报告 2.3 / 2.4 / 2.6 的整改模板）：

| 原字面量 | 改后表达式 | 值 |
|---|---|---|
| `R_MAX_VALUE = 16384` | `2 * vecLength * vecLength * 2` | 16384 |
| `LEVEL_BUFFER_CNT * ONCE_VECTOR_SIZE * sizeof(float)` | `3 * 2 * 2 * vecLength * sizeof(float)` | 3072 |
| `B32_BLOCK_NUM * sizeof(float)` | `ubBlockSize` | 32 |
| `ALIGN_SPACE = 256` | `ALIGN_SPACE_BLOCK_NUM * ubBlockSize` | 256 |

**关键 diff 片段**（`rms_norm_quant_v2_regbase_common.h`）：
```cpp
- constexpr int64_t ALIGN_32_FACTOR = 32;
  constexpr int64_t BLOCK_SIZE = platform::GetUbBlockSize();
+ constexpr int64_t ALIGN_32_FACTOR = BLOCK_SIZE;
  constexpr static uint32_t VL_FP32 = platform::GetVRegSize() / sizeof(float);
  constexpr static uint32_t BLK_B32 = BLOCK_SIZE / sizeof(float);

- constexpr int64_t B32_BLOCK_NUM = 8;
- constexpr int64_t B8_BLOCK_NUM = 32;
+ constexpr int64_t B32_BLOCK_NUM = BLOCK_SIZE / sizeof(float);
+ constexpr int64_t B8_BLOCK_NUM = BLOCK_SIZE / sizeof(int8_t);
```

**Host 侧对应改法**（`rms_norm_quant_v2_tiling_regbase_base.cpp`）：
```cpp
- constexpr uint32_t B32_BLOCK_NUM = 8;
- constexpr uint32_t BLOCK_SIZE = 32;
- constexpr uint32_t FLOAT_NUM = 64;
- constexpr uint32_t ONCE_VECTOR_SIZE = 256;
+ tilingParams.ubBlockSize = Ops::Base::GetUbBlockSize(context_);
+ tilingParams.xDtypeAlignNum = tilingParams.ubBlockSize / tilingParams.xDtypeSize;
+ tilingParams.vecLength = Ops::Base::GetVRegSize(context_) / sizeof(float);
```

### 4.2 `b55fcd4f2` — 四个 rms_norm_dynamic_*_quant 算子 VL/UB block 派生化

**提交信息**：`fix(norm): add_rms_norm_dynamic_mx_quant、add_rms_norm_dynamic_quant、rms_norm_dynamic_mx_quant 四个算子 950(arch35) 路径 VL / UB block 派生化，移除剩余写死常量`（2026-08-14，作者 raoliang_sac）

**关键参考点**：
- 明确列出**残留风险**：`NormCommon::ONCE_VECTOR_SIZE = 256`（`norm_common/op_kernel/reduce_common_regbase.h:71`）被约 15 个 norm 算子共用，未在本 PR 内消除。本报告 2.2 节印证了这一点，并确认四个 BN 算子虽 include 该文件但未直接使用 `ONCE_VECTOR_SIZE`。
- 明确的**未改动判据表**，区分「VL 写死」与「功能常量」，例如 `MX_BLOCK_SIZE_32`（量化协议块）、`ALIGN_FACTOR_512`（cacheline 对齐）、`ROW_FACTOR = 128`（tiling 策略起点）均判为非 VL 写死。本报告 2.5 节的 `FIRST_VCADD_RESULT_MAX_NUM = 128` 不在该豁免列表中，应判为 VL 派生量。

### 4.3 `3f02df848` — VL 写死常量改为 VL 派生（rms_norm_dynamic_mx_quant）

**提交信息**：`fix(rms_norm_dynamic_mx_quant): 修复subnormal zeroMask误判并将VL写死常量改为VL派生`（2026-08-05）

**关键改法**：
- Host 侧全载上限 `16384` → `2*VL_FP32*VL_FP32*2`
- Kernel 侧 `OUT_ALL`/`MX_STEP_PROCESS_NUM`（256）→ `VECTOR_LENGTH`
- `SixtyFour`（64）→ `VL_F32`

这与本报告 2.3 节的 `ONE_LEVEL_BINARRY_ADD_CACHE_CAPACITY = 256` / `FOLD_CACHE_CAPACITY = 64` 是同类问题，可参照同一改法。

### 4.4 `9708049d4` — batch_norm / batch_norm_v3 arch35 ND 格式训练场景修复

**提交信息**：`fix(batch_norm/batch_norm_v3): 修复 arch35 上 ND 格式训练场景的结果错误与 tiling 失败`（2026-08-05）

**与本报告的关联**：该提交在 Welford 模板的 `IsCapable` 中新增 `r1_ * r0_ <= vlFp32_` 拒收守卫（`batch_norm_tiling_welford_arch35.cpp:55-57`、`batch_norm_v3_tiling_welford_arch35.cpp:79-81`），并修复了 `parallelN <= vlFp32_` 时 `binaryAddQuotient` 退化成半个 VL 的下溢问题。这印证了 **host 侧 VL 已正确派生**（否则该守卫无法工作），但也暴露了 kernel 侧二分归约对 `VL_FP32 = 64` 的强依赖（这正是本报告 2.3 节指出的问题）。

关键代码（`batch_norm_tiling_welford_arch35.cpp:55-57`）：
```cpp
if (r1_ * r0_ <= vlFp32_) {
    OP_LOGI(context_->GetNodeName(), "BatchNormWelfordReduce not capable: r1(%ld) * r0(%ld) <= vlFp32(%ld).",
            r1_, r0_, vlFp32_);
```

### 4.5 `a18cc36fb` — BatchNormV3 tiling 适配 DAV_5102 架构

**提交信息**：`fix: BatchNormV3 tiling适配DAV_5102架构`（2026-06-25）

**与本报告的关联**：该提交新增 `arch = ascendcPlatform.GetCurNpuArch();` 并按 `DAV_5102` 分支调整 block_split_r 过滤策略。说明 `batch_norm_v3` 已在支持新架构，但 kernel 侧 `batch_norm_v3.h:55` 的 `#if __CCE_AICORE__ == 310 || __NPU_ARCH == 5102` 判断与 `norm_common` 的 `#if __CCE_AICORE__ == 310` 判断**不一致**（前者多了 5102 分支，后者没有），这正是本报告 2.2 节指出的「同一编译单元内 VL 取值可能不一致」风险的来源。

### 4.6 其他相关提交（性能/bugfix，未直接整改 VL 但涉及 VL 使用）

| 提交 | 主题 | 与 VL 的关系 |
|---|---|---|
| `0be050c50` | perf: optimize BatchNorm/BatchNormV3 infer paths and guard aligned UB usage | infer tiling 的 UB 占用按 `blockSize_` 对齐 guard，未触碰 VL 写死 |
| `172e2308e` | fix: guard batch_norm and batch_norm_v3 infer tiling ub usage | 同上，UB guard 而非 VL 整改 |
| `162dd73b9` | perf(batch_norm_v3): arch35 前向优化 BlockSplitR | 引入 `FIRST_VCADD_RESULT_MAX_NUM = 128`（见本报告 2.5） |
| `cfa80545e` | perf(batch_norm_grad_v3): split-R 调度优化 + fused 复用 | 复制了 2.3 节的 cache 常量组到 `batch_norm_grad_v3_split_r1_regbase.h` |
| `fc1ce9ea1` | fix(batch_norm): 修复 infer 模板冗余写及 small_ab1 输出错误 | 与 VL 无关 |

---

## 5. 整改优先级建议

| 优先级 | 问题位置 | 理由 |
|---|---|---|
| P0 | `norm/batch_norm_v3/op_kernel/arch35/batch_norm_v3.h:58` 的 `return 256U;` 写死回退 | 唯一一个 VL 本身被写死的位置；且与 `norm_common` 的 `#if` 判断不一致，在 DAV_5102 上存在 VL 取值分叉风险 |
| P1 | `batch_norm_grad_common.h:45-53` 与 `batch_norm_grad_v3_split_r1_regbase.h:28-36` 的 cache 常量组 | 9 个字面量全是 VL 派生量，被 `InitBuffer` / 二分掩码强耦合，未来 VL 变化会直接导致归约语义错误 |
| P1 | `batch_norm_grad_recompute_split_r0_regbase.h:26-27` 等三处的 `UB_ADD_BUF = 3*1024` / `UB_ADD_LEN = 1024/sizeof(float)` | 同上，VL 派生量写死且用于 `InitBuffer` 与 `totalLoop % UB_ADD_LEN` 掩码 |
| P2 | `batch_norm_v3_full_reduce.h:632-647` / `batch_norm_v3_welford.h:632-639` / `batch_norm_grad_v3_base_common.h:111-121` 的 `ELEM_PER_REP_FP32 = 64` 等 | 非 arch35（A2/A3）路径，当前平台 VL 也是 256B，行为正确；但 base 路径与 arch35 路径行为不对称 |
| P2 | `batch_norm_rar_block_split_r.h:1469` / `batch_norm_v3_rar_block_split_r.h:1084` 的 `FIRST_VCADD_RESULT_MAX_NUM = 128` | `2 * VL_FP32` 写死，用于 UB buffer 申请；同文件已有 `VL_F32` 可直接派生 |
| P2 | `batch_norm_v3_tiling_rar_block_split_r_arch35.cpp:43` / `batch_norm_tiling_rar_block_split_r_arch35.cpp:40` 的 `FIRST_VCADD_RESULT_MAX_NUM = 128` | 同上，host 侧两处（初版遗漏 `batch_norm` 一处，已补入 2.5 节位置 D）；改为 `2 * vl` / `2 * vlFp32_` 派生 |
| P3（监控） | `norm_common/op_kernel/reduce_common_regbase.h:31-38, 71` 的 `return 256U;` 与 `ONCE_VECTOR_SIZE = 256` | 四个 BN 算子未直接使用 `ONCE_VECTOR_SIZE`，但 include 该文件；`b55fcd4f2` 已标注为残留风险，待 `norm_common` 统一整改 |
| 不修改 | `batch_norm_grad_tiling_infer_base.cpp:22` 的 `VL_DOUBLE = 2` | 类型字节数比，非 VL 写死；建议仅重命名提高可读性 |
| 不修改 | 2.7 节所列 host 侧 `ULONG_BIT_LEN=64` / `CACHE_LINE_SIZE=256` / `CACHE_LINE=512` / `MAX_COMMON_PARELLEL=256` / `BASIC_FACTOR=64` / `R_LOOP_FACTOR=64` / `BNG_PER_CORE_PROCESS_MIN_UB_SIZE=1024` 等 | 值虽等于 VL 或 VL 倍数，但语义为 uint64 位数 / cacheline 字节数 / tiling 策略阈值 / 模板路由阈值 / 负载均衡阈值，与 VL 容量无关；详见 2.7 节判据 |

---

## 6. 整改范式（参照 `b1cb72bde` / `b55fcd4f2`）

1. **kernel 侧**：用 `platform::GetVRegSize()` / `platform::GetUbBlockSize()` 派生 VL 相关常量，命名上保留原字面量名以减小 diff 噪声：
   ```cpp
   static constexpr uint32_t VL_BYTES = platform::GetVRegSize();
   static constexpr uint32_t VL_FP32_LOCAL = VL_BYTES / sizeof(float);
   static constexpr uint32_t ONE_LEVEL_BINARRY_ADD_CACHE_CAPACITY = VL_BYTES;
   static constexpr uint32_t FOLD_CACHE_CAPACITY = VL_FP32_LOCAL;
   // ... 其余按 2.3 节建议展开
   ```
2. **host 侧**：用 `Ops::Base::GetVRegSize(context)` / `Ops::Base::GetUbBlockSize(context)` 派生，并通过 `compileInfo` 下发给 kernel（四个算子 host 侧已全部这么做，无需改动）。
3. **等价性校验**：新增 `static_assert(ONE_LEVEL_BINARRY_ADD_CACHE_CAPACITY == 256, "...");` 等，在 950 参数（VRegSize=256B、UB block=32B）下逐常量校验取值与原字面量一致（`b55fcd4f2` 描述中的「所有新引入的 constexpr 派生表达式抽出到独立 `static_assert` 程序校验」）。
4. **范围控制**：本报告 2.1 / 2.3 / 2.4 仅涉及 arch35 路径，与 `b1cb72bde` 的「只涉及 arch35 / regbase 路径，910 / 310 的 tiling 与 kernel 未触碰」范围一致。2.6 涉及 base 路径（A2/A3 共用），需单独评估回归面。
5. **命名清理**：建议把 `VL_DOUBLE` 重命名为 `FLOAT_HALF_SIZE_RATIO`，避免误读（语义不变）。

---

## 7. 附录：检视方法与命令

- 全文 grep `VL|vl|vectorLength|virtualLength|VirtLength|VL_LEN|VL_SIZE` 命中四个算子目录的全部 `.cpp` / `.h` 文件。
- 全文 grep `VECTOR_REG_WIDTH\s*=|VECTOR_LENGTH\s*=|VL_FP32\s*=|VL_FP16\s*=` 锁定 VL 定义点。
- 全文 grep `constexpr.*=\s*(64|128|256|512|1024|1536|768)\b` 锁定疑似 VL 派生字面量。
- `git log --since="3 months ago" --oneline | grep -iE "batch.?norm|VL|硬编码|vectorLength|vreg|GetVReg"` 筛选相关提交。
- `git show --stat <commit>` 与 `git show <commit> -- <file>` 查看参考提交的具体改法。

所有引用的代码行号均基于当前工作树 `/mnt/workspace/vldead/ops-nn`（HEAD = `bc0439c45`）。
