# scatter / scatter_nd / bucketize_v2 / segment_sum 算子 Workspace 使用情况排查

> 排查范围：`index/scatter`、`index/scatter_nd`、`index/bucketize_v2`、`index/segment_sum` 四个算子（均为 arch35 kernel，tiling 代码位于各自 `op_host/arch35/`）。
> 关注点：各 kernel 模板是否使用 workspace、用了多少、tiling 中各分支如何设置。

## 0. 背景知识

- 本仓库 tiling 流程（`common/inc/op_host/tiling_base.h:70` `TilingBaseClass::DoTiling`）：`GetShapeAttrsInfo → GetPlatformInfo → IsCapable → DoOpTiling → DoLibApiTiling → GetWorkspaceSize → PostTiling`。workspace 大小在 `GetWorkspaceSize()` 中计算，最终通过 `context_->GetWorkspaceSizes(1)` 写入 `workspaces[0]`。
- CANN runtime 约定：workspace 前 **16MB 为系统保留区（sys workspace）**，用户区（user workspace）从 16MB 偏移开始。kernel 侧通过 `SetSysWorkspace(workspace)` 登记基地址，`GetUserWorkspace(workspace)` 返回 `base + 16MB`（见 `kernel_operator_common_impl.h`）。
- 因此 tiling 中"固定写 16MB"（各算子常量 `SYS_WORKSPACE_SIZE` / `RESERVED_WORKSPACE_SIZE` / `WS_SYS_SIZE` 均为 `16 * 1024 * 1024`）等价于 **用户区大小为 0**。

## 1. 总览

| 算子 | kernel 模板（tilingKey） | 是否使用 user workspace | tiling 设置的 workspace 大小 |
|---|---|---|---|
| scatter | 全部 4 类模板 | **否**（原两个模板的死形参已删除） | **0**（已改造，原为恒定 16MB） |
| scatter_nd | 普通 simt / empty / 非量化确定性 | 否 | 16MB |
| scatter_nd | 确定性-量化分支（`isDeterministic==1`） | **是** | 16MB + 按形状动态计算（见 §3） |
| bucketize_v2 | 全部 3 类模板（full_load/cascade/simt） | **否**（kernel 完全未引用 workspace） | **0**（已改造，原为恒定 16MB） |
| segment_sum | SIMT 非确定性（key 1000） | 否 | 16MB |
| segment_sum | SIMD 原子分支（key 2000） | 否 | 16MB |
| segment_sum | SIMD 确定性/非原子分支（key 2002） | **是** | 16MB + 按形状动态计算（见 §5） |
| segment_sum | SIMT 确定性（key 1000 + deterministic） | **是** | 16MB + 按形状动态计算（见 §5） |

> **已落地改造（本次提交）**：scatter 与 bucketize_v2 两个"全模板零 workspace 使用"的算子，tiling 中 workspace 已置 0，scatter kernel 入口已删除 `SetSysWorkspace`/`GetUserWorkspace` RTS 接口调用（判空早退一并删除，避免 workspace 为 nullptr 时 kernel 空跑）；bucketize_v2 kernel 本就未引用 RTS 接口，无需改动。bucketize_v2 的 kernel UT 已同步改为传 nullptr，验证 0 workspace 路径。
>
> **验证结论**：
> - ophost UT（`--ops=scatter,bucketize_v2 -u --ophost --soc=ascend950`）：41 个用例全部 PASSED（含修复挂载后首次运行的 ScatterTiling 套件 32 例）。
> - bucketize_v2 kernel UT 2 个用例比对失败为**存量问题**，与本次改动无关：已用原始 UT（传 16MB workspace buffer）+ 原始 kernel 复现同样失败；进一步定位根因为 CPU 仿真器（tikicpulib scalar_pv）不支持该 kernel 指令，仿真执行时大量 `scalar_pv.cc:204 exec unknown instr->name()` 报错、kernel 输出全 0，属仿真器能力限制，需上板 ST 验证。

## 2. scatter（`index/scatter`）

### 2.1 kernel 模板与分支

tiling 只注册一个类 `ScatterTiling`（`scatter_tiling_arch35.cpp:739`，priority 10000），内部按条件产出 4 类 tilingKey（`scatter_apt.cpp` 分发）：

| 模板 | tilingKey | 进入条件（tiling） | workspace 使用 |
|---|---|---|---|
| `ScatterDeterministic` | 1000 | `context_->GetDeterministic() && indicesDimSize == 2`（`scatter_tiling_arch35.cpp:230`）→ `DoDeterministicTiling()` | 不使用（`Init(x, indices, updates, y)`，无 workspace 形参） |
| `ScatterSimd` | 100 / 200 | PCIe 直通，或 `srcStride * dtypeSize > 1024`（MIN_FACTOR）→ `DoSimdTiling()`；200 为 SIMD_PERF 子分支 | 不使用（`Init(x, indices, updates, y)`） |
| `ScatterSimt`（单核） | 300~313 | `totalDims <= 1024`（oneCoreTemp，`scatter_tiling_arch35.cpp:409`） | `Init` 接收 `userWs` 形参但**从未使用**（`scatter_simt.h:128`） |
| `Scatter`（多核 simt） | 0~27 | 默认分支 | `Init` 接收 `userWs` 形参但**从未使用**（`scatter.h:343`） |

### 2.2 tiling 设置（`scatter_tiling_arch35.cpp:686`，已改造）

```cpp
ge::graphStatus ScatterTiling::GetWorkspaceSize()
{
    workspaceSize_ = 0;   // 改造后：所有模板均不使用 workspace
    return ge::GRAPH_SUCCESS;
}
// PostTiling(): workspaces[0] = workspaceSize_  → 写入 0
```

改造前为 `workspaceSize_ = SYS_WORKSPACE_SIZE`（16MB 常量，已删除）。

### 2.3 结论

- **所有分支均不使用用户 workspace**，改造后 tiling 申请 workspace 为 **0**。
- kernel 入口（`scatter_apt.cpp`）已删除 `SetSysWorkspace`/`GetUserWorkspace` 调用及 workspace/userWs 判空早退；`Scatter`/`ScatterSimt` 的 `Init` 已删除未使用的 workspace 形参（业务层零 workspace 痕迹）。kernel 入口签名的 `GM_ADDR workspace` 为框架固定 ABI 哑元（全仓库惯例：runtime 按固定槽位追加 workspace/tiling 实参），保留但不再使用。
- SIMD/Deterministic 模板本就不获取 `userWs`。

## 3. scatter_nd（`index/scatter_nd`）

### 3.1 kernel 模板与分支

tiling 单入口 `ScatterNdTiling`（`IMPL_OP_OPTILING(ScatterNd).Tiling(Tiling4ScatterNd)`），分支由 `DoOpTiling`（`scatter_nd_tiling_base.cpp:387`）决定：

| 模板 | tilingKey / 条件 | workspace 使用 |
|---|---|---|
| `ScatterNdEmptyImpl` | 999，`preAxis_ == 0`（indices 为空） | 不使用 |
| `ScatterNd`（普通 simt） | 1xx/2xx（indicesDtype 100/200 + updateDtype 1/2/3 + 地址宽 0/20），非确定性 | 不使用（`Init` 无 workspace 形参） |
| `ScatterNdDeterministicImpl`（非量化子分支） | 确定性模板 && `isDeterministic == 0`。进入条件：`context_->GetDeterministic() && updates ∈ {fp16, fp32}`（`:131-134`），且 `ScatterNdDeterministicTiling()` 中 `DeterministicFlag == true`（UB 不足 / `preAxis_ < coreNum/2` / `afterAxis_*4B > 4096`，`:249-252`） | 不使用（`Init` 在设置 workspace 前 return，仅用 UB，`scatter_nd_deterministic.h:163-181`） |
| `ScatterNdDeterministicImpl`（量化子分支） | 确定性模板 && `isDeterministic == 1`（DeterministicFlag == false，即量化路径，`:288`） | **使用 userWS**（`op.Init(indices, x, y, userWS)`，`scatter_nd_apt.cpp:65` 等） |

### 3.2 tiling 设置（`scatter_nd_tiling_base.cpp:449`）

```cpp
constexpr uint32_t RESERVED_WORKSPACE_SIZE = 16 * 1024 * 1024;   // :34

ge::graphStatus ScatterNdTiling::GetWorkspaceSize()
{
    workspaceSize_ = RESERVED_WORKSPACE_SIZE;
    if (isDeterminTemplate_ && isDeterministic_) {          // 仅"确定性模板 + 量化子分支"
        uint64_t postVarAlignSize = CeilAlign(afterAxis_ * 4, ubBlockSize) / 4;
        workspaceSize_ += logicCoreNum_ * perCoreHandleIndices_ * afterAxis_ * indiceDtypeSize_   // ①
                        + logicCoreNum_ * perCoreHandleIndices_ * postVarAlignSize * 4            // ②
                        + outputShapeSize_ * 2 * 4                                                // ③
                        + rankStrideFusedAxis_ * 4;                                               // ④
    }
    return ge::GRAPH_SUCCESS;
}
```

用户区内存布局与 kernel 侧（`scatter_nd_deterministic.h:193-215`）对应关系：

| 偏移 | kernel 变量 | 大小 | tiling 公式项 |
|---|---|---|---|
| 0 | `workspaceMaxValueCount_`（uint32 × rankFusedAxis） | `rankFusedAxis*4` | ④ |
| `rankFusedAxis*4` | `workspaceMaxValue_`（float × outputSize） | `outputSize*4` | ③（一半） |
| 其后 | `workspaceInt32Res_`（int32 × outputSize） | `outputSize*4` | ③（另一半） |
| 其后 | `workspaceLogicCoreSumValue_`（float × logicCoreNum × perCoreHandleIndices × postVarAlignSizeFp32） | ② | ② |
| 其后 | `workspaceCoreLogicCoreSumId_`（U × logicCoreNum × perCoreHandleIndices） | 实际仅需 `logicCoreNum*perCoreHandleIndices*indiceDtypeSize` | ①（按 `afterAxis_` 倍放大，**存在冗余/保守分配**） |

用途：量化确定性分支中各核把部分和、部分和对应的 indices id、最大值及计数等先落 workspace，再跨核归并，保证浮点累加顺序确定。

### 3.3 结论

- 只有**确定性 + 量化**这一条路径真正使用 user workspace，大小随 `logicCoreNum_、perCoreHandleIndices_、afterAxis_、outputShapeSize_、rankStrideFusedAxis_` 动态变化。
- 其余分支（普通 simt、empty、确定性非量化）用户区为 0。
- kernel 入口按规范调用 `SetSysWorkspace`/`GetUserWorkspace`，userWS 从 16MB 偏移开始使用。
- 注意：①项公式比 kernel 实际布局多乘了 `afterAxis_`，属超额分配（不影响正确性，浪费空间）。

## 4. bucketize_v2（`index/bucketize_v2`）

### 4.1 kernel 模板与分支

注册 3 个 tiling 模板（priority 越小越优先，`REGISTER_TILING_TEMPLATE`），均继承 `BucketizeV2BaseTiling`，**均不重写 `GetWorkspaceSize`**：

| 模板 | priority | IsCapable 条件 | workspace 使用 |
|---|---|---|---|
| `BucketizeV2SimtTiling` | 5 | 边界数为 0，或 边界字节数 > 2B 且 (b32 且 >16 个 或 b64 且 >8 个)，即边界较多时 | 不使用 |
| `BucketizeV2FullLoadTiling` | 10 | 边界整体可放入 UB（且 2 字节 dtype 时 ≤65536） | 不使用 |
| `BucketizeV2CascadeTiling` | 20 | 恒 true（兜底，如 2 字节 dtype 且边界超 65536 放不进 UB） | 不使用 |

kernel（`bucketize_v2_apt.cpp:19`）为模板函数，签名里带 `GM_ADDR workspace`，但**函数体完全没有引用它**（连 `SetSysWorkspace` 都没调），三个模板类的 `Init` 均不接收 workspace。

### 4.2 tiling 设置（`bucketize_v2_tiling_base.cpp:163`，已改造）

```cpp
ge::graphStatus BucketizeV2BaseTiling::GetWorkspaceSize()
{
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = 0;   // 改造后：三个分支共用，恒 0
    ...
}
```

改造前为 `currentWorkspace[0] = WS_SYS_SIZE`（16MB 常量，已删除）。

### 4.3 结论

- **三个分支都不使用 workspace**，改造后 tiling 申请 workspace 为 **0**。
- kernel 侧本就未引用 workspace（连 `SetSysWorkspace` 都没调），无需改动；kernel UT 已改为传 nullptr 验证 0 workspace 路径。

## 5. segment_sum（`index/segment_sum`）

### 5.1 kernel 模板与分支

注册 2 个 tiling 模板（priority 越小越优先）：`SegmentSumSimdTiling`（priority 0，`IsCapable` = `innerDim > 512`）优先；不满足则 `SegmentSumSimtTiling`（priority 60，恒 capable）。tilingKey 与分支：

| tilingKey | 分支条件 | kernel 执行路径 | workspace 使用 |
|---|---|---|---|
| 1000（SIMT） | `innerDim <= 512` 且未被 SIMD 接管 | `SegmentSumSimt` | 非确定性：不使用（`asc_atomic_add` 直接累加）；**确定性：使用**（`segment_sum_simt.h:69-71`） |
| 2000（SIMD 原子） | `innerDim > 512` 且非确定性 且 dtype ∈ {fp32, fp16, bf16, int8, int16, int32} | `AllClear` → `SegmentSumSimd`（原子加） | 不使用 |
| 2002（SIMD 确定性/非原子） | `innerDim > 512` 且（确定性 或 dtype 不支持原子加，如 int64/uint32/uint64） | `AllClear` → `SegmentSumSimdDeterm`（写 workspace）→ `SegmentSumMultiCoreAdd`（读 workspace 归并） | **使用** |

确定性判定：
- SIMT：`context_->GetDeterministic() && dtype ∈ {fp32, fp16, bf16}`（`segment_sum_simt_tiling.cpp:32`）
- SIMD：`GetDeterministic()==1 && 浮点 && blockNumInRow_ != 1`（`segment_sum_simd_tiling.cpp:193`）

### 5.2 tiling 设置

**SIMT 模板**（`segment_sum_simt_tiling.cpp:72`）：

```cpp
constexpr uint32_t ROWS_IN_WORKSPACE = 128;              // :23
constexpr uint32_t RESERVED_WS_SIZE = 16 * 1024 * 1024;  // :24

ge::graphStatus SegmentSumSimtTiling::GetWorkspaceSize()
{
    currentWorkspace[0] = RESERVED_WS_SIZE;
    if (isDeterministic_ == 1) {
        uint64_t ws_size = ROWS_IN_WORKSPACE * innerDim_ * valueTypeBytes_   // tmpRowWs: 128 行部分和
                         + ROWS_IN_WORKSPACE * idTypeBytes_;                 // tmpIdWs: 128 个 seg id
        currentWorkspace[0] += ws_size;
    }
    ...
}
```

kernel 布局（`segment_sum_simt.h:70-71`）：`tmpIdWs`（Index × 128）在前，`tmpRowWs`（TX × 128 × innerDim）紧随其后；每核占 2 行（`TMP_ROWS_PER_CORE=2`，存放跨核边界的首/尾段部分和），最后由 0 号核 `ComputeInWs` 统一归并。

**SIMD 模板**（`segment_sum_simd_tiling.cpp:339`）：

```cpp
constexpr size_t WS_SYS_SIZE = 16 * 1024 * 1024;   // :32

ge::graphStatus SegmentSumSimdTiling::GetWorkspaceSize()
{
    size_t useWorkspace = WS_SYS_SIZE;
    if (isDeterministic_ || !isAtomicSupport_) {   // 即 tilingKey 2002 分支
        useWorkspace += blockNumInRow_ * 2 * (innerDim_ * valueTypeBytes_ + idTypeBytes_)
                      + idTypeBytes_;              // 末尾 +idTypeBytes_ 用于对齐/隔离 cache line
    }
    currentWorkspace[0] = useWorkspace;
    ...
}
```

kernel 布局（`segment_sum_simd_determ.h:113-121`、`segment_sum_simd_mult_core_add.h:82-88`）：
- `sumWorkspace_`：T1 × `blockNumInRow * 2 * innerDim`（每个"行核"写 2 行首/尾段部分和）
- `segIdWorkspace_`：T2 × `blockNumInRow * 2`（对应 seg id），起始偏移按 T2 对齐
- `SegmentSumMultiCoreAdd` 再按列核切分读回并累加到 y。

### 5.3 结论

- key 2000（SIMD 原子）不使用 workspace；key 1000/2002 **仅在确定性（或 dtype 不支持原子加）时使用** user workspace，大小分别为 `128*(innerDim*valueBytes + idBytes)` 与 `blockNumInRow*2*(innerDim*valueBytes + idBytes) + idBytes`。
- ⚠️ **与其他算子惯例不一致**：`segment_sum_apt.cpp` 入口**未调用 `SetSysWorkspace`/`GetUserWorkspace`**，直接把 workspace 基地址传给 kernel 类；确定性分支的用户数据实际写在 **workspace 偏移 0** 处（即落在 16MB 系统保留区内），而 tiling 仍先保留了 16MB。建议与 scatter/scatter_nd 的写法对齐（或确认运行时无冲突）。

## 6. 关键发现汇总

1. **scatter、bucketize_v2：全分支零用户 workspace**，已按任务完成改造：tiling workspace 置 0、删除 RTS 接口引用（scatter 的 `SetSysWorkspace`/`GetUserWorkspace` 及判空早退）、删除业务层全部 workspace 形参/变量（`Scatter`/`ScatterSimt` 的 `Init` 死参数、bucketize UT lambda 的 workspace 形参）。kernel 入口签名的 `GM_ADDR workspace` 为框架固定 ABI 哑元（runtime 按固定槽位追加传参，删除会导致 tiling 错位），保留不使用。
2. **scatter_nd**：仅"确定性 + 量化"分支使用 user workspace；tiling 公式第①项（sumId 区）比 kernel 实际布局多乘 `afterAxis_`，存在超额分配。
3. **segment_sum**：SIMD 原子分支（2000）不用；SIMT 确定性（1000+det）与 SIMD 确定性/非原子（2002）使用，公式见 §5.2；且入口未走 `GetUserWorkspace` 规范路径，用户数据位于 workspace 基地址（系统保留区内），惯例上与其余算子不一致，建议确认/整改。
4. 改造安全性依据：`ASCENDC_OOM`（GM 溢出检查）默认关闭；arch35 上 `GetSysWorkSpacePtr()` 走专用 KFC 地址，与 kernel workspace 参数无关；仓库已有 `index_fill_d`、`broadcast_gradient_args` 等零 workspace 先例。

## 附：代码位置索引

| 内容 | 文件:行 |
|---|---|
| scatter tiling GetWorkspaceSize | `index/scatter/op_host/arch35/scatter_tiling_arch35.cpp:686` |
| scatter kernel 入口 | `index/scatter/op_kernel/scatter_apt.cpp:70` |
| scatter_nd tiling GetWorkspaceSize | `index/scatter_nd/op_host/arch35/scatter_nd_tiling_base.cpp:449` |
| scatter_nd 确定性 kernel workspace 布局 | `index/scatter_nd/op_kernel/arch35/scatter_nd_deterministic.h:193-215` |
| bucketize_v2 tiling GetWorkspaceSize | `index/bucketize_v2/op_host/arch35/bucketize_v2_tiling_base.cpp:163` |
| bucketize_v2 kernel 入口 | `index/bucketize_v2/op_kernel/bucketize_v2_apt.cpp:19` |
| segment_sum SIMT tiling GetWorkspaceSize | `index/segment_sum/op_host/arch35/segment_sum_simt_tiling.cpp:72` |
| segment_sum SIMD tiling GetWorkspaceSize | `index/segment_sum/op_host/arch35/segment_sum_simd_tiling.cpp:339` |
| segment_sum kernel 入口 | `index/segment_sum/op_kernel/segment_sum_apt.cpp:61` |
| segment_sum SIMT kernel workspace 布局 | `index/segment_sum/op_kernel/arch35/segment_sum_simt.h:69-71` |
| segment_sum SIMD determ/multadd 布局 | `index/segment_sum/op_kernel/arch35/segment_sum_simd_determ.h:113-121`、`segment_sum_simd_mult_core_add.h:82-88` |
| sys/user workspace 切分 API | CANN `kernel_operator_common_impl.h`（`SetSysWorkspace`/`GetUserWorkspace`，保留 16MB） |
