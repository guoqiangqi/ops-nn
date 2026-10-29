# QuantMaxV2 代码审查与性能分析报告

> 审查对象：`quant/quant_max_v2`（分支 `quant_max_v2`）
> 审查方式：全量通读源文件 + 仓内同类算子对照（`grouped_quant_max`、`grouped_dynamic_block_quant`、`quant_max`、`dynamic_block_quant` 等）
> 说明：本报告不含任何真机/编译验证结果，全部结论来自静态分析。凡涉及「需要实测确认」的条目已显式标注。

---

## 0. 总体结论

算法主体质量不低。分组边界二分、三路软件流水的 tile 边界、bf16 位模式取 max 这三处，我按 `(loopNum, loopTail)` 与 `tileCount/outputDelay` 的全部组合手工推演过，**每个 tile 恰好 CopyIn/Compute/CopyOut 一次，无重复写、无丢块、长度全对**，队列深度（bf16 深 4 预取 3，其余深 2 预取 1）与流水深度严格匹配。

风险不在算法，集中在三处：

1. **整个 V2 从未编译、从未运行。** 测试与样例全部是 V1 残留，函数签名对不上，当前状态下编译不过。
2. **接口五处声明互相矛盾**（op_graph / op_def / aclnn / docs / torch），图模式直接不可用。
3. **动态模式存在结构性的 2× 读放大**，且仓内同类算子已经有现成的单趟写法可以借鉴。

按优先级排序如下，完整清单见后文。

| # | 问题 | 严重度 | 位置 |
|---|---|---|---|
| 1 | op_kernel UT 编译不过（模板参数 + 参数个数） | 阻断 | `tests/ut/op_kernel/test_quant_max_v2.cpp` |
| 2 | example 编译不过（少一个 yScale 参数） | 阻断 | `examples/arch35/test_aclnn_quant_max_v2.cpp` |
| 3 | op_graph proto 缺 y_scale 输出、输入名仍是 scale_inv | 阻断（图模式） | `op_graph/quant_max_v2_proto.h` |
| 4 | `dst_type_max` 默认 15.0 与目标 dtype 不匹配 | 高（静默精度损失） | `op_host/quant_max_v2_def.cpp` |
| 5 | 动态模式两遍读 x | 高（性能） | `op_kernel/arch35/quant_max_v2_regbase.h` |
| 6 | `MergeScale` 每核读整张 amax 矩阵 | 中（性能） | 同上 |
| 7 | 未使用 UB 缓冲无条件分配 | 中（性能） | 同上 |
| 8 | `dst_type` 属性读取宽度不一致 | 中 | tiling vs infershape |
| 9 | 逐 tile 标量↔向量往返，缺显式 V→S 同步 | 中 | `regbase.h` |
| 10 | `Contiguous` 作用在输出张量上 | 中 | `op_api/aclnn_quant_max_v2.cpp` |
| 11 | `group_list` 内容零校验 | 低-中 | tiling |
| 12 | 空 tensor 路径 `EmitYScale`/`MergeAmax` 仍在 core 0 执行 | 低 | `regbase.h` |

---

## 1. 阻断性问题：当前状态下编译不过

### 1.1 op_kernel 单元测试签名错配

`tests/ut/op_kernel/test_quant_max_v2.cpp` 中有 5 处调用：

```cpp
::quant_max_v2<0>(x, scale, groupList, y, amax, workspace, tiling);
```

而真实入口 `op_kernel/quant_max_v2.cpp:21-23` 是：

```cpp
template <uint64_t RoundMode, uint64_t QuantMode>
__global__ __aicore__ void quant_max_v2(GM_ADDR x, GM_ADDR scale, GM_ADDR groupList,
                                                GM_ADDR y, GM_ADDR amax, GM_ADDR yScale,
                                                GM_ADDR workspace, GM_ADDR tiling)
```

三处错配：

- 模板参数只给了 1 个，`QuantMode` 无法推导；
- 实参 7 个 vs 形参 8 个（缺 `yScale`）；
- `ICPU_RUN_KF(run, 1, x, nullptr, nullptr, y, amax, workspace, tiling)` 传 8 个 `GM_ADDR` 给一个 7 参 lambda。

即使修好签名，`test_dynamic_per_tensor_zero_guard` 在 `isDynamic=1` 时把 `scale` 与 `yScale` 都传 `nullptr`，`EmitYScale()` 会 `DataCopyPad` 到空的 `yScaleGm_`。该用例需要同时补上 `QuantMode=TPL_QUANT_MODE_DYNAMIC` 和一个真实的 yScale buffer。

**这批 UT 是死代码，没有执行过任何一次。**

### 1.2 example 参数个数不足

`examples/arch35/test_aclnn_quant_max_v2.cpp:166-167` 传 11 个参数，而 `aclnnQuantMaxV2GetWorkspaceSize` 需要 12 个（缺 `yScaleOut`），直接编译失败。

### 1.3 op_host UT 的 IO 数量对不上

`tests/ut/op_host/arch35/test_quant_max_v2_tiling.cpp:78` 等处一律 `NodeIoNum(3, 2)` / `IrInstanceNum({1,1,1},{1,1})`，但 op_def 声明的是 **3 个输出**（y / amax / y_scale）。`test_quant_max_v2_infershape.cpp` 同样全是 `(3, 2)`。

### 1.4 UT 重复定义了 tiling 数据结构

`tests/ut/op_kernel/test_quant_max_v2.cpp:35-49` 手工复制了一份 `TestQuantMaxV2TilingData`，注释里写明「字段顺序与类型必须完全一致」。直接 include 真实头文件即可，手工副本会在真实结构体变更时静默失效。

---

## 2. 正确性风险

### 2.1 【高】`dst_type_max` 默认值与目标 dtype 不匹配

`op_host/quant_max_v2_def.cpp:78-81`：

```cpp
this->Attr("round_mode").AttrType(OPTIONAL).String("round");
this->Attr("dst_type").AttrType(OPTIONAL).Int(ge::DT_HIFLOAT8);
this->Attr("output_amax").AttrType(OPTIONAL).Bool(true);
this->Attr("dst_type_max").AttrType(OPTIONAL).Float(15.0f);
```

默认 `dst_type = 34`（HIFLOAT8，可表示到 32768），而 `dst_type_max` 默认 15.0。调用方不显式传值时，动态量化得到 `q = 15 / amax`，输入幅值只用到 hifloat8 可用动态范围的极小一段 —— 约损失 `log2(32768/15) ≈ 11` 个指数档的精度。

`dst_type = 36`（E4M3，最大 448）时同理。

更危险的是校验只查数值区间，不查与 dtype 的匹配（`quant_max_v2_tiling_arch35.cpp:192-195`）：

```cpp
dstTypeMax_ < 0.0f || dstTypeMax_ > 32768.0f || !std::isfinite(dstTypeMax_) || ...
```

用户传 `dst_type = 36, dst_type_max = 32768` 时，`x * q` 可达 32768，Cast 到 E4M3 后全部饱和到 ±448 —— **静默输出全错**。

**建议**：参照仓内 `grouped_dynamic_block_quant_large_block.h:90-92` 的做法，按 dtype 建立常量表：

```cpp
constexpr static float FP8_E5M2_MAX_VALUE   = 57344.0f;
constexpr static float FP8_E4M3_MAX_VALUE   = 448.0f;
constexpr static float HIFP8_MAX_VALUE      = 32768.0f;
```

默认值按 `dst_type` 取值，并做范围交集校验。

### 2.2 【中】`dst_type` 属性读取宽度不一致

- tiling：`quant_max_v2_tiling_arch35.cpp:169` 用 `GetAttrPointer<int32_t>`
- infershape：`quant_max_v2_infershape.cpp:128` 用 `GetAttrPointer<int64_t>`

GE 的 `AttrType::Int` 内部按 `int64_t` 存储，小端下 `int32_t` 读取「碰巧」能得到正确值，但这是 UB。而 infershape UT 全部用 `CreateFrom<int64_t>` 构造，**恰好掩盖了真实图模式下可能暴露的问题**。

两者必须统一，并与 op_def 中 `.Int()` 的注册方式对齐。

### 2.3 【中】逐 tile 的标量↔向量往返缺少显式 V→S 同步

`op_kernel/arch35/quant_max_v2_regbase.h:443` 附近的模式：

```cpp
float currentGroupMax = maxLocal.GetValue(groupIndex);       // 标量读 UB
AscendC::Reg::Duplicate<float>(vregTileMaxFp32, currentGroupMax, mask);
...                                                          // 向量累加
AscendC::Reg::StoreAlign<...>(((float*)maxAddr + groupIndex), vregTileMaxFp32, maskOne);  // 向量写 UB
```

每次 `Compute()` 都以「标量读取上一 tile 的向量写结果 → 累加 → 向量写回」结束，两次 `Compute()` 之间没有 `SetFlag<V_S>`。

作者本人在 `FinalizeDynamicBf16GroupMax`（`regbase.h:514-516`）写了：

```cpp
// The scalar wait drains all per-tile stores before the final vector reduction reads the UB scratch.
int32_t vectorToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S);
SetFlag<AscendC::HardEvent::V_S>(vectorToScalar);
WaitFlag<AscendC::HardEvent::V_S>(vectorToScalar);
```

说明这条约束是已知的，却没在主路径上加。**需实测确认** `__VEC_SCOPE__` 退出是否隐含 fence；若不隐含，结果是丢掉部分 tile 的 max → amax 偏小 → 量化溢出。

根治办法见 §4.4：把累加器留在寄存器里跨 tile 传递，从根上消除这次往返。

### 2.4 【低-中】空 tensor 路径下仍有核执行归约逻辑

`actualCoreNum_ == 0` 时，`regbase.h:870`：

```cpp
if (coreIdx_ != (actualCoreNum_ > 1 ? 1 : 0)) {
    return;
}
```

`actualCoreNum_ = 0` 时该条件对 core 0 为假，于是 core 0 继续执行：从 `maxBuf_`（Init 时已 `Duplicate` 为 0）读出全 0，写出 `numGroups_` 个 float 到 `yScale`。结果落在合法范围内、值全 0，**不越界但也不应走这条路**。

同理 `MergeAmax`（`regbase.h:779`）的 `if (coreIdx_ >= 1) return;` 也放过 core 0，静态 + `outputAmax` 时会去读从未写入的 `coreGroupMaxGm_`。

两处都建议增加 `actualCoreNum_ == 0` 早退。

### 2.5 【低】`group_list` 内容完全不做校验

tiling 只校验长度与 `1..384` 范围，kernel 二分查找时**假设单调递增且末元素 × dim1 == x 元素总数**。违反时：

- 末元素偏小 → 尾部元素不参与任何 group，`y` 对应区域**不被写入**（保持未初始化）；
- 单调性被破坏 → 二分定位到错误的 group，`segStart > segEnd` 后被 `segLen <= 0` 跳过，同样漏写。

文档里写了约束，但代码零防御。`group_list` 最多 384 个元素，host 侧读一次代价可忽略，建议在 tiling 中做单调性与末值校验。

### 2.6 【低】`ubFactor_` 缺少 `> 0` 下界保护

`quant_max_v2_tiling_arch35.cpp:307-311` 只判了 `tmpBuffer >= availableUb`，之后：

```cpp
ubFactor_ = (ubFactor_ / alignElem) * alignElem;   // 可能被整除成 0
```

kernel 中 `loopNum = segLen / ubFactor`（`regbase.h:268`）会除零。当前 384 组上限下余量充足（见 §4.3 的数值核算），够不到，但这是靠参数上限「碰巧」安全的。建议加一行 `OP_CHECK_IF(ubFactor_ <= 0, ...)`。

---

## 3. 接口一致性：五处声明互相打架

| 项 | op_graph proto | op_def | infershape | aclnn / docs | torch |
|---|---|---|---|---|---|
| 输入 1 名称 | **`scale_inv`** | `scale` | — | `xScaleOptional` | `scale` |
| 输出数量 | **y, amax（2 个）** | y, amax, **y_scale**（3 个） | 3 个 | 3 个 | 3 个 |
| `round_mode` 默认 | **`"rint"`** | `"round"` | — | `"round"` | `"round"` |
| `dst_type` 默认 | **35（E5M2）** | **34（HIF8）** | — | 34 | 34 |
| `dst_type_max` 默认 | 15.0 | 15.0 | — | 15.0 | 15.0 |

`op_graph/quant_max_v2_proto.h:50-60` 是最过时的一份：

```cpp
REG_OP(QuantMaxV2)
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OPTIONAL_INPUT(scale_inv, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(group_list, TensorType({DT_INT64}))
    .OUTPUT(y, TensorType({DT_HIFLOAT8, DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN}))
    .OUTPUT(amax, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    ...
```

**图模式无法表达动态量化的 `y_scale` 输出**，而 op_def 将其声明为 REQUIRED —— 图模式下这个算子会直接建不起来。叠加 §2.1 的默认值问题，proto 的 `(35, "rint", 15.0)` 与 op_def 的 `(34, "round", 15.0)` 是两套完全不同的语义。

### 3.1 输出张量上调用 `Contiguous` 产生多余拷贝

`op_api/aclnn_quant_max_v2.cpp:275`：

```cpp
auto yContiguous = l0op::Contiguous(y, uniqueExecutor.get());
```

`y` 是待写输出而非输入。对一块尚未初始化的输出做 `Contiguous`，等于整块拷贝一次，最后还要 `ViewCopy` 回去。当 `y` 非连续时，代价是 full tensor 的一次读 + 一次写。

正确做法：对输出只做 `ViewCopy`；仅当非连续时才把连续 buffer 交给 kernel。

### 3.2 文档内含内部评审材料

`docs/aclnnQuantMaxV2.md:336-428` 的「实现说明」「附录」两节带有：

```
> <font color="#FF0000">**（暂时只对内，md文件上传gitee前需删除！！）**</font>
```

上库前必须删除。

---

## 4. 性能优化点

按收益排序。所有估算均为静态推算。

### 4.1 【最大】动态模式两遍读 x —— 结构性带宽放大

当前流程：

```
pass1: 读全部 x → per-tile amax → 写 workspace（每核 groupStride × 4B）
SyncAll
MergeScale: q = dstTypeMax / amax
pass2: 再读一遍全部 x → x * q → Cast → 写 y
```

GM 流量（每元素字节）：

| x → y | 当前 | 理论最小 | 放大 |
|---|---|---|---|
| bf16 → fp8 | 2 + 2 + 1 = **5** | 2 + 1 = 3 | **+67%** |
| fp32 → fp8 | 4 + 4 + 1 = **9** | 4 + 1 = 5 | **+80%** |

关键在于：**单个 group 通常是有界的**。MoE / 分组量化场景下，hidden 4096 × 1~8 行 × 2B = 8~64 KB，而 A5 单核 UB 为 256 KB。当前 `CalcUbFactor` 在 bf16-dynamic 下把 `ubFactor_` 钳到 8192 元素（16 KB）—— 也就是说**绝大多数真实 group 完全装得进 UB**。

**建议**：增加「组内驻留」fast path —— 若 `segLen * sizeof(T)` 能放进一块驻留 buffer，则 CopyIn 一次，算出 max 后**用同一份 UB 数据**完成乘系数与 Cast，pass2 完全消失。对 bf16/fp16 输入的小 group（最常见的形态）收益接近 40% 的读带宽。

**仓内参照**：`grouped_dynamic_block_quant/op_kernel/arch35/grouped_dynamic_block_quant_large_block.h:264-308` 的 `ProcessOneLoop` 就是标准写法 —— 倒序流式 `CopyIn → ComputeXTmpMax`，算完块内 max 后**同一块 `xLocalAddr` 直接拿去 `ComputeOutVF` 输出**，从不二次读 GM。它甚至特意倒序遍历，因为最后一块的 `xLocalAddr` 在循环结束后仍然存活，可以直接复用（只有 `ubLoopNumIdx != 0` 时才 `FreeTensor`）。这个技巧在 V2 中完全没有使用。

### 4.2 【大】`MergeScale` 每个核都读整张 amax 矩阵

`regbase.h:656-659`：

```cpp
DataCopyExtParams copyParams{static_cast<uint16_t>(actualCoreNum_),
                             static_cast<uint32_t>(groupStride_ * sizeof(float)), 0, 0, 0};
DataCopyPad(groupMax, coreGroupMaxGm_, copyParams, {false, 0, 0, 0});
```

`numGroups = 384, coreNum = 24` 时：

- 每核读 24 × 384 × 4 = **36 KB**
- 24 个核合计 **864 KB** 冗余 GM 读
- 而每个核真正需要的只有自己负责的 `[firstGroupForCore_, lastGroupForCore_]` 区间（通常 ~16 个 group，约 1.5 KB）

**建议**：只搬运自己负责的 group 列区间。`groupStride_` 是 32B 对齐的，用 3D `DataCopyExtParams`（`blockCount = actualCoreNum_`, `blockLen = (last-first+1)*4`, `srcStride = groupStride_*4 - blockLen`）即可。更彻底的做法：core 0 归约后写回 workspace，`SyncAll`，其余核只读自己那几列。

可省掉这次读的约 96%。

顺带：`EmitYScale`（`regbase.h:875-878`）也是逐 group 的 `GetValue`/`SetValue` 标量循环，可改为一次向量 `Div` + `DataCopyPad`。

### 4.3 【中】UB 缓冲无条件分配

`Init()`（`regbase.h:140-168`）中以下缓冲是**无条件**分配的：

| 缓冲 | 大小（numGroups=384, coreNum=24） | 实际需要条件 |
|---|---|---|
| `inQueueGroupMax_` | **37,120 B** | 仅 `isDynamic \|\| outputAmax` |
| `outQueueAmax_` | 1,536 B | 仅 `outputAmax` |
| `groupListBuf_` | 3,072 B | 仅 `hasGroupList` |
| `maxBuf_` | 1,536 B | 始终需要（归约中转） |

在 `scale=per-tensor + output_amax=false`（静态推理最常见的配置）下，前两项合计 **38,656 B ≈ 37.8 KB，占 256 KB UB 的 14.7%**；若再不含 groupList，则再加 3 KB，合计约 **40.8 KB / 15.5%**。

这部分 UB 被死占用，会按比例压低 `ubFactor_` 与每 tile 的有效吞吐。

**建议**：按 `tilingData_` 标志条件 `InitBuffer`；host 侧 `CalcUbFactor` 的 `tmpBuffer` 同步改为条件累加。目前 `quant_max_v2_tiling_arch35.cpp:300` 的写法比较别扭：

```cpp
int64_t tmpBuffer = scaleSize + groupListSize + maxSize + groupMaxSize + amaxSize + (hasScale_ ? 0 : scaleSize);
```

建议整体改成与 kernel 一一对应的条件表，避免两侧再次漂移。

**另注**：`bf16TileMaxBuf_` 明显超配。`tileMaxCount_` 在 `regbase.h:260` 处**每个 group 都被清零**，所以缓冲内最多只有一个 group 的 tile 数（`ceil(groupLen/ub) + 1`），而 host 按 `ceil(blockFactor/ub) + numGroups` 计算，可能大一个数量级。

### 4.4 【中】逐 tile 标量↔向量往返

`regbase.h:443` 每个 tile 都执行：

```
标量 GetValue(maxLocal[g])   ← S 流水线停顿
Duplicate → 整个 tile 的向量计算 → Reduce → StoreAlign
```

其中 `Reduce` 是跨 lane 的多周期操作。

**建议**：把 `Process` 内层对同一 group 的所有 tile 合并到**一个 `__VEC_SCOPE__`** 中，让 `vregTileMaxFp32` 跨 tile 保活，group 结束时才 `Reduce` + 写回一次。同时消除 §2.3 的同步风险。

### 4.5 【中】`DataCopyPad` 使用过宽

`CopyInX`（`regbase.h:392-399`）只有一种情况走对齐快路径：

```cpp
if (tilingData_->isDynamic && !tilingData_->hasGroupList && xLen % alignElements == 0 &&
    xInOffset % alignElements == 0) {
    DataCopy<T>(xLocal, xGm_[xInOffset], xLen);
} else {
    DataCopyPad<T>(xLocal, ...);
}
```

也就是说：**静态量化的全部输入、以及动态带 groupList 的输入，即使完全 32B 对齐也一律走 Pad 路径**。`CopyOutY` 更是**无条件** `DataCopyPad`。

而 host 侧算出的 `ubFactor_` 是 `lcm(alignElemX, alignElemY)` 的整数倍（`quant_max_v2_tiling_arch35.cpp:310-311`），因此**满 tile 天然对齐**，只有 `loopTail` 那一个 tile 需要 Pad。

**建议**：满 tile 走 `DataCopy`，尾块才走 `DataCopyPad`。判据：

```cpp
(segStart + i * ubFactor) % alignElements == 0 && ubFactor % alignElements == 0
```

### 4.6 【中】`SetBlockDim(coreNum_)` 应改为 `actualCoreNum_`

`quant_max_v2_tiling_arch35.cpp:393` 固定 `SetBlockDim(coreNum_)`。当 `shape < coreNum_` 时（小 batch / 小 MoE 场景常见），`actualCoreNum_ < coreNum_`，多出来的核全部空转一圈后退出，还要参与 `SyncAll`。

改为 `SetBlockDim(actualCoreNum_ > 0 ? actualCoreNum_ : 1)` 即可，顺带消除 §2.4 中那些防御分支在 `SyncAll` 上的隐患。

### 4.7 【小】Reverse 遍历缺少依据

`regbase.h:271-300` 中动态模式的 pass2 采用倒序遍历，代码中没有任何注释说明理由。倒序对 GM 预取/局部性没有正向作用（反而与硬件预取器的正向流偏好相反）。结合 git log 中一连串「回退…无显著收益方案」的提交，这很可能是某次实验的残留。

**建议**：若没有 A/B 实测数据支撑则删除，可少一整个分支和 `static_assert`。

### 4.8 【小】其他

- `CopyXAndCompute` 声明了但从未调用（V1 遗留）。
- `ALIGN_64` 常量声明未使用。
- `FLOAT_OVERFLOW_MODE_CTRL` 在 `op_kernel/quant_max_v2.cpp` 与 `regbase.h` 中各 `#define` 一次（值相同，合法但应收敛到一处）。
- `firstGroupForCore_` / `lastGroupForCore_` 在 dynamic 模式下被计算两次（`Process` 两遍各算一次），可缓存。

---

## 5. 工程卫生

| 文件 | 问题 |
|---|---|
| `_rewrite_api.py` / `_rewrite_host.py` / `_rewrite_kernel.py` | 代码改写用的临时脚本（共 262 行），未被任何 CMake 引用，不应入库 |
| `torch_extension/__pycache__/`、`tests/st/__pycache__/` | `.pyc` 文件入库（`.gitignore` 未覆盖子目录） |
| `quant_max_v2_validation.bundle`（仓库根） | 验证产物 |
| `docs/aclnnQuantMaxV2.md:336-428` | 内部评审材料，含「上传 gitee 前需删除」标记 |
| `tests/st/` 下的 ST 脚本 | 未随 V2 更新，对应 `__pycache__` 已过期 |
| `README.md` | 自述「V1 派生测试与样例仍需完整迁移；未完成 A5 构建或真机运行」—— 这是整包最大的风险项 |

---

## 6. 建议落地顺序

1. **让代码能编译**（§1）：修 op_kernel UT（8 参 + 双模板参数）、example（12 参）、op_host UT 的 `NodeIoNum(3, 3)`。在此之前所有「已验证」都是纸面的。
2. **统一接口**（§3）：`op_graph/quant_max_v2_proto.h` 补 `y_scale` 输出、`scale_inv` 改名、对齐 `round_mode` / `dst_type` 默认值。图模式不修则算子不可用。
3. **`dst_type_max` 按 dtype 设默认值并做匹配校验**（§2.1）。静默精度损失比崩溃更危险。
4. **性能主线：动态模式组内驻留单趟化**（§4.1），这是唯一的大头；其次是 `MergeScale` 只读自己那段（§4.2）。
5. **UB 按模式条件分配**（§4.3）+ `SetBlockDim(actualCoreNum_)`（§4.6），零风险纯收益。
6. **收尾清理**：`Contiguous(y)` 双拷贝（§3.1）、`Reverse` 分支（§4.7）、`GetAttrPointer` 宽度（§2.2）、`group_list` 校验（§2.5）、§5 的仓库卫生项。

---

## 附录 A：已验证正确的部分

为避免过度报告，以下是我逐条手推后**确认无误**的部分，不必再改动：

- **通用分支的 tile 边界**：在 `(loopNum, loopTail) ∈ {(0,5), (1,0), (1,5), (2,0), (2,3), (3,0)}` 下，每个 tile 恰好 CopyIn/Compute/CopyOut 一次，长度与偏移全对。
- **Reverse 分支的输出覆盖**：在 `tileCount = 1..4`、`outputDelay ∈ {1, 2}` 下，无重复写、无丢块。
- **队列深度与流水深度的匹配**：bf16 深 4 预取 3，其余深 2 预取 1，与代码中的种子/回溯逻辑严格对应。
- **分组二分查找**：`firstGroup` / `lastGroup` 的收敛条件与 `groupList` 单调假设一致；`firstGroup = 0`、`lastGroup = -1` 的兜底正确处理了 core 区间位于所有 group 之外的边界。
- **bf16 位模式取 max**：对非负 IEEE754 位模式而言 `Max<uint16_t>` 等价于数值比较，`And 0x7fff` 取绝对值的做法成立（同 `grouped_dynamic_block_quant_large_block.h:330-341`）。

## 附录 B：本次审查未覆盖的范围

- 未做真机运行、未做 msprof 性能实测，所有性能数字均为静态带宽估算。
- 未审查 `tests/st/` 下的 Python 基准脚本的实际逻辑。
- 未验证 `torch_extension` 在真实 PyTorch 环境下的注册链路。
- Workflow / 子代理编排在本次会话中不可用，同类算子的对照为人工抽样（`grouped_quant_max`、`grouped_dynamic_block_quant`、`quant_max`），未穷举 `dynamic_quant_v2`、`dynamic_mx_quant` 等其余同类算子。建议后续补一轮横向对照。
