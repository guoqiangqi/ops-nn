# ApplyAdamWithAmsgrad 白盒测试设计

> 平台：DAV_3510 / ASCEND950 / Ascend950DT_9592，VectorCore 72 核，UB 248KB
> 本文档由主 Agent 于 Phase 3b 生成，数据源：S2P1_path_list.json + S2P2_param_def.json + S2P1_low_configs.json + S2P1_operator_model.json

## 1. 输入概览

| 输入类别 | 是否提供 | 说明 |
|----------|----------|------|
| torch 接口 | 否 | 无 op_api/aclnn 层，无 torch_npu 绑定；以 op_def/proto/tiling/kernel 为权威 |
| tiling 代码 | 是 | `op_host/arch35/apply_adam_with_amsgrad_tiling_arch35.cpp`（IMPL_OP_OPTILING） |
| kernel 代码 | 是 | `op_kernel/apply_adam_with_amsgrad.cpp`（arch35 入口）+ `op_kernel/arch35/apply_adam_with_amsgrad_kernel.h`（RegBase VF） |
| 资料描述 | 是 | README.md + `op_graph/apply_adam_with_amsgrad_proto.h`（REG_OP 数学语义） |

> **Phase 0 修正记录**：`scripts/scout_k.py` 曾将 `op_kernel/apply_adam_with_amsgrad.cpp` 误判为「Ascend910B 实现」而排除（依据仅是它不在 `arch35/` 子目录下），导致 kernel 分析范围为空。主 Agent 核实其文件头注释明确为 "arch35 / DAV_3510" 且 `#include "arch35/apply_adam_with_amsgrad_kernel.h"`，已恢复为 P0 并同步修正 S2P0_scout_k.json / S2P0_file_manifest.json / S2P0_source_scope.md。

## 2. 事实摘要

| 项目 | 结论 | 来源类别 | 类型 |
|------|------|----------|------|
| 平台 | Ascend950 / arch35 / DAV_3510，**VectorCore 72 核**，UB 248KB | def.cpp:128 / 平台参数 | 事实 |
| dtype | 仅 float32（var/m/v/vhat/grad 及 6 标量全 fp32） | tiling.cpp:119-133 | 约束 |
| tiling key | 单值占位轴 schMode=0，编译变体数=1；**全部 group 共享同一 key** | tiling_key.h:28-35 | 事实 |
| 主张量 | var/m/v/vhat/grad 的 `GetShapeSize()` 必须相等（只比元素总数，不比 rank/各维） | tiling.cpp:103-111 | 约束 |
| 标量输入 | beta1_power/beta2_power/lr/beta1/beta2/epsilon 均 shape (1,)，`ValueDepend(REQUIRED, TILING)` host 直读 | def.cpp:64-99 / tiling.cpp:147-169 | 事实 |
| 输出端口 | **仅 1 个注册输出 var**；m/v/vhat 为算法性 inplace（写回输入 GM，无输出端口） | def.cpp:105 / kernel.h:216-220 | 事实 |
| 输出 shape | = var shape，**无对齐补齐** | infershape.cpp:31-40 | 事实 |
| 属性 | use_locking(bool, 默认 false)，写入 TilingData 但 kernel 从未读取，纯语义占位 | def.cpp:117 / glossary | 事实 |
| value_domain | 6 个控制标量**均有值域约束**（见 §5 与 §9） | S2P1_operator_model.json | 约束 |
| workspace | 恒为 0（WS_SYS_SIZE=0） | tiling.cpp:38,141 | 事实 |

### 平台常量复算（主 Agent 独立验证）

```
RAW_UB_FACTOR = FloorAlign(FloorDiv(248*1024, 72), 8) = FloorAlign(3527, 8) = 3520
blockFactor   = CeilAlign(CeilDiv(totalNum, 72), 8)
clamp 发生 ⟺ 3520 > blockFactor ⟺ blockFactor <= 3512 ⟺ totalNum <= 252864
loopCount > 1 ⟺ blockFactor > 3520          ⟺ totalNum >= 253441
```

## 3. 代码路径全景

```
ApplyAdamWithAmsgrad (arch35 / DAV_3510，tiling_key = schMode = 0 唯一变体)
├── totalNum == 0
│   └── [T1K1] empty_tensor_var_shape_size_zero_fp32                          ← reachable
│       ├── CalcBlockTiling: blockFactor=0, ubFactor=0, return usedCoreNum=1  (tiling.cpp:190-194)
│       └── kernel Process: blockLength_==0 → 早退，无搬运/计算               (kernel.h:231-233)
│
├── totalNum > 0 && ubFactor <= 0        （兜底分支）
│   ├── [T2K1] ...fallback_to_alignElems, denom != 0                          ← DEAD
│   └── [T2K2] ...fallback_to_alignElems, denom == 0                          ← DEAD
│       └── 死因：本平台 ubFactor 恒 = 3520 > 0，`if (ubFactor <= 0)` 恒假    (tiling.cpp:207-209)
│
├── totalNum ∈ [1, 252864]  （ubFactor > blockFactor → clamp 到 blockFactor，单轮）
│   ├── [T3K1] ubfactor_clamped_to_blockfactor_single_tile, beta1_power != 1  ← reachable
│   └── [T3K2] ubfactor_clamped_to_blockfactor_single_tile, beta1_power == 1  ← reachable
│       ├── CalcBlockTiling: ubFactor = blockFactor                           (tiling.cpp:210-212)
│       ├── Init: denom = 1-beta1Power；K2 时 denom==0 → 置 1.0（除零保护）   (kernel.h:115-118)
│       └── kernel Process: loopCount = 1                                     (kernel.h:234)
│
└── totalNum >= 252865      （ubFactor 不 clamp，取 UB 上限 3520）
    ├── [T4K1] ubfactor_ub_bound_multi_loop, beta1_power != 1                 ← reachable
    └── [T4K2] ubfactor_ub_bound_multi_loop, beta1_power == 1                 ← reachable
        ├── 灰区 totalNum ∈ [252865, 253440] → loopCount == 1（边界样本）
        ├── totalNum >= 253441             → loopCount > 1（多轮 + 尾块）    (kernel.h:234-240)
        └── VF body: LoadAlign×5 → Sub/Muls/Add(m_t) → Mul/Sub/Muls/Add(v_t)
                     → Max(vhat_t) → Sqrt/Adds/Muls/Div/Sub(var_t) → StoreAlign×4  (kernel.h:256-292)
```

共 **7** 条路径（= S2P1_path_list.json paths 数组长度），其中 **5 reachable / 2 dead**，分为 **3** 个 group（= S2P2_param_def.json groups 数组长度）。

**路径 ID → group 映射**：T1K1 → `empty_tensor`；T3K1/T3K2 → `ub_clamp_single_tile`；T4K1/T4K2 → `ub_bound_multi_loop`；T2K1/T2K2 → 无 group（dead）。

> **单 key 说明**：本算子仅 1 个 tiling key，3 个 group 共享 key 0。group 的区分依据是 tiling **data**（blockFactor / ubFactor / loopCount）与 kernel 内部值依赖分支（denom），而非 tiling key。故「不同 group 的 key 集合互不相交」这一通用校验规则在本算子上不适用。

## 4. 关键派生变量

| 变量 | 公式 | 依赖项 | 是否参与分支 | 来源 |
|------|------|--------|--------------|------|
| totalNum | `var.GetShapeSize()` | var shape | **是**（==0 / <=252864 / >=252865 三分） | tiling.cpp:113 |
| blockFactor | `CeilAlign(CeilDiv(totalNum, 72), 8)` | totalNum, coreNum | **是**（与 ubFactor 比较决定 clamp） | tiling.cpp:202 |
| usedCoreNum | `CeilDiv(totalNum, blockFactor)` | totalNum, blockFactor | 否（仅 SetBlockDim） | tiling.cpp:203 |
| ubFactor | `FloorAlign(FloorDiv(ubSize,72),8)`，经 `<=0` 兜底与 `>blockFactor` 钳位 | ubSize | **是**（clamp 分支） | tiling.cpp:205-213 |
| loopCount | `CeilDiv(blockLength_, ubLength_)` | blockFactor, ubFactor | **是**（单轮/多轮行为） | kernel.h:234 |
| denom | `1 - beta1Power`；`==0 → 1.0` | beta1_power | **是**（K1/K2 分支） | kernel.h:115-118 |
| lrT_ | `lr * sqrt(1-beta2Power) / denom` | 标量 | 否（数值） | kernel.h:119 |
| blockLength_ | `min(totalNum - blockFactor*blockIdx, blockFactor)`，负值钳零 | totalNum, blockFactor | **是**（==0 早退） | kernel.h:104-108 |

## 5. 测试关注点（groups）

### data_range 与 value_domain 说明

标签集合：`[normal, zero, extreme, negative, tiny_pos, all_ones, near_zero, with_inf, with_nan]`。low 档全部 normal；high 档展开（信息性，非门禁）。

> **⚠️ 本算子族高危约束（优化器控制标量）**
>
> **有 value_domain 约束的输入（禁止套用通用 data_range）**：`beta1_power` / `beta2_power` / `lr` / `beta1` / `beta2` / `epsilon`。
>
> 原因：这 6 个是 Adam 控制标量，不是数据张量。若对其套用含负值/极值的通用 data_range：
> - `beta2_power > 1` → golden 侧 `sqrt(1-beta2_power)` 为负底数开方（numpy 得 nan，某些实现静默丢虚部得有限值），kernel 诚实返 NaN → **假失败**；
> - `epsilon = 0` 且 `vhat_t = 0` → 分母为 0；
> - `beta1_power` 若无保护地取 1.0 → 除零。
>
> **钉定取值**：beta2_power=0.999、lr=0.001、beta1=0.9、beta2=0.999、epsilon=1e-08 全部钉死；beta1_power 作为 K1/K2 路由维度，K1 取 0.1/0.5/0.9，K2 取**恰好 1.0**。
>
> **beta1_power=1.0 是唯一被允许越出 (0,1) 的取值**，且不会假失败：kernel（kernel.h:115-118）与 golden 两侧实现了**同样的** `denom==0 → denom=1.0` 除零保护，两侧一致。
>
> **无 value_domain 约束（可自由展开 data_range）**：`var` / `m` / `v` / `vhat` / `grad` 这 5 个数据张量。

**TTK 落地机制**：6 个标量经 `ValueDepend(REQUIRED, TILING)` 由 host tiling 直读。TTK 侧 `__override_inputs_from_attributes()` 会用 `attributes` 中**与输入同名**的 key 覆写该输入数据，故这 6 个标量必须写进 CSV `attributes`（元素个数=1），其 `input_data_ranges` 槽位置 `(None, None)`。本算子**无 `tests/assets/golden.py`、无 `__input__` 插件兜底**，CSV 值即最终落到 kernel 的值。

### 5.1 `empty_tensor`

**路由条件**：`totalNum == 0`（var/m/v/vhat/grad 元素总数为 0）
**约束**：五个主张量同为空张量且 dtype 均 float32；6 个标量 shape (1,)。

| 维度 | 值或边界 | 轴角色 | 来源 |
|------|---------|--------|------|
| totalNum | [0] | core_split（退化） | tiling.cpp:190-194 |
| var_dtype | float32 | dtype | tiling.cpp:119-122 |
| beta1_power / beta2_power / lr / beta1 / beta2 / epsilon | 0.9 / 0.999 / 0.001 / 0.9 / 0.999 / 1e-08 | scalar（钉定） | value_domain |
| data_range | normal（空 tensor 变体恒 normal） | data_value | 通用指引 |

**不做 K1/K2 拆分**：Process 在 blockLength_==0 时早退，lrT_ 无可观测效果。

**预估组合数**：1

> **待实测风险**：ubFactor=0 时 kernel Init 仍无条件执行 9 次 `pipe_.InitBuffer(que, 1, 0)`（kernel.h:129-137），且 InitBuffer 早于 Process 的早退。零字节 TQue 分配是否合法未能从读取范围内确认，本用例保留以实测。

### 5.2 `ub_clamp_single_tile`

**路由条件**：`1 <= totalNum <= 252864` → `ubFactor(3520) > blockFactor` → clamp 到 blockFactor，每核单轮 UB 循环
**约束**：五个主张量 `GetShapeSize()` 相等且 dtype 均 float32；6 个标量 shape (1,)。

| 维度 | 值或边界 | 轴角色 | 来源 |
|------|---------|--------|------|
| totalNum | [1, 8, 4097, 131072, 252864] | core_split + ub_tile + instruction_align | tiling.cpp:202-213 |
| beta1_power | K1: [0.1, 0.5, 0.9]；K2: [1.0] | 路由（denom 分支） | kernel.h:115-118 |
| beta2_power / lr / beta1 / beta2 / epsilon | 0.999 / 0.001 / 0.9 / 0.999 / 1e-08 | scalar（钉定） | value_domain |
| var_dtype | float32 | dtype | tiling.cpp:119-122 |
| use_locking | false（默认） | attr | def.cpp:117 |
| data_range | normal（low）/ 5 张量展开（high） | data_value | 通用指引 |

边界含义：1 = 下界（rank-0 经 EnsureNotScalar 归一后与 rank-1 size-1 收敛于此）；8 = 对齐边界；4097 = 非对齐；131072 = 中量；252864 = **clamp 上界精确阈值**。

**预估组合数**：15（T3K1=10 + T3K2=5）

### 5.3 `ub_bound_multi_loop`

**路由条件**：`totalNum >= 252865` → `ubFactor(3520) <= blockFactor` → 不 clamp，ubFactor 取 UB 上限
**约束**：同 5.2。

| 维度 | 值或边界 | 轴角色 | 来源 |
|------|---------|--------|------|
| totalNum | [252865, 253440, 253441, 253448, 500000, 786433, 1000000] | core_split + ub_tile | tiling.cpp:202-213 / kernel.h:234 |
| beta1_power | K1: [0.1, 0.5, 0.9]；K2: [1.0] | 路由（denom 分支） | kernel.h:115-118 |
| beta2_power / lr / beta1 / beta2 / epsilon | 0.999 / 0.001 / 0.9 / 0.999 / 1e-08 | scalar（钉定） | value_domain |
| var_dtype | float32 | dtype | tiling.cpp:119-122 |
| data_range | normal（low）/ 5 张量展开（high） | data_value | 通用指引 |

边界含义：**252865 = clamp 分界首值**（blockFactor 由 3512 跳到 3520，clamp 不再发生）；**253440 = 非 clamp 分支上 loopCount==1 的末值**；**253441 = 多轮分界首值**（loopCount=2，尾块极小）；253448 / 500000 / 786433 = 多轮 + 尾块；1000000 = 4 轮。

> **灰区边界（主 Agent 补入）**：`totalNum ∈ [252865, 253440]` 满足本 group 的 condition（不 clamp）但 `loopCount == 1`，既不属于 5.2（clamp 未发生）也不具备多轮行为，Task D 原采样将其整体漏掉。补入 252865 与 253440 后，与已有的 253441 构成 `loops 1→2` 的相邻边界对，用于捕捉 clamp 条件与 loopCount 计算的 off-by-one。这两个值的 loopCount==1 与本 group 其余取值不同，属**有意为之**的边界样本。

**预估组合数**：17（T4K1=10 + T4K2=7）

## 6. 执行模式分析

### 轴映射

| 执行层级 | 映射轴 | 控制变量 | 来源 |
|---------|--------|---------|------|
| 分核 | totalNum | `blockFactor = CeilAlign(CeilDiv(totalNum,72),8)`，`usedCoreNum = CeilDiv(totalNum, blockFactor)` | tiling.cpp:202-203 |
| UB 切分 | totalNum | `ubFactor = FloorAlign(FloorDiv(ubSize,72),8)` 上限 3520；`loopCount = CeilDiv(blockLength_, ubLength_)` | tiling.cpp:205-213 / kernel.h:234 |
| 指令对齐 | totalNum | `VL = GetVecLen()/4`，`repeatTimes = CeilDiv(count, VL)`，尾部由 `UpdateMask` 收窄 | kernel.h:59,183,258 |

### 三层覆盖策略

| 层级 | 模式 | 触发条件 | 对应维度取值 |
|------|------|---------|-------------|
| 分核 | 未开满核 | totalNum < 72*8=576（blockFactor 最小 8） | totalNum=1, 8 |
| 分核 | 开满核 | totalNum >= 576 | totalNum=4097, 131072, 252864 及以上 |
| 分核 | 有尾核 | totalNum 不被 blockFactor 整除 | totalNum=4097, 786433 |
| UB | 单 pass（clamp） | totalNum <= 252864 | 5.2 全部取值 |
| UB | 单 pass（非 clamp 灰区） | 252865 <= totalNum <= 253440 | totalNum=252865, 253440 |
| UB | 多 pass + 尾块 | totalNum >= 253441 | totalNum=253441(2轮), 253448, 500000, 786433, 1000000(4轮) |
| 指令 | 对齐 | totalNum % 8 == 0 | totalNum=8, 131072, 252864, 253440, 253448, 500000, 1000000 |
| 指令 | 非对齐 | totalNum % 8 != 0 | totalNum=1, 4097, 252865, 253441, 786433 |

## 7. 未确认项

| # | 问题 | 原因 | 建议处理 |
|---|------|------|---------|
| 1 | `AscendC::Reg::UpdateMask<T>(remain)` 的 `remain` 在 VF 循环体内无显式自减（kernel.h:255-292）。若其形参为传值而非引用，尾 repeat 的 mask 会用满 count 生成 → 越界写 | 实现头文件不在 S2P0 读取范围内 | **由用例实测覆盖**：totalNum 取非 VL 整数倍（1/4097/252865/253441/786433）即可暴露 |
| 2 | 空 tensor 时 `InitBuffer(que, 1, 0)` 零字节 TQue 分配是否合法 | 框架实现不在读取范围内 | **由 5.1 用例实测覆盖** |
| 3 | `Ops::Base::GetUbBlockSize(context)` 是否确为 32B（决定 alignElems=8） | 实现在 op_common，不在读取范围 | 按源码注释断言取 32；全部阈值复算与之自洽 |

> 三项均为「源码读取范围外的实现细节」，不阻塞用例生成，且都已有用例覆盖其可观测后果。

## 8. 设计估算

| 项目 | 值 | 说明 |
|------|----|------|
| 路径数 | 7 | T1K1 + T2K1 + T2K2 + T3K1 + T3K2 + T4K1 + T4K2 |
| — reachable | 5 | T1K1 / T3K1 / T3K2 / T4K1 / T4K2 |
| — dead | 2 | T2K1 / T2K2（ubFactor<=0 恒假） |
| group 数 | 3 | empty_tensor + ub_clamp_single_tile + ub_bound_multi_loop |
| tiling key 数 | 1 | schMode=0（全 group 共享） |
| S2P2 参数组合数 | 33 | 1 + 15 + 17 |
| 网络配置数 | 18 | S2P1_low_configs.json（ResNet50 / BERT / GPT-2 / ViT / LLaMA） |
| data_range 标签 | 9 | 仅对 5 个数据张量展开；6 个控制标量被 value_domain 排除 |
| 最大 totalNum（路径用例） | 1e6 | 多轮循环阈值仅 253441，无需大 shape |
| 最大 totalNum（网络用例） | 23440896 | BERT word embedding [30522,768] |

## 8.1 Step 6（pytest）不适用说明

本算子**不生成** `conftest.py` / `S6_test_apply_adam_with_amsgrad.py`，理由如下（三项均已实测确认）：

| # | 前置条件 | 实测结果 | 影响 |
|---|---------|---------|------|
| 1 | torch_npu 绑定 | 算子无 `op_api/` 目录，全仓无 `aclnnApplyAdamWithAmsgrad` 符号 | pytest 无从调用算子 |
| 2 | `docs/aclnn*.md`「计算公式」节 | 算子无 `docs/` 目录 | `pytest-gen/00-execution-order.md` 规定该节是 reference 实现的**唯一依据**，该依据不存在 |
| 3 | torch_npu 运行时 | `import torch_npu` → `ModuleNotFoundError` | 模板首行 `pytest.importorskip("torch_npu")` 会整文件 skip |

若强行生成，产物只会整体 skip —— 正是 `pytest-gen/03-pitfalls.md` 明令禁止的「假 PASS」，不具任何验证价值；且 reference 实现将失去权威来源，等同臆造。

**替代验证路径**：本算子的功能/精度验证由 **TTK kernel 模式**承担（skill 的 TTK 可选模块，走「方式 B：独立调用」，不依赖 Step 6 产物）。其 golden 由 `golden_plugin.py` 承载，该文件的计算语义**直接比对 kernel 源码**（`op_kernel/arch35/apply_adam_with_amsgrad_kernel.h:111-119, 266-286）逐行核验，比 aclnn 文档更贴近实现真相。

连带影响：`S6_tilingkey_coverage.json` 与 `tilingkey_logs/` 同样不产出。本算子 tiling key 恒为单值 `schMode=0`（`tiling_key.h:28-35`，编译变体数=1），tilingkey 覆盖率无区分度——全部 1014 条用例必然且只能命中同一个 key，该指标对本算子无信息量。

## 9. 验证结论

Step 3 交叉验证全局状态：**pass_with_warnings**（pass 2 / **fail 0** / warn 9，见 S3_verification_report.md）。
26 条 source_constraints 的 source_expr 逐条字面命中；5 条 reachable 路径的行号、conditions、key_instructions 全部属实。

### 验证器独立复核的 4 项（全部成立）

| # | 项目 | 独立复核结论 |
|---|------|-------------|
| 1 | scout_k 修正 | **正确**。该 .cpp 头注释 L13 明写 arch35/DAV_3510，L22 include `arch35/..._kernel.h`，是 `op_kernel/` 下唯一 .cpp，14 参数签名与 _def.cpp 严格对应，全文无 910B 标识 |
| 2 | T2K1/T2K2 dead | **成立**。独立复算 FloorDiv(253952,72)=3527，FloorAlign(3527,8)=3520>0；进入兜底需 ubSize<576，而 C3 已拦截 ubSize==0 |
| 3 | 灰区值 252865/253440 | **与主 Agent 复算一致**，且确实满足 T4 全部 conditions（`ubFactor <= blockFactor`） |
| 4 | K2 除零保护 | **确认存在**，kernel.h:115-118 原文与 C19 一致；beta1Power 经 ValueDepend 由用户输入可控 |

### 主 Agent 对 9 项 warn 的逐条判断

**已修正（3 项实质缺陷）**：

- **W8 golden_plugin.py 缺失（验证器新发现，最高优先）** → **已修正**。主 Agent 先前为避免复用陈旧产物而删除该文件，导致 traceability L110 引用悬空，且 T3K2/T4K2 的 beta1_power=1.0 取值所依赖的 golden 侧除零保护无文件承载。现已恢复，并**逐行重新比对 kernel 源码**确认：`denom==0→1.0` 保护、`lr_t` 公式、先乘 lr_t 再除的顺序、`sqrt(vhat)+eps` 顺序、仅返回 `[var_t]`（对应唯一注册端口）全部与 kernel.h:111-119/266-286 一致。
- **W6 constraint_note 自相矛盾** → **已修正**。首句原写「totalNum ∈ [253441, 1000000]」与实际取值（含 252865/253440）及 mode 的「>=252865」冲突；现更正为 [252865, 1000000] 并注明「[252865,253440] 为 loopCount==1 灰区，>=253441 才 loopCount>1」。同步修正 S2P2_traceability.md 的触发条件表（L86）、group 汇总表（L131）、以及 L134「未残留内部变量名」的过强断言（改为「例外：灰区说明文字有意保留内部变量名」）；path_list 的 T4K1/T4K2 `key_instructions` 由「loopCount > 1」改为「loopCount >= 1，分灰区/多轮两种情形」。四个 S2P2 文件（analysis_data / dim_spec / param_def_groups / param_def）已全部同步。
- **W9 dispatch_coverage 称「无 dead 路径」** → **已修正**。该表述与 paths[] 中 T2K1/T2K2 的 `reachability: "dead"` 冲突（Task A 阶段尚未做可达性判定时的残留）。现更正为「5 reachable / 2 dead」并附死因与复算依据；同时把 Task D 的 reachability/group/dead_reason 回填到 S2P1_path_list.json 的 paths[]，使该文件自洽。

**不修正（6 项良性）**：

- **W2（m/v/vhat 为非注册端口条目）**：**有意为之**。这 3 条是算法性 inplace 的语义记录，主 Agent 已在 operator_model 中标注 `is_registered_port: false` / `port_index: null` 并新增 `registered_output_port_count: 1` 与 `inplace_semantics`，正是为防止下游 TTK 转换误将其写入 `output_*` 字段。底层事实与 _def.cpp「仅 1 个 Output」一致。
- **W3（无 InferDtype 函数）** / **W4（dtype 约束两层 Grep 无命中）**：事实为 dtype 约束以另两种形式存在——_def.cpp 各端口 `.DataType({ge::DT_FLOAT})`，以及 tiling.cpp:119-122/129-132 的运行期校验。二者均与 operator_model 的 float32 单值一致，非扫描规则覆盖范围，S2 产物已如实记录 fp32-only。
- **W5（无 aiconfig 字段）**：operator_model 未收录 _def.cpp L121-127 的 capability flags；这些 flag 不影响用例参数选取。
- **W1（C7 的 variables 含 `consistencyIdx`）**：source_expr 文本内是 `idx`；属命名粒度差异，语义无误。
- **W7（无 `TILING_KEY_IS` 块）**：本 kernel 走 ASCENDC_TPL 分发，验证器已改以唯一模板实例化块为对象执行检查并显式声明，判定有效。

**结论**：0 fail，无需回退 Step 2；3 项实质缺陷已修正并全部复验，6 项 warn 为良性说明项。用例参数与路径覆盖**未因任何 warn 而改变**（灰区样本本身被验证器确认有效，问题仅在文档表述）。可进入 Step 5。
