# FusedSgd 设计准备结论（DESIGN_PREP）

> 场景：ops-registry-invoke 工作流「1.3a 设计准备」。本文件只产出设计前置结论（路线决策 / Kernel 模板选型 / API 验证 / UB 预算 / 难度评估），供 1.3c 分段生成 DESIGN.md/PLAN.md 承接。
>
> 本次范围（硬约束，来自 REQUIREMENTS §0）：**仅新增 Atlas A5（Ascend 950 / DAV_3510）平台的 RegBase kernel 实现**，功能 / 数学语义 / dtype 矩阵 / 边界 / 错误码与现有 A2/A3 完全一致；A2/A3（Ascend C 高阶 API 实现）不改动、并存。

| 项目 | 值 |
|------|----|
| 算子名 | FusedSgd（IR）/ fused_sgd（kernel 入口） |
| 仓路径 | `ops-nn_fusedsgd/optim/fused_sgd/` |
| L0 契约 | `docs/spec.yaml`（dtype/shape/boundary/tolerance 真值源） |
| 需求文档 | `docs/REQUIREMENTS.md` |
| 权威实现基线 | A2/A3：`op_kernel/fused_sgd_f32.h`、`fused_sgd_f16_bf16.h`、`fused_sgd_base.h` |

---

## 1. 路线决策（RegBase vs SIMD/MemBase）

### 1.1 目标架构与编译宏

| 维度 | 结论 | 依据 |
|------|------|------|
| 服务器 | Atlas A5 训练/推理系列 | REQUIREMENTS §2 运行环境 |
| 芯片型号 | Ascend950DT（Decode/训练）、Ascend950PR（Prefill/推理） | REQUIREMENTS §2；当前开发设备 = Ascend950PR |
| SocVersion | ASCEND950 | `npu-arch` §0 产品映射表 |
| **NpuArch** | **DAV_3510** | `npu-arch` §0 产品映射表（Atlas A5 → ASCEND950 → DAV_3510） |
| **编译宏** | **`__NPU_ARCH__=3510`**（arch35） | `npu-arch`：DAV_3510 → archXX 取前两位 = arch35 |
| 编程范式 | **RegBase**（SIMD-Regbase） | REQUIREMENTS §2；用户已明确 |
| 保留平台 | A2（Ascend910B, DAV_2201）/ A3（Ascend910_93, DAV_2201），Ascend C 高阶 API | REQUIREMENTS §0；本次不改动 |

> **禁止硬编码**：核数、UB 容量由 `PlatformAscendC` 运行时返回（DAV_3510 UB 典型 248KB，核数因 SKU 而异），编译宏用 `__NPU_ARCH__` / arch35 目录隔离，不写死数值。

### 1.2 算子类型与主计算形态

- **算子类型**：Stateful（动量 buffer 为跨调用持久状态）+ Elementwise + FusedComposite（逐元素融合 SGD 链）；spec `paradigms: [Stateful, Elementwise, FusedComposite, Broadcast]`。
- **主计算形态**：逐 tensor、逐元素向量计算（Muls / Adds / Add / Sub / Mul / Cast / Div）。**无 Cube、无 Reduce、无广播主路径**。`Broadcast` 仅来自可选标量 `grad_scale=[1]` 的标量除法（`grads / grad_scale`），实现为 `Muls(1/grad_scale)`，不物化广播缓冲。
- `grad_scale` 恒为 float32、shape=[1]，在 Init 阶段以标量 `GetValue(0)` 读入并求倒数，不进入 VF 广播。

### 1.3 路线决策结论

| 触发条件 | 判定 |
|---------|------|
| 目标架构 = DAV_3510 | ✅ 是 |
| 算子类型 = vector 类（逐元素向量） | ✅ 是（无 Cube/Reduce/广播主路径） |

- **最终路线：RegBase（全新编写 A5 kernel，落 `op_kernel/arch35/`）**。
- **选择依据**：
  1. 目标架构 DAV_3510 且为 vector 类算子，命中 Agent 路线决策规则「DAV_3510 + vector 类 → 默认 RegBase」。
  2. REQUIREMENTS / 用户已明确 A5 走 RegBase 全新 kernel。
  3. 纯逐元素向量语义与 RegBase SIMD 向量能力高度契合，不依赖 A5 的 FP8 / 矩阵 / CCU / NDDMA 特性。
- **未选择路线**：SIMD/MemBase（Ascend C 高阶 API）仅作为 A2/A3 保留实现存在，不覆盖 A5 最终路线；A5 不复用 A2/A3 kernel。

### 1.4 arch 维度条件编译分发

现有入口 `op_kernel/fused_sgd.cpp` 已按 dtype 分发（`ORIG_DTYPE_PARAMS` → BF16/FP16/FP32），本次需增加 **arch 维度**：

- **保留** A2/A3：`op_kernel/fused_sgd.cpp` + `fused_sgd_f32.h` / `fused_sgd_f16_bf16.h` / `fused_sgd_base.h`（高阶 API，语义不动）。
- **新增** A5 RegBase：`op_kernel/arch35/fused_sgd.cpp`（arch35 入口，TilingKey 路由）+ `op_kernel/arch35/fused_sgd_regbase.h`（RegBase body，Init/Process/CopyIn/Compute/CopyOut + VF）。
- **arch 隔离方式**：由构建系统按 `AddConfig("ascend950")` 编译 arch35 目录（参考 `foreach_addcmul_scalar`：A2/A3 与 arch35 入口 `.cpp` 分列 `op_kernel/` 与 `op_kernel/arch35/`，同名 kernel 入口 `fused_sgd`，构建系统按平台选择编译单元）。Host 侧 op_def 用独立 `OpAICoreConfig` 注册 A5（见 §5）。
- **Host 侧改动面**（REQUIREMENTS §0 现状梳理确认）：infershape / tiling / op_api 已 SoC 无关或已预置 DAV_3510 分支；本次 Host 实质新增仅 op_def `AddConfig("ascend950")` + `config/ascend950/fused_sgd_binary.json`。

---

## 2. Kernel 模板选型

### 2.1 范式与模板

| 项目 | 结论 |
|------|------|
| 命中 paradigm | Stateful + Elementwise + FusedComposite（+ 可选标量除法 Broadcast） |
| 范式知识归属 | `ascendc-tiling-design`（`references/elewise/patterns.md` 为逐元素基线）；RegBase 结构以 `ascendc-regbase-best-practice` 为准 |
| 所选 Kernel 模板 | **RegBase 逐元素融合链**：外层 shell（TPipe/GlobalTensor/TQue/ListTensorDesc 迭代 TensorList）→ UB CopyIn/CopyOut（DataCopyPad staging）→ VF Compute（`__VEC_SCOPE__` + RegTensor 融合链） |
| 参考模板来源 | 同仓 foreach-family RegBase 实现（见 §6 参考算子），复用 `foreach_utils/op_kernel/arch35/` 的 load/store helper 与 VF 链写法 |

> **说明**：FusedSgd 是 foreach-family 形态（DYNAMIC TensorList、逐 tensor 逐元素、scalar 参数、融合链），但相对纯 ternary 基类有差异（3 输入 TensorList + 可选标量 + 3 输出 + 条件分支链 + 链中途 GM 回写 grads/momentum）。因此**采用自定义 RegBase shell**（对齐现有 A2/A3 `Process`/`Compute` 的 tensor 迭代与分支结构），**VF 计算内层**借鉴 foreach arch35 的 `LoadOneTensorForDtypeT` / `StoreOneTensorForDtypeT` load-cast-store 写法，不直接套用 `ForeachRegbaseTernary` 统一基类。

### 2.2 TilingKey 划分基线

- **划分维度**：仅按 **dtype**（params/grads/x 同 dtype）划分，与现有 A2/A3 `ORIG_DTYPE_PARAMS` 分发一致；shape/boundary 由运行期 tiling（coreCalcMax）与逐 tensor 循环处理，不额外增 TilingKey。
- **TilingKey 基线数量 = 3**：

  | TilingKey | dtype（params/grads/x） | 计算模板 T / ScalarT | 计算策略 |
  |-----------|------------------------|----------------------|---------|
  | FP32 分支 | float32 | `<float, float>` | 全程 fp32 直接计算 |
  | FP16 分支 | float16 | `<half, float>` | load→cast fp32→fp32 计算→cast RINT 回 half |
  | BF16 分支 | bfloat16 | `<bfloat16_t, float>` | load→cast fp32→fp32 计算→cast RINT 回 bf16 |

  `grad_scale` 恒 float32，不参与 TilingKey 划分（Init 阶段标量读入）。

- **TilingKey 路由宏（重要约束）**：
  - **DESIGN.md / 生成代码一律使用模板参数 `ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL_PARAM`（编译期 `if constexpr`）**，禁用废弃宏 `TILING_KEY_IS` / `BEGIN_TILING_DATA_DEF`。
  - 同仓 foreach 参考（`foreach_addcmul_scalar/op_kernel/arch35/*.cpp`）现使用 `TILING_KEY_IS(FOREACH_TILING_KEY_*)`——**仅作结构参考，本算子不采用该废弃宏**，改用模板参数路由。
- `iteration_count` 依据：TilingKey = 3（≤3）→ **iteration_count = 1，无需穿刺**（供 §7 迭代规划与 PLAN.md 承接）。

---

## 3. API 验证记录

> 验证来源：`ascendc-regbase-best-practice`（RegBase API 白名单 / 算术与归约 / 精度指南）+ 同仓真实 RegBase 参考实现（`foreach_addcmul_scalar_regbase.h` 已编译运行）。RegBase 候选 API 已与 regbase API 白名单交叉验证。最终参数签名 / 模板默认值须在写代码时回查 CANN 9.0.0 `basic_api/reg_compute/` header。

### 3.1 VF 计算内层 API（`AscendC::Reg::*` / 别名 `AscendC::MicroAPI::*`，`__VEC_SCOPE__` 内）

| API | 用途（对应 spec composition） | DAV_3510 可用性 | 验证状态 | 来源 / 关键约束 |
|-----|------------------------------|:---:|:---:|-----------------|
| `Muls` | 标量乘：`grads*(1/grad_scale)`、`*-1`(maximize)、`*weight_decay`、`*momentum`、`*(1-dampening)`、`*lr` | ✅ | 已验证 | 白名单 Scalar reg compute；`Muls(dst,src,scalar,mask)`，mask 控制有效 lane |
| `Add` | 二元加：weight_decay 加、动量合并、nesterov 合并 | ✅ | 已验证 | 白名单 Binary reg compute；`Add(dst,s0,s1,mask)` |
| `Sub` | 二元减：`params - lr*g_final` | ✅ | 已验证 | 白名单 Binary reg compute；`Sub(dst,s0,s1,mask)` |
| `Mul` | 二元乘（如需 `momentum*x` 张量形态） | ✅ | 已验证 | 白名单 Binary reg compute；参考 `foreach_addcmul_scalar` 用 `Mul` |
| `Axpy` | 融合乘加 `y += a*x`（可选优化，替代 Muls+Add） | ✅ | 已验证 | 白名单 Binary compute（FusedMulAdd 家族）；参考实现 fp32 路径已用 `Axpy(inReg, mulReg, scalar, mask)` |
| `Cast` | fp16/bf16 ↔ fp32：入 `CAST_NONE` 升精度，出 `CAST_RINT` 降精度 | ✅ | 已验证 | 白名单 Conversion；round mode 须回查 `RoundMode`；精度指南「尽早升、尽晚降」 |
| `LoadAlign` / `Load`（经 helper `LoadOneTensorForDtypeT<T>`） | UB→RegTensor 加载并按 dtype 升 fp32 | ✅ | 已验证 | 白名单 Reg load/store；同仓 helper `foreach_utils/op_kernel/arch35` 已封装 |
| `StoreAlign` / `Store`（经 helper `StoreOneTensorForDtypeT<T>`） | RegTensor→UB 存回并按 dtype 降窄类型 | ✅ | 已验证 | 白名单 Reg load/store；同仓 helper 已封装 |
| `UpdateMask<float>` / `MaskReg` | tail 有效通道控制（VL=VRegSize/sizeof(float)） | ✅ | 已验证 | 白名单 Mask helpers；参考实现 `maskReg = UpdateMask<float>(sreg)` |
| `RegTensor<float>` / `RegTensor<T>` | 寄存器计算容器 | ✅ | 已验证 | 白名单 VF 路径 types；fp16/bf16 用 `RegTensor<float>` 中间计算 |

### 3.2 外层 shell / UB staging API（普通 kernel-side，非 VF）

| API | 用途 | DAV_3510 可用性 | 验证状态 | 来源 / 关键约束 |
|-----|------|:---:|:---:|-----------------|
| `DataCopyPad` | GM↔UB 非对齐搬运（params/grads/x 载入、params/grads/momentum 回写） | ✅ | 已验证 | 白名单 Data movement；非 32B 对齐必用，沿用 A2/A3 约定 |
| `ListTensorDesc` / `GetDataPtr` / `GetDesc` | DYNAMIC TensorList 逐 tensor 解析 shape/地址 | ✅ | 已验证 | 沿用 A2/A3 `fused_sgd_f32.h` 写法（kernel_operator_list_tensor_intf.h） |
| `TPipe` / `TQue<VECIN/VECOUT>` / `LocalTensor` | UB buffer 与 pipeline | ✅ | 已验证 | 白名单/RegBase 开发指南：RegBase 外层 shell 仍用 TPipe/TQue |
| `PipeBarrier<PIPE_V>` / `SetFlag`/`WaitFlag`（如需显式 overlap） | 同步 | ✅ | 已验证 | 白名单 Sync；简单逐元素默认 stage 顺序即可，链中途 GM 回写需 V↔MTE3 同步（对齐 A2/A3） |

### 3.3 验证结论

- 所有候选 API 均在 RegBase 白名单内且已被同仓真实 arch35 实现使用，**无待验证项、无约束冲突**。
- `grads / grad_scale` 的除法实现为 `Muls(1/gradScaleValue)`（对齐 A2/A3 `fused_sgd_f32.h`），避免 VF 内张量除法与广播。
- **精度策略**（与 A2/A3 一致，spec `accumulator_dtype: float32`）：fp16/bf16 输入 `Cast(CAST_NONE)` 升 fp32 → 全程 fp32 融合链 → `Cast(CAST_RINT)` 降回原 dtype 写回；fp32 输入全程 fp32。

---

## 4. UB 预算依据

### 4.1 硬件事实（DAV_3510）

| 参数 | 值 | 获取方式 |
|------|----|---------|
| UB 容量 | 典型 248 KB | `PlatformAscendC` 运行时返回，**禁止硬编码**（`npu-arch` §Buffer） |
| 对齐要求 | 32 字节块对齐搬运 | 沿用 A2/A3；非对齐用 `DataCopyPad` |
| VL（VF 单次 lane 数） | `platform::GetVRegSize() / sizeof(float)` | 参考 `foreach_addcmul_scalar_regbase.h`，不写死 |
| 核数 | 因 SKU 而异（`GetBlockDim()` 动态获取） | tiling 由 `PlatformAscendC` 返回，**禁止写死核数** |

### 4.2 UB 布局模型（对齐 A2/A3，供 §3.10 UB 容量验证承接）

单核单次处理 `coreCalcMax` 个元素（tiling 计算，UB 布局须与 tiling `coreCalcMax` 契约一致）：

- **FP32 分支**：inQue = params+grads+momentum 三份 `coreCalcMax * sizeof(float)`；outQue 同量。总 UB ≈ `coreCalcMax * sizeof(float) * 3 * BUFFER_NUM * 2`（in+out）。
- **FP16/BF16 分支**：inQue = 原始窄类型三份 + fp32 三份（`coreCalcMax*(sizeof(T)+sizeof(float))*3`）；outQue = fp32 三份（`coreCalcMax*sizeof(float)*3`）。窄类型区与 fp32 区偏移布局对齐 A2/A3 `fused_sgd_f16_bf16.h`。
- **约束**：`coreCalcMax` 由 tiling 依可用 UB（`PlatformAscendC` 返回）反算，保证 `总 UB 使用 ≤ 可用 UB`；DESIGN.md §3.10 须逐项列表核算并显式给出 ≤ 可用 UB 的结论。
- Double Buffer（`BUFFER_NUM=2`）：沿用 A2/A3，覆盖 MTE2/V/MTE3 流水。

### 4.3 性能优化基线（供 §4 性能优化承接）

- **禁止写死核数**：用 `GetBlockDim()` / tiling `usedCoreNum` 动态获取；按 tensor 数 `tensorsPerCore` 多核切分（逐 tensor 独立，无跨核归约，满足 spec `determinism.partition_constraint`）。
- **内存层次**：GM ↔ UB（DataCopyPad）↔ RegTensor（VF load/store）三级；中间值尽量留寄存器，减少 GM 往返。
- **流水线**：Double Buffer + 事件同步（V↔MTE2↔MTE3）；链中途 grads/momentum GM 回写点需 `V_MTE3` / `MTE3_V` 同步（对齐 A2/A3）。
- **性能目标**：REQUIREMENTS §7 明确「无强制性能指标」，验收为可选（对标 A2/A3 同规模）。

---

## 5. Host 侧 op_def 注册基线（A5 新增）

参考 `foreach_addcmul_scalar_def.cpp` 的双 config 并存写法：

```
OpAICoreConfig membaseCfg;   // A2/A3 保留
this->AICore().AddConfig("ascend910b", membaseCfg);
this->AICore().AddConfig("ascend910_93", membaseCfg);

OpAICoreConfig regbaseCfg;   // A5 新增（RegBase）
... // dtype/format 与 A2/A3 一致（FLOAT/FLOAT16/BF16，grad_scale=FLOAT）
this->AICore().AddConfig("ascend950", regbaseCfg);
```

- 现有 `fused_sgd_def.cpp` 仅 `AddConfig("ascend910b")` + `AddConfig("ascend910_93")`（无独立 config 对象），本次新增 `AddConfig("ascend950")`。
- dtype/format 矩阵与 A2/A3 完全一致，不新增/删除输入输出与属性。
- 另需新增 `op_host/config/ascend950/fused_sgd_binary.json`（A5 binary config，参考 `config/ascend910b/`）。

---

## 6. 参考算子（真实 RegBase，含证据）

| 项目 | 结论 |
|------|------|
| **首选参考算子** | **`foreach_addcmul_scalar`** |
| 代码路径 | `ops-nn_fusedsgd/foreach/foreach_addcmul_scalar/` |
| RegBase 证据 | `op_kernel/arch35/foreach_addcmul_scalar_regbase.h`（`__VEC_SCOPE__`、`RegTensor`、`MaskReg`、`AscendC::MicroAPI::*`）+ `op_kernel/arch35/foreach_addcmul_scalar.cpp`（arch35 入口 dtype 路由）+ `op_host/config/ascend950/`（A5 config） |
| 为何契合 | foreach-family + 多输入 TensorList（3 张量）+ scalar 参数 + 融合乘加链 + A2/A3 与 A5 RegBase 并存 + fp16/bf16→fp32→cast 精度策略，与 FusedSgd 结构高度同构 |
| 可重点阅读 | ① arch35 入口 dtype 路由（`<half,DTYPE_SCALAR>`/`<float,float>`/`<bfloat16_t,float>`）；② VF 融合链（`Mul`/`Axpy`/`Muls`/`Add` + `LoadOneTensorForDtypeT`/`StoreOneTensorForDtypeT`）；③ op_def 双 config 并存；④ scalar 以 `GetValue(0)` 读入并按 dtype 选择 fp32 计算 |
| 复用边界 | 借鉴其 VF 写法、load/store helper、op_def config 模式；**不直接复用 `ForeachRegbaseTernary` 基类**（FusedSgd 为 3 输入+可选标量+3 输出+条件分支+链中途 GM 回写，需自定义 shell 对齐 A2/A3 分支结构） |
| 辅助参考 | `foreach_utils/op_kernel/arch35/foreach_regbase_ternary.h`（CopyIn/Compute/CopyOut/Process 框架与 tail 切分范式）；同仓 `foreach/foreach_add_scalar`、`foreach_addcdiv_list` 等 arch35 RegBase 实现 |

---

## 7. 难度评估

| 维度 | 评估 |
|------|------|
| **级别** | **Level 2 ~ Level 3**（多输入逐元素融合链 + 有状态多输出 + 条件分支 + 链中途 GM 回写；非纯单输入单输出，但无归约/无 Cube/无广播主路径） |
| 依据 | 参照难度评估表：多输入逐元素/归约类为 Level 2；本算子额外含 stateful 多输出、7 属性条件分支、grads/momentum 中途回写，复杂度介于 Level 2~3。功能一致性由「逐项对照 A2/A3 + spec 机器化锁定 + 精度 Threshold 验收」三重保障 |
| 主要风险 | ① VF 侧 API 精确签名与 mask/round mode 需写码时回查 SDK header；② UB 布局须与 tiling `coreCalcMax` 契约一致；③ fp16/bf16 `CAST_RINT` 舍入须匹配 A2/A3 精度基线；④ 条件分支（gradScale/maximize/weightDecay/useMomentum/isFirstStep/nesterov）须与 A2/A3 逐一对齐，尤其 nesterov 在动量写回 GM 之后再算 `g_final` |
| 开发周期 | 约 3~5 天（核心工作集中于 op_kernel/arch35 RegBase 实现；Host 侧改动面小） |

---

## 附：spec.yaml 关键契约锚点（供分段生成核对）

- dtype：params/grads/x 同 dtype ∈ {float32, float16, bfloat16}；grad_scale 恒 float32、shape=[1]。`accumulator_dtype: float32`。
- 数学公式（fp32 语义，dtype cast 由实现负责）：`g_scaled=grads/grad_scale` → maximize 取负 → `+weight_decay*params` → 动量更新（首步/非首步）→ nesterov 合并 → `params-=lr*g_final` → `grads=g_scaled`（缩放生效时回写）→ `y=v_next`。
- 边界：空 TensorList no-op；单 tensor 元素数 0 跳过（continue）；null 必填输入报错；dtype 不支持报错；shape 不一致报错；属性越界（lr/momentum/weight_decay<0、grad_scale=0）报错。
- tolerance（MERE/MARE Threshold）：fp32=2^-13、fp16=2^-10、bf16=2^-7。
- determinism：逐元素、按 tensor 独立切分，无跨核归约，bitwise 可复现。
