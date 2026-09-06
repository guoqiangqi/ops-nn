# 设计决策：is_target 双 dtype（GE=int32 / aclnn=跟随 self）

> 本文固化 MultilabelMarginLoss 移植 arch35 时，关于 `is_target` 输出类型的调查证据与最终决策。
> 结论：**GE 图路径保持 int32（对齐 A2 IR），aclnn 路径跟随 self（FLOAT/FLOAT16/BFLOAT16）**，对齐 torch
> 契约 `is_target==self`；kernel 按 self dtype 直接产出，从源头消除 `int32→float` Cast 依赖。
>
> ⚠️ 修订记录：早期曾误定为"aclnn 恒 fp32、只加 fp32"，但那违反 torch 的 `is_target==self`（fp16/bf16 self
> 会被拒、把 A2 对应 UT/ST 挂掉），且只堵了 int32→fp32 一个 cast、fp16/bf16 仍需 cast。最终改为
> **aclnn 跟随 self、扩展 fp16/bf16，kernel 直接产 self dtype、全程零 cast**。

## 1. 问题：aclnn 端到端在开发机崩 561103

- 现象：`aclnnMultilabelMarginLossGetWorkspaceSize` 返回 `561103`（`ACLNN_ERR_INNER_NULLPTR`）。
- 错误链：`561108 ParseDynamicKernelConfig fail`（OpName=`CastAiCore`）→ `Cast ADD_TO_LAUNCHER_LIST_AICORE failed` → aclnn `cast isTarget failed!`。
- 触发点：aclnn 末尾 `castIsTarget = l0op::Cast(outIsTarget /*int32*/, out->dtype /*float*/)`，即 kernel 输出 int32 is_target，aclnn 为对齐 torch 把它 Cast 成 float。

## 2. 根因（实测隔离，非我们算子的 bug）

- **本开发机 CANN 缺 base `Cast` 的 ascend950 kernel**：`cast.json` 全部 12 个搜索路径皆无（vendor + built-in 各子目录含 `ops_legacy`）。
- 隔离实验：
  - 最小 `aclnnCast` 五个 dtype 对（fp32↔fp16、bf16→fp32、fp32↔int32）**全部 561103**；
  - 最小 `aclnnCosh`（`cosh.json` 在 950 built-in）**PASS**。
  - → 环境与测试姿势均正确，**是 Cast 这个 base 算子在本机 950 单独缺 kernel**（Cast 源码 `ops_legacy/dynamic/cast.py` 在，但没编成 cast.json）。
- 结论：**非 aclnn 实现 bug、非架构缺陷（950 op-info 声明支持 int32→float32）、非 def/config 问题**。

## 3. is_target 应该是什么类型（证据链）

| 视角 | 类型 | 依据 |
|---|---|---|
| 纯语义/算法 | **bool** | `is_target[n][j] = (类 j 在 target[n] 有效标签里 ? 1 : 0)`，只由 target 决定，与 self（分数 x）**无关** |
| A2 GE proto | **int32** | `nn_norm_ops.h`：`.OUTPUT(is_target, TensorType({DT_INT32}))`，注释 "same element type as input target"；老 TBE kernel `is_target_gm` 用 `dtype_target` |
| torch / aclnn | **float** | 无独立反向算子——`multilabel_margin_loss_backward` 是 **composite**，is_target 当 float 掩码与梯度相乘；torch is_target 同 self dtype |
| 其他 A5 算子 aclnn | 不做 int↔float 跨域 cast | survey：casts 均为同域（fp16↔fp32 升精度、int64↔int32 索引归一）；**multilabel 的 int32→float 是孤例** |

- 判断：**语义是 bool**；int32（绑 target）与 float（绑 backward 消费）都是表示妥协。A2 选 int32、torch 选 float，各优化一端。

## 4. 决策：GE 保 int32，aclnn 跟随 self（扩展 fp32/fp16/bf16）

- **GE 保 int32**：GE IR proto 契约（`nn_norm_ops.h`）、图下游按 int32 对接——保持 A2 IR 零风险。
- **aclnn 跟随 self**：aclnn 是 torch-facing 接口，torch_npu eager 直接派发，**必须服从 torch 契约 `is_target==self`**（fp16 self→fp16 is_target）。故扩展 fp32/fp16/bf16 三种，kernel 按 self dtype 直接产出。
- **为何不"只加 fp32"（曾误定，已纠正）**：只加 fp32 只堵 int32→fp32 一个 cast；fp16/bf16 self 下 is_target 仍要 int32/fp32→fp16 的 cast（**同样撞开发机缺 Cast/950 的坑**），且恒 fp32 违反 `is_target==self`、把 A2 对应的 fp16/bf16 UT/ST 挂掉。**kernel 直接产 self dtype → 全程零 cast**，才是根治。

## 5. 改动与验证

改动：① def is_target `{int32×3, FLOAT/FLOAT16/BF16}`（GE 三组 int32，aclnn 三组跟随 x）；② kernel 入口 `DTYPE_IS_TARGET` 模板参；③ `impl.h` 类模板 `<T, IsTgtT>` 全模板化 is_target（int32/fp16/bf16/fp32 直接产出）；④ l0 `AllocTensor(is_target, self->GetDataType())` + aclnn 校验 `isTarget==self`、删 `castIsTarget`；⑤ aclnn **移除 bf16→fp32 预 cast**（使 self=bf16 时 (x,is_target) combo 走 `(bf16,bf16)`，kernel 直收 bf16 出 bf16，内部仍 fp32 累加）。

验证（2026-07-20 follow-self 重验）：
- ✅ **opapi UT 19/19 PASS**：`build.sh -u --opapi --ops=multilabel_margin_loss`，含 case_006(fp16 self→fp16 isTarget)、case_014(bf16→bf16) SUCCESS、case_019(int32 isTarget)正确被拒。**原测试未改自绿**。
- ✅ **kernel 6 combo 编译 PASS**：`build.sh --opkernel --soc=ascend950`，出 6 个 .o（GE int32×3 + aclnn fp32/fp16/bf16 各1），产物 dtype 含 bfloat16/float16/float32/int32，无 error。
- ⚠️ **真机 aclnn/TTK e2e（fp16/bf16 is_target 值 + bf16 直收路径）待你侧 CI/真机复验**；kernel 直收 bf16 x 出 bf16 此前 TTK 7/7 已验。

## 附：给 canndev 的上游建议（超出本次移植范围）

is_target 语义是 bool、torch 消费端是 float composite backward——GE/图世界用 int32、torch/aclnn 世界用跟随 self 的 float，是两框架各自的落地约定。**base 层宜统一约定、消除 int32↔float 桥接**。本次移植不擅改 A2 GE 契约，仅在 aclnn 侧对齐 torch 的 `is_target==self` 并扩展 fp16/bf16。
