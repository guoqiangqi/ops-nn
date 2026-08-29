# SigmoidFocalLossGrad 共性问题排查报告

## 结论

本次无 ACLNN 迁移修复和功能验证已完成，但共性准入尚不能判定为全通过。

- 无 ACLNN 交付：通过。目标目录没有 `op_api`、ACLNN 实现、ACLNN 示例或 ACLNN 文档；最终构建明确跳过 ACLNN 源码，安装包没有该算子的 ACLNN 声明或导出符号。
- Kernel 功能：通过。本地 NPU 与 canonical Golden 的全量诊断覆盖 544/544 精度和越界检查通过；36 条 L0 用例经真实 Torch provider `cross_check` 36/36 精度、provider 和越界检查通过；`target=2` 按 Kernel 数值语义单独验证 1/1 通过。
- GEIR 正向：静态 3/3、未知维动态 Shape 2/2 通过。
- GEIR 反向：14 例中 8 例有效拦截，6 例 `alpha/gamma` NaN/Inf 未被预期的 Tiling 有限值检查拦截。
- 共性门禁：原型重复、Infer 重复、未知 Rank 证据缺失、有限属性值拦截失效仍需整改。

## 迁移与测试口径

### ACLNN 清理

- 目标 CMake 仅保留 `ACLNNTYPE aclnn_exclude`，用途是禁止构建系统生成 ACLNN，不是接口实现。
- Kernel 入口不再读取 ACLNN user workspace，Tiling workspace 仅保留平台库所需空间。
- 历史非连续 TensorView 用例属于 ACLNN 自动连续化行为，Kernel CSV/GEIR 不表达该 API 行为，未伪造等价用例。

### 用例转换

| 历史用例 | 转换结果 | 结果 |
|---|---|---|
| L0/L1 正向与边界用例 | 544 个 Kernel 直调用例 | 544/544 PASS |
| `target=2` API 拒绝用例 | 1 个 Kernel 数值语义用例 | 1/1 PASS；图原型没有 Device 标签值拒绝契约 |
| 静态/动态图正向 | 3 个静态 GEIR、2 个未知维 GEIR | 3/3、2/2 PASS |
| dtype/rank/format/shape/reduction/缺必选输入 | 8 个 GEIR 反向用例 | 8/8 有效拦截 |
| `alpha/gamma` NaN/Inf | 6 个 GEIR 反向用例 | 0/6 拦截，确认缺陷 |
| 输出 dtype mismatch | 改为 GEIR 输出 dtype 推导验证 | `static_f16_weighted` 通过，输出跟随 `pred` |

## Golden 与精度

- 唯一计算口径：用户指定的 `sigmoid_focal_loss_grad_golden.py`（源目录名包含历史拼写）。
- 源 Golden SHA256：`c10e2a95a87e50702f73091e3f6c57d9919496975c839e6fb978907c35faf35b`。
- 目标 TestSpec：`tests/assets/golden.py`，结构参考 `LongTailInfo/Sinh/golden文件/sinh.py`，仅注册 Kernel/GEIR 共用的 raw `sigmoid_focal_loss_grad`，不注册 ACLNN 或其他 API 通路。
- 适配器按源脚本的运算顺序实现，与 canonical Golden 108/108 逐 bit 一致，最大绝对差为 0。
- Torch 小算子组合注册为 `third_party`，float16/float32 均使用 L0 `cross_check`。TTK 启动本机 xpu-server CPU Torch provider，36 条 L0 Kernel 用例真实三方比对 36/36 PASS。

## 共性扫描结果

| 编号 | 检查项 | 状态 | 证据与结论 |
|---|---|---|---|
| 1 | 原型唯一性 | FAIL | canndev `ops_proto_legacy.h` 与目标 `op_graph/sigmoid_focal_loss_grad_proto.h` 各有一份 `REG_OP`。 |
| 2 | 重复原型一致性 | PASS | 两处输入、输出、属性定义归一化后一致。 |
| 3 | Ascend 950 TBE ini | PASS | 未发现 SigmoidFocalLossGrad 的 950 TBE ini section。 |
| 4 | Golden | PASS（人工定版） | 已按用户指定文件冻结计算顺序与 SHA；canonical 对齐 108/108 bitwise，L0 真实三方 `cross_check` 36/36 PASS；扫描器静态项本身只给 REVIEW。 |
| 5 | GEIR | PARTIAL | 静态 3/3、`-1` 未知维 2/2 通过；OpDef 明确 `DynamicRankSupportFlag(false)`，没有 `[-2]` 未知 Rank 门禁证据。 |
| 6 | canndev 旧 Tiling | WARN | canndev 仍有 `REGISTER_OP_TILING_V3_CUSTOM(SigmoidFocalLossGrad, ...)`。 |
| 7 | def 驱动 dtype | PASS（人工复核） | Host 根据 pred/dout/weight dtype 计算 0～11 的 mode/TilingKey，Kernel `ModeTraits<MODE>` 据此实例化 dtype。 |
| 8 | InferShape/InferDataType | FAIL | canndev runtime 已注册 InferShape，目标 graph infer 又注册 V1/V2 InferShape；目标同一文件提供了 canndev 未见的 InferDataType，需拆分职责而非整文件删除。 |
| 9 | dtype/Cast 异常 | PARTIAL | target int64 已被 GEIR 拒绝、544 个允许组合全绿；缺少强制 Cast→算子 E2E 证据。 |
| 10 | 格式异常 | PASS（定向探针） | NCHW 输入被 GEIR 拒绝，OpDef 与 Tiling 都限定 ND。 |
| 11 | 9D Tensor | UNKNOWN | rank3 已被 canndev verifier 拒绝，但没有单独的 9D 实跑证据。 |
| 12 | 属性值域 | FAIL | 非法 reduction 被拦截；`alpha/gamma` 的 6 个 NaN/Inf 用例到达执行/比对，未触发源码中的 `std::isfinite` 拒绝。 |
| 13 | Shape/维度异常 | PARTIAL | rank、shape mismatch、缺必选输入均被拒绝；尚无标准化的零维/负维/超大维 controls 证据。 |
| 14 | 属性可选性 | PASS | alpha/gamma/reduction 在 canndev 原型、目标原型和 OpDef 中均为可选且默认值一致。 |

## 确认问题

1. 原型重复：目标仓重复交付 canndev 已有的 `REG_OP`。
2. InferShape 重复：canndev runtime 已提供 InferShape，目标 graph infer 又注册 V1/V2 InferShape；InferDataType 仍有实际补充作用，整改时需保留 dtype 推导。
3. 有限值校验失效：Tiling 源码对 `alpha/gamma` 使用 `std::isfinite`，但 Ascend 950 GEIR 实跑的 6 个 NaN/Inf 场景没有被拦截。
4. 完整动态 Rank 未准入：仅验证了固定 Rank 下的未知维，未支持或验证 `[-2]`。
5. canndev 旧 Tiling 注册仍存在，需在正式转测前明确新旧注册的归属和清理顺序。

## 证据索引

- Kernel 全量结果：`/home/ylj/cann/skills_opencann/plugins-official/ops-registry-invoke-glacier/operators/SigmoidFocalLossGrad_package/transfer_evidence/20260828_kernel_geir_l0/results/kernel_full_l0_final.csv`
- Kernel `target=2`：`/home/ylj/cann/skills_opencann/plugins-official/ops-registry-invoke-glacier/operators/SigmoidFocalLossGrad_package/transfer_evidence/20260828_kernel_geir_l0/results/kernel_target_value_final.csv`
- GEIR 静态：`/home/ylj/cann/skills_opencann/plugins-official/ops-registry-invoke-glacier/operators/SigmoidFocalLossGrad_package/transfer_evidence/20260828_kernel_geir_l0/results/geir_positive_static_target_final.csv`
- GEIR 动态：`/home/ylj/cann/skills_opencann/plugins-official/ops-registry-invoke-glacier/operators/SigmoidFocalLossGrad_package/transfer_evidence/20260828_kernel_geir_l0/results/geir_positive_dynamic_target_final.csv`
- GEIR 反向原始结果：`/home/ylj/cann/skills_opencann/plugins-official/ops-registry-invoke-glacier/operators/SigmoidFocalLossGrad_package/transfer_evidence/20260828_kernel_geir_l0/results/geir_negative_contract14_final.csv`
- GEIR 反向裁决：`/home/ylj/cann/skills_opencann/plugins-official/ops-registry-invoke-glacier/operators/SigmoidFocalLossGrad_package/transfer_evidence/20260828_kernel_geir_l0/results/geir_negative_contract14_verdict_final.csv`
- 最终包 SHA：`/home/ylj/cann/skills_opencann/plugins-official/ops-registry-invoke-glacier/operators/SigmoidFocalLossGrad_package/transfer_evidence/20260828_kernel_geir_l0/logs/package_current.sha256`
- 源码/安装包同源 SHA：`/home/ylj/cann/skills_opencann/plugins-official/ops-registry-invoke-glacier/operators/SigmoidFocalLossGrad_package/transfer_evidence/20260828_kernel_geir_l0/logs/source_provenance_final.sha256`
- 本轮 L0 三方结果：`/home/ylj/cann/skills_opencann/plugins-official/ops-registry-invoke-glacier/operators/SigmoidFocalLossGrad_package/transfer_evidence/20260829_sinh_style_l0/results/kernel_cross_check_l0.csv`
- 本轮 Golden、用例与结果归档：`/home/ylj/cann/skills_opencann/plugins-official/ops-registry-invoke-glacier/operator-artifacts/SigmoidFocalLossGrad`

性能、标准化未知 Rank、Cast E2E、9D 和完整异常 controls 未在本次修复范围形成通过证据，不能由功能精度结果外推为 PASS。
