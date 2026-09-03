# 1-D Split-M / Local-W 开发与验证计划

## 1. 需求概述

基于 `/home/hexinhui/ops-nn` 的 `1d_splitM@f5de30d9b`，固化并验收以下能力：

1. 严格 1-D 长 W 场景通过 local-W A1 窗口退出运行时 HKWK（机制 M1）；
2. group=1 BF16 支持 bias 存在或为空，local-W 准入不再固定 `Kw=4 && strideW=2`（M1 扩展）；
3. balanced-M 使用一次输入相关的闭式 `qTarget`，不遍历 q（机制 M2）；
4. depthwise HKWK 兜底的 dynamic-W 重写保持可用（机制 M3）；
5. API tiling、small-shape、knowledge-bank 三条路径均安全回退。

详细规格、公式、伪代码与已验证算例见同目录 `DESIGN.md`（章节引用均指向该文档）。

## 2. 实施项与状态

| 阶段 | 工作项 | 代码入口 | 状态 | 完成检查 |
|---|---|---|---|---|
| Host-1 | local-W 能力门、联合 L0/L1/core 重算、失败恢复 | `IsJointLocalWSplitCapable` / `TryJointLocalWSplit` | 已在分支实现 | 对照 DESIGN 4.1、4.2 逐项检视 |
| Host-2 | group=1 BF16 bias 可选、去除固定 Kw/stride 条件 | 同上（`isGroupOneBf16BiasOptional` 分支） | 已在分支实现 | bias on/off 与多组 Kw/stride 白盒用例 |
| Host-3 | balanced-M 单次闭式 q | `SelectBalancedMSplit` | 已在分支实现 | 纯函数边界、lowerBound、输入相关性单测（DESIGN 5.3） |
| Host-4 | API / small-shape / knowledge-bank 接线与原子恢复 | `DoLibApiTiling` / `GetTilingFromRepo` / `Reset` | 已在分支实现 | key/payload 原子恢复与对象复用测试 |
| Kernel-1 | local-W context 字段与 A1 容量 | `conv3d_bp_impl_base.h` / `CalcMatrixByteSize` | 已在分支实现 | Host/Kernel 容量公式一致性检查（DESIGN 4.2.3 / 4.3.4） |
| Kernel-2 | first/middle/tail 局部窗口与 GM 起点 | `UpdateLocalWLoadInfo` / `conv_bp_sub_func_load_gm_to_l1a.h` | 已在分支实现 | DN2NZ/ND2NZ 边界测试与 memory check（DESIGN 4.3.2 算例） |
| Kernel-3 | no-HKWK 完整 K 计算与 bias 单次应用 | `conv3d_dx_rowc_block.h` / `Compute` 路由 | 已在分支实现 | bias on/off 精度与输出所有权检查 |
| Key | 两个公开 entry 的 local-W key 注册 | `*_arch35_tiling_key.h`（两个算子） | 已在分支实现 | 编译产物包含两种 B2 组合 |
| Test | 新准入、闭式 q、fallback 与泛化用例 | - | **待补** | 第 3 章用例矩阵全部完成 |

## 3. 测试计划

### 3.1 Host 单元测试

- `SelectBalancedMSplit`：W/P/C 变化、`qLimit` 边界、严格改善、lowerBound、零值与溢出；直接复用 DESIGN 5.3 算例表作为确定性样例。
- `IsJointLocalWSplitCapable`：group=1 BF16 bias on/off、多组合法 Kw/stride、固定条件反例移除。
- 负向准入：维度、格式、dtype、padding、Keff、stride、互斥优化状态（DESIGN 9.2 单因子矩阵）。
- payload：local-W key、`singleCoreM`、baseM/N/K、stepK、L1 占用、blockDim。
- bank：local-W 成功、失败恢复、balanced/dynamic 同 key 重写、跨 case `Reset()`。

### 3.2 Kernel 定向测试

- first/middle/tail M task 与 basic-M 尾块；
- 左右 padding 0 / 非零 / `Keff-1`；
- 多组 `(Kw,strideW)`，包括但不限于 `(4,2)`；
- bias on/off、DN2NZ/ND2NZ；
- 输出覆盖、完整 Kw reduction、单写者、GM/L1 memory check。

### 3.3 端到端测试

- 现有 48 条 Conv3DTransposeV2 冻结用例全量复放；
- 5 条已触发 group=1+bias case 增加同 shape no-bias 对偶用例；
- 至少 3 条非 `Kw=4/strideW=2` 的 group=1 BF16 正例；
- depthwise/no-bias、balanced-M、group-enlarge 与 fallback 回归；
- 如声明 Conv3DBackpropInputV2 为交付范围，补充对应 local-W key 的 DX 功能用例。

### 3.4 性能测试（A/B）

- baseline/candidate 同设备、同 CSV、同预生成输入/Golden、同一 Kernel 模式串行采集；
- 每侧完整预跑后正式计时，按 testcase_name 配对；
- 报告逐 case speedup、总耗时比、几何平均、最差回退、key 与 blockDim；
- 单独对比闭式 q 与旧搜索 q 的完整 tiling payload，确认无非预期分 M 变化。

## 4. 阶段门禁

### Gate A：静态一致性

- Host 与 Kernel 对 `Keff`、`localL1W`、A1 bytes 的公式一致；
- 两个 tiling-key 文件的 local-W 组合一致；
- 不支持规格不能产生 `loadB1Condition=5`；
- branch diff 中不存在 case ID、完整 shape 或固定 q 白名单。

### Gate B：功能与安全

- 新增正例全部达到项目既有精度标准；
- 原 48 条相对同身份 baseline 无新增 precision/runtime/memory/binary-match 失败；
- local-W、balanced-M 与 bank fallback 的 key/payload 符合设计；
- memory check 全部通过。

### Gate C：性能

- 目标 local-W case 保持预期显著收益；
- no-bias 与非 4/2 泛化正例无异常回退；
- 全量报告披露所有回退 case，最差回退满足项目接纳阈值。

### Gate D：交付

- 记录源码 commit、Host `.so`、Kernel `.o/.json`、CSV、Golden 的 SHA256；
- 文档中的支持规格与最终代码一致；
- 测试代码与测试结果随变更一并归档。

## 5. 完成定义

以下条件全部满足后需求完成：

1. DESIGN 声明的所有正向规格均有至少一个功能用例，所有准入边界均有反例；
2. group=1 BF16 的 bias on/off 与非 `Kw=4/strideW=2` 用例均实际选择 local-W key；
3. balanced-M 的 q 被证明随输入变化，且 Host 只评估一个候选；
4. local-W first/middle/tail 与 basic-M 尾块的精度、覆盖与 memory check 全部通过；
5. bank 与非 bank 失败均能恢复原 key/payload；
6. 完整功能、性能与二进制身份报告可复现。

> 本计划仅描述后续实施与验收；本文档生成过程未执行编译、功能测试或上板性能测试。
