# UniqueConsecutive Golden/ACLNN/E2E 通路补齐 — 开发日志

- **任务来源**: GitCode issue-177（[Golden][ops-nn/index] 为 UniqueConsecutive 补齐 ACLNN/E2E 通路与第三方参考）
- **承接关系**: #175（UniqueConsecutive 验证报告）的 3 条 P2 Golden 项（GOLDEN.01/05/13）；复用 #95/!11148、#104/!12141 已交付能力，不重写
- **算子**: `unique_consecutive`（index 目录）
- **修改对象**: `tests/assets/golden.py`、入口适配（`__spec__`/third_party）、动态输出验证用例（Kernel/ACLNN/E2E CSV）
- **开发分支**: ops-nn 仓 `agent/issue-177`
- **工作流**: ops-registry-invoke（autonomy_level=0，全手动确认）；本任务为测试资产整改（非算子功能开发），阶段按需求分析→方案设计→测试设计→编码→验证执行适配
- **环境**: torch 2.7.1+cpu / torch_npu 2.7.1.post6 / numpy 1.26.4 / Ascend950PR×1 / ops-test-kit Rev 202675b / 无 CUDA GPU

## 当前开发状态

| 阶段 | 任务 | 状态 | 完成时间 |
|------|------|------|----------|
| 1.1 | 开发准备 | ✅ | 2026-10-29 |
| 1.2 | 需求分析 | ✅ | 2026-10-29 |
| CP1 | 需求确认 | ✅ | 2026-10-29 |
| 1.3 | 方案设计 | ✅ | 2026-10-29 |
| 1.4 | 测试设计 | ✅ | 2026-10-29 |
| CP2 | 设计+测试设计确认 | ✅ | 2026-10-29 |
| 2 | 编码实现 | ✅ | 2026-10-29 |
| 3 | 验证执行 | ✅ | 2026-10-29 |

## 交付物清单

| 文件 | 状态 |
|------|------|
| tests/assets/golden.py（三类 TestSpec + 共享 Torch 核心 + third_party + ±0 归一化 pre_compare） | ✅ |
| tests/st/arch35/ttk_aclnn_unique_consecutive_st.csv（33 用例） | ✅ |
| tests/st/arch35/ttk_torch_eager_unique_consecutive.csv（26 用例） | ✅ |
| docs/REQUIREMENTS.md / DESIGN.md / TEST.md | ✅ |
| docs/VERIFICATION_REPORT.md（编号映射+分类记录+验收对照） | ✅ |
| docs/verification/（V1–V9 证据 log 与复现脚本） | ✅ |

## 验证结论（详见 VERIFICATION_REPORT.md）

- **V1** CPU 数学：110/110（手算样例 + torch 官方独立对照 13 dtype×4 开关）
- **V2** Loader：三 key×四属性 12/12 命中；老式 `__golden__` 保留
- **V3** CSV 校验：ACLNN 33/33、E2E 26/26 valid
- **V4** ACLNN golden 生成自检（--no-prof）：全量无异常
- **V5** Kernel NPU 回归：抽样 12/12 PASS（动态 shape 值判定正常，旧框架限制未复现）
- **V6** ACLNN NPU：33/33 PASS（AiCore 域 + AICPU 属性/dtype 域全过；±0 段首经 pre_compare IEEE 同值归一化）
- **V7** E2E NPU：18 PASS + 8 FAIL——8 FAIL 为 torch_npu 2.7.1.post6 binding 位置传参裁剪缺陷（复现并归因，CSV remark 标注，如实暴露不绕过；真实 inverse/counts 由全开用例与 ACLNN 通路覆盖）
- **V8** third_party CPU 直调：72/72；GPU 待验证（无设备）
- **V9** 比较器自检：扰动 values/counts/交换输出均 FAIL（counts 实际进比较）；None 槽位为合同内 SUPPRESSED

## 关键实测发现（分类）

1. **执行器/binding 缺陷（仍需整改，已如实暴露）**：TTK e2e 按 aten schema 位置传参 + torch_npu 2.7.1.post6 位置路径裁剪错位 → 双输出组合返回 (values, {0}哑元)，真实 inverse/counts 丢失；关键字传参正常。E2E 8 用例按 ATen 语义 golden 如实 FAIL。
2. **接口合同（源码+运行时双确认）**：ACLNN 公开层 inverse/counts dtype 恒 INT64（CheckDtypeValid1In1OutMatch 拒绝 int32，errno 161002）；out_idx INT32 仅为 Kernel/GEIR 层属性 → int32 ACLNN 用例移除归档。
3. **旧框架限制未复现**：golden.py 原 NOTE 的 shape-unknown 比较失败在 Rev 202675b 已由 `_generate_golden` 的 tolerance 重解析修复；实测 Kernel 全 CSV 值判定正常。

## 开发记录

- 2026-10-29 1.1 开发准备：确认 ops-nn 仓位于 `agent/issue-177` 分支；环境为 Ascend950PR（npu-smi 25.7.rc1.10）、torch 2.7.1+cpu、torch_npu 2.7.1.post6、无 CUDA GPU；ttk（ops-test-kit）CLI 可用。
- 2026-10-29 1.2 需求分析：完成三类入口参考域核对（Kernel def.cpp/tiling、ACLNN aclnn_unique_consecutive.{h,cpp} + l0op unique_consecutive.cpp、E2E op-plugin UniqueConsecutiveKernelNpuOpApi.cpp），产出 REQUIREMENTS.md。
- 2026-10-29 1.3 方案设计：完成 TTK 机制调研（TestSpec 优先级/ACLNN ParamPlan/E2E 三级 golden 回退/comparator None→SUPPRESSED/动态输出 aclGetViewShape resize/Kernel shape-unknown standards 重解析），产出 DESIGN.md。关键决策：ACLNN 关闭开关槽位 golden=None（SUPPRESSED），Kernel (1,) 占位合同保留；tolerance 全 binary_equal；third_party 经 remote XPU（本机无 endpoint，CPU 直调验证+GPU 待验证）。
- 2026-10-29 1.4 测试设计：产出 TEST.md——ACLNN 用例 A（AiCore 域 25 条）/B（AICPU 属性 6 条）/C（AICPU dtype 4 条）组，E2E 用例 D（dtype×开关 22 条）/E（dim 4 条）组，验证步骤 V1-V9。
- 2026-10-29 2 编码实现：重构 golden.py（`__spec__` 三 key + 共享 Torch 核心 `_reference_consecutive` + `_grouped_starts_t` cumsum 迁移 + 三 Competitor + 模式化 customize_inputs + ±0 IEEE 同值 pre_compare）；新增 ACLNN/E2E CSV。编码中实测修正：①ACLNN/E2E customize_inputs 按 ParamPlan 位置签名绑定；②ACLNN 层 inverse/counts 恒 INT64（int32 用例移除归档）；③±0 段首差异（f16/bf16/f32 NaN 模式用例）经 pre_compare 归一化；④E2E golden 保持 ATen 可变结构（binding 位置路径缺陷如实暴露）。
- 2026-10-29 3 验证执行：V1–V9 全部完成并留证据；产出 VERIFICATION_REPORT.md（GOLDEN.01/05/13 编号映射、三类入口执行证据、分类记录：已修/仍需整改/契约确认/待验证）。
