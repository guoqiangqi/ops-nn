# UniqueConsecutive Golden/ACLNN/E2E 通路补齐 — 开发日志

- **任务来源**: GitCode issue-177（[Golden][ops-nn/index] 为 UniqueConsecutive 补齐 ACLNN/E2E 通路与第三方参考）
- **承接关系**: #175（UniqueConsecutive 验证报告）的 3 条 P2 Golden 项（GOLDEN.01/05/13）；复用 #95/!11148、#104/!12141 已交付能力，不重写
- **算子**: `unique_consecutive`（index 目录）
- **修改对象**: `tests/assets/golden.py`、入口适配（`__spec__`/third_party）、动态输出验证用例（Kernel/ACLNN/E2E CSV）
- **开发分支**: ops-nn 仓 `agent/issue-177`
- **工作流**: ops-registry-invoke（autonomy_level=0，全手动确认）；本任务为测试资产整改（非算子功能开发），阶段按需求分析→方案设计→测试设计→编码→验证执行适配
- **环境**: torch 2.7.1+cpu / torch_npu 2.7.1.post6 / numpy 1.26.4 / Ascend950PR×1 / 无 CUDA GPU

## 当前开发状态

| 阶段 | 任务 | 状态 | 完成时间 |
|------|------|------|----------|
| 1.1 | 开发准备 | ✅ | 2026-10-29 |
| 1.2 | 需求分析 | ✅ | 2026-10-29 |
| CP1 | 需求确认 | ✅ | 2026-10-29 |
| 1.3 | 方案设计 | ✅ | 2026-10-29 |
| 1.4 | 测试设计 | ✅ | 2026-10-29 |
| CP2 | 设计+测试设计确认 | ⏳ | - |
| 2 | 编码实现 | ⬜ | - |
| 3 | 验证执行 | ⬜ | - |

## 交付物清单

| 文件 | 状态 |
|------|------|
| docs/LOG.md | ✅ |
| docs/REQUIREMENTS.md | ✅ |
| docs/DESIGN.md | ✅ |
| docs/TEST.md | ✅ |

## 开发记录

- 2026-10-29 1.1 开发准备：确认 ops-nn 仓位于 `agent/issue-177` 分支；环境为 Ascend950PR（npu-smi 25.7.rc1.10）、torch 2.7.1+cpu、torch_npu 2.7.1.post6、无 CUDA GPU；ttk（ops-test-kit）CLI 可用。
- 2026-10-29 1.2 需求分析：完成三类入口参考域核对（Kernel def.cpp/tiling、ACLNN aclnn_unique_consecutive.{h,cpp} + l0op unique_consecutive.cpp、E2E op-plugin UniqueConsecutiveKernelNpuOpApi.cpp），产出 REQUIREMENTS.md。
- 2026-10-29 1.3 方案设计：完成 TTK 机制调研（TestSpec 优先级/ACLNN ParamPlan/E2E 三级 golden 回退/comparator None→SUPPRESSED/动态输出 aclGetViewShape resize/Kernel shape-unknown standards 重解析），产出 DESIGN.md。关键决策：ACLNN 关闭开关槽位 golden=None（SUPPRESSED），Kernel (1,) 占位合同保留；tolerance 全 binary_equal；third_party 经 remote XPU（本机无 endpoint，CPU 直调验证+GPU 待验证）。
- 2026-10-29 1.4 测试设计：产出 TEST.md——ACLNN 用例 A（AiCore 域 25 条）/B（AICPU 属性 6 条）/C（AICPU dtype 4 条）组，E2E 用例 D（dtype×开关 22 条）/E（dim 4 条）组，验证步骤 V1-V9（CPU 数学→Loader→CSV 校验→golden 自检→NPU 三路→third_party 直调→扰动自检）。
