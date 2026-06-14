# ApplyAdamD 开发日志

## 基本信息
| 项目 | 内容 |
|------|------|
| **算子名称** | ApplyAdamD（snake_case 目录名：apply_adam_d） |
| **开发开始时间** | 2026-06-14 21:38 |
| **最后更新时间** | 2026-06-15 |
| **算子目录** | ops-nn/experimental/optim/apply_adam_d |
| **开发分支** | feat/apply_adam_d |
| **目标芯片** | ascend910b |
| **用户原始需求** | 见下方「用户原始需求（完整原文）」章节 |

### 用户原始需求（完整原文）

> 实现 SoC 扩展 算子 ApplyAdamD（registry-invoke 方式，自带 Kernel/Tiling），目标芯片 ascend910b。
>
> 背景/现状：SoC 扩展。ops-nn/optim/apply_adam_d 已是完整算子，但开源 op_kernel/ 仅有 arch35/apply_adam_d.cpp、op_host def.cpp 仅 AddConfig("ascend950")——目标芯片 ascend910b 的开源原生 AscendC kernel 缺失。本任务补 ascend910b 原生 kernel 的开源实现，放 experimental/。以现有 arch35 算子（op_host def/infershape、arch35 tiling、arch35 kernel 的 atvoss ElementwiseSch + DAG 实现）为语义与接口真值源。CANN 已部署 ascend910b 同名 builtin ApplyAdamD、CANN-Dev 源码有 TBE/DSL 实现，仅作算法/接口真值源与性能基线，不并入 experimental 构建、不注册其 OpType。
>
> 功能（Adam 优化器单步更新，"_d" 变体：除原地更新 var 外，额外输出更新后的 m、v；与 ApplyAdam 计算逻辑相同）：
>   lr' = lr * sqrt(1 - beta2_power) / (1 - beta1_power)
>   m = m + (1 - beta1) * (grad - m)
>   v = v + (1 - beta2) * (grad*grad - v)
>   use_nesterov=True:  var = var - lr' * (m*beta1 + (1-beta1)*grad) / (epsilon + sqrt(v))
>   use_nesterov=False: var = var - lr' * m / (epsilon + sqrt(v))
>   输入(10)：var, m, v, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad（var/m/v/grad 同形张量，其余为标量；全部 ND，输入张量须同 shape）。
>   输出(3)：var, m, v（原地更新）。
>   属性：use_locking(bool, 默认 false)、use_nesterov(bool, 默认 false)。
>   范式：Elementwise。dtype（CP1 定稿，候选）：BF16、FLOAT16、FLOAT（对齐现有 arch35 TilingKey 三档与 useNesterov 分支）。
>   无 aclnn L2 接口（图模式 TF/GE 风格算子），experimental CMakeLists 用 ACLNNTYPE aclnn_exclude。
>
> 参考实现（仅阅读对标，不并入构建、不注册 OpType）：
>   - CANN-Dev TBE/DSL：/home/zhj-container/repo/CANN-Dev/ops/built-in/tbe/impl/apply_adam_d.py、/home/zhj-container/repo/CANN-Dev/ops/built-in/tbe/impl/dynamic/apply_adam_d.py
>   - 算子原型：/home/zhj-container/repo/CANN-Dev/ops/built-in/op_proto/{nn_training_ops.cc, inc/nn_training_ops.h}（grep ApplyAdamD）
>   - 本仓相邻参考：optim/apply_adam_d（现有 arch35 真值源）、experimental/optim/apply_adadelta、experimental/optim/apply_adamax（同范式 elementwise 优化器）
>
> 性能目标（软目标）：kernel 端到端耗时 <= 基线（ascend910b 已部署 builtin ApplyAdamD 图模式）耗时的 0.6 倍；未达标不阻断，仅上报。

## 环境信息
> 在 1.1 开发准备阶段使用 ascendc-env-check skill 检查并记录

| 项目 | 内容 |
|------|------|
| **芯片类型** | Ascend 910B3（ascend910b 系列；运行时 NpuArch = dav-2201） |
| **CANN 版本** | cann-9.0.0（运行时依赖基线 9.0，来自 version.info） |
| **ASCEND_HOME_PATH** | /usr/local/Ascend/cann-9.0.0（set_env.sh 存在） |
| **ASCEND_OPP_PATH** | /usr/local/Ascend/cann-9.0.0/opp（1 个 vendors，custom_math 已装） |
| **NPU 设备数量** | 8 |
| **NPU 设备状态** | OK（NPU 0-7 全部健康，均空闲，无活跃进程） |
| **编译工具** | CMake 3.22.1；G++ / GCC 11.4.0 (Ubuntu 11.4.0-1ubuntu1~22.04.3) |
| **CANN 工具** | msprof 可用；cannsim 可用 |

> 环境警告：LD_LIBRARY_PATH 未配置 custom 算子包路径（仅运行自定义算子时需要，本阶段不阻断）。

## 当前开发状态
| 项目 | 状态 |
|------|------|
| **当前阶段** | 第三阶段-验收 / 白盒生成 + 最终精度验收（进行中） |
| **当前子阶段** | CP1/CP2 已通过；CP2 validator STATUS: PASSED；进入白盒测试生成（W 任务） |
| **当前迭代** | 阶段二按用户裁剪压缩为单迭代完成（全 6 TilingKey 一次实现 + UT/ST/汇合/验收） |
| **当前任务** | ascendc-whitebox-design 白盒生成 → C PyTorch ST → 3.1 精度验收 → CP3 |

## 开发进度跟踪

### 四阶段进度
| 阶段 | 状态 | 开始时间 | 完成时间 | 备注 |
|------|------|----------|----------|------|
| 第一阶段：设计 | 🔄 进行中 | 2026-06-14 21:38 | - | |
| ├─ 1.1 开发准备 | ✅ 已完成 | 2026-06-14 21:33 | 2026-06-14 21:38 | 创建开发日志 + 环境检查 |
| ├─ 1.2 需求分析 | ⬜ 未开始 | - | - | |
| ├─ 1.2.5 spec 生成 | ⬜ 未开始 | - | - | L0 数学契约 + 9-stage 校验 |
| ├─ 1.2.5R spec 自审 | ⬜ 未开始 | - | - | 13 条 SPEC-* 条款评审（自动） |
| ├─ 1.3 方案设计 | ⬜ 未开始 | - | - | 含迭代规划 |
| └─ 1.4 测试设计 | ⬜ 未开始 | - | - | |
| 第二阶段：开发 | ⬜ 未开始 | - | - | 双轨道并行 |
| └─ 迭代一/二/三（双轨道并行） | ⬜ 未开始 | - | - | 见下方迭代详情 |
| 第三阶段：验收 | ⬜ 未开始 | - | - | |
| ├─ 3.1 最终精度验收 | ⬜ 未开始 | - | - | |
| └─ 3.2 性能达标验收 | ⬜ 未开始 | - | - | 软目标：<= builtin 基线 0.6 倍，未达标仅上报 |
| 第四阶段：上库 | ⬜ 未开始 | - | - | |
| ├─ 4.1 文档与示例 | ⬜ 未开始 | - | - | |
| ├─ 4.2 代码检视 | ⬜ 未开始 | - | - | |
| └─ 4.3 开发总结 | ⬜ 未开始 | - | - | |

> 状态标记：⬜ 未开始 | 🔄 进行中 | ✅ 已完成 | ⏸️ 暂停 | ❌ 失败需重做

### 第二阶段迭代进度（双轨道并行）
| 迭代 | 状态 | 开始时间 | 完成时间 | A1-Main + A1-P | A2 | B | 汇合验证 |
|------|------|----------|----------|----------------|-----|-----|---------|
| 迭代一：骨架搭建 | ⬜ 未开始 | - | - | ⬜ | ⬜ | ⬜ | ⬜ |
| 迭代二：策略完善 | ⬜ 未开始 | - | - | ⬜ | ⬜ | ⬜ | ⬜ |
| 迭代三：规格完整 | ⬜ 未开始 | - | - | ⬜ (无A1-P) | ⬜ | ⬜ | ⬜ |

## 任务清单

### 当前任务
- [ ] 进入 1.2 需求分析（基于 optim/apply_adam_d 现有 arch35 真值源 + CANN-Dev TBE/DSL 对标）

### 待完成任务
- [ ] 1.2 需求分析
- [ ] 1.2.5 spec 生成（L0 数学契约）
- [ ] 1.2.5R spec 自审
- [ ] 1.3 方案设计（含迭代规划）
- [ ] 1.4 测试设计
- [ ] 第二阶段：ascend910b 原生 AscendC kernel + tiling 开发
- [ ] 第三阶段：精度 / 性能验收
- [ ] 第四阶段：文档、代码检视、开发总结、上库

### 已完成任务
- [x] 1.1 开发准备：创建算子目录结构（docs/、issues/）、环境检查、创建开发日志（2026-06-14）

## 交付件记录
> 使用绝对路径记录各阶段交付件，便于任务中断后快速定位文件

- 开发日志：`/home/zhj-container/repo/OperatorLibrary/ops-nn/worktrees/feat+apply_adam_d/experimental/optim/apply_adam_d/docs/LOG.md`
- 需求文档：`/home/zhj-container/repo/OperatorLibrary/ops-nn/worktrees/feat+apply_adam_d/experimental/optim/apply_adam_d/docs/REQUIREMENTS.md`（待生成）
- L0 数学契约：`/home/zhj-container/repo/OperatorLibrary/ops-nn/worktrees/feat+apply_adam_d/experimental/optim/apply_adam_d/docs/spec.yaml`（待生成）
- spec 自审报告：`/home/zhj-container/repo/OperatorLibrary/ops-nn/worktrees/feat+apply_adam_d/experimental/optim/apply_adam_d/docs/SPEC_REVIEW.md`（待生成）
- 详细设计：`/home/zhj-container/repo/OperatorLibrary/ops-nn/worktrees/feat+apply_adam_d/experimental/optim/apply_adam_d/docs/DESIGN.md`（待生成）
- 方案评审报告：`/home/zhj-container/repo/OperatorLibrary/ops-nn/worktrees/feat+apply_adam_d/experimental/optim/apply_adam_d/docs/DESIGN_REVIEW.md`（待生成）
- 测试设计：`/home/zhj-container/repo/OperatorLibrary/ops-nn/worktrees/feat+apply_adam_d/experimental/optim/apply_adam_d/docs/TEST.md`（待生成）
- ST测试代码：`/home/zhj-container/repo/OperatorLibrary/ops-nn/worktrees/feat+apply_adam_d/experimental/optim/apply_adam_d/tests/`（待生成）
- UT测试代码：`/home/zhj-container/repo/OperatorLibrary/ops-nn/worktrees/feat+apply_adam_d/experimental/optim/apply_adam_d/tests/ut/`（待生成）

## 场景恢复信息

### 恢复检查点
| 项目 | 内容 | 用途 |
|------|------|------|
| **中断时的迭代** | 不适用（仍在第一阶段） | 快速定位当前迭代 |
| **中断时的轨道** | 不适用 | 快速定位当前轨道 |
| **中断时的任务** | 1.1 开发准备已完成，待进入 1.2 需求分析 | 快速定位当前任务 |
| **待解决问题** | 无 | 中断时未解决的问题 |

### 自动恢复提示
> **主 Agent 读取到此日志时**：
> 1. 检查 `中断时的阶段`、`中断时的轨道` 和 `中断时的任务`
> 2. **必须调用对应 subagent 继续执行**（禁止直接执行开发任务）
> 3. 子代理映射见 task-prompts.md#任务恢复映射表
> 4. 如有 `待解决问题`，优先处理

---

## 开发记录

> **记录原则**：只记结论，不记过程
> - 正常进展：1-2 行摘要
> - 问题解决：1 行摘要 + 链接到 `./issues/issue_{YYYYMMDD}_{关键词}_序号.md`
> - 代码片段：不放日志，放 commit 或设计文档
> - 测试结果：不放日志，放 `./tests/reports/` 目录

### 2026-06-14
    **当前阶段**：第一阶段-设计 / 1.1 开发准备
    **当前任务**：开发准备（目录结构 + 环境检查 + 开发日志）

    #### 完成的工作
    - 创建算子目录结构：experimental/optim/apply_adam_d/{docs,issues}（issues/ 含 .gitkeep）。
    - 执行 ascendc-env-check：芯片 Ascend 910B3（ascend910b，dav-2201）、CANN 9.0.0、8 卡均 OK 空闲、CMake 3.22.1 / G++ 11.4.0，已记录到「环境信息」。
    - 创建本开发日志 LOG.md，完整记录用户原始需求与环境信息。

    #### 问题解决（如有）
    - 无

    #### 关键决策
    - 本任务为 SoC 扩展：仅补 ascend910b 开源原生 AscendC kernel/tiling，落地 experimental/；现有 optim/apply_adam_d 的 arch35 实现为语义/接口真值源，CANN-Dev TBE/DSL 仅作对标基线，不并入构建、不注册 OpType；CMakeLists 用 ACLNNTYPE aclnn_exclude（无 aclnn L2 接口）。

    #### Git 记录
    - commit: - （由主 Agent 统一提交） | tag: -

    #### 下一步计划
    - 进入 1.2 需求分析：对标 arch35 真值源与 CANN-Dev TBE/DSL，明确输入/输出/属性、dtype 三档（BF16/FLOAT16/FLOAT）与 useNesterov 分支语义。

### 2026-06-15（阶段一 1.2 ~ 阶段二 CP2 汇总）

    #### 阶段一：需求与设计（全部通过评审）
    - 1.2 需求分析：REQUIREMENTS.md + aclnnApplyAdamD.md（确认无 aclnn、图模式 aclnn_exclude；dtype {BF16,FLOAT16,FLOAT}×useNesterov；性能基线=已部署 builtin）。
    - ⛔ CP1 用户确认：dtype 三档定稿（BF16+FLOAT16+FLOAT），批准进入设计。
    - 1.2.5 spec 生成：spec.yaml 9-stage 全 PASS（stage9 SKIP）。1.2.5R 自审：13 条 SPEC-* 通过（8 机器可判 ✓ / 5 v1-schema 暂缓 / 0 ❌）。
    - 1.3 方案设计 + 1.3R 评审（12/12 PASS）：单一 tiling、6 TilingKey、普通向量原语 + FP32 内部计算、标量按 GM[1] 读取、压缩三迭代 PLAN。
    - 1.4 测试设计 + 1.4R 评审（7/7 PASS）：515 黑盒用例（L0=8/L1=501/L2=6），golden 用 v_new。
    - ⛔ CP2 用户确认：批准进入开发。

    #### 阶段二：开发（按用户裁剪压缩为单迭代）
    - A1-Main：registry-invoke 全量实现（6 TilingKey 出 ascend910b 二进制），真机 NPU smoke 6 组合 max_rel=0。ascendc_config.json 无需改（experimental 经 ENABLE_EXPERIMENTAL 隔离，由 op_kernel/CMakeLists add_kernel_sources 驱动）。
    - B：515 用例 C++ ST 工程，Mock CPU-golden 515/515。
    - A2：op_host UT 22/22（6 TilingKey + 边界/多核 tiling），test-report.json 真实。
    - 汇合验证：UT 22/22 + 真机 NPU ST 515/515（route st_real，kernel 直调），iter3-integration-report.md ✅通过。
    - 测试工程师验收：C++ ST 515/515，四方对齐、缺口 0，iter3-acceptance-report.md ✅通过。
    - ⛔ CP2 validator：STATUS: PASSED（黑盒 515/515，UT 22/22）。修正 2 项机器证据格式（TEST.md blackbox_case_targets 可解析格式 + tests/st/real/cases_exception.txt 列 L2 负向 case_id）；新增 worktree 根 `ops` 符号链接（本地校验基建，未入库）。

    #### 关键决策
    - 阶段二按用户「建议阶段二压成单迭代」裁剪：一次实现全 6 TilingKey，质量门（UT/ST/汇合/验收/validator）各跑一次。
    - 无 aclnn → ST 走 kernel 直调真机执行（GE 图模式因 515 动态 shape 建图成本回退，已记录）。

    #### Git 记录
    - tags: requirements-approved / spec-approved / design-approved / iter3-passed

    #### 下一步计划
    - W 白盒生成（ascendc-whitebox-design）→ C PyTorch ST → 3.1 精度验收 + evidence_index → CP3。

---
