# ApplyAdamD 开发日志

## 基本信息
| 项目 | 内容 |
|------|------|
| **算子名称** | ApplyAdamD（snake_case 目录名：apply_adam_d） |
| **开发开始时间** | 2026-06-14 21:38 |
| **最后更新时间** | 2026-06-15（4.3 开发总结 / 上库就绪） |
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
| **当前阶段** | ✅ 已完成（第一~第四阶段全部通过验收） |
| **当前子阶段** | CP1/CP2/CP3 全部通过；cp2/cp3 validator STATUS: PASSED；4.1 文档 + 4.2 检视 + 4.3 总结完成 |
| **当前迭代** | 阶段二按用户裁剪压缩为单迭代完成（全 6 TilingKey 一次实现 + UT/ST/汇合/验收） |
| **当前任务** | 上库就绪（已生成 PR 前置交付件，待用户操作上库 PR） |

## 开发进度跟踪

### 四阶段进度
| 阶段 | 状态 | 开始时间 | 完成时间 | 备注 |
|------|------|----------|----------|------|
| 第一阶段：设计 | ✅ 已完成 | 2026-06-14 21:38 | 2026-06-15 | 需求/spec/设计/测试设计全部通过评审 |
| ├─ 1.1 开发准备 | ✅ 已完成 | 2026-06-14 21:33 | 2026-06-14 21:38 | 创建开发日志 + 环境检查 |
| ├─ 1.2 需求分析 | ✅ 已完成 | 2026-06-15 | 2026-06-15 | REQUIREMENTS.md + aclnnApplyAdamD.md；CP1 dtype 三档定稿 |
| ├─ 1.2.5 spec 生成 | ✅ 已完成 | 2026-06-15 | 2026-06-15 | spec.yaml 9-stage 全 PASS（stage9 SKIP） |
| ├─ 1.2.5R spec 自审 | ✅ 已完成 | 2026-06-15 | 2026-06-15 | 13 条 SPEC-* 通过（8 ✓ / 5 暂缓 / 0 ❌） |
| ├─ 1.3 方案设计 | ✅ 已完成 | 2026-06-15 | 2026-06-15 | DESIGN + DESIGN_REVIEW 12/12；含压缩迭代 PLAN |
| └─ 1.4 测试设计 | ✅ 已完成 | 2026-06-15 | 2026-06-15 | TEST + TEST_REVIEW 7/7；515 黑盒用例 |
| 第二阶段：开发 | ✅ 已完成 | 2026-06-15 | 2026-06-15 | 按用户裁剪压缩为单迭代 |
| └─ 迭代开发（压缩为单迭代） | ✅ 已完成 | 2026-06-15 | 2026-06-15 | 全 6 TilingKey 一次实现 + A2 UT + B ST + 汇合 + 验收 + CP2 validator PASSED |
| 第三阶段：验收 | ✅ 已完成 | 2026-06-15 | 2026-06-15 | |
| ├─ 3.1 最终精度验收 | ✅ 已完成 | 2026-06-15 | 2026-06-15 | 真机精度 588/588（黑 515 + 白 73）达 spec 阈值 |
| └─ 3.2 性能达标验收 | ✅ 已完成 | 2026-06-15 | 2026-06-15 | 12 组真机；限核优化后小 shape 追平/大 shape 快 18–35%/geomean(dev)0.958；0.6× 软目标未严格达成，§7 不阻断已上报 |
| 第四阶段：上库 | ✅ 已完成 | 2026-06-15 | 2026-06-15 | |
| ├─ 4.1 文档与示例 | ✅ 已完成 | 2026-06-15 | 2026-06-15 | aclnnApplyAdamD.md（图模式调用）+ README + GE IR 示例 |
| ├─ 4.2 代码检视 | ✅ 已完成 | 2026-06-15 | 2026-06-15 | 10 维度；HIGH0 / MED1(已修 M1) / LOW(已清)；cp2/cp3 PASSED |
| └─ 4.3 开发总结 | ✅ 已完成 | 2026-06-15 | 2026-06-15 | 刷新 LOG.md + 完善 aclnnApplyAdamD.md |

> 状态标记：⬜ 未开始 | 🔄 进行中 | ✅ 已完成 | ⏸️ 暂停 | ❌ 失败需重做

### 第二阶段迭代进度（按用户裁剪压缩为单迭代）
> 用户裁剪：原规划「迭代一/二/三 双轨道并行」按用户「建议阶段二压成单迭代」压缩为**单迭代一次性实现全 6 TilingKey**；质量门（A2 UT / B ST / 汇合 / 验收 / CP2 validator）各跑一次，全部通过。

| 迭代 | 状态 | 开始时间 | 完成时间 | A1-Main（全 6 TilingKey） | A2（UT） | B（ST） | 汇合 + 验收 |
|------|------|----------|----------|---------------------------|----------|---------|-------------|
| 单迭代（压缩，全规格一次完成） | ✅ 已完成 | 2026-06-15 | 2026-06-15 | ✅（6/6 TilingKey 出 ascend910b 二进制） | ✅（30/30） | ✅（515/515） | ✅（汇合 UT 30 + 真机 ST 515；验收四方对齐缺口 0；CP2 validator PASSED） |

## 任务清单

### 当前任务
- [ ] 上库 PR（用户操作）：在 GitCode `ops-nn` 提交 `experimental/optim/apply_adam_d`，链接需求 Issue，评论 `compile` 触发 CI 门禁（代码编译 / 静态检查 / UT / 冒烟）

### 待完成任务
- （无）

### 已完成任务
- [x] 1.1 开发准备：目录结构（docs/、issues/）+ 环境检查 + 开发日志（2026-06-14）
- [x] 1.2 需求分析：REQUIREMENTS.md + aclnnApplyAdamD.md（无 aclnn / 图模式 aclnn_exclude）+ CP1 用户确认（dtype 三档定稿）
- [x] 1.2.5 spec 生成：spec.yaml 9-stage 全 PASS（stage9 SKIP）+ 1.2.5R 自审（13 条 SPEC-*）
- [x] 1.3 方案设计：DESIGN.md + DESIGN_REVIEW.md（12/12 PASS）+ 压缩迭代 PLAN
- [x] 1.4 测试设计：TEST.md + TEST_REVIEW.md（7/7 PASS）+ CP2 用户确认
- [x] 第二阶段（压缩单迭代）：registry-invoke 全量实现（6 TilingKey 出 ascend910b 二进制）+ A2 UT 30/30 + B Mock ST 515/515 + 汇合真机 ST 515/515 + 验收（缺口 0）+ CP2 validator PASSED
- [x] 3.1 最终精度验收：真机精度 588/588（黑 515 + 白 73）达 spec 阈值；UT 30/30；TilingKey 6/6；CP3 validator PASSED
- [x] 3.2 性能达标验收：rung-2 builtin 基线，12 组真机；tiling 限核优化后小 shape 追平 builtin、大 shape 快 18–35%、geomean(dev)0.958；0.6× 软目标未严格达成（最接近 e2e 0.631），§7 软目标不阻断已上报
- [x] 4.1 文档与示例：aclnnApplyAdamD.md（含图模式 GE IR 调用示例）、README、examples/test_geir_apply_adam_d.cpp
- [x] 4.2 代码检视：10 维度，HIGH0 / MED1（已修 M1 输入契约校验）/ LOW（已清）；全量回归零回归，cp2/cp3 PASSED
- [x] 4.3 开发总结：刷新 LOG.md（四阶段全 ✅、交付件齐全、阶段三四总结）+ 完善 aclnnApplyAdamD.md（图模式调用示例）

## 交付件记录
> 相对路径以算子根目录 `experimental/optim/apply_adam_d/` 为基准。以下为最终（上库就绪）交付件，均已生成并通过验收。

### 文档（docs/）
- 开发日志：`docs/LOG.md`
- 需求文档：`docs/REQUIREMENTS.md`
- L0 数学契约：`docs/spec.yaml`
- spec 自审报告：`docs/SPEC_REVIEW.md`
- 详细设计：`docs/DESIGN.md`
- 方案评审报告：`docs/DESIGN_REVIEW.md`
- 迭代计划：`docs/PLAN.md`
- 测试设计：`docs/TEST.md`
- 测试设计评审：`docs/TEST_REVIEW.md`
- 整合报告：`docs/INTEGRATION_REPORT.md`
- 精度验收报告：`docs/precision-report.md`
- 性能验收报告：`docs/performance-report.md`（含 perf 原件：`docs/perf/*.csv`、`docs/perf/aad_aclop.cpp`、`docs/perf/sweep.sh`）
- 代码检视报告：`docs/review-report.md`
- 接口文档（图模式）：`docs/aclnnApplyAdamD.md`

### 算子源码
- op_host：`op_host/apply_adam_d_def.cpp`、`op_host/apply_adam_d_infershape.cpp`、`op_host/apply_adam_d_tiling.cpp`
- op_kernel：`op_kernel/apply_adam_d.cpp`、`op_kernel/apply_adam_d.h`、`op_kernel/apply_adam_d_tiling_data.h`、`op_kernel/apply_adam_d_tiling_key.h`
- op_graph：`op_graph/apply_adam_d_proto.h`
- 构建：`CMakeLists.txt`、`op_kernel/CMakeLists.txt`、`op_graph/CMakeLists.txt`、`examples/CMakeLists.txt`、`tests/st/CMakeLists.txt`、`tests/ut/CMakeLists.txt`

### 测试
- UT（op_host tiling/infershape）：`tests/ut/op_host/test_apply_adam_d_tiling.cpp`、`tests/ut/op_host/test_apply_adam_d_infershape.cpp`（30/30，`tests/ut/test-report.json`）
- ST（C++ Mock/CPU golden）：`tests/st/test_apply_adam_d.cpp`（515/515）
- ST（真机 NPU kernel 直调）：`tests/st/real/`（`st_real_kernel.asc`、`st_real_runner.asc`、`st_real_driver.py`、`cases_func.txt`、`cases_exception.txt`、`data/`；结果 `tests/st/results/st_real_result.json`）
- 白盒：`tests/whitebox/`（`S6_test_apply_adam_d.py` + S2~S6 制品；73/73 真机，6 TilingKey 全覆盖 `S6_tilingkey_coverage.json`）
- 验收/汇合证据：`tests/reports/`（`iter3-integration-report.md`、`iter3-acceptance-report.md`、`test-branches-merge-exec-report.md`、`evidence_index.json`）

### 示例与说明
- 图模式 GE IR 调用示例：`examples/test_geir_apply_adam_d.cpp`
- 真机 kernel 直调示例：`examples/test_kernel_direct_apply_adam_d.asc`（+ `examples/run.sh`）
- 算子说明：`README.md`

## 场景恢复信息

### 恢复检查点
| 项目 | 内容 | 用途 |
|------|------|------|
| **中断时的迭代** | 不适用（四阶段全部完成） | 快速定位当前迭代 |
| **中断时的轨道** | 不适用 | 快速定位当前轨道 |
| **中断时的任务** | 4.3 开发总结已完成，全部交付件就绪，仅余上库 PR（用户操作） | 快速定位当前任务 |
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

### 2026-06-15（阶段三 验收 + 阶段四 上库准备 总结）

    #### 阶段三：验收（全部通过）
    - W 白盒生成（ascendc-whitebox-design）：73 用例（S5 high，6 TilingKey × nesterov × 9 极端数据形态全覆盖），`tests/whitebox/S6_test_apply_adam_d.py` 真机 kernel 直调执行。
    - 3.1 最终精度验收：真机精度 **588/588**（黑盒 515 + 白盒 73）全部达 spec.yaml `numerical_tolerance.per_dtype` 阈值（fp32 1.22e-4 / fp16 9.77e-4 / bf16 7.81e-3）；dtype fp16/fp32/bf16 + useNesterov on/off 全覆盖；UT 30/30；TilingKey 6/6（0/1/27/256/257/283）。precision-report.md ✅通过。
    - 3.2 性能达标验收：rung-2 基线 = ascend910b 已部署 builtin `ApplyAdamD`（ops_legacy），统一经 ACL 单算子动态执行对标，12 组真机（shape 小/中/大 × dtype × nesterov ≥ 8）。**host tiling 限核优化（MIN_ELEM_PER_CORE=2048）修复小 shape 过切分回归**：小 shape device ratio ~2.0 → ~1.0（Block Dim 40→2，追平 builtin）；大 shape 仍快 18–35%；全 12 组 geomean(dev) 1.092→**0.958**。**0.6× 软目标未在任何单组严格达成**（最接近 e2e 0.631 / dev 0.652），属结构性原因（小 shape overhead-bound、fp16 builtin 专用快路、大 shape HBM 带宽上限），§7 软目标不阻断已如实上报。performance-report.md ✅通过。
    - ⛔ CP3 validator：STATUS: PASSED。

    #### 阶段四：上库准备
    - 4.1 文档与示例：完善 aclnnApplyAdamD.md（明确无 aclnn L2 接口、图模式 GE IR 调用形态，补充对齐 examples/test_geir_apply_adam_d.cpp 的图模式调用示例段）；README 调用说明引用 GE IR 示例；GE IR 示例（OpType=ApplyAdamD，10 输入/3 输出/2 属性）与 kernel 直调示例就绪。
    - 4.2 代码检视：10 维度条款级检视。**HIGH 0 / MED 1（M1：文档承诺的同形/标量/跨输入同 dtype 校验在实现缺失）/ LOW 5**。CP5 采纳「更稳健」分支：op_host 已补轻量输入契约校验（M1 由"文档过度承诺"转为"实现与文档一致"），L1/L2/L3 文档陈旧项一并对齐，L4/L5 维持现状（已记录外部契约 / 软目标）。全量回归零回归：UT 30/30、Mock ST 515/515、真机 ST 515/515、白盒 73/73，cp2/cp3 validator PASSED。review-report.md ✅（⚠️有建议 → CP5 已处理）。
    - 4.3 开发总结：刷新本 LOG.md（四阶段全 ✅、交付件齐全相对路径、阶段三四总结）+ 完善 aclnnApplyAdamD.md。

    #### 关键决策
    - ascendc_config.json **未改**：experimental 经 ENABLE_EXPERIMENTAL 隔离，由 op_kernel/CMakeLists 驱动构建，绕过共享 config；改之反而破坏主仓既有 ApplyAdamD（ascend950+atvoss）条目。
    - OpType `ApplyAdamD` 与已部署 builtin 同名：二者经 vendor 独立下发（custom_nn vendor ↔ builtin OPP，由 ASCEND_CUSTOM_OPP_PATH 切换），无冲突。
    - 0.6× 性能为软目标：未达标不阻断，按 REQUIREMENTS §7 逐例上报，验收状态判定不受 ratio 影响。

    #### 问题解决（如有）
    - M1（MED）：op_host 补输入契约校验（同形 / 标量 size==1 / 跨输入同 dtype），已落地并全量回归通过。

    #### Git 记录
    - tags: precision-passed / perf-reported / review-passed（由主 Agent 统一提交） | 不在本任务 commit

    #### 下一步计划
    - 上库 PR（用户操作）：GitCode `ops-nn` 提交 experimental/optim/apply_adam_d，链接需求 Issue，评论 `compile` 触发 CI 门禁。

### 2026-06-15（补充：ATK 黑盒测试）

    #### 完成的工作
    - 用 atk-operator-library-testing 技能对已部署 ApplyAdamD 做 ATK 精度测试。无 aclnn → pyaclnn 不可用、本 ATK 构建无 graph/aclop 后端；实证唯一可行后端为 `kernel`，自写 `KernelBaseApi`（ctypes → `aclopCompileAndExecuteV2("ApplyAdamD")` 真机 launch）vs `cpu` fp32 融合 golden。
    - `--task accuracy` 真机 18/18 = 100% Pass（fp32/fp16/bf16 × useNesterov{0,1} + 边界/极值），误差远裕量（fp32 ma≤6e-8 / fp16 ≤2.4e-4 / bf16 ≤1.9e-3，对照 spec 阈值 1.22e-4 / 9.77e-4 / 7.81e-3）。性能因 ATK launch 路径含 subprocess+aclInit 开销不反映器件耗时 → N/A（真机性能见 docs/perf）。
    - 交付：docs/atk-report.md（状态 ✅通过 + 可行性结论）、tests/atk/（executor/runner/json/脚本 + report/，xlsx/atk_output 已 gitignore）。

    #### 关键决策
    - 无 aclnn 图模式算子的 ATK 接入：经 `kernel` 后端 + aclopCompileAndExecuteV2 单算子动态执行落地；ATK 设计主要面向 aclnn，graph/aclop 后端在本构建缺失，已实证记录。

---
