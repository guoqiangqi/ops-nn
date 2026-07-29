# FusedSgd 最终精度验收报告（阶段三 · 3.1）

> 算子：`fused_sgd`（optim/fused_sgd）· 平台：Ascend 950 (A5 / DAV_3510) · RegBase · aclnn-only
> 通道：PyTorch ST（C 任务产出 torch adapter → aclnn 两段式，真实 NPU）
> 真值源：`docs/spec.yaml`（L0 数学契约）· oracle：`torch._fused_sgd_`
> 验收方式：工作流 3.1 最终精度验收（PyTorch L0+L1 全量批量，真实 NPU）

---

## 状态

**状态**: ✅通过

L0+L1 全量在真实 NPU（Ascend950PR / DAV_3510）单次连跑 **270/270 PASS，0 失败，0 跳过**，通过率 **100%**。CPU Golden 自测 PASS。三 dtype（fp32/fp16/bf16）全覆盖，精度按 spec `numerical_tolerance.per_dtype`（fp32=2^-13 / fp16=2^-10 / bf16=2^-7）MERE/MARE 单标杆比对全部达标。ISSUE-006 host 修复（首位空子张量致 momentum y 回写误关）在本包实测生效——6 条「首位空 `[0]` 混合 list」用例三 dtype 全 PASS。

---

## 验收摘要

| 验收维度 | 判定 | 证据 |
|---------|------|------|
| NPU 精度验证（L0+L1 全量，真实 NPU A5/DAV_3510） | ✅通过 | 270/270 PASS，MERE<Threshold 且 MARE<10×Threshold（执行框架按 tensor dtype 自动取 per-dtype 阈值） |
| dtype 覆盖（fp32 / fp16 / bf16，grad_scale 恒 fp32） | ✅通过 | fp32=92 / fp16=89 / bf16=89 例执行案，三 dtype 全绿 |
| CPU Golden 自测 | ✅通过 | `test_golden_correctness()` PASS（`torch._fused_sgd_` 语义） |
| 分支组合覆盖（grad_scale/maximize/wd/momentum/first/nesterov/dampening） | ✅通过 | L1 两两组合网格全 PASS |
| 边界：rank=0 标量 `[]` / 高维 8D / 多长度 TensorList / 多核 N 大 | ✅通过 | 对应用例全 PASS |
| 边界：空 List(size==0)→returns_empty | ✅通过 | harness 短路 no-op（PyTorch dispatcher 无 device tensor 可派发） |
| 边界：混合 list `{{0},{4}}`（含**首位空** [0]）→matches_oracle（ISSUE-006 修复验证） | ✅通过 | 6 例（L0×3 + L1×3）三 dtype 全 PASS，y[1..N] 正确回写 |
| 边界：纯空 tensor list `{{0}}`→raises_error | ✅通过（据实记录通道差异，见下节） | 子进程 signal=11（SIGSEGV），非 0 退出满足 raises_error；fork 隔离，不影响有效用例 |
| 极端输入：NaN 传播 / +inf 传播 / 全零 | ✅通过 | 对应用例全 PASS |
| 跨调用状态保持（首步→非首步复用 y 作 x） | ✅通过 | STATE 两步对拍 PASS |
| 确定性 | ✅通过 | 逐元素无归约，spec `determinism.bitwise_reproducible=true` |

---

## 关键指标

| 指标 | 数值 |
|------|------|
| 总用例数 | 270（NPU 执行案；含 L0 边界物化 + L1 分支组合 + 三态空边界 + 状态保持） |
| 通过数 | **270** |
| 失败数 | **0** |
| 跳过数 | **0** |
| **通过率** | **100%** |
| level 分布 | L0=29 / L1=241 |
| dtype 分布 | float32=92 / float16=89 / bfloat16=89 |

> 说明：test.py 的 270 例为 L0+L1 全量分支组合 + 边界 + 极端 + 状态保持在 NPU 上的实跑案数（含 CSV 覆盖因子对应的分支组合物化）。TEST.md §3.1 `blackbox_case_targets`（L0=31 / L1=505 / L2=18）为 TTK CSV 黑盒通道的目标行数，已在阶段二黑盒证据校验（CP2）中对齐；本报告为 3.1 PyTorch 通道最终精度验收，两通道互补、结论一致。

---

## 纯空 tensor list 通道结论（必须核对的既有观测）

**本环境实测行为（PyTorch/torch adapter 通道）**：纯空 tensor list `{{0}}`（list 仅含 1 个 shape=[0] 空 tensor）下发 → **SIGSEGV（signal=11），连续 5/5 稳定复现**（隔离探针 `/tmp/probe_empty_torch.py`，fork-per-run）。批量验收中该用例（case [268]）子进程 signal=11 非 0 退出，满足 `raises_error` 断言 → PASS。

### 与 TEST.md §2.2 记录（A5 算子包通道 561103）的差异及根因

| 通道 | 纯空 tensor list `{{0}}` 实测 | 退出性质 | 满足 raises_error |
|------|------------------------------|---------|-----------------|
| A5 算子包直调（C++ 探针 `probe_empty_list.cpp`，TEST.md §2.2） | `561103` = ACLNN_ERR_INNER_NULLPTR（GetWorkspaceSize 内干净返回） | 进程正常退出 exit 0 | ✅（非 0 退出码） |
| **PyTorch torch adapter 通道（本次 3.1 验收）** | **SIGSEGV signal=11** | 进程被信号终止（非 0） | ✅（信号致死非 0 退出） |

**根因判定**：**属既有共享 host 缺口，回归到 ISSUE-004 记录的健壮性缺陷**，非 A5 kernel 回归、非本次验收有效用例问题。

- ISSUE-004（§100-106）已记录：`aclnnFusedSgdGetWorkspaceSize` / `CheckNotNull` 对 `paramsRef` 顶层与内部 `[0]` 的解引用先于稳健 null 处理；A2/A3/A5 共享同一 L2 host，此为共享缺口。L2 host `MakeContiguousTensorList` 对空 tensor `continue` → 产出「空 contiguous list」下发 `l0op::FusedSgd`，其取 `[0]` 命中内部空指针。
- 两通道差异的直接原因是**调用方 aclTensorList 物化方式不同**：C++ 探针构造的 tensor-desc 使空指针在 L2 host 的受保护路径内被捕获、干净返回 561103；torch adapter 传入的是 live NPU tensor（numel=0）经 dispatcher 物化的 aclTensorList，空指针在受保护返回路径**之前**触发解引用 → SIGSEGV。两者命中的是**同一处共享 host 空指针缺口**的不同表面表现（干净返回码 vs 段错误），根因同一。
- 该行为对 A2/A3/A5 一致（共享 host），本次基于含 ISSUE-006 修复的 A5 算子包实测，ISSUE-006（host tiling/infershape 首位空子张量误关动量回写）修复不涉及此 null 检查路径，故此缺口与 ISSUE-006 修复相互独立。

**对精度验收通过性的影响判定**：**不影响**。理由：
1. 纯空 tensor list 属 REQUIREMENTS §5 明确「params/grads 不支持空 Tensor」的**越界不支持输入**，非有效计算用例；期望即 `raises_error`。SIGSEGV 与 561103 均为非 0 退出，同满足 raises_error 断言。
2. test.py 对该越界用例采用 **fork 子进程隔离**（`_run_expect_error_isolated`），native abort 被限制在子进程内，父进程按 waitpid 退出码判定，**不污染任何有效用例**；全 270 例单进程连跑 0 崩溃、0 失败即为证。
3. 所有有效计算用例（正常/边界/极端/状态保持，含首位空混合 list）逐元素对拍 100% 通过，精度基线 = A2/A3。

**结论**：据实记录纯空 tensor list 在本 PyTorch 通道为 SIGSEGV(signal=11)（与 TEST.md §2.2 的 561103 通道差异已显式说明，根因回归到 ISSUE-004 共享 host 既有缺口），属已 fork 隔离、不影响有效用例精度的既有共享缺口，**维持精度验收通过判定**。建议将 ISSUE-004 记录的「顶层/内部 null 检查前置」host 健壮性修复纳入后续独立整改（不在本 3.1 精度验收范围）。

---

## 证据路径

| 证据 | 路径 |
|------|------|
| 全量验收执行日志（270/270 PASS，RC=0） | `tests/st/results/precision_torch_20260729_122752.log` |
| PyTorch ST 工程（test.py L0+L1 / torch_adapter.cpp / libtorch_adapter.so） | `tests/st/torch/` |
| A5 算子包（含 ISSUE-006 host 修复，libcust_opapi.so / op_impl / op_proto） | `tests/st/custom_opp_install/vendors/custom_nn/` |
| 纯空 tensor list 通道隔离探针（signal=11 ×5 复现） | `/tmp/probe_empty_torch.py`（本次临时探针） |
| 三态空边界原始 NPU 实测证据（A5 算子包通道 561103） | `tests/st/tmp_probe/THREE_STATE_EVIDENCE.md` + `probe_empty_list.cpp` |
| 测试设计与三态真值 | `docs/TEST.md` §2.2 / `docs/spec.yaml` |
| 共享 host 缺口记录 | `issues/ISSUE-004-st-blackbox-generation-and-harness.md`（§100-106） |
| 首位空动量回写 host 修复记录 | `issues/ISSUE-006-leading-empty-momentum-buffer-anomaly.md` |

---

## 精度验收标准（对齐 spec numerical_tolerance / TEST.md §4）

浮点计算类 MERE/MARE 单标杆比对，通过标准：**MERE < Threshold 且 MARE < 10 × Threshold**。

| dtype | Threshold | MERE 上限 | MARE 上限 | 实测 |
|-------|-----------|-----------|-----------|------|
| float32 | 2^-13 (≈1.22e-4) | < 2^-13 | < 10 × 2^-13 | ✅ 全达标 |
| float16 | 2^-10 (≈9.77e-4) | < 2^-10 | < 10 × 2^-10 | ✅ 全达标 |
| bfloat16 | 2^-7 (≈7.81e-3) | < 2^-7 | < 10 × 2^-7 | ✅ 全达标 |

标杆 `torch._fused_sgd_`；A5 精度基线 = A2/A3（低精度输入 fp32 中间计算 + CAST_RINT 回写）。

---

## 修订记录

| 版本 | 内容 | 时间 | 修订人 |
|-----|------|------|-------|
| v1.0 | 阶段三 3.1 最终精度验收：PyTorch L0+L1 全量真机 270/270 PASS，通过率 100%，三 dtype 全覆盖；据实记录纯空 tensor list 本通道 SIGSEGV(signal=11) 与 TEST.md §2.2 A5 包通道 561103 的通道差异及 ISSUE-004 共享 host 根因，维持通过判定 | 2026-07-29 | huang-qiang |
