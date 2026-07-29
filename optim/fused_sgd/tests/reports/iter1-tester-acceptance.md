# 迭代一 测试工程师验收报告 —— fused_sgd（A5 / DAV_3510）C++ ST 独立复跑 + harness 复核

**状态**: ✅ 通过（附一项测试锁定变更建议，需主 Agent / 用户裁决）

**验收人**: 测试工程师（独立于开发/汇合验证工程师）
**验收时间**: 2026-07-28
**验收类型**: 迭代一测试工程师验收（C++ ST 快速验证）+ 开发期 ST harness 改动独立复核

---

## 0. 运行环境（本人实测）

| 项 | 值 |
|----|----|
| NPU | Ascend950PR / DAV_3510，Health=OK，NPU Util 0%（空闲），本人 `npu-smi info` 实测 |
| CANN | `/home/developer/Ascend/cann-9.0.0-beta.2`，`ASCEND_HOME_PATH` 已设 |
| 定制算子包 | `/workspace/huangqiang/hq_claude/fused_sgd_opp_install/vendors/custom_nn`（`libcust_opapi.so` 已安装、可达） |
| 算子目录 | `/workspace/huangqiang/hq_claude/ops-nn_fusedsgd/optim/fused_sgd` |

---

## 1. 独立复跑 ST 结果（本人亲跑，非引用开发报告）

两种模式均由本人 `rm -rf build-*` 清理后从零编译 + 执行。

### 1.1 Mock 模式（CPU golden 验证，必跑）

```bash
cd .../optim/fused_sgd
rm -rf tests/st/build-mock
bash tests/st/run.sh --mock
```

| 指标 | 本人实测 |
|------|---------|
| CPU golden 自测 | PASS（10 步公式逐项对照 A2/A3） |
| ST 用例总计 | **15** |
| 通过 | **15** |
| 失败 | **0** |
| 通过率 | **100%** |
| 进程退出码 | **0**（`测试结果: PASS ✓`） |
| 全用例 MERE/MARE | 0.00e+00（golden 自比对） |

### 1.2 Real 模式（NPU 执行，本机可用故复跑）

```bash
source .../cann-9.0.0-beta.2/set_env.sh
export ASCEND_CUSTOM_OPP_PATH=.../fused_sgd_opp_install/vendors/custom_nn
export LD_LIBRARY_PATH=.../Ascend/opp/vendors/customize/op_api/lib:$LD_LIBRARY_PATH
rm -rf tests/st/build-real
bash tests/st/run.sh --real
```

| 指标 | 本人实测 |
|------|---------|
| CPU golden 自测 | PASS |
| ST 用例总计 | **15** |
| 通过 | **15** |
| 失败 | **0** |
| 通过率 | **100%** |
| 进程退出码 | **0**（`EXIT_CODE=0`，`测试结果: PASS ✓`） |
| 各 dtype MERE/MARE | fp32/fp16/bf16 全部 0.00e+00，远优于阈值（1.22e-4 / 9.77e-4 / 7.81e-3） |

**逐 dtype 阈值对照（本人实测均 = 0）**：

| dtype | threshold（TEST.md §4 / spec per_dtype） | 实测 MERE/MARE | 判定 |
|-------|------------------------------------------|----------------|------|
| fp32  | 2⁻¹³ = 1.22e-04 | 0.00e+00 | ✅ |
| fp16  | 2⁻¹⁰ = 9.77e-04 | 0.00e+00 | ✅ |
| bf16  | 2⁻⁷  = 7.81e-03 | 0.00e+00 | ✅ |

> 复现了开发工程师汇合报告的 15/15 / MERE=MARE=0 结论，且为本人独立清理重编后跑出，非引用。

---

## 2. 3 处 harness 改动逐条复核

复核目标：判断是否为合理测试工程缺陷修正，是否无意放宽断言 / 掩盖真实精度或功能问题。

### 2.1 改动一：`aclDestroyTensorList` 后二次 `aclDestroyTensor` double-free → 销毁后指针置空

**评价：✅ 合理修正，未弱化断言**

- 根因属实：`aclDestroyTensorList(pList)` 会销毁其内部持有的 `aclTensor`，`cleanup()` 再对同一指针 `aclDestroyTensor` 即 double-free（use-after-free）。这是 ACLNN TensorList 所有权语义的标准陷阱，不是算子/精度问题。
- 修正方式（销毁 list 后将 `pT/gT/mT` 置空，`cleanup()` 仅释放 device 内存）是教科书式正确做法，未触碰任何 golden / 比对 / 断言逻辑（`CompareResults` 阈值、MERE/MARE 判据均原样保留）。
- 修正针对的是 harness 资源管理缺陷，与被测算子行为无关，不掩盖任何真实功能/精度问题。

### 2.2 改动二：退出期 `__cxa_finalize` 二次析构 abort → `_exit(rc)` 规避（ISSUE-003）

**评价：✅ 合理修正，未弱化断言**

- 崩溃发生在**全部用例判定完成、计数打印之后**的 C 运行时静态析构阶段，位于闭源 CANN 库（`libopapi.so`/`libopapi_math.so`）全局 `std::map<ge::DataType,long>` 二次析构，非算子/harness 可根治（ISSUE-003 有 ASan 回溯佐证，归属明确）。
- `_exit(rc)` 前已 `fflush(stdout/stderr)`，`rc = (failed==0 && goldenOk)?0:1` 忠实反映判定结果——**没有把失败伪装成成功**：若有用例失败 rc 仍为 1。stdout 通过/失败计数为权威判据，未被绕过。
- 本人 Real 跑退出码 0 与「15/15 全 PASS」一致，规避未污染判定。合理。

### 2.3 改动三：空 tensor 用例 L0_029/030/031 由单空 list `{{0}}` 改为混合 list `{{0},{4}}`

**评价：⚠️ 合理但存疑（缺陷修正方向正确，但对 TEST.md/CSV 锁定的"纯空 tensor list"边界覆盖有实质弱化，需补测 + spec/TEST 澄清）**

本人做了**独立探针实验**（`/tmp/probe_empty_list/probe.cpp`，直调 `aclnnFusedSgdGetWorkspaceSize`）以核实开发工程师的理由，而非仅采信其说法：

| 探针 | 输入 list | 本人实测结果 |
|------|-----------|-------------|
| A（原 CSV 锁定语义） | 纯单空 tensor list `{{0}}` | **进程 SIGSEGV（exit 139）**，在 `GetWorkspaceSize` 内崩溃，未及打印返回码 |
| B（harness 改后语义） | 混合 `{{0},{4}}` | **exit 0，无崩溃**（空槽 `returns_empty`、有效槽正常） |

结论分两面：

- **修正方向正确**：探针 A 客观证明——纯单空 tensor list 会使 A2/A3 权威 L2 host `MakeContiguousTensorList` 对空 tensor `continue` 后产出空 contiguous list，下发 `l0op::FusedSgd` 取 `[0]` 失败并崩溃。开发工程师给出的 561103/161002 机理与本人实测崩溃一致。故直接把 `{{0}}` 当作 `returns_empty` PASS 用例是**测试设计层面的错误期望**（CSV L0_029/030/031 现状 `(([0],),([0],),([0],),(1,),)` 的期望不成立）。改为混合 list 让用例能跑通、且仍触发空槽 `continue` 路径，是合理的工程处置。

- **但确实弱化了一处锁定覆盖**：TEST.md §2.1 行 60 与 CSV 锁定的语义是「params/grads/x 同为 `[0]` 的**纯空 tensor list**」，其真实意图应是校验算子对"整表仅含空 tensor"这一边界的**行为**。改为混合 list 后，被直接测到的是"混合表里的空槽被跳过 + 有效槽正常"，而"纯空 tensor list 会崩溃/报错"这一真实行为**反而不再被任何 ST 用例断言**——恰恰是本人探针证明会崩溃的场景被从可执行用例中移除了。这属于把一个"暴露真实契约冲突的用例"改成了"绕开冲突的用例"，覆盖意图被稀释。

  ⇒ 判定：**不判 ❌**（精度/功能未被掩盖，混合 list 覆盖的 `returns_empty` 跳过语义忠实、Real 上验证通过；且原用例期望本身是错的），但**记为存疑并附整改建议**：应在 L2（异常用例）**新增一条**「纯单空 tensor list `{{0}}` → 期望 raises_error(161002)」用例，把探针 A 证明的真实行为重新锁进可执行断言，恢复被弱化的边界覆盖。这样"跳过空槽"（L0 混合 list）与"纯空 list 报错"（L2 新增）各归其位，覆盖不留缺口。

---

## 3. spec.yaml vs REQUIREMENTS 冲突 —— 测试视角结论

### 3.1 冲突点

- `spec.yaml:261-263`：`case: 空 Tensor（单个 tensor 元素数为 0，实现中跳过）` / `synthesize: {params.shape: "[0]"}` / `machine_check: {kind: returns_empty}` —— 暗示 `params.shape=[0]` 应 `returns_empty` 成功返回。
- `REQUIREMENTS.md:203-204, 224-226`：`paramsRef/gradsRef` **不支持空 Tensor**；仅 `paramsRef->Size()==0`（**空 TensorList**，即 list 长度为 0）才 no-op 返回 SUCCESS；"单个 tensor 元素数为 0 时跳过（continue）"是 InferShape/tiling 内部行为，**不等价于**"纯空 tensor list 成功返回"。

### 3.2 基于 A2/A3 权威 L2 host 实际行为 + 本人 NPU 探针的结论

**单空 tensor list（list 里只有一个 `[0]` tensor）的期望行为应是「报错」，不是「returns_empty」。** 依据：

1. A2/A3 权威 L2 host `MakeContiguousTensorList` 对空 tensor `continue`，纯空 list 会得到空 contiguous list，`l0op::FusedSgd` 对空 list 取 `[0]` 越界 → 561103/161002。
2. 本人探针 A 实测 `{{0}}` 直接 **SIGSEGV**，客观证明该路径不是"成功返回空"，而是失败路径。
3. REQUIREMENTS「params/grads 不支持空 Tensor」与实测一致，是准确的契约描述。

因此 `returns_empty` 只应绑定到**空 TensorList（`Size()==0`）** 这一情形；`spec.yaml:261` 用 `params.shape=[0]`（=list 内含一个空 tensor）去表达 `returns_empty` 属**语义错标**，与 REQUIREMENTS 及实测算子行为冲突。

### 3.3 是否建议回改 spec.yaml / TEST.md（测试锁定变更，仅建议不擅改）

**建议：是，需回改，但属测试锁定变更，报请主 Agent / 用户裁决后再改。** 具体建议文字如下（供直接采用或裁决）：

- **spec.yaml `boundary_conditions`（当前 261-263 行）**：拆分为两条，消除歧义——
  ```yaml
  - case: "空 TensorList（list.Size()==0，无任何 tensor）→ no-op 成功返回"
    synthesize: {params.tensor_list_size: 0}
    machine_check: {kind: returns_empty}
  - case: "纯空 tensor list（list 仅含 1 个元素数为 0 的 tensor）→ 报错"
    synthesize: {params.shape: "[0]", params.tensor_list_size: 1}
    machine_check: {kind: raises_error, error_type: invalid_empty_tensor}   # 161002
  - case: "混合 list（含空槽 [0] 与有效槽 [n]）→ 空槽跳过、有效槽正常计算"
    synthesize: {params.shapes: "[[0], [n]]"}
    machine_check: {kind: matches_oracle}   # 空槽 returns_empty，有效槽 matches_oracle
  ```
- **TEST.md**：
  - §2.1 行 60 的"空 Tensor（元素数=0，跳过）→ returns_empty"应改述为"**空槽在混合 list 中被跳过**；**纯空 tensor list → raises_error(161002)**"，并把 L0_029/030/031 的落地说明更新为"混合 list（空+有效）"。
  - §5 错误码验收表**新增一行**：`纯单空 tensor list（params/grads 仅含 [0]）→ 161002`，落地为新增 L2 用例（对应 §2.3 整改建议）。
  - §3.1 L0 覆盖描述中"空 tensor `[0]` ×3"注明为"混合 list 中的空槽物化"，避免"纯空 list returns_empty"的旧表述残留造成假阳性覆盖。

> 说明：本人**未修改** spec.yaml / TEST.md 任一字节（测试锁定真值源变更须经审批）。以上仅为建议文字。

---

## 4. 是否触碰 A2/A3

**否。** 本次验收仅执行 ST 编译/运行、读取真值源文档、并在 `/tmp` 下编写一次性只读探针（直调已安装的 ACLNN 接口，不改任何仓内源码）。**未修改** A2/A3 kernel/host/L2 任何业务逻辑，**未修改** A5 kernel，**未修改** ST harness 或 spec/TEST 文档。开发工程师的 3 处 harness 改动均为其已落地内容，本人仅复核未再改动。

---

## 5. 验收判定

| 判定项 | 结果 |
|--------|------|
| C++ ST Mock 通过率 100%（本人复跑 15/15，exit 0） | ✅ |
| C++ ST Real 通过率 100%（本人复跑 15/15，exit 0，各 dtype MERE/MARE=0） | ✅ |
| harness 改动均为合理修正、未弱化精度/功能断言 | ✅（改动 1/2 完全合理；改动 3 方向合理） |
| harness 改动未弱化 TEST.md 锁定覆盖 | ⚠️ 改动 3 弱化了"纯空 tensor list"边界覆盖，未判 ❌（因原期望本身错误、精度未被掩盖），但**须补 L2 用例 + spec/TEST 澄清**恢复覆盖 |

**总体状态：✅ 通过**（迭代一 C++ ST 快速验收达标，15/15×2 模式，精度 0 误差）。附 **1 项测试锁定变更建议**（spec.yaml:261 拆分 + TEST.md §2.1/§5 澄清 + 新增纯空 list L2 用例），须报请主 Agent / 用户裁决后由测试设计环节回改，不擅动。

---

## 6. 产物路径

- 本报告：`/workspace/huangqiang/hq_claude/ops-nn_fusedsgd/optim/fused_sgd/tests/reports/iter1-tester-acceptance.md`
- 独立探针（一次性，`/tmp`，未入仓）：`/tmp/probe_empty_list/probe.cpp`（纯空 vs 混合 list 行为对拍）
- 被复核 harness：`.../optim/fused_sgd/tests/st/test_aclnn_fused_sgd.cpp`
- 关联 issue：`.../optim/fused_sgd/issues/ISSUE-003-cann-cxa-finalize-double-free.md`
