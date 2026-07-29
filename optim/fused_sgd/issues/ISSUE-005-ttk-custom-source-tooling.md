# ISSUE-005 — TTK custom-source op tooling defects (kernel mode)

**状态**: 已修复（本地 + 共享工具改动，待评审）
**发现阶段**: 阶段二↔三之间 · W 任务（白盒 TTK kernel 模式验收 6a/6b）
**影响算子**: fused_sgd（及所有经 `ASCEND_CUSTOM_OPP_PATH` 注册的自定义算子）

## 背景

fused_sgd 无 torch_npu 绑定（aclnn-only），白盒 pytest 合法 SKIP，实质 NPU 覆盖由
TTK kernel 模式（`python3 -m ttk kernel`）承担。首次运行 6a 连续失败，定位到 **两个独立
缺陷**：一个在共享工具 TTK core，一个在本仓白盒生成脚本。

---

## 缺陷 A（共享工具 · TTK core）：custom source 未派生 impl_prefix

**文件**: `ops-test-kit/ttk/core_modules/operator/op_info_keeper.py` · `_derive_op_source`

**现象**: 6a 报 `Failed to load operator function for fused_sgd: No module named 'impl.dynamic'`，
随后 `DYN_OPERATOR_NOT_FOUND`，但因该错误被归为 fake_fail 过滤，`STATUS` 反而假 PASS。

**根因**: `_derive_op_source` 仅对 `source_type == "vendor"` 派生
`impl_prefix = vendor_name + "_"`；经 `ASCEND_CUSTOM_OPP_PATH` 加载的算子
`source_type == "custom"` 且 `vendor_name` 恒为 ""，故 impl_prefix 保持空，模块路径被
拼为 `impl.dynamic.fused_sgd`（内建包），而真实包是 `custom_nn_impl.dynamic.fused_sgd`。
`_env.py` 已把 custom tbe 目录加入 sys.path，故只差前缀派生。

**修复**（已应用，git 可追溯，仅影响此前 100% 失败的 custom 分支，不改 vendor/builtin 行为）:
```python
impl_prefix = ""
if source_type in ("vendor", "custom"):
    if not vendor_name:  # custom 也位于 vendors/{name}/ 下，从路径派生
        marker = os.sep + "vendors" + os.sep
        if marker in config_file_path:
            vendor_name = config_file_path.split(marker)[1].split(os.sep)[0]
    if vendor_name:
        impl_prefix = vendor_name + "_"
```

**⚠️ 共享工具改动**: `ops-test-kit` 为跨算子共享测试工具，此为其 core 的行为修正。
需工具 owner 评审后合入（当前已 git-tracked，`git diff` 可查，可回退）。

---

## 缺陷 B（本仓 · 白盒生成脚本）：output_inplace_indexes 未按 flat 展开

**文件**: `tests/whitebox/ttk_extract_case_info.py`

**现象**: impl_prefix 修复后，多张量用例（tensorNum>1）报
`RuntimeError: Dynamic output with partial inplace inputs.`（tensorNum=1 恰好正常）。

**根因**: TTK 约定 `output_inplace_indexes` 为 **tensor-list 展开后的 flat 输入下标**
（`testcase_op.py:186` 注释）。生成脚本误写 list 级 `(0,1,2)`。CSV 预置该列时 TTK 跳过
`_auto_set_inplace_indexes` 的展开，直接 verbatim 使用 → 3N 个输出子张量只有 3 个被别名，
单个输出 list 内部分子张量 inplace、部分否 → partial 报错。

**修复**（已应用，本地产物）: 生成脚本按 N=params 子张量数产出
`tuple(range(3*N))`（params/grads/x 三 inplace list 展平，grad_scale=input flat 3N 不别名）。
N=1 退化为 `(0,1,2)`，与原正常用例一致。low/full 两 CSV 已重生成。

---

## 验证

- 6a 单例（fp16, N=1）：真实 NPU 动态编译+发射，DYN_PERF 2.529µs，
  DYN_GOLD 100%/100%/100%，PRECISION_STATUS PASS，tiling key 0。
- case00000（N=37, 111 子张量）：全部 111 项 golden 100%，STATUS/PRECISION PASS。
- 6b 全 19 low 用例：编译 STATUS 全 PASS，17/19 PRECISION PASS（余 2 见 ISSUE-006）。
- 观测 dyn_tiling_key 集合 = {0}，与白盒 Task D 契约（tiling key 恒 0）一致。

## 附：skill 脚本 null 安全修正（相关）

`ascendc-whitebox-design` 的 `generate_test_design.py:314`：
`operator_model.get("torch_npu_api_exposure", {})` → `... or {}`，
避免 `torch_npu_api_exposure=null`（fused_sgd 即为 null）时下游 `.get` 抛错。已应用，属 skill 脚本健壮性修正，供 skill owner 知悉。
