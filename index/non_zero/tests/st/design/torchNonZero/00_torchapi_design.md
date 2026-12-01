# NonZero torch 通路（PTA 接口层）ST 设计总览

## 1. 承载形态

**TTK framework_api（e2e-torch）通路 CSV**（`python3 -m ttk e2e -i ttk_torchapi_non_zero_*_st.csv`）。
依据（文件:行号）：
- `ttk/core_modules/framework_api/testcase.py:74` — `api_name` 为 STRING 身份头，直接写 torch 全限定名；
- `ttk/core_modules/framework_api/torch/api_loader.py:55-62` — `load_api` 按 `__import__('torch')` + 属性遍历解析 `torch.nonzero`；
- `ttk/core_modules/framework_api/info_keeper.py:41` — 经 `adapter_for_api_name(api_name).extract_params(api_name)` 解析出重载签名（实测 1 个：input + out + as_tuple）；
- `ttk/core_modules/aclnn/testcase.py:912` — aclnn 通路 `OpApiInfoKeeper().has_api(self.api_name)` 校验 api_name，而 `ttk/core_modules/aclnn/info_keeper.py:236-241` 的注册 key 来自头文件 `aclnnXxxGetWorkspaceSize` 函数名且必须 `startswith("aclnn")`（:240），`torch.nonzero` 不可能命中 → aclnn CSV 不承载 torch API；
- `ttk/core_modules/framework_api/golden.py:16,290-356` — e2e golden 四级回退（CSV golden_api 列 → e2e 插件 → 同 API NPU → 同 API CPU）；NonZero 仓 `tests/assets/golden.py` 无 `__spec__` → 走 Priority 4 CPU 同名 `torch.nonzero` 兜底。

## 2. 接口事实

- aten schema（TTK 实测解析）：`torch.nonzero(input, *, as_tuple=False, out=None)`。
- NPU dtype（aclnnNonzero.md，Atlas A2/A3，剔除 UINT16/UINT32/UINT64）：BOOL、INT8、UINT8、INT16、INT32、INT64、FLOAT16、BFLOAT16、FLOAT、DOUBLE（10 种）。
- out：INT64，2 维 [N, D]；非连续输入 √；输入 rank 0-8。
- **PTA 分发（lead 自 op-plugin 源码核实）**：
  - `torch.nonzero` 直调最终走 **aclnnNonzero V1**（nonzero/nonzero_out 均 EXEC aclnnNonzero，NonzeroKernelNpuOpApi.cpp:49 EXEC_NPU_CMD_SYNC；:63 DO_COMPATIBILITY(aclnnNonzero, acl_op::nonzero_out) 老包回退）；
  - **V2 只被高级索引内部依赖使用**（AdvancedIndex.cpp:328 flag_aclnn ? npu_nonzero_aclnn(aclnnNonzeroV2 + aclGetViewShape 精确 resize) : npu_nonzero_aclop），V2 的 PTA 覆盖点是"作为 index 系算子的内部依赖"，直调用例标注 V1。

## 3. PTA 特有覆盖点（按分发优先级）

| 优先级 | 覆盖点 | 用例 |
| --- | --- | --- |
| P0 | aclnnNonzero **V1** 直调主链路（EXEC_NPU_CMD_SYNC） | 全部 L0/L1 直调用例（as_tuple=False 默认形态） |
| P0 | out= 输出参数位（PTA 直调 V1 的 out 通道） | L0_023~025、L1 out×dtype 10 条（全非零数据 + out 精确匹配 [N,D]，规避 TTK 不可 resize storage） |
| P1 | as_tuple=True/False 分支（True → D 个一维输出） | L0_021~022、L1 as_tuple×dtype 10 条 |
| P1 | 兼容回退路径（老包 aclnnNonzero 缺符号 → acl_op::nonzero_out，:63） | 上板环境属性触发，用例层不构造；归档标注（语义等价） |
| P2 | A2/A3 按实际 N 传 out 的 6 dtype（id8） | out×dtype 用例含 BOOL/F16/BF16/FLOAT/INT8/UINT8 |
| P2 | NPU 不支持 dtype（UINT16/32/64）——NonZero 直调 EXEC aclnnNonzero 无 fast-route 分流，aclnn 层报错（161002 口径）预期较强，仍待上板确认 | L2_001~003（CPU 亦无 nonzero_count_cpu 实现，双端预期执行 FAIL，归档校验用例） |
| P3 | aclnnNonzeroV2（高级索引内部依赖） | 直调用例不标注 V2；V2 覆盖归 index 系算子（AdvancedIndex）PTA 用例，本批不涉及 |

## 4. 129/133 场景清单适用性对照（PTA 层）

| 场景组 | 适用性 | 说明 |
| --- | --- | --- |
| Rank 0-8 | 涉及 | L0 rank 0-8 全覆盖；L1 dtype×rank 组合 |
| Rank >8 | 不涉及 | aten/aclnn 均限 0-8 维（aclnnNonzero.md 维度 0-8） |
| 空/单元素/小/中 shape | 涉及 | 空张量 3 形态、(1,)、(1,5,1)、中 shape numel≤65536 |
| 大/超大 shape | 不涉及（用例层不构造） | 遵循数据准备 OOM 约束；id9 int32 维度上限以文档归档 |
| dtype 10 种 | 涉及 | NPU 支持列表全覆盖（L0/L1） |
| UINT16/32/64、complex、fp8 等 | 不涉及（L2 标注） | NPU 不支持；complex/fp8 无 aclnn 通路 |
| ND 格式 | 涉及 | torch 通路张量恒 ND |
| FRACTAL_NZ 等排布 | 不涉及 | PTA 层无排布概念（torch 语义张量） |
| 数值边界（inf/nan/±0/极值/全零） | 涉及 | L1 数值边界 36+ 条（inf/nan 判非零、±0 判零、类型极值） |
| 含零长度维度、多输入、TensorList | 部分涉及 | 含零长度维度 ✓；非 TensorList 算子（多输入/TensorList 不适用） |
| 输入 dtype/shape 不一致 | 不涉及 | 单输入算子 |
| 非连续/offset | 涉及 | stride 视图、转置布局、storage offset（普通张量槽，可表达） |
| 输出 shape/dtype 关系 | 涉及 | out [N,D] INT64；as_tuple D 个 (N,) |
| golden oracle | 涉及 | CPU 同名 torch.nonzero 兜底（Priority 4） |
| 异常/诊断 | 涉及（L2） | dtype 越界（预期 161002，待上板确认）、as_tuple+out 互斥（RuntimeError 预期） |
| GEIR 动态 shape | 不涉及 | e2e/torch 通路无动态 shape 声明（kernel/geir 通路另行覆盖） |
| 正交组合覆盖 | 涉及 | dtype×rank、dtype×数值边界、dtype×非连续、dtype×as_tuple、dtype×out |

## 5. golden 链路

CSV `golden_api` 列留空 → `generate_golden` 四级回退：
1. CSV golden_api 列：未指定；
2. e2e 插件（`SpecResolver("torch.nonzero", "e2e", plugin_path)`）：NonZero 仓 `tests/assets/golden.py` 无 `__spec__` 注册 → 未命中；
3. 同 API 跑 NPU：无 NPU 环境跳过；
4. **同 API 跑 CPU（命中）**：`torch.nonzero` CPU 实现，与被测同 API 同语义（V2 转置语义问题不影响本通路——torch.nonzero 即 PTA 入口）。

## 6. 产物清单

- `testcases/ttk_torchapi_non_zero_l0_st.csv`（32 条）
- `testcases/ttk_torchapi_non_zero_l1_st.csv`（168 条）
- `testcases/ttk_torchapi_non_zero_l2_st.csv`（4 条）
- `design/torchNonZero/03_参数定义.yaml` ~ `09_coverage_report.md`（skill 工作链 03→07 + 生成器 08 + 覆盖报告 09）

## 7. 本地校验结论

- `--validate`：L0 32/32、L1 168/168、L2 4/4 全部 valid。
- `--backend cpu` 实跑：L0 32/32 PASS；L1 抽样（数值边界段 44 条）44/44 PASS；L2 0/4（4 条均为预期失败：uint16/32/64 CPU 无 nonzero_count_cpu 实现、as_tuple+out 互斥 RuntimeError——TTK 无机器断言列，预期错误见 final_report）。
