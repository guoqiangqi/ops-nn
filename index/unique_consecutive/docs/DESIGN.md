# UniqueConsecutive Golden/ACLNN/E2E 通路补齐 — 方案设计

> 真值源：docs/REQUIREMENTS.md（三类入口参考域）。布局对齐 `index/unique` 已交付模式（!11148/!12141）。

## 1. 总体结构

```
index/unique_consecutive/tests/
├── assets/golden.py                              # 重构：三类 TestSpec + 共享 Torch 核心 + third_party
├── st/arch35/
│   ├── ttk_kernel_unique_consecutive_st.csv      # 保留现有 Kernel 用例（不动）
│   ├── ttk_aclnn_unique_consecutive_st.csv       # 新增 ACLNN 用例
│   └── ttk_torch_eager_unique_consecutive.csv    # 新增 E2E 用例
```

不改动 `op_host/`、`op_kernel/`、`op_api/`（产品代码零改动；Golden 专项）。

## 2. golden.py 设计

### 2.1 注册结构

```python
__golden__ = {"kernel": {"unique_consecutive": "unique_consecutive_golden"}}  # 保留（老式兼容）

__spec__ = {
    "unique_consecutive": "UniqueConsecutiveKernelSpec",       # Kernel/GEIR（CSV op_name）
    "aclnnUniqueConsecutive": "UniqueConsecutiveAclnnSpec",    # ACLNN（CSV api_name）
    "torch.unique_consecutive": "UniqueConsecutiveTorchSpec",  # E2E（CSV api_name）
}
```

依据（TTK 源码核实）：`get_plugin_function` TestSpec 优先于 `__golden__`；Kernel golden 走 `__call_custom_golden_func`（`golden_func(*input_arrays, **kwargs)`，签名不变则行为不变）；ACLNN golden 走 `_call_custom_golden`（ParamPlan 按 C header 顺序绑定，输出张量参数以 None 占位传入）；E2E golden 走 `_call_plugin_with_plan`（按 torch API 签名绑定，结果经 `result_to_numpy` 展开 tuple）。

### 2.2 共享 Torch 核心（GOLDEN.05 迁移）

```python
def _grouped_starts(counts_t):          # torch: starts = counts.cumsum(0) - counts
def _reference_consecutive(tensor, *, return_inverse, return_counts, dim=None):
    """torch.unique_consecutive 直算 + 段首 gather 保位（torch 输入：ACLNN/E2E）。"""
```

- 分组/计数/逆索引全部由 `torch.unique_consecutive` 计算；段首索引用 **Torch** `cumsum - counts`（替代现有 NumPy `concatenate(([0], cumsum[:-1]))`），仅在最终 gather 原数组处保留 NumPy 索引桥接（Kernel 路径需从 ml_dtypes 原数组取值保 bf16 NaN payload/大整数位）。
- Kernel 路径：`flat[starts_t.numpy()]` —— starts 转 numpy 仅作索引容器；y 的值与 dtype 仍从原数组 gather（保位策略为 !11148 既定能力，不重写）。
- ACLNN/E2E 路径：直接消费 `torch.unique_consecutive` 返回值（其 values 即段首原值，位保真）；CPU torch 对 bfloat16/复数的支持在验证阶段实测，若缺失则在该核心内做显式 dtype 适配层并记录。

### 2.3 三个 Spec 类

| 类 | golden 签名 | 输入/输出 | 关键合同 |
|----|------------|----------|---------|
| `UniqueConsecutiveKernelSpec` | `(x, *, return_idx=False, return_counts=False, axis=1000, **kwargs)` | numpy → [y, idx, count] | 与现 `__golden__` 完全同签名（行为兼容）；axis≠1000 / return_idx=True 显式报错（Kernel 拒绝域）；out_idx∈{3,9} 决定 idx/count dtype；空输入三空数组；关闭 count 时 (1,) 占位（Kernel 合同，注释明确"值无定义"） |
| `UniqueConsecutiveAclnnSpec` | `(selfT, returnInverse, returnCounts, dim, valueOut, inverseOut, countsOut, **kwargs)` | torch → [values, inverse, counts] | dim=1000 哨兵→torch dim=None；dim≠1000 传真实 dim；returnInverse/returnCounts=False 的槽位返回 **None**（TTK compare 对 None golden 判 SUPPRESSED，即"关闭开关无参考值不比较"——ACLNN 合同）；True 槽位返回真实结果；countsOut 保留容量 view 时按 unique 既定模式 pad（实测确认后启用） |
| `UniqueConsecutiveTorchSpec` | `(input, return_inverse=False, return_counts=False, dim=None, **kwargs)` | torch → tuple(1~3 元) | 返回结构与被测 API 对齐（1 + inverse + counts 个元素）；dim=None/指定均支持；NPU 分支经 op-plugin 落 aclnnUniqueConsecutive |

tolerance（三类共用基类 `UniqueConsecutivePrecisionSpec`）：全部 dtype `{"standard": "binary_equal"}`（值复制型算子，整数精确、浮点位保真；无算术 promotion，避免 unique 报告中指出的 dtype 依赖问题）。

### 2.4 third_party（GOLDEN.13）

```python
class UniqueConsecutiveTorchCompetitor:   # E2E：native torch.unique_consecutive 直调
class UniqueConsecutiveAclnnCompetitor:   # ACLNN：同上，包装 ACLNN 参数名（self/returnInverse/returnCounts/dim）
class UniqueConsecutiveKernelCompetitor   # Kernel：numpy→torch 桥接后 native 调用
```

- 声明于各 Spec 的 `third_party = {"torch": ...}`；native 直调、无 cast/copy/pad（对齐 unique 交付的 competitor 约定）。
- 执行通路：TTK remote XPU endpoint（本机无 endpoint → cross_check 不作为主标准）；**本地验证** = ① `get_spec_attr(key, "third_party")` Loader 命中 ② 竞品类本机 CPU 直调数值自证。GPU 执行记"待验证"（无 CUDA 设备，如实记录）。

### 2.5 customize_inputs（模式化语义输入）

按 `testcase_name` 关键字注入（对齐 unique 模式）：`order_pattern`（相邻/非相邻重复）、`signed_zero`（±0 序列）、`nan_seg`（NaN 连续段）、`large_integer`（int64/uint64 >2^53 边界）、`empty`（空输入）。三类 Spec 共用一份实现（numpy/torch 各自适配入参类型）。

## 3. 用例设计

### 3.1 ACLNN CSV（ttk_aclnn_unique_consecutive_st.csv）

表头：`testcase_name,api_name,tensor_view_shapes,tensor_dtypes,tensor_formats,output_tensor_indexes,input_data_ranges,attributes,...`（对齐 unique ACLNN CSV）。

- 张量顺序（C header）：self, valueOut, inverseOut, countsOut；`output_tensor_indexes="(1, 2, 3)"`。
- 容量 shape：flatten——三输出均 (N,)；dim=d——valueOut 为输入去掉 dim 维的容量（如 (a,b,c) dim=1 → (a,b,c)），inverseOut (b,)，countsOut (b,)。
- dtype：valueOut 同 self；inverse/counts int64（另置 int32 用例对 AiCore out_idx 分支）。

**用例分组**（每组均记录派发预期）：

| 组 | 覆盖 | 预期派发 |
|----|------|---------|
| A：AiCore 域 | 11 dtype（int8/16/32/64、uint8/16/32/64、fp16、bf16、fp32）× {returnCounts T/F} × dim=1000；空输入；int32 counts | 本目录 arch35 kernel |
| B：AICPU 域-属性 | returnInverse=True（flatten + dim）；dim=0/1/-1 指定；returnInverse+returnCounts 同开 | AICPU（单列归属，不属本 kernel 交付域） |
| C：AICPU 域-dtype | float64、bool、complex64/complex128 | AICPU（同上；不支持时如实记录错误信息） |

### 3.2 E2E CSV（ttk_torch_eager_unique_consecutive.csv）

表头对齐 unique E2E CSV（`testcase_name,api_name,tensor_view_shapes,tensor_dtypes,tensor_formats,attributes,input_data_ranges,precision_tolerances,absolute_precision,remark`）。

- api_name=`torch.unique_consecutive`；attributes：`{'return_inverse':…, 'return_counts':…, 'dim':…}`（dim 缺省=None；coerce_value 支持 None）。
- 覆盖：Group A dtype 域（11 种）× 开关组合（4 种）× dim（None/0/1/-1）；模式化输入（order_pattern/signed_zero/nan_seg/large_integer/empty）经 customize_inputs 注入。

### 3.3 Kernel CSV

现有 `ttk_kernel_unique_consecutive_st.csv` 保留不动（已覆盖 dtype×开关×空输入×shape-unknown）。其 golden 数值正确性由重构后 Spec 回归保证（同签名替换，NPU 重跑抽样回归）。

## 4. 关键机制决策（源码依据）

| 决策 | 依据 |
|------|------|
| ACLNN 关闭开关槽位 golden 返回 None | comparison.py L64：`golden is None → SUPPRESSED`（pass）；unique 交付同款 |
| Kernel 关闭 count 时 (1,) 占位 | Kernel 合同（CopyOutShape DIM0=1，值无定义，仅 shape 描述参与比较）——两通路合同不同，不得互套 |
| 不修改 CheckSupport/tiling | 产品代码零改动；Kernel 拒绝域（axis/return_idx）保持 |
| tolerance 全 binary_equal | 值复制算子；避免 arithmetic tolerance 的 float64 promotion 副作用（unique 报告教训） |
| 动态输出比较依赖 aclGetViewShape resize | npu/op_api/comparison.py `_build_torch_view`：ret_v_shape≠CSV 容量 shape 时 resize_；实测确认 |
| Kernel shape-unknown standards 重解析 | npu/op/profiling.py L359：`output_shape_unknown_indexes` 时重新 resolve（旧 NOTE 问题在当前版本已有处理路径，须实测复现确认） |

## 5. 验证方案（分四层，全部留证据）

1. **CPU 数学验证**（先于任何 TTK 运行）：小规模手算样例（含 [1,1,2,2,1]、NaN 段、±0、大整数、空输入）核对 `_reference_consecutive` 与共享核心；与官方 `torch.unique_consecutive`（CPU 2.7.1）独立对照。
2. **注册/Loader 验证**：`get_spec_attr` 三 key 逐属性命中（golden/tolerance/third_party/customize_inputs）；CSV `--validate` 全通过。
3. **NPU 实测**（Ascend950PR）：`ttk kernel`（回归现有 CSV 抽样）→ `ttk aclnn`（A/B/C 组）→ `ttk e2e`；记录逐输出 precision/PASS、派发（AiCore/AICPU，从日志 OP_LOGW 判据核对）、dtype 前后一致。
4. **比较器自检（防漏比较假通过）**：对单一输出加超容差扰动 / 删除 / 交换输出 → 必须报 FAIL；golden None 槽位与 Kernel (1,) 占位行为分别核验。

**待确认项（实测后记录，不预判）**：TTK 当前版本 Kernel 多输出 shape-unknown 比较是否达到值判定；ACLNN countsOut 容量 view 是否需要 pad；E2E 可变 tuple 收集对齐；CPU torch 对 bf16/complex 的 unique_consecutive 支持。

## 6. 风险与回退

- 若 E2E NPU 分支对某 dtype 未注册适配 → 记录错误信息与派发缺口，用例标注 `is_enabled` 保持但报告归类"设备/框架不支持"，不删用例不放宽比较。
- 若 ACLNN AICPU 域在某组合报错 → 区分"参数拒绝（ACLNN 层）"与"执行失败"，前者属合同外，从用例集移到记录区。
- golden 重构若与现有 `__golden__` 行为有数值回归差异 → 以手算样例定位，禁止以"DUT 输出一致"为通过依据（禁止 DUT 自比较）。
