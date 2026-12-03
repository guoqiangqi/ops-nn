# INTrainingUpdateGrad Ascend 950 边界测试

`ttk_kernel_in_training_update_grad_st.csv` 是现有 Kernel 冒烟用例。`ttk_kernel_in_training_update_grad_edge_st.csv` 用于单独执行边界补充测试。以 `tests/assets/golden.py` 作为参考插件。执行时记录 CANN 版本、TTK 版本、实际输入 dtype/format、TilingKey 和阶段结果。

| 场景 | 用例证据 |
| --- | --- |
| 非有限值 | 两个 `_nonfinite` 用例分别使用 FLOAT32 和 FLOAT16。插件固定在 `dy/x` 的前三个元素注入 +Inf、−Inf、NaN。检查输入 dump，确认这三个特殊值实际到达被测入口。 |
| 次正规数 | 两个固定值用例分别使用最小正 FLOAT32 和 FLOAT16 次正规数，区分它们与 `finfo.tiny` 对应的最小正正规数。检查输入 dump，设备输出以实际浮点运算结果和判据记录。 |
| D=1024 和较大输入 | 显式选取 D=1024、H=32、W=33 的 FLOAT16 用例。每个数据输入有 17,301,504 个元素，归约非空。应从 TilingKey 确认 Stream 路径，执行前评估设备与参考计算内存。该用例不作为 2³¹、4G 元素或 4GiB 边界的能力证明。 |
| 动态空归约 | 两组历史情况以混合动态标记的直接 InferShape 回调复核，执行期由 ReduceEmpty Tiling 复核。图引擎初始化失败单独记录，只有成功初始化后进入编译和实际执行的结果才能写成设备证据。 |

## 异常拒绝与派生输出

| 场景 | 期望阶段和证据 |
| --- | --- |
| `dy` 使用不支持的主存储格式 | 正常 GE 构图可能先处理或拦截格式。直接调用 Tiling 时设置 `dy` 的 storage format 为 `FRACTAL_NZ`，保持 origin format 合法，预期 `GRAPH_FAILED` 和算子诊断 `EZ0017`。 |
| 错误输入 dtype、秩、形状 | 从相应 InferShape、InferDataType 或 Tiling 回调状态和诊断确认。记录来源，区分框架拦截与实际进入算子检查。 |
| 输出 dtype 或 shape 不符合 R3/R6 | GE 图中核查派生值为 FLOAT32 和 `[N,1,C1,1,1,C0]`。EX-S4/EX-S8 等错误输出描述符只作为直接 Tiling 的防御性回调测试，在 GE 图中不算调用方提供的非法输入。 |

错误码记录应把算子诊断与公开 GE/ACL 接口返回状态分列，不能用一个通用兜底代表多个失败阶段。
