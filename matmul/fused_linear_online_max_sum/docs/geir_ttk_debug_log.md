# FusedLinearOnlineMaxSum GEIR 通路调试记录

## 问题现象

执行 `python3 -m ttk geir` 全部 10 个用例 FAIL，输出全零。

## 调试过程

### 第一层：GEIR 模板多输出图连接断裂

**现象**: GE 日志 `Op Node_Output doesn't have data input 0-5, type = NetOutput`，RunGraph 返回 SUCCESS 但 `output_tensors` 为空（`num_outputs=0`）。

**根因**: TTK geir 模板 `geir_op_template.cpp.j2` 第 533-534 行用 `output_ops.push_back(op_inst)` 传入整个 Operator。对多输出算子（6 个输出），GE 无法推断该连接哪个输出，NetOutput 节点数据锚点悬空。

**修复**: `vector<Operator>` → `vector<pair<Operator, AscendString>>`，逐输出名 `push_back({op_inst, AscendString("out_name")})`。使用 `AscendString` 重载（非 deprecated 的 `string` 重载）。

**文件**: `/home/l00800336/ops-test-kit/ttk/core_modules/geir/templates/geir_op_template.cpp.j2`

### 第二层：RunGraph 不填充输出 Tensor

**现象**: 图连接正确（`SetOutputs Success, NetOutputs: (op1:0;...;op1:5)`），但 `RunGraph` 后 `output_tensors` 为空。

**根因**: 当前版本 GE 的 `Session::RunGraph` 要求调用方预分配输出 Tensor（TensorDesc + 数据缓冲区）。

**修复**: 在 RunGraph 前添加预分配循环：
```cpp
for (size_t oi = 0; oi < outputs_cfg.size(); oi++) {
    // ... 构造 TensorDesc ...
    Tensor otensor;
    otensor.SetTensorDesc(odesc);
    size_t out_bytes = ShapeSize(oshape) * GetDataTypeSize(odt);
    uint8_t* obuf = new uint8_t[out_bytes];
    memset(obuf, 0, out_bytes);
    otensor.SetData(obuf, out_bytes);
    delete[] obuf;
    output_tensors.push_back(otensor);
}
```

**文件**: 同上模板文件

### 第三层：bfloat16 golden 转换和 None 输出处理

**现象**: bfloat16 用例（L0_004, L1_007）golden 生成报错 `can't convert np.ndarray of type ml_dtypes.bfloat16`；L0_004（optional 输出为 None）报错 `Use () not None as shape arguments`。

**根因**:
- `torch.from_numpy(input)` 在 input 为 bfloat16 numpy 数组时失败（torch 不支持直接 from_numpy bfloat16）
- `vpl.to(input_t.dtype).numpy()` 在 bfloat16 时失败（torch bfloat16 无法直接转 numpy）
- `results.append(None)` 导致 TTK 框架 `numpy.ones(None, ...)` 失败

**修复**:
- 新增 `_from_numpy(arr)`: numpy bfloat16 → torch（通过 int16 view 中转）
- 新增 `_to_numpy(tensor)`: torch bfloat16 → numpy（通过 int16 view 中转）
- `results.append(None)` → `results.append(np.array([], dtype=np.float32))`
- CSV 中 L0_004 的 None shape → `(0,)`

**文件**:
- `tests/assets/geir_fused_linear_online_max_sum_golden.py`
- `tests/assets/kernel_fused_linear_online_max_sum_golden.py`
- `tests/assets/geir_fused_linear_online_max_sum.csv`
- `tests/assets/kernel_fused_linear_online_max_sum.csv`

### 第四层：算子缺少 InferShape 注册

**现象**: 图构建正确，但 RunGraph 返回 SUCCESS 且输出全零，plog `Dispatch count: 0`。

**根因**: FusedLinearOnlineMaxSum 算子没有 `IMPL_OP_INFERSHAPE` 注册，GE 图编译时无法正确推断输出 shape。

**修复**: 新建 `op_host/fused_linear_online_max_sum_infershape.cpp`，注册 InferShape 和 InferDataType：
- InferShape: 从 input(M,K)/weight(N,K)/target(M,) 推导 6 个输出 shape
- InferDataType: out[0-2]=float32, out[3]=uint8, out[4]=同target, out[5]=同input
- `IMPL_OP_INFERSHAPE(FusedLinearOnlineMaxSum)` 注册到 `Ops::NN::MatMul` 命名空间

**文件**: `op_host/fused_linear_online_max_sum_infershape.cpp`（239 行）

### 第五层：libcust_opsproto_rt2.0.so 链接器丢弃静态注册符号

**现象**: InferShape 文件编译通过（object 文件含符号），但 `.so` 中找不到 `op_impl_register_infershape_FusedLinearOnlineMaxSum`。

**根因**: CMake 链接命令对 `.o` 文件未使用 `--whole-archive`，`IMPL_OP_INFERSHAPE` 宏展开的全局对象被链接器当作未引用符号丢弃。

**修复**: 手动重新链接 `libcust_opsproto_rt2.0.so` 和 `libcust_opmaster_rt2.0.so`，对 `.o` 文件列表添加 `-Wl,--whole-archive ... -Wl,--no-whole-archive`。

**影响文件**:
- `libcust_opsproto_rt2.0.so`（含 InferShape 注册）
- `libcust_opmaster_rt2.0.so`（含 Tiling 注册）

### 第六层（最终根因）：CANN 安装只有 stub 版 GE 库

**现象**: `aclgrphBuildInitialize` 返回 100039，GE 日志报错：
```
[ERROR]: stub library libgraph or libge_compiler cannot be used for execution,
please check your environment variables and compilation options to make sure
you use the correct library.
```

**根因**:

| 库 | 大小 | 状态 |
|----|------|------|
| `libge_compiler.so` | 34KB | stub |
| `libge_runner.so` | 51KB | stub（导出 Session API 但不调用 PluginManager） |
| `libgraph.so` | 2.2MB | stub |
| `libgraph_base.so` | 7.9MB | 含 PluginManager 但不导出 Session API |

stub 版 `libge_runner.so` 导出了完整的 Session/GEInitialize API（可链接、可调用），但内部不加载 opskernel 插件（`libfe.so`/`librts_engine.so`）、不加载 vendor tiling 库（`libcust_opmaster_rt2.0.so`）、不加载 vendor opsproto 库（`libcust_opsproto_rt2.0.so`）。所有 Session 操作（AddGraph/CompileGraph/RunGraph）返回 SUCCESS 但不做实际工作。

plog 确认：task launch 到 stop 仅 2.5ms，`Dispatch count: 0`，无 kernel 下发到设备。

**为何 ACLNN 通路正常**: ACLNN 通路使用 `aclnnFusedLinearOnlineMaxSum` API → ACLNN runtime → 设备执行，完全绕过 GE Session，不依赖 `libge_compiler.so`。

**为何 B_001（空 shape）PASS**: 空 shape 输出的 golden 也全为零，与全零输出匹配。

## 修复总结

### 已修复（6 层）

| 层级 | 问题 | 修复 | 效果 |
|------|------|------|------|
| 1 | 多输出图连接断裂 | `vector<pair<Operator, AscendString>>` | NetOutput 数据边建立 |
| 2 | RunGraph 不填充输出 | 预分配 output_tensors | `num_outputs=6` |
| 3 | bfloat16 golden 转换 | `_to_numpy`/`_from_numpy` 辅助函数 | golden 生成 10/10 |
| 3 | None 输出崩溃 | `np.array([], dtype=np.float32)` | L0_004 不再 ERROR |
| 4 | 缺少 InferShape | 新建 infershape.cpp | GE 图编译正确 |
| 5 | 链接器丢弃注册符号 | `--whole-archive` 重新链接 | 符号保留在 .so 中 |

### 未解决（环境层面）

| 层级 | 问题 | 解决方案 |
|------|------|---------|
| 6 | CANN stub GE 库 | 安装完整 CANN runtime 包（含非 stub `libgraph.so`/`libge_compiler.so`） |

或框架改造：GEIR 模式改用 ACLNN API 执行算子（绕过 GE Session）。

## 修改文件清单

### ops-nn 仓库

1. `matmul/fused_linear_online_max_sum/op_host/fused_linear_online_max_sum_infershape.cpp` — 新建，InferShape + InferDataType 注册
2. `matmul/fused_linear_online_max_sum/tests/assets/geir_fused_linear_online_max_sum_golden.py` — bfloat16 转换 + None 处理
3. `matmul/fused_linear_online_max_sum/tests/assets/kernel_fused_linear_online_max_sum_golden.py` — 同上
4. `matmul/fused_linear_online_max_sum/tests/assets/geir_fused_linear_online_max_sum.csv` — L0_004 None shape → (0,)
5. `matmul/fused_linear_online_max_sum/tests/assets/kernel_fused_linear_online_max_sum.csv` — 同上

### ops-test-kit 仓库

6. `ttk/core_modules/geir/templates/geir_op_template.cpp.j2` — 多输出图连接 + output_tensors 预分配
