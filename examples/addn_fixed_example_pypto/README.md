# AddnFixedExamplePypto

N 元加法（N 个张量逐元素求和）的 PyPTO 版本，采用**固定输入**接口：把 N 个张量按行堆成一个
连续 `[N, cols]` 张量，运行期对 N 行求和，**不声明** `ParamType(DYNAMIC)`、也不需偏移表。

这是 `addn_example_pypto`（端口级变长 `ParamType(DYNAMIC)`）的对照实现，用于比较两种
"运行期可变输入个数"的落地方式。

## 接口

- 输入 `x`：连续张量 `[N, cols]`，第 i 行即第 i 个待求和张量（REQUIRED，固定）；
- 输出 `y`：`[1, cols]`，逐元素求和结果。

kernel（`op_kernel/addn_fixed_example_pypto.py`）把 `x` 视作 `[N, cols]`，按行 `pl.load(..., [i, 0])`
累加；`count`/`cols` 来自 tiling。**同一份编译产物**可应对任意 `N`（有界）。

> 对照：`addn_example_pypto` 把 `x` 声明为 `DYNAMIC`（运行期变长端口，框架以
> `folded_with_desc` 描述符传递），kernel 用 `dynamic_input_ptr` 解码描述符取第 i 个张量。
> 本算子则把 N 个张量堆成一个连续 `[N, cols]` 张量，走**固定端口 + 运行期按行求和**，不依赖描述符。

## 编译

```bash
source <ascend-toolkit>/set_env.sh
bash build.sh --pkg --ops=addn_fixed_example_pypto --soc=ascend950
```

## 调用说明

aclnn 接口由算子定义自动生成，头文件 `aclnn_addn_fixed_example_pypto.h`，两段式接口
`aclnnAddnFixedExamplePyptoGetWorkspaceSize` 与 `aclnnAddnFixedExamplePypto`。

<table><thead>
  <tr><th>调用方式</th><th>调用样例</th><th>说明</th></tr></thead>
<tbody>
  <tr>
    <td>aclnn调用</td>
    <td><a href="./examples/test_aclnn_addn_fixed_example_pypto.cpp">test_aclnn_addn_fixed_example_pypto</a></td>
    <td>参见<a href="../../docs/zh/invocation/quick_op_invocation.md">算子调用</a>完成算子编译和验证。</td>
  </tr>
</tbody>
</table>

```bash
bash build.sh --pkg --soc=ascend950 --ops=addn_fixed_example_pypto -j16
./build_out/cann-ops-nn-*linux*.run
bash build.sh --run_example addn_fixed_example_pypto eager cust --vendor_name=custom --soc=ascend950
```

预期输出：`x` 的 4 行全为 1，`result` 为 4。
