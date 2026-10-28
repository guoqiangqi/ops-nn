# AddnExamplePypto

N 元加法（N 个张量逐元素求和）的 PyPTO 版本。与 `add_example_pypto`（固定 2 输入）演示同一套
ops-nn PyPTO 接入方式，区别是**输入个数在运行期可变**：算子把 `x` 注册为
`ParamType(DYNAMIC)`，host 传 `aclTensorList`（N 个张量），框架把它们折叠成一个
list-tensor 描述符。

- 输入 `x`：DYNAMIC 输入，N 个 `[1, cols]` 张量（host 侧为 `aclTensorList`）；
- 输出 `y`：`[1, cols]` FLOAT16，逐元素求和结果；
- 输出 `shapeOut`：`[1, rank]` INT64，动态输入**张量 0 的 shape**；
- 属性 `N`：输入张量个数。

`x` 声明为普通的 `pl.Ptr[pl.DT_FP16]`：DYNAMIC 端口下发的描述符即以该指针传入，没有独立的描述符类型；`i`/`axis` 由前端按 `_api.py` 的声明做类型校验。

kernel（`op_kernel/addn_example_pypto.py`）用两个原语消费该描述符：

- `pl.dynamic_input_ptr(x, i)`：取第 i 个张量的地址（元素 dtype 取自 `Ptr[...]`），配合 `pl.make_tensor`
  重建 `[1, cols]` 视图后 load/add 累加；
- `pl.dynamic_input_dim(x, 0, axis)`：逐轴读出张量 0 的 shape（INT64）并写入 `shapeOut`。

因此**同一份编译产物**可应对任意 `N`（`N`/`cols` 来自 tiling）。这正是框架 `DYNAMIC_INPUT`
（如 concat 的 `ListTensorDesc`）在落地层的同一机制。

## 端到端验证内容

`examples/test_aclnn_addn_example_pypto.cpp` 同时覆盖两个原语：

- `pl.dynamic_input_ptr`：N=4 个全 1.0 的 `[1, 64]` 张量求和 → `y` 全为 4.0；
- `pl.dynamic_input_dim`：读回的 `shapeOut` 断言等于 `[1, 64]`；不匹配时进程以非 0 退出，
  使 `--run_example` 判定为失败。

## 编译

```bash
source <ascend-toolkit>/set_env.sh
bash build.sh --pkg --ops=addn_example_pypto --soc=ascend950
```

## 接入方式

在算子 `CMakeLists.txt` 中，于 `add_all_modules_sources` **之前**加两行：

```cmake
require_pypto_pro(addn_example_pypto)
enable_pypto_kernel(addn_example_pypto)

add_all_modules_sources(OPTYPE addn_example_pypto ACLNNTYPE aclnn)
```

- `enable_pypto_kernel(<op_file>)`：`<op_file>` 需与 `op_kernel/<op_file>.py`、以及算子定义里
  `ExtendCfgInfo("opFile.value", ...)` 三者一致。
- configure 阶段生成 `AddnExamplePyptoTiling_tiling.h` 与 `AddnExamplePyptoTilingKey_tilingkey.h`，
  tiling 源文件需**显式 include**（顺序：tilingkey 在前，tiling 在后）：

```cpp
#include "AddnExamplePyptoTilingKey_tilingkey.h"
#include "AddnExamplePyptoTiling_tiling.h"
AddnExamplePyptoTiling* tilingData = context->GetTilingData<AddnExamplePyptoTiling>();
```

## 芯片

仅注册 `ascend950`(a5)，与 toolkit 自动推导的 arch 一致。

## 调用说明

aclnn 接口由算子定义自动生成，头文件 `aclnn_addn_example_pypto.h`，两段式接口
`aclnnAddnExamplePyptoGetWorkspaceSize` 与 `aclnnAddnExamplePypto`。

<table><thead>
  <tr><th>调用方式</th><th>调用样例</th><th>说明</th></tr></thead>
<tbody>
  <tr>
    <td>aclnn调用</td>
    <td><a href="./examples/test_aclnn_addn_example_pypto.cpp">test_aclnn_addn_example_pypto</a></td>
    <td>参见<a href="../../docs/zh/invocation/quick_op_invocation.md">算子调用</a>完成算子编译和验证。</td>
  </tr>
</tbody>
</table>

编译、安装并运行该样例：

```bash
bash build.sh --pkg --soc=ascend950 --ops=addn_example_pypto -j16
./build_out/cann-ops-nn-*linux*.run
bash build.sh --run_example addn_example_pypto eager cust --vendor_name=custom --soc=ascend950
```

预期输出：`result` 全为 `4.0`（4 个全 1 的张量求和），且
`dynamic_input_dim check PASSED: shapeOut = [1, 64]`，表明两个原语均已正确部署并执行。
