# DynamicAUGRU 测试设计

## 目录结构

测试目录采用与 BatchMultiClassNonMaxSuppression 相同的组织方式：

```text
tests/
├── CMakeLists.txt
├── assets/
│   ├── golden.py
│   └── inputs.py
├── golden/
│   ├── cpu_golden.py
│   └── test_torch_golden.py
└── ut/
    ├── CMakeLists.txt
    ├── op_host/
    │   ├── CMakeLists.txt
    │   ├── test_dynamic_augru_infershape.cpp
    │   └── test_dynamic_augru_tiling.cpp
    └── op_graph/
        ├── CMakeLists.txt
        └── test_dynamic_augru_graph_infer.cpp
```

`assets/golden.py` 使用 Torch 小算子实现共享参考计算和精度比较；
`assets/inputs.py` 提供 `dynamic_augru_inputs` 输入定制函数；
`golden/cpu_golden.py` 仅桥接 TTK 的 NumPy 输入输出与共享 Torch 参考，作为 `DynamicAUGRUTestSpec` 插件入口。
Host UT 使用仓库的 GoogleTest 和 InferShapeContextFaker 调用生产推导函数，
通过 `OP_HOST_UT` / `UT_TEST_ALL` 接入构建；Operator 图推导测试已迁至 op_graph，
通过 `OP_GRAPH_UT` / `UT_TEST_ALL` 链接图插件，包含真实 proto 并校验七输出。

## Host 单元测试

| 场景 | 检查内容 |
| --- | --- |
| 静态非对齐输入 | 七输出均为 `[T,B,H]` |
| 可选输入缺省 | 无 bias、seq_length、init_h 时可推导 |
| 序列控制 | INT32 `[B]` 与 FP16 `[T,B,H]` mask |
| 动态维度 | `-1` 时间维与 `-2` 未知输入秩 |
| 非法输入 | x 秩、输入投影维度、隐藏门宽、attention batch 不匹配 |
| 非法可选输入 | bias 宽度、seq_length 秩/batch、mask 隐藏维、init_h 首维错误 |

在配置好的 CANN 开发环境中，从仓库根目录执行：

```bash
bash build.sh --ops=dynamic_augru --soc=ascend950 --ophost -u
```

## Golden 与输入定制

参考使用 Torch 的 matmul、exp、tanh、where 和 Tensor shape/dtype 操作。
FP16 输入显式升 FP32，与 kernel 的投影和状态计算一致；普通路径保持 FP32，补偿路径
使用两个 FP32 分量，按 `op_host/arch35/dynamic_augru_tiling_arch35.cpp` 的 Shape 阈值选择。补偿的
加乘除、投影累加及激活多项式对应 kernel；Torch 的 mantissa 拆分用于计算 FP32
乘积残差，不使用 FP64 递推。只在七个输出写回处转换成公开 dtype，写回舍入不反馈。
Torch 张量输入保留设备；CPU TTK 插件传入主机数组，计算后仅在出口调用 `.numpy()`。

本次检查 PyTorch 2.14.0+cpu 的 `torch._C._jit_get_all_schemas()` 没有 AUGRU schema。
`aten::gru.input/data` 不接受 attention 输入，仅返回两个输出，不能直接实现本接口的
attention 调制和七输出，因此采用 Torch 小算子组合。此结论限定该框架版本。

输出顺序为 `y`、`output_h`、`update`、`update_att`、`reset`、`new`、`hidden_new`。
状态 dtype 按 bias_input、bias_hidden、init_h、x 的顺序选择首个非缺省输入。
支持 `zrh` / `rzh` 门序、INT32 length 选择以及 FP16 mask 算术语义。

输入定制将 attention 限定到 `[0,1]`，将 FP16 mask 转为按 batch 区分长度的 0/1 mask。
命名为 `dynamic_augru_special_<编号>_nonfinite_<nan|posinf|neginf>_<输入>_<位置>_...`
的用例可注入非有限值；位置支持 first、middle、tail，以及 x/weight_att 的 padding。
修改同步写入原始输入，兼容读取返回值和读取原数组的测试入口。

| 输出 dtype | rtol | atol |
| --- | --- | --- |
| FP16 | 1e-2 | 1e-3 |
| FP32 | 5e-3 | 5e-4 |

所有元素均需满足 `abs(actual-golden) <= atol + rtol*abs(golden)`。
NaN 位置、Inf 位置与符号必须完全一致。INT32 length 的 padding 不应将未选中的
NaN/Inf 混入保留状态；FP16 mask 保持算术行为，不能假设 `0 * NaN` 为零。

## 设备回归

在可导入 TTK 的环境中，以外部用例文件执行，并将结果写入仓库外目录：

```bash
python -m ttk kernel \
  -i /path/to/dynamic_augru_cases.csv \
  --plugin /path/to/ops-nn-public/rnn/dynamic_augru/tests/golden/cpu_golden.py \
  -d false -b release --compare close \
  -o /tmp/dynamic_augru_results.csv \
  --dev 0 --pc 1 --run 1 --warmup false --task-prof false
```

设备回归应覆盖两种输出 dtype、两门序、三种序列模式、非对齐维度、非有限值，
以及精度路由、缓存容量、DMA 边界和大规模输入。非法属性必须核对 Host 拒绝原因，
不能把任意执行失败视为通过。CPU Golden 和 Host UT 不代表设备精度、内存或性能验收。

临时 CSV 生成器、历史执行日志、结果表、内存预算和候选包诊断工具不纳入本算子源码交付。

## CPU Golden 回归

安装 Torch、NumPy，并在算子目录执行：

```bash
python tests/golden/test_torch_golden.py -v
```

覆盖手算七输出、两种状态 dtype、门序、attention、optional 输入、length/mask 的
NaN 差异、比较器 shape/dtype/NaN/Inf 校验、补偿路由边界和真实补偿 Shape。
有 g++ 时，测试直接编译生产 `dynamic_augru_compensated_math.h`，用 CPU std::fma
适配 SIMT 内建函数，与 Torch 的双 FP32 分量逐项比较；这验证参考算术迁移，不替代
Ascend950 的编译、FMA/denormal 行为或完整 kernel 实跑。
