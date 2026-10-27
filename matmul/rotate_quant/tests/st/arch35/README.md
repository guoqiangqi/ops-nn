# RotateQuant arch35 回归用例

## Ascend 950 普通 Torch E2E

`ttk_e2e_rotate_quant_st.csv` 使用 `torch.ops.cann_ops_nn.rotate_quant`，包含 35 条普通
MX 量化用例。所有用例的 `group_list` 均为 `None`；每 32 个元素共享 scale 是普通
MX 量化规则，不是 M 轴分组功能。本文件只用于 eager 单算子执行，不启用图模式。

在 Linux 测试机上安装并加载匹配的 CANN、含当前修改的算子包、torch/torch_npu 和
`cann_ops_nn`。在 ops-test-kit 仓根目录执行，`OPS_NN_PATH` 替换为本算子仓绝对路径：

```bash
export OPS_NN_PATH=/path/to/ops-nn
python3 -m ttk e2e \
  -i "$OPS_NN_PATH/matmul/rotate_quant/tests/st/arch35/ttk_e2e_rotate_quant_st.csv" \
  --plugin "$OPS_NN_PATH/matmul/rotate_quant/tests/assets" \
  --backend npu --devices 0 --pc 1 --seed 42 --task-prof false \
  --dump-on-fail -o rotate_quant_e2e_result.csv
```

首次可增加 `--ti 0` 只执行第一条；`--validate` 只检查用例格式。不要使用 `--no-prof`
代替 `--task-prof false`，前者会跳过设备执行。不要添加 `-c`、`-d` 或 aclgraph 选项。
`--plugin` 仅指定测试资产，被测代码仍来自当前启用的算子包和 Torch 扩展。

golden 还依赖 NumPy、ml_dtypes、en_dtypes（至少 0.0.4）及 Torch；公共 dtype 工具访问
`torch.float8_e8m0fnu` 等类型，需使用提供这些类型的配套 Torch。

### 参数与输出契约

- CSV 张量顺序是 `x, rotation, alpha, group_list`，后两项按需以 `None` 占位。
- 非张量参数使用 Torch schema 名称：`dst_dtype`、`axis`、`round_mode`、`scale_alg`、
  `dst_type_max`、`transpose_y` 和 `group_list_type`；返回值自动收集，不声明输出张量槽。
- `dst_dtype=296` 表示 MXFP4，返回 `uint8` 的 `y[...,N/2]`；每字节低四位存放第一个
  逻辑元素。23/291 表示 E5M2，24/292 表示 E4M3FN，返回相应 FP8 类型的 `y[...,N]`。
- `scale` 是 `uint8` 保存的 E8M0 编码，shape 为 `[...,ceil(N/64),2]`。
  奇数个 32 元素块的最后一个 scale 编码补 0。编码值不能直接作为浮点缩放因子。
- 自定义比较器先解包 FP4，再按目标类型的相邻可表示数比较；scale 按编码精确比较，
  包括 padding。CSV `precision_tolerances` 的第一组第二项仅控制 y 的允许坏点比例。

### 参考计算的精度阶段

Kernel、ACLNN 和 E2E 共享 `tests/assets/rotate_quant_golden.py` 的计算实现：

1. 输入升 FP32，按 K 段执行共享或逐 N 段旋转矩阵乘，再将结果舍入到 Fixpipe 的 BF16。
2. alpha 在 `(0,1)` 内时，每 32 个元素计算 BF16 的 `alpha * absMax` 限幅值并执行 clamp。
3. scaleAlg=0 按 BF16 指数位生成 OCP scale；FP4 scaleAlg=2、dstTypeMax=6/7 按 BF16
   尾数进位；其余合法分支按 FP32 `absMax * FP32(1/effectiveMax)` 提取并进位指数，
   FP4 的 effectiveMax 为 dstTypeMax，FP8 分别为 E4M3FN 的 448 或 E5M2 的 57344。
4. 按内核位运算构造 BF16 倒数（包括零指数和非正规数分支），执行 BF16 乘法舍入，
   再进行 FP4 的 rint/round/floor 或 FP8 的饱和 rint 转换。
5. 生成 E8M0 编码、scale 成对排布及 padding；E2E 再转换为 Torch 接口的存储表示。

参考实现不模拟 MMAD 的具体并行累加顺序；NaN/Inf 输入还涉及运行时 CTRL 饱和设置和
Fixpipe 特殊值转换，不能仅凭 CPU golden 推断整条硬件路径逐位一致。常规回归 CSV
使用有限输入，极值和硬件行为仍需 A5 上板验证。

CPU 回归命令（不执行 NPU）：

```bash
python3 -m unittest discover \
  -s matmul/rotate_quant/tests/assets -p 'test_rotate_quant*.py' -v
```

## DAV_9201 / DAV_9202 对照回归

`ttk_kernel_rotate_quant_dav_920_series_st.csv` 和 `ttk_aclnn_rotate_quant_dav_920_series_st.csv`
分别提供 kernel 与 ACLNN 通路的 DAV_9201/DAV_9202 MX 回归用例，可同时用于 Ascend950 对照回归。
运行时选择对应芯片环境和 CSV，复用现有 RotateQuant golden 与比较器。

Kernel CSV 的第四个输入为可选 `group_list`，普通场景使用 `None` 占位，
`group_list_type` 使用默认值 0。ACLNN V1 的公开参数不变，无需该输入占位。

| 覆盖项 | 场景 |
| --- | --- |
| 平台 | DAV_9201、DAV_9202；Ascend950 对照 |
| 输入 dtype | FLOAT16、BFLOAT16 |
| 输出 dtype | FLOAT4_E2M1、FLOAT8_E4M3FN、FLOAT8_E5M2 |
| K | 32、64、128 |
| rotation | `[K,K]`、`[3,K,K]`，N=3K |
| M | 17 的尾块；32769 的多轮调度和尾块 |
| 量化属性 | axis=-1、roundMode=rint、scaleAlg=0、dstTypeMax=0、trans=false |

两份 CSV 的用例名称一一对应，检查 Y 与 scale。重点观察多轮任务能否正常结束，
以及最后一轮输出是否完整；Host UT 不能替代设备上的同步和精度检查。

Ascend950 的 K=256、分组功能继续使用原有 CSV；这些场景不属于 DAV_9201/DAV_9202 的支持范围。
DAV_9201/DAV_9202 的 HiFloat4 参数与形状由 Host UT 覆盖；当前 RotateQuant Python golden
仅实现 MX 量化，因此上述设备 CSV 不包含 HiFloat4。HiFloat4 的设备精度回归需要
匹配该平台的参考实现，不能直接使用 MX golden 判定。
