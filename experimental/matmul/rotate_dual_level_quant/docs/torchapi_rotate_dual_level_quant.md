# rotate_dual_level_quant

在 Ascend950（A5）上对 FP16/BF16 输入执行旋转、可选 clamp 和 512/32 两级量化。
详细数学语义及输入约束见 [ACLNN 接口文档](aclnnRotateDualLevelQuant.md)。
提供 eager 执行和 Meta 输出推导，当前不提供 TorchAir GE converter。

## 接口

```python
torch.ops.cann_ops_nn.rotate_dual_level_quant(
    x, rotation, *, alpha=None, dst_dtype=None, axis=-1,
    round_mode="rint", scale_alg=0, dst_type_max=0.0, transpose_y=False,
    group_list=None, group_list_type=0,
    level0_block_size=512, level1_block_size=32,
) -> (y, level0_scale, level1_scale)
```

安装并导入扩展包后，也可以使用包导出的 `rotate_dual_level_quant` 调用。

| 参数 | 说明 |
|---|---|
| x | NPU FP16/BF16 Tensor；普通模式 rank 1～7，分组模式为 `(M,N)` |
| rotation | 与 x 的 dtype、设备一致；普通模式为 `(K,K)` 或 `(N/K,K,K)`，分组模式为 `(E,K,K)` 或 `(E,N/K,K,K)` |
| alpha | 同设备的可选 BF16 `(1,)` Tensor，值在 `(0,1)` 内时启用 clamp |
| dst_dtype | None 默认 FP4；FP4 使用 `torch_npu.float4_e2m1fn_x2`（编号 296），FP8 使用 `torch.float8_e4m3fn` 或 `torch.float8_e5m2`；也接受编号 24/23、292/291 |
| axis | -1 或 x 的尾轴正索引 |
| round_mode | FP4 支持 rint/round/floor，FP8 仅支持 rint；None 按 rint 处理 |
| scale_alg | 仅控制 level1：FP4 支持 0/2，FP8 支持 0/1；None 按 0 处理 |
| dst_type_max | scale_alg=2 时为 `[6,12]` 内的有限值，否则为 0；None 按 0 处理 |
| transpose_y | 仅支持 False，None 按 False 处理 |
| group_list | 同设备的可选 INT64 `(E,)` Tensor，`1≤E≤1024`；允许空组和仅覆盖 M 的连续前缀 |
| group_list_type | 0 表示累计行数，1 表示各组行数；无 group_list 时也须为 0/1 |
| level0_block_size | 默认且仅支持 512 |
| level1_block_size | 默认且仅支持 32 |

K 仅支持 32/64/128/256，并整除 N。输入及可选 Tensor 使用基础存储格式；绑定层按 ND 创建 ACLNN 描述，
保留逻辑 shape、stride 和 storage offset，非连续输入由 ACLNN 连续化。
分组值的合法性由调用方保证，绑定层不读取设备列表来检查行数，以避免 Host 同步。

## 输出

设 x 的逻辑 shape 为 `[...,N]`，输出位于 x.device：

| 输出 | Torch dtype | Torch shape |
|---|---|---|
| y，FP4 场景 | uint8，每字节打包两个 E2M1 元素 | `[...,N/2]` |
| y，FP8 场景 | float8_e4m3fn / float8_e5m2 | 与 x 相同 |
| level0_scale | float32 | `[...,ceil(N/512)]` |
| level1_scale | float8_e8m0fnu | `[...,ceil(N/64),2]` |

FP4 的低 nibble 对应前一个逻辑元素，高 nibble 对应后一个逻辑元素。
绑定层向 ACLNN 传递的是未压缩的逻辑 FP4 shape，Torch 对外返回的是打包字节 shape。
level1_scale 使用原生 E8M0 dtype；有效 MX 尺度数为奇数时，末字节 padding 为编码 0。

三路输出均由接口使用 empty 分配。分组未覆盖行保持分配时的内容，其值未定义；使用时只消费覆盖行。
合法空输入仍执行 metadata 校验，返回对应空输出。Meta 路径只推导形状和类型，不验证实际设备型号或分组列表值。

## 构建与使用

需要 Linux、版本匹配的 PyTorch/torch_npu、提供 `float8_e8m0fnu` 的 PyTorch、CANN SDK 和 A5 设备。
先使用包含配套双级 kernel 和统一 epilogue 接口的 Tensor 源码构建安装自定义算子包，并加载安装包环境，再构建 Torch wheel：

```bash
# 仓库根目录
bash build.sh --pkg --experimental --soc=ascend950 --ops=rotate_dual_level_quant --vendor_name=custom
# 安装生成的算子包并加载其环境后：
bash build.sh --torch_extension --experimental --ops=rotate_dual_level_quant --vendor_name=custom
pip install build_out/cann_ops_nn_custom-*.whl
```

源码由公共 `torch_extension/setup.py` 自动收集，无需额外注册 CMake。
首次 eager 调用通过 OpBuilder JIT 编译 C++ 绑定，并通过 `ACLNN_CMD` 调用 `aclnnRotateDualLevelQuant`。

```python
import torch
import torch_npu
import cann_ops_nn_custom

x = torch.randn(4, 544, device="npu", dtype=torch.bfloat16)
rotation = torch.eye(32, device="npu", dtype=torch.bfloat16)
y, level0_scale, level1_scale = torch.ops.cann_ops_nn.rotate_dual_level_quant(x, rotation)
# y: uint8 (4,272); level0_scale: float32 (4,2);
# level1_scale: float8_e8m0fnu (4,9,2)。

groups = torch.tensor([0, 2, 1], dtype=torch.int64, device=x.device)
group_rotation = rotation.unsqueeze(0).repeat(3, 1, 1)
y8, scale0, scale1 = torch.ops.cann_ops_nn.rotate_dual_level_quant(
    x, group_rotation, dst_dtype=torch.float8_e4m3fn, scale_alg=1,
    group_list=groups, group_list_type=1,
    level0_block_size=512, level1_block_size=32,
)
# 仅前三行参与计算；空组仍占用 rotation[0]，第4行输出值未定义。
```

当前 NN/Tensor 的设备编译、精度与性能验证状态见 ACLNN 文档；Meta 通过不代表设备计算已通过。
