# AntiMxQuant Torch 扩展

## 功能说明

本目录将原 `torch_npu.npu_anti_mx_quant` 适配层下沉到算子目录，使用 `cann_ops_nn.anti_mx_quant` 接口调用 `aclnnAntiMxQuant`。输入为带 E8M0 scale 的 FLOAT4/FLOAT8 MX 数据，输出为 FLOAT16、FLOAT32 或 BFLOAT16。算子数学语义、内核与 Tiling 由 [AntiMxQuant](../README.md) 和 [aclnnAntiMxQuant](../docs/aclnnAntiMxQuant.md) 定义。

本目录包含 Python schema/Meta/Dispatcher、C++ ACLNN wrapper 和可选的 torchair GE Converter。对外名称按扩展框架规范去掉 `npu_` 前缀。

## 接口与参数

```python
anti_mx_quant(
    x: torch.Tensor,
    mxscale: torch.Tensor,
    *,
    axis: Optional[int] = -1,
    dst_type: Optional[int] = 15,
    src_type: Optional[int] = 292,
) -> torch.Tensor
```

| 参数 | 说明 |
| --- | --- |
| `x` | NPU 张量，1 至 7 维。FLOAT8 使用对应原生 torch dtype；FLOAT4 使用连续 `torch.uint8` 存储，每字节在最后一维打包两个数值。 |
| `mxscale` | 与 `x` 在同一 NPU，2 至 8 维，类型为 `torch.uint8` 或 `torch.float8_e8m0fnu`。按位解释为 E8M0，秩为 `x.dim() + 1`，末维为 2；量化轴对应每 64 个逻辑输入元素一组两个 scale，其余维度与逻辑输入一致。 |
| `axis` | 量化轴，范围为 `[-x.dim(), x.dim() - 1]`。当前算子实现具体支持的轴以 ACLNN 约束为准。 |
| `dst_type` | 输出 dtype 的 torch 整数枚举或兼容的 torch_npu 自定义枚举，见下表。 |
| `src_type` | 输入数据的逻辑 dtype 枚举，见下表，必须与 `x` 的存储 dtype 匹配。 |
| 返回值 | 与 `x` 同设备。FLOAT8 的输出形状与 `x` 相同；FLOAT4 将 `x` 的最后一维扩大为两倍。 |

`dst_type` 映射如下。前端参数是 torch 枚举，不能把 ACL/GE 枚举 `0/1/27` 直接传入前端。

| `dst_type` | 兼容别名 | torch 输出 dtype | ACL/GE `dst_type` |
| --- | --- | --- | --- |
| `5` | `257` | `torch.float16` | `ACL_FLOAT16` / `1` |
| `6` | `256` | `torch.float32` | `ACL_FLOAT` / `0` |
| `15` | `283` | `torch.bfloat16` | `ACL_BF16` / `27` |

| `src_type` | `x` 的 torch 存储 dtype | 逻辑 dtype |
| --- | --- | --- |
| `23`、`291` | `torch.float8_e5m2` | `ACL_FLOAT8_E5M2` |
| `24`、`292` | `torch.float8_e4m3fn` | `ACL_FLOAT8_E4M3FN` |
| `296` | `torch.uint8` | `ACL_FLOAT4_E2M1` |
| `297` | `torch.uint8` | `ACL_FLOAT4_E1M2` |

省略可选参数与显式传入 `None` 的行为保留原 C++ 接口约定：

| 参数 | 省略参数 | 显式 `None` |
| --- | --- | --- |
| `axis` | `-1` | `-1` |
| `dst_type` | `15`，BFLOAT16 | `15`，BFLOAT16 |
| `src_type` | schema 默认 `292`，FLOAT8_E4M3FN | 原 C++ 回退值 `296`，FLOAT4_E2M1 |

例如，`uint8` FLOAT4 输入必须传入 `src_type=296/297`，或显式传入 `src_type=None`；省略 `src_type` 会按 FLOAT8 校验并报错。Meta 与 GE Converter 使用相同的归一化规则。空张量、具体 shape 关系与支持的量化轴由 ACLNN 做最终校验。

## 构建与调用

在仓库根目录使用用户指定的调试环境。需要与 torch 匹配的 torch_npu、CANN 头文件和提供 `aclnnAntiMxQuant` 的算子库；首次调用会 JIT 编译 C++ wrapper。详细构建规范见 [torch_extension/README.md](../../../torch_extension/README.md)。

```bash
cd /home/yanzhi/mycode/stcommit/ops-nn
source /root/miniconda3/etc/profile.d/conda.sh
conda activate yanzhi
source /home/yanzhi/Ascend/cann/set_env.sh

bash build.sh --torch_extension --ops=anti_mx_quant --vendor_name=anti
python -m pip install build_out/cann_ops_nn_anti-*.whl
```

单算子包可以直接调用：

```python
import torch
import torch_npu
import cann_ops_nn_anti as ops

x = torch.arange(64, dtype=torch.float32).reshape(2, 32)
x = x.to(torch.float8_e4m3fn).npu()
mxscale = torch.full((2, 1, 2), 127, dtype=torch.uint8).npu()
y = ops.anti_mx_quant(x, mxscale, dst_type=15, src_type=292)
torch.npu.synchronize()
print(y.shape, y.dtype)
```

标准整包构建与调用方式：

```bash
bash build.sh --torch_extension
python -m pip install build_out/cann_ops_nn-*.whl
```

```python
import cann_ops_nn

y = cann_ops_nn.anti_mx_quant(x, mxscale, dst_type=15, src_type=292)
```

整包与 vendor 单算子包可共存，已安装 vendor 包通过 entry point 接管同名算子。两种包均注册 `torch.ops.cann_ops_nn.anti_mx_quant`，命名空间不会随 vendor 改变。生产代码从打包后的 `csrc` 加载，不应直接把源码树中的单个 Python 文件当作安装包使用。

使用匹配版本的 TorchAir 时，图模式可直接编译相同接口，例如 FP4：

```python
import torchair

def compute(x, mxscale):
    return ops.anti_mx_quant(x, mxscale, src_type=296, dst_type=15)

compiled = torch.compile(compute, backend=torchair.get_npu_backend(), fullgraph=True)
x = torch.full((2, 35), 0x21, dtype=torch.uint8, device="npu")
mxscale = torch.full((2, 2, 2), 127, dtype=torch.uint8, device="npu")
y = compiled(x, mxscale)
torch.npu.synchronize()
print(y.shape)  # (2, 70)
```

本机 bundled TorchAir 依赖已被 torch 2.12 移除的 `hint_int` 名称。归档的 `run_tests.py --torchair-hint-compat` 仅在测试进程中提供兼容别名；生产模块不修改 torch 或 TorchAir。具体环境及复现命令见验证报告。

## 原实现来源

本次迁移使用以下本地仓库源码：

| 内容 | 来源 |
| --- | --- |
| C++ 参数检查、默认值、输出形状和 ACLNN 调用 | `/home/yanzhi/mycode/op-plugin/op_plugin/ops/opapi/AntiMxQuantKernelNpuOpApi.cpp` |
| schema | `/home/yanzhi/mycode/op-plugin/op_plugin/config/op_plugin_functions.yaml` 中的 `npu_anti_mx_quant` |
| Meta 输出形状与 dtype | `/home/yanzhi/mycode/op-plugin/op_plugin/python/meta/_meta_registrations.py` 中的 `npu_anti_mx_quant` |
| torch dtype / ACL dtype 转换 | `/home/yanzhi/mycode/pytorch/torch_npu/csrc/custom_dtype/Init.h`、`framework/utils/OpPreparation.cpp` 和 `framework/utils/CalcuOpUtil.cpp` |
| 原执行宏和缓存 | `/home/yanzhi/mycode/op-plugin/op_plugin/utils/op_api_common.h`、`op_api_common.cpp`、`op_api_common_base.h` |
| 原 GE Converter | `/home/yanzhi/mycode/torchair/python/torchair/_ge_concrete_graph/ge_converter/custom/npu_anti_mx_quant.py` |
| 下沉公共桥接能力 | `op_plugin/utils/op_api_common.h` 中的公开 `TensorWrapper`、`EXEC_NPU_CMD_EXT` 和转换入口 |

图模式保留原 FLOAT4 `Bitcast` 加 `Reshape` 的逻辑，并用 GE `AntiMxQuant` 节点调用算子。为与 eager 的 `TensorWrapper` 一致，`uint8` scale 先 `Bitcast` 为 E8M0；输出别名 `256/257/283` 先归一到 `6/5/15`，再调用 torchair dtype helper。无 torchair 时可导入并使用 eager 接口，调用 converter 会给出明确错误。

## 接口可见性审计

审计针对 `yanzhi` 环境的 `torch 2.12.0+cpu`、`torch_npu 2.12.0+git0a8af57` 和 `libtorch_npu.so`。以下“无导出”指本次目标库的 `nm -D --defined-only` 没有对应可见定义；源码仓与安装库版本也存在差异，不能据此推断所有 torch_npu 版本的可见性。

| 原接口或依赖链 | 本次证据与迁移处理 |
| --- | --- |
| `OpPreparation::convert_to_scalar_type` → `CalcuOpUtil::ConvertToScalarType` → `ACL_TYPE_TO_SCALAR_TYPE_MAP` | 两个函数无动态导出，无法原样外链。复制参考算子 `mx_to_block_mx_quant` 的 `convert_to_scalar_type_`、`ConvertToScalarType_` 和映射表，用于输出 dtype 转换。 |
| `c10_npu::GetAclDataType(int64_t)` → `OpPreparation::convert_to_acl_data_type` → `CalcuOpUtil::ConvertToAclDataType` | 首层是 inline，但原生 dtype 分支调用的两个函数无动态导出。本地保留自定义枚举减 256 的规则，原生 dtype 分支改调已导出的公共 `ConvertType(at::ScalarType)`；该公开入口内部调用同一转换逻辑，无需复制正向 dtype 映射表。 |
| `at_npu::native::AclDataTypeToString` | 原代码仅用于打印输出 dtype，本次库无动态导出。迁移去掉该内部调试日志，不影响张量值、输出形状或 dtype。 |
| `OpPreparation::apply_tensor_without_format` | `ArrayRef + TensorOptions`、Tensor 等重载有动态导出。使用公开 ATen `at::empty(y_shape, x.options().dtype(...))` 完成输出申请，此项不是缺导出。 |
| `op_infer::array_to_small_vector` | 声明标记 `OP_PLUGIN_HIDDEN`，目标库无动态导出。复制参考算子的轻量 `array_to_small_vector_`。 |
| `TensorWrapper` / `ConvertType(TensorWrapper const&)` | 使用公开的两成员 `TensorWrapper`，直接包装原输入 `x`；`ConvertType`、`CopyTypeV2` 和 `ConvertTypeV2` 均有动态导出。scale 固定为 E8M0 逻辑 dtype。FP4 的上游版本限制见下文。 |
| 原 `EXEC_NPU_CMD` 与缓存、workspace、确定性依赖 | 使用 `op_api_common.h` 提供的公开 `EXEC_NPU_CMD_EXT`。该宏负责动态查找 ACLNN、workspace、stream 和 task-queue V1/V2 执行；扩展不直接引用旧适配层的 `aclnn_common.h` 或内部 PTA 缓存接口。 |
| `aclnnAntiMxQuantGetWorkspaceSize` / `aclnnAntiMxQuant` | 由 `EXEC_NPU_CMD_EXT` 从自定义算子库或 `libopapi_nn.so` 动态解析。`dst_type` 显式转换为 `int64_t`，符合 ACLNN 原型。 |

`EXEC_NPU_CMD_EXT` 根据 `OpApiGetTaskQueueEnable()` 选择 V1/V2。最终扩展实际依赖公开的 `GetApiFunc`、`GetAclStream`、`RunAclCall`、`ConvertType`/`CopyTypeV2`/`ConvertTypeV2`、`GetWorkSpaceAddr`、`ExecuteApiFunc`/`ExecuteApiFuncV2`，以及公共上下文、配置和缓存函数。完整列表及动态导出交叉核对见验证报告；不再使用仓内 `aclnn_common.h` 的执行、确定性或缓存实现。

### FP4 上游版本限制

按用户要求，单例维度 stride 调整和非零 `storage_offset` 的 `clone()` 适配均已回退。C++ 直接使用 `TensorWrapper x_wrapper = {x, x_acltype};`，FP4 元数据转换完全交由 torch_npu 的公共转换器处理。

FP4 使用 `uint8` 打包存储，PyTorch offset 以字节元素计数，ACL FP4 offset 应以 4 bit 元素计数。当前本地 op-plugin 源码的 V1/V2 转换仍原样传入 offset；原 `EXEC_NPU_CMD` 和公开 `EXEC_NPU_CMD_EXT` 共用这些函数。用户已确认这是上游 bug，等待包含修复的新版本。当前安装库中，连续 FP4 view 的 offset=2/3 实测调用和同步成功，但数值错误；回退本地适配后，该限制仍存在。

单例维度的展开轴问题已由上游 `CollectB4ShapeInfo` 修复（本地 op-plugin 提交 `4f0d2f8c`），当前安装的旧 torch_npu V1 尚无此修复。`TASK_QUEUE_ENABLE=2` 可用于本机零 offset 用例验证，但不能解决 V1/V2 共有的非零 offset 问题。保留全部单例和 offset 回归用例，完整验收等待上游版本更新。

最终实现没有 padding、裁剪、重试或额外同步。原来的第三成员 `packedDim` 属于仓内自定义包装器，公开 torch_npu `TensorWrapper` 始终只传张量和 ACL dtype 两个成员。

## 验证与归档

用例覆盖四种源格式的真实 NPU eager 和 TorchAir 编译执行，并以独立 CPU 解码标杆逐元素比较。另覆盖 Meta、FakeTensor、默认值/None、dtype 别名、offset、单例轴、空张量及非默认 stream。用例入口为 [run_tests.py](../tests/ut/torch_extension/run_tests.py)，最终计数、JUnit XML、动态符号检查和环境信息见 [迁移验证报告](../tests/reports/torch_extension_migration_report.md)。

## 修订记录

| 日期 | 修改人 | 内容 |
| --- | --- | --- |
| 2026-09-09 | Codex | 新增 AntiMxQuant torch 适配下沉说明、接口映射、可见性审计与验证入口。 |
| 2026-09-10 | Codex | 改用两成员 TensorWrapper 和公共 EXEC_NPU_CMD_EXT，核实 FP4 元数据转换，补齐 eager/图模式回归。 |
| 2026-09-10 | Codex | 按要求回退单例维度 stride 兼容，保留 FP4 offset 归零处理；记录当前原 EXEC_NPU_CMD 也存在的 offset 换算遗漏。 |
| 2026-09-10 | Codex | 按后续要求回退非零 FP4 offset 的 clone，直接包装原输入；两项公共转换器问题均交由上游修复，保留回归用例。 |
