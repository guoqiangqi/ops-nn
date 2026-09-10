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
| 下沉公共桥接能力 | [`torch_extension/cann_ops_nn/common/aclnn_common.h`](../../../torch_extension/cann_ops_nn/common/aclnn_common.h) |

图模式保留原 FLOAT4 `Bitcast` 加 `Reshape` 的逻辑，并用 GE `AntiMxQuant` 节点调用算子。为与 eager 的 `TensorWrapper` 一致，`uint8` scale 先 `Bitcast` 为 E8M0；输出别名 `256/257/283` 先归一到 `6/5/15`，再调用 torchair dtype helper。无 torchair 时可导入并使用 eager 接口，调用 converter 会给出明确错误。

## 接口可见性审计

审计针对 `yanzhi` 环境的 `torch 2.12.0+cpu`、`torch_npu 2.12.0+git0a8af57` 和 `libtorch_npu.so`。以下“无导出”指本次目标库的 `nm -D --defined-only` 没有对应可见定义；源码仓与安装库版本也存在差异，不能据此推断所有 torch_npu 版本的可见性。

| 原接口或依赖链 | 本次证据与迁移处理 |
| --- | --- |
| `OpPreparation::convert_to_scalar_type` → `CalcuOpUtil::ConvertToScalarType` → `ACL_TYPE_TO_SCALAR_TYPE_MAP` | 两个函数均无动态导出。C++ 在本地复制支持的 FLOAT16/FLOAT32/BFLOAT16 枚举映射，函数为 `GetAntiMxQuantDstScalarType`。未复制无关 dtype。 |
| `c10_npu::GetAclDataType(int64_t)` → 标准 dtype 分支的 `OpPreparation::convert_to_acl_data_type` → `CalcuOpUtil::ConvertToAclDataType` | 外层函数内联，但后两个转换函数无动态导出。C++ 本地 `GetAntiMxQuantSrcType` / `GetAntiMxQuantDstType` 复制受支持的转换映射，同时保留自定义枚举的逻辑；不再调用此内部链。 |
| `at_npu::native::AclDataTypeToString` | 原代码仅用于打印输出 dtype，本次库无动态导出。迁移去掉该内部调试日志，不影响张量值、输出形状或 dtype。 |
| `OpPreparation::apply_tensor_without_format` | `ArrayRef + TensorOptions`、Tensor 等重载有动态导出。使用公开 ATen `at::empty(y_shape, x.options().dtype(...))` 完成输出申请，此项不是缺导出。 |
| `op_infer::array_to_small_vector` | 使用本仓 `aclnn_common.h` 的内联实现，不新增 torch_npu 动态依赖。 |
| `TensorWrapper` / `ConvertType(TensorWrapper const&)` | 目标库的 `ConvertType` 与 `CopyTypeV2` 具有动态导出；当前实现复用本仓 `TensorWrapper` 与转换代码。FLOAT4 显式指定最后一维为打包轴，避免单例维度错误扩倍；scale 固定为 E8M0 逻辑 dtype。 |
| `EXEC_NPU_CMD` 与缓存、workspace、确定性依赖 | 替换为本仓已有 `ACLNN_CMD`。原宏内引用的 `calc_hash_id`、`g_hash_buf`、`g_hash_offset`、`OpPreparation::unsafe_empty_workspace`、`c10_npu::UseStreamResInCurrentThread` 在目标库无可见定义；源码新版本的 `CaptureDeterministicSnapshot` / `ApplyDeterministicSnapshot` 也无目标库导出。未直接复制整套内部执行框架，限制见下文。 |
| `aclnnAntiMxQuantGetWorkspaceSize` / `aclnnAntiMxQuant` | 由 `ACLNN_CMD` 从自定义算子库或 `libopapi_nn.so` 动态解析。`dst_type` 显式转换为 `int64_t`，符合 ACLNN 原型。 |

`ACLNN_CMD` 保留设备 guard、当前 NPU stream、张量描述转换、workspace 申请和 ACLNN 两段调用。编译后实际引用的 NPU 强符号属于以下公开可见依赖：

- 执行命令：`OpCommand` 构造、`Name`、`SetCustomHandler`、`Run`。
- stream：`c10_npu::getCurrentNPUStream`、`NPUStream::stream(bool)`、`check_enqueue_need_use`。
- 格式和日志：`get_npu_format`、`get_npu_storage_sizes`、`OptionsManager::isACLGlobalLogOn`。

原 `EXEC_NPU_CMD` 会按 task queue 设置选择 V1/V2 分支并调用 PTA executor cache。现成 `ACLNN_CMD` 每次执行 workspace 查询，不复现 PTA 缓存命中、原宏的确定性快照和 core-control 缓存 key 行为，因此不能据此承诺与原适配层相同的主机侧开销或完整执行策略。

确定性由公共 `ApplyDeterministicConfig` 处理：如果可解析 `ApplyDeterministicLevel` 和 `GetDeterministicLevel` 则使用它们，否则回退到 `torch.use_deterministic_algorithms` 对应的 ACL 二值确定性开关。本次目标库未导出这两个可选弱符号，使用回退路径；多级 `deterministic_level` 不会在该路径中传递。此限制来自现有扩展公共框架。

## 验证与归档

开发阶段已完成 C++ JIT 编译、Python 加载、42 个 Meta dtype 组合以及动态符号依赖检查。使用包含 Python 运行时的 `ldd -r` 检查未发现未定义符号；单独运行 `ldd -r` 而不提供 Python 运行时会列出预期的 `Py*` 宿主符号，不能将其误判为 torch_npu 接口缺失。

NPU 数值、stream、空张量、边界输入及 torchair 图模式验收结果以 [迁移验证报告](../tests/reports/torch_extension_migration_report.md) 为准。本说明不将编译成功或 Meta 通过作为 NPU/图模式验收通过的替代证据。

## 修订记录

| 日期 | 修改人 | 内容 |
| --- | --- | --- |
| 2026-09-09 | Codex | 新增 AntiMxQuant torch 适配下沉说明、接口映射、可见性审计与验证入口。 |
