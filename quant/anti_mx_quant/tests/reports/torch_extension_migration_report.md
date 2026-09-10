# AntiMxQuant Torch 适配下沉验证

## 结论

2026-09-10，按用户后续要求，单例维度 stride 兼容和非零 FP4 offset 的 `clone()` 均已回退。C++ 直接使用 `TensorWrapper x_wrapper = {x, x_acltype};`，两项公共转换器问题交由新版 op-plugin/torch_npu 解决，相关测试保持不变。

本机旧 V1 仍有单例展开轴问题，V1/V2 仍有 FP4 非零 offset 数值错误。`TASK_QUEUE_ENABLE=2` 不能解决后者，当前版本不宣称完整套件通过。本轮重建安装后的零 offset FP8/FP4 eager/graph 冒烟结果为 **4 passed、54 deselected、0 failed/skipped**（59.629 秒），动态链接通过。证据为 [当前冒烟 JUnit](torch_extension_results_no_fp4_workarounds_smoke.xml) 和 [当前链接检查](torch_extension_link_no_fp4_workarounds.txt)。

### 历史完整验证（仍保留 offset clone 的版本）

仅回退单例兼容、仍保留 offset clone 时，V2 完整套件 **53 passed、5 skipped、0 failed/error**（60.623 秒）；仅安装库缺少原 `npu_anti_mx_quant` 注册的 5 项对比跳过。以下计数属于该历史版本：

| 验证类别 | 通过 | 跳过 | 覆盖 |
| --- | ---: | ---: | --- |
| CPU 标杆、schema、Meta、FakeTensor | 25 | 0 | 默认值/None、dtype 别名、形状及原 C++ 参数约束 |
| NPU eager 与独立标杆、stream | 13 | 0 | 12 个输入场景及非默认 stream |
| GE converter 构图 | 9 | 0 | 真实节点、FP4 Bitcast/Reshape、scale dtype、输出属性 |
| NPU 图编译执行 | 6 | 0 | FP8 E4M3FN/E5M2、FP4 E2M1/E1M2、offset、单例轴 |
| 原 torch_npu 接口对比 | 0 | 5 | 安装库缺少原 Python/dispatcher 注册 |

该历史版本证据：[仅回退单例兼容的 V2 完整 JUnit](torch_extension_results_no_singleton_compat_v2.xml)、[对应动态链接与符号核对](torch_extension_link_no_singleton_compat.txt)。

历史证据原样保留：[V1 完整 JUnit](torch_extension_results_current.xml) 的 53 passed/5 skipped、[V2 精简 JUnit](torch_extension_results_task_queue_2.xml) 的 7 passed，以及 `*_current.txt` 符号文件，均来自回退前、含单例 stride 兼容的版本。更早的无 `_current` 后缀证据来自初始适配版本。这些历史结果不作为本次回退后的验证证据。

本次调用 CANN 已安装的 `libopapi_nn.so`，没有重新构建或安装工作区 AntiMxQuant Kernel。结论针对适配下沉，不包含 Kernel/Tiling 改动验收、性能或其他硬件版本。

## 最终实现与 FP4 上游问题

参考 `mx_to_block_mx_quant`，使用公开 `op_api_common.h`、两成员 `TensorWrapper`、`EXEC_NPU_CMD_EXT` 和 `at::empty`。原生 dtype→ACL 使用公开 `ConvertType(at::ScalarType)`，自定义枚举保留减 256 规则。缺少公开反向入口的 ACL→ATen 映射及 shape 转换参考该算子复制到本地。

保留原 C++ rank/axis/x dtype 检查、默认值与 None 区别、FP4 末维乘 2。删除重复的 Python None 归一化及额外的 scale dtype/FP4 contiguous Meta 检查。GE converter 保留 FP4 Bitcast/Reshape，按位解释 uint8 E8M0 scale，输出 dtype 别名与 eager 对齐。

通过目标库公开 `ConvertType(TensorWrapper)`、`CopyTypeV2`/`ConvertTypeV2` 构造 aclTensor，再用 CANN `aclGetViewShape`、`aclGetViewStrides`、`aclGetViewOffset` 实测：

| uint8 输入形状与 stride | V1 FP4 逻辑形状 | V2 FP4 逻辑形状 |
| --- | --- | --- |
| `(1,)`，`(1,)` | `(2,)` | `(2,)` |
| `(1, 1)`，`(1, 1)` | `(2, 1)` | `(1, 2)` |
| `(2, 1, 1)`，`(1, 1, 1)` | `(2, 2, 1)` | `(2, 1, 2)` |

以上形状差异来自本机已安装的旧 torch_npu；当前 op-plugin 源码提交 `4f0d2f8c` 已修复 V1 `CollectB4ShapeInfo` 的单例分支顺序。按用户要求，已删除下沉适配中的 `as_strided` 和单例 stride 调整，不增加替代处理，保留 `(1, 1)`、`(2, 1, 1)` 回归用例。旧 V1 的单例场景等待 torch_npu 更新。

byte offset 为 1 的 FP4 view 在 V1/V2 中均仍为 ACL offset 1，正确 nibble offset 应为 2。原本用于归零 offset 的 `clone()` 也已按用户要求删除，直接包装原输入，等待上游修复；保留非零 offset 回归用例。

最终实现没有 padding、输出裁剪、重试或额外同步。原三成员写法的第三项 `packedDim` 属于仓内自定义包装器，最终只使用 torch_npu 公开的张量和 ACL dtype 两成员定义。

### storage_offset 含义与原 EXEC_NPU_CMD 调用链

`Tensor.storage_offset()` 是张量第一个逻辑元素相对底层 storage 起点的偏移，单位为该 torch dtype 的元素个数。它与 shape、stride 一起描述共享存储的视图，无需复制切片数据。对于普通字节对齐 dtype：

```text
元素地址 = storage 基址
         + (storage_offset + sum(index[i] * stride[i])) * element_size
```

例如 `base = torch.arange(8, dtype=torch.uint8); x = base[3:7]`：`x` 的 shape 为 `(4,)`、stride 为 `(1,)`、offset 为 3，仍然是连续张量；其第一个元素在 storage 起点之后的第 3 字节。若 dtype 为 float32，同样 offset=3 则表示 12 字节。因此“offset 是字节数”只适用于这里的 uint8 存储。

FP4 每个逻辑元素占 4 bit，一个 uint8 字节打包两个 FP4 元素。将上述 view 解释为 ACL FP4 时，逻辑 shape 从 `(4,)` 变为 `(8,)`，offset 应从 3 字节变为 6 个 FP4 元素，保持相同数据起点。shape/stride/storage size 的展开和 offset 的换算是同一单位转换的不同部分；只展开 shape 无法修正起点。

当前本地 op-plugin 源码也存在 offset 换算遗漏，不限于旧版安装库或下沉宏：

| 路径 | 当前源码证据 |
| --- | --- |
| 原 AntiMxQuant wrapper | `AntiMxQuantKernelNpuOpApi.cpp:106` 直接包装 `x`，随后调用 `EXEC_NPU_CMD`，没有 offset 归零或换算。 |
| 原宏 V1 | `op_api_common.h:379` 调用 `ConvertTypes`，逐项进入 `ConvertType`。 |
| V1 TensorWrapper 转换 | `op_api_common.cpp:1169` 展开 FP4 storage/shape/stride；`:1183` 仍原样传 `at_tensor.storage_offset()`，`:1187` 传 storage 基址。 |
| 原宏 V2 | `op_api_common.h:433` 调用 `CopyTypesV2`，`:458` 调用 `ConvertTypesV2`。 |
| V2 TensorWrapper 复制及转换 | `op_api_common.cpp:1339` 保存 storage 基址，`:1344` 原样保存 offset；`:1290` 把该 offset 原样传给 `aclCreateTensor`。 |
| 公开下沉宏 | `op_api_common_base.h:525`、`:553`、`:576` 调用同一组转换函数，因此同样受影响。 |

两条路径使用的均是 storage 基址，不是已包含 view 偏移的 `x.data_ptr()`；没有通过调整指针补偿。FP4 `storage_offset != 0` 时会构造错误起点的 ACL 描述，可能读到错误位置或遭到后续校验拒绝。offset=0 不受此遗漏影响；FP8 的输入与 ACL 逻辑元素同为 8 bit，也不涉及这一倍数换算。

本机公共转换器探针已确认 uint8 offset=1 在 V1/V2 的 `aclGetViewOffset` 中均仍为 1，正确值应为 2。原 `torch_npu.npu_anti_mx_quant` 在安装库缺少注册，因此原入口的结论来自当前源码调用链和共用转换器实测，不宣称完成了原 Python 接口的端到端复现。

此前使用 `x.clone()` 将 view 数据复制到 offset=0 的新存储；该分支现已回退。用户确认这是上游 bug，适配层等待新版公共转换器同步处理 FP4 offset 的元素单位换算。ACLNN 对 FP4 连续性的要求（`op_api/aclnn_anti_mx_quant.cpp:157`）不要求 offset=0，连续 view 也可以触发此问题。

在删除 clone 的临时副本上，使用 `yanzhi` 环境、`EXEC_NPU_CMD_EXT` 和显式 NPU 同步，实测 packed 输入 `(2,35)`、scale `(2,2,2)`、`src_type=296`、输出 BF16：V1/V2 的 offset=3 均为 140/140 元素不符、最大绝对误差 22；offset=2 均为 140/140 元素不符、最大绝对误差 40。同输入 clone 后均完全匹配。调用和同步成功，失败来自独立标杆的 `AssertionError`，不是 ACLNN RuntimeError。当前源码与该临时副本字节一致，不重复这些已知失败测试。诊断脚本和原始日志位于 `/tmp/anti_mx_quant_offset_probe.fjFxQl/`。

## 环境与复现

| 项目 | 本次环境 |
| --- | --- |
| Python / PyTorch | 3.12.14 / `2.12.0+cpu` |
| torch_npu | `2.12.0+git0a8af57` |
| CANN | 9.1.0，`/home/yanzhi/Ascend/cann-9.1.0` |
| NPU | `npu:0`，`Ascend950PR_9589` |
| vendor wheel | `build_out/cann_ops_nn_anti-1.0.1-py3-none-any.whl` |
| JIT 扩展 | `/tmp/anti_mx_quant_ext_exec_release/anti_mx_quant/anti_mx_quant.so` |

构建安装：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate yanzhi
source /home/yanzhi/Ascend/cann/set_env.sh
cd /home/yanzhi/mycode/stcommit/ops-nn/torch_extension
TORCH_EXTENSION_OPS=anti_mx_quant TORCH_EXTENSION_VENDOR=anti \
  python setup.py bdist_wheel --dist-dir ../build_out
cd ..
python -m pip install --force-reinstall --no-deps \
  build_out/cann_ops_nn_anti-1.0.1-py3-none-any.whl
```

当前旧环境的零 offset 冒烟命令，覆盖 FP8 E4M3FN / FP4 E1M2 的 eager 和图编译调用；此选择不代表完整套件：

```bash
cd /home/yanzhi/mycode/stcommit/ops-nn/quant/anti_mx_quant/tests/ut/torch_extension
TASK_QUEUE_ENABLE=2 ANTI_MX_QUANT_TEST_PACKAGE=cann_ops_nn_anti \
TORCH_EXTENSIONS_DIR=/tmp/anti_mx_quant_ext_exec_release \
PYTHONDONTWRITEBYTECODE=1 \
  python run_tests.py --torchair-hint-compat --require-graph \
  -q -rs -p no:cacheprovider \
  -k '(test_npu_migrated_extension_matches_independent_golden or test_npu_graph_matches_eager_and_independent_golden) and (fp8_schema_defaults or fp4_e1_fp16)' \
  --junitxml=../../reports/torch_extension_results_no_fp4_workarounds_smoke.xml
```

安装包含单例和 offset 两项修复的 torch_npu 后，去掉 `-k`，分别以 `TASK_QUEUE_ENABLE=1/2` 和新的 JUnit 文件名运行完整套件。当前适配不为旧库增加兼容分支。

当前 bundled TorchAir 使用旧名 `hint_int`，本机 torch 提供对应的 `optimization_hint`。`--torchair-hint-compat` 仅在测试进程内提供别名；未修改 torch、torch_npu 或 TorchAir 安装源码。

结构测试通过真实 `GeConcreteGraph` 初始化 GE 后再查询 converter。已证实初始化前 `is_cann_compat` 的失败结果会被 LRU 缓存，初始化后底层 `check_cann_compat` 已成功但缓存仍失败。该问题已修复，不能再归因为 CANN 缺少 Bitcast/AntiMxQuant。测试未 mock GE、未清缓存、未跳过图验证。

## 数值覆盖

FP8 E5M2/E4M3FN 使用原生 torch dtype；FP4 E2M1/E1M2 使用 uint8，低 nibble 在前。目标覆盖 FP16、FP32、BF16 和 dtype 别名；scale 同时覆盖 uint8 位存储和原生 E8M0。scale 字节循环为 125、127、129，每 32 个逻辑元素使用对应指数。

独立 CPU 标杆以 float64 解码并计算 `x * 2**(scale_byte - 127)`，最后转换为输出 dtype。本组有限值乘二次幂可精确表示，使用 `rtol=0, atol=0`；未宣称覆盖 NaN、Inf、极端指数或所有舍入边界。

12 个 eager 场景还覆盖 FP8 转置、FP4/FP8 非零 offset、FP4 一维与 `(1, 1)` 最小输入、`(2, 1, 1)` 单例轴、默认/None、空张量；另验证非默认 stream。每个 eager 矩阵用例确认调用进入下沉算子的 builder。图数值用 `torch.compile(..., fullgraph=True)` 真实执行，同时对比 eager 和独立标杆。

## 动态符号与未开放接口

两项兼容均回退后的工作区、wheel 内和安装包 C++ 源码 SHA-256 均为 `5373d5ac85b962b5fed178b7762a4414adbeedb420f8870f70458f69cde23e57`。当前 JIT 二进制 SHA-256 为 `261a7186ebc14760f739c45a0b468ef2aeade7bb30c10b4a5608a6cfdb9ec197`，`ldd -r` 无缺失依赖或未解析符号，原始输出见 `torch_extension_link_no_fp4_workarounds.txt`。此前 `torch_extension_link_no_singleton_compat.txt` 记录的是仍保留 offset clone 的历史二进制。检查动态链接时提供 Python 宿主运行库以解析 `Py*` 符号：

```bash
LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.12/site-packages/torch/lib:$CONDA_PREFIX/lib/python3.12/site-packages/torch_npu/lib:$LD_LIBRARY_PATH" \
LD_PRELOAD="$CONDA_PREFIX/lib/libpython3.12.so.1.0" \
  ldd -r /tmp/anti_mx_quant_ext_exec_release/anti_mx_quant/anti_mx_quant.so
nm -D -C --undefined-only /tmp/anti_mx_quant_ext_exec_release/anti_mx_quant/anti_mx_quant.so
nm -D -C --defined-only "$CONDA_PREFIX/lib/python3.12/site-packages/torch_npu/lib/libtorch_npu.so"
```

| 无法原样外链的原接口/级联依赖 | 最终处理 |
| --- | --- |
| `OpPreparation::convert_to_scalar_type` → `CalcuOpUtil::ConvertToScalarType` → `ACL_TYPE_TO_SCALAR_TYPE_MAP` | 两函数无动态导出，未找到公开 ACL→ATen 反向转换入口；复制参考算子的 `convert_to_scalar_type_`、`ConvertToScalarType_` 及映射表。 |
| `c10_npu::GetAclDataType(int64_t)` → `OpPreparation::convert_to_acl_data_type` → `CalcuOpUtil::ConvertToAclDataType` | 首层为 inline，后两层无动态导出；用自定义枚举归一化和公开 `ConvertType(at::ScalarType)` 等价替代，不复制正向映射链。 |
| `op_infer::array_to_small_vector` | `OP_PLUGIN_HIDDEN`，无动态导出；复制参考算子的轻量 shape 转换。 |
| `at_npu::native::AclDataTypeToString` | 无动态导出，仅用于原内部日志；删除该日志，不影响算子逻辑。 |

`apply_tensor_without_format` 的若干重载已导出，不属于无法迁移接口；本次统一使用 `at::empty`。公共 TensorWrapper 转换、执行上下文、缓存、配置和 workspace 入口均有可见定义，最终没有未解决的内部符号依赖。详细来源见 [接口审计](../../torch_extension/README.md#接口可见性审计)。

未修改原三个适配仓、算子 Kernel/Tiling 或无关公共模块，也未提交或推送代码。
