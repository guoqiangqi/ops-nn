# AntiMxQuant Torch 适配下沉验证

## 结论

2026-09-09，在用户指定的 `yanzhi` conda 环境并加载 `/home/yanzhi/Ascend/cann/set_env.sh` 后，下沉适配的单算子 wheel 构建、安装、C++ JIT 编译、动态链接和 NPU eager 调用均通过。

最终套件共 52 项：**38 passed、14 skipped、0 failed、0 errors**，耗时 59.33 秒。机器证据为 [JUnit XML](torch_extension_results.xml)，最终二进制的链接证据为 [ldd 输出](torch_extension_ldd.txt)。跳过项不计为通过，未宣称完成旧接口对比或图模式验收。

| 验证类别 | 通过 | 跳过 | 说明 |
| --- | ---: | ---: | --- |
| CPU 标杆、schema、Meta、FakeTensor | 26 | 0 | 包含 dtype 别名、显式 None、异常参数、FP4 展开溢出检查 |
| NPU eager 独立标杆及 stream | 12 | 0 | 11 个输入场景与 1 个非默认 stream 场景 |
| NPU 原接口对比 | 0 | 5 | 安装的 torch_npu 没有注册原接口 |
| GE converter 构图 | 0 | 6 | TorchAir 导入不兼容 |
| NPU 图模式 | 0 | 3 | 同一 TorchAir 环境限制 |

本次调用的是 CANN 已安装的 `libopapi_nn.so`，没有构建或安装当前工作区的 AntiMxQuant Kernel。因此结论针对适配下沉，不是对用户已有 Kernel/Tiling 改动的验收，也不覆盖性能、所有硬件或所有 torch_npu 版本。

## 环境与产物

| 项目 | 本次值 |
| --- | --- |
| Python | 3.12.14 |
| PyTorch | `2.12.0+cpu` |
| torch_npu | `2.12.0+git0a8af57` |
| CANN | 9.1.0，`/home/yanzhi/Ascend/cann-9.1.0` |
| NPU | `npu:0`，`Ascend950PR_9589` |
| 单算子包 | `build_out_anti/cann_ops_nn_anti-1.0.1-py3-none-any.whl` |
| 安装后的 Python 模块 | `/root/miniconda3/envs/yanzhi/lib/python3.12/site-packages/cann_ops_nn_anti/ops/quant/anti_mx_quant/anti_mx_quant.py` |
| JIT 扩展 | `/tmp/anti_mx_quant_ext/anti_mx_quant/anti_mx_quant.so` |
| torch_npu 库 | `/root/miniconda3/envs/yanzhi/lib/python3.12/site-packages/torch_npu/lib/libtorch_npu.so` |
| ACLNN 库 | `/home/yanzhi/Ascend/cann-9.1.0/x86_64-linux/lib64/libopapi_nn.so` |

wheel 和 JIT 文件是本机生成产物；可执行用例与报告位于算子目录。调试环境中补装了 pytest 9.1.1，并安装了本次 vendor 包；未修改 torch、torch_npu 或 TorchAir 的安装源码。

## 复现命令

构建并安装同一单算子 vendor 包：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate yanzhi
source /home/yanzhi/Ascend/cann/set_env.sh
cd /home/yanzhi/mycode/stcommit/ops-nn/torch_extension
TORCH_EXTENSION_OPS=anti_mx_quant TORCH_EXTENSION_VENDOR=anti \
  python setup.py bdist_wheel --dist-dir ../build_out_anti
python -m pip install --force-reinstall --no-deps \
  ../build_out_anti/cann_ops_nn_anti-1.0.1-py3-none-any.whl
```

执行全部归档用例：

```bash
cd /home/yanzhi/mycode/stcommit/ops-nn/quant/anti_mx_quant/tests/ut/torch_extension
ANTI_MX_QUANT_TEST_PACKAGE=cann_ops_nn_anti \
TORCH_EXTENSIONS_DIR=/tmp/anti_mx_quant_ext \
PYTHONDONTWRITEBYTECODE=1 \
  python -m pytest -q -rs -p no:cacheprovider \
  test_anti_mx_quant_torch_extension.py \
  --junitxml=../../reports/torch_extension_results.xml
```

调用入口为 `import cann_ops_nn_anti as ops; ops.anti_mx_quant(...)`。标准整包入口为 `cann_ops_nn.anti_mx_quant(...)`；两种包都使用 dispatcher 命名空间 `torch.ops.cann_ops_nn.anti_mx_quant`。完整参数示例见 [适配 README](../../torch_extension/README.md)。

## 数值用例

源格式覆盖 FP8 E5M2/E4M3FN、打包 FP4 E2M1/E1M2；目标覆盖 FP16、FP32、BF16，以及对应原生和自定义 dtype 枚举。E8M0 scale 分别使用 uint8 原始位和原生 dtype 存储，字节循环为 125、127、129，每 32 个逻辑元素应用对应 scale。

FP4 独立 CPU 标杆按低 nibble 在前解包符号和数值；FP8 转为 CPU float64 后计算 `x * 2**(scale_byte - 127)`，最后转换到目标 dtype。依据 `ops-precision-standard` 的独立高精度标杆原则，这组有限值乘二次幂可精确表示，实际采用更严格的 `rtol=0, atol=0` 逐元素校验，不代表已经覆盖 NaN、Inf、极端指数或所有舍入边界。

NPU 场景还覆盖 FP8 非连续转置、FP4/FP8 非零 storage offset、FP4 一维及 `(1, 1)` 最小输入、默认/None 差异、空张量和非默认 stream。每个 eager 矩阵用例都验证调用进入本算子的 `builder.load()`，防止错误地复用原 torch_npu 接口仍被判为下沉成功。

## 动态符号

对最终 `.so` 执行以下命令并检查输出无 `undefined symbol` 和 `not found`。加入 Python 运行库，是为解析通常由 Python 解释器提供的 `Py*` 宿主符号。

```bash
LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.12/site-packages/torch/lib:$CONDA_PREFIX/lib/python3.12/site-packages/torch_npu/lib:$LD_LIBRARY_PATH" \
LD_PRELOAD="$CONDA_PREFIX/lib/libpython3.12.so.1.0" \
  ldd -r /tmp/anti_mx_quant_ext/anti_mx_quant/anti_mx_quant.so

nm -D -C --undefined-only /tmp/anti_mx_quant_ext/anti_mx_quant/anti_mx_quant.so
nm -D -C --defined-only \
  "$CONDA_PREFIX/lib/python3.12/site-packages/torch_npu/lib/libtorch_npu.so"
```

最终强 NPU 依赖为 `get_npu_format`、`get_npu_storage_sizes`、`OpCommand` 构造/Name/SetCustomHandler/Run、`getCurrentNPUStream`、`NPUStream::stream`、`check_enqueue_need_use` 和 `OptionsManager::isACLGlobalLogOn`，均有可见定义。`aclnnAntiMxQuant` 与 `aclnnAntiMxQuantGetWorkspaceSize` 在 CANN `libopapi_nn.so` 中均为动态导出符号，且实际 NPU 执行成功。

无法直接链接的原辅助接口、级联依赖和替换方式完整列于 [接口可见性审计](../../torch_extension/README.md#接口可见性审计)。其中 dtype 转换采用本地最小等价映射；日志助手不再调用；执行框架替换为仓内 `ACLNN_CMD`，没有复制 PTA 缓存框架。`apply_tensor_without_format` 的相关重载有导出，不属于不可迁移接口。

`ApplyDeterministicLevel` 和 `GetDeterministicLevel` 为公共框架的可选弱引用，本次库没有定义，不导致链接失败。框架回退为 ACL 二值确定性开关；原多级确定性快照、PTA executor 缓存及 core-control 缓存 key 行为没有完整复现，也未验收这些控制路径的等价性。

## 未完成项与环境限制

1. 安装库同时缺少 `torch_npu.npu_anti_mx_quant` Python 属性和 `torch.ops.npu.npu_anti_mx_quant` dispatcher 注册，所以 5 项原接口对比跳过。原适配仓源码可读不意味着安装库已经包含该接口；本次使用独立 CPU 标杆完成数值验证。
2. 内置 TorchAir 导入报 `ImportError: cannot import name 'hint_int' from torch.fx.experimental.symbolic_shapes`，随后被包装为 `torch_npu.dynamo._ImportError`。因此 6 项 converter 构图和 3 项 NPU 图模式测试跳过；已归档用例会在匹配的 TorchAir 环境中继续验证，converter 或运行错误不会被转为跳过。
3. 尝试已有 `/home/yanzhi/mycode/torchair/build/dist/torchair` 也受二进制 ABI 不匹配阻塞：`_torchair.so: undefined symbol: _ZN3c104impl12PyObjectSlotD1Ev`。未扩大任务范围去重编整个 TorchAir。
4. 源码整包导入还遇到既有 `add_rms_norm_dynamic_quant` converter 在无可用 TorchAir 时引用未定义 `DataType` 的问题。本次使用只含 AntiMxQuant 的 vendor wheel 验证，未修改无关公共模块，因此不声称源码整包导入已通过。

本次未修改算子 Kernel/Tiling、原三个适配仓或用户已有构建改动，也未执行 git 提交或推送。
