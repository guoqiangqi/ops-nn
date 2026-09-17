# QuantizeAddLayerNorm Golden 资产

`golden.py` 是已测 Torch 原生参考的原样副本，来源为开发交付件
`outputs/quantize_add_layer_norm/golden/golden.py`（2026-09-16 冻结）。
源文件与仓内 `golden.py` 的 SHA256 均为：

```text
9d7307dd73553798c05e88eff96f9263820f8c2b7d0765c462a6edf627ddd592
```

## 依赖与调用

依赖 `numpy`、`torch`、`ml_dtypes`；冻结参考的 CPU 环境使用
PyTorch `2.7.1+cpu`、NumPy `1.26.4`。CPU 复核时设置
`TORCH_DEVICE_BACKEND_AUTOLOAD=0`，并将 Torch 计算线程及 interop 线程设为 1。

在本目录或将本目录加入 Python 模块搜索路径后调用：

```python
from golden import QuantizeAddLayerNormTestSpec

# 输入为已准备的 numpy.ndarray，zero_points 可为 None。
y, x = QuantizeAddLayerNormTestSpec.golden(
    x1, x2, gamma, beta, bias, scales, zero_points,
    dtype=2, axis=-1, epsilon=1e-5, additional_output=True,
)
```

TTK 可通过模块级 `__spec__` 加载 `QuantizeAddLayerNormTestSpec`。
返回值始终为 `[y, x]`：`y` 为 INT8 数组；`additional_output=False`
时 `x` 为 `None`，不能将其当作需要比较的输出。

## 语义与适用范围

- 公开正常域为 `dtype=2`、`axis=-1`、div 量化；主输入非空且同 shape，
  `gamma`、`beta`、`bias`、`scales` 及存在的 `zero_points` 均为末轴长度的向量。
- 输入须有限，`epsilon` 为有限正数，`scales` 非零；量化中间值须有限且绝对值
  小于 `2147483520`。此资产不定义异常值域的 INT8 验收行为。
- Normal 输入的三组联合 dtype 为：主输入及仿射参数 FP16、量化参数 FP32；
  全部 FP32；全部 BF16。残差加法和原生 `torch.nn.functional.layer_norm`
  按冻结契约使用 FP32，FP16/BF16 的归一化结果在量化前回转到原 dtype。
  量化依次执行除以 `scales`、加可选 `zero_points`、最近偶数取整、INT8 饱和。
- Promote 调用先按 TTK 映射逐输入提升（FP16/BF16 → FP32，FP32 → FP64），
  再传入 `golden_mode="Promote"`。脚本根据联合 dtype 识别原逻辑类型；
  `x` 的输出 dtype 随 Promote 提升，内部固定 FP32 的计算语义保持不变。
- `ThirdPartyImpl` 接收原 dtype 的 Torch Tensor，与 Golden 共用
  `_torch_compute` 原生计算核心并独立执行，不能作为独立算法交叉验证的证据。
  INT8 使用 `binary_equal`；浮点 `x` 保留冻结的 `cross_check`、`L1` 配置。
