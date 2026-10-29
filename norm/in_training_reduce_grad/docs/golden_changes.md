# INTrainingReduceGrad golden.py 修改说明

- 对比基准：`/data/z00825222/operator-artifacts/INTrainingReduceGrad/Golden文件/golden.py`（设计期版本，133 行）
- 当前版本：`norm/in_training_reduce_grad/tests/assets/golden.py`（217 行，HEAD `a2431e982`）
- 涉及提交：`baa61824e`（双拼写注册）、`f5fb768de`（次序同步）、`9536dd991`（次序同步）、`39df13c7b`（fp64 真值链）、`363d8d707`（工程化补全）、`a2431e982`（ruff format）
- 全量 diff：`/data/z00825222/issue/1020/probe/golden_annotated_diff.txt`（140 行增删，9 处代码级差异点）

## 一、修改总览

| # | 差异点 | 类别 | 提交 | 语义影响 |
|---|---|---|---|---|
| 1 | 注册接口：单拼写 → 双拼写 + `__golden__` 映射 | 接口/基建 | `baa61824e` | 消除 op_name 归一化适配 |
| 2 | 常量重命名 `_L0` → `_TOL` | 命名 | — | 无 |
| 3 | `_align_stat` 增加 dtype 参数 | 基建 | `39df13c7b` | 默认值保持旧行为 |
| 4 | golden 真值链 fp32 → 全程 fp64 | **精度（核心）** | `39df13c7b` | 修复 L0_006/L0_022 假阳性 |
| 5 | golden 结合次序：multiplier → 乘积先行+先除后缩放 | **次序（核心）** | `f5fb768de`、`9536dd991` | 与 kernel 修复严格镜像 |
| 6 | ThirdPartyImpl 同步次序 | **次序（核心）** | 同上 | 三方口径一致 |
| 7 | 新增 `in_training_reduce_grad_golden()` 兼容入口 | 接口 | `baa61824e` | kernel 加载器兼容 |
| 8 | ruff format 长行折叠 | 格式 | `a2431e982` | 无 |
| 9 | 版权头/docstring/注释修正（含删除 `# varaiance` 错字） | 文档 | `363d8d707` | 无 |

功能语义变更集中在 **#4/#5/#6**；#1/#3/#7 为接口与基建；#2/#8/#9 无语义影响。**数学公式（Form B：`diff` + `offset` 无多余 ds）两版一致**——设计期 golden 未采纳 DESIGN.md §4.1 片段中 addend 多除一次 ds 的错误公式。

## 二、核心修改详述

### 修改 1：真值精度链 fp32 → 全程 fp64（#4）

**修改原因**：极值场景下 fp32 真值链产生三类假阳性，把与精确值一致的算子输出误判为失败——

1. **上溢级联**：`res_gamma * diff` 可达 ~1e39，fp32 上溢为 ±inf，再与 −inf 相加得 NaN（数学真值 ±inf）；
2. **精确消融假象**：fp32 下两巨量恰好抵消得 ±0.0 而 fp64 真值为 ±inf（L0_006：约 1494 元素 golden=±0.0 而 NPU=∓inf，结论反转为参考实现缺陷）；
3. **torch fp32 开方偏差**：实测 ~20% 输入上偏离正确舍入 1 ULP（L0_023 比值超限的放大器之一）。

**修改前代码**：

```python
# 计算精度：Promote 下按抬升后的精度（fp32/fp64）算真值；未 Promote 的
# float16 抬到 float32 计算（保持原 golden 行为）
work_dtype = numpy.float32 if orig_dtype == numpy.float16 else orig_dtype
dy_t = torch.from_numpy(dy_np.astype(work_dtype))
x_t = torch.from_numpy(x_np.astype(work_dtype))
variance_t = _align_stat(variance_np, dy_t.ndim)
mean_t = _align_stat(mean_np, dy_t.ndim)
res_gamma_t = _align_stat(res_gamma_np, dy_t.ndim)
res_beta_t = _align_stat(res_beta_np, dy_t.ndim)
gamma_t = _align_stat(gamma_np, dy_t.ndim)
```

**修改后代码**：

```python
# 真值链全程 fp64：极值中间量（res_gamma*diff 可达 ~1e39）在 fp32 计算
# 会上溢为 ±inf，再与 -inf 相加得 NaN，偏离精确结果（±inf），把算子与
# 精确值一致的输出误判为失败（GEIR L0_022 实测）。fp64 链在同一输入下
# 保持精确。ThirdPartyImpl 保持 fp32 逐算术路径（镜像内核/竞品语义），
# cross_check 以两侧相对真值的误差比值判定，精度档位不受影响。
dy_t = torch.from_numpy(dy_np.astype(numpy.float64))
x_t = torch.from_numpy(x_np.astype(numpy.float64))
variance_t = _align_stat(variance_np, dy_t.ndim, torch.float64)
mean_t = _align_stat(mean_np, dy_t.ndim, torch.float64)
res_gamma_t = _align_stat(res_gamma_np, dy_t.ndim, torch.float64)
res_beta_t = _align_stat(res_beta_np, dy_t.ndim, torch.float64)
gamma_t = _align_stat(gamma_np, dy_t.ndim, torch.float64)
```

配套修改：`_align_stat` 增加 dtype 参数（默认 float32 保持 ThirdPartyImpl 旧行为）；出口 `pd_x.numpy().astype(orig_dtype)` 窄回输入 dtype 不变。

**分工原则（修改后确立）**：

| 角色 | 精度 | 语义 |
|---|---|---|
| golden（真值） | fp64 全链 | 精确参考，消除三类假阳性 |
| ThirdPartyImpl（三方标杆） | fp32 逐算术 | 竞品自然精度，镜像 kernel 路径 |
| tolerance | cross_check L0 | NPU/三方相对 golden 的误差比值 |

**验证**：L0_006 复跑 PASS（NPU 与三方逐位一致）；L0_023 复跑 PASS（mare=1.0/mere=0.36/rmse=1.0）；Kernel/GEIR L1 双 520/520。

### 修改 2：结合次序同步（#5、#6，golden 与 ThirdPartyImpl 双处）

**修改原因**：kernel 侧修复次正规缺陷时改变了结合次序（乘积先行 + 先除后缩放），golden/third_party 若保持旧 multiplier 次序将与 kernel 产生口径偏差（fp32 下 ULP 级；`res_gamma=FLT_MIN` 时旧序 `rg×(−1/num)` 先落次正规，与 kernel 新序的 CPU 结果出现可观测差异）。

**修改前代码**（两处同构，此处以 golden 为例）：

```python
eps = 1e-6
data_sqrt = torch.sqrt(variance_t + eps)  # varaiance
num_rec = 1.0 / num
scale_inv_reverse = res_gamma_t * (-num_rec)        # 先乘 -1/num（次正规风险序）
multiplier = scale_inv_reverse / data_sqrt          # 预生成逐通道 multiplier
diff = x_t - mean_t
coef = dy_t + multiplier * diff + offset_inv_reverse
pd_x = (coef * gamma_t) / data_sqrt
```

**修改后代码**：

```python
eps = 1e-6
data_sqrt = torch.sqrt(variance_t + eps)
num_rec = 1.0 / num
offset_inv_reverse = res_beta_t * (-num_rec)
diff = x_t - mean_t
tds = ((res_gamma_t * diff) / data_sqrt) * (-num_rec)   # 乘积先行、先除后缩放
coef = dy_t + tds + offset_inv_reverse
pd_x = (coef * gamma_t) / data_sqrt
```

次序语义与 kernel 修复严格对应：

| 次序要素 | kernel 修复 | golden/third_party 同步 |
|---|---|---|
| 乘积先行 | S11c `prod = res_gamma × diff` | `res_gamma_t * diff` 先行 |
| 先除后缩放 | S12 `(prod/ds) × (−1/num)` | `((rg*diff)/ds) × (−num_rec)` |
| offset 不变 | S3 `res_beta × (−1/num)` | `res_beta_t * (-num_rec)` |

**修改 3：注册接口与加载器（#1、#7）**

**修改原因**：TTK kernel/geir 通路按 CSV `op_name` 精确匹配插件注册键，生成侧存在 `in_training_reduce_grad`（opInterface 名）与 `INTrainingReduceGrad`（GE 类型名）两种拼写，单拼写注册需外部归一化适配。

**修改前**：

```python
__spec__ = {"in_training_reduce_grad": "INTrainingReduceGradTestSpec"}
```

**修改后**：

```python
# 双拼写注册：opInterface 名（安装包 op-info 键，TTK kernel/geir 通路按 CSV op_name
# 精确匹配）与 GE 算子类型名（生成侧 op_name 拼写）均可直接解析，无需执行副本归一。
__spec__ = {
    "in_training_reduce_grad": "INTrainingReduceGradTestSpec",
    "INTrainingReduceGrad": "INTrainingReduceGradTestSpec",
}

__golden__ = {
    "kernel": {
        "in_training_reduce_grad": "in_training_reduce_grad_golden",
        "INTrainingReduceGrad": "in_training_reduce_grad_golden",
    },
}
```

新增兼容入口（签名照 def.cpp，与 Spec 共用同一实现）：

```python
def in_training_reduce_grad_golden(
    dy, x, variance, mean, res_gamma, res_beta, gamma, num=None, *args, **kwargs
):
    """历史 ``__golden__`` kernel 加载器兼容入口（签名照 def.cpp），与 Spec 共用同一实现。"""
    del args
    return tuple(
        INTrainingReduceGradTestSpec.golden(
            dy, x, variance, mean, res_gamma, res_beta, gamma, num=num, **kwargs
        )
    )
```

## 三、无语义影响的修改

| # | 修改 | 内容 |
|---|---|---|
| 2 | `_L0` → `_TOL` | 常量重命名，tolerance 配置（cross_check L0）内容不变 |
| 3 | `_align_stat` 签名 | 增加 `dtype=torch.float32` 默认参数，旧调用行为不变 |
| 8 | ruff format | `raise ValueError` 长行折叠、`__call__` 签名换行（提交 `a2431e982`） |
| 9 | 文档性 | CANN 版权头、模块 docstring（公式/次序/精度策略/canonical IO order）、aclnn/e2e 通路不存在说明、删除 `# varaiance` 错字注释 |

## 四、数学公式一致性说明

两版 golden 的数学公式均为 **Form B**（正确形式）：

```
data_sqrt = sqrt(variance + eps)
tds/multiplier 消费 diff = x − mean
offset = −res_beta / num            ← 无多余 ds
pd_x = (coef × gamma) / data_sqrt
```

与 DESIGN.md §4.1 golden 片段的 `addend = (mean·res_gamma − res_beta)/(num·data_sqrt)`（res_beta 项多除一次 ds，相对 PyTorch 标准反向最大偏差 ~91%）**不同**——设计期 golden 未采纳该错误公式，当前版本延续正确语义。数值验证：Form B vs InstanceNorm 标准反向最大相对差 9.5e-07（fp32 舍入量级）。

## 五、验证结论

| 项 | 结果 |
|---|---|
| L0_006（max-float 精确消融，Issue #7370） | PASS：NPU 与三方逐位一致（假阳性消除） |
| L0_023（双重开方精度，Issue #7370） | PASS：mare=1.0 / mere=0.36 / rmse=1.0（阈值 10/2/2） |
| Kernel L1 520 例（第九轮） | 520/520 PASS |
| GEIR L1 520 例（第九轮） | 520/520 PASS |
| 次序同步一致性 | golden/third_party/kernel 三方同序，cross_check 分母健康 |
