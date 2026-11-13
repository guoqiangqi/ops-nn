# SituGluGroupQuant torch 接口使用与运行指导

> 目的：说明如何在 PyTorch（torch_npu）中调用 `torch.ops.cann_ops_nn_custom.situ_glu_group_quant`，
> 以及如何在本机复现接口的端到端验证（构建 wheel → 安装 → 上板跑通 6/6 功能 + 12/12 负例）。
> 接口实现位置：`quant/situ_glu_group_quant/torch_extension/`（py 封装 + csrc 绑定 + torchair 图模式 converter）。
> 验证脚本：`quant/situ_glu_group_quant/tests/torch/test_situ_glu_group_quant.py`。

---

## 0. 接口一览

```python
from cann_ops_nn.ops.quant.situ_glu_group_quant import situ_glu_group_quant
# 或 vendor wheel：from cann_ops_nn_custom.ops.quant.situ_glu_group_quant import situ_glu_group_quant

y, y_scale = situ_glu_group_quant(
    x,                      # 必选：NPU fp16/bf16 Tensor，shape (..., 2H)，最后一维为正偶数
    group_index=None,       # 可选：int64 Tensor，count 模式（group_list_type=1）下每元素=该组行数
    weight=None,            # 可选：fp32 Tensor，逐 token 缩放因子，长度=总行数；不传不缩放
    beta=1.0,               # SiTU gate 支路参数，>0
    linear_beta=1.0,        # SiTU up 支路参数，>0
    high_precision=False,   # 激活 round-trip 开关：False 舍入到输入 dtype，True 保留 fp32
    activate_left=False,    # 方向：False gate=后半（默认），True gate=前半（recipes 原方向）
    axis=-1,                # 当前仅支持 -1（尾轴）
    quant_mode=0,           # 当前仅支持 0（MX 量化）
    dst_type=36,            # 当前仅支持 36（FP8_E4M3FN）
    dst_type_max=0.0,       # >= 0，当前未参与计算（校验only）
    round_mode="rint",      # 当前仅支持 "rint"
    group_list_type=0,      # 0=cumsum（预留，会被拒绝），1=count（当前唯一可用值）
)
# 返回：(y fp8_e4m3fn, shape (..., H)；y_scale fp8_e8m0, shape (..., ceil(ceil(H/32)/2), 2))
```

**注意：`group_list_type` 必须显式传 `1`。** 默认值 0 是为未来的 cumsum 模式预留的，
当前语义未实现，meta 层与 csrc 层都会直接拒绝（报错提示 pass 1）。这是有意的"指向未来模式"设计。

---

## 1. 前置条件

| 依赖 | 说明 |
|---|---|
| NPU 设备 | Ascend950PR（950 系列），`npu-smi` 可见 |
| CANN | 已 source 其 setenv（本机验证用 CANN 9.3.0：`/workspace/crl/Ascend_1009/cann-9.3.0`） |
| 自定义算子包 | 已构建并安装的 ops-nn 出包（`build_out/cann-ops-nn-custom_linux-x86_64.run` 装出的 custom opp），运行前 source 其 `set_env.bash` |
| Python 侧 | `torch`、`torch_npu` 已安装；wheel 构建工具 `python3 -c "import build"` 可用 |

> 关键环境变量（运行时缺一不可）：
> - CANN 的 `setenv.bash`（提供 aclnn/aclrt 头文件与 so）
> - 自定义包的 `set_env.bash`（`ASCEND_CUSTOM_OPP_PATH` 指向 vendors/custom_nn，提供 aclnnSituGluGroupQuant 符号）

---

## 2. 构建 wheel（源码改动后必做）

wheel 只打包 py/csrc 源（csrc 在**首次调用时 JIT 编译**），因此每次改动 torch_extension 后都要重打+重装：

```bash
cd <ops-nn 仓根>
source <CANN_HOME>/bin/setenv.bash                       # 干净 CANN 环境
export ASCEND_CANN_PACKAGE_PATH=<CANN_HOME>             # 若脚本需要
bash build.sh --torch_extension --ops=situ_glu_group_quant --soc=ascend950
# 产物：torch_extension/dist/cann_ops_nn_custom-1.0.1-py3-none-any.whl
```

安装（先卸旧再装，避免 stale 包——本机曾因残留旧算子名 wheel 导致 import 命中旧代码）：

```bash
pip uninstall -y cann_ops_nn_custom
pip install --force-reinstall --no-deps \
    torch_extension/dist/cann_ops_nn_custom-1.0.1-py3-none-any.whl
```

校验安装内容（应能解析到新模块且 schema 含 group_list_type）：

```bash
python3 -c "from cann_ops_nn_custom.ops.quant.situ_glu_group_quant import situ_glu_group_quant; print('ok')"
```

---

## 3. 运行验证脚本

```bash
source <CANN_HOME>/bin/setenv.bash
source <OPSNN_PKG>/vendors/custom_nn/bin/set_env.bash   # 指向最新出包
python3 quant/situ_glu_group_quant/tests/torch/test_situ_glu_group_quant.py
```

- 首次调用会触发 csrc JIT 编译（torch_npu 的 op_extension builder，约 1~2 分钟），产物缓存在
  `~/.cache/torch_extensions/`，源码变更后自动重编。
- 期望输出：`=== Summary: 6/6 functional cases passed, 0 negative failure(s) ===`

当前基线（2026-11-13，CANN 9.3.0 + Ascend950PR）：

| 类别 | 结果 |
|---|---|
| 功能 T1–T6 | 6/6（hp 开关 / 零 token 专家 + padding / validRows 钳制 / EPR=3072 边界） |
| 负例 | 12/12（group_list_type=0 与 2、beta/linear_beta<=0、奇数尾维、dtype 非法、axis/quant_mode/dst_type/dst_type_max/round_mode 越界） |

---

## 4. 调用示例（最小可用代码）

```python
import torch
import torch_npu
from cann_ops_nn_custom.ops.quant.situ_glu_group_quant import situ_glu_group_quant

torch.npu.set_device(0)
total_rows, epr = 8, 128
x = (torch.rand(total_rows, 2 * epr, dtype=torch.float32) * 4 - 2).to(torch.bfloat16).npu()
group_index = torch.tensor([4, 4], dtype=torch.int64).npu()   # count 模式：每组行数

y, y_scale = situ_glu_group_quant(
    x, group_index,
    beta=1.0, linear_beta=2.0,
    group_list_type=1,          # 必传：count 模式
)
torch.npu.synchronize()
# y: (8, 128) float8_e4m3fn；y_scale: (8, 2, 2) float8_e8m0
# 语义：validRows = min(sum(group_index), 8) = 8 行有效
```

带 weight（逐 token 缩放）：

```python
weight = torch.rand(total_rows, dtype=torch.float32).npu() * 2  # 每行一个 fp32 标量
y, y_scale = situ_glu_group_quant(x, group_index, weight, group_list_type=1)
```

不传 group_index（全行模式，所有行有效）：

```python
y, y_scale = situ_glu_group_quant(x, None, group_list_type=1)
```

图模式（torchair）：`cann_ops_nn_custom.ops.quant.situ_glu_group_quant.convert_situ_glu_group_quant`
已注册 FX converter（参数同 eager），属性按 proto snake_case 下发。

---

## 5. 语义与约束速查

| 项 | 语义 |
|---|---|
| 行布局 | 按组连续排布：组 0 的行在最前；`validRows = clamp(sum(group_index), 0, totalRows)`；超出部分为 padding，**不写出** |
| group_list_type | 1=count（当前唯一可用）；0=cumsum（预留，显式传或缺省都会被拒绝） |
| weight | `act = T(fp32(act) * w[row])`，作用于激活后、量化前，按全局行号索引 |
| padding 行 | 输出 buffer 来自 `at::empty`（fp8/e8m0 无法 zero_），padding 字节是分配器残留，**不是算子写入**；"padding 不动"契约由 C++ aclnn example 的 0xA5 哨兵验证 |
| EPR 范围 | H = x.shape[-1]/2，支持 [128, 3072]（H=64 时 scale 写出粒度越界，recipes 原样遗留，见 bit_compare_guide） |
| 返回 dtype | y=float8_e4m3fn，y_scale=float8_e8m0（shape 尾两维为 [ceil(ceil(H/32)/2), 2]） |

---

## 6. 排障记录（本机踩过的坑）

| 症状 | 根因 | 处置 |
|---|---|---|
| import 后符号/参数对不上 | site-packages 里是**旧算子名**的 stale wheel | `pip uninstall` 后重装新 whl（§2） |
| 功能用例大面积 mismatch | 测试的 cpu_reference 还是 activate_left 特性前的旧方向（gate=前半）且用 torch.tanh/sigmoid 内建（数值与 kernel exp 指令链不同） | 参考实现改为 gate=后半 + exp 组合链，调用显式 `activate_left=False` |
| 负例全挂同一报错 | 负例没传 `group_list_type=1`，先撞缺省 0 的拒绝 | 负例统一显式传 1，并新增 0/2 两条专门负例 |
| 首次调用卡 1~2 分钟 | csrc JIT 编译 | 正常，结果有缓存；源码变了会自动重编 |
