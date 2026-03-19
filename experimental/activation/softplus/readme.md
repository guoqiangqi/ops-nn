# Softplus 算子设计文档

## 算子原型

| 名称 | 类别 | dtype | format | shape | 介绍 |
| ---- | ---- | ---- | ---- | ---- | ---- |
| x | 输入 | fp16/fp32 | ND | all | 输入张量 |
| y | 输出 | fp16/fp32 | ND | 与输入 x 一致 | 输出张量，与输入同形、同 dtype |

## 数学定义

Softplus 的稳定实现采用如下公式：

`y = max(x, 0) + ln(1 + exp(-|x|))`

相比直接计算 `ln(1 + exp(x))`，该形式在大正数输入下可避免 `exp(x)` 上溢，在大负数输入下也能保持较好的数值稳定性。本文档中的 Ascend C 与 TBE 方案均基于该稳定公式展开设计。

## 算子支持型号

Atlas A2 训练系列产品 / Atlas 800I A2 推理产品

## Ascend C 侧设计方案

### host 侧设计方案

host 侧将输入数据视为一维向量，仅关注数据总个数，不涉及具体维度语义解析。整体设计目标是让每个 core 的负载尽量均衡，并尽可能提高 UB 利用率。

### 分核策略

- 优先采用满核策略，根据输入数据总量动态确定 `coreNum`。
- 若数据块可被核心数整除，则各 core 处理的数据量一致，不区分大小核。
- 若无法整除，则将余出的数据块分配给前若干个 core，以减少尾核空转。
- 输入数据总量通过 `GetInputShape` 与 `GetDataTypeLength` 计算。
- UB 容量和核心数量通过平台信息获取，并据此调整分核和搬运参数。

### 数据切分与内存优化策略

- 充分利用 UB 空间，尽量提高单次搬运的数据量。
- 开启 `double buffer`，使搬入、计算、搬出能够形成流水。
- 基于 UB 大小、`BLOCK_SIZE` 和 `BUFFER_NUM` 计算 `tileBlockNum` 与 `tileDataNum`。
- 根据每个 core 的数据量，进一步得到 `finalSmallTileNum` 与 `finalBigTileNum`，减少零散搬运。
- 对最后一个非完整 block 做尾块处理，保证所有输入元素都能被纳入计算。

### tiling key 规划策略

当前版本不单独引入 `tiling key`，直接根据输入总量和平台资源生成 tiling 参数。

### kernel 侧设计方案

Kernel 分为 `Init` 与 `Process` 两个阶段，其中 `Process` 又拆分为 `CopyIn`、`Compute`、`CopyOut` 三个子阶段。

- `Init`：完成队列、临时 Tensor、运行参数等初始化，避免在循环内重复申请资源。
- `CopyIn`：将 GM 中的输入分 tile 搬入 UB。
- `Compute`：按稳定公式完成 Softplus 计算。
- `CopyOut`：将结果写回 GM。

其中 `Compute` 阶段核心 API 顺序为：

`Abs -> Muls -> Exp -> Adds -> Ln -> Maxs -> Add`

Ascend C 流程图如下：

```mermaid
graph TD

A["Softplus 算子"] --> B["Init：初始化队列、API、临时 Tensor"]
B --> C["Process 循环"]
C --> D["CopyIn：搬入当前 tile"]
D --> E["Compute：核心 API 计算"]
E --> E1["Abs：absTensor = |xLocal|"]
E1 --> E2["Muls：negAbsTensor = absTensor * (-1)"]
E2 --> E3["Exp：expTensor = exp(negAbsTensor)"]
E3 --> E4["Adds：addTensor = expTensor + 1"]
E4 --> E5["Ln：logTensor = ln(addTensor)"]
E5 --> E6["Maxs：maxTensor = max(xLocal, 0)"]
E6 --> E7["Add：yLocal = maxTensor + logTensor"]
E7 --> F["CopyOut：结果写回 GM"]
F --> C
```

## TBE 侧设计方案

### 设计目标

TBE 方案面向单输入、单输出的逐元素数学算子场景，适合通过 DSL 直接描述 Softplus 公式，并交由 TBE 自动完成调度与编译。相较 Ascend C 方案，TBE 方案不需要显式编写 host tiling 与 kernel 流水细节，更适合作为算子原型实现、功能基线实现或与 Ascend C 版本互相校验的参考实现。

### 目录与文件规划

建议按 TBE 自定义算子常见结构组织：

- `tbe/impl/softplus.py`
- `tbe/op_info_cfg/ai_core/${soc_version}/softplus.ini`

其中：

- `softplus.py` 负责参数校验、placeholder 构造、compute 描述、schedule 与 build。
- `softplus.ini` 负责声明算子信息库，包括输入输出、dtype/format、实现入口以及能力匹配信息。

### 算子信息库设计

Softplus 为单输入单输出、无属性的逐元素算子，可在算子信息库中按如下原则描述：

| 项目 | 设计 |
| ---- | ---- |
| `OpType` | `Softplus` |
| 输入 | 1 个，名称 `x`，`paramType=required` |
| 输出 | 1 个，名称 `y`，`paramType=required` |
| dtype | `float16/float` |
| format | `ND` |
| 属性 | 无 |
| 实现类型 | `TBE` |
| 实现入口 | `softplus` |

如需在编译前做更细粒度筛选，可在信息库中开启 `needCheckSupport`，并在 Python 实现中补充 `check_supported` 逻辑。

### 参数校验设计

TBE 定义函数入口建议完成如下校验：

- 输入和输出个数固定为 1。
- 输入 dtype 仅允许 `float16` 和 `float32`。
- 输入输出 format 当前版本限定为 `ND`。
- 输出 shape、dtype 与输入保持一致。
- `kernel_name` 使用默认值 `softplus`，同时允许外部覆盖。

接口层可通过 `check_op_params` 完成基础参数合法性校验；若后续增加 dtype 升精路径或特定平台约束，可在 `check_supported` 中进一步判断平台是否支持相应 API 组合。由于当前首版只支持 `ND`，可以不实现 `op_select_format`；后续如需扩展到更多 format，再单独补充 format 推导逻辑。

### 计算图设计

TBE 计算图直接对应稳定公式：

| 步骤 | DSL API | 含义 |
| ---- | ---- | ---- |
| 1 | `vabs(x)` | 计算 `|x|` |
| 2 | `vmuls(abs_x, -1)` | 得到 `-|x|` |
| 3 | `vexp(neg_abs)` | 计算 `exp(-|x|)` |
| 4 | `vadds(exp_res, 1)` | 计算 `1 + exp(-|x|)` |
| 5 | `vlog(add_res)` | 计算 `ln(1 + exp(-|x|))` |
| 6 | `vmaxs(x, 0)` | 计算 `max(x, 0)` |
| 7 | `vadd(max_res, log_res)` | 合成最终输出 |

该方案的优点是：

- 与 Ascend C 方案使用相同的稳定公式，便于两种实现对齐。
- 完全由逐元素 API 组成，天然适合 TBE DSL 表达。
- 不涉及 reduce、broadcast、reshape 等复杂调度，Auto Schedule 即可覆盖主体场景。
- Softplus 不涉及 reshape，可使用 `@register_op_compute` 参与 UB 自动融合。

### dtype 策略

当前版本对外暴露 `fp16/fp32` 两种输入输出类型，推荐设计如下：

- `fp32` 输入：直接以 `fp32` 执行全流程计算。
- `fp16` 输入：默认保持 `fp16` 输出；若平台支持且精度优先，可先提升到 `fp32` 做 `exp/log` 计算，再在末尾 `cast_to(fp16)`。
- 对 `vlog`，默认可使用 `high_performance`；若误差更敏感，可切到 `impl_mode="high_precision"`。

这样设计的原因是 Softplus 对 `exp` 与 `log` 精度较敏感，尤其在靠近 0 的区间更容易受到舍入误差影响。若采用升精路径，需要保留原始 placeholder，避免在 `tensor_list` 中误传中间 Tensor。

### 调度与编译设计

TBE 定义函数建议采用标准 DSL 编译流程：

1. 解析输入 shape 和 dtype。
2. 使用 `tvm.placeholder` 构造输入 Tensor。
3. 调用 `softplus_compute` 生成输出 Tensor。
4. 进入 `tvm.target.cce()` 上下文。
5. 使用 `tbe.dsl.auto_schedule` 生成 schedule。
6. 调用 `tbe.dsl.build` 完成编译。

编译配置建议至少包含：

- `name`：算子名，默认 `softplus`
- `tensor_list`：原始输入 placeholder 与输出 Tensor

由于 Softplus 是典型逐元素算子，首版无需手工 schedule；当后续出现明显性能瓶颈时，再评估是否切换为更强定制能力的 TIK 或 Ascend C 实现。

### TBE 伪代码

```python
from tbe import tvm
from tbe import dsl

def softplus_compute(x, y, kernel_name="softplus"):
    ori_dtype = x.dtype.lower()
    compute_dtype = ori_dtype

    if ori_dtype == "float16":
        # 精度优先场景可切到 float32，再在末尾 cast 回 float16
        compute_dtype = "float32"
        x_compute = dsl.cast_to(x, compute_dtype)
    else:
        x_compute = x

    abs_x = dsl.vabs(x_compute)
    neg_abs_x = dsl.vmuls(abs_x, tvm.const(-1.0, compute_dtype))
    exp_x = dsl.vexp(neg_abs_x)
    add_x = dsl.vadds(exp_x, tvm.const(1.0, compute_dtype))
    log_x = dsl.vlog(add_x)
    max_x = dsl.vmaxs(x_compute, tvm.const(0.0, compute_dtype))
    res = dsl.vadd(max_x, log_x)

    if compute_dtype != ori_dtype:
        res = dsl.cast_to(res, ori_dtype)
    return res
```

### 与 Ascend C 方案的关系

- Ascend C 方案强调显式分核、tile 切分与搬运流水，性能可控性更强。
- TBE 方案强调 DSL 计算描述与自动调度，开发效率更高。
- 两种方案共享同一数学公式，因此 TBE 很适合作为 Ascend C 版本的精度对照与功能基线。

## 测试

建议测试覆盖以下场景：

- 功能测试：与 NumPy 基线 `max(x, 0) + log1p(exp(-abs(x)))` 对比。
- dtype 测试：`fp16`、`fp32`。
- shape 测试：标量等价场景、`[1]`、`[1024]`、`[32, 768]`、大尺寸一维向量。
- 边界值测试：`x` 取 `-20`、`-10`、`0`、`10`、`20` 等区间，验证数值稳定性。
- 一致性测试：Ascend C 与 TBE 输出做逐元素误差对比。
- 接口测试：若最终接入 `aclnn` 封装，补充多次调用与回归测试。

## 关联的 Issue

暂无

## 文档更新

- 补充 TBE 侧设计方案
- 补充算子信息库、参数校验、调度编译与 dtype 策略说明
- 清理 Mermaid 导出后误插入的冗余 SVG 内容

## 类型标签

- 新特性
- 文档更新
- 其他，请描述：社区任务要求的 Softplus 设计文档补充

## 参考资料

- [Softplus ONNX 算子接口参考](https://www.hiascend.com/document/detail/zh/canncommercial/850/API/aolapi/atlasoxol_09_0153.html)
- [DSL 简介：TBE DSL 与 Auto Schedule](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850alpha002/opdevg/tbeaicpudevg/atlasopdev_10_0032.html)
- [计算实现：TBE DSL 算子代码组织与 placeholder / compute / build 流程](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha003/opdevg/tbeaicpudevg/atlasopdev_10_0037.html)
- [DSL 算子泛化：shape / dtype 从输入获取并做通用校验](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/82RC1/opdevg/tbeaicpudevg/atlasopdev_10_0044.html)
- [入门示例：TBE DSL 自定义算子实现样例](https://www.hiascend.com/document/detail/zh/canncommercial/700/operatordev/tbeaicpudevg/atlasopdev_10_0033.html)
- [check_op_params 接口说明](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/800alpha001/apiref/aicpuopapi/atlasoputilsapi_07_0004.html)
- [register_op_compute 接口说明](https://www.hiascend.com/document/detail/zh/canncommercial/700/operatordev/tbeaicpudevg/atlastbecommon_07_0007.html)
- [api_check_support 接口说明](https://www.hiascend.com/document/detail/zh/canncommercial/700/operatordev/tbeaicpudevg/atlasplatform_07_0004.html)
- [vabs 接口说明](https://www.hiascend.com/document/detail/zh/canncommercial/80RC2/apiref/opdevgapi/atlaste_07_0013.html)
- [vexp 接口说明](https://www.hiascend.com/document/detail/zh/canncommercial/800/apiref/aicpuopapi/atlaste_07_0012.html)
- [vlog 接口说明](https://www.hiascend.com/document/detail/zh/canncommercial/800/apiref/aicpuopapi/atlaste_07_0011.html)
- [vadd 接口说明](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/81RC1alpha002/apiref/aicpuopapi/atlaste_07_0002.html)
