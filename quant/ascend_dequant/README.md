# AscendDequant

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :------: |
| <term>Ascend 950PR/950DT 系列产品</term> | √ |
| <term>Atlas A3 系列产品</term> | × |
| <term>Atlas A2 系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

> 算子定义中注册的 AICore 配置为 `ascend950`、`ascend350`、`mc62`、`ascend960dt`。

## 功能说明

- 算子功能：对 INT32 输入 `x` 按 `deq_scale` 做反量化，输出 `y`（逐元素，支持广播）。

- 计算公式：

    $$
    s = reinterpret\_f32(low\_32\_bits(deq\_scale))
    $$

    $$
    acc = cast\_to\_fp32(x) * s
    $$

    $$
    acc = relu\_flag\ ?\ \max(acc, 0)\ :\ acc
    $$

    $$
    acc = sqrt\_mode\ ?\ acc * s\ :\ acc
    $$

    $$
    y = cast\_to\_dst\_type(acc)
    $$

  说明：

  - `deq_scale` 为 UINT64 时，低 32 位承载 fp32 scale 的 IEEE-754 位模式，高 32 位忽略。
  - `sqrt_mode` 为 true 时是"再乘一次同一 scale"（等价 s²），不是开方。
  - `relu_flag` 的 ReLU 作用于两次乘法之间。
  - 输出 FLOAT16 时只做一次舍入（RINT）；输出 FLOAT32 时不做窄化转换。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| x | 输入 | 待反量化的输入，对应公式中的 x；shape 与输出 y 一致；支持 1~8 维；支持空 Tensor（任一维为 0）。 | INT32 | ND |
| deq_scale | 输入 | 反量化 scale，对应公式中的 s；形状需可**右对齐广播**到 x（rank ≤ rank(x)，每个对齐维等于 x 的对应维或为 1）。 | UINT64 | ND |
| sqrt_mode | 可选属性 | 为 true 时再乘一次同一 scale（s²）；缺省 false。 | BOOL | - |
| relu_flag | 可选属性 | 为 true 时在两次乘法之间取 `max(0, ·)`；缺省 false。 | BOOL | - |
| dtype | 可选属性 | 输出数据类型：0 表示 FLOAT32，1 表示 FLOAT16；缺省 1；必须与输出 y 的实际 dtype 一致。 | INT | - |
| y | 输出 | 反量化结果，对应公式中的 y；shape 与输入 x 完全一致。 | FLOAT16、FLOAT32 | ND |

## 数据类型组合

| x | deq_scale | y | dtype |
| :--- | :--- | :--- | :--- |
| INT32 | UINT64 | FLOAT16 | 1 |
| INT32 | UINT64 | FLOAT32 | 0 |

## 约束说明

- `deq_scale` 采用**右对齐广播**语义（与 numpy 广播一致）：秩不超过 x，右对齐后每一维要么等于 x 的对应维，要么为 1；不满足时报 shape 相关错误。
- 输出 `y` 的 shape 必须与输入 `x` 完全一致，dtype 必须与属性 `dtype` 一致。
- 支持空 Tensor：`x` 任一维为 0 时不启动计算（`usedCoreNum=0`、blockDim=1，kernel 直接返回）。
- `sqrt_mode` 与 `deq_scale` 的 dtype 无互斥限制，UINT64 场景下同样支持 `sqrt_mode=true`（结果再乘一次 scale）。
- 算子为纯逐元素计算，实现按 **ND 位置语义**处理，不做 format 相关的布局推导；算子定义中注册的 NHWC/NCHW/NCDHW/NDHWC 仅为接口注册，实际计算与 ND 一致。
- 当前不提供 aclnn 接口（`ACLNNTYPE aclnn_exclude`），仅支持图模式调用。
