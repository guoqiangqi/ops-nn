# IrInstanceNum 与 optional 输入

`IrInstanceNum` 必须与 IR 输入总数一致，逐 index 标明该路输入是否实例化。

## 基本规则

| 输入存在情况 | IrInstanceNum |
|---|---|
| 该路有效 | `1` |
| optional 不传，shape 为空 | `0` |

如果 inputs 里给了非空 optional shape 或常量 tensor，该 index 必须标 `1`。

## optional 构造

传常量 tensor：

```cpp
{{{len}, {len}}, ge::DT_INT64, ge::FORMAT_ND, true, data}
```

不传：

```cpp
{{{}, {}}, ge::DT_INT64, ge::FORMAT_ND}
```

## def 标 OPTIONAL 不代表 tiling 可不传

逐 index 检查 tiling 访问方式：

```bash
rg 'OPTIONAL|Input\("' <op_root>/op_host/*_def.cpp
rg 'GetInputShape|GetOptionalInputShape|GetOptionalInputTensor' <op_root>/op_host
```

| tiling 访问方式 | UT 策略 |
|---|---|
| `GetOptionalInputShape/Tensor` 且判空 | 可按分支选择传或不传 |
| `GetInputShape(idx)->...` 且未判空 | 正例必须传合法 tensor，`IrInstanceNum=1` |
| 前置校验判空成功但后续又强访问 | 不要写无该 optional 的 tiling 正例 |

负例若只期望 `GRAPH_FAILED`，应让它在前置校验阶段失败，避免进入后续空指针路径。
