# wts_arq (WtsARQ)

Weights adaptive range fake quantization（权重自适应范围伪量化），面向 AMCT 量化感知训练（QAT）场景的图内算子。

## 功能

根据输入的量化范围下界 `w_min`、上界 `w_max`（与 `w` 同 rank，每维等于 `w` 对应维或为 1，可受限广播到 `w`，两者 shape 完全相同）自适应计算量化 scale（`offset_flag=true` 时另计算 offset），对权重 `w` 执行 round-to-nearest（half-to-even）伪量化到 int8 栅格后反量化回浮点，输出 `y` 与 `w` shape/dtype 完全相同。

- `offset_flag=true`（对称带偏移）：`scale = w_max/255 - w_min/255`（先除后减），`offset = -round(w_min/scale) - 128`
- `offset_flag=false`（非对称 abs-max，默认）：`scale = max(|w_min|/128, w_max/127)`
- 除零保护：`scale < 1.1920929e-07`（float32 eps）时 `scale = 1.0`
- 伪量化：`y = (clamp(round(w/scale) + [offset], -128, 127) - [offset]) * scale`

## 规格

| 项目 | 内容 |
| --- | --- |
| IR 算子名 | `WtsARQ` |
| 输入 | `w` / `w_min` / `w_max`（float16 或 float32，三者 dtype 一致，rank 0~8，ND） |
| 输出 | `y`（shape/dtype 与 `w` 完全相同） |
| 属性 | `num_bits`（int64，默认 8，仅支持 8）、`offset_flag`（bool，默认 false） |
| 调用方式 | 仅 GE IR 图模式（无 aclnn 接口） |
| 目标芯片 | Ascend 950PR / 950DT（arch35 / DAV_3510） |
| 实现路线 | RegBase（`__simd_vf__` VF + `AscendC::Reg::*`），NDDMA 广播搬入 |

## 目录结构

- `op_graph/`：proto 注册与图模式 infer（与 canndev `REG_OP(WtsARQ)` 一致）
- `op_host/`：算子定义、InferShape（受限广播强校验）、arch35 tiling、`config/ascend950/wts_arq_binary.json`（fp16/fp32 两条编译实例）
- `op_kernel/`：arch35 RegBase kernel（`WtsArqKernel<T, RANK>`，RANK ∈ {4, 8}）
- `framework/`：图框架插件适配
- `examples/`：GE IR 图模式调用示例

## 构建

```bash
source ${ASCEND_HOME}/set_env.sh
bash build.sh --pkg --soc=ascend950 --ops=wts_arq
```
