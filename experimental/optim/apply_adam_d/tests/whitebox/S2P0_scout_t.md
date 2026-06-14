# S2P0 Scout-T：ApplyAdamD tiling 侦察报告

- 平台：ascend910b（DAV_2201）；无 arch35 隔离（端侧原生 AscendC 扁平目录）。
- tiling 入口（P0）：`op_host/apply_adam_d_tiling.cpp` → `ApplyAdamDTilingFunc`，`IMPL_OP_OPTILING(ApplyAdamD)`。

## #include / 外部引用
- `register/op_def_registry.h`、`op_common/log/log.h`、`op_common/op_host/util/{math_util,platform_util}.h`
- `../op_kernel/apply_adam_d_tiling_data.h`（TilingData 结构）
- `../op_kernel/apply_adam_d_tiling_key.h`（`ASCENDC_TPL_*` schema + `ASCENDC_TPL_SEL_PARAM`）

## 平台判断分支求值（目标 ascend910b）
- `GetPlatformInfo`：取 `GetCoreNumAiv()`（48）+ UB size（192KB）。无 SoC 条件编译分支；ascend910b 唯一 AddConfig。
- `GetUbBlockSize`=32B；`typeSize`=fp32:4 / fp16,bf16:2 → `alignElem`=fp32:8 / fp16,bf16:16。

## 分支可达性
| 分支 | 触发 | 可达性 |
|------|------|--------|
| empty tensor | totalNum<=0 → blockFactor=0, usedCoreNum=1 | reachable（kernel Process 早退） |
| totalNum < alignElem | 单核 blockFactor=totalNum | reachable |
| totalNum >= alignElem | 多核 CeilAlign，usedCoreNum=CeilDiv | reachable |
| UB 切分 | ubFactor=FloorAlign(availableUb/bytePerElem,256)，bytePerElem fp32:64/fp16:52 | reachable |
| SelectTilingKey | dtypeKey∈{C_DT_FLOAT(0),C_DT_FLOAT16(1),C_DT_BF16(27)} × useNesterov{0,1} | reachable（6 组合） |

## 关键结论
- **TilingKey 仅由 var.dtype × use_nesterov 决定，与 shape 无关**（`SelectTilingKey` 不读 shape）。
- dtype 校验：`GetShapeAttrsInfo` 限 {DT_FLOAT, DT_FLOAT16, DT_BF16}，否则 GRAPH_FAILED（host 拒绝）。
- 6 TilingKey 全部 reachable，无平台死分支。
