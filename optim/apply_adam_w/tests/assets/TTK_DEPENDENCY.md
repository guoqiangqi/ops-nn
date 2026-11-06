# ApplyAdamW E2E 的 TTK 依赖说明

`ttk_e2e_apply_adam_w_st.csv` 与 ApplyAdam 的 E2E 用例共用同一组 TTK 行为：

- 仓库 CI（公开 TTK master + `--run 1 --compare close`）不依赖额外补丁；
- 默认多轮 `--run 3` 与 E2E `cross_check` 依赖尚未公开的 TTK 修复（out 状态
  多轮复位、`Tensor[] out` 传入 third_party），应记为外部依赖阻塞；
- 本地补丁 `ops-test-kit 0c95a2f`（基于 `2d9f5af`）只在本机使用，不可获取，
  不能作为安装依赖。

完整说明、最小复现命令和期望行为见
[`optim/apply_adam/tests/assets/TTK_DEPENDENCY.md`](../../../apply_adam/tests/assets/TTK_DEPENDENCY.md)。

ApplyAdamW 额外说明：`apply_adam_w_def.cpp` 的七个标量与 var/m/v 同为
`dataType`，bf16/fp16 入口消费按张量 dtype 舍入后的标量；E2E golden 与
third_party provider 均用 `_scalar_like_state` 复现，FP32 无变化。
