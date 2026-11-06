# ApplyAdam / ApplyAdamW E2E 的 TTK 依赖说明

本文件记录 `ttk_e2e_apply_adam_st.csv` / `ttk_e2e_apply_adam_w_st.csv` 对 TTK
（ops-test-kit）版本的依赖，以及两个可由最小用例复现的框架问题。

## 结论

- **仓库 CI 口径不依赖额外补丁**：`scripts/ci/ops_st_test.sh` 克隆
  `https://gitcode.com/cann/ops-test-kit.git` 的公开 master，并以
  `--run 1 --compare close` 执行。该口径下本 PR 的 E2E 用例通过。
- **默认多轮（`--run 3`）与 E2E `cross_check` 依赖一个尚未公开的 TTK 修复**。
  截至 2026-11-06，公开 master `e860e06c82b7a52465b11c2c2b03c977c07d529f`
  不包含该修复，因此这两项应记为**外部依赖阻塞**，不能用 `--run 1` 代替默认
  多轮验证。
- 本机曾使用基于 `2d9f5af` 的本地补丁 `0c95a2f` 做验证；该提交只存在于本地，
  未推送、未公开，**不能作为可安装依赖或公开复现依据**。

## 两个可复现问题

### 1. out 状态跨轮累积（默认多轮）

命令（公开 TTK master）：

```bash
python3 -m ttk e2e \
  -i optim/apply_adam/tests/st/arch35/ttk_e2e_apply_adam_st.csv \
  -t e2e_npu_apply_adam_fp32_nes1 \
  --plugin optim/apply_adam/tests \
  --compare close --task-prof false --no-memory-check
```

现象：默认 `--run 3` 时 `var/m/v` 三个输出均与 golden 不一致（precision 0%），
因为 torch_npu 的 `.out` schema 未带 `Tensor(a!)` 写别名，TTK 的
`mutable_slots` 为空，warmup/多轮 staging 不退回复位 out 张量。

### 2. third-party 未拿到 out 状态（E2E cross_check）

```bash
python3 -m ttk e2e \
  -i optim/apply_adam/tests/st/arch35/ttk_e2e_apply_adam_st.csv \
  -t e2e_npu_apply_adam_fp32_nes1 \
  --plugin optim/apply_adam/tests \
  --config <ttk.conf.yaml with remote.endpoints> \
  --compare cross_check --provider torch --run 1 \
  --task-prof false --no-memory-check
```

现象：TTK 把 out 当纯输出从 third_party 输入中过滤，E2E provider 拿不到
var/m/v；xpu-server 返回 400：

```
npu_apply_adam third_party needs out=(var, m, v) from the .out schema
```

TTK 侧日志为 `cross_check configured but no third_party output`，最终
`GOLDEN_FAILURE`。这不是算子不支持，也不是数值参考错误。

## 需要的框架修复（供 TTK 仓处理，不在本 PR 内）

1. `out` 张量即使 schema 无写别名，也应按写参数参与多轮 staging；
2. 可变槽为 `Tensor[]` 时逐元素克隆；
3. E2E third_party 输入/名称/dtype 中应包含 `Tensor[] out` 状态。

本地参考补丁：`ops-test-kit` `0c95a2f`（基于 `2d9f5af`），仅用于本机验证，
不可获取。

## 恢复验证的方法

当公开 TTK 包含上述修复后，用同一组命令重跑：

- 默认多轮：去掉 `--run 1`，期望 2/2 PASS；
- cross_check：保留 `--config`，期望 2/2 PASS，并在日志中看到 provider 实际执行。

记录实际使用的 TTK commit；不要用 `--run 1` 或 monkey patch 代替上述验证。
