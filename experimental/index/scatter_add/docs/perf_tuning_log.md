# ScatterAdd 性能调优记录

## stable-last-dim-cache-v1

日期：2026-06-09

### 当前状态

- aclnn 入口保持 `aclnnScatterAdd`，内部 custom 算子名使用 `ScatterAddExp`，用于避免被内置 ScatterAdd 直接命中。
- dim=0 的 ND slice 路径保留原 `MODE_ATOMIC_BATCH`。
- 同 rank 且 dim 为最后一维的 fp32/int32 case 增加 `MODE_LAST_DIM_CACHE`：按非 dim 维分组，在 UB 内累加 row cache，再以 32B 对齐块做 atomic add 回写。
- fp16 暂不启用 last-dim cache，当前继续走 generic 路径，优先保证正确性。
- 当前 perf 集合 10 个 case 均通过正确性；中小 case 满足性能目标，大 case 仍需继续优化。

### 验证命令

```bash
cd /mnt/workspace/ops-nn_6454
bash build.sh --ops=scatter_add --experimental --soc=ascend910b --vendor_name=custom --pkg -j8
bash build_out/cann-ops-nn-custom-linux.aarch64.run --quiet --install-path=/home/developer/Ascend/cann-8.5.2/opp
source /home/developer/Ascend/cann-8.5.2/set_env.sh
source /home/developer/Ascend/cann-8.5.2/opp/vendors/custom_nn/bin/set_env.bash
printf 'load_priority=custom_nn\n' > /home/developer/Ascend/cann-8.5.2/opp/vendors/config.ini
```

```bash
cd /mnt/workspace/case_acl_scatter_add_perf
python3 /mnt/workspace/ascendoptest/run_test.py \
  -i op_new_dim.json -c case_perf_dim_sml.json \
  -a aclnn_scatter_add_perf_dim_sml_custom_stable \
  -r result_perf_dim_sml_custom_stable.csv \
  --op-path /home/developer/Ascend/cann-8.5.2/opp/vendors/custom_nn/op_api \
  --op-type custom --build --msprof --op \
  -d prof_perf_dim_sml_custom_stable -k ScatterAdd
```

### custom 与 TBE 对比

性能规则：

- custom <= 10 us：允许 custom <= TBE + 3 us。
- custom > 10 us：要求 custom <= TBE / 0.95。

| Case | Custom us | TBE us | Custom/TBE | 结论 |
| --- | ---: | ---: | ---: | --- |
| SA_PERF_SMALL_FP32_DIM1_4X5_IDX3 | 3.02 | 11.88 | 0.25 | PASS |
| SA_PERF_SMALL_FP16_DIM_NEG1_R3_2X3X6_IDX4 | 6.72 | 11.62 | 0.58 | PASS |
| SA_PERF_MEDIUM_FP32_DIM1_16X64_IDX32 | 8.94 | 15.68 | 0.57 | PASS |
| SA_PERF_MEDIUM_FP32_DIM2_R3_8X8X64_IDX32 | 17.48 | 22.16 | 0.79 | PASS |
| SA_PERF_MEDIUM_FP16_DIM_NEG1_R3_4X8X128_IDX64 | 24.50 | 24.40 | 1.00 | PASS |
| SA_PERF_MEDIUM_INT32_DIM1_16X64_IDX32 | 8.40 | 15.26 | 0.55 | PASS |
| SA_PERF_LARGE_FP32_DIM1_64X257_IDX129 | 42.78 | 28.28 | 1.51 | FAIL |
| SA_PERF_LARGE_FP32_DIM2_R3_32X16X512_IDX128 | 377.84 | 81.62 | 4.63 | FAIL |
| SA_PERF_LARGE_FP16_DIM_NEG1_R3_32X8X1024_IDX256 | 449.86 | 88.66 | 5.07 | FAIL |
| SA_PERF_LARGE_FP32_DIM2_IRREGULAR_7X33X257_IDX129 | 108.40 | 45.22 | 2.40 | FAIL |

### 已踩坑记录

- 单元素直接 atomic 写 `CopyOutData(varGm_[dstOffset], valueLocal, 1)` 会触发运行时或同步问题；当前保留 32B 对齐整块 atomic 回写。
- last-dim cache 直接整行 `CopyOutData(varGm_[varBase], rowCache, varDimSize)` 在部分大 fp32 case 上较快，但小 shape 和不规则行会错，暂不启用。
- fp16 row cache 的 half/float UB 累加路径都出现过正确性问题，当前禁用 fp16 cache。
- 在 block flush 前额外插入 `Duplicate` 和 `PipeVToMte3` 曾导致正确性回退，当前稳定实现使用标量清零、标量填充、32B 对齐块回写。

### 下一步

- 优先处理大 case：
  - `SA_PERF_LARGE_FP32_DIM2_R3_32X16X512_IDX128`
  - `SA_PERF_LARGE_FP16_DIM_NEG1_R3_32X8X1024_IDX256`
  - `SA_PERF_LARGE_FP32_DIM2_IRREGULAR_7X33X257_IDX129`
- 继续查 AscendC 标量写 UB 后 MTE3 bulk copy 的正确同步方式，确认能否恢复可靠整行 flush。
- 如果整行 flush 不可靠，改为减少 32B block flush 次数或按 index 分布做分组聚合。
- 每次形成可回退版本后更新本文档并提交 git commit。

## aligned-row-cache-v2

日期：2026-06-09

### 变更

- 修正 last-dim cache 的非对齐行写回：row cache 改为按 GM 32B block 边界布局，`cacheLead = varBase - firstBlockBase`，累加和回写都使用同一偏移。
- host tiling 中 `cacheElems` 预留最多一个 block 的前导 padding，避免 `varDim=257` 且 row 起点非 32B 对齐时 UB 越界。
- 删除未验证的非对齐 middle bulk 写回路径。该路径会从非 block 对齐的 UB 地址批量 MTE3 写回，曾导致 dim2/不规则 case 正确性失败。
- 在 row cache 复用前保留 `MTE3_MTE2` 同步，避免上一组 MTE3 写回尚未完成时下一组开始清零。

### 验证命令

```bash
cd /mnt/workspace/ops-nn_6454
bash build.sh --ops=scatter_add --experimental --soc=ascend910b --vendor_name=custom --pkg -j8
/mnt/workspace/ops-nn_6454/build_out/cann-ops-nn-custom-linux.aarch64.run --quiet --install-path=/home/developer/Ascend/cann-8.5.2/opp
source /home/developer/Ascend/cann-8.5.2/set_env.sh
source /home/developer/Ascend/cann-8.5.2/opp/vendors/custom_nn/bin/set_env.bash
printf 'load_priority=custom_nn\n' > /home/developer/Ascend/cann-8.5.2/opp/vendors/config.ini
```

```bash
cd /mnt/workspace/case_acl_scatter_add_perf
python3 /mnt/workspace/ascendoptest/run_test.py \
  -i op_new_dim.json -c case_perf_dim_sml.json \
  -a aclnn_scatter_add_perf_dim_sml_custom_alignedcache \
  -r result_perf_dim_sml_custom_alignedcache.csv \
  --op-path /home/developer/Ascend/cann-8.5.2/opp/vendors/custom_nn/op_api \
  --op-type custom --build --msprof --op \
  -d prof_perf_dim_sml_custom_alignedcache -k ScatterAdd
```

### 结果

`result_perf_dim_sml_custom_alignedcache.csv`：10/10 correctness PASS。profile kernel 均为 `ScatterAdd_exp_*_high_performance_0`，确认命中 custom kernel。

| Case | Custom us | TBE total us | Custom/TBE | 结论 |
| --- | ---: | ---: | ---: | --- |
| SA_PERF_SMALL_FP32_DIM1_4X5_IDX3 | 2.70 | 11.88 | 0.227 | PASS |
| SA_PERF_SMALL_FP16_DIM_NEG1_R3_2X3X6_IDX4 | 6.44 | 11.62 | 0.554 | PASS |
| SA_PERF_MEDIUM_FP32_DIM1_16X64_IDX32 | 6.38 | 15.68 | 0.407 | PASS |
| SA_PERF_MEDIUM_FP32_DIM2_R3_8X8X64_IDX32 | 12.24 | 22.16 | 0.552 | PASS |
| SA_PERF_MEDIUM_FP16_DIM_NEG1_R3_4X8X128_IDX64 | 25.20 | 24.40 | 1.033 | PASS |
| SA_PERF_MEDIUM_INT32_DIM1_16X64_IDX32 | 6.02 | 15.26 | 0.394 | PASS |
| SA_PERF_LARGE_FP32_DIM1_64X257_IDX129 | 19.58 | 28.28 | 0.692 | PASS |
| SA_PERF_LARGE_FP32_DIM2_R3_32X16X512_IDX128 | 96.58 | 81.62 | 1.183 | FAIL |
| SA_PERF_LARGE_FP16_DIM_NEG1_R3_32X8X1024_IDX256 | 458.00 | 88.66 | 5.166 | FAIL |
| SA_PERF_LARGE_FP32_DIM2_IRREGULAR_7X33X257_IDX129 | 43.34 | 45.22 | 0.958 | PASS |

### 当前判断

- 之前“不对”的主因不是 built-in 截胡；ascendoptest profile 已确认命中 `ScatterAdd_exp_*` custom kernel。
- 真正的错误来自非对齐行写回模型：row cache 按 row 起点布局，但 bulk `DataCopy` 需要 block 对齐源/目的布局。aligned row cache 后该问题消失。
- 剩余性能缺口集中在：
  - `SA_PERF_LARGE_FP32_DIM2_R3_32X16X512_IDX128`：正确但 96.58 us，目标约 85.92 us。
  - `SA_PERF_LARGE_FP16_DIM_NEG1_R3_32X8X1024_IDX256`：仍走 generic 路径，458 us，需单独优化 fp16 last-dim。

## row-read-write-cache-v3

日期：2026-06-09

### 变更

- 对整行 32B 对齐的 last-dim cache case，先把 self row 读入 UB，在 UB 内累加后普通写回，避免无冲突行仍使用 atomic add。
- 非整行对齐 case 保持 v2 的 block-aligned row cache + atomic add 写回，继续覆盖 `varDim=257` 这类非对齐行。
- atomic add 只在非对齐分支打开，整行对齐分支显式使用普通写回。

### 验证命令

```bash
cd /mnt/workspace/case_acl_scatter_add_perf
python3 /mnt/workspace/ascendoptest/run_test.py \
  -i op_new_dim.json -c case_perf_dim_sml.json \
  -a aclnn_scatter_add_perf_dim_sml_custom_rowrw_probe \
  -r result_perf_dim_sml_custom_rowrw_probe.csv \
  --op-path /home/developer/Ascend/cann-8.5.2/opp/vendors/custom_nn/op_api \
  --op-type custom --build --msprof --op \
  -d prof_perf_dim_sml_custom_rowrw_probe -k ScatterAdd
```

### 结果

`result_perf_dim_sml_custom_rowrw_probe.csv`：10/10 correctness PASS。profile kernel 均为 `ScatterAdd_exp_*_high_performance_0`，确认命中 custom kernel。

| Case | Custom us | TBE total us | Custom/TBE | 结论 |
| --- | ---: | ---: | ---: | --- |
| SA_PERF_SMALL_FP32_DIM1_4X5_IDX3 | 2.78 | 11.88 | 0.234 | PASS |
| SA_PERF_SMALL_FP16_DIM_NEG1_R3_2X3X6_IDX4 | 6.24 | 11.62 | 0.537 | PASS |
| SA_PERF_MEDIUM_FP32_DIM1_16X64_IDX32 | 6.06 | 15.68 | 0.386 | PASS |
| SA_PERF_MEDIUM_FP32_DIM2_R3_8X8X64_IDX32 | 10.68 | 22.16 | 0.482 | PASS |
| SA_PERF_MEDIUM_FP16_DIM_NEG1_R3_4X8X128_IDX64 | 23.34 | 24.40 | 0.957 | PASS |
| SA_PERF_MEDIUM_INT32_DIM1_16X64_IDX32 | 5.96 | 15.26 | 0.391 | PASS |
| SA_PERF_LARGE_FP32_DIM1_64X257_IDX129 | 20.32 | 28.28 | 0.719 | PASS |
| SA_PERF_LARGE_FP32_DIM2_R3_32X16X512_IDX128 | 71.42 | 81.62 | 0.875 | PASS |
| SA_PERF_LARGE_FP16_DIM_NEG1_R3_32X8X1024_IDX256 | 457.10 | 88.66 | 5.156 | FAIL |
| SA_PERF_LARGE_FP32_DIM2_IRREGULAR_7X33X257_IDX129 | 43.84 | 45.22 | 0.969 | PASS |

### 当前判断

- `SA_PERF_LARGE_FP32_DIM2_R3_32X16X512_IDX128` 已达标。之前 v2 的 96.58 us 来自 atomic 写回；rowrw 后 custom 单 kernel 71.42 us，TBE 多 kernel 合计 81.62 us。
- 剩余唯一不达标项是 fp16 large last-dim。当前 tiling 仍排除 fp16 last-dim cache，因此该 case 走 generic 单元素 atomic 路径。
- 下一步验证 fp16 是否可以复用 rowrw 的整行对齐普通写回分支；旧 fp16 cache probe 失败发生在 v2 atomic cache 路径，不能直接代表 rowrw 分支。

## fp16-rowrw-probe-v4

日期：2026-06-09

### 变更

- 临时放开 host tiling 中 fp16 对 `MODE_LAST_DIM_CACHE` 的限制，验证 fp16 是否可复用 v3 的整行对齐 row read/write cache。
- 该探针没有保留到代码中；验证后已回退到 `row-read-write-cache-v3` 的正确实现。

### 验证命令

```bash
cd /mnt/workspace/case_acl_scatter_add_perf
python3 /mnt/workspace/ascendoptest/run_test.py \
  -i op_new_dim.json -c case_perf_dim_sml.json \
  -a aclnn_scatter_add_perf_dim_sml_custom_fp16_rowrw_probe \
  -r result_perf_dim_sml_custom_fp16_rowrw_probe.csv \
  --op-path /home/developer/Ascend/cann-8.5.2/opp/vendors/custom_nn/op_api \
  --op-type custom --build --msprof --op \
  -d prof_perf_dim_sml_custom_fp16_rowrw_probe -k ScatterAdd
```

### 结果

`result_perf_dim_sml_custom_fp16_rowrw_probe.csv`：fp32/int32 仍通过，fp16 small/medium/large 均正确性失败。profile kernel 为 `ScatterAdd_exp_*_high_performance_0`，确认仍命中 custom kernel，不是 built-in 截胡。

| Case | Custom us | Correctness | 备注 |
| --- | ---: | --- | --- |
| SA_PERF_SMALL_FP16_DIM_NEG1_R3_2X3X6_IDX4 | 3.44 | FAIL | 输出接近 self 或只累加部分 src |
| SA_PERF_MEDIUM_FP16_DIM_NEG1_R3_4X8X128_IDX64 | 15.36 | FAIL | 输出接近 self 或只累加部分 src |
| SA_PERF_LARGE_FP16_DIM_NEG1_R3_32X8X1024_IDX256 | 309.52 | FAIL | 误差比例约 21.58% |

### 当前判断

- fp16 不能简单启用当前 row cache。问题不是性能调参，也不是 custom 未命中，而是 half row cache 的标量 `GetValue/SetValue` 读改写模型在该路径下不可靠。
- 当前正确版本继续保持 fp16 走 generic atomic 路径，作为后续优化的回退基线。
- 下一步需要避开 half 标量 row cache：优先参考成熟 `index/scatter_elements_v2` / `index/scatter_add` 中 fp16 scatter-add 的 SIMT/atomic 或 workspace cast 路线，或实现 fp16 专用的向量化/分块策略。

## fp16-simt-probe-v5

日期：2026-06-09

### 变更

- 临时新增 `MODE_LAST_DIM_SIMT`，只让 fp16 last-dim case 走 `AscendC::Simt::AtomicAdd` 单元素写回，目标是去掉 generic 路径每个元素 32B atomic block 的写放大。
- 该探针在 910B 上能编译、能运行、profile 仍显示 custom kernel，但 fp16 正确性失败；代码已回退，不保留到稳定实现。

### 验证命令

```bash
cd /mnt/workspace/case_acl_scatter_add_perf
python3 /mnt/workspace/ascendoptest/run_test.py \
  -i op_new_dim.json -c case_perf_dim_sml.json \
  -a aclnn_scatter_add_perf_dim_sml_custom_simt_probe \
  -r result_perf_dim_sml_custom_simt_probe.csv \
  --op-path /home/developer/Ascend/cann-8.5.2/opp/vendors/custom_nn/op_api \
  --op-type custom --build --msprof --op \
  -d prof_perf_dim_sml_custom_simt_probe -k ScatterAdd
```

### 结果

`result_perf_dim_sml_custom_simt_probe.csv`：fp32/int32 仍通过，fp16 small/medium/large 均正确性失败。profile kernel 均为 `ScatterAdd_exp_*_high_performance_0`，确认不是 built-in 截胡。

| Case | Custom us | Correctness | 备注 |
| --- | ---: | --- | --- |
| SA_PERF_SMALL_FP16_DIM_NEG1_R3_2X3X6_IDX4 | 2.52 | FAIL | 误差比例约 47.22%，输出接近 self |
| SA_PERF_MEDIUM_FP16_DIM_NEG1_R3_4X8X128_IDX64 | 7.18 | FAIL | 误差比例约 39.04%，输出接近 self |
| SA_PERF_LARGE_FP16_DIM_NEG1_R3_32X8X1024_IDX256 | 8.46 | FAIL | 误差比例约 21.92%，输出接近 self |

### 当前判断

- 910B 编译器接受 SIMT 写法，但 `Simt::AtomicAdd<half>` 在该 custom kernel 路径下没有形成正确 fp16 scatter-add 结果，不能作为优化路线。
- 低耗时来自实际累加缺失或大量累加未生效，不是可用性能数据。
- 后续 fp16 仍应走 AIV 路线：避免 half 标量 row cache，优先尝试 fp16 输入转 float cache 累加后 cast 回 half，或只对大 fp16 case 做更少 block flush 的分组策略。

## fp16-float-cache-probe-v6

日期：2026-06-09

### 变更

- 临时新增 `MODE_LAST_DIM_FLOAT_CACHE`，只让 fp16 last-dim same-rank case 走 float row cache。
- 路径为：self half 行读入 UB，`Cast` 到 float row cache，按 index 标量累加 half src，最后 cast 回 half 并整行写回。
- 该探针在 910B 上能编译、能运行、profile 仍显示 custom kernel，但 fp16 正确性失败；代码已回退，不保留到稳定实现。

### 验证命令

```bash
cd /mnt/workspace/case_acl_scatter_add_perf
python3 /mnt/workspace/ascendoptest/run_test.py \
  -i op_new_dim.json -c case_perf_dim_sml.json \
  -a aclnn_scatter_add_perf_dim_sml_custom_fp16_floatcache_probe \
  -r result_perf_dim_sml_custom_fp16_floatcache_probe.csv \
  --op-path /home/developer/Ascend/cann-8.5.2/opp/vendors/custom_nn/op_api \
  --op-type custom --build --msprof --op \
  -d prof_perf_dim_sml_custom_fp16_floatcache_probe -k ScatterAdd
```

### 结果

`result_perf_dim_sml_custom_fp16_floatcache_probe.csv`：fp32/int32 仍通过，fp16 small/medium/large 均正确性失败。profile kernel 均为 `ScatterAdd_exp_*_high_performance_0`，确认不是 built-in 截胡。

| Case | Custom us | Correctness | 错误比例 | 备注 |
| --- | ---: | --- | ---: | --- |
| SA_PERF_SMALL_FP16_DIM_NEG1_R3_2X3X6_IDX4 | 2.70 | FAIL | 44.44% | 输出接近 self，部分 index 未累加 |
| SA_PERF_MEDIUM_FP16_DIM_NEG1_R3_4X8X128_IDX64 | 7.28 | FAIL | 39.36% | 输出接近 self，部分 index 未累加 |
| SA_PERF_LARGE_FP16_DIM_NEG1_R3_32X8X1024_IDX256 | 8.40 | FAIL | 22.08% | 输出接近 self，低耗时不可作为有效性能 |

### 当前判断

- fp16 float row cache 与 half row cache、SIMT probe 表现一致：耗时很低，但累加没有可靠进入最终输出。
- 910B 上当前 scalar `GetValue/SetValue` 操作 row cache 后再 vector cast/writeback 的模型不可靠，不能作为可保留路线。
- 后续优化需要避免 fp16 UB row cache 的标量读改写，优先考虑减少 generic 路径的 32B atomic 写放大，或复用成熟 scatter kernel 中的 AIV/MicroAPI 分组累加模式。

## fp16-block-atomic-probe-v7

日期：2026-06-09

### 变更

- 临时新增 `MODE_LAST_DIM_BLOCK_ATOMIC`，只让 fp16 last-dim same-rank case 走 32B block 聚合 atomic 路径。
- 目标是减少 generic 路径的 32B atomic 写放大：每行按目标 32B block 收集 src，遇到同 lane 重复则先 flush 当前 block，再继续收集。
- 该探针保留在本 checkpoint 中用于后续回溯，但当前不是正确版本。

### 验证命令

```bash
cd /mnt/workspace/ops-nn_6454
bash build.sh --ops=scatter_add --experimental --soc=ascend910b --vendor_name=custom --pkg -j8
/mnt/workspace/ops-nn_6454/build_out/cann-ops-nn-custom-linux.aarch64.run --quiet --install-path=/home/developer/Ascend/cann-8.5.2/opp
source /home/developer/Ascend/cann-8.5.2/set_env.sh
source /home/developer/Ascend/cann-8.5.2/opp/vendors/custom_nn/bin/set_env.bash
printf 'load_priority=custom_nn\n' > /home/developer/Ascend/cann-8.5.2/opp/vendors/config.ini
```

```bash
cd /mnt/workspace/case_acl_scatter_add_perf
python3 /mnt/workspace/ascendoptest/run_test.py \
  -i op_new_dim.json -c case_perf_dim_sml.json \
  -a aclnn_scatter_add_perf_dim_sml_custom_fp16_blockatomic_probe \
  -r result_perf_dim_sml_custom_fp16_blockatomic_probe.csv \
  --op-path /home/developer/Ascend/cann-8.5.2/opp/vendors/custom_nn/op_api \
  --op-type custom --build --msprof --op \
  -d prof_perf_dim_sml_custom_fp16_blockatomic_probe -k ScatterAdd
```

### 结果

`result_perf_dim_sml_custom_fp16_blockatomic_probe.csv`：fp32/int32 仍通过，fp16 small/medium/large 均正确性失败。profile kernel 均为 `ScatterAdd_exp_*_high_performance_0`，确认仍命中 custom kernel。

| Case | Custom us | Correctness | 错误比例 | 备注 |
| --- | ---: | --- | ---: | --- |
| SA_PERF_SMALL_FP16_DIM_NEG1_R3_2X3X6_IDX4 | 2.42 | FAIL | 44.44% | 输出接近 self，累加未可靠生效 |
| SA_PERF_MEDIUM_FP16_DIM_NEG1_R3_4X8X128_IDX64 | 6.52 | FAIL | 38.75% | 输出接近 self，累加未可靠生效 |
| SA_PERF_LARGE_FP16_DIM_NEG1_R3_32X8X1024_IDX256 | 7.64 | FAIL | 22.13% | 输出接近 self，低耗时不可作为有效性能 |

### 当前判断

- 仅减少 atomic flush 次数不能解决 fp16 正确性；问题仍集中在 half UB 标量写入后经 MTE3 atomic 写回的可见性/同步模型。
- 这条路线与 row cache、float cache、SIMT 的现象一致：profile 耗时很好，但输出缺少大量 src 累加。
- 后续若继续 fp16 large 优化，应避免 half UB 标量组包后直接写回，转向成熟 AIV/MicroAPI 或 workspace cast/reduce 路线。
