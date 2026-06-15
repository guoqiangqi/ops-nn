# 模板穿刺结果 — apply_ftrl_bf16_scalar_cast

> 迭代二穿刺（验证迭代三任务）。判定口径：编译通过 + 真实 NPU 运行 + 三输出比对达标（bf16 容差）。

## 状态：✅ 通过

| 维度 | 内容 |
|------|------|
| Task Name | apply_ftrl_bf16_scalar_cast |
| TilingKey | (BF16, PAD_TAIL∈{0,1}, HAS_L1=1)（含 HAS_L1=0 编译期快路覆盖） |
| Dtype | BF16（bfloat16_t） |
| 运行环境 | **NPU（Ascend 910B3，dav-2201）** |
| 算子 / OpType | apply_ftrl / ApplyFtrl |
| kernel 来源 | 直调主线 `op_kernel/apply_ftrl.h` 的 `NsApplyFtrl::ApplyFtrl<bfloat16_t,PAD_TAIL,HAS_L1>`（与正式构建同一份计算源码） |
| 容差 | bf16 浮点计算类社区标准 2^-7≈7.81e-3：MERE<7.81e-3 且 MARE<10×=7.81e-2（spec.yaml numerical_tolerance） |
| 编译 | 通过（`--npu-arch=dav-2201`，无 "not support bf16 scalar cast" 报错） |
| NPU 运行 | 9/9 用例通过（含对齐 / 多种非对齐尾块 / l1==0 运行快路 / HAS_L1=0 编译快路 / 空 Tensor） |

## 穿刺目标（DESIGN §3.5）验证结论

1. **bf16 标量借道 Cast 正确**：lr/l1/l2/lr_power 标量在 kernel `LoadScalar` 的 `!DIRECT_SCALAR`
   分支经 `DataCopyPad -> LocalTensor<bf16> -> Vector Cast(CAST_NONE) -> fp32` 借道读取。
   - 该路径在真实 NPU 上**编译且运行成功，未被 bisheng "not support bf16 scalar cast" 阻断**。
   - **无静默错误**：标量参与每一个输出（lr=0.1 入 invLr、l1=0.01 入 gate/软阈值、l2=0.01 入
     quadratic、lr_power=0.5 入幂），若借道标量错误（如读成 0/garbage）会导致 div-by-zero→Inf/NaN
     或 gate 全错。三输出全部对齐 fp64 golden 至 bf16 ulp，反证借道标量数值正确。
2. **张量入口 / 末尾 Cast 正确**：bf16 入口 `Cast(fp32, bf16, CAST_NONE)`、末尾 `Cast(bf16, fp32, CAST_RINT)`
   数值正确；最大绝对误差稳定在 ~7.8e-3（≈ O(1~2) 处单个 bf16 ulp），表明误差由末尾量化主导，非借道/算法缺陷。
3. **两级尾块对齐正确**：非对齐尾块（4097/12716/257/33）DMA 32B pad + fp32 域 Duplicate 补
   [32B,256B) 缺口，无 507035 向量核异常，尾块结果与对齐用例同精度。

## 用例与指标（真实 NPU，三输出全比对）

| 用例 | N | padTail | hasL1 | l1 | var MERE/MARE | accum MERE/MARE | linear MERE/MARE | 结果 |
|------|---|---------|-------|----|---------------|------------------|-------------------|------|
| C01_aligned_256_l1   | 256   | 0 | 1 | 0.01  | 1.19e-3 / 3.73e-3 | 1.33e-3 / 3.56e-3 | 1.37e-3 / 3.52e-3 | PASS |
| C02_aligned_1024_l1  | 1024  | 0 | 1 | 0.01  | 1.14e-3 / 3.77e-3 | 1.31e-3 / 3.72e-3 | 1.39e-3 / 3.76e-3 | PASS |
| C03_tail_4097_l1     | 4097  | 1 | 1 | 0.01  | 1.14e-3 / 3.88e-3 | 1.31e-3 / 3.83e-3 | 1.38e-3 / 3.88e-3 | PASS |
| C04_tail_12716_l1    | 12716 | 1 | 1 | 0.005 | 1.15e-3 / 3.87e-3 | 1.31e-3 / 3.87e-3 | 1.38e-3 / 3.89e-3 | PASS |
| C05_l1zero_fastpath  | 1024  | 0 | 1 | 0.0   | 1.17e-3 / 3.77e-3 | 1.31e-3 / 3.72e-3 | 1.39e-3 / 3.76e-3 | PASS |
| C06_hasl1_0_compile  | 4097  | 1 | 0 | 0.0   | 1.16e-3 / 3.81e-3 | 1.31e-3 / 3.83e-3 | 1.38e-3 / 3.88e-3 | PASS |
| C07_small_tail_257   | 257   | 1 | 1 | 0.01  | 1.11e-3 / 3.53e-3 | 1.41e-3 / 3.62e-3 | 1.29e-3 / 3.79e-3 | PASS |
| C08_tail_33_minimal  | 33    | 1 | 1 | 0.01  | 1.26e-3 / 3.27e-3 | 1.40e-3 / 3.04e-3 | 1.21e-3 / 2.98e-3 | PASS |
| C09_empty_tensor     | 0     | 0 | 1 | 0.01  | empty -> PASS     | empty -> PASS     | empty -> PASS     | PASS |

- 所有 MERE ≤ 1.41e-3 ≪ 7.81e-3；所有 MARE ≤ 3.89e-3 ≪ 7.81e-2（裕量 ~20×）。
- max_abs ≈ 7.8e-3 上限即 O(1~2) 量级单个 bf16 ulp，符合末尾 Cast 量化预期。
- 近零 golden 元素按绝对容差 atol=2e-2（bf16 刻度）判定，全用例 nz_fail=0（参 PROBE_SUMMARY #3）。

## 工程

| 文件 | 说明 |
|------|------|
| `op_kernel/apply_ftrl_st_kernel.asc` | bf16 模板入口（4 个 `DEFINE_ST_ENTRY`，实例化主线 `ApplyFtrl<bfloat16_t,…>`） |
| `op_host/apply_ftrl_st.asc` | Host + main：tiling + `<<<>>>` 启动 + 三输出回读（bf16=2B，复用 fp16 字节布局） |
| `op_host/data_utils.h` | 读写 .bin 工具（复用） |
| `scripts/gen_data.py` | bf16 输入/标量生成（ml_dtypes.bfloat16）+ fp64 golden 落盘 |
| `scripts/golden.py` | fp64 高精度 FTRL golden（对标 spec.yaml formula） |
| `scripts/verify_result.py` | bf16 容差比对（MERE/MARE + 近零绝对容差） |
| `CMakeLists.txt` / `run.sh` | 一键编译 + 真实 NPU 逐用例运行 |

## 复现

```bash
cd experimental/optim/apply_ftrl/probe/apply_ftrl_bf16_scalar_cast
bash run.sh                 # 编译 + 真实 NPU 运行（9 用例）
bash run.sh --skip-build    # 复用已编译产物
```

## 给迭代三整合的结论

- bf16 路径（含标量借道 Cast、张量入口/末尾 Cast、两级尾块对齐）在真实 NPU 上数值正确，
  主线 `op_kernel/apply_ftrl.h` 的 bf16 模板可直接用于迭代三整合，无需修改。
- bf16 验证/比对脚本的近零阈值需按 bf16 刻度（NEAR_ZERO=ATOL=2e-2）放大（约 fp16 框架 8×），
  ST/UT 复用时同步采用。
