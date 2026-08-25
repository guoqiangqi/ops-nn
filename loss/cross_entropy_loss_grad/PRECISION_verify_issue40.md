# celossgrad_test00 精度验证报告（issue #40 补充：两次运行精度是否正常）

## 背景
前两次真机复现（`VERIFY_repro.md`）只判定了「是否 core」与「输出是否有限」，用的是随机数据、**未做 golden 精度比对**，因此无法回答“精度是否正常”。本报告用算子仓自带权威 golden（`loss/cross_entropy_loss_grad/tests/assets/golden.py`，torch CPU 参考）对同一份固定输入做带容差(0.0001)的精度验证。

## 方法（可重跑）
- 用例规格：reduction=sum, ignore_index=-100, label_smoothing=0.3；log_prob(452,22769)fp32 / target(452,)int32 / weight(22769,)fp32，ND。
- `prec/gen_and_golden.py`：固定 `seed=20260825` 生成输入并落盘 `*.bin`，调 golden.py 生成 `golden.bin`。
- `prec/prec_celossgrad.cpp`：aclnn 两段式 API，**读入同一份 .bin**，输出写 `out_*.bin`。
- `prec/compare.py`：判据 `|actual-golden| <= 1e-4 + 1e-4*|golden|`，统计超差点数。
- 两次运行输入完全相同，仅切换算子包（内置 / 自定义）。

## 结果

| 运行 | 算子包 | 加载 .o | max_abs_err | max_rel_err | 超差点 | 结论 |
|------|--------|---------|-------------|-------------|:--:|:--:|
| ① | CANN 内置包 | opp/built-in/.../ascend950 | 1.907e-06 | 1.529e-05 | 0 / 10291588 | **PASS** |
| ② | ops-nn master 自定义包 | custom_opp/vendors/customize_nn/... | 1.907e-06 | 1.529e-05 | 0 / 10291588 | **PASS** |

- 两次 NPU 输出 md5 相同 `83c54e59043629ea6ac5fe2612207ba1`，`cmp` 逐字节一致。
- Phase② 由 plog `NnopbaseExecutorGetWorkspaceSizes` 证实实际加载 custom_opp 下的 .o（非静默回退到内置）。
- 输出全程有限（min/max ∈ [-13.886, 13.754]），与 golden 范围一致。

## 结论
**两次运行精度均正常**：最大绝对误差 ≈1.9e-6，远小于用例容差 1e-4，无任何点超差。内置包与自定义包结果逐字节一致，说明二者 kernel 行为一致。

结合前序静态假设（怀疑大 col + weight + label_smoothing 路径 UB 越界）：在 test00 这一具体规格下，**既不 core、精度也正常**，没有出现“数据被越界写坏”的现象。该静态假设在此规格、此 CANN 版本（=ops-nn d600582bf，2026-06-04）下未被复现。
