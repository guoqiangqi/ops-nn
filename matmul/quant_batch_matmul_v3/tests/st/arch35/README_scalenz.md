# QBMM WeightNZ + ScaleNZ 测试

覆盖 Kernel、aclnnQuantMatmulWeightNz、torch_npu.npu_quant_matmul 单算子三条通路。每条通路包含 20 条用例（10 组 ND scale / ScaleNZ 对照），覆盖 MXFP8、MXFP4、支持的转置组合、FP16/BF16/FP32 输出、尾块、A/B batch 和 N==ceil(K/64)。不包含 Torch 图模式。

## 环境与执行

- Ascend 950PR/950DT，安装包含 QBMM ScaleNZ、E8M0 npu_format_cast 的算子包；Torch 通路还需包含 ScaleNZ 适配的 torch_npu/op-plugin。
- ops-test-kit 需包含 E8M0 ScaleNZ 格式转换及 Torch NZ 转置保留适配。
- Python 安装 numpy、torch、ml_dtypes、en_dtypes；CPU 回归另需 pytest。
- 在 ops-test-kit 目录执行以下命令，`OPS_NN` 指向本仓库根目录。

```bash
CASE_ROOT="$OPS_NN/matmul/quant_batch_matmul_v3/tests"
for mode in kernel aclnn e2e; do
    python3 -m ttk "$mode" \
        -i "$CASE_ROOT/st/arch35/ttk_${mode}_quant_batch_matmul_v3_scalenz_st.csv" \
        --plugin "$CASE_ROOT/assets/qbmmv3_${mode}_golden.py" \
        --compare close --seed 42
done
```

Kernel 使用已安装二进制时增加 `-d false -b release`（关闭默认开启的动态编译）；仅检查用例配置时增加 `--validate`。`--no-prof` 只生成输入/golden，不执行待测算子，不能作为上板通过结果。

上述 golden 在 FP32 中完成 MX 解量化和矩阵乘，再按输出 dtype 转换。使用 `--compare close` 读取 CSV 中的容差；不要使用会把输入 E8M0/FP4 类型提前转换掉的 `Promote` 模式。TTK 默认 mixed 判据会触发 Promote，因此运行时需保留该比较参数。

## 输入约定

- ScaleNZ 逻辑 shape 为 `[batch..., Kg, N, 2]`，物理 shape 为 `[batch..., ceil(N/16), Kg, 16, 2]`，`Kg=ceil(K/64)`；FP4 的 K 按逻辑元素计数。
- Kernel CSV 分别填写原始 shape 和物理 shape；TTK 将逻辑 E8M0 数据转换为 ScaleNZ。
- ACLNN CSV 分别填写 view/storage shape、连续逻辑 stride 和零 offset；随机输入直接填充完整物理 storage，golden 从 storage 解包。修改 format 标签不会转换数据。
- Torch CSV 使用逻辑视图及 stride 表达转置，B/scale 的 NZ 转换由 TTK 在设备绑定时完成。FP4 用 uint8 承载两个元素，并通过 x1_dtype/x2_dtype 声明真实类型；scale 使用真实 E8M0 tensor。ScaleNZ 不随 B 再转置。
- 各通路随机数据的生成排布不同，同名用例不表示逐字节相同的输入。测试分别对照独立 CPU 参考值；本用例集用于功能回归，不作为性能收益结论。

## CPU 回归

```bash
python3 -m pytest "$CASE_ROOT/st/arch35/test_qbmmv3_scalenz_golden.py" -q
```

CPU 回归检查 Kernel/ACLNN 的结果与独立 MX 参考值一致、NZ 尾块 storage 完整读取、Torch FP4 打包轴，以及等长 K/N 轴数据误交换。等长轴误交换可能通过算子 shape 校验，应由结果比对发现。
