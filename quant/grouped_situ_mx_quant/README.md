# GroupedSituMxQuant（稀疏 SiTU 激活 + MXFP8 量化融合算子）

独立移植自 cann-recipes-infer 仓 `GroupedSituMxQuant`（非合并版；合并版见 `quant/situ_mx_quant/`）。

## 功能

稀疏 SiTU 门控激活与 MXFP8（e4m3fn，group_size=32）尾轴动态量化的融合算子，面向 MoE 分组场景：

- 输入 `x`（FP16/BF16）最后一维为拼接的 gate/up 两半（2*EPR）；
- 激活结果驻留片上，随后量化为 `y`(fp8_e4m3fn) + `y_scale`(e8m0)；
- 与 `npu_situ_and_mul_sparse -> npu_dynamic_mx_quant(dst=e4m3fn)` 串联逐位一致（有效行内）；
- `group_index`（INT64，可选）：不传 = 全行模式（所有行参与计算）；传 = 分组稀疏语义
  （逐元素累加得到有效行数并钳制，padding 行不写出）。

## 约束

- x 末维必须为正偶数；beta > 0，linear_beta > 0（校验口径与 recipes 原版一致：不拒空 Tensor、
  无 EPR 上限校验）；
- EPR = x.shape[-1]/2 不可超过 3072（整行 chunk 容量，tiling 强制校验拒收）；
- recipes 上游场景假设（未强制校验，见 `op_kernel/arch35/grouped_situ_mx_quant_base.h`
  KNOWN LIMITATIONS）：EPR ≥ 128 且 EPR%32==0——EPR<128 时 y_scale 静默丢失、
  EPR%32≠0 时尾组垃圾，沿用原算子行为；
- 平台：ascend950（arch35 Regbase）。

## 接口

```c
aclnnStatus aclnnGroupedSituMxQuantGetWorkspaceSize(
    const aclTensor *x, const aclTensor *groupIndex,
    double beta, double linear_beta, bool highPrecision,
    const aclTensor *yOut, const aclTensor *yScaleOut,
    uint64_t *workspaceSize, aclOpExecutor **executor);
aclnnStatus aclnnGroupedSituMxQuant(void *workspace, uint64_t workspaceSize,
                                    aclOpExecutor *executor, aclrtStream stream);
// y:      shape = x.shape[:-1] + [EPR],           dtype = FLOAT8_E4M3FN
// y_scale: shape = x.shape[:-1] + [ceil(ceil(EPR/32)/2), 2], dtype = FLOAT8_E8M0
```

完整约束与参数说明见 `op_host/op_api/aclnn_grouped_situ_mx_quant.h`。

## 构建 / 测试 / 上板

```bash
bash build.sh -u --ophost   --ops=grouped_situ_mx_quant --soc=ascend950   # host UT
bash build.sh -u --opkernel --ops=grouped_situ_mx_quant --soc=ascend950   # kernel UT (CPU 仿真)
bash build.sh --opkernel    --ops=grouped_situ_mx_quant --soc=ascend950   # kernel binary
bash build.sh --pkg         --ops=grouped_situ_mx_quant --soc=ascend950   # 出包
bash build.sh --run_example grouped_situ_mx_quant eager cust --soc=ascend950  # 上板 example（aclnn eager）
bash build.sh --run_example grouped_situ_mx_quant graph --soc=ascend950       # 图模式 example（C++ GE API）
bash build.sh --torch_extension --ops=grouped_situ_mx_quant                   # torch 扩展 whl

# TTK golden 测试（在 ops-test-kit 仓目录，需先 source CANN 与算子 opp 包环境）：
python3 -m ttk aclnn \
    -i <本仓>/quant/grouped_situ_mx_quant/tests/assets/grouped_situ_mx_quant_aclnn.csv \
    --plugin <本仓>/quant/grouped_situ_mx_quant/tests/assets/golden.py \
    --compare mixed --pc=1 --seed=42 -o result.csv
```

eager（6 功能 + 8 负向探针）、graph（2 用例）、torch.ops（6 功能 + 6 负例）均已在
Ascend950PR 真机验证通过；torchair converter 代码就绪（需 torchair 环境做图模式转换验证）。
移植细节与踩坑记录见 `docs/port_grouped_situ_mx_quant.md`。
