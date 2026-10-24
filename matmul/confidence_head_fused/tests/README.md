# ConfidenceHeadFused 测试

## UT

| 目录 | 用例数 | 覆盖范围 |
| --- | --- | --- |
| [ut/op_api](ut/op_api/test_aclnn_confidence_head_fused.cpp) | 16 | FP16/BF16、Ascend950/Ascend350、可选输入、零 K、空输出，以及指针、类型、维度和 shape 校验。 |
| [ut/op_host](ut/op_host/test_confidence_head_fused_tiling.cpp) | 12 | 两种 tiling key、2D/3D、片上容量边界、AIC/AIV 比例、展平溢出和空输出。 |
| [ut](ut/test_confidence_head_fused_reference.py) | 5 | Golden 的可选输入、batch bias、markov-only、温度与截断语义。 |

Python Golden UT 使用与 ST 相同的 Python 依赖环境。在仓库根目录运行：

```bash
bash build.sh --ophost --ops=confidence_head_fused -u
bash build.sh --opapi --ops=confidence_head_fused -u
python3 -m unittest discover -s matmul/confidence_head_fused/tests/ut -p '*reference.py'
```

## ST

用例沿用仓库 TTK CSV 格式，由对应测试入口加载 [st/arch35](st/arch35) 下的用例表。

| 通路 | 用例数 | Golden |
| --- | --- | --- |
| ACLNN | 16 | [confidence_head_fused_aclnn_golden.py](assets/confidence_head_fused_aclnn_golden.py) |
| Torch | 15 | [confidence_head_fused_e2e_golden.py](assets/confidence_head_fused_e2e_golden.py) |
| Kernel | 13 | [confidence_head_fused_kernel_golden.py](assets/confidence_head_fused_kernel_golden.py) |

三条通路共保留 44 条代表用例，覆盖 FP16/BF16、2D/3D、N/K 尾块、hidden/markov 多轮 K、batch bias、markov-only、零 K、温度零值与负值、单侧与双侧截断、空输出。ACLNN 和 Torch 补充非连续输入，ACLNN 补充非连续输出。

公共计算逻辑位于 [Kernel Golden](assets/confidence_head_fused_kernel_golden.py)，ACLNN 和 Torch Golden 复用该逻辑，先按输入精度生成数据，再以 FP32 计算投影与后处理。多轮 K 的 bias 回归用例使用零特征、非零 bias，检查 bias 是否漏加或重复加入。
