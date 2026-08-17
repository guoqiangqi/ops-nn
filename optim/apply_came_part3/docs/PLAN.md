# ApplyCamePart3 开发与验收计划

| 阶段 | 内容 | 产物 | 状态 |
|---|---|---|---|
| 需求对齐 | 定位 A2 实现，确认接口、公式、shape 与 dtype | `REQUIREMENTS.md` | 完成 |
| 方案设计 | RegBase 数据流、行/列切分、workspace 与确定性归约 | `DESIGN.md` | 完成 |
| 编码 | proto、op definition、infer、tiling、kernel、binary config | `op_graph/`、`op_host/`、`op_kernel/` | 完成 |
| 白盒验证 | infer/tiling UT、标准 NumPy/TTK golden | `tests/ut/`、`tests/assets/` | 完成 |
| 系统测试设计 | dtype、切分、可选输入、属性、尾块和规模矩阵 | `tests/st/` | 完成 |
| 构建验收 | kernel 编译、host UT、package | 构建日志/交付报告 | 完成 |
| 上板验收 | Ascend 950 TTK 精度、确定性、profiling | ST 与性能数据 | 完成（相对性能基线待补） |

## 回归命令

```bash
bash build.sh --opkernel --ops=apply_came_part3 --soc=ascend950 -j8
bash build.sh -u --ophost --ops=apply_came_part3 --soc=ascend950 -j8
python3 -m unittest -v optim/apply_came_part3/tests/ut/test_golden.py
bash build.sh --pkg --ops=apply_came_part3 --soc=ascend950 -j8
```

当前 Ascend 950 上板结果为原始矩阵 9/9、新增边界 3/3；task profiling 使用 `--proc-no-reuse`。合入前只需复核仓库变更范围，并在获得 A2/目标基线后补充相对性能结论。
