# ApplyCamePart3 UT 开发总结

## 基本信息

| 项目 | 内容 |
|---|---|
| 算子仓/类别 | ops-nn / optim |
| SoC | Ascend 950 |
| dtype | `u`: FP32；输入/输出 `m`: FP16/FP32/BF16；统计输出: FP32 |
| format | ND |

## 层支持情况

| 层级 | 支持 | 说明 |
|---|---|---|
| op_host | 是 | infer-shape/dtype 和 tiling UT |
| op_api | 否 | 算子配置为 `aclnn_exclude` |
| op_kernel | AscendC | custom 类型不走本 UT 框架的 kernel UT；由 kernel 编译和 TTK ST 验证 |

## 用例统计

| 类型 | 数量 | 说明 |
|---|---:|---|
| Tiling 成功/分支 | 3 | 行切分、列切分、三种 moment dtype、global/attr |
| Tiling 失败 | 1 | shape 不匹配、非法 dtype |
| Infer shape/dtype | 4 | 四输出、未知 rank、非法 shape、三 dtype |
| 独立 golden | 5 | moment 更新/保持、两轴归约、`0/0` 与 `positive/0` 缩放语义、非法 shape |

## 覆盖率

覆盖率类型为单算子过滤覆盖率：

| 类型 | 结果 | 目标 | 状态 |
|---|---:|---:|---|
| 行 | 88.5%（378/427） | ≥80% | 通过 |
| 函数 | 96.2%（50/52） | ≥80% | 通过 |
| 分支 | 工具未产出 | 推荐项 | 未统计 |

报告目录：`build/tests/ut/cov_report/cpp_utest/`。

## 命令

```bash
bash build.sh -u --ophost --ops=apply_came_part3 --soc=ascend950 --cov -j8
python3 -m unittest -v optim/apply_came_part3/tests/ut/test_golden.py
```

最终状态：host UT 8/8 通过，golden UT 5/5 通过，行/函数覆盖率达到门槛。
