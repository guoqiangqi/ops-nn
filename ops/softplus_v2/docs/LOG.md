# SoftplusV2 算子开发日志

## 基本信息

| 项目 | 内容 |
|------|------|
| 算子名称 | SoftplusV2 |
| 目录名称 | softplus_v2 |
| 创建日期 | 2026-04-01 |
| 目标平台 | Ascend 910B |
| 对标框架 | torch.nn.Softplus |

## 用户原始需求

基于AscendC框架，在Ascend910B平台实现SoftplusV2算子，对标torch.nn.Softplus。

### 算子原型

```
REG_OP(SoftplusV2)
    .INPUT(x, TensorType({ DT_FLOAT, DT_FLOAT16, DT_BF16 }))
    .OUTPUT(y, TensorType({ DT_FLOAT, DT_FLOAT16, DT_BF16 }))
    .ATTR(beta, Float, 1.0)
    .ATTR(threshold, Float, 20.0)
    .OP_END_FACTORY_REG(SoftplusV2)
```

### 需求要点

- 输入：x，支持 DT_FLOAT, DT_FLOAT16, DT_BF16
- 输出：y，与输入同 dtype
- 属性：beta（Float，默认1.0），threshold（Float，默认20.0）
- 数学公式：y = (1/beta) * log(1 + exp(beta * x))，当 beta * x > threshold 时 y = x

## 环境信息

### NPU 设备

| 项目 | 信息 |
|------|------|
| NPU 编号 | 6 |
| 芯片型号 | 910B3 |
| 健康状态 | OK |
| HBM 使用 | 3431 / 65536 MB |
| 温度 | 34 C |
| 功耗 | 87.6 W |
| Bus-Id | 0000:0A:00.0 |
| 运行进程 | 无 |

### CANN 环境

| 项目 | 信息 |
|------|------|
| CANN 版本 | cann-9.0.0 |
| ASCEND_HOME_PATH | /home/developer/Ascend/cann-9.0.0 |
| ASCEND_OPP_PATH | /home/developer/Ascend/cann-9.0.0/opp |
| Toolkit set_env.sh | 存在 |
| msprof | 可用 |
| cannsim | 不可用（仅 ascend950 需要） |
| 自定义算子包 | 未安装 |
| npu-smi 版本 | 25.5.0 |

## 当前开发状态

| 项目 | 状态 |
|------|------|
| 当前阶段 | 1.2 需求分析 |
| 当前步骤 | 已完成 |
| 下一步 | CP1 用户确认 → 1.3 方案设计 + 1.4 测试设计 |

## 开发记录

### 2026-04-01 需求分析完成

- 生成需求分析文档：`ops/softplus_v2/docs/REQUIREMENTS.md`
- 生成 aclnnAPI 接口文档：`ops/softplus_v2/docs/aclnnSoftplusV2.md`
- 算子分类：element-wise 计算型算子
- 支持数据类型：fp16, fp32, bf16
- 目标平台：Ascend 910B3
- 可行性评估：Ascend C 向量计算 API 完全覆盖所需计算，可行
