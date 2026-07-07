#!/usr/bin/env python3

import subprocess

WORK_DIR = "/mnt/workspace/gitCode/FishPotatoChen/ops-nn/"


def multiprompt_opencode(prompts, begin_pos=0):
    for i, prompt in enumerate(prompts):
        if i+1 < begin_pos:
            continue
        print(f"[{i+1}/{len(prompts)}] {prompt}")
        try:
            cmd = ["cannbot", "run", "-c", prompt]
            subprocess.run(cmd, check=True, cwd=WORK_DIR)
        except Exception as e:
            print("失败：", e)
            break


def once_opencode(prompts, begin_pos=0):
    for i, prompt in enumerate(prompts):
        if i+1 < begin_pos:
            continue
        print(f"[{i+1}/{len(prompts)}] {prompt}")
        try:
            cmd = ["cannbot", "run", prompt]
            subprocess.run(cmd, check=True, cwd=WORK_DIR)
        except Exception as e:
            print("失败：", e)
            break


if __name__ == "__main__":
    prompts = []

    # x = ["tiling", "寄存器", "L2", "L1", "L0",
    #      "cube核", "vector核", "反量化", "fixpip", "UB"]

    # arch35 下除 x 之外值得深入了解的主题
    # 基础块 / 基础块表 / 双缓冲 / 核间同步：n_first 路径的核心架构与流水机制
    # N-first策略 / Tiling Key派发：算法分支与模板特化派发
    # VCV / VF向量函数：L0C→UB→GM 输出反量化流水与手写 microAPI 向量核
    # 自适应滑窗 / IterBatch / 多Batch广播 / RegBase基线 / CMCT转换器：算法变体与批量处理
    # 输出反量化 / Microscaling：Y 侧反量化与 MX 微缩放量化
    # 尾块重切分 / A预载 / MTE2-bound / Cacheline对齐：tiling 性能优化杠杆
    # 低精度数据类型 / ND2NZ / Bias处理 / 向后兼容：dtype/格式/特性支持
    x = ["基础块", "基础块表", "双缓冲", "核间同步", "N-first策略",
         "Tiling Key派发", "VCV", "VF向量函数", "自适应滑窗", "IterBatch",
         "多Batch广播", "RegBase基线", "CMCT转换器", "输出反量化", "Microscaling",
         "尾块重切分", "A预载", "MTE2-bound", "Cacheline对齐", "低精度数据类型",
         "ND2NZ", "Bias处理", "向后兼容"]
    for i in x:
        prompts.append(
            f"@matmul/weight_quant_batch_matmul_v2 阅读里面有关arch35的代码，为其写一个详细的介绍文件，详细介绍{i}，创建一个新文件放在 @matmul/weight_quant_batch_matmul_v2/docs/ 中")
        prompts.append(
            f"@matmul/weight_quant_batch_matmul_v2 阅读里面有关arch35的代码，为其写一个详细的介绍文件，详细介绍{i}，完善写好的文档，文档在 @matmul/weight_quant_batch_matmul_v2/docs/ 中")

    once_opencode(prompts, begin_pos=37)
