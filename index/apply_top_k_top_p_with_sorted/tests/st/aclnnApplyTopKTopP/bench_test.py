import torch
import torch_npu
import time
import argparse
import pandas as pd
from typing import List, Dict


def manual_top_k_top_p_no_optimization_ori(
    logits: torch.Tensor, k: torch.Tensor, p: torch.Tensor
):
    """
    小算子拼接实现（无优化）：即使 k == vocab_size 也执行完整排序。
    直接对 logits 排序，更接近融合算子的行为。
    """
    # 对 logits 排序
    logits_sort, logits_idx = logits.sort(dim=-1, descending=False)

    if k is not None:
        top_k_mask = logits_sort.size(1) - k.to(torch.long)
        top_k_mask = logits_sort.gather(1, top_k_mask.unsqueeze(dim=1))
        top_k_mask = logits_sort < top_k_mask
        logits_sort.masked_fill_(top_k_mask, -float("inf"))

    if p is not None:
        # 对排序后的 logits 计算 softmax 和 cumsum
        probs_sort = logits_sort.to(torch.float32).softmax(dim=-1)
        probs_sum = torch.cumsum(probs_sort, dim=-1, out=probs_sort).to(torch.float32)
        top_p_mask = probs_sum <= 1 - p.to(torch.float32).unsqueeze(dim=1)
        top_p_mask[:, -1] = False
        logits_sort.masked_fill_(top_p_mask, -float("inf"))

    # 恢复到原始顺序
    return logits.scatter_(dim=-1, index=logits_idx, src=logits_sort)


def manual_top_k_top_p_no_optimization(
    logits: torch.Tensor, k: torch.Tensor, p: torch.Tensor
):
    """
    小算子拼接实现（无优化）：即使 k == vocab_size 也执行完整排序。
    直接对 logits 排序，更接近融合算子的行为。

    特殊处理：当 k <= 0 时，该batch的top-k阶段保留所有数据（不做过滤）
    """
    # 对 logits 排序
    logits_sort, logits_idx = logits.sort(dim=-1, descending=False)
    vocab_size = logits_sort.size(1)
    batch_size = logits_sort.size(0)

    if k is not None:
        # 确保 k 是张量
        if not torch.is_tensor(k):
            k = torch.full((batch_size,), k, device=logits.device, dtype=torch.long)
        elif k.dim() == 0:
            k = k.unsqueeze(0).expand(batch_size)

        # 创建有效的k值：将 <=0 的k转换为 vocab_size（这样就不做过滤）
        # 但注意：k=vocab_size时，idx=0，取最小值，也不会过滤任何值
        # 所以对于 k<=0，我们将其设置为 vocab_size
        k_effective = k.clone()
        k_effective[k_effective <= 0] = vocab_size

        # 计算索引：vocab_size - k_effective
        # 当 k_effective = vocab_size 时，idx = 0，取最小值，不会过滤任何值
        top_k_idx = vocab_size - k_effective.to(torch.long)

        # 确保索引在有效范围内 [0, vocab_size-1]
        top_k_idx = torch.clamp(top_k_idx, 0, vocab_size - 1)

        # 扩展维度以便gather [batch_size, 1]
        top_k_idx_expanded = top_k_idx.unsqueeze(1)

        # 获取每个batch的阈值
        threshold = logits_sort.gather(1, top_k_idx_expanded)  # [batch_size, 1]

        # 创建mask：logits_sort < threshold
        # 对于 k=vocab_size 的batch，threshold是最小值，所以没有值被mask
        mask = logits_sort < threshold
        logits_sort.masked_fill_(mask, -float("inf"))

    if p is not None:
        # 对排序后的 logits 计算 softmax 和 cumsum
        probs_sort = logits_sort.to(torch.float32).softmax(dim=-1)
        probs_sum = torch.cumsum(probs_sort, dim=-1, out=probs_sort).to(torch.float32)
        top_p_mask = probs_sum <= 1 - p.to(torch.float32).unsqueeze(dim=1)
        top_p_mask[:, -1] = False
        logits_sort.masked_fill_(top_p_mask, -float("inf"))

    # 恢复到原始顺序
    return logits.scatter_(dim=-1, index=logits_idx, src=logits_sort)


def verify_consistency(
    output_fused: torch.Tensor, output_manual: torch.Tensor, verbose: bool = False
) -> tuple:
    """
    验证融合算子和小算子输出一致性。
    返回：(是否一致, 差异详情)
    """
    # 检查 shape
    if output_fused.shape != output_manual.shape:
        return (
            False,
            f"Shape mismatch: fused {output_fused.shape} vs manual {output_manual.shape}",
        )

    # 检查 -inf 位置是否一致
    fused_inf_mask = torch.isinf(output_fused)
    manual_inf_mask = torch.isinf(output_manual)
    mask_equal = fused_inf_mask == manual_inf_mask

    if not mask_equal.all():
        # 找出不一致的位置
        diff_positions = torch.where(~mask_equal)
        n_diff = diff_positions[0].numel()

        # 输出前几个差异
        diff_info = []
        for i in range(min(5, n_diff)):
            pos = tuple(dim[i] for dim in diff_positions)
            fused_val = output_fused[pos].item()
            manual_val = output_manual[pos].item()
            diff_info.append(
                f"  pos{pos}: fused={fused_val:.4f}, manual={manual_val:.4f}"
            )

        return False, f"inf mask mismatch: {n_diff} positions differ\n" + "\n".join(
            diff_info
        )

    # 对于非 inf 的位置，比较数值
    finite_mask = ~fused_inf_mask & ~manual_inf_mask
    if finite_mask.any():
        # 检查是否有 NaN
        fused_nan = torch.isnan(output_fused[finite_mask])
        manual_nan = torch.isnan(output_manual[finite_mask])
        if fused_nan.any() or manual_nan.any():
            return (
                False,
                f"NaN detected: fused_nan={fused_nan.any()}, manual_nan={manual_nan.any()}",
            )

        # 计算差异统计
        diff = torch.abs(output_fused[finite_mask] - output_manual[finite_mask])
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()

        # 检查是否在容差范围内
        is_close = torch.allclose(
            output_fused[finite_mask], output_manual[finite_mask], rtol=1e-3, atol=1e-3
        )

        if not is_close:
            # 找出差异最大的几个位置
            sorted_indices = torch.argsort(diff, descending=True)
            top_diff_indices = sorted_indices[: min(5, len(sorted_indices))]

            diff_info = []
            for idx in top_diff_indices:
                pos = (
                    tuple(dim[idx] for dim in diff_positions)
                    if "diff_positions" in locals()
                    else (idx,)
                )
                fused_val = output_fused[finite_mask][idx].item()
                manual_val = output_manual[finite_mask][idx].item()
                diff_info.append(
                    f"  pos{pos}: fused={fused_val:.6f}, manual={manual_val:.6f}, diff={diff[idx].item():.6f}"
                )

            return (
                False,
                f"Value mismatch: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}\n"
                + "\n".join(diff_info),
            )

        return True, f"Consistent: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}"
    else:
        # 所有位置都是 inf
        return True, "All positions are -inf (consistent)"


def run_single_benchmark(
    batch_size: int, vocab_size: int, top_k: int, top_p: float, warmup: int, iters: int
) -> Dict:
    """对单个 batch_size 运行性能测试。"""

    logits = torch.randn(batch_size, vocab_size, dtype=torch.float32).npu()
    # logits[:, 0] = -torch.inf
    # logits[:, -1] = torch.inf
    # k 传 None，因为 top_k == vocab_size 时相当于不过滤
    k_tensor = torch.full((batch_size,), top_k, dtype=torch.int32).npu()
    p_tensor = torch.full((batch_size,), top_p, dtype=torch.float32).npu()
    torch.npu.synchronize()

    results = {
        "batch_size": batch_size,
        "fused_time": float("inf"),
        "manual_no_opt_time": float("inf"),
        "fused_available": False,
        "is_consistent": False,
        "consistency_detail": "",
        "speedup": None,
    }

    # -------- 测试融合算子 --------
    try:
        for _ in range(warmup):
            _ = torch_npu.npu_top_k_top_p(logits, p_tensor, k_tensor)
        torch.npu.synchronize()

        start_time = time.perf_counter()
        for _ in range(iters):
            _ = torch_npu.npu_top_k_top_p(logits, p_tensor, k_tensor)
        torch.npu.synchronize()
        results["fused_time"] = (time.perf_counter() - start_time) / iters * 1000
        results["fused_available"] = True
    except Exception as e:
        results["fused_time"] = float("inf")
        results["fused_available"] = False
        results["consistency_detail"] = f"Fused operator failed: {e}"

    # -------- 测试小算子（无优化）--------
    try:
        for _ in range(warmup):
            _ = manual_top_k_top_p_no_optimization(logits.clone(), k_tensor, p_tensor)
        torch.npu.synchronize()

        start_time = time.perf_counter()
        for _ in range(iters):
            _ = manual_top_k_top_p_no_optimization(logits.clone(), k_tensor, p_tensor)
        torch.npu.synchronize()
        results["manual_no_opt_time"] = (
            (time.perf_counter() - start_time) / iters * 1000
        )
    except Exception as e:
        results["manual_no_opt_time"] = float("inf")
        results["consistency_detail"] = f"Manual operator failed: {e}"

    # -------- 计算加速比 --------
    if results["fused_time"] != float("inf") and results["manual_no_opt_time"] != float(
        "inf"
    ):
        results["speedup"] = results["manual_no_opt_time"] / results["fused_time"]

    # -------- 验证一致性（仅 batch_size=1）--------
    if results["fused_available"] and results["manual_no_opt_time"] != float("inf"):
        try:
            # 使用相同输入分别计算
            logits_fused = logits.clone()
            logits_manual = logits.clone()

            output_fused = torch_npu.npu_top_k_top_p(logits_fused, p_tensor, k_tensor)
            output_manual = manual_top_k_top_p_no_optimization(
                logits_manual, k_tensor, p_tensor
            )
            torch.npu.synchronize()

            # 验证一致性
            is_consistent, detail = verify_consistency(
                output_fused, output_manual, verbose=True
            )
            results["is_consistent"] = is_consistent
            results["consistency_detail"] = detail

            if not is_consistent:
                # 输出详细差异到控制台
                print(f"\n  ⚠️  Consistency check failed for batch_size={batch_size}:")
                print(f"     {detail}")

        except Exception as e:
            results["is_consistent"] = False
            results["consistency_detail"] = f"Verification error: {e}"
            print(f"\n  ❌ Verification error: {e}")

    return results


def run_batch_benchmark(
    batch_sizes: List[int],
    vocab_size: int,
    top_k: int,
    top_p: float,
    warmup: int,
    iters: int,
):
    """运行多个 batch_size 的性能对比测试。"""

    print(f"\n{'=' * 80}")
    print(f"配置: vocab_size={vocab_size}, top_k={top_k}, top_p={top_p}")
    print(f"Batch sizes: {batch_sizes}")
    if top_k >= vocab_size:
        print(f"⚠️  top_k={top_k} >= vocab_size，k 传 None (相当于不过滤)")
    print(f"{'=' * 80}\n")

    all_results = []

    for batch_size in batch_sizes:
        result = run_single_benchmark(
            batch_size, vocab_size, top_k, top_p, warmup, iters
        )
        all_results.append(result)

        # 简要打印
        fused_str = (
            f"{result['fused_time']:.4f}"
            if result["fused_time"] != float("inf")
            else "N/A"
        )
        no_opt_str = (
            f"{result['manual_no_opt_time']:.4f}"
            if result["manual_no_opt_time"] != float("inf")
            else "N/A"
        )
        speedup_str = (
            f"{result['speedup']:.2f}x" if result["speedup"] is not None else "N/A"
        )
        avail = "✓" if result["fused_available"] else "✗"
        consistent = "✓" if result["is_consistent"] else "✗"
        print(
            f"batch={batch_size:3d} | 融合={fused_str}ms | 无优化={no_opt_str}ms | 加速比={speedup_str} | 可用={avail} | 一致={consistent}"
        )

    # -------- 汇总表格 --------
    df = pd.DataFrame(all_results)

    print(f"\n{'=' * 80}")
    print("汇总结果:")
    print(f"{'=' * 80}")

    display_df = df[
        [
            "batch_size",
            "fused_available",
            "fused_time",
            "manual_no_opt_time",
            "speedup",
            "is_consistent",
        ]
    ].copy()
    display_df["fused_available"] = display_df["fused_available"].apply(
        lambda x: "✓" if x else "✗"
    )
    display_df["fused_time"] = display_df["fused_time"].apply(
        lambda x: f"{x:.4f}" if x != float("inf") else "N/A"
    )
    display_df["manual_no_opt_time"] = display_df["manual_no_opt_time"].apply(
        lambda x: f"{x:.4f}" if x != float("inf") else "N/A"
    )
    display_df["speedup"] = display_df["speedup"].apply(
        lambda x: f"{x:.2f}x" if x is not None else "N/A"
    )
    display_df["is_consistent"] = display_df["is_consistent"].apply(
        lambda x: "✓" if x else "✗"
    )
    display_df.columns = [
        "Batch",
        "Avail",
        "Fused(ms)",
        "NoOpt(ms)",
        "Speedup",
        "Consistent",
    ]

    print(display_df.to_string(index=False))

    # 如果有不一致的，显示详细信息
    inconsistent_results = [
        r for r in all_results if r["batch_size"] == 1 and not r["is_consistent"]
    ]
    if inconsistent_results:
        print(f"\n{'=' * 80}")
        print("一致性验证详情 (batch_size=1):")
        print(f"{'=' * 80}")
        for r in inconsistent_results:
            print(f"  {r['consistency_detail']}")

    # -------- 结论分析 --------
    print(f"\n{'=' * 80}")
    print("结论分析:")
    print(f"{'=' * 80}")

    fused_available = any(r["fused_available"] for r in all_results)

    if not fused_available:
        print(f"❌ 融合算子不可用 (top_k={top_k} 超出 1~1024 范围)")
    else:
        # 融合 vs 无优化（都做完整排序）
        valid_results = [
            r
            for r in all_results
            if r["fused_time"] != float("inf")
            and r["manual_no_opt_time"] != float("inf")
        ]
        if valid_results:
            avg_fused = sum(r["fused_time"] for r in valid_results) / len(valid_results)
            avg_no_opt = sum(r["manual_no_opt_time"] for r in valid_results) / len(
                valid_results
            )
            avg_speedup = sum(r["speedup"] for r in valid_results) / len(valid_results)

            print("\n【公平对比】融合算子 vs 无优化小算子 (都做完整排序):")
            print(f"  融合算子:     {avg_fused:.4f}ms")
            print(f"  无优化小算子: {avg_no_opt:.4f}ms")
            print(f"  平均加速比:   {avg_speedup:.2f}x")

            if avg_fused < avg_no_opt * 0.9:
                print("  ✅ 融合算子性能更优 (硬件加速)")
            elif avg_fused > avg_no_opt * 1.1:
                print("  ⚠️  融合算子性能更差 (可能未启用硬件加速或版本问题)")
            else:
                print("  ℹ️  两者性能相当")

    # 最终建议
    print(f"\n{'=' * 80}")
    print("💡 建议:")
    print(f"{'=' * 80}")
    if top_k >= vocab_size:
        print(f"  k={top_k} >= vocab_size={vocab_size}:")
        print("  1. Top-K 过滤不生效，k 应传 None")
        print("  2. 融合算子和小算子都只做 Top-P 过滤")
        print("  3. 根据加速比选择更优实现")
    elif top_k > 1024:
        print(f"  k={top_k} > 1024 (超出融合算子支持范围):")
        print("  1. 使用小算子拼接")
        print("  2. 考虑是否真的需要这么大的 k 值")
    else:
        print(f"  k={top_k} 在 1~1024 范围 (融合算子支持):")
        print("  1. 推荐使用融合算子 (硬件加速)")
        print("  2. 可增大 batch_size 进一步发挥优势")

    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab-size", type=int, default=129280)
    parser.add_argument(
        "--batch-sizes", type=int, nargs="+", default=[1, 4, 16, 24, 50, 64, 128]
    )
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    print(f"\n{'=' * 80}")
    print("NPU Top-K/Top-P 性能对比")
    print(f"vocab_size={args.vocab_size}, top_k={args.top_k}, top_p={args.top_p}")
    print(f"{'=' * 80}")
