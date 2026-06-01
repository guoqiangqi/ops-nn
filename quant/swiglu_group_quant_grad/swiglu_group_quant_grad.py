import torch
import numpy as np
import os
import argparse


def swiglu_group_quant_backward(
    grad_y, x, topk_weight=None, y_origin=None, group_index=None, clamp_value=0.0
):
    """
    SwiGLU Group Quant 反向传播

    Args:
        grad_y: [tokens, H] 或 [B, S, H], dtype: float16/bfloat16/float32
        x: [tokens, 2H] 或 [B, S, 2H], dtype: float16/bfloat16/float32
        topk_weight: Optional[[tokens, 1] 或 [B, S, 1]], dtype: float32
        y_origin: Optional[[tokens, H] 或 [B, S, H]], dtype: float32
        group_index: Optional[[G]], dtype: int64
        clamp_value: float

    Returns:
        grad_x: [tokens, 2H] 或 [B, S, 2H], dtype: same as x
        grad_weight: Optional[[tokens, 1] 或 [B, S, 1]], dtype: float32
    """
    supported_dtypes = [torch.float16, torch.bfloat16, torch.float32]

    if grad_y.dtype not in supported_dtypes:
        raise ValueError(
            f"grad_y dtype must be float16/bfloat16/float32, got {grad_y.dtype}"
        )
    if x.dtype not in supported_dtypes:
        raise ValueError(f"x dtype must be float16/bfloat16/float32, got {x.dtype}")

    if topk_weight is not None and topk_weight.dtype != torch.float32:
        raise ValueError(f"topk_weight dtype must be float32, got {topk_weight.dtype}")
    if y_origin is not None and y_origin.dtype not in supported_dtypes:
        raise ValueError(
            f"y_origin dtype must be float16/bfloat16/float32, got {y_origin.dtype}"
        )
    if group_index is not None and group_index.dtype != torch.int64:
        raise ValueError(f"group_index dtype must be int64, got {group_index.dtype}")

    input_dtype = x.dtype

    grad_y = grad_y.float()
    x = x.float()
    if y_origin is not None:
        y_origin = y_origin.float()

    grad_weight = None

    if group_index is not None:
        trunc = int(torch.sum(group_index).item())

    if topk_weight is not None:
        grad_weight = torch.sum(grad_y * y_origin, dim=-1, keepdim=True)

        if group_index is not None:
            original_gw_shape = grad_weight.shape
            grad_weight = grad_weight.reshape([-1, 1])
            num_rows = grad_weight.shape[0]
            row = torch.arange(num_rows, device=grad_weight.device)
            mask = (row < trunc).unsqueeze(-1).float()
            grad_weight = grad_weight * mask
            grad_weight = grad_weight.reshape(original_gw_shape)

        grad_y0 = grad_y * topk_weight.float()
    else:
        grad_y0 = grad_y

    original_shape = x.shape
    x = x.reshape([-1, x.shape[-1]])
    H = x.shape[-1] // 2
    x0 = x[:, :H]
    x1 = x[:, H:]

    x0_truncated = x0
    x1_truncated = x1

    if clamp_value != 0:
        x0 = torch.clamp(x0, max=clamp_value)
        x1 = torch.clamp(x1, -clamp_value, clamp_value)

    sigmoid_x0 = torch.sigmoid(x0)
    silu_x0 = x0 * sigmoid_x0
    silu_grad_x0 = sigmoid_x0 * (1 + x0 * (1 - sigmoid_x0))

    grad_y0_flat = grad_y0.reshape([-1, H])
    grad_x0 = grad_y0_flat * x1 * silu_grad_x0
    grad_x1 = grad_y0_flat * silu_x0

    if clamp_value != 0:
        mask_x0 = (x0_truncated < clamp_value).float()
        mask_x1 = ((-clamp_value < x1_truncated) & (x1_truncated < clamp_value)).float()
        grad_x0 = grad_x0 * mask_x0
        grad_x1 = grad_x1 * mask_x1

    if group_index is not None:
        num_rows = grad_x0.shape[0]
        row = torch.arange(num_rows, device=grad_x0.device)
        mask = (row < trunc).unsqueeze(-1).float()
        grad_x0 = grad_x0 * mask
        grad_x1 = grad_x1 * mask

    grad_x = torch.cat([grad_x0, grad_x1], dim=-1)
    grad_x = grad_x.reshape(original_shape)

    grad_x = grad_x.to(input_dtype)

    return grad_x, grad_weight


def generate_group_index(G, max_tokens):
    """
    生成随机group_index，G个token数累加和 <= max_tokens

    Args:
        G: group数量
        max_tokens: 最大token总数 (B*S)

    Returns:
        group_index: [G], dtype: int64
    """
    tokens_list = []
    remaining = max_tokens

    for i in range(G - 1):
        max_val = max(1, remaining // (G - i))
        val = np.random.randint(1, max_val + 1)
        tokens_list.append(val)
        remaining -= val

    tokens_list.append(max(1, remaining))

    total = sum(tokens_list)
    if total > max_tokens:
        diff = total - max_tokens
        tokens_list[-1] -= diff

    group_index = torch.tensor(tokens_list, dtype=torch.int64)
    return group_index


def generate_test_case(
    case_id,
    B,
    S,
    H,
    G,
    has_topk,
    has_group,
    clamp_value,
    dtype=torch.float16,
    output_dir="test_data",
    device=None,
):
    """
    生成单个测试用例

    Args:
        case_id: 用例编号
        B: batch size
        S: sequence length
        H: hidden size
        G: group数量
        has_topk: 是否有topk_weight/y_origin
        has_group: 是否有group_index
        clamp_value: clamp阈值
        dtype: 数据类型
        output_dir: 输出目录
        device: NPU设备 (如 "npu:0")
    """
    if device is not None:
        torch_npu_device = torch.device(device)
    else:
        torch_npu_device = None

    torch.manual_seed(case_id * 1000 + 42)

    tokens = B * S
    dim2H = H * 2

    grad_y = torch.rand(B, S, H, dtype=dtype) * 2 - 1
    x = torch.rand(B, S, dim2H, dtype=dtype) * 2 - 1

    if torch_npu_device is not None:
        grad_y = grad_y.to(torch_npu_device)
        x = x.to(torch_npu_device)

    topk_weight = None
    y_origin = None
    group_index = None

    if has_topk:
        topk_weight = torch.rand(B, S, 1, dtype=torch.float32) * 2 - 1
        y_origin = torch.rand(B, S, H, dtype=dtype) * 2 - 1
        if torch_npu_device is not None:
            topk_weight = topk_weight.to(torch_npu_device)
            y_origin = y_origin.to(torch_npu_device)

    if has_group:
        group_index = generate_group_index(G, tokens)
        if torch_npu_device is not None:
            group_index = group_index.to(torch_npu_device)

    grad_x, grad_weight = swiglu_group_quant_backward(
        grad_y, x, topk_weight, y_origin, group_index, clamp_value
    )

    if torch_npu_device is not None:
        grad_x = grad_x.cpu()
        grad_y = grad_y.cpu()
        x = x.cpu()
        if topk_weight is not None:
            topk_weight = topk_weight.cpu()
            y_origin = y_origin.cpu()
        if grad_weight is not None:
            grad_weight = grad_weight.cpu()
        if group_index is not None:
            group_index = group_index.cpu()

    case_dir = os.path.join(output_dir, f"case_{case_id}")
    os.makedirs(case_dir, exist_ok=True)

    np_grad_y = grad_y.numpy()
    np_x = x.numpy()
    np_grad_x = grad_x.numpy()

    np_grad_y.tofile(os.path.join(case_dir, "input_grad_y.bin"))
    np_x.tofile(os.path.join(case_dir, "input_x.bin"))
    np_grad_x.tofile(os.path.join(case_dir, "output_grad_x_golden.bin"))

    if topk_weight is not None:
        np_topk_weight = topk_weight.numpy()
        np_y_origin = y_origin.numpy()
        np_topk_weight.tofile(os.path.join(case_dir, "input_topk_weight.bin"))
        np_y_origin.tofile(os.path.join(case_dir, "input_y_origin.bin"))

    if grad_weight is not None:
        np_grad_weight = grad_weight.numpy()
        np_grad_weight.tofile(os.path.join(case_dir, "output_grad_weight_golden.bin"))

    if group_index is not None:
        np_group_index = group_index.numpy()
        np_group_index.tofile(os.path.join(case_dir, "input_group_index.bin"))

    info = {
        "case_id": case_id,
        "B": B,
        "S": S,
        "H": H,
        "G": G if has_group else 0,
        "dtype": str(dtype),
        "has_topk": has_topk,
        "has_group": has_group,
        "clamp_value": clamp_value,
        "tokens": tokens,
        "dim2H": dim2H,
        "trunc": int(torch.sum(group_index).item())
        if group_index is not None
        else tokens,
    }

    with open(os.path.join(case_dir, "case_info.txt"), "w") as f:
        for key, val in info.items():
            f.write(f"{key}: {val}\n")

    print(
        f"Case {case_id} generated: B={B}, S={S}, H={H}, has_topk={has_topk}, has_group={has_group}, clamp={clamp_value}"
    )
    print(f"  Input: grad_y[{B},{S},{H}], x[{B},{S},{dim2H}]")
    if has_topk:
        print(f"  Optional: topk_weight[{B},{S},1], y_origin[{B},{S},{H}]")
    if has_group:
        trunc = info["trunc"]
        print(f"  Group: G={G}, trunc={trunc}")
    print(f"  Output: grad_x[{B},{S},{dim2H}]")
    if has_topk:
        print(f"  Optional output: grad_weight[{B},{S},1]")
    print(f"  Saved to: {case_dir}")


TEST_CASES = [
    {"id": 1, "has_topk": False, "has_group": False, "clamp": 0.0},
    {"id": 2, "has_topk": False, "has_group": True, "clamp": 0.0},
    {"id": 3, "has_topk": True, "has_group": False, "clamp": 0.0},
    {"id": 4, "has_topk": True, "has_group": True, "clamp": 0.0},
    {"id": 5, "has_topk": False, "has_group": False, "clamp": 1.0},
    {"id": 6, "has_topk": False, "has_group": True, "clamp": 1.0},
    {"id": 7, "has_topk": True, "has_group": False, "clamp": 1.0},
    {"id": 8, "has_topk": True, "has_group": True, "clamp": 1.0},
]


def main():
    parser = argparse.ArgumentParser(
        description="Generate test cases for swiglu_group_quant_grad"
    )
    parser.add_argument(
        "--case",
        type=int,
        default=-1,
        help="Case ID to generate (1-8), -1 for all cases",
    )
    parser.add_argument("--B", type=int, default=2, help="Batch size")
    parser.add_argument("--S", type=int, default=1024, help="Sequence length")
    parser.add_argument("--H", type=int, default=512, help="Hidden size")
    parser.add_argument("--G", type=int, default=256, help="Group number")
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        help="Data type: float16, bfloat16, float32",
    )
    parser.add_argument(
        "--output_dir", type=str, default="test_data", help="Output directory"
    )
    parser.add_argument(
        "--device", type=str, default=None, help="NPU device (e.g. npu:0)"
    )

    args = parser.parse_args()

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }

    if args.dtype not in dtype_map:
        print(
            f"Error: Unsupported dtype {args.dtype}, must be float16/bfloat16/float32"
        )
        return

    dtype = dtype_map[args.dtype]

    if args.case == -1:
        print(
            f"Generating all 8 test cases with B={args.B}, S={args.S}, H={args.H}, G={args.G}, device={args.device}"
        )
        print("=" * 60)
        for case in TEST_CASES:
            generate_test_case(
                case["id"],
                args.B,
                args.S,
                args.H,
                args.G,
                case["has_topk"],
                case["has_group"],
                case["clamp"],
                dtype,
                args.output_dir,
                args.device,
            )
            print("-" * 60)
    elif 1 <= args.case <= 8:
        case = TEST_CASES[args.case - 1]
        print(
            f"Generating case {args.case} with B={args.B}, S={args.S}, H={args.H}, G={args.G}, device={args.device}"
        )
        generate_test_case(
            case["id"],
            args.B,
            args.S,
            args.H,
            args.G,
            case["has_topk"],
            case["has_group"],
            case["clamp"],
            dtype,
            args.output_dir,
            args.device,
        )
    else:
        print(f"Error: Invalid case ID {args.case}, must be 1-8 or -1 for all")

    print("\nDone!")


if __name__ == "__main__":
    main()
