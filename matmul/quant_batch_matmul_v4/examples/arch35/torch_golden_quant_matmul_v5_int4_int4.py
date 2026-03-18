import argparse
from pathlib import Path

import torch


def pack_int4_pair(low: int, high: int) -> int:
    return ((high & 0x0F) << 4) | (low & 0x0F)


def unpack_int4(packed: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    packed_u8 = packed.to(torch.uint8)
    low = packed_u8 & 0x0F
    high = (packed_u8 >> 4) & 0x0F
    values = torch.stack((low, high), dim=-1).reshape(rows, cols).to(torch.int8)
    values = torch.where(values >= 8, values - 16, values)
    return values


def build_inputs(
    m: int, k: int, n: int, group_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if k % 2 != 0:
        raise ValueError(f"k must be even for INT4 packing, got {k}")
    if k % group_size != 0:
        raise ValueError(f"k must be divisible by group_size, got k={k}, group_size={group_size}")

    x1_host = [pack_int4_pair((2 * i) % 8, (2 * i + 1) % 8) for i in range(m * k // 2)]
    x2_host = [pack_int4_pair(7 - ((2 * i) % 8), 7 - ((2 * i + 1) % 8)) for i in range(n * k // 2)]

    x1_packed = torch.tensor(x1_host, dtype=torch.int8)
    x2_packed = torch.tensor(x2_host, dtype=torch.int8)

    x1 = unpack_int4(x1_packed, m, k).to(torch.float32)
    x2 = unpack_int4(x2_packed, n, k).to(torch.float32)

    row_ids = torch.arange(m, dtype=torch.float32).unsqueeze(1)
    group_ids = torch.arange(k // group_size, dtype=torch.float32).unsqueeze(1)
    col_ids = torch.arange(n, dtype=torch.float32).unsqueeze(0)

    x1_scale = 0.5 + (row_ids % 4.0) * 0.375
    x2_scale = 0.25 + ((group_ids * 3.0 + col_ids) % 6.0) * 0.25
    x2_offset = (((group_ids + col_ids) % 5.0) - 2.5) * 0.8
    x2_offset = x2_offset.to(torch.float16)

    return x1_packed, x2_packed, x1, x2, x1_scale, x2_scale, x2_offset


def dump_tensor(path: Path, tensor: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(tensor.contiguous().cpu().numpy().tobytes())


def dump_case(
    output_dir: Path,
    x1_packed: torch.Tensor,
    x2_packed: torch.Tensor,
    x1_scale: torch.Tensor,
    x2_scale: torch.Tensor,
    x2_offset: torch.Tensor,
    out_bf16: torch.Tensor,
) -> None:
    dump_tensor(output_dir / "x1_int4_packed.bin", x1_packed.to(torch.int8))
    dump_tensor(output_dir / "x2_int4_packed.bin", x2_packed.to(torch.int8))
    dump_tensor(output_dir / "x1_scale_fp32.bin", x1_scale.to(torch.float32))
    dump_tensor(output_dir / "x2_scale_fp32.bin", x2_scale.to(torch.float32))
    dump_tensor(output_dir / "x2_offset_fp16.bin", x2_offset.to(torch.float16))
    dump_tensor(output_dir / "golden_bf16.bin", out_bf16.contiguous().view(torch.uint16))


def tree_reduce_sum_dim1_fp16_to_fp32(values: torch.Tensor) -> torch.Tensor:
    if values.ndim != 2:
        raise ValueError(f"tree_reduce_sum_dim1_fp16_to_fp32 expects a 2D tensor, got ndim={values.ndim}")

    partial = values.to(torch.float16).to(torch.float32)
    while partial.shape[1] > 1:
        if partial.shape[1] % 2 != 0:
            pad = torch.zeros((partial.shape[0], 1), dtype=partial.dtype, device=partial.device)
            partial = torch.cat((partial, pad), dim=1)
        partial = partial.reshape(partial.shape[0], -1, 2).sum(dim=2)
    return partial


def golden_quant_matmul_v5_int4_int4(
    x1: torch.Tensor,
    x2: torch.Tensor,
    x1_scale: torch.Tensor,
    x2_scale: torch.Tensor,
    x2_offset: torch.Tensor,
    group_size_k: int,
) -> torch.Tensor:
    m, k = x1.shape
    n, k_x2 = x2.shape
    if k != k_x2:
        raise ValueError(f"x1.shape[1] != x2.shape[1], got {k} vs {k_x2}")
    if k % group_size_k != 0:
        raise ValueError(f"k must be divisible by group_size_k, got k={k}, group_size_k={group_size_k}")

    group_num = k // group_size_k
    out = torch.zeros((m, n), dtype=torch.float32)

    for group_idx in range(group_num):
        start = group_idx * group_size_k
        end = start + group_size_k
        x1_g = x1[:, start:end]
        x2_g = x2[:, start:end]
        mm = torch.matmul(x1_g, x2_g.transpose(0, 1)).to(torch.float32)
        row_sum = tree_reduce_sum_dim1_fp16_to_fp32(x1_g)
        offset_term = row_sum * x2_offset[group_idx].to(torch.float32).unsqueeze(0)
        out += (mm - offset_term) * x2_scale[group_idx].unsqueeze(0)

    out *= x1_scale
    return out.to(torch.bfloat16)


def main():
    parser = argparse.ArgumentParser(description="Torch golden for test_aclnn_quant_matmul_v5_int4_int4.cpp")
    parser.add_argument("--m", type=int, default=1024)
    parser.add_argument("--k", type=int, default=1024)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--group-size", type=int, default=256)
    parser.add_argument("--print-elements", type=int, default=10)
    parser.add_argument("--dump-dir", type=Path, default=None)
    args = parser.parse_args()

    x1_packed, x2_packed, x1, x2, x1_scale, x2_scale, x2_offset = build_inputs(
        args.m, args.k, args.n, args.group_size
    )
    out_bf16 = golden_quant_matmul_v5_int4_int4(x1, x2, x1_scale, x2_scale, x2_offset, args.group_size)

    if args.dump_dir is not None:
        dump_case(args.dump_dir, x1_packed, x2_packed, x1_scale, x2_scale, x2_offset, out_bf16)
        print(f"Dumped inputs and golden to: {args.dump_dir}")

    flat_fp32 = out_bf16.flatten().to(torch.float32)
    flat_u16 = out_bf16.contiguous().view(torch.uint16).flatten().to(torch.int32)

    count = min(args.print_elements, flat_fp32.numel())
    print("First {} results (float32):".format(count))
    for i in range(count):
        print(f"result[{i}] = {flat_fp32[i].item()}")

    print("First {} results (raw bfloat16 uint16):".format(count))
    for i in range(count):
        print(f"result[{i}] = {flat_u16[i].item()}")


if __name__ == "__main__":
    main()
