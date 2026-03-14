import argparse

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


def build_inputs(m: int, k: int, n: int, group_size: int):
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

    x1_scale = torch.ones((m, 1), dtype=torch.float32)
    x2_scale = torch.ones((k // group_size, n), dtype=torch.float32)
    x2_offset = torch.zeros((k // group_size, n), dtype=torch.float16)
    return x1, x2, x1_scale, x2_scale, x2_offset


def golden_quant_matmul_v5_int4_int4(
    x1: torch.Tensor,
    x2: torch.Tensor,
    x1_scale: torch.Tensor,
    x2_scale: torch.Tensor,
    x2_offset: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    m, k = x1.shape
    n, k_x2 = x2.shape
    if k != k_x2:
        raise ValueError(f"x1.shape[1] != x2.shape[1], got {k} vs {k_x2}")

    group_num = k // group_size
    out = torch.zeros((m, n), dtype=torch.float32)

    for g in range(group_num):
        start = g * group_size
        end = start + group_size
        x1_g = x1[:, start:end]
        x2_g = x2[:, start:end]
        mm = x1_g @ x2_g.transpose(0, 1)
        row_sum = x1_g.sum(dim=1, keepdim=True)
        offset_term = row_sum * x2_offset[g].to(torch.float32).unsqueeze(0)
        out += (mm - offset_term) * x2_scale[g].unsqueeze(0)

    out *= x1_scale
    return out.to(torch.bfloat16)


def main():
    parser = argparse.ArgumentParser(description="Torch golden for test_aclnn_quant_matmul_v5_int4_int4.cpp")
    parser.add_argument("--m", type=int, default=1024)
    parser.add_argument("--k", type=int, default=1024)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--group-size", type=int, default=256)
    parser.add_argument("--print-elements", type=int, default=10)
    args = parser.parse_args()

    x1, x2, x1_scale, x2_scale, x2_offset = build_inputs(args.m, args.k, args.n, args.group_size)
    out_bf16 = golden_quant_matmul_v5_int4_int4(x1, x2, x1_scale, x2_scale, x2_offset, args.group_size)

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
