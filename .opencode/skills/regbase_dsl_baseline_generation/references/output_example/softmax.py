import torch
import tile.language as tl


def GetVRegSize():
    return 256


def sizeof(dtype):
    return 4 if dtype == tl.float32 else 2


@ascend_kernel
def softmax_kernel(input_ptr, output_ptr, rows_per_core, tile_length):
    pid = tl.program_id(0)
    row_start_idx = pid * rows_per_core
    row_end_idx = row_start_idx + rows_per_core
    # VEC_LEN = register width (bytes) / element size (bytes)
    VEC_LEN = GetVRegSize() // sizeof(tl.float32)

    # ------------------------------------------------------------
    # UB Buffers
    # row_ub: input row for this core
    # out_ub: temporary exp values, then final output
    # ------------------------------------------------------------
    row_ub = tl.alloc_ub(tile_length, dtype=tl.float32)
    out_ub = tl.alloc_ub(tile_length, dtype=tl.float32)

    # ------------------------------------------------------------
    # Row loop (each core processes its assigned rows)
    # ------------------------------------------------------------
    for row_idx in range(row_start_idx, row_end_idx):
        offsets = row_idx * tile_length + tl.arange(0, tile_length)

        # --------------------------------------------------------
        # COPYIN: global -> UB
        # --------------------------------------------------------
        with tl.copyin():
            tl.load(input_ptr + offsets, row_ub)

        # --------------------------------------------------------
        # COMPUTE: softmax per row
        # --------------------------------------------------------
        with tl.compute():
            # Assume tile_length is aligned to VEC_LEN.
            # If unaligned, add a tail path with explicit mask.
            vec_loops = tile_length // VEC_LEN

            # Single VFCompute block:
            # 1) reduce max across the row
            # 2) compute exp(x - max) and reduce sum
            # 3) normalize by sum
            with tl.VFCompute():
                # Vector registers used in VFCompute
                vreg_x = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_tmp = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_max = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_max_dup = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_exp = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_sum = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_sum_dup = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_out = tl.micro.create_reg(dtype=tl.micro.float32)

                # Initialize running max to -inf
                tl.micro.duplicate(vreg_max, float("-inf"))

                # Reduce max across the row (running vmax)
                for j in range(vec_loops):
                    base = j * VEC_LEN
                    tl.micro.load2reg(vreg_x, row_ub[base])
                    tl.micro.reduce_max(vreg_tmp, vreg_x)
                    tl.micro.vmax(vreg_max, vreg_max, vreg_tmp)

                # Broadcast row max to all lanes for vector ops
                tl.micro.duplicate(vreg_max_dup, vreg_max)

                # Compute exp(x - max) and accumulate sum
                tl.micro.duplicate(vreg_sum, 0.0)
                for j in range(vec_loops):
                    base = j * VEC_LEN
                    tl.micro.load2reg(vreg_x, row_ub[base])
                    tl.micro.vsub(vreg_exp, vreg_x, vreg_max_dup)
                    tl.micro.vexp(vreg_exp, vreg_exp)
                    # Save exp to UB for later normalization
                    tl.micro.storefromreg(out_ub[base], vreg_exp)
                    tl.micro.reduce_sum(vreg_tmp, vreg_exp)
                    tl.micro.vadd(vreg_sum, vreg_sum, vreg_tmp)

                # Broadcast sum and normalize
                tl.micro.duplicate(vreg_sum_dup, vreg_sum)
                for j in range(vec_loops):
                    base = j * VEC_LEN
                    tl.micro.load2reg(vreg_exp, out_ub[base])
                    tl.micro.vdiv(vreg_out, vreg_exp, vreg_sum_dup)
                    tl.micro.storefromreg(out_ub[base], vreg_out)

        # --------------------------------------------------------
        # COPYOUT: UB -> global
        # --------------------------------------------------------
        with tl.copyout():
            tl.store(output_ptr + offsets, out_ub)


def softmax_host(x: torch.Tensor, output: torch.Tensor):
    rows = x.shape[0]
    cols = x.shape[1]

    # ------------------------------------------------------------
    # Core Partitioning
    # ------------------------------------------------------------
    n_cores = 32
    rows_per_core = rows // n_cores

    # ------------------------------------------------------------
    # Tiling Strategy
    # ------------------------------------------------------------
    # Entire row fits into UB.
    # Set tile_length to cols and keep VEC_LEN alignment in mind.
    tile_length = cols

    # ------------------------------------------------------------
    # Launch kernel
    # ------------------------------------------------------------
    softmax_kernel[n_cores](x, output, rows_per_core, tile_length)
