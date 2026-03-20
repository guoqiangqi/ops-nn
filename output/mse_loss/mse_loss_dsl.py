import torch
import tile.language as tl


def GetVRegSize():
    return 256


def sizeof(dtype):
    return 4 if dtype == tl.float32 else 2

# Multi-core loss operator kernel computation requires a two-step approach:
# Step 1: Each core processes and calculates the loss sum for its tile, writing results to shared GM memory
# Step 2: Core 0 aggregates all partial results to produce the final output and writes it out
@ascend_kernel
def mse_loss_kernel(
    input_ptr,
    target_ptr,
    workspace_ptr,
    output_ptr,
    elements_per_core,
    tile_size,
    inner_loops,
    tail_size,
    total_elems,
):
    pid = tl.program_id(0)
    core_start = pid * elements_per_core
    VEC_LEN = GetVRegSize() // sizeof(tl.float32)

    # Allocate UB buffers
    input_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    target_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    diff_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    shared_ub = tl.alloc_ub(1, dtype=tl.float32)
    workspace_in_ub = tl.alloc_ub(tl.num_programs(0), dtype=tl.float32)

    # Initialize shared_ub to 0
    with tl.compute():
        with tl.VFCompute():
            vreg_zero = tl.micro.create_reg(dtype=tl.micro.float32)
            tl.micro.duplicate(vreg_zero, 0.0)
            tl.micro.storefromreg(shared_ub[0], vreg_zero)

    # phase1: calculate results per core
    for i in range(inner_loops):
        tile_start = core_start + i * tile_size
        offsets = tile_start + tl.arange(0, tile_size)

        with tl.copyin():
            tl.load(input_ptr + offsets, input_ub)
            tl.load(target_ptr + offsets, target_ub)

        with tl.compute():
            vec_loops = tile_size // VEC_LEN
            with tl.VFCompute():
                vreg_input = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_target = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_diff = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_sq = tl.micro.create_reg(dtype=tl.micro.float32)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    tl.micro.load2reg(vreg_input, input_ub[base])
                    tl.micro.load2reg(vreg_target, target_ub[base])
                    tl.micro.vsub(vreg_diff, vreg_input, vreg_target)
                    tl.micro.vmul(vreg_sq, vreg_diff, vreg_diff)
                    tl.micro.storefromreg(diff_ub[base], vreg_sq)

        with tl.compute():
            vec_loops = tile_size // VEC_LEN
            with tl.VFCompute():
                vreg_diff = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_sum = tl.micro.create_reg(dtype=tl.micro.float32)
                tl.micro.duplicate(vreg_sum, 0.0)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    tl.micro.load2reg(vreg_diff, diff_ub[base])
                    tl.micro.vadd(vreg_sum, vreg_sum, vreg_diff)

                mask_all = tl.micro.create_mask(all)
                tl.micro.reduce_sum(vreg_sum, vreg_sum, mask_all)
                tl.micro.load2reg(vreg_diff, shared_ub[0])
                tl.micro.vadd(vreg_sum, vreg_sum, vreg_diff, mask_all)
                tl.micro.storefromreg(shared_ub[0], vreg_sum)

    if tail_size > 0:
        tail_start = core_start + inner_loops * tile_size
        offsets = tail_start + tl.arange(0, tail_size)

        with tl.copyin():
            tl.load(input_ptr + offsets, input_ub, mask=tail_size)
            tl.load(target_ptr + offsets, target_ub, mask=tail_size)

        with tl.compute():
            vec_loops = (tail_size + VEC_LEN - 1) // VEC_LEN
            with tl.VFCompute():
                vreg_input = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_target = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_diff = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_sq = tl.micro.create_reg(dtype=tl.micro.float32)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    remaining = tail_size - j * VEC_LEN
                    if remaining < VEC_LEN:
                        pmask = tl.micro.create_mask(remaining)
                    else:
                        pmask = tl.micro.create_mask(VEC_LEN)

                    tl.micro.load2reg(vreg_input, input_ub[base], pmask)
                    tl.micro.load2reg(vreg_target, target_ub[base], pmask)
                    tl.micro.vsub(vreg_diff, vreg_input, vreg_target, pmask)
                    tl.micro.vmul(vreg_sq, vreg_diff, vreg_diff, pmask)
                    tl.micro.storefromreg(diff_ub[base], vreg_sq, pmask)

        with tl.compute():
            vec_loops = (tail_size + VEC_LEN - 1) // VEC_LEN
            with tl.VFCompute():
                vreg_diff = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_sum = tl.micro.create_reg(dtype=tl.micro.float32)
                tl.micro.duplicate(vreg_sum, 0.0)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    remaining = tail_size - j * VEC_LEN
                    if remaining < VEC_LEN:
                        pmask = tl.micro.create_mask(remaining)
                    else:
                        pmask = tl.micro.create_mask(VEC_LEN)

                    tl.micro.load2reg(vreg_diff, diff_ub[base], pmask)
                    tl.micro.vadd(vreg_sum, vreg_sum, vreg_diff, pmask)
                mask_all = tl.micro.create_mask(all)
                tl.micro.reduce_sum(vreg_sum, vreg_sum, mask_all)
                tl.micro.load2reg(vreg_diff, shared_ub[0])
                tl.micro.vadd(vreg_sum, vreg_sum, vreg_diff, mask_all)
                tl.micro.storefromreg(shared_ub[0], vreg_sum)
    
    with tl.copyout():
        tl.store(workspace_ptr + tl.arange(pid, pid + 1), shared_ub, 1)

    # phase2: core 0 aggregates and processes uniformly
    if pid == 0:

        # ---------------------------
        # Load all partial sums
        # ---------------------------
        with tl.copyin():
            tl.load(workspace_ptr + tl.arange(0, tl.num_programs(0)), workspace_in_ub)

        # ---------------------------
        # Reduce
        # ---------------------------
        with tl.compute():
            with tl.VFCompute():
                vreg_partial = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_total = tl.micro.create_reg(dtype=tl.micro.float32)
                tl.micro.duplicate(vreg_total, 0.0)
                
                for k in range(tl.num_programs(0)):
                    tl.micro.load2reg(vreg_partial, workspace_in_ub[k])
                    tl.micro.vadd(vreg_total, vreg_total, vreg_partial)
                
                # Divide by total elements to get mean
                tl.micro.vdiv_scalar(vreg_total, vreg_total, float(total_elems))
                tl.micro.storefromreg(shared_ub[0], vreg_total)

        # ---------------------------
        # Copyout final scalar
        # ---------------------------
        with tl.copyout():
           tl.store(output_ptr + tl.arange(0, 1), shared_ub)


def mse_loss_host(input: torch.Tensor, target: torch.Tensor, output: torch.Tensor):
    total_elems = input.numel()

    # ------------------------------------------------------------
    # Core Partitioning
    # ------------------------------------------------------------
    n_cores = 16
    elements_per_core = total_elems // n_cores

    # ------------------------------------------------------------
    # Tiling Strategy
    # ------------------------------------------------------------
    tile_size = 2048
    inner_loops = elements_per_core // tile_size
    tail_size = elements_per_core % tile_size

    # workspaceSize: 16MB (default base size, required) + actual used space for intermediate results
    workspace = torch.empty(16 * 1024 * 1024 + n_cores * sizeof(tl.float32), dtype=torch.float32, device=input.device)

    # ------------------------------------------------------------
    # Launch kernel
    # ------------------------------------------------------------
    mse_loss_kernel[n_cores](
        input,
        target,
        workspace,
        output,
        elements_per_core,
        tile_size,
        inner_loops,
        tail_size,
        total_elems,
    )
