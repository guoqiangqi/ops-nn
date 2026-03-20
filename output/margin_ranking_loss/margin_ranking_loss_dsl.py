import torch
import tile.language as tl


def GetVRegSize():
    return 256


def sizeof(dtype):
    return 4 if dtype == tl.float32 else 2


# Margin Ranking Loss computation kernel
# Formula: loss = max(0, -target * (input1 - input2) + margin)
@ascend_kernel
def margin_ranking_loss_kernel(
    input1_ptr,
    input2_ptr,
    target_ptr,
    workspace_ptr,
    output_ptr,
    elements_per_core,
    tile_size,
    inner_loops,
    tail_size,
    total_elems,
    margin,
    reduction_mode,
):
    pid = tl.program_id(0)
    core_start = pid * elements_per_core
    VEC_LEN = GetVRegSize() // sizeof(tl.float32)

    # Allocate UB buffers
    input1_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    input2_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    target_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    diff_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    loss_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    shared_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    workspace_in_ub = tl.alloc_ub(tile_size, dtype=tl.float32)

    # Phase 1: Each core processes its tile and computes partial loss sum
    for i in range(inner_loops):
        tile_start = core_start + i * tile_size
        offsets = tile_start + tl.arange(0, tile_size)

        # Copy input data from GM to UB
        with tl.copyin():
            tl.load(input1_ptr + offsets, input1_ub)
            tl.load(input2_ptr + offsets, input2_ub)
            tl.load(target_ptr + offsets, target_ub)

        # Compute: diff = input1 - input2
        # Compute: loss = max(0, -target * diff + margin)
        with tl.compute():
            vec_loops = tile_size // VEC_LEN
            with tl.VFCompute():
                vreg_input1 = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_input2 = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_target = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_diff = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_neg_target_diff = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_margin = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_loss = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_zero = tl.micro.create_reg(dtype=tl.micro.float32)

                # Initialize zero register
                tl.micro.duplicate(vreg_zero, 0.0)
                # Initialize margin register
                tl.micro.duplicate(vreg_margin, margin)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    tl.micro.load2reg(vreg_input1, input1_ub[base])
                    tl.micro.load2reg(vreg_input2, input2_ub[base])
                    tl.micro.load2reg(vreg_target, target_ub[base])
                    
                    # diff = input1 - input2
                    tl.micro.vsub(vreg_diff, vreg_input1, vreg_input2)
                    # neg_target_diff = -target * diff
                    tl.micro.vmul(vreg_neg_target_diff, vreg_target, vreg_diff)
                    tl.micro.vneg(vreg_neg_target_diff, vreg_neg_target_diff)
                    # loss_with_margin = neg_target_diff + margin
                    tl.micro.vadd(vreg_loss, vreg_neg_target_diff, vreg_margin)
                    # loss = max(0, loss_with_margin)
                    tl.micro.vmax(vreg_loss, vreg_loss, vreg_zero)
                    
                    tl.micro.storefromreg(loss_ub[base], vreg_loss)

        # Compute partial sum for this tile
        with tl.compute():
            vec_loops = tile_size // VEC_LEN
            with tl.VFCompute():
                vreg_loss = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_sum = tl.micro.create_reg(dtype=tl.micro.float32)
                tl.micro.vxor(vreg_sum, vreg_sum, vreg_sum)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    tl.micro.load2reg(vreg_loss, loss_ub[base])
                    tl.micro.vadd(vreg_sum, vreg_sum, vreg_loss)

                mask_all = tl.micro.create_mask(all)
                tl.micro.reduce_sum(vreg_sum, vreg_sum, mask_all)
                tl.micro.load2reg(vreg_loss, shared_ub[0])
                tl.micro.vadd(vreg_sum, vreg_sum, vreg_loss, mask_all)
                tl.micro.storefromreg(shared_ub[0], vreg_sum)

    # Handle tail elements
    if tail_size > 0:
        tail_start = core_start + inner_loops * tile_size
        offsets = tail_start + tl.arange(0, tail_size)

        with tl.copyin():
            tl.load(input1_ptr + offsets, input1_ub, mask=tail_size)
            tl.load(input2_ptr + offsets, input2_ub, mask=tail_size)
            tl.load(target_ptr + offsets, target_ub, mask=tail_size)

        with tl.compute():
            vec_loops = (tail_size + VEC_LEN - 1) // VEC_LEN
            with tl.VFCompute():
                vreg_input1 = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_input2 = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_target = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_diff = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_neg_target_diff = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_margin = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_loss = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_zero = tl.micro.create_reg(dtype=tl.micro.float32)

                # Initialize zero register
                tl.micro.duplicate(vreg_zero, 0.0)
                # Initialize margin register
                tl.micro.duplicate(vreg_margin, margin)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    remaining = tail_size - j * VEC_LEN
                    if remaining < VEC_LEN:
                        pmask = tl.micro.create_mask(remaining)
                    else:
                        pmask = tl.micro.create_mask(VEC_LEN)

                    tl.micro.load2reg(vreg_input1, input1_ub[base], pmask)
                    tl.micro.load2reg(vreg_input2, input2_ub[base], pmask)
                    tl.micro.load2reg(vreg_target, target_ub[base], pmask)
                    
                    # diff = input1 - input2
                    tl.micro.vsub(vreg_diff, vreg_input1, vreg_input2, pmask)
                    # neg_target_diff = -target * diff
                    tl.micro.vmul(vreg_neg_target_diff, vreg_target, vreg_diff, pmask)
                    tl.micro.vneg(vreg_neg_target_diff, vreg_neg_target_diff, pmask)
                    # loss_with_margin = neg_target_diff + margin
                    tl.micro.vadd(vreg_loss, vreg_neg_target_diff, vreg_margin, pmask)
                    # loss = max(0, loss_with_margin)
                    tl.micro.vmax(vreg_loss, vreg_loss, vreg_zero, pmask)
                    
                    tl.micro.storefromreg(loss_ub[base], vreg_loss, pmask)

        with tl.compute():
            vec_loops = (tail_size + VEC_LEN - 1) // VEC_LEN
            with tl.VFCompute():
                vreg_loss = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_sum = tl.micro.create_reg(dtype=tl.micro.float32)
                tl.micro.vxor(vreg_sum, vreg_sum, vreg_sum)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    remaining = tail_size - j * VEC_LEN
                    if remaining < VEC_LEN:
                        pmask = tl.micro.create_mask(remaining)
                    else:
                        pmask = tl.micro.create_mask(VEC_LEN)

                    tl.micro.load2reg(vreg_loss, loss_ub[base], pmask)
                    tl.micro.vadd(vreg_sum, vreg_sum, vreg_loss, pmask)

                mask_all = tl.micro.create_mask(all)
                tl.micro.reduce_sum(vreg_sum, vreg_sum, mask_all)
                tl.micro.load2reg(vreg_loss, shared_ub[0])
                tl.micro.vadd(vreg_sum, vreg_sum, vreg_loss, mask_all)
                tl.micro.storefromreg(shared_ub[0], vreg_sum)

    # Write partial sum to workspace
    with tl.copyout():
        tl.store(workspace_ptr + tl.arange(pid, pid + 1), shared_ub, 1)

    # Phase 2: Core 0 aggregates all partial results
    if pid == 0:
        # Load all partial sums
        with tl.copyin():
            tl.load(workspace_ptr + tl.arange(0, tl.num_programs(0)), workspace_in_ub)

        # Reduce to get final sum
        with tl.compute():
            tl.reduce_sum(shared_ub, workspace_in_ub, shared_ub)

            sum_loss = extract_scalar(shared_ub, 0)
            final_loss = sum_loss
            if reduction_mode == 0:  # mean
                final_loss = sum_loss / float(total_elems)
            tl.set_scalar(output_ub, 0, final_loss)

        # Copyout final result
        with tl.copyout():
            tl.store(output_ptr + tl.arange(0, 1), output_ub)


def margin_ranking_loss_host(
    input1: torch.Tensor,
    input2: torch.Tensor,
    target: torch.Tensor,
    output: torch.Tensor,
    margin: float = 0.0,
    reduction: str = "mean",
):
    total_elems = input1.numel()

    # Determine reduction mode: 0 for mean, 1 for sum
    reduction_mode = 0  # mean (default)
    if reduction == "sum":
        reduction_mode = 1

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

    # Workspace for intermediate results
    workspace = torch.empty(
        16 * 1024 * 1024 + n_cores * sizeof(float),
        dtype=torch.float32,
        device=input1.device,
    )

    # ------------------------------------------------------------
    # Launch kernel
    # ------------------------------------------------------------
    margin_ranking_loss_kernel[n_cores](
        input1,
        input2,
        target,
        workspace,
        output,
        elements_per_core,
        tile_size,
        inner_loops,
        tail_size,
        total_elems,
        margin,
        reduction_mode,
    )
