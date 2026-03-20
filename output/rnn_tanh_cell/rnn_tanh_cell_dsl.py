import torch
import tile.language as tl


def GetVRegSize():
    return 256


def sizeof(dtype):
    return 4 if dtype == tl.float32 else 2


@ascend_kernel
def rnn_tanh_cell_kernel(
    input_ptr,
    hx_ptr,
    hy_ptr,
    elements_per_core,
    tile_size,
    inner_loops,
):
    pid = tl.program_id(0)
    core_start = pid * elements_per_core
    # VEC_LEN = static_cast<int64_t>(GetVRegSize()) / sizeof(type)
    VEC_LEN = GetVRegSize() // sizeof(tl.float32)

    # ------------------------------------------------------------
    # UB Buffers
    # ------------------------------------------------------------
    # Allocate buffers for computation
    input_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    hx_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    hy_ub = tl.alloc_ub(tile_size, dtype=tl.float32)   # output

    # ------------------------------------------------------------
    # Tile loop
    # ------------------------------------------------------------
    for i in range(inner_loops):
        tile_start = core_start + i * tile_size
        offsets = tile_start + tl.arange(0, tile_size)

        # --------------------------------------------------------
        # COPYIN
        # --------------------------------------------------------
        with tl.copyin():
            tl.load(input_ptr + offsets, input_ub)
            tl.load(hx_ptr + offsets, hx_ub)

        # --------------------------------------------------------
        # COMPUTE
        # --------------------------------------------------------
        with tl.compute():
            vec_loops = tile_size // VEC_LEN
            with tl.VFCompute():
                # Declare vector registers
                vreg_input = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_hx = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_sum = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_hy = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_neg = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_exp_pos = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_exp_neg = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_numerator = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_denominator = tl.micro.create_reg(dtype=tl.micro.float32)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    
                    # Load data from UB to registers
                    tl.micro.load2reg(vreg_input, input_ub[base])
                    tl.micro.load2reg(vreg_hx, hx_ub[base])
                    
                    # sum = input + hx
                    tl.micro.vadd(vreg_sum, vreg_input, vreg_hx)
                    
                    # Compute tanh(sum) = (exp(sum) - exp(-sum)) / (exp(sum) + exp(-sum))
                    # neg = -sum
                    tl.micro.vneg(vreg_neg, vreg_sum)
                    
                    # exp_pos = exp(sum)
                    tl.micro.vexp(vreg_exp_pos, vreg_sum)
                    
                    # exp_neg = exp(-sum)
                    tl.micro.vexp(vreg_exp_neg, vreg_neg)
                    
                    # numerator = exp(sum) - exp(-sum)
                    tl.micro.vsub(vreg_numerator, vreg_exp_pos, vreg_exp_neg)
                    
                    # denominator = exp(sum) + exp(-sum)
                    tl.micro.vadd(vreg_denominator, vreg_exp_pos, vreg_exp_neg)
                    
                    # hy = numerator / denominator
                    tl.micro.vdiv(vreg_hy, vreg_numerator, vreg_denominator)
                    
                    # Store result to UB
                    tl.micro.storefromreg(hy_ub[base], vreg_hy)

        # --------------------------------------------------------
        # COPYOUT
        # --------------------------------------------------------
        with tl.copyout():
            tl.store(hy_ptr + offsets, hy_ub)


def rnn_tanh_cell_host(
    input: torch.Tensor, 
    hx: torch.Tensor, 
    hy: torch.Tensor,
):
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

    # ------------------------------------------------------------
    # Launch kernel
    # ------------------------------------------------------------
    rnn_tanh_cell_kernel[n_cores](
        input,
        hx,
        hy,
        elements_per_core,
        tile_size,
        inner_loops,
    )
