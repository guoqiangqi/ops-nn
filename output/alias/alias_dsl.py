import torch
import tile.language as tl


def GetVRegSize():
    return 256


def sizeof(dtype):
    return 4 if dtype == tl.float32 else 2


@ascend_kernel
def alias_kernel(
    input_ptr,
    output_ptr,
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
    x_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    out_ub = tl.alloc_ub(tile_size, dtype=tl.float32)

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
            tl.load(input_ptr + offsets, x_ub)

        # --------------------------------------------------------
        # COMPUTE
        # --------------------------------------------------------
        with tl.compute():
            vec_loops = tile_size // VEC_LEN
            with tl.VFCompute():
                # Declare vector registers
                vreg_x = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_out = tl.micro.create_reg(dtype=tl.micro.float32)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    # Move UB -> reg
                    tl.micro.load2reg(vreg_x, x_ub[base])
                    # alias operation: out = x (just copy data)
                    tl.micro.vadd(vreg_out, vreg_x, vreg_out)
                    # Move reg -> UB (aligned loop defaults to MASK_ALL)
                    tl.micro.storefromreg(out_ub[base], vreg_out)

        # --------------------------------------------------------
        # COPYOUT
        # --------------------------------------------------------
        with tl.copyout():
            tl.store(output_ptr + offsets, out_ub)


def alias_host(x: torch.Tensor, output: torch.Tensor):
    total_elems = x.numel()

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
    alias_kernel[n_cores](
        x,
        output,
        elements_per_core,
        tile_size,
        inner_loops,
    )
