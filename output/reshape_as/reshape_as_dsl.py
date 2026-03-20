import torch
import tile.language as tl


def GetVRegSize():
    return 256


def sizeof(dtype):
    return 4 if dtype == tl.float32 else 2


@ascend_kernel
def reshape_as_kernel(
    self_ptr,
    other_ptr,
    output_ptr,
    elements_per_core,
    tile_size,
    inner_loops,
):
    """
    Kernel function for reshape_as operation.
    Copies data from self tensor to output tensor with the shape of other tensor.
    Since reshape only changes the view/shape, the underlying data is just copied.
    """
    pid = tl.program_id(0)
    core_start = pid * elements_per_core
    VEC_LEN = GetVRegSize() // sizeof(tl.float32)

    # ------------------------------------------------------------
    # UB Buffers
    # ------------------------------------------------------------
    self_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    out_ub = tl.alloc_ub(tile_size, dtype=tl.float32)

    # ------------------------------------------------------------
    # Tile loop
    # ------------------------------------------------------------
    for i in range(inner_loops):
        tile_start = core_start + i * tile_size
        offsets = tile_start + tl.arange(0, tile_size)

        # --------------------------------------------------------
        # COPYIN: Load data from self tensor
        # --------------------------------------------------------
        with tl.copyin():
            tl.load(self_ptr + offsets, self_ub)

        # --------------------------------------------------------
        # COMPUTE: Data movement (no actual computation needed for reshape)
        # --------------------------------------------------------
        with tl.compute():
            vec_loops = tile_size // VEC_LEN
            with tl.VFCompute():
                # Declare vector registers
                vreg_self = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_out = tl.micro.create_reg(dtype=tl.micro.float32)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    # Move UB -> reg
                    tl.micro.load2reg(vreg_self, self_ub[base])
                    # For reshape, we just copy data without modification
                    tl.micro.storefromreg(out_ub[base], vreg_self)

        # --------------------------------------------------------
        # COPYOUT: Store data to output tensor
        # --------------------------------------------------------
        with tl.copyout():
            tl.store(output_ptr + offsets, out_ub)


def reshape_as_host(self_tensor: torch.Tensor, other_tensor: torch.Tensor, output: torch.Tensor):
    """
    Host function for reshape_as operation.
    Reshapes self_tensor to have the same shape as other_tensor.
    
    Args:
        self_tensor: Source tensor whose data will be used
        other_tensor: Reference tensor whose shape will be used
        output: Output tensor with shape of other_tensor and data of self_tensor
    """
    total_elems = self_tensor.numel()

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
    reshape_as_kernel[n_cores](
        self_tensor,
        other_tensor,
        output,
        elements_per_core,
        tile_size,
        inner_loops,
    )
