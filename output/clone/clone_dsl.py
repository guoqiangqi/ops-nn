import torch
import tile.language as tl


def GetVRegSize():
    """Get the size of vector registers in bytes."""
    return 256


def sizeof(dtype):
    """Get the size of a data type in bytes."""
    return 4 if dtype == tl.float32 else 2


@ascend_kernel
def clone_kernel(
    input_ptr,
    output_ptr,
    elements_per_core,
    tile_size,
    inner_loops,
):
    """
    Kernel function for clone operation.
    Copies data from input to output (deep copy).

    Args:
        input_ptr: Pointer to input tensor in global memory
        output_ptr: Pointer to output tensor in global memory
        elements_per_core: Number of elements to process per core
        tile_size: Size of each tile for UB processing
        inner_loops: Number of inner loops per core
    """
    pid = tl.program_id(0)
    core_start = pid * elements_per_core

    # ------------------------------------------------------------
    # UB Buffers
    # ------------------------------------------------------------
    # Allocate UB buffer for input data
    x_ub = tl.alloc_ub(tile_size, dtype=tl.float32)

    # ------------------------------------------------------------
    # Tile loop
    # ------------------------------------------------------------
    for i in range(inner_loops):
        tile_start = core_start + i * tile_size
        offsets = tile_start + tl.arange(0, tile_size)

        # --------------------------------------------------------
        # COPYIN
        # --------------------------------------------------------
        # Load data from global memory to UB
        with tl.copyin():
            tl.load(input_ptr + offsets, x_ub)

        # --------------------------------------------------------
        # COPYOUT
        # --------------------------------------------------------
        # Store data from UB to output global memory
        # For clone, we simply copy the data without any computation
        with tl.copyout():
            tl.store(output_ptr + offsets, x_ub)


def clone_host(x: torch.Tensor, output: torch.Tensor):
    """
    Host function for clone operation.
    Creates a deep copy of the input tensor.

    Args:
        x: Input tensor to be cloned
        output: Output tensor to store the cloned result
    """
    total_elems = x.numel()

    # ------------------------------------------------------------
    # Core Partitioning
    # ------------------------------------------------------------
    # Use 16 cores to process the data in parallel
    n_cores = 16
    elements_per_core = total_elems // n_cores

    # ------------------------------------------------------------
    # Tiling Strategy
    # ------------------------------------------------------------
    # Process data in tiles that fit in UB memory
    tile_size = 2048
    inner_loops = elements_per_core // tile_size

    # ------------------------------------------------------------
    # Launch kernel
    # ------------------------------------------------------------
    clone_kernel[n_cores](
        x,
        output,
        elements_per_core,
        tile_size,
        inner_loops,
    )
