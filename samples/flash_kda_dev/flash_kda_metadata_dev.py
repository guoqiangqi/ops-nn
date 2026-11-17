"""Public Dev metadata entry for the C64 staged, persistent and warped routes."""
from . import flash_kda_dev_metadata as _metadata

__all__ = list(_metadata.__all__) + ["flash_kda_metadata", "flash_kda_metadata_dev",
                                     "flash_kda_metadata_kernel"]
globals().update({name: getattr(_metadata, name) for name in _metadata.__all__})
flash_kda_metadata = flash_kda_metadata_dev = _metadata.flash_kda_dev_metadata
flash_kda_metadata_kernel = _metadata.flash_kda_dev_metadata_kernel
